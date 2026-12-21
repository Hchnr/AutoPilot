# 候选方案生成与评分

## 候选方案生成

### 搜索空间

生成器穷举以下笛卡尔积：

```
GPU 池 × 后端 × 精度 × TP × PP × KV Cache 精度
```

以示例输入为例（2 GPU 池；vllm 支持 2 精度 × 4 TP × 2 PP × 2 KV，sglang 支持 2 精度 × 4 TP × 1 PP × 2 KV），剪枝前共产生 2 × (32 + 16) = 96 个原始组合。

> 注：`max_num_seqs` / `max_num_batched_tokens` 是由 workload 与显存推导的**确定性函数**（见下节），不是搜索维度；TP/PP/精度/副本数等才构成搜索空间。

### 剪枝规则（硬约束）

每个组合逐一检查，任一不满足即淘汰：

| 规则 | 原因 |
|------|------|
| `num_kv_heads % TP == 0` | GQA 要求 KV Head 均匀分布到各 TP rank |
| `num_layers % PP == 0` | Pipeline 各阶段必须等层数 |
| `TP × PP ≤ pool.count` | 不能超过可用 GPU 数 |
| `总显存 ≤ GPU 显存 × 0.95` | 必须装得下 |
| `质量保持率 ≥ 阈值` | bf16/fp16 视为无损；fp8 ≈0.995、int8 ≈0.99、int4 ≈0.96；再叠加**生效** KV dtype 的额外损失（`auto` 跟随权重精度，fp8 权重 + auto 与显式 fp8 同按 0.995×0.998 判定）。reconcile 的 fp8 KV 切换门禁与并发下限兜底复用同一套合并保持率（权重精度 × 目标 KV dtype），不得只看 KV 单项系数 |
| `总 GPU 数 ≤ max_gpu_count` | SLO 定义的资源预算 |

### Batch 参数选择

通过剪枝的候选方案，根据 workload 计算 batch 参数：

- **max_num_seqs**：分两步决定，先按 workload 估一个上限，再按显存实际放得下收敛
  1. `_decide_max_num_seqs`：`min(max(estimated_concurrency × 1.5, 16), 显存档位上限)`
     - 下限 16：并发估算偏低时给出保守的最小批处理容量
     - 显存档位上限：256（≥80GB）、128（≥48GB）、64（其他）
  2. `_fit_max_num_seqs`：显存占用随 `max_num_seqs` 单调不减，故先按上一步的决策值试算；
     放不下则在 `[16, 决策值)` 上二分出「实际放得下的最大并发」，并在日志与产物中记录
     「受显存约束从原定的 X 收敛到 Y」（报告里的这句说明就来自这里）；连下限 16 都放不下时
     才剪掉该 `(pool, backend, precision, TP, PP, KV dtype)` 组合
  - 之所以要第二步：高并发 + 长上下文时档位上限估得偏大，旧实现会直接丢弃整个组合，
    从而误报「无可行方案」，而实际上把并发压低就能跑
- **max_num_batched_tokens**：`max(min(input_p90 × max_num_seqs × 0.5, 16384), 2048)`
  - 限制在 2048 到 16384 之间
- **enable_prefix_cache**：仅当 prefix 覆盖率 > 30%、复用率 > 30%，**且**后端声明支持
  `features.prefix_cache`
- **enable_chunked_prefill**：当输入 P90 > 2048 tokens，**且**后端声明支持
  `features.chunked_prefill`
  - 例外一（强制打开）：分块关闭时一次前向必须装下整条 prompt，若上面推出的
    `max_num_batched_tokens` < `max_model_len`，vLLM 会直接拒绝启动——此时无论输入
    多短都打开分块（chunk 压到预算以内），保证推荐方案自身可启动
  - 例外二（预算按窗口定容）：后端不支持分块时无法靠分块救场，改为把
    `max_num_batched_tokens` 抬到 `max_model_len`（预算是被窗口定容的下界，且不参与
    延迟/吞吐打分，因此不影响候选的分数与容量结论）
- **prefill_chunk_size**：按输入 P50 选择分块大小
  - 常规负载：P50 > 4096 → 4096，> 2048 → 2048，否则 1024
  - prefill-heavy 负载（单请求输入长、TTFT 易被长输入阻塞）下调一档：P50 > 4096 → 2048，否则 1024

### 副本数估算

副本数同时满足两个口径，取二者较大值：

```
needed_by_concurrency = floor(estimated_concurrency × (1 + headroom) × burst_ratio / max_num_seqs) + 1
needed_by_throughput  = ceil(max(peak_rps × output_p50 / decode_tps,
                                 peak_rps × input_p90 / prefill_tps) / (1 - headroom))
needed_replicas       = max(needed_by_concurrency, needed_by_throughput)
```

两个口径缺一不可。并发口径只看「同时在跑的请求数」，而评分阶段判定容量余量用的是**吞吐**：长输入但并发低、输出短的负载（6 rps、输入 P90 4k、输出 25 token）按并发只要 1 个副本，单副本的 prefill 吞吐却达不到 `minimum_capacity_headroom`，该组合会在评分阶段被整条淘汰——池子里明明还有卡可以靠加副本满足，结果要么报「无法生成任何可行部署方案」，要么退而选择评分更差的组合。实测 8×H800-80GB 上该 trace：只按并发时推荐 TP=8 / 1 副本（评分 0.661、confidence 0.70、预估 TTFT 338ms），补上吞吐口径后推荐 TP=4 / 2 副本（评分 0.732、confidence 1.00、预估 TTFT 269ms），两者总价相同。

吞吐口径只在 profile 来自实测 / 插值 / 缩放（`source != "default"`）时启用：`default` 是保守猜测（prefill 仅 5000 tok/s），按猜测值放大副本数会让没有 profile 的 GPU 成本虚高，那种情形仍由评分阶段用同一份猜测 profile 判定容量余量。

结果限制在 `[1, pool.count / (TP × PP)]` 范围内，并受 `max_gpu_count` 进一步约束。

#### 延迟兜底：先加副本，再淘汰

上面的口径反推的是「满足容量余量目标」的副本数，延迟（TTFT/ITL）在评分阶段才判定。
于是当 SLO 实际由延迟绑定时——例如放宽 `minimum_capacity_headroom` 让反推的副本数
变少、每副本并发升高——旧实现会把整条组合直接淘汰，哪怕池里还有卡、加一个副本就能
达标。实测：scenario_1 流量放大 20 倍、单池 8 卡，`minimum_capacity_headroom: 0.20`
推荐 TP=1 / 8 副本（P95 TTFT 770ms）；改成配置允许的 `0.0` 后副本数降到 7、
TTFT 涨到 864ms 超 800ms 的 SLO，工具报「无法生成任何可行部署方案」——
**放宽约束反而让方案消失**，而满足 SLO 的 8 副本就在同一个池里。

因此评分阶段一旦发现 TTFT 或 ITL 超 SLO，先在 `[replicas + 1, min(pool.count, max_gpu_count) / (TP × PP)]`
内逐个加副本并重算延迟，取**满足 SLO 的最小副本数**；加满上限仍不满足才淘汰
（此时瓶颈真的是池/额度，诊断里的「TTFT 超 SLO」才成立）。被抬高的副本数会写进
产物的 `Why this replicas`，说明它「从按容量余量推导的 N 个提到 M 个」，否则读者会
以为副本数仍由容量推导，换池或调 SLO 后无法解释它为何变化。

## 评分

### 基于 Profile 的延迟估算

通过 Profile Lookup 引擎估算每个候选方案的预期延迟：

1. **精确匹配**（置信度 1.0）— 有对应 GPU/后端/精度/TP 的 profile
2. **TP 插值**（置信度 0.7）— 同 GPU/后端/精度，不同 TP → 线性插值
3. **跨 GPU 缩放**（置信度 0.5）— 不同 GPU 类型 → 先按 TP 缩放再叠加 0.8× 保守惩罚，
   结果按「不得优于同卡已实测档位」封顶（详见 `_cap_by_measured`）
4. **默认值**（置信度 0.3）— 无相关 profile → 保守假设

延迟估算包含：
```
批内并发 = min(每副本并发, max_num_seqs)
排队轮次 = ceil(每副本并发 / max_num_seqs)
TTFT = (base_ttft + input_p90 / 最大 prefill 吞吐 × 1000) × 通信惩罚 × 负载因子 × 排队轮次
ITL  = base_itl × 通信惩罚 × 负载因子
```

其中：
- `通信惩罚` = 1.0（NVLink）或 1.3-1.4（PCIe）
- `负载因子` = 1 + 0.1 × max(0, 批内并发 - 10)
- `最大 prefill 吞吐` 取自 profile 的 `maximum_prefill_tokens_per_second`（已含 TP 效率），
  使 TTFT 估算与 profile 的吞吐字段自洽，不再使用无物理依据的线性外推。
- `max_num_seqs` 是**每副本的批次上限**（候选生成阶段正是拿它当每副本容量估算副本数），
  所以并发必须分成「批内并发」与「排队轮次」两部分：批次不会被撑到超过上限，
  批内退化到上限即饱和；超出的请求不是被同时处理，而是等下一轮调度，因此只放大 TTFT
  （ITL 反映批内单步耗时，饱和在上限）。否则估算会宣称「每副本并发 45 > 批次上限 20」
  的方案 TTFT 仍在 SLO 内。

- `每副本并发` 的分母取**峰值并发** `max(peak_concurrency, estimated_concurrency)`，而不是
  平均负载下的 `estimated_concurrency`。SLO 承诺要对最坏时刻成立，而容量余量本来就用
  `peak_rps` 规划，若延迟估算改用平均并发，突发流量下 TTFT 会被低估近一个数量级
  （实测：平时 1 rps、2 分钟 15 rps 的 trace，平均并发 8.3、峰值并发 66.1，
  旧口径算出 174ms「在 SLO 内」，按峰值排队后约 835ms 已超 800ms）。
  旧产物或手工构造的 `WorkloadSummary` 没有 `peak_concurrency`（默认 0）时回退到
  `estimated_concurrency`，行为与此前一致。

- 画像查找的键是 `(gpu_type, backend, precision, tp)`，**没有 `pp` 维度**：`PP>1` 的候选
  拿到的是单卡单段画像，TTFT/ITL 与吞吐都不含流水线 bubble。计划仍会评估这类候选（单卡装
  不下、TP 又不可切时它是唯一出路），但报告必须在 `## Estimated Latency` 与
  `Confidence Assessment` 声明这一点，容量余量按「上界」对待，不能当成实测外推。

### 容量余量

容量余量同时考虑 prefill 与 decode 两个瓶颈，取两者中更紧的一侧：

```
decode_capacity  = maximum_decode_tokens_per_second × replicas
prefill_capacity = maximum_prefill_tokens_per_second × replicas
decode_demand    = peak_rps × output_tokens_p50
prefill_demand   = peak_rps × input_tokens_p90
headroom = min((decode_capacity-decode_demand)/decode_capacity,
               (prefill_capacity-prefill_demand)/prefill_capacity)
```

### 评分函数

通过延迟和余量硬约束的候选方案进入评分：

```python
cost_score     = 1 / (1 + hourly_cost / 100)      # 成本越低 → 分越高
headroom_score = min(capacity_headroom, 1.0)       # 余量越大 → 分越高
latency_score  = (ttft_margin + itl_margin) / 2    # SLO 余量越大 → 分越高
```

最终加权分数取决于优化目标：

| 目标 | cost | headroom | latency | confidence |
|------|------|----------|---------|------------|
| minimize_hourly_cost | 0.5 | 0.2 | 0.2 | 0.1 |
| maximize_goodput | 0.2 | 0.3 | 0.4 | 0.1 |

权重仅由 `objective.primary` 决定。`objective.secondary` 用于**同分候选的次要排序**：
当两方案综合分相同时，`secondary=minimize_hourly_cost` 偏好成本更低者，
`secondary=maximize_goodput` 偏好余量更大者。

> 延迟敏感负载（`is_latency_sensitive`）会从 cost 权重中让渡 0.05 给 latency
> （仅当 cost 权重 > 0 时），因此实际生效权重可能与该表略有差异。

### 排序与去重

候选按以下优先级排序（全部降序）：

1. 综合分 `score`
2. 显存余量 `memory_headroom = (gpu_memory - peak_memory) / gpu_memory`（同分时更安全者优先）
3. secondary objective（打破残余平局）

排序后去除**实际行为等价**的重复候选：`kv_cache_dtype=auto` 在 fp8 权重下等价于 `fp8`，
这类仅 KV dtype 写法不同、其余配置与估算完全一致的候选只保留排名最高者。

### 决策理由生成

每个方案附带可读的决策解释：
- 为什么选这个 TP 值（显存压力、通信拓扑）
- 为什么不选更大的 TP（更大 TP 的成本倍数 vs TTFT 改善，仅当存在更大 TP 候选时）。
  对照口径分两种：**存在同副本数的更大 TP 方案**时用它，此时总卡数
  （副本数 × TP × PP）的差异只来自 TP，成本倍数与延迟改善才真能归因给 TP；
  **只有副本数不同的更大 TP 方案**时，成本/延迟差里混着副本数的影响，理由必须
  写明「N 副本 vs 推荐 M 副本」「差异含副本数影响、不代表 TP 自身代价」，并给出
  容量余量对比。此前不加区分地写「其成本约为推荐的 0.6 倍，P95 TTFT 未见改善，
  性价比不足」——实测该对比是 TP=2/7 副本（21.0/h）对 TP=4/2 副本（12.0/h），
  便宜 40% 的方案被扣上「性价比不足」，真正让它落选的是容量余量（47% vs 74%）。
  同副本数但总卡数不变（PP 更小）时同样不断言「性价比不足」，改说「综合得分更低」。
  延迟差的方向也必须与产物里的估算值一致：先取整再判方向，差值不足 1ms 写「未见
  改善」（不写「仅改善约 0ms」），更大 TP 的 TTFT 反而更差时写「反而变差约 Nms
  （A → B）」——实测 scenario_2 推荐 TP=4（158.39ms）对同副本的 TP=8（171.92ms），
  旧文案写「未见改善」，读者会以为两者持平，实际是成本翻倍且延迟倒退 14ms。
  括号内两端与报告其余数值一样保留必要小数：若按整数取整，800.6ms 对 801.4ms
  会写成「变差约 1ms（801ms → 801ms）」，两端相同却声称变差。

- 为什么选这个 PP 值（层数可容纳 vs pipeline 开销）
- 为什么选这个精度（成本 vs 质量权衡）
- 为什么启用/关闭 Prefix Cache（区分覆盖率与复用率，指向真正的瓶颈）
- 为什么是这个 `max_num_seqs`：分两种情形显式区分——按「预估并发 × 1.5」推导
  （并受单卡显存档位上限 64/128/256 约束），或**被显存从原定值收敛**（写明
  原定值 → 实际值、TP/PP、生效 KV dtype）。收敛此前只存在于候选生成期的 INFO
  日志里，产物（yaml/json/report）不体现，运维看到远小于并发推导值的批量时无法
  判断它是按流量推导还是被显存压下来，也无法解释同一 workload 换池后批量为何突变。
- 未触发收敛时，理由只点名**真正生效的那条约束**：`并发 × 1.5` 不足 16 时写明
  「不足下限 16，故取下限」；推导值超过档位上限时写明「超过 XGB 单卡显存档位上限
  N」；两者都没触及时写明「未触及档位上限」。此前固定写「按预估并发 X × 1.5 的
  批量余量取 N（并受 Y GB 档位上限约束）」，但三个示例场景的并发是 1.1/4.7/1.8，
  `× 1.5` 后只有 1/6/2，16 实际来自下限，80GB 档位上限 256 也完全没生效——两条
  约束都被写进理由，等于没告诉运维任何事情。
  理由中也不复述乘法等式：`int(并发 × 1.5)` 是向下取整，并发本身是浮点估算值，
  写死「4.7 × 1.5 = N」会与读者心算的 7.05 对不上。

## 输出

方案按分数降序排列。最高分方案为 `recommended`，后续 1-3 个为 `alternatives`。每个方案包含：
- 完整配置参数
- 预估延迟（TTFT、ITL）
- 预估成本（每小时、每月）
- 容量余量百分比
- 置信度分数
- 决策理由（rationale）
