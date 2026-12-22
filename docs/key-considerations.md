# 关键考量点分析

本文档逐项说明系统在设计和实现中如何处理每个关键考量点。

---

## 1. 模型推理的资源和性能约束

**实现方式**：显存估算器（`estimator/memory.py`）建模推理过程的三大显存消费：

```
总显存 = (模型权重 + KV Cache + 运行时开销) × 1.10
```

- **模型权重**：`param_count × bytes_per_param / TP / PP`
- **KV Cache**：`2 × layers × kv_heads × head_dim × kv_bytes / TP / PP × max_num_seqs × context_length`
- **运行时开销**：优先取 runtime profile 的 `runtime_memory_overhead_gb`（按 GPU/后端/精度/TP 查询；三场景实际取值 5.0/6.0/6.5/7.0 GB），无匹配 profile 时回退默认 7 GB（覆盖激活、CUDA Graph、框架缓冲区）
- **安全余量**：小计 × 10%

可行性判断：`total ≤ gpu_memory × 0.95`（预留 5% 给 OS/驱动）。

**验证**：15 个单元测试覆盖各因子的独立变化和组合效果。

---

## 2. 显存、KV Cache、并发和上下文长度之间的关系

**核心公式**：

```
kv_cache_memory = kv_per_token × max_num_seqs × context_length
```

其中：
- `kv_per_token = 2 × layers × kv_heads × head_dim × dtype_bytes / TP / PP`
- `context_length = min(input_p99 + output_p99, max_model_len)`

**关键洞察**：
- 并发（max_num_seqs）和上下文长度对显存的影响是**乘法关系**
- 正因为是乘法关系，"并发上限"不能只在可行性检查里当常量：`max_num_seqs` 先由并发估算得出（下限 16、按容量分档封顶），再按显存实际放得下的最大值收敛（二分，`_fit_max_num_seqs`）。旧实现只在「估算值可行」时保留组合，高并发 + 长上下文时会报「无法生成任何可行部署方案」，而实际上把并发压到 18 就能跑（实测：48GB 池、并发 48、P99 上下文 9000，旧实现 0 个可行方案，收敛后 tp=2/seqs=18/4 副本、TTFT 915ms、ITL 33.8ms、headroom 0.60 可行）
- TP 同时降低权重和 KV Cache 的单卡占用
- FP8 KV Cache 将这部分显存减半，是高并发场景的重要优化手段

**测试验证**：
- `test_concurrency_affects_memory`：16 并发 → 64 并发，显存显著增加
- `test_context_length_affects_memory`：4000 上下文 → 8000 上下文，显存增加
- `test_kv_cache_fp8_halves`：FP8 KV 精确为 BF16 的一半

---

## 3. TP、PP 和 Replica 的不同作用

| 维度 | 切分对象 | 影响范围 | 约束 |
|------|----------|----------|------|
| TP | 权重 + KV Cache（每层内切分） | 单卡显存 ↓，通信开销 ↑ | 必须整除 num_kv_heads |
| PP | 权重（层间切分） | 单卡权重 ↓，pipeline bubble ↑ | 必须整除 num_layers |
| Replica | 无切分，独立副本 | 总吞吐 ↑，成本 ↑ | TP × PP × Replicas ≤ pool.count |

**代码实现**：
- 候选生成器对 TP、PP、Replica 三维度穷举
- 硬约束在评分前剪枝：`num_kv_heads % TP == 0`、`num_layers % PP == 0`
- 资源约束：`TP × PP × Replicas ≤ max_gpu_count` 且 `≤ pool.count`

**设计决策**：PP 引入 pipeline bubble（效率损失约 `(PP-1)/PP`），在线服务通常 PP=1 最优，除非单卡装不下模型。三个场景均选 PP=1 是合理的。

---

## 4. GPU 拓扑对并行方案的影响

**实现方式**：Profile Lookup 中根据拓扑应用通信惩罚因子：

| 拓扑 | 通信惩罚 | 典型场景 |
|------|----------|----------|
| NVLink | 1.0 | H800 SXM |
| PCIe | 1.3~1.4（默认 1.35） | L40S |

> 上述默认值（NVLink 1.0 / PCIe 1.35）是单一常量 `DEFAULT_COMMUNICATION_PENALTY`：
> profile 未声明、以及「无匹配 profile」的兜底档都引用它，不会出现第二套数字。

延迟估算公式：
```
批内并发 = min(每副本并发, max_num_seqs)
排队轮次 = ceil(每副本并发 / max_num_seqs)
TTFT = (base_ttft + input_p90 / 最大 prefill 吞吐 × 1000) × communication_penalty × load_factor × 排队轮次
ITL  = base_itl × communication_penalty × load_factor
```

`load_factor` 用**批内并发**而非每副本并发：批次不可能被撑到超过 `max_num_seqs`，
批内退化到上限即饱和；超出上限的请求等下一轮调度，只放大 TTFT。旧实现只按
「并发 / 副本数」摊平，会把「每副本并发 45 > 批次上限 20」的方案估成 TTFT 仍在
SLO 内（实测该情形由 8003ms 修正为 10670ms，两者差 3 轮排队）。

**实际效果**：
- 场景一 TTFT SLO=800ms，H800 NVLink 估算 285ms（满足）
- 同配置 L40S PCIe 估算 ~784ms（逼近 SLO 边界，失去余量）

系统自动选择拓扑更优的方案，因为评分器中 latency_score 考虑了 SLO 余量。

---

## 5. Prefix Cache 对不同 Workload 的适用性

**启用条件**（必须同时满足）：
1. `prefix_coverage = requests_with_prefix / total_requests > 0.30`
2. `prefix_reuse_rate = 1 - unique_prefixes / requests_with_prefix > 0.30`

**设计理由**：
- 单看复用率不够：场景二复用率 50% 但覆盖率仅 9%，91% 请求无法受益
- 单看覆盖率不够：如果每个请求用不同 prefix，缓存命中率为 0

**场景验证**：

| 场景 | 覆盖率 | 复用率 | 决策 | 理由 |
|------|--------|--------|------|------|
| 一 | 100% | 99% | 启用 | 全部请求受益，极高命中率 |
| 二 | 9% | 50% | 关闭 | 大部分请求无 prefix |
| 三 | 51% | 99% | 启用 | 超半数请求受益，命中率极高 |

---

## 6. 是否优先满足硬约束

**两阶段过滤确保硬约束优先**：

**阶段一 — 候选生成（generate_candidates）**：
- `num_kv_heads % TP == 0` → TP 配置合法性
- `num_layers % PP == 0` → PP 配置合法性
- `TP × PP ≤ pool.count` → 物理资源限制
- `total_memory ≤ gpu_memory × 0.95` → 显存可行性
- `TP × PP × Replicas ≤ max_gpu_count` → SLO 资源预算

不满足任一条件的方案**直接丢弃**，不进入评分。

**阶段二 — 评分（score_and_rank）**：
- 估算 TTFT > SLO → 方案被过滤
- 估算 ITL > SLO → 方案被过滤
- 容量余量 < minimum_capacity_headroom → 方案被过滤

**只有通过所有硬约束的方案才参与软指标排序**（成本、余量、延迟）。

**无解时必须说清卡在哪一环**：两阶段过滤之后若一个方案都不剩，只回一句「请检查约束条件」是不可操作的——显存放不下要换池/降精度，池卡数不够要加卡，质量保持率不足要放宽下限或换精度，SLO 不达标要放宽阈值或加副本。因此生成器与评分器在各剪枝点分别计数（`CandidateDiagnostics`），无解时报出「共评估 N 个组合，a 个 TP×PP 超过池可用卡数，b 个显存放不下，c 个 TTFT 超 SLO……」；每个候选只计入最先命中的原因，为 0 的项不出现。

**「间接覆盖」是一句需要证明的话**：`p99_e2e_ms` 曾被写成「保留字段，端到端延迟由
TTFT/ITL 约束间接覆盖」。实测三个内置场景，这句话都不成立：scenario_1 声明 8000ms，
方案推算 8237.12ms；scenario_2 声明 30000ms，推算 64429.49ms；scenario_3 声明 15000ms，推算
47895.01ms（P95 TTFT + P95 ITL × (P99 输出 token - 1)）。也就是说「通过全部已检查约束」
与「满足端到端预算」是两件事，报告却只写 TTFT/ITL 两行，读者根本看不到缺口。现在报告
固定输出推算的 P99 端到端延迟，并在用户显式声明 `p99_e2e_ms` 且被超出时告警（默认值
10000ms 不告警，那不是任何人的预算）；「未校验字段」清单里同步说明它是推算值、且不参与
候选淘汰。判据：凡是文档里写「A 约束覆盖了 B」的句子，都要拿真实配置算一遍 B 的上下界，
算不出来就该如实写成「不覆盖，只给推算」。

补前一句的实践教训：告警写进报告还不够。终端摘要当时只有 `score` 与置信度，三个内置
场景（超预算 1.03 倍 / 2.15 倍 / 3.19 倍）跑完看起来一模一样——「推荐方案，置信度
1.00」，没人会为了确认三条 SLO 是否真的达标再去翻报告。现在摘要里也打印「推算 P99
端到端 Xms 已超过 slo.yaml 声明的 p99_e2e_ms=Yms」，并写明「这条预算没参与筛选」与
两条出路（压单 token 时间 / 调大预算）。判据同上一节：结论性告警要么进读者一定会看的
那份产物，要么就等于没写。

按同一条判据清完报告里的 6 条 ⚠️：凡能改结论方向的一律搬进终端摘要，最新一条是
「P99 输入 + P99 输出 > max_model_len」。报告写的是一句冷冰冰的「超出窗口的请求会被
截断或拒绝，延迟 / 吞吐 / 显存只对装得下的那部分流量成立」，终端打印的是 `score=0.710、
置信度 0.50`——SLO 超出说的是「慢」，这条说的是「跑不完」，比前者更根本，却恰好只
写在详细产物里。

随后补上第五条：显存余量。终端此前既不打印余量，也不说它是按
`min(P99 输入 + P99 输出, max_model_len)` 算的——三个场景的余量是 77.8% / 78.3% /
75.7%，看着都很宽裕，但对应序列长度只有 5465 / 4735 / 8720 token，而模型可收 32768，
接近窗口的请求单序列 KV 是假设值的 3.8-6.9 倍，几条并发的长上下文请求就能吃光余量
并 OOM。这层口径的特别之处在于**规划侧藏起来的正是 reconcile 侧的第一优先级信号**：
余量数字本身没有错，错在没说清它站在多长的序列上。现在摘要一行同时给出「余量 X%」、
「按 N token/序列 估算」、「接近窗口是假设值的 K 倍」和「几条并发长请求会 OOM」。

接着是第六条：GPU 单价为 0。`hourly_cost_per_gpu: 0`（on-prem、还没询价）会让
「$0.00 / 小时、月 $0」和 `minimize_hourly_cost` 目标一起退化——所有候选成本分相同，
排名实际只由延迟 / 吞吐 / 质量决定。把 scenario_1 两个池的单价改成 0，推荐方案当场
从 `TP=4 PP=1`（0.840）翻成 `PP=2`（0.895）：一个连单段画像都要打折扣的流水线配置
上了榜首，而报告里「Estimated hourly cost: $0.00」与「最省钱」这句话互相印证，恰好
是最容易被当真的错误结论。这类「常数化」的输入最危险的地方在于**它不会报错**，只会
悄悄换掉答案，所以终端与报告的 `## Cost Estimation` 都要写明「没有价格 ≠ 免费」。

第七条正是同一个 PP=2 方案牵出来的：`runtime_profiles` 的键是 `(gpu, backend,
precision, tp)`，**没有流水线维度**，所以 PP=2 的 TTFT / ITL 与容量余量都直接搬自
TP=4 的单段画像。报告里有一条「PP=2 was never measured」，终端却只有「置信度 1.00
（精确匹配校准画像）」——读者会把「精确匹配」读成「这个拓扑被测过」，然后按容量余量
直接定副本数。现在 PP>1 时摘要紧跟着点明「置信度只覆盖单段画像」、bubble 最坏
`(PP-1)/PP` 的效率损失（PP=2 即 50%），以及「容量余量是上界，先实测再定副本」。这条
和第五条是同一类错误的两个版本：**数字本身没错，错在没说清它站在哪个拓扑 / 哪个序列
长度上**。

剩下一条「画像覆盖率」只影响「这份估算有多紧」：它已由置信度行 + 画像缩放说明覆盖，
不改变「能不能服务」这个二元结论。

### 「可服务的上下文」不等于 `max_model_len`

`max_model_len` 是模型能接受的窗口，`max_num_batched_tokens` 是一次前向的 token
预算。开启 chunked prefill 时两者互不约束（prompt 可以分块预填充）；**关闭**
chunked prefill 时一次前向必须装下整条 prompt，于是单批预算就成了单条请求实际能
用的上下文上限。预算本身是按 P90 输入 × max_num_seqs 推出的（夹在
[2048, 16384]），与 `max_model_len` 无关：scenario_2 的推荐配置曾同时写着
`max_num_batched_tokens=6104`、`max_model_len=32768`、chunked prefill 关闭，
vLLM 在这个组合下直接拒绝启动；即便换成能启动的版本，超过 6104 token 的请求也排
不进 batch。而报告里的显存余量告警正是按「32768 token 的请求会到来、会吃光余量」
讲的——两句话互相矛盾，读者只会以为长请求能跑、只是余量紧。只把这个矛盾讲出来
是不够的：工具推荐的方案必须自己起得来。现在候选生成器把这条约束算进生成逻辑
（预算装不下模型窗口就强制打开 chunked prefill，chunk 压到预算以内），「关闭」只
保留给窗口能装进单批预算的模型；后端**不支持**分块时（TensorRT-LLM 一类）无法靠分块
救场，改为把预算按窗口定容（`max_num_batched_tokens = max_model_len`）——预算是被
窗口定容的下界而不是上限，且它不参与延迟/吞吐估算，抬高它不改变分数与容量结论。
回归测试用不变量守住「关闭分块的候选必须预算 ≥ 模型窗口」（后端支持 / 不支持两种
都跑，窗口 2048/8192/32768 × 输入长/短），并用一个 2048 窗口的模型守住反方向
（不该无谓地打开分块）。

### 放宽容量余量不该让方案消失

`minimum_capacity_headroom` 是「留多少余量」的配置，允许写 0.0。但副本数是按它反推的
（吞吐与并发两个口径都要除以 `1 - headroom`），而 TTFT/ITL 只是评分阶段的事后过滤。
于是把 0.20 放宽到 0.0 会让反推的副本数**变少**、每副本并发变高、延迟变差，最后整条
组合被淘汰：scenario_1 流量放大 20 倍、单池 8 卡时，0.20 推荐 TP=1 / 8 副本（P95 TTFT
770ms，SLO 800ms）；改成 0.0 后副本数掉到 7、TTFT 涨到 864ms，工具报「无法生成任何
可行部署方案：40 个 TTFT 超 SLO」——而满足 SLO 的 8 副本就在同一个池里，放宽约束反而
把唯一的方案弄没了。现在延迟超 SLO 时先在池卡数与 `maximum_gpu_count` 允许的范围内
逐个加副本、重算延迟，取满足 SLO 的最小副本数，加满上限仍不满足才淘汰（此时诊断里的
「TTFT 超 SLO」才是真的——瓶颈在池/额度）。被抬高的副本数同时写进产物的
`Why this replicas`，否则读者会以为它仍由容量推导。回归测试守住三件事：加大后重新按
实际副本数计成本、只加到刚好够用（少一个副本就超 SLO）、池与额度两个上限都不能突破；
外加一条端到端用例直接断言「headroom 0.20 与 0.0 得到同一套推荐配置」。

### 两个字段描述同一张卡

`cluster.yaml` 的 GPU 池用两个字段描述同一张卡：`gpu_type`（如 `L40S-48GB`，
画像查表与 fp8 算力档位的 key）和 `memory_gb`（显存容量，`total <= memory_gb *
0.95` 这条硬约束、`max_num_seqs` 二分上界、显存余量的唯一依据）。复制一个池只改
其中一个字段是最常见的写法，而两个数字矛盾时，估算会同时使用**两块不同的卡**：
按 `memory_gb` 判「装得下」，却按 `gpu_type` 取吞吐 / 延迟。把 `L40S-48GB` 池的
`memory_gb` 留成 H800 的 80，报告就会给出一个乐观到不可能的显存余量，方案的每卡
峰值显存超真实卡一半以上，部署即 OOM——而终端与报告此前只字未提这两个数字互相
矛盾。现在型号名里能解析出容量（`(\d+)GB`）时逐一比对，不一致就在终端警告列到具
体池、在报告的显存余量处写明「装得下是另一块卡的结论」；名字不带容量（自研卡、
代号）时不猜。

### 建议本身也要算一遍额度

报告里每条建议都是让读者去动手做的事，所以「能不能做」得先算清楚。P99 端到端超
预算时的那句「加副本或换更快的池」就是反例：把集群改成 4 张卡（方案 replicas=1 ×
TP4 正好用满），同一页上方印着 `Total GPUs: 4`、`GPU Pool Capacity: 4 GPUs`，下方
仍建议加副本——池里一张余卡都没有，读者照做只会在下一次 plan 里拿回同一份方案。
现在报告与终端共用 `scale_out_allowance()`：先算 `replicas × TP × PP` 与
`min(池容量, maximum_gpu_count)` 的差，剩不下一个副本时改写成「加副本需要再 N 张
卡，池容量/`maximum_gpu_count` 只剩 M 张：请先扩池/抬高额度」，把当天真能做的
（换更快的池、确认预算该不该生效）与需要先改配置的分开。额度够时文案保持原样，
免得每个方案都挂一句额度说明。

同一把尺子也在 reconcile 侧：`kv_high_unactionable` 的文案原本固定写
「consider scaling out or moving to a larger-memory pool」，而池容量 4 卡、plan
为 `replicas=1 × TP4`（正好占满）时，报告同屏印着 `GPU Pool Capacity: 4 GPUs` 与
「consider scaling out」——再开一个副本要 4 张卡，池里一张都没有。现在
`decide_actions` 把 `gpu_footprint`（已用卡数 / 池容量 / 剩余 / 每副本卡数）写进
`analysis_summary`，输出层按「剩余 ≥ 每副本卡数」分档：够才把扩容列为可选路径，
不够就直说扩容不可行、只剩换更大显存池这一条。凡是建议里出现「扩容 / 加副本 /
加卡」，都要有同一处额度算术兜底。

### 缩容的代价要算全：KV 之外还有容量余量

缩容被 KV 高位拦下这件事有专门判定（`low_util_blocked_by_kv`），但缩容砍掉的不止是
单卡 KV 余量，还有**供给**：同样的规划流量压到 `replicas−1` 个副本上，容量余量按
`1 − (1 − headroom) × replicas/(replicas−1)` 塌陷。plan 之所以能出世，就是因为它
在某组 traffic 下越过了 `minimum_capacity_headroom`；把副本砍一半，同一组 traffic
下这条约束就不再成立。实测 2 副本、余量 21%（门槛 20%）、连续 6 窗 GPU 15% + KV
30% + 延迟正常，产物只有一行 `risk=low / confidence=0.70` 的缩容建议，读者看不到
执行后余量已变成 **−58%**（规划峰值下超载 1.58 倍）。

这里与 KV 那一档不同：低负载下的缩容本身是对的（real traffic 比规划小得多时省钱
就是目的），所以不拦动作，而是把投影写清楚并要求「用实测速率重跑 plan」。凡是
「建议本身会改变方案是否满足自己声明的约束」的场合，都要把改动后的数值算出来，
而不是只说改动方向。

### 「声明了但没人读」的约束 = 假约束

`backends.yaml` 里写着 `fp8 requires gpu_arch >= sm_89`，`BackendSpec.constraints`
的类型却是 `list[str]`：这行字只进了文档和报告，生成阶段从未读过它。后果不是「没提
醒」，而是**推荐出一个装不上的方案**——55B 模型在 A100（sm_80）80GB 上 bf16 放不下、
fp8 放得下，于是 plan 一本正经地推荐 `precision=fp8`，而 vLLM 在 sm_80 没有 fp8
kernel，引擎初始化就会失败。用户拿到的不是「估算偏乐观」，是「跑不起来」。

修法是把这条约束落成一张表（`estimator/gpu_arch.py`：H100/H800/H200→sm_90、
L40S/L40/L4→sm_89、A100/A800/A30→sm_80、A10→sm_86），在生成阶段按型号剪掉 fp8
权重与 fp8 KV，并把淘汰数并进无解信息（「4 个要求 fp8 但该 GPU 架构低于 sm_89」）。
两条边界值得记住：

- **型号未收录时不猜**（如 MI300X）：既不替用户判定「不支持」，也不假装校验过，
  每个未校验方面各告警一次「没有校验 fp8 权重精度 / fp8 KV cache 是否受支持」——沉默放行比误剪更糟，
  静默通过比两者都糟。两条 fp8 路径（权重精度、KV dtype）按 (型号, 方面) 分别去重，
  模型同时声明 bf16 与 fp8 时两个方面都会提示，只声明 bf16 时也不会漏掉 fp8 KV。
- **配置里的自由文本要标清哪些真被执行**：`docs/plan.md` 原来写「仅作文档化声明」，
  现在点名唯一被执行的表达式，避免读者以为 `tp * pp <= gpu_count` 之类也是靠这行
  文本生效的（它其实硬编码在生成阶段）。
- **文档示例本身也是一种输入**：`docs/plan.md` §7.1 的 backends 范例曾写着
  `speculative_decoding: false`，而 `features` 只接受候选生成器读取的
  `prefix_cache` / `chunked_prefill`（见「未建模取值拒绝」），照抄示例的第一条命令
  就报「不支持的 feature」。示例没人跑就等于没人维护，因此
  `test_docs_plan_backends_example_loads` 直接从文档抽出该代码块喂给
  `load_backends`：文档与 schema 一旦再次分叉，测试立刻失败。

**没有校准数据时先补画像，再谈扩容**：`runtime_profiles.yaml` 为空时不是「用默认值凑合算」而是配置错误（`profiles 不能为空：至少需要一条校准画像`）；画像存在但一条都匹配不上（gpu_type / backend / precision / tp 组合错），估算会回退到保守默认画像（confidence 0.3，吞吐只有实测的几分之一）。此时如果只报「无可行方案 + 淘汰分布」，处置动作会指向换池/加卡，而正确的动作是补齐校准数据——按默认画像买卡会系统性多买。因此 `ProfileLookup` 按查询组合（去重后，避免生成器与评分器各查一次导致翻倍）统计来源，无解且存在默认画像命中时，报错会追加「其中 N 个组合没有任何可用校准画像……请先补齐画像再判断该换池还是加卡」。

**同一个量只能有一处可配**：`minimum_quality_retention`（质量保持率）原本既在
`slo.yaml` 的 `constraints` 里生效，又在 `model.yaml` 的 `ModelSpec` 里存着一个同名
字段（代码注释自称「保留字段」，三个示例 model.yaml 也都写着它）。用户改 model.yaml
里的 0.99 完全不生效，真正决定剪枝的是 slo.yaml——`scenario_3` 两边还给出不同的值
（model 0.99、slo 0.98），于是「配置写了 0.99，系统按 0.98 放行」。这类哑字段比缺字段
更危险：它看着像生效了。现在该字段已从 `ModelSpec` 删除，写进 `model.yaml` 会在加载期
报「不支持的字段」，质量保持率只有 slo.yaml 一个入口。判据：任何配置项都要能回答
「改它会不会改变输出」，答不上来就不该存在；同一语义不允许两份配置各写一半。

**等价的物理配置必须同判**：`kv_cache_dtype: auto` 在 fp8 权重下就是 fp8 KV
（显存估算与评分去重都按此处理），但质量保持率曾只对显式 `fp8` 叠加 0.998 惩罚，
`auto` 按 0.995 判：阈值 0.994 时同一份物理配置显式写法被剪、auto 写法却保留。
现在先解析生效 KV dtype 再乘对应惩罚，`auto` 跟随权重精度与显式写法同判；
并且 planner 与 reconcile 共用 `combined_quality_retention`（权重精度 × 生效/目标 KV
dtype）：reconcile 切 fp8 KV 的预防性门禁与并发下限兜底若只比 KV 单项 0.998，会放行
fp8 权重 + fp16 KV（0.995，阈值 0.995 时合法）切成合并 0.99301 的违约配置——统计口径
必须同时覆盖「同一配置的两种写法」与「同一约束的两个执行点」。

**配置文件不能承诺不会被执行的字段**：`BackendSpec.default_args` 自称「后端默认启动
参数」，三个示例 backends.yaml 与文档示例里都写着 `disable-log-requests: true`、
`chunked-prefill-size: 8192` 这类真实的下游 flag。但 AutoPilot 只输出部署方案的
**参数建议**，不生成启动命令，`src` 中没有任何代码读取该字段——运维把 logging 关掉、
把 chunked prefill 调大之后，产物里既没有这些参数、也没有「已被忽略」的提示，最坏
情况是以为噪声和显存行为已经按预期调整。这与「哑字段」是同一类问题：字段存在本身
就是承诺。该字段已删除，写进 backends.yaml 会在加载期报「不支持的字段」；需要描述
后端能力的部分留在 `features`（会被候选生成器读取）。判据：字段的名字若暗示某个
副作用（生效、透传、下发），必须有代码真的制造这个副作用，否则删掉并让报错说清楚。

**字段存在还不够，取值也必须是代码真的区分过的**：`ModelSpec.architecture` 是自由
字符串，默认 `decoder_only`，三个示例 model.yaml 与文档都这么写。把某个模型的
`architecture` 改成 `moe` 或 `encoder_decoder`，加载期一声不响，产出的 plan 与
`decoder_only` **逐字节相同**（实测 `diff -r` 退出码 0）——因为 KV cache 按
「2 × num_layers × num_kv_heads × head_dim」、权重按 `param_count` 估算，两处都是
decoder-only 专用公式，代码里没有任何地方看这个字段。对 MoE 模型（专家并行、激活
参数远小于总参数）和 encoder-decoder（只有 decoder 层留 KV），这份方案是错的，却
看不出错。现在只接受 `decoder_only`，其他取值在加载期报「不支持的架构: moe, 可选:
['decoder_only']（KV cache 与权重估算均按 decoder-only 建模）」。判据与哑字段同：
字段的取值集合必须是代码真的实现过的集合；只实现一种取值时就写死一种，把「暂不
支持」变成加载期的错误，而不是运行期的静默错误答案。

**校验不了的输入不能只进不出**：`backends.yaml` 的 `version: ">=0.6.0"` 是运维写的
版本下限，但 AutoPilot 拿不到实际部署的后端版本，无从校验。此前它既不参与任何判断、
也不出现在任何产物里（`grep version outputs/` 为空），却是 prefix cache / chunked
prefill 能力假设的成立前提：真实后端旧于声明下限时，估算里的「前缀缓存省了一份
prefill、chunked prefill 拉高吞吐」全部失效，报告里一个字都不会提。现在把方案实际
用到的后端逐条写进 `## Unverified Assumptions`（`vllm >=0.6.0, sglang >=0.4.0 …
declared, not verified`）。同时删掉了 `version` 的默认值 `">=0.1.0"`——默认值等于
替用户凭空声明一个从未校验过的版本，未声明就不该有这条假设。判据：字段若无法被
校验，就必须在产物里显式标注「未校验」，否则沉默会被读成「已通过」。

**自由映射的键也是取值，同样要在边界收窄**：`BackendSpec.features` 是
`dict[str, bool]`，候选生成器只读 `prefix_cache` 与 `chunked_prefill`，但字段本身
不限制键名。把 `prefix_cache` 拼成 `prefix_cach`，加载期一声不响，`features.get(
"prefix_cach", False)` 返回 False，方案里就少了前缀缓存——实测 `enable_prefix_cache`
由 true 变成 false，决策理由还写着「当前后端未声明支持 Prefix Cache」，看上去像
后端能力不足，其实是自己拼错了。三个示例里还写着 `cuda_graph: true`，代码里同样
没有读取点（CUDA graph 开销是无条件计入估算的），写 false 也不会改变任何数字。
现在 `features` 只接受这两个键，其余（含拼写偏差与未实现的键）在加载期报「不支持的
feature: ['cuda_graph'], 可选: ['chunked_prefill', 'prefix_cache']」。判据：字典类型
的配置项必须给出键的允许集合，`extra="forbid"` 只挡字段名，挡不住字典里的键。

**超出能力的输入被截断时，必须声明剩下的是什么**：候选生成器把 KV cache 的上下文
长度取 `min(P99 input + P99 output, max_model_len)`。当 P99 请求比上下文窗口更长时，
这个 `min` 会静默把超出的部分截掉：真实后端对这类请求要么截断、要么直接拒绝，也就
是说 trace 里有一部分流量根本跑不完一轮，但报告、yaml、日志里一个字都不提，容量与
延迟估算被当成「全量流量」的结论。现在 Workload Summary 里显式告警：`P99 input +
P99 output = 5465 tokens > max_model_len = 4096`，说明这些请求无法一次服务完、
下面的延迟/吞吐与 KV 估算只对装得下的流量成立（KV 按窗口封顶）。判据：估算里任何
`min`/`max`/`clamp` 把用户输入压回模型能力范围内时，产物必须写明「被压掉的是什么、
结论的适用范围随之缩小」，否则读者会把局部结论当全局结论。

**闭环的另一半是先对账「输入还在不在有效期内」**：plan 的容量、延迟、副本数全都由
`traffic.jsonl` 分析出的速率决定，但闭环此前只看延迟信号——示例场景 1 规划峰值
0.5 RPS，telemetry 实测 21 RPS（42 倍），report 只输出「扩到 2 副本」，读者会把这
当成该方案的容量上限，实际连量级都不对，扩多少都没意义。现在方案里记录
`planned_avg_rps` / `planned_peak_rps`，reconcile 拿 telemetry 峰值与规划峰值比较，
超过 2 倍（`LOAD_BEYOND_PLAN_FACTOR`）就在 `Telemetry Analysis Summary` 里告警：
观测速率是规划的多少倍、方案的容量与延迟都来自那个速率、因此违反意味着输入过期，
应拿真实 trace 重跑 `plan`。旧 plan 缺这两个字段时不做比较。判据：闭环控制器每一次
「该扩/该缩」的判断都建立在某个负载假设上，必须能验证这个假设仍然成立，否则控制器
会稳定地把错误前提下的结论输出成建议。

**输入结构性缺失在边界就拒绝**：`cluster.yaml` 里 `gpu_pools: []` 与空 `profiles` 同类——能通过字段校验，但候选空间从第一步就是空的。此时淘汰分布各项全为 0，报错只有「无法生成任何可行部署方案」，运维会去放宽 SLO 或加显存，而该做的是补一个 GPU 池。因此 `ClusterSpec` 直接拒绝空列表（`gpu_pools 不能为空：至少需要一个 GPU 资源池`）。另一个零组合路径是「模型与后端的 `supported_precisions` 无交集」或「后端 `tp_values`/`pp_values` 与模型 `num_kv_heads`/`num_layers` 全不兼容」——这类组合必须在输入里改，因此当 `diagnostics.considered == 0` 时，无解报错追加「候选空间为空：……请检查 supported_precisions 是否有交集、tp_values/pp_values 是否与 num_kv_heads/num_layers 兼容」。同一原则也适用于 `ModelSpec.supported_precisions: []`：逐项取值校验会放行空列表，但「模型精度 ∩ 后端精度」恒为空，plan 阶段只报无可行方案；现与 backend/cluster/profiles 一致在加载期拒绝并说明至少声明一种精度。重复取值同样在加载期拒绝（模型/后端的 `supported_precisions`、`supported_kv_cache_dtypes`、`tp_values`、`pp_values`）：候选生成器按列表直接穷举，`tp_values: [1,2,2]` 这类配置会产出完全相同候选并挤占 top-3 备选名额。

**样本不足时不许报「稳定」**：`reconcile` 的趋势用前后两段均值比较（比值 > 1.15 升、< 0.85 降），这个比较在窗口数 < 3 时没有意义——1 个窗口切不出前后两段，2 个窗口各段只有 1 个点。此前的实现让 `_trend` 在样本不足时返回 `stable`，`decision_log.md` 于是写着 `trend=stable`，与同文件里「未达确认阈值不代表部署健康」的声明自相矛盾。现在样本不足返回 `unknown`，报告写 `trend=unknown` 并说明「a trend needs at least 3 windows」；分析字典里缺 `trend` 字段时兜底也是 `unknown`。阈值取 `MIN_TREND_SAMPLES`（analyzer 与 reporter 同源），避免两边各写一个数字。

---

## 7. 优化目标是否清晰且可配置

**配置方式**：SLO YAML 文件中定义：

```yaml
objective:
  primary: minimize_hourly_cost  # 或 maximize_goodput
  secondary: maximize_goodput
```

**权重映射**：

| 目标 | cost | headroom | latency | confidence |
|------|------|----------|---------|------------|
| minimize_hourly_cost | 0.5 | 0.2 | 0.2 | 0.1 |
| maximize_goodput | 0.2 | 0.3 | 0.4 | 0.1 |

**扩展性**：新增优化目标只需在 scorer 中添加一组权重。评分函数结构不变：
```
final_score = Σ(weight_i × score_i)
```

---

## 8. 数据缺失时的处理是否合理

**Profile Lookup 四级降级**：

| 级别 | 条件 | 置信度 | 处理方式 |
|------|------|--------|----------|
| 精确匹配 | GPU + 后端 + 精度 + TP 完全匹配 | 1.0 | 直接使用 profile 数据 |
| TP 插值 | 同 GPU/后端/精度，不同 TP | 0.7 | 两侧都有实测档位时线性插值（通信惩罚按拓扑取两档较大值）；只有单档 profile 或目标 TP 超出实测范围时，按 TP 比例缩放最近档位 |
| 跨 GPU 缩放 | 不同 GPU 类型 | 0.5 | 同 backend+precision 下取 TP 最接近的 profile（并列取吞吐最低者）先按 TP 缩放，再叠加 0.8× 吞吐惩罚与 1.2× 延迟惩罚；结果再按「不得优于同卡已实测档位」封顶（吞吐取两者较小、延迟取两者较大、runtime 开销取两者较大，实测档位先按 TP 缩放到目标 TP），报告会标注数字来自其他 GPU 类型 |
| 默认值 | 无相关 profile | 0.3 | 保守假设（TTFT=300ms, ITL=30ms）|

**保守性原则**：
- 跨 GPU 缩放：先按目标 TP 相对基准 profile 缩放，再叠加 0.8× 惩罚（假设未知 GPU 性能较差）；避免不同目标 TP 得到相同吞吐
- 跨 GPU 缩放封顶：估算结果不得优于目标 GPU 自身已实测的最优档位——统一折扣并不知道目标卡比基准卡强还是弱，查询 L40S-48GB/vllm/bf16 曾得到 19200 tok/s、TTFT 180ms，反而优于同卡实测 fp8 的 15000 tok/s、250ms（bf16 比 fp8 更快在物理上不可能），会让 bf16 在排序中胜出同时多占显存
- 低置信度方案在评分中被 confidence 权重惩罚
- 决策报告对低置信度方案标注更强的验证建议

**降级告警聚合成一条**：每个 (gpu_type, backend, precision, tp) 组合降级都要提示，
但逐组合打 WARNING 时，示例场景首跑就会刷出 16 行同一件事（缺的是哪几条画像反而看不出来）。
现在逐组合明细走 DEBUG（`-vv` 可查），`plan_workflow` 结束时打**一条**汇总：
「profile 覆盖不足：N 个 (gpu_type, backend, precision, tp) 组合没有校准画像（跨 GPU 缩放 x 个、保守默认值 y 个；涉及 z 种 gpu/backend/precision）……请补齐 runtime_profiles.yaml，例如
H800-80GB/sglang/fp8」；示例条数有上限（`MAX_DEGRADED_SAMPLES`），缺得再多也不会重新变成刷屏。
TP 插值（confidence 0.7）不计入告警——同卡同配置的 TP 外推属于正常路径，置信度已在报告 Confidence 一节可见。

**终端摘要必须带置信度**：`plan` 的终端摘要此前只有 `score`，而置信度只写在
`decision_report.md` 里。1.0（精确匹配）与 0.3（保守默认）的方案在终端看起来同样权威，
按后者下单可能买错卡数。现在摘要固定输出「推荐方案置信度: 0.50（画像来自其他 GPU 类型的
实测值按保守系数缩放；估算依据见决策报告 Confidence 一节，上线前请在目标卡压测验证）」；
分档阈值（0.8/0.6/0.4）由 `plan_reporter.confidence_level` 统一提供，报告与 CLI 共用一份，
避免两处各写一遍后对同一方案给出不同档位。

**加重症状的建议等于没建议**：扩容撞到卡数上限时会升级为「TP 减半」，但权重与 KV
都按 1/tp 切分，TP 减半令每卡显存约翻倍——当前占用 80% 时减半后约 160%，必然 OOM，
而 OOM 恰恰是触发扩容的症状。因此用 `1 - estimated_memory_headroom` 估算当前占用，
超过 50% 就不给 `change_tp`，改建议换更大显存的池并写明当前占用百分比；旧产物缺
显存字段（默认 0）时无法判断，按「未知即不阻断」保留原建议，不静默改口径。

**在本轮流量下判否，而不是在规划假设下判否**：`estimated_memory_headroom` 是生成
方案那一刻的估计，而触发扩容的流量本来就没被算进那个估计——所以它天然偏乐观。
实测踩过：plan 估计只占 40%（减半后 80%，看似可行），但观测 KV 利用率已达 92%，
于是报告一边告警「KV 利用率持续偏高（均值 92%）」，一边建议 TP 4→2 让每卡 KV 需求
翻倍到 184%。两个判据（plan 快照 / 观测 `avg_kv`）必须取**更保守者**，观测值超过
50% 就一律改建议换更大显存的池，理由里写清是 `observed KV cache utilization 92%`
还是 `per-GPU memory already 80% used (plan estimate)`——读者要能分清这是实测还是
估计。

**默认值 0 不等于「字段缺失」，别把合法的 0 当未知**：`estimated_memory_headroom` 在
新产物里是 `max(0, ...)`，峰值恰好等于单卡显存时它就是 0.0（已占满 100%）。旧代码用
`peak <= 0 or headroom <= 0` 判断「旧产物缺字段」，把 100% 占用也归进「未知即不阻断」：
实测 peak=80GB、headroom=0、观测 KV 仅 30%、池 8 卡已满时，仍建议 `change_tp 4→2`，
而每卡显存翻倍到 160GB 必然 OOM。现在只用 `peak <= 0` 标记字段缺失（旧产物两个字段
一起缺失），headroom=0 按 100% 占用判否。**用哨兵值表达「未知」前，先确认该字段的合法
取值域是否包含这个哨兵值；若包含，就必须另找一个不可能取到的哨兵（如配套字段 <=0）。**
同一个坑也出现在容量余量：`estimated_capacity_headroom > 0` 会跳过合法的 0
（`minimum_capacity_headroom=0` 且容量刚好打平），缩到 1 副本后余量从 0% 塌到 −100%
却不置 `scale_down_capacity_shortfall`；现在配合新产物必有的 `planned_avg_rps`/
`planned_peak_rps` 判断估计值是否存在，compat 旧产物（三个字段同时缺失）仍保持安静。

**运维要从日志算出卡数**：`Current Deployment` 必须给全 GPU 池/后端/副本/TP/**PP**/
精度/并发以及**池容量**。总卡数 = 副本 × TP × PP，而扩容上限取「GPU 预算 / 池容量」
较小者——只写副本与 TP 时，读者既算不出当前占用，也无法判断建议的扩容在池里放不放
得下。旧产物缺 `gpu_pool_capacity` 时不写该行（不臆造），其余字段仍照常输出。

**「用满上限」不等于「已经超上限」**：扩容撞上限时理由写 `scaled to GPU budget
(8/4 GPUs used)`，读者会读成「8 个里用了 8 个」，看不出部署本身已经超出预算（预算
被下调、或实际部署与 plan 不一致），`scaled to ...` 还暗示扩容发生过。N > M 一律改写
为 `the deployment already uses 8 GPUs, above the GPU budget of 4`：超预算是一个要立
即处置的合规问题，不能被措辞掩盖。若同时因减半 TP 会 OOM 而改建议换池，必须补一句
「换池只换卡型不改卡数，预算本身要调」——否则读者会以为换池顺带解决了超预算。

**判定的阈值必须与结论同屏**：reconcile 会输出「TTFT SLO 连续 3 个窗口违反」这类
判定，但同一份 telemetry 在快照 800ms 与显式 `--slo` 2000ms 下结论完全相反。因此
CLI 与 `decision_log.md` 固定输出 `p95 TTFT ≤ X ms / p95 ITL ≤ Y ms` 及来源
（explicit `--slo` / plan 快照 / 内置默认），`analysis_summary.slo_thresholds`
记录生效数值，`slo_source=default` 时再叠加「阈值可能不成立」的告警。只写「违反
SLO」而不写阈值，等于让读者无法复核结论。

**不必填的参数就别标必填**：`plan --dry-run` 的语义是「不写入任何文件」，但
`--output` 一直是 `required=True`：用户想先看一眼推荐方案，也得先编一个输出目录，
还会怀疑它是否会被创建或覆盖（实际 dry-run 分支根本不碰这个路径）。判据：参数的
必填性要和它真正被使用的条件一致——dry-run 下 `--output` 既不读也不写，就不该拦人；
反过来，非 dry-run 缺它时必须在**加载与计算之前**报「缺少 --output，或改用
--dry-run」，而不是先算十几秒再在 `mkdir` 处抛一个 `TypeError: None is not a path`。
顺带把「无法写入却仍接受参数」的静默路径堵掉：`plan_workflow(write_output=True,
output_dir=None)` 现在直接报 `ValueError`，而不是让缺省值一路穿到文件系统调用。

**窗口级信号该看「当下」就别用全程均值**：KV 临界分支原本拿全窗口均值比 0.95，
KV 从 55% 一路爬到 98% 时均值只有 62%——最该处置的当下状态被历史平均掉了，CLI 输出
「无需调整：当前部署在可接受范围内」，而同一份报告同屏印着 `KV cache utilization:
avg=64%, max=98%`。读者看到 max 却被告知健康，下一个窗口 OOM 时没人会认为是模型
判断错。判据：**预防 OOM 的信号判据必须是「现在」**（最近一个窗口），而「长期占用
偏高 → 切 fp8」这类预防性优化继续用均值，两者的时间尺度本来就不同；也不要反过来
换成 `max`——几小时前偶然冲到 96% 会让系统永久告警，等于把「此刻危险」换成「曾经
危险」。理由文案要带上判据本身（`98% in the latest window`），否则读者无法复核这个
动作是按哪个窗口给出的。

**承诺要对最坏时刻成立，估算分母就得是那个时刻的负载**：`estimated_concurrency` 由
`avg_rps` 推出，容量余量却按 `peak_rps` 算——同一份产物里两个负载口径，延迟自然被系统性
低估。实测（平均 8.3 并发、峰值 66.1 并发的 trace）：旧实现推荐 TP=4×2 副本，按平均并发
算出 P95 TTFT 174ms、判定「在 SLO 内」；可峰值时每副本并发 33 > 批量上限 16，要排 3 轮、
批内负载系数 1.6，实际约 835ms，超了 800ms 的 SLO。修复后按 `peak_concurrency`（= peak_rps
× 同一 Little's law 系数）估算，该方案被淘汰，改推 TP=1×5 副本：TTFT 431ms、$17.5/h——
既守住峰值 SLO 又便宜 60%。判据：**SLO/可用性这类承诺要覆盖最坏时刻，平均值只能用来算
成本**；报告里凡是「在 SLO 内」旁边只出现平均负载，就该把它当成乐观值读。

**「峰值显存」写的是典型负载，别让读者当最坏情况读**：KV cache 的 `context_length`
取 `min(P99 input + P99 output, max_model_len)`，于是 `estimated_peak_memory_per_gpu_gb`
只是观测负载下的峰值。报告里只有「KV cache per token: 131072 bytes」和「峰值显存
56.5 GB、显存余量 29%」，把两个数字连起来的上下文长度只存在于代码里：读者既算不出
这个峰值对应多长的请求，也就看不到「几条 32k 请求就能把余量吃光」——按 32768 重算，
单序列 KV 是假设值的 6 倍。判据：**凡是标着「峰值/上界」的数字，都要连同取样口径
一起输出**，口径比数字更接近真相（每 token 字节数谁都能乘，乘错的是窗口长度）。现在
方案记录 `kv_sizing_context_tokens`，报告在数字旁写出该长度、在它小于 `max_model_len`
时告警「显存余量不是最坏情况上界」，`## Unverified Assumptions` 再声明一次；反过来，
真按 `max_model_len` 预留时要说明这是为长上下文付的显存，两者不能都含糊。

**「局部覆盖」不能是真假混排的合并**：`reconcile --slo` 曾经是整体替换——只要给了
文件，没写出来的字段就退回内置默认，plan 快照里的值被丢弃。一份只改 `p95_ttft_ms`
的文件因此把 ITL 从快照的 30ms 悄悄改成 45ms，实测 40ms 的真实违反被判成「在可接受
范围内」，扩容建议直接消失；产物却只写「来源：显式 --slo 文件」，看不出 ITL 是假设值。
现在按字段合并（文件 > 快照 > 内置默认），`analysis_summary.slo_threshold_sources`
逐字段记录来源，终端与 `decision_log.md` 单独列出继承的阈值。判据：当「覆盖」由多字段
组成而用户只写其中一部分时，其余字段的取值必须来自最近一层可信来源并标明出处；把
「没写」当成「重置为默认值」，等于让一次局部修改静默撤销其他配置。

**「默认值」不是「声明值」**：`SloConstraints` 给每个字段都配了默认，于是「没写」
和「写成默认值」在产物里长得一模一样——报告一律写 `SLO: P95 TTFT ≤ 800ms`，读者
会当成自己声明的目标。实际后果分两头：真实 SLO 更宽松（如 2000ms）时方案按 800ms
过滤，过度预留、多买卡；更严格（如 300ms）时推荐方案本身就不达标，而报告仍在逐项
自夸「已满足」。判据：凡是「缺省即生效」的字段，输出时必须能区分「用户写的」与
「我替你填的」——`model_fields_set` 就是这条边界，报告里给一行
`Assumed from built-in defaults`，终端给一行 `⚠️ slo.yaml 未声明 …`。三个示例场景
六项齐全，所以这处缺失在 golden 产物里看不出来，只能靠构造局部 SLO 去测。

**这条边界必须跨进程传下去**：`plan` 在内存里知道哪几项是默认值，但它只把
`slo_snapshot` 写进 `deployment_plan.yaml`，数值一旦落盘就再也看不出出处。随后
`reconcile --plan`（不带 `--slo`）把 45ms 标成「来源：plan 快照（deployment_plan.yaml）」，
读者看到的是一个从未有人声明、却被当作目标的阈值，据此判定的违反和扩容建议都不成立。
现在产物流水线多带一个字段 `slo_assumed_constraints`（只列未声明的字段名），reconcile
逐字段来源区分 `snapshot` 与 `snapshot_assumed`，后者在终端与 `decision_log.md` 都按
告警输出。判据：任何「来源/口径」信息如果只存在于生成阶段的终端里，消费阶段就会重新
退化成「值等于声明」；要么写进产物，要么消费阶段无从判断。旧产物缺这个键时按
`snapshot` 兜底，不能反向推断成「全部声明过」。

**告警升级要按「实际展示/判定用到的阈值」判据，不能看全部字段**：`decision_log.md`
判断要不要把 `Thresholds not set by --slo` 从 ℹ️ 升级成 ⚠️「内置默认从未声明」时，
曾遍历 `slo_threshold_sources` 全部字段。但 `slo.yaml` 通常只声明 TTFT/ITL，未写的
`maximum_gpu_count`、`minimum_capacity_headroom` 等在快照里都是 `snapshot_assumed`；
即使继承展示的 ITL 明确是用户声明过的 `snapshot`，报告也会升级成告警并让用户补全
`slo.yaml` 重跑 `plan`，而同一轮终端只给普通 ℹ️ 提示——同一份阈值来源数据，两处
结论互相矛盾。现报告与 CLI 都只检查实际列出的继承阈值来源。判据：告警级别必须由
它所指控的那几个条目决定，不能用无关字段的背景状态把已声明的值也打成假设值。

**「降级」必须区分「没有」和「读不出来」**：跨周期状态 `reconcile_state.json` 被写坏
（截断、非 UTF-8、字段被改成字符串、顶层不是对象）时，早期实现和「首次运行还没有
状态文件」一样返回 `None`。但两者后果完全不同：前者丢掉的是防震荡历史，本轮冷却期
不生效，上一次刚执行的扩容会被立刻重复，而终端与产物都显示成「首次调整」。判据：
同一段降级代码若同时覆盖「正常缺失」与「数据损坏」，调用方就拿不到披露所需的证据——
把返回值改成 `(值, 丢弃原因)`，原因进 `analysis_summary`，CLI 与 `decision_log.md`
各印一行；顺带把产物里那条「冷却期生效」的自我表扬改写成「本轮不生效」。

**损坏判定不能靠 `int()` 的宽容转换**：同一份损坏状态里写 `"last_action_window": "12345"`、
`12345.7` 或 `false` 时，`int(value)` 会把它们悄悄变成整数（`false` → 0，冷却期像从来
没生效），于是字段类型被改过却仍被当成有效历史。JSON 整数解析出来就是 `int`，应显式
排除 `bool` 并要求 `isinstance(value, int)`，不符合一律归 `invalid_window` 披露。

**测不出来的量必须说成假设**：RPS = 请求数 / 观测跨度，跨度由 trace 的时间戳推出。
若全部记录时间戳相同（按秒/窗口粒度导出的 trace、导出重试只剩一行、或只有一条记录），
跨度为 0，只能退化为「记录数 / 1 秒」。这个口径会把 N 条同刻请求读成 N rps：真实
跨度若是 1 小时，容量/卡数/成本被高估几个数量级，甚至直接判「无可行方案」。
因此 `WorkloadSummary.rps_span_unknown` 标记该情形，`decision_report.md` 固定输出
`⚠️ RPS basis is assumed, not measured`，明确写出「按 1 秒跨度假设、值等于记录数」、
影响范围（容量/GPU 数/成本被高估）和补救动作（用带真实时间戳的 trace 重新导出）。
判断标准是「这句话读者会不会当成实测值」，而不是「代码有没有除零」。

**「几乎为零」与「零」是同一个问题**：修完零跨度之后，跨度 1ms 的 trace 仍然照旧
除以毫秒得到 2000 RPS（2 条请求 / 0.001s），plan 把 73 个组合全判成「TTFT 超 SLO」，
最后输出「无法生成任何可行部署方案，请加卡/换池」——真实原因只是 trace 太短，RPS
根本不可测。因此判定条件从「跨度 == 0」放宽为「跨度 < `MIN_MEASURABLE_SPAN_MS`
（1000ms）」，与零跨度同样退化为「记录数 / 1 秒」并打 `rps_span_unknown` 标记；修复
后同一份输入得到 2 RPS 的正常方案，并附带 `RPS basis is assumed, not measured`。
判据：除法里的分母若由用户数据推导，就要问「分母小到什么程度时这个商失去意义」，
把可测量的下限写成常量，而不是只挡除零。

**同一个假设要出现在读者真正会看的每一处**：`rps_span_unknown` 先在
`decision_report.md` 里声明，但报告是无解时**读不到**、正常时也常被跳过的那份产物。
50 条同刻记录会被读成 50 req/s，94 个组合里 80 个「TTFT 超 SLO」，报错只写
「显存放不下 / 请先补齐画像」——句句都把运维推向加卡、换池、补画像，而真正该做的
只是换一份跨度足够的 traffic；有解时终端摘要又只给 score 与置信度，3 条同刻记录
算出的 3 req/s 读起来和实测吞吐一样权威。现在两条路径都补上：无解报错里接一句
「观测跨度不足 1 秒、速率按记录数 / 1 秒假设、容量与 SLO 结论可能被高估」，
终端摘要里也固定打印该假设。判据：一个假设如果会改变结论的方向（这里是从「加卡」
变成「重新采样」），它就不能只写在详细产物里。

**达不到的阈值要在输入边界拦住**：`minimum_capacity_headroom` 是「预留比例」，容量余量
`(capacity - demand) / capacity` 只要有流量就严格小于 1，因此取 `1.0` 等于要求目标利用率
为 0——任何 trace 都无解。此前该值被 `le=1` 放行，结果 46 个组合全被判「容量余量低于
下限」，CLI 只输出「无法生成任何可行部署方案：… 46 个容量余量低于下限」，读起来像「集群
太小，请加卡/换池」，而真正要改的是 SLO 里这个永远达不到的比例（实测 8×H800 + scenario_1：
换成 `1.0` 立即进入该报错）。现在改为在 `SloConstraints` 的校验器里拒绝 `>= 1.0`，消息直接
给出「请改成 0.2~0.5 这类可达的预留比例」；候选生成器里那个「`min_headroom >= 1.0` 时不做
要求、交由评分阶段淘汰」的分支随之成为不可达代码并删除。判据：一个字段若存在「取值合法但
数学上不可能满足」的区间，坏消息迟早会以别的形式（集群太小/模型太大）冒出来，应在加载期
指名该字段。

**「默认值」一旦写两份就会分叉**：内置 SLO 阈值此前有两套——`SloConstraints`
的字段默认值 1000/50，而 reconcile 在既无 `--slo` 又无 plan 快照时回退到 800/45，
同时 CLI 与报告文案把 800/45 说成「内置默认阈值」。后果不是立刻报错，而是同一句
话在不同入口指代不同数值：写 `objective` + `constraints: {}` 的配置文件静默拿到
1000/50，什么都不写反而更严格（800/45）。现在 `models/slo.py` 的
`DEFAULT_P95_TTFT_MS` / `DEFAULT_P95_ITL_MS` 是唯一来源，`SloConstraints` 默认值、
reconcile 回退、CLI/报告文案全部引用它；回归用 `load_slo`（部分配置）与
`generate_reconcile_report`（无 SLO 告警文案）两端夹住，任一侧改写数值都会失败。
判据：凡是用户可见文案里出现的数字，都必须能在代码里找到唯一的定义处，否则早晚
会有一处忘了改。

**喂给配置的假设必须写在配置旁边**：并发（`estimated_concurrency`）是用 Little 定律
`λ × W` 推的，其中 `W = output×20ms + input×0.5ms` 完全是假设值，没有任何一台 GPU
的实测依据；而它不只用于展示——`max_num_seqs` 直接取「并发 × 1.5」。此前报告只写
`Estimated concurrency: 1.1`，`## Unverified Assumptions` 也没提服务时间，读者会把它
当成实测并发，并顺带信任由它推出的批量上限。现在两个常量收敛为单一来源
（`ASSUMED_DECODE_MS_PER_TOKEN` / `ASSUMED_PREFILL_MS_PER_TOKEN`），报告在数字行内
写明「assumed … not a measurement」，并在假设清单里说明它同时决定 `max_num_seqs`、
真实单 token 延迟更高时所需并发与批量都偏大（报告值偏小）。判据同前一条：看这个数字
会不会被拿去落地配置，而不是看它出现在报告的哪一节。

**输入错误必须能定位**：外部输入（model/cluster/backends/runtime_profiles/slo/deployment_plan 与
traffic/telemetry）的字段校验失败统一转成 `InputLoadError`，消息形如
`Telemetry 数据 字段校验失败: /path/telemetry.jsonl:3: p95_ttft_ms: 缺少必填字段; ...`——
指出是哪个文件、JSONL 还指出第几行，单次最多列 3 处并汇总总条数。原因按 pydantic 的错误**类型**
翻译并带回 ctx 里的边界值（`gpu_utilization: 应小于等于 1.0`、`input_tokens: 应为整数（无法解析）`、
`priority: 取值必须是 'interactive', 'batch' 或 'background' 之一`），自定义校验器的中文原因会去掉
pydantic 的 `Value error, ` 前缀；未收录的错误类型保留原文而不是吞成空串。
直接把 pydantic 的 `ValidationError` 抛出去（`Field required [type=missing,
input_value=...] For further information visit https://errors.pydantic.dev/...`）时既没有
文件名也没有行号，上千行遥测里无从下手；只译「缺少必填字段」而把越界/类型错误留成英文，则会让
中文报错里混着 `Input should be greater than or equal to 0` 这类无法直接执行的句子。

**时间戳在模型边界校验**：`TelemetryRecord.timestamp` 必须是可解析的 ISO 8601——
窗口序号（`reconciler.state.window_index`）与「连续窗口」判定全靠它换算。此前它是裸 `str`，
格式错误要等到加载后排序阶段才暴露，报错只有文件路径没有行号；现在统一走字段校验器，
消息带行号（`... telemetry.jsonl:2: timestamp: 时间戳不是合法的 ISO 8601 时间: '01/02/2026'`）。

---

## 9. 闭环控制是否安全，是否会产生配置震荡

**四重防震荡机制**：

### 连续窗口确认
- 扩容：需要连续 **3** 个窗口（15 分钟）违反
- 缩容：需要连续 **5** 个窗口（25 分钟）低利用率
- 单次波动不触发任何操作

### 非对称阈值
- 扩容门槛低（3 窗口）：SLO 违反的用户影响大
- 缩容门槛高（5 窗口）：误缩容的恢复成本大于轻微过配

### Cooldown 冷却期
- 任何操作后强制 3 窗口（15 分钟）冷却
- 冷却期内无论信号多强均不允许新操作
- 让上一次操作有时间生效

### 单次单操作
- 即使检测到多个信号，每个 reconcile 周期只输出一个操作
- 更容易归因每次变更的效果
- 避免冲突调整叠加

**中断重置**：如果连续违反序列中间出现一个正常窗口，计数器归零重新开始。

**「没有自动手段」必须是对候选列表的判断，不是对单个分支的判断**：`kv_high_unactionable`
原本在生成「KV 偏高」候选时就置位（条件只是「生效 KV dtype 已是最低占用」），此时同
一批 telemetry 里 KV 96% 还会触发 KV 临界分支给出 `max_num_seqs 128 → 96`——这条建议
本身就会降低 KV 占用，可日志却在 `## Unresolved Signals` 里写
`no automated relief available` 并建议人工扩容，同一份报告自相矛盾。现在该标记改在
候选列表成型后判定：只要存在任一真正降显存的建议（降批量、扩副本、切更低占用 KV
dtype、换更大显存池）就不置位；缩容与减半 TP 会抬高单卡占用，不算缓解。同类判定都
应遵守这条：先收集全部候选，再下「做不到」的结论。

**可选字段要走 `is not None`，不能靠 `.get(key, 默认值)`**：`planned_avg_rps` /
`planned_peak_rps` 在 schema 里都是 `float | None`，手写或精简过的 plan 只留峰值时，
`beyond.get('planned_avg_rps', 0)` 会返回 `None`（键存在、值为 None，默认值不生效），
`f"{None:.2f}"` 直接抛 `TypeError: unsupported format string passed to
NoneType.__format__`，reconcile 以裸 traceback 收场、一个产物都不落。同一个键在报告
开头的 `Telemetry Analysis Summary` 里早已按「可为 None」写成条件分支，两处口径必须
一致：缺均值就只报峰值。判据：字段在 schema 里可选，读取处就必须处理 None——尤其不
能因为「我们的 planner 总是写这两个字段」而假定它有值。

**「已是最低占用」是对 dtype 的判断，被约束拦下时就不是**：`kv_high_unactionable` 的
两处文案都断言「生效的 KV dtype 已是最低占用」，可它此前只看「候选为空」。实测
`minimum_quality_retention: 0.999` 让 planner 只能推荐 bf16（2 字节/token），KV 持续
92% 时切 fp8 被同一约束拦下、候选为空，于是 `kv_dtype_quality_blocked` 与
`kv_high_unactionable` 同时置位：终端先印「已是最低占用，无自动可执行的缓解手段：请
人工评估扩容或更换更大显存的 GPU 池」，紧接着又印「切 fp8 被质量约束拦下」，两条建议
（放宽约束 / 买卡）互相排斥，而真正的原因只是那条用户自己声明的约束——放宽它就能把
KV 减半。现在质量拦截时只保留专属披露键。判据：一个标记的文案若断言了具体原因，判据
就必须包含那个原因，不能只断言「没找到办法」。

**闭环里的每个「下限」都要和规划器同源**：OOM 分支原本把 max_num_seqs 下限写成 8，
而规划器的下限是 `MIN_MAX_NUM_SEQS = 16`（低于它单副本吞吐过低，不如换 TP/PP 或加卡）。
规划器永远不会产出 9，于是真实序列是 OOM→降到 9→下一轮 plan 抬回 ≥16→再 OOM，闭环
自己制造震荡；同一引擎的 KV 临界分支在同样情形下则升级为降 KV 精度/换池，两条分支
行为还不一致。现在三个降批量分支共用 `MIN_MAX_NUM_SEQS`，并把它写进属性测试
（`test_invariants` 断言任何 `adjust_max_num_seqs` 建议都不低于该下限）。判据：闭环
产出的值必须是规划器能重新产出的合法值，否则就是把系统推到一个不存在的状态上。

---

## 10. 系统是否易于扩展到新的 GPU 和推理后端

**纯配置驱动，无需改代码**：

| 扩展项 | 操作 | 改动范围 |
|--------|------|----------|
| 新 GPU 类型 | 在 `cluster.yaml` 加条目 | 1 个配置文件 |
| 新推理后端 | 在 `backends.yaml` 加条目 | 1 个配置文件 |
| 新模型 | 创建 `model.yaml` | 1 个配置文件 |
| 新 runtime profile | 在 `runtime_profiles.yaml` 加条目 | 1 个配置文件 |

候选生成器自动对 `gpu_pools × backends × precisions × TP × PP × KV_dtype` 做笛卡尔积。新加任何维度的选项，系统会自动探索包含它的组合。

配置的加载边界统一「宁可报错，不静默忽略」：`backends.yaml` 的顶层未知键、未知精度 / KV dtype、
非映射条目，以及后端配置里与映射键不一致的显式 `name`，都会在加载期给出明确错误——这些字段
一旦被静默忽略，表现是后端集合变空、搜索空间悄悄收窄或方案名与预期不符，很难从最终产物反查原因。

无 profile 时系统仍能工作（降级到默认值 + 低置信度标注），不会阻塞决策。

**副本数是两个口径的较大值**（并发 + 吞吐），只按并发会在长输入 / 低并发 / 短输出的
负载上系统性低估：单副本 prefill 吞吐达不到 `minimum_capacity_headroom`，该组合会在评分
阶段被整条淘汰，于是一个还有卡可加副本的池子被报成「无可行方案」，或退而推荐评分更差的
组合（实测 8×H800-80GB、6 rps、输入 P90 4k：修复前 TP=8/1 副本、confidence 0.70、
预估 TTFT 338ms；修复后 TP=4/2 副本、confidence 1.00、269ms，总价相同）。无 profile 时
不按默认猜测值放大副本数，避免成本虚高。

**持续型判据只看「当下那一段」窗口。** ITL 违反时用 GPU 是否饱和来区分「算力瓶颈（扩容）」
与「批内排队（降 max_num_seqs）」，判据范围必须是**违反 ITL 的那几个窗口**，而不是全程
`max(gpu_util)`：后者会把很久以前的一次尖峰永久当作「此刻算力饱和」，使「降批次」分支再也
走不到。实测 8 个窗口里只有首窗 GPU 95%、末 3 个违反窗口都是 45%，全程 max 口径给出
`scale_replicas`（副本 1→2，成本翻倍）却没治到根因；按违反窗口判定后正确给出
`max_num_seqs 64 → 32`。KV 临界判据（只看最近一个窗口）是同一个道理：结论要对**当下**成立，
历史尖峰既不能残留成告警，也不能残留成「算力已饱和」的前提。

**画像按拓扑校准，估算就得写明用的是哪一段拓扑。** runtime profile 的键是
`(gpu_type, backend, precision, tp)`，没有 `pp` 维度：一个 70B 模型（`num_attention_heads=1`，
TP 不可切、单卡装不下）只能走 `PP=2`，但它的 P95 TTFT 433ms、容量余量 55.54% 全部来自
**单卡单段**画像，报告还标了 `High confidence (1.00): Profile data available for this
configuration`。流水线 bubble 最多吃掉 `(PP-1)/PP` 的吞吐（PP=2 时 50%），所以那个余量只是
上界，不是「PP=2 实测外推」。现在 `PP>1` 时延迟小节追加 ⚠️、置信度行补「该画像描述的是 TP
单段拓扑」、`Why this pp` 也写明 bubble 未建模，并在
`## Pre-deployment Verification Recommendations` 之外提示先实测再按它定副本数——宁可显式
降级结论，也不让一个未校准的拓扑冒充实测。

**缩容是唯一会抬高单副本资源占用的操作，必须给它留余量。** 逆着扩容看：扩容按
`replicas/(replicas+1)` 分摊 KV，缩容就按 `replicas/(replicas-1)` 抬升（2→1 就是翻倍）。
实测副本 2、GPU 连续 6 窗 15%、KV 92%（dtype 已是最低占用 int4）时，旧实现一边给
`scale_replicas 2 → 1`（risk=low）、一边在同一份报告里说「KV 92% 请人工评估扩容」——
照做单副本 KV 会到约 184%，把「即将 OOM」变成「马上 OOM」；而同一模块的
`_relieves_kv_pressure` 早就写明「缩容会抬高单卡占用，不能算作缓解」，两处口径互相打架。
现在缩容要求最近窗口与均值都不超过 KV 高水位，否则置 `low_util_blocked_by_kv`，
报告写明「成本节省被推迟、投影占用 184%、先降 max_num_seqs 或换更大显存池」——
省钱可以等，OOM 不能赌。拦截条件取「最新窗口或均值任一越线」，投影也必须基于两者
较高者：前 9 窗 99%、最新一窗 40%（均值 93%）仍会因均值越线被拦，旧实现却用 40%
算出 80% 投影（低于 90% 高水位），同一段文字一边说 KV 压力拦下缩容、一边给出看似
安全的数字；按 `max(latest, avg)` 投影成 186% 才与拦截依据一致。

**同一条低利用信号还能和扩容建议撞车。** 副本数为 1 时低利用没有缩容动作可做，于是
置 `low_util_unactionable` 提示「换更小的池省钱」；但如果本轮 TTFT 连续违反已经把
`scale_replicas 1 → 2` 排进了候选（`max_num_seqs` 已在可调下限），同一屏就会出现
「加副本」与「换更小的池省钱」两条方向相反的建议：实测 GPU 全程 15%、TTFT 1500ms、
副本 1 时，CLI 与 decision_log 的 Unresolved Signals 都是这么写的，运维没法同时执行。
现在候选里存在抬升副本数的扩容动作时不置该标记——信号并未消失，只是这一轮已经有
明确动作覆盖，再补一条反向建议只会让人怀疑整份报告。另有两处顺带收口：单副本不可
缩容、以及被 KV 投影拦下这两种情况，原因已由专门文案给出，泛化的「已连续 N 窗偏低
但未缩容（可能被冷却期、错误率门禁或 KV 投影约束拦下）：请核对原因」就不再重复——
它列出的猜测恰好都不包含真实原因（副本数已为 1），重复一遍等于把读者引向错误的
排查方向。

**换池方向也会撞车：OOM 要更大显存，成本信号要更小显存。** 上一轮的抑制只看「候选里
是否有扩容动作」，漏掉了另一类同屏矛盾：副本 1、GPU 全程 10%、OOM 12 次时，主建议是
`change_gpu_pool`（理由写明 larger-memory GPU pool），低利用提示却在同一屏写「换更小
的池省钱」——两条都指向换池，方向相反。现在只要本周期存在显存压力（`total_oom > 0`、
`kv_high_unactionable` 或 `kv_dtype_quality_blocked`），成本提示就改为「不建议换用更小
的 GPU 池，请先解决显存压力，之后再评估成本优化」：信号照旧披露，但不给出与主建议反向
的操作方向。**同一屏里的两条建议若都是「换池」，必须保证方向一致，否则等于没建议。**

**plan 自己放不下，也要说出来。** 上面几条修的都是「指标不健康却说健康」，反过来还有一个
缺口：指标全好、但 plan 自身越界。手工把 plan 的副本数改成 3（TP=4，池容量 8 卡、SLO 预算
8 卡）后，产物一边写着 `Replicas: 3` / `GPU Pool Capacity: 8 GPUs`，一边输出「当前部署在
可接受范围内」——两条陈述互相矛盾，且扩容余量、成本估算全都建立在一个放不下的基线上。
现在 `decide_actions` 会算 `replicas × TP × PP`，与 `maximum_gpu_count` 和
`gpu_pool_capacity` 的较小值比较，越界就置 `plan_over_capacity`（含占地、上限名与上限值），
CLI 与报告都要点名「先修正 plan 或扩池/调预算」，且不再声称可接受。**「指标健康」证明的
是这份 telemetry 不需要改配置，不能顺带证明这份 plan 本身是合法的。**

**「本次不改配置」这类断言在多信号同屏时会过期。** 上一条的告警文案写死了
「本次不改配置说明的是这份 telemetry 不构成改配置的依据」，可同一周期完全可能有动作：
plan 按 0.50 req/s 规划、实测峰值 21 req/s 且 TTFT 连续 6 窗违反时，终端上一行是
`建议操作: scale_replicas 1 -> 2`，下一行却说「本次不改配置」——读者无法判断这条动作
要不要执行；报告里的对应句是 "No configuration change is justified by this telemetry"，
同样与 Recommended Actions 打架。现在文案按 `has_actions` 分支：有动作时改为「动作建立在
这个过期基线上，不构成重新选型」，无动作时才说「不构成改配置依据」。**凡是「本次没做 X」
之类的结论句，都必须由本周期是否真的有 X 来决定，不能写死在某个信号的分支里。**

**均值口径不能把「正在爬升的当下」平均掉。** 关闭「缩容」这条路径之后，同类的
问题在 KV 告警上还剩一半：预防性的「持续偏高 → 换 fp8」按全程均值判定（它对长期
占用是对的），可 9 个窗口从 50% 一路爬到 92% 时均值只有 70%，于是既不切换 dtype、
也没有置任何标记——报告同一屏里印着 `KV max=92%`，下一段却写
`No action needed / Current deployment is within acceptable parameters`，CLI 更直接
打印「无需调整：当前部署在可接受范围内」。这是最坏的一种错：数字都在报告里，结论
却和数字相反。现在新增 `kv_high_rising`——最近窗口越线、均值未越线、且本轮没有
任何降 KV 手段（降批量/扩容/切 dtype/换池）时，不操作，但报告与 CLI 都必须说清
「已越线、尚未持续、本次不换 dtype、部署不在可接受范围」。同一轮还发现 CLI 的
`_has_unresolved_non_error_signal` 漏了上一轮新增的 `low_util_blocked_by_kv`，
导致错误率偏高时 CLI 照旧输出「延迟指标正常」、无动作时输出「无需调整」——
**两条输出通道的信号清单必须逐项对齐，加了一个标记就要在报告、CLI 判定、CLI
文案三处同时登记。**

**「无需调整」只说明这份 telemetry 不需要改配置，不说明部署被正确选型。** 顺着上一
条继续查，还剩一个同屏自相矛盾的地方：plan 的副本数、容量余量、延迟估算全部来自
`traffic.jsonl` 的速率。三个示例场景的 telemetry 峰值分别是 21 / 5.5 / 8.5 req/s，
而 plan 是按 0.50 / 0.18 / 0.25 req/s 选型的（42× / 30× / 34×）——报告第一段早就
写明了这条警告，末尾却照旧输出 `No action needed. Current deployment is within
acceptable parameters.`，终端更只打「无需调整：当前部署在可接受范围内」。同屏既说
「负载是规划的 30 倍」又说「部署在可接受范围内」，读者只会相信后者。现在
`load_beyond_plan` 也进入报告的未解决信号与 CLI 的判定和文案：报告改用
`Plan input is out of date (N× the planned peak)` 取代健康声明，CLI 要求「先用与
实测速率相符的 traffic 重跑 plan，再谈选型是否正确」。判断标准可以统一成一句话：
**凡是会收窄「这份产物结论可信范围」的标记，都必须同时登记到报告、CLI 判定、CLI
文案三处**，否则两个通道会给出互相否证的结论。

**错误率也有「均值把此刻平均掉」的版本。** KV 那条修完只补了 KV，错误率还留着同一个
洞：健康判据看全程均值（一次抖动不该长期挂警报），可 20 个窗口里只有最新一个 60% 失败、
其余为 0 时均值是 3%，低于 5% 阈值——于是不产生动作（正确）、也不置任何标记（错误），
终端直接打印「无需调整：当前部署在可接受范围内」，报告的 `error rate: 0.0300` 同样看不出
任何异常，而此刻请求正在成批失败。现在新增 `error_rate_rising`（最新窗口越线、均值未越线），
只披露不动作——高错误率多源于应用层/上游，盲目改部署配置会加重故障——但报告与 CLI 都必须
写明「历史干净窗口把正在发生的故障平均掉了，部署不在可接受范围」。**凡是用均值做健康判据
的指标，都要单独检查「最新一窗越线、均值未越线」这个夹缝，它恰好是故障刚发生的那一窗。**
这里还有一个浮点边界：均值口径用 `isclose` 把「与阈值相等」算作未超标（3 个 0.05 窗口会
平均成 `0.05000000000000001`），而旧 `error_rate_rising` 条件却写严格 `avg <= 0.05`——
错误率 `[0.05000000000000001, 0.0, 0.1]` 的均值恰落在容差带内，两边同时不成立，最新
窗口 10% 失败率被静默成「可接受范围」。现在两个口径与 `windows_above` 共用同一判据
`_above_error_threshold`，一侧放宽容差时另一侧必须同步，否则容差带就是新的夹缝。
同一个夹缝在 KV 阈值上更隐蔽：`0.9000000000000002` 这种「均值只差一两个 ulp」的输入会让
严格 `>` 在 90% 边界触发 `change_kv_cache_dtype`，理由却打印 "KV cache utilization high
(90%)"（自相矛盾）；且 3.11 朴素求和与 3.12 补偿求和可能对同一份 telemetry 给出不同操作。
现在 KV 临界/偏高/缩容余量/不可执行/上升与 `_tp_halving_overflows_memory` 的 50% 判据统一
走 `_above_ratio_threshold`：阈值上的浮点误差视为等值。**凡是对比值做阈值比较的地方，都
要问一句：等于阈值怎么办；同一阈值出现在多处时，必须共用一个判据函数。**
展示正在越线的比例时同样不能用 `:.0%` 粗粒度舍入：最新错误率 5.04% 会被压成
「5%, above the 5% threshold」，读者看到的数值与阈值一字不差却声称越线；均值 4.96%
也会显示成 5.0%。按需保留最多两位小数并去掉尾随 0（60%、5% 仍简洁），让「越线」与
「未越线」在文字里也保持可区分。决策动作的 reason 同样要守这条：KV 临界 95.04%
曾打印 `critical (95%)`，TP 减半拦截在观测 KV 50.04% 时打印 `utilization 50%`，
判定说越线、理由里的数字却与阈值相同；`decision_engine._format_percent` 与报告层
采用同一规则。**修复展示精度时要同时搜 CLI 摘要与报告**：报告层改好后 CLI 仍有
多处 `:.0%`（错误率均值、错误率上升、KV 偏高/上升、缩容被 KV 压制、容量余量塌陷），
同一句「5% 已超过 5% 阈值」会在终端原样复现；现 CLI 直接复用报告层 `format_percent`。
plan 报告也同样中招：用户声明的 `minimum_capacity_headroom: 0.125` 在摘要与
`Required minimum` 两处都被印成 12%，PP=8 的 87.5% 流水线效率损失被印成 88%；
精度修复必须扫遍所有报告器，而不只看 reconcile 报告。reconcile 报告自身也仍有
多处残留（GPU/KV 原始指标、`Elevated error rate` 的 5.04%→5.0%、KV 无手段/上升、
缩容被 KV 压制、容量余量塌陷），一次精度修复要沿所有格式串逐个清零，不能只改
被报障的那一段。planner 生成的理由同样要扫：未选择更大 TP 的
`25.04% vs 24.6%` 被 `:.0%` 抹成 `25% vs 25%`，prefix 覆盖率 29.96% / 复用率
19.96% 被印成 `30%` / `20%`（旁边却写「需 >30%」）。`format_percent` 已抽到
`autopilot.formatting` 供报告层、planner 与 CLI 共用，避免再出现多处各自舍入。

**OOM 是瞬时事件，不能用全程累计当成「正在发生」。** 20 窗遥测里只有第 4 窗
`oom_count=2`、其余 16 窗全部干净（GPU 50%、KV 40%、延迟正常）时，旧实现按全程
`total_oom` 判定，仍然输出 `change_gpu_pool h800-sxm -> (需人工指定目标池)`
并标注「需重启」，而 decision_log 只写「OOM events: 2」，不写发生在第几窗——运维
无从判断该不该执行一次要重启的迁移。现在只把最近 `RECENT_OOM_WINDOWS`（5）个窗口内
的 OOM 当作动作依据（动作理由也写明「N events in the last 5 windows」），更早的 OOM
改为 `oom_historical` 披露：不改配置，但报告与 CLI 都必须写明「最近一次在 16 个窗口前、
最近 5 窗无 OOM」，且不得再声称「可接受」。**凡是「累计计数 > 0 就动作」的规则，都要
问一句：这个事件有没有时效性；有，就必须区分「正在发生」与「历史上发生过」。**

**「距今几个窗口」必须按窗口序号算，不能按「最后 N 行记录」算。** telemetry 允许缺窗
（采集中断、导出漏行），「连续违反」的判定也早就按窗口序号判连续，但 OOM 时效一度是
按记录条数算的，于是缺口两头都会判错：14:10 有一次 OOM，之后缺 45 个窗口、18:00/18:05
两窗干净时，旧实现把「最后 5 行」当成「最近 5 个窗口」，输出
`change_gpu_pool h800-sxm -> (需人工指定目标池)`（risk=high，需重启）并写
「2 events in the last 5 windows」——实际上那 2 次 OOM 在 47 个窗口（约 4 小时）之前，
最近两窗完全干净；反过来 OOM 在数据开头、之后隔了 20 个窗口才补上 5 行干净数据时，
「最近一次在 5 个窗口前」又会让读者以为只过了 25 分钟。现在两处都按
`window_index` 差值算，`recent_window_count` 也只声明**时间上连续**观测到的窗口数
（`_trailing_window_span`），缺口之前的记录不再充当「最近窗口」的覆盖。同一条口径
必须同时管住两处披露：既管「最近 N 窗内有 OOM」，也管历史 OOM 的「最近 N 窗没有
OOM」——后者一度取 `min(5, windows_since_last_oom)`，在上述 14:00/14:05/14:10(OOM=2)/
18:00/18:05 的例子里写「最近 5 个窗口没有 OOM」，把缺窗后的 3 个从未采集的窗口说成
已核查干净；现在两处都用 `covered_windows`。
**凡是用「最近 N 个样本」下结论的地方，都要先确认样本的时间相邻性——行数不等于窗口数。**

**决策侧把事件判成历史，输出侧必须用同一时效口径。** OOM 已按 `RECENT_OOM_WINDOWS`
区分「近期」与 `oom_historical`，但报告与 CLI 的低利用率提示仍用累计 `total_oom > 0`
判「本周期存在显存压力（OOM 或 KV 接近上限）」：20 窗里仅第 3 窗 OOM 2 次、最近 5 窗
干净、GPU 全程 10%、副本 1 时，同一份报告一边写「最近 5 个窗口没有 OOM、本次不据此改
配置」，一边又写「本周期存在显存压力」，把已恢复的事件说成正在发生。现在输出层共用
`has_active_memory_pressure`（KV 高位受限、最近窗口越线或近期 OOM，历史 OOM 不算），
报告与 CLI 不再各写一套条件。最近窗口 KV 越线（`kv_high_rising`）也计入显存压力：
否则报告先提示「必要时换更大显存的池」，低利用分支又建议「换更小更便宜的池」，同屏
两条方向相反。**任何「汇总字段 → 是否当前成立」的判断，都要先确认决策侧是否已经对它
做过时效分类；做过就必须复用分类结果，不能退回累计值。**

**单批 token 预算与序列数是跨字段约束，单字段合法不等于配置能被引擎接受。**
`max_num_batched_tokens=32` + `max_num_seqs=64` 的 plan 此前可以静默读入（两个字段
各自都在自己范围内），reconcile 还会给出「当前部署在可接受范围内」，而 decision_log
里连 `max_num_batched_tokens` 都不打印——运维没有任何线索发现这份 plan 起不来。
真实引擎侧这是个硬约束：一次前向的 token 预算装不下一个满批的序列数，vLLM/SGLang
启动时直接拒绝。现在 `DeploymentPlan` 加了 `model_validator`，加载期就报
「max_num_batched_tokens (32) 小于 max_num_seqs (64)…」，边界（两者相等）仍放行。
**「这个动作为什么该做」和「这个动作是什么」是同一条披露的两半，缺一半就等于没披露。**
冷却期压制路径早期只把 `action/field/from/to` 写进 `analysis_summary.cooldown_blocked_action`，
`reason` 随被丢弃的动作一起蒸发：TTFT/ITL/低负载三类信号有 `pending_*` 兜底，OOM 没有——
正文只剩「A signal triggered a change… Suppressed suggestion: `change_gpu_pool`」，
摘要只剩一行 `OOM events: 12`，两者毫无连接。OOM 是全流程优先级最高的信号（该不该立刻
人工换池全看它），却恰好成了唯一「被压制后无法判断严重性」的信号。现 `cooldown_blocked_action`
携带 `reason`，CLI 写「（触发原因：…）」、`decision_log.md` 写 `Trigger: …`。顺带修正一处
反向毛病：低负载那一档在确认被压制的就是 `scale_replicas` 后直接写「处于冷却期未缩容」，
不再往回退成「可能被冷却期、错误率门禁或 KV 投影约束拦下」——原因已经写在上一句里，
再退回猜测列表等于把已知答案变成待排查项，运维会去做无意义的人工核对。同一把尺子现在
量到 TTFT/ITL：冷却期压制时摘要写「本该执行的变更处于上次操作的冷却期内被压制（被压制
建议：`scale_replicas`，replicas 1 -> 2）」，`decision_log.md` 写
`held by the post-action cooldown … is the suppressed suggestion above`；没有冷却期时才退回
「本次未产出可执行动作，请核对 decision_log」。顺带删掉了「错误率门禁」这个名字：
`SafeguardEngine.is_allowed` 只有冷却与「单次单操作」两条规则，错误率偏高只挂提示、从不
拦动作——文本里点名一个代码里不存在的机制，运维会去核对自己查不到的东西。

**「本轮只做一件事」不等于「本轮只看见一件事」：被执行的动作会把未处置的信号一起带走。**
决策优先级让每轮只输出一条动作，但 TTFT/ITL 的连续窗口数只写在**候选**动作的 `reason` 里，
而 `pending_*` 恰好只在「无动作」时才置位。于是 OOM 把 `max_num_seqs` 压到下限后，本轮唯一
的动作是切 KV dtype（或换池）；6 个窗口 TTFT 1600ms（阈值 800ms）、ITL 80ms（阈值 45ms）、
KV 97%、OOM 12 次的这组输入，CLI 只印一行 `change_kv_cache_dtype`，`decision_log.md` 的
Unresolved Signals 也是空的——延迟越线一个字都不剩，读者会把「换 dtype」当成延迟问题的处置。
现在只要最终动作不是为延迟违反选的档，已确认的延迟违反就写进 `unaddressed_ttft_violations` /
`unaddressed_itl_violations`，CLI 与 decision_log 同步披露。披露按动作的实际作用分两档，因为
「不处置」和「档位无关」是两种过错：切 dtype / 换池 / 结构变更 / 缩容写成「针对显存压力/成本，
并不处置这条延迟违反，执行后仍需另排容量动作」；降批量与扩副本虽然顺带降排队，但档位是对着
别的信号算的（KV 97% 决定 64 → 48，与 1600ms → 800ms 毫无关系），写成「不是按这条 SLO
选的档，执行后需复测」。**判断依据是「这条动作是为谁选的」，不是「它顺带能不能帮上忙」——
按后者判会把 2 倍的 SLO 越线判成已处理，而 25% 的降批量显然不构成处置。**动作本身就是为延迟
选的档时不补这句（reason 里已写明 streak），但豁免必须落到**单个指标**：TTFT 与 ITL 在 elif
链里互斥，「TTFT 1600ms + ITL 80ms 同时连续 6 窗越线」时动作只为 TTFT 选档，整块豁免会让
1.8 倍的 ITL 越线一起消失。披露的对象是「已确认但没被处置的风险」，不是「本轮没被选中的
候选」——前者必须出现，后者只在读者会因此误判时才出现。

**「字段各自合法」只能证明输入没写错类型，证明不了这份配置能被真实引擎加载。**

**文档里的口径散文同样会漂移，「示例 + 一句总结」必须能由示例逐行推出。**
冷却期实现是「距上次操作不足 3 个窗口阻断、满 3 个窗口（15 分钟）放行」，回归用例
`test_cooldown_boundary_exactly_three_windows` 早已把边界钉死；但
`docs/closed-loop-control.md` 的防震荡示例（窗口 6 操作 → 窗口 7-8 冷却 → 窗口 9
放行）下面那句结语仍写着「阻断其后 3 个窗口」，等价 4 个窗口（20 分钟）——同一段里
示例说窗口 9 可以动、散文说它还得等，运维按散文排期就会白等一个窗口。代码与测试
全绿发现不了这类矛盾：它们只约束实现，不约束叙述。现在结语改成与示例同口径，并新增
`test_doc_cooldown_example_matches_safeguards`——直接读文档示例文本驱动
`SafeguardEngine`（示例标「冷却期」的窗口必须被阻断、标「满 3 窗口」的窗口必须放行），
散文再飘一次就会失败。**文档里凡是「示例 + 一句总结」的结构，总结句都要能被示例
逐行推出，否则它就是一份无人校验的第二实现。**

---

## 11. 是否有效使用 AI Coding 工具并验证其输出

**使用方式**：Claude Code (Opus 4)，CLI 交互式开发。

**被采纳的关键建议**：Profile Lookup 的多级降级策略 — AI 建议四级 fallback + 递减置信度，形成完整信息链。

**被拒绝的建议**：Prefix Cache 单阈值判断 — AI 最初只检查 `prefix_reuse_rate > 0.3`，在场景二中 9% 覆盖率 + 50% 复用率会错误启用。修正为覆盖率 × 复用率双重检查。

**验证策略**：
- 1005 个单元测试 + 端到端测试，覆盖率 99%（仅 CLI `__main__` 入口守卫未覆盖）
- 对抗性测试（空数据、极端输入）
- 固定种子属性测试（`tests/test_invariants.py`）：随机变异 40 组配置/40 组遥测，统一校验「可行方案真的满足 SLO/显存/卡数上限」「动作不空转、扩容不越池容量与预算」「冷却期不重复动作」「健康声明不得与风险信号同屏」——逐条用例只能覆盖写测试时想到的场景，性质断言能兜住后续改动
- 人工审查决策报告的推理自洽性

---

## 12. 是否明确说明事实、估算、假设和风险

决策报告（`decision_report.md`）结构化分离四类信息：

| 章节 | 性质 | 内容 |
|------|------|------|
| Resource Constraints | 事实 | 直接来自输入文件的模型/集群/SLO 参数 |
| Workload Summary | 事实 | 从 traffic.jsonl 计算的统计量 |
| Memory Estimation | 估算 | 基于公式计算，标注计算方法 |
| Estimated Latency | 估算 | 基于 profile 预测，标注 SLO 对比 |
| Confidence Assessment | 置信度 | 明确标注数据来源质量 |
| Unverified Assumptions | 假设 | 显式列出未验证的前提 |
| Pre-deployment Verification | 风险缓解 | 针对每个假设给出验证方法 |

**具体假设清单**（在报告中明确声明）：
- 激活内存相对权重和 KV Cache 可忽略
- CUDA Graph 内存包含在运行时开销估算中
- 通信惩罚因子基于历史 profile，未针对当前部署实测
- 单 token 服务时间按 20ms（decode）+ 0.5ms（prefill）估算，未在当前 GPU 上实测；该假设同时决定并发与由此推出的 `max_num_seqs`（并发 × 1.5），真实延迟更高时二者都偏小，报告在并发数字旁与假设清单两处声明

**风险缓解建议**（在报告中明确给出）：
1. 用代表性流量跑压测验证 TTFT/ITL
2. 峰值负载时监控 GPU 显存确认余量
3. 验证 KV Cache 利用率在峰值并发下 <90%
4. 跑质量评估确认 FP8 满足 retention 阈值
5. 用生产流量验证 prefix cache 命中率
