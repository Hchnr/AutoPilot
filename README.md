# AutoPilot — 大模型 GPU 推理部署自动优化系统

给定模型架构、集群拓扑、流量特征、运行画像和 SLO 约束，AutoPilot 自动搜索配置空间生成最优部署方案，并基于运行时 Telemetry 持续闭环调整。

## 安装

需要 Python 3.11+。

```bash
git clone <repo-url> && cd AutoPilot
pip install -e ".[dev]"
```

依赖：pydantic, click, pyyaml, pytest (dev)。

## 运行

### Plan — 生成部署配置

```bash
autopilot plan \
  --model examples/scenario_1_customer_service/model.yaml \
  --cluster examples/scenario_1_customer_service/cluster.yaml \
  --backends examples/scenario_1_customer_service/backends.yaml \
  --traffic examples/scenario_1_customer_service/traffic.jsonl \
  --profiles examples/scenario_1_customer_service/runtime_profiles.yaml \
  --slo examples/scenario_1_customer_service/slo.yaml \
  --output outputs/scenario_1/plan/
```

输出：
- `deployment_plan.yaml` — 推荐配置（TP、PP、精度、Batch 参数、缓存策略，以及生成时该池的可用卡数 `gpu_pool_capacity`，供 reconcile 扩容时与 `maximum_gpu_count` 取小；以及规划速率 `planned_avg_rps` / `planned_peak_rps`，供 reconcile 判断观测流量是否已超出本方案的适用范围；以及显存估算口径 `kv_sizing_context_tokens`，说明「峰值显存」按多长的单序列上下文算出，避免被当成最坏情况上界）
- `alternatives.json` — 排序后的备选方案及权衡说明
- `decision_report.md` — 完整推理链

> 加 `--dry-run` 可仅打印推荐方案、不写入任何文件（此时 `--output` 可以省略；非 dry-run 缺 `--output` 会直接报错并提示改用 `--dry-run`）。
> 终端摘要除 `score` 外还会给出**推荐方案置信度**（精确匹配 1.0 / 同卡插值 0.7 / 跨 GPU 缩放 0.5 / 保守默认 0.3）；非精确匹配时会提示先补画像或在目标卡压测验证——只看 score 的话，1.0 与 0.3 看起来同样权威，而后者意味着延迟/容量估算可能差数倍。

### Reconcile — 闭环调整

```bash
autopilot reconcile \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --telemetry examples/scenario_1_customer_service/telemetry.jsonl \
  --output outputs/scenario_1/reconcile/
```

输出：
- `actions.json` — 建议操作（含置信度和风险等级）
- `decision_log.md` — Telemetry 分析与决策日志
- `metrics.txt` — Prometheus 文本格式指标（信号激活、KV/利用率聚合、动作列表），可直接被 Prometheus `file_sd` 或 node_exporter textfile collector 抓取
- `reconcile_state.json` — 跨周期冷却状态（记录上次建议操作所在窗口；仅在有操作时写入）

> 冷却按 telemetry 窗口序号计算，而非墙钟。用**同一份** telemetry 快照重复运行 reconcile 会命中冷却期
> （上次建议就发生在同一窗口），输出「检测到需调整的信号，但处于冷却期内」，而不是再次给出建议——
> 这是刻意的防震荡行为，不代表部署异常。需要重新得到首次建议时，删除输出目录下的
> `reconcile_state.json`，或改用包含更新窗口的 telemetry。
>
> 该文件被外部写坏（截断、非 UTF-8、字段被改类型）时不会静默当成「首次运行」：终端会提示
> `reconcile_state.json 无法使用（原因）`，`decision_log.md` 写 `Cooldown history unreadable`，并说明本次冷却期
> 不生效、动作可能与上次重复——冷却历史丢了就不能再声称保护已就位。

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                         Plan 阶段                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  输入 ──→ Workload 分析器 ──→ WorkloadSummary               │
│       ──→ 显存估算器     ──→ 可行性检查                      │
│       ──→ 候选方案生成器  ──→ 有效配置集合                    │
│       ──→ Profile 查询   ──→ 延迟估算                        │
│       ──→ 评分器         ──→ 排序方案 + 决策报告              │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│                      Reconcile 阶段                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Telemetry ──→ 趋势分析器  ──→ 分析摘要                      │
│            ──→ 决策引擎    ──→ 候选操作                       │
│            ──→ 安全守卫    ──→ 过滤后操作                     │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

系统分为两个独立命令，共享同一套数据模型。`plan` 基于静态输入做离线优化；`reconcile` 基于运行中的方案和观测到的 Telemetry 做在线调整。详见：[docs/architecture.md](docs/architecture.md)

## Workload 分析

Workload 分析器从请求日志中提取流量特征：

| 特征 | 方法 |
|------|------|
| Token 长度分布 | 输入/输出 Token 的 P50/P90/P99 |
| 请求速率 | 滑动窗口 RPS + 峰值/突发比 |
| Prefix 复用 | 覆盖率（携带 prefix 的请求占比）× 复用率（1 - 唯一数/总数）|
| 并发估算 | Little 定律：L = λ × W |
| 时间模式 | 5 分钟窗口的峰谷检测 |
| 负载类型 | Prefill 密集型（输入/输出 > 3）vs Decode 密集型 |

这些特征驱动下游决策（prefix cache、chunked prefill、batch 大小）。详见：[docs/workload-analysis.md](docs/workload-analysis.md)

> trace 的时间跨度是 RPS 的前提：若所有记录同一时间戳（或只有一条记录），系统无法测量速率，会按「记录数 / 1 秒」给出假设值，并在决策报告里显式声明 `RPS basis is assumed, not measured`——此时容量、卡数与成本都被高估，请用带真实时间戳的 trace 重新导出后再据此下单。

> 并发数同样是假设值：`estimated_concurrency` 由 Little 定律推出，其中单 token 服务时间按 20ms（decode）+ 0.5ms（prefill）估算，未在当前 GPU 上实测。该数字还会经「× 1.5」直接决定 `max_num_seqs`，所以报告在并发行内与 `## Unverified Assumptions` 两处声明它是假设；真实单 token 延迟更高时，所需并发与批量都更大。

## 显存估算

单卡 GPU 显存按如下公式计算：

```
模型权重     = 参数量 × 精度字节数 / TP / PP
KV Cache 总量 = 2 × 层数 × KV Head 数 × Head 维度 × KV 精度字节数 / TP / PP
               × max_num_seqs × 上下文长度
运行时开销    = ~5-7 GB（激活、CUDA Graph、框架缓冲区）
总计         = (模型权重 + KV Cache + 运行时开销) × 1.10
```

配置可行的条件：`总计 ≤ GPU 显存 × 0.95`。详见：[docs/memory-estimation.md](docs/memory-estimation.md)

## 候选方案生成与评分

**生成**：穷举 `GPU 池 × 后端 × 精度 × TP × PP × KV Cache 精度` 的笛卡尔积，并按以下规则剪枝：
- TP 必须整除 `num_kv_heads`
- PP 必须整除 `num_layers`
- `TP × PP` 不超过资源池 GPU 数
- 显存必须可容纳
- 精度质量损失满足阈值

**评分**：

```
score = w_cost × 成本分 + w_headroom × 余量分 + w_latency × 延迟余量分 + w_conf × 置信度
```

权重根据优化目标动态调整（`minimize_hourly_cost` vs `maximize_goodput`）。每个方案附带决策理由（rationale），解释各参数选择原因。详见：[docs/scoring.md](docs/scoring.md)

## 闭环控制策略

Reconciler 监控运行时 Telemetry 并决定是否调整：

| 信号 | 条件 | 操作 |
|------|------|------|
| TTFT SLO 违反 | ≥3 个连续窗口超阈值 | 队列平稳且可降并发则降 `max_num_seqs`，队列持续增长则扩容 |
| ITL SLO 违反 | ≥3 个连续窗口 | GPU 接近饱和（util > 90%）或不可降并发（`max_num_seqs` ≤ 32）则扩容，否则降低 `max_num_seqs` |
| KV Cache 临界 | 平均利用率 > 95% | 降低 `max_num_seqs`；并发已在下限则切 FP8 KV / 建议换池 |
| KV Cache 偏高 | 平均利用率 > 90% | 切换 FP8 KV Cache（仅当现有 KV dtype 占用更多字节时）|
| GPU 低利用率 | ≥5 个连续窗口 < 25% | 缩容 |
| OOM 事件 | 任何 OOM | 激进降低 `max_num_seqs`；并发已在下限则切 FP8 KV / 建议换池 |
| 错误率偏高 | 平均错误率 > 5% | 不自动改配置，提示人工排查应用层/上游故障（不误报为健康；同周期产出动作时也照常提示，并说明动作不解决请求失败；同一周期另有未解决的延迟/容量信号时不再声称「延迟指标正常」） |

**安全机制：**
- **连续窗口确认** — 单次波动不触发操作
- **非对称阈值** — 缩容（5 窗口）比扩容（3 窗口）更保守
- **冷却期** — 操作后 3 个窗口内禁止新操作（状态持久化在输出目录，跨周期生效）
- **单次单操作** — 每个周期只允许一个调整
- **显式优先级** — OOM > KV 临界 > SLO 违反 > KV 偏高 > GPU 低利用

TTFT/ITL 阈值优先从 `slo.yaml` 读取（`reconcile --slo`，或复用 plan 输出中 `deployment_plan.yaml` 的 `slo_snapshot`），保证 plan 与 reconcile 使用同源 SLO。`--slo` 只覆盖文件里写出的字段，其余字段沿用 `slo_snapshot`（无快照才用内置默认），继承来的阈值会在终端与 `decision_log.md` 里单独标出来源——一份只改 TTFT 的局部覆盖不会把 ITL 阈值悄悄退回默认值。`plan` 阶段同样会点出 `slo.yaml` 漏写、因而按内置默认值过滤候选的约束（`⚠️ slo.yaml 未声明 …`，报告里是 `Assumed from built-in defaults`）：这些数字直接决定卡数与成本，不能当成用户自己声明的目标。这份出处会随产物传到 reconcile（`deployment_plan.yaml` 里的 `slo_assumed_constraints`）：快照里的默认值再次被复用时，终端与报告都会写明「从未被声明过」，而不是笼统标成「来源：plan 快照」。

详见：[docs/closed-loop-control.md](docs/closed-loop-control.md)

## 已知限制

- 延迟估算基于 profile 吞吐（prefill 时间 + 固定开销 + 通信惩罚），生产环境仍需实际 profiling 校准
- 显存估算不考虑 PagedAttention 的块级节省和 Prefix Cache 共享内存
- Profile 插值在跨 GPU 类型时置信度较低（0.5），标注为 medium confidence
- Reconcile 阈值基于经验值，需要在实际部署中持续调优
- 不支持预测性扩容，仅支持反应式调整
- 未建模 Speculative Decoding 的额外显存开销
- `p99_e2e_ms` 不作为硬约束：评分器不会因方案超端到端预算而淘汰它，报告里的 `Estimated P99 end-to-end latency` 是「P95 TTFT + P95 ITL × (P99 输出 token - 1)」的推算值；若显式声明了 `p99_e2e_ms` 且推算值超出，`plan` 的终端摘要与报告都会明确告警（三个内置场景当前都会触发，超 1.03 / 2.15 / 3.19 倍，说明其声明的端到端预算比自身 ITL/SLO 允许的下限更严）
- 只对 decoder-only 架构建模：`model.yaml` 的 `architecture` 只接受 `decoder_only`，MoE / encoder-decoder 会在加载期报「不支持的架构」

## 扩展：接入新的 GPU、模型或推理后端

### 新 GPU

在 `cluster.yaml` 中添加条目即可，无需改代码：

```yaml
gpu_pools:
  - id: a100-nvlink
    gpu_type: A100-80GB
    count: 8
    memory_gb: 80
    topology: nvlink
    hourly_cost_per_gpu: 2.8
```

为获得准确延迟估算，建议在 `runtime_profiles.yaml` 中添加对应 profile。`profiles` 不能为空（加载时直接报错）；`gpu_pools` 同理不能是空列表（`gpu_pools 不能为空：至少需要一个 GPU 资源池`），否则候选空间从第一步就是空的。若画像与集群的 `gpu_type`/backend/precision/tp 组合一条都匹配不上，工具会回退到保守默认画像并在「无可行方案」的报错中提示补齐画像，而不是让你按默认吞吐去加卡。画像部分缺失时不会逐组合刷警告，而是在 `plan` 结束时汇总一条「profile 覆盖不足：N 个组合没有校准画像……例如 H800-80GB/sglang/fp8」，逐组合明细用 `-vv` 查看。若一个候选组合都枚举不出来（如模型与后端 `supported_precisions` 无交集），报错会直接写「候选空间为空」并指向这些输入字段，而不是让你去放宽 SLO。

### 新模型

创建 `model.yaml`，关键字段：`parameter_count`、`num_layers`（PP 整除）、`num_kv_heads`（TP 整除）、`hidden_size`（计算 head_dim）。

### 新推理后端

在 `backends.yaml` 中添加：

```yaml
backends:
  tensorrt-llm:
    supported_precisions: [bf16, fp8, int4]
    supported_kv_cache_dtypes: [auto, fp8]
    tp_values: [1, 2, 4, 8]
    pp_values: [1, 2, 4]
    features:
      prefix_cache: true
      chunked_prefill: false
```

然后添加对应 runtime profile。候选方案生成器会自动将新后端纳入搜索空间。

详见：[docs/extending.md](docs/extending.md)

## 设计分析

- [三场景方案分析](docs/scenario-analysis.md) — 各场景输入差异、方案选择逻辑、Reconcile 行为解读
- [关键考量点分析](docs/key-considerations.md) — 12 项核心设计决策的实现方式和验证方法

## 测试

```bash
pytest tests/ -v --cov=autopilot
# 985 个测试，主链路有 E2E 覆盖，覆盖率 99%（仅 CLI `__main__` 入口守卫未覆盖）
```

静态检查（CI 门禁）：

```bash
ruff check .   # lint
python -m mypy # 类型检查
```

覆盖范围：配置合法性、GPU 约束、显存估算、TP/PP/Replica 资源计算、SLO 判断、方案排序、Profile 降级、连续窗口判断、Cooldown 防震荡、高风险操作识别。

### 端到端场景命令

**场景一：客服 Chat**（高 prefix 复用、TTFT 敏感）

```bash
# Plan
autopilot plan \
  --model examples/scenario_1_customer_service/model.yaml \
  --cluster examples/scenario_1_customer_service/cluster.yaml \
  --backends examples/scenario_1_customer_service/backends.yaml \
  --traffic examples/scenario_1_customer_service/traffic.jsonl \
  --profiles examples/scenario_1_customer_service/runtime_profiles.yaml \
  --slo examples/scenario_1_customer_service/slo.yaml \
  --output outputs/scenario_1/plan/

# Reconcile
autopilot reconcile \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --telemetry examples/scenario_1_customer_service/telemetry.jsonl \
  --output outputs/scenario_1/reconcile/
```

**场景二：长文本生成**（decode 密集、低 prefix 复用）

```bash
# Plan
autopilot plan \
  --model examples/scenario_2_long_generation/model.yaml \
  --cluster examples/scenario_2_long_generation/cluster.yaml \
  --backends examples/scenario_2_long_generation/backends.yaml \
  --traffic examples/scenario_2_long_generation/traffic.jsonl \
  --profiles examples/scenario_2_long_generation/runtime_profiles.yaml \
  --slo examples/scenario_2_long_generation/slo.yaml \
  --output outputs/scenario_2/plan/

# Reconcile
autopilot reconcile \
  --plan outputs/scenario_2/plan/deployment_plan.yaml \
  --telemetry examples/scenario_2_long_generation/telemetry.jsonl \
  --output outputs/scenario_2/reconcile/
```

**场景三：混合流量**（Chat + RAG + 长文本、成本敏感）

```bash
# Plan
autopilot plan \
  --model examples/scenario_3_mixed_traffic/model.yaml \
  --cluster examples/scenario_3_mixed_traffic/cluster.yaml \
  --backends examples/scenario_3_mixed_traffic/backends.yaml \
  --traffic examples/scenario_3_mixed_traffic/traffic.jsonl \
  --profiles examples/scenario_3_mixed_traffic/runtime_profiles.yaml \
  --slo examples/scenario_3_mixed_traffic/slo.yaml \
  --output outputs/scenario_3/plan/

# Reconcile
autopilot reconcile \
  --plan outputs/scenario_3/plan/deployment_plan.yaml \
  --telemetry examples/scenario_3_mixed_traffic/telemetry.jsonl \
  --output outputs/scenario_3/reconcile/
```

详见：[docs/testing.md](docs/testing.md)

## 项目结构

```
src/autopilot/
├── cli.py                        # Click CLI 入口
├── orchestrator.py               # 流程编排
├── loader.py                     # YAML/JSONL 加载
├── models/                       # Pydantic v2 数据模型
├── analyzer/workload.py          # 流量分析
├── estimator/memory.py           # 显存公式
├── estimator/profile_lookup.py   # Profile 匹配（含多级降级）
├── planner/candidate_generator.py # 搜索 + 剪枝
├── planner/scorer.py             # 多目标评分排序
├── reconciler/analyzer.py        # Telemetry 趋势分析
├── reconciler/decision_engine.py # 调整决策
├── reconciler/safeguards.py      # 防震荡机制
├── reconciler/state.py           # 跨周期状态（cooldown 窗口）
└── reporter/                     # 报告生成
```
