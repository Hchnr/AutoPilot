# 测试策略与覆盖说明

本文档说明测试如何覆盖系统的各个关键判断逻辑，以及每个测试验证的具体行为。

## 运行测试

```bash
pytest tests/ -v --cov=autopilot
# 1005 个测试，主链路有 E2E 覆盖，覆盖率 99%（仅 CLI `__main__` 入口守卫未覆盖）

ruff check .    # lint 门禁
python -m mypy  # 类型检查门禁
```

## 覆盖矩阵

| 测试需求 | 测试文件 | 关键用例 |
|----------|----------|----------|
| 配置合法性 | test_candidate_generator + test_loader | TP 整除 KV Head、PP 整除层数、模型 head 关系整除（加载期） |
| GPU 数量约束 | test_candidate_generator | 总 GPU 不超限、TP×PP×Replica 计算 |
| 显存估算 | test_memory_estimator | 权重/KV/总量计算、可行性判断 |
| 运行时开销来源 | test_candidate_generator | 优先取 profile 的 runtime_memory_overhead_gb（非固定 7GB）；峰值显存据此计算 |
| TP、PP 和 Replica 资源计算 | test_candidate_generator + test_memory_estimator | TP 切分权重、PP 切分层数、Replica 随流量扩展 |
| 质量保持率约束 | test_candidate_generator | int8/int4 量化精度的质量惩罚生效 |
| SLO 判断 | test_scorer | 硬约束过滤、延迟 margin 计算 |
| 方案排序 | test_scorer | 成本排序、不同目标权重差异、精度理由按实际精度表述 |
| Profile 缺失降级 | test_profile_lookup + test_reporter | 精确/插值/缩放/默认四级；source→confidence 映射与文档一致；「无匹配 profile」默认运行时开销与全局默认同源、通信惩罚与 `DEFAULT_COMMUNICATION_PENALTY` 同源；TP 插值的通信惩罚取两档较大值（不比任一实测档乐观）；跨 GPU 缩放基准在 TP 距离并列时取吞吐最低者（保守）；决策报告的置信度说明区分「本卡插值」与「跨卡缩放」两种来源；缺失画像的降级提示聚合成一条汇总（缺口组合数 + 待补示例，示例条数有上限），逐组合明细只在 DEBUG 出现 |
| 连续窗口判断 | test_reconciler | 精确边界（2 窗口不触发、3 窗口触发）；防震荡文档示例序列与操作映射一致；ITL 达并发下限时扩容；连续窗口按「窗口」计数：同窗口重复行只算 1 窗、缺窗口中断连续、未达阈值标记「确认中」而非报健康 |
| Cooldown 和防震荡 | test_safeguards + test_e2e + test_reconciler | 冷却期阻断、单次单操作、跨周期状态；降批量建议不低于规划器下限 `MIN_MAX_NUM_SEQS`（低于它的值规划器不会再产出，会导致 OOM→过低→抬回 的震荡） |
| 跨周期状态文件健壮性 | test_reconciler + test_e2e + test_cli | 损坏/非 dict/非数值状态文件优雅降级，且**区分「没有历史」与「历史读不出来」**：`load_state()` 返回丢弃原因（`unreadable`/`not_a_dict`/`missing_field`/`invalid_window`，含非 UTF-8），CLI 打印「状态文件无法使用…冷却期不生效」、`decision_log.md` 打印 `Cooldown history unreadable` 并把安全检查清单的「冷却期生效」改写成「本轮不生效」；首次运行无状态文件时零告警；状态文件路径为目录时写入转清晰错误；输出目录产物集合与 README 清单一致（有操作 3 个文件、无操作 2 个文件）；状态文件记录的上次操作窗口在未来（时钟回拨/telemetry 回放）时忽略冷却历史，并在产物中披露「冷却期本次不生效、可能与上次操作重复」 |
| 决策优先级与 SLO 同源 | test_reconciler | OOM 优先、自定义 SLO 阈值、风险分级单一来源、OOM/KV 临界在并发下限时升级为降 KV/换池（不静默无操作）；达 GPU 上限时 TP 为偶数才减半，奇数 TP 改换池（避免给出 KV head 无法均分的非法 TP）；减半后显存约翻倍放不下（占用 >50%）时不给 change_tp 改换池；换池建议的 reason 引用生效 KV dtype（int4/int8/fp8），不误称 fp8；KV 临界按**最近一个窗口**判定（前 5 窗 55%、末窗 98% 也必须动作，且理由写明 latest window），历史窗口的尖峰不残留告警；ITL 分支的 GPU 饱和判据同理只看**违反 ITL 的那几个窗口**（8 窗里仅首窗 95%、末 3 窗 45% 时必须降 max_num_seqs 而非扩副本；违反窗口内 GPU 95% 时仍扩容） |
| 错误率健康判定 | test_reconciler | 平均错误率 > 5% 判为异常；边界/缺字段保守；高错误率不产出配置操作 |
| 不可操作信号披露 | test_reconciler + test_reporter + test_cli + test_e2e | KV 偏高但 dtype 已最低占用、GPU 低利用但副本数已为 1 时标记而非静默；两标记可同时成立且 CLI/decision_log 逐条输出，不合并也不退化为「可接受范围」；错误率偏高/冷却期压制等提示彼此独立，可同时输出（错误率 37% + KV 92% 时 KV 容量风险不被吞掉）；提示不被同周期动作掩盖——错误率 37% 同时给出降并发建议时，CLI 与 decision_log 仍输出「错误率偏高」并说明动作只针对延迟/SLO 信号（`## Unresolved Signals`）；无动作时「延迟指标正常」这句话本身也是前提判断：错误率 37% 与「TTFT 违反 2 窗口（未达阈值）」「冷却期压制」「KV 无自动手段」同时成立时不得再写「延迟正常」，只有错误率单独成立时才保留该说法；「无自动缓解手段」只在候选列表里没有任何真正降显存的建议时成立（KV 96% + fp8 权重同时给出 `max_num_seqs 128 → 96` 时不得再声称 `no automated relief available`，被冷却压制的缓解手段也不算「不存在」） |
| 阈值来源透明 | test_cli + test_e2e + test_reporter | 无 --slo/快照时标记 slo_source=default 并告警；有快照时标记 snapshot 不告警；CLI 与报告每次都输出生效阈值 + 来源（explicit/snapshot/default 三态各有用例），旧产物缺 slo_thresholds 时不编造阈值行；显式 `--slo` 只覆盖文件里写出的字段，其余**逐字段**沿用快照/内置默认（只改 TTFT 的文件不得把 ITL 退回内置默认 45ms 而漏掉真实违反），继承来的阈值在终端与 decision_log 里单独标注来源；`plan` 阶段同样区分「声明值」与「内置默认值」：`slo.yaml` 漏写的六项约束凡取默认值都要在终端（`⚠️ slo.yaml 未声明 …`）与报告（`Assumed from built-in defaults` + `## Unverified Assumptions` 里的过度/不足预留后果）点名，已声明的字段不得混进清单；**这份出处要随 plan 产物传下去**——`deployment_plan.yaml` 记录 `slo_assumed_constraints`，reconcile 侧逐字段来源区分 `snapshot` 与 `snapshot_assumed`，后者在终端按 ⚠️ 输出、报告写 `Thresholds assumed, never declared`，旧产物（无该键）仍按 `snapshot` 处理 |
| 高风险操作识别 | test_safeguards + test_cli | 各类操作风险分级；需重启的操作在 CLI 摘要与 decision_log.md 两处都点明（热更新的 scale 操作不出现该标记） |
| CLI 入口 | test_cli | version/plan(dry-run)/reconcile/错误输入/输出路径为文件或不可写目录/空 telemetry 区分「无数据」与「无需调整」/冷却期压制不报「可接受范围」/错误率偏高不报「可接受范围」/错误率偏高与降并发建议同现时两者都要输出/同一窗口重复行时披露合并条数且不误报调整/未达确认阈值报「确认中」不报「可接受范围」/利用率偏低未达 5 窗也报「确认中」/状态文件为未来窗口时披露「冷却历史被丢弃」/错误率偏高与「TTFT 违反 2 窗口」同现时不得打印「延迟指标正常」（旧实现同屏自相矛盾）/推荐方案置信度与画像来源说明（精确匹配时说明来源，缩放/默认时必须追加压测验证提示）/`--dry-run` 可省略 `--output`（不落盘），非 dry-run 缺 `--output` 在计算前报错并指向 `--dry-run`/`-v`/`-vv` 日志级别 |
| 输入读取失败路径 | test_loader + test_reconciler | 目录/非法 JSONL 行/非 UTF-8 编码（GBK、二进制垃圾）传入时抛 InputLoadError，CLI 无 traceback；UTF-16/UTF-32 BOM 报错时点名具体编码并提示另存为 UTF-8；UTF-8 BOM 与 `\r` 单换行被容忍且 YAML/JSONL 行为一致；状态文件被写坏成非 UTF-8 时按无历史状态降级 |
| 非有限数值拒绝 | test_loader | telemetry/SLO/cluster/profile 的 ±Inf/NaN 在加载期拒绝，避免污染分析摘要与硬约束 |
| 未知字段拒绝 | test_loader | 外部输入模型（含 reconcile 的 deployment_plan）字段名拼写偏差在加载期拒绝，避免静默回退默认值；同一个量不允许在两份输入里各配一份（`minimum_quality_retention` 只在 slo.yaml，写进 model.yaml 会在加载期报错）；配置文件也不能承诺不会被执行的字段（`default_args` 曾宣称是「后端默认启动参数」，实际无人读取，写进 backends.yaml 会在加载期报错） |
| 未建模取值拒绝 | test_loader | 字段存在但代码只对一种取值建模时，其他取值必须在加载期报错而不是静默按已建模的那种算：`architecture` 只接受 `decoder_only`（KV/权重估算按 decoder-only 硬编码，写 `moe` 曾得到逐字节相同的产物、零告警）；`features` 只接受候选生成器读取的两个键（拼写偏差曾静默关闭前缀缓存，未被读取的 `cuda_graph` 是空承诺） |
| 声明而未校验的输入必须披露 | test_reporter + test_e2e | 无法校验的输入（后端版本下限）不能只进不出：`backends.yaml` 声明 `version` 后，plan 报告的 `## Unverified Assumptions` 必须逐后端列出「declared, not verified」；未声明时不凭空生成默认值（曾默认 `>=0.1.0`） |
| 字段校验错误可定位 | test_loader | 字段校验失败时错误消息指明文件、JSONL 还给出行号（`path:3:`），按 pydantic 错误类型译成中文并带边界值（`应大于等于 0`），不再出现 pydantic 原始英文输出、`Value error, ` 前缀与文档链接；单次最多列 3 条并汇总总条数 |
| 时间戳格式可定位 | test_loader | telemetry 的 `timestamp` 必须在模型边界可解析为 ISO 8601：坏时间戳的报错带文件与行号（此前要等到排序阶段才暴露，只有路径没有行号） |
| 无解瓶颈分布 | test_diagnostics + test_candidate_generator + test_scorer + test_cli | 无可行方案时报出淘汰分布（超过池可用卡数/显存放不下/质量不足/超预算/TTFT/ITL/容量余量各若干），为 0 项不出现；各类原因分别计数不互相顶替；若结论建立在保守默认画像上，另行指出「N 个组合没有任何可用校准画像」；一个组合都没枚举到时（模型与后端精度无交集、TP/PP 全不兼容）另行指出「候选空间为空」并指向 supported_precisions/tp_values |
| 画像缺失的口径 | test_profile_lookup + test_cli | 空 `profiles` 列表在模型边界即被拒绝（`profiles 不能为空`），不再静默降级；画像存在但一条都匹配不上时，无解报错追加「没有任何可用校准画像，请先补齐画像再判断该换池还是加卡」；同一组合重复查询只计一次 |
| Workload 峰谷识别 | test_workload_analyzer | 明显峰谷判为有时间模式；均匀流量（含跨窗口边界、完整窗口不足 3 个、低量整窗口计数差 ≤1 条）不误报；两段突发 + 中间整段空闲（非空桶仅 2 个、完整窗口 4 个）必须判出时间模式且 valley=0（此前的「非空桶 < 3 直接返回」守卫与之矛盾） |
| 短 trace 突发识别 | test_workload_analyzer | 观测时长 < 60s 时窗口退化为「时长/4」：30s 内前 10% 时间的尖峰识别为 burst_ratio > 2（此前恒为 1.0，与均匀流量无法区分）；均匀短 trace 不因窗口变小凭空出现突发；≥ 60s 仍按整 60s 归一化 |
| 零跨度 trace 披露 | test_workload_analyzer + test_reporter + test_e2e | 全部记录同时间戳（或只有一条记录）时无法测量 RPS，报告必须声明「按 1 秒跨度假设」并提示用真实时间戳重新导出，而不是把记录数当实测吞吐；有正跨度的 trace 不得出现该声明 |
| 亚秒跨度不得当实测 | test_workload_analyzer | 跨度 < `MIN_MEASURABLE_SPAN_MS`（1000ms）时不得按实测折算：2 条间隔 1ms 的请求曾算出 2000 RPS，plan 全判「TTFT 超 SLO」并报「无可行方案，请加卡/换池」。现在与零跨度同样退化为「记录数 / 1 秒」并标记 `rps_span_unknown`；跨度恰好 1s 时仍按实测（不标记） |
| 超上下文窗口披露 | test_reporter | P99 input + P99 output > `max_model_len` 时，装不下的请求在后端会被截断/拒绝、KV 估算按窗口封顶，报告必须显式告警并限定「下面的容量与延迟只对装得下的流量成立」；装得下时不得出现该告警 |
| 观测速率与规划速率对账 | test_reconciler | plan 记录规划速率（`planned_avg_rps` / `planned_peak_rps`）；telemetry 峰值超过规划峰值 2 倍时，reconcile 必须声明「观测负载远超规划假设、方案的容量来自那个速率、请用真实 trace 重跑 plan」，不能只给出扩副本动作；倍数以内或旧 plan（字段缺失）不告警 |
| 并发/批量假设披露 | test_workload_analyzer + test_reporter | `estimated_concurrency` 由「单 token 服务时间」假设（20ms decode + 0.5ms prefill）推出，又被「× 1.5」用来定 `max_num_seqs`；报告须在数字旁与 `## Unverified Assumptions` 两处声明这是假设而非实测，并说明真实延迟更高时并发与批量都偏小 |
| 响应「峰值显存」的真实含义 | test_candidate_generator + test_reporter | KV/峰值显存按 trace 的 P99 上下文（`min(input_p99 + output_p99, max_model_len)`）预留，不是按 `max_model_len` 预留：方案记录 `kv_sizing_context_tokens`，报告在 `## Memory Estimation` 写出这个数字，并在它小于窗口长度时告警「显存余量不是最坏情况上界」（32768/5800 → 长上下文的 KV 约是假设序列的 5.6 倍，几条长请求就能吃光余量），`## Unverified Assumptions` 同步声明峰值/余量只对观测负载成立；上下文恰好按窗口预留时不告警；旧 plan（无该字段）不凭空写出估算口径 |
| KV 高位时禁止缩容 | test_reconciler | 缩容把同样并发压到更少副本，单副本 KV 按 `replicas/(replicas-1)` 放大（2→1 即翻倍）：副本 2、GPU 连续 6 窗 15%、KV 92%（dtype 已是最低占用）时，旧实现同时输出 `scale_replicas 2 → 1`（risk=low）与「KV 92% 请人工评估扩容」，照做单副本 KV 约 184%。现在缩容要求最近窗口与均值都不超过 KV 高水位，否则置 `low_util_blocked_by_kv` 并在报告写明投影占用；KV 有余量（50%）时缩容照常发生，副本数已为 1 时仍走 `low_util_unactionable` |
| 突发流量的 SLO 判定 | test_workload_analyzer + test_scorer + test_reporter + test_e2e | 延迟/SLO 判定按峰值并发（`peak_concurrency = peak_rps × 同一 Little's law 系数`），与容量余量用的 `peak_rps` 同源：旧实现按平均并发算出 174ms、判「在 SLO 内」，而峰值并发 66.1 / 2 副本 = 33 > 批量上限 16，要排 3 轮、批内负载系数 1.6，实际约 835ms，超了 800ms 的 SLO（且比正确方案贵 60%）；报告在突发时同时写出平均并发与 `Peak concurrency`，`peak_concurrency` 缺省 0 时回退平均并发（旧产物/手工构造），任何流量下峰值并发都不得低于平均并发 |
| PP>1 的估算口径披露 | test_reporter | runtime profile 的键是 `(gpu_type, backend, precision, tp)`，没有 `pp` 维度：只能走 PP=2 的 70B 方案曾拿到 P95 TTFT 433ms、容量余量 55.54% 和 `High confidence (1.00): Profile data available for this configuration`，读者会以为 PP=2 拓扑也被校准过。现在 `PP>1` 时 `## Estimated Latency` 追加 ⚠️（说明数字来自单段画像、流水线 bubble 未建模、容量余量是上界），置信度行补「该画像描述的是 TP 单段拓扑」，`Why this pp` 同步写明；`PP=1` 时不出现任何多余行 |
| 备选表 Trade-off 不得只凭 TTFT 概括 latency | test_reporter | `_describe_tradeoff` 只比较 TTFT：备选 batch 上限更大的典型形态是「TTFT 更低（排队波次更少）但 ITL 更高（单批更大）」，旧实现照写 `lower latency`，与备选逐 token 更慢的事实相反。现在 TTFT/ITL 同向才用概括词，混合方向拆开写（`lower TTFT, higher ITL`），单侧差异只写有证据的那一项（ITL 持平时写 `higher TTFT` 而非 `higher latency`） |
| 观测负载远超规划假设时不得报「可接受」 | test_reporter + test_cli + test_invariants | plan 的副本数/容量余量/延迟估算全部来自 `traffic.jsonl` 的速率。三个场景的 telemetry 峰值分别是 21/5.5/8.5 req/s，而 plan 是按 0.50/0.18/0.25 req/s 选型的（42×/30×/34×）：报告第一段已列出这条警告，末尾却照旧写 `No action needed. Current deployment is within acceptable parameters.`，CLI 更只打「无需调整：当前部署在可接受范围内」。现在报告在无动作时输出 `Plan input is out of date (N× the planned peak)` 并用它替代健康声明，CLI 同步输出「观测负载远超规划假设」并要求重跑 plan；错误率提示里「延迟与 SLO 正常」的前提也把 plan 时效性计入 |
| KV 刚越过高水位（均值未达标）时不得声称健康 | test_reconciler + test_cli | 「持续偏高 → 换 fp8」看的是全程均值，而均值恰好会平均掉正在爬升的当下窗口：9 个窗口 KV 50%→92%（均值 70%）、延迟与 GPU 全程正常时，旧实现零操作零标记，报告一边印着 `KV max=92%`、一边写 `No action needed / within acceptable parameters`，CLI 更直接输出「无需调整：当前部署在可接受范围内」。现在最近窗口越线、均值未过线且本轮没有任何降 KV 手段时置 `kv_high_rising`（含 `latest_kv` / `avg_kv` / `windows_above_high`），报告与 CLI 都必须说明「已越线、尚未持续、本次不换 dtype、但不在可接受范围」；全程 92%（均值已越线）走 `kv_high_unactionable` 不重复标记；本轮已建议降批量时不加该标记 |
| 报告生成 | test_reporter | plan 报告各分支、reconcile 报告（含无数据时区分「数据不足」与「无需调整」、冷却压制时区分「被压制」与「健康」、错误率偏高时区分「异常」与「健康」、产出动作时错误率偏高改由 `## Unresolved Signals` 段落输出且不再写「延迟与 SLO 正常」、无动作但另有延迟/容量信号时同样不写「延迟与 SLO 正常」，仅错误率单独成立时才保留该判断） |
| 扩展性（新后端/新 GPU） | test_backend_extensibility | 仅改配置即可进入搜索空间，无硬编码后端名单 |
| 后端能力一致性（属性） | test_invariants | 固定种子变异 30 组配置：推荐与备选方案的精度/TP/PP/KV dtype 必须在该后端声明范围内，prefix cache / chunked prefill 只在后端 features 支持时启用——越界不会抛异常，但产物拿去启动会直接失败 |
| 属性测试（固定种子） | test_invariants | 随机变异模型/池/后端/SLO 共 40 组与随机遥测 40 组，统一校验不可妥协的性质：推荐与备选方案的 TTFT/ITL、单卡显存、容量余量、卡数（池容量与 GPU 预算）都真的在约束内，成本等于卡数×单价；闭环动作不得空转（改前=改后）、扩容不得越过池容量与 GPU 预算、副本/并发/TP 不得降到非法值、冷却期内不得重复动作；`within acceptable parameters` 不得与遥测中的风险信号（OOM/KV 过高/错误率/延迟越界/长期低利用）同时出现。种子固定，失败可复现到具体那一组 |

---

## 1. 配置合法性

**文件**: `tests/test_candidate_generator.py`

| 用例 | 验证内容 |
|------|----------|
| `test_tp_divides_kv_heads` | 所有候选方案的 TP 值必须整除模型的 num_kv_heads |
| `test_pp_divides_layers` | 所有候选方案的 PP 值必须整除模型的 num_layers |
| `test_infeasible_memory_excluded` | bf16 TP=1 在 48GB GPU 上不可行的配置被排除 |
| `test_prefix_cache_influenced_by_workload` | Prefix Cache 启用条件依赖覆盖率和复用率双重检查 |

**文件**: `tests/test_candidate_generator.py`（`TestMaxNumSeqsMemoryFit`）

| 用例 | 验证内容 |
|------|----------|
| `test_keeps_decided_when_feasible` | 估算值放得下时直接采用，只探测一次（常见路径零额外开销）|
| `test_bisects_to_largest_feasible` | 放不下时二分取「显存能容纳的最大 max_num_seqs」|
| `test_returns_none_when_floor_infeasible` | 连下限 16 都放不下才判定组合不可行 |
| `test_floor_is_the_minimum` | 收敛结果不低于 16 |
| `test_generator_clamps_instead_of_dropping` | 回归：高并发 + 长上下文不再报「无可行方案」，候选显存均在 95% 上限内 |

**文件**: `tests/test_scorer.py`（`TestMaxNumSeqsRationale`）

| 用例 | 验证内容 |
|------|----------|
| `test_unclamped_batch_cites_concurrency` | 未触发显存收敛时不出现「受显存约束」这类误述 |
| `test_low_concurrency_batch_cites_floor_not_tier_cap` | 回归：低并发下批量来自下限 16，理由须写「不足下限」，不得再写「批量余量」或「受档位上限约束」（旧文案两条约束都没生效却都写进理由）|
| `test_tier_cap_batch_cites_tier_cap` | 并发推导值超过档位上限时点名档位上限（48GB→128）|
| `test_mid_concurrency_batch_notes_tier_cap_not_binding` | 介于下限与档位上限之间时说明批量按并发推导且未触及档位上限 |

**文件**: `tests/test_scorer.py`（`TestBatchLimitAwareLatency`）

| 用例 | 验证内容 |
|------|----------|
| `test_cap_not_binding_matches_unbounded` | 批次上限高于每副本并发时，TTFT/ITL 与「无上限」完全一致（上限不紧时不得凭空加罚）|
| `test_cap_binding_adds_queue_waves_to_ttft` | 回归：每副本并发 30 超批次上限 24 时按 2 轮排队放大 TTFT（旧实现只看「并发/副本数」，把超上限方案估成与上限 64 一样快）|
| `test_itl_saturates_at_batch_cap` | 批内并发饱和在 `max_num_seqs`，ITL 不再随每副本并发无限外推 |
| `test_over_cap_plan_not_reported_within_tight_ttft` | 回归：超批次上限的方案不再被判为满足「上限不生效时」的 TTFT 门槛 |

**文件**: `tests/test_candidate_generator.py`（`TestReplicasSizedByCapacityDemand`）

| 用例 | 验证内容 |
|------|----------|
| `test_replicas_sized_to_satisfy_capacity_headroom` | 回归：长输入（P90 4k）+ 低并发 + 短输出时，副本数按吞吐口径补到 2（此前只按并发算得 1，单副本容量余量为负会在评分阶段被整条淘汰）|
| `test_default_profile_fallback_keeps_concurrency_based_replicas` | 无 profile（source=default）时不按保守猜测值放大副本数，避免成本虚高 |
| `test_headroom_close_to_one_requires_proportional_replicas` | 余量越接近 100%，按吞吐反推的副本数越多（0.2→2 副本、0.75→4 副本）；`1.0` 本身已在 SLO 模型层被拒绝 |

**文件**: `tests/test_loader.py`（`TestBackendsConfigStructure`）

| 用例 | 验证内容 |
|------|----------|
| `test_explicit_backend_name_conflicting_with_key_rejected` | 回归：spec 显式 `name` 与映射键不一致时加载期报错，不再静默覆盖成映射键 |
| `test_explicit_backend_name_matching_key_accepted` | 显式 `name` 与映射键一致属冗余写法，不报错且方案名称仍取自映射键 |

**验证思路**: 对生成器输出的所有候选方案逐一断言硬约束，确保非法配置不会泄漏到评分阶段。

---

## 2. GPU 数量约束

**文件**: `tests/test_candidate_generator.py`

| 用例 | 验证内容 |
|------|----------|
| `test_gpu_count_constraint` | TP × PP × Replicas ≤ SLO 定义的 maximum_gpu_count |
| `test_total_gpu_count` | TP × PP × Replicas ≤ 资源池可用 GPU 数 |
| `test_replicas_scale_with_load` | 高流量场景生成更多副本 |

**验证思路**: 同时验证 SLO 层面和物理资源层面的 GPU 约束。

---

## 3. 显存估算

**文件**: `tests/test_memory_estimator.py`

| 用例 | 验证内容 |
|------|----------|
| `test_model_weight_bf16_tp4` | Qwen3-32B bf16 TP=4 → ~14.9 GB（数值验证）|
| `test_model_weight_fp8_tp4` | FP8 权重为 BF16 的一半 |
| `test_model_weight_tp1_vs_tp4` | TP=1 是 TP=4 的 4 倍 |
| `test_model_weight_pp2` | PP=2 减半单卡显存 |
| `test_kv_cache_per_token` | 按公式验证单 token KV 字节数（65536 bytes）|
| `test_kv_cache_fp8_halves` | FP8 KV 为 auto(bf16) 的一半 |
| `test_total_memory` | 总显存在合理范围内 |
| `test_feasible_tp4_h800` | TP=4 H800 80GB 可行 |
| `test_infeasible_tp1_bf16` | TP=1 bf16 在 48GB 上不可行 |
| `test_concurrency_affects_memory` | 增加并发 → 增加显存 |
| `test_context_length_affects_memory` | 增加上下文 → 增加显存 |
| `test_kv_sizing_context_recorded`（在 `test_candidate_generator`）| 方案记录 `kv_sizing_context_tokens = input_p99 + output_p99`：报告里的「峰值显存/显存余量」必须能反查到假设了多长的请求 |
| `test_kv_sizing_context_capped_at_model_window`（在 `test_candidate_generator`）| P99 上下文超过 `max_model_len` 时记录窗口长度，不会写出比模型窗口还长的假设 |

**验证思路**: 对公式的每个因子独立测试（精度、TP、PP、并发、上下文），确保乘除关系正确。

---

## 4. TP、PP 和 Replica 资源计算

**文件**: `tests/test_memory_estimator.py` + `tests/test_candidate_generator.py`

| 用例 | 验证内容 |
|------|----------|
| `test_model_weight_tp1_vs_tp4` | TP 切分线性降低单卡权重 |
| `test_model_weight_pp2` | PP 切分线性降低单卡权重 |
| `test_total_gpu_count` | 总 GPU = TP × PP × Replicas |
| `test_replicas_scale_with_load` | 副本数随流量需求增加 |

**验证思路**: TP 和 PP 影响单卡显存，Replica 影响总资源和吞吐。三者的乘积关系通过组合验证。

---

## 5. SLO 判断

**文件**: `tests/test_scorer.py`

| 用例 | 验证内容 |
|------|----------|
| `test_slo_hard_constraint` | 极严格 SLO 下评分器不崩溃 |
| `test_slo_filters_violating_plans` | 不满足 TTFT/ITL 约束的方案被过滤 |
| `test_cost_ranking` | 满足 SLO 的前提下按成本排序 |

**验证思路**: 使用极严格 SLO（50ms TTFT, 5ms ITL）验证方案确实被过滤；使用宽松 SLO 验证排序逻辑。

---

## 6. 方案排序

**文件**: `tests/test_scorer.py`

| 用例 | 验证内容 |
|------|----------|
| `test_cost_ranking` | minimize_cost 目标下低成本方案排前 |
| `test_goodput_ranking_differs_from_cost` | 不同优化目标产生不同的分数差距 |
| `test_at_least_scored` | 方案有分数且大于 0 |
| `test_rationale_generated` | 方案包含 tp、precision 等决策理由 |
| `test_clamped_batch_is_explained` | 批量被显存从「并发 × 1.5」收敛时，rationale 与 decision_report 写明「受显存约束 X → Y」 |
| `test_unclamped_batch_cites_concurrency` | 未触发收敛时按并发推导说明，且不出现「受显存约束」误述 |
| `test_cheaper_larger_tp_with_other_replicas_not_called_poor_value` | 回归：更大 TP 方案只是副本数更少（21.0/h → 12.0/h）时，理由须点名「2 副本 vs 推荐 7 副本」「差异含副本数影响」，不得判成「性价比不足」（旧文案把便宜 40% 的方案说成性价比不足，真正落选原因是容量余量 47% vs 74%）|
| `test_same_replicas_alt_attributes_cost_to_tp` | 存在同副本数对照时选它，成本倍数才只反映 TP 代价 |
| `test_cheaper_same_replicas_alt_not_called_poor_value` | 同副本数但总卡数不变（PP 更小、成本 1.0 倍）时也不断言「性价比不足」，改说「综合得分更低」|
| `test_tp_one_does_not_claim_sharding` | 回归：TP=1 时理由不得写「切分到 1 张 GPU，减少单卡显存压力」（TP=1 根本没有切分，单卡显存压力未被缓解），须说明「单卡放得下、省去跨卡通信」|
| `test_larger_tp_keeps_sharding_reason` | TP>1 时仍说明「切分到 N 张 GPU，降低单卡显存」，并保留 NVLink 说明 |
| `test_larger_tp_worse_latency_is_stated_as_regression` | 回归：更大 TP 的 P95 TTFT 反而更差（scenario_2 的 TP=4 158.39ms vs TP=8 171.92ms）时，理由须写「反而变差约 14ms（158.39ms → 171.92ms）」而非「未见改善」 |
| `test_larger_tp_sub_ms_delta_not_rounded_to_zero_gain` | 回归：差值不足 1ms 时写「未见改善」，不得写「仅改善约 0ms」 |
| `test_larger_tp_improvement_still_reported_with_magnitude` | 对照：更大 TP 确实更好时仍报出改善幅度（约 52ms），不误判成倒退 |

**验证思路**: 通过构造同配置不同副本数的方案对，验证排序受目标函数权重影响。

---

## 7. Profile 缺失时的降级逻辑

**文件**: `tests/test_profile_lookup.py`

| 用例 | 验证内容 |
|------|----------|
| `test_exact_match` | 精确匹配 → confidence=1.0, source="exact" |
| `test_interpolation` | 同 GPU 不同 TP → 线性插值，值在两端之间 |
| `test_missing_falls_to_default` | 完全未知配置 → 保守默认值, confidence≤0.3 |
| `test_low_confidence_on_scaled` | 跨 GPU 缩放 → confidence<0.8 |
| `test_repeated_lookup_hits_cache` | 回归：同一 `(gpu, backend, precision, tp)` 重复查询只统计一次并返回同一份结果（否则候选生成器与评分器各查一次，同一组合被降级计数两遍） |
| `test_degradation_warning_none_when_every_lookup_is_exact` | 回归：全部精确命中时不产生汇总告警（正常路径保持安静）|
| `test_degradation_warning_aggregates_combinations` | 回归：多组合降级聚合成一条，含缺口组合数、涉及几种 gpu/backend/precision、待补示例 |
| `test_degradation_warning_caps_samples` | 回归：汇总里的示例条数有上限（`MAX_DEGRADED_SAMPLES`），缺得再多也不会重新变成刷屏 |
| `test_degraded_profile_warnings_are_aggregated`（test_e2e） | 回归：示例场景首跑只打一条「profile 覆盖不足」，逐组合明细不再以 WARNING 出现 |
| `test_estimate_never_beats_same_card_measured` | 回归：跨 GPU 缩放结果不得优于同卡实测档位（L40S bf16 估算曾快于同卡实测 fp8）|
| `test_cap_applies_beyond_measured_tp` | 封顶前实测档位按 TP 缩放到目标 TP（tp=1/2/8 均成立）|
| `test_overhead_not_lower_than_measured` | runtime 开销估算不低于同卡实测值 |
| `test_cap_skipped_without_same_card_measurement` | 同卡无实测数据时不封顶，保持原 ×0.8 缩放 |
| `test_empty_profiles` | 空 profile 列表 → 不崩溃，返回默认 |

**验证思路**: 逐级验证降级路径，确保置信度随数据可用性递减且估算值保守。

---

## 8. Reconcile 的连续窗口判断

**文件**: `tests/test_reconciler.py`

| 用例 | 验证内容 |
|------|----------|
| `test_single_spike_no_action` | 1 个窗口违反 → 不触发 |
| `test_exactly_two_windows_no_action` | 恰好 2 个窗口违反 → 不触发（阈值为 3）|
| `test_exactly_three_windows_triggers` | 恰好 3 个窗口违反 → 触发操作 |
| `test_slo_violation_triggers_action` | 5 个连续窗口违反 → 触发 |
| `test_four_windows_low_util_no_scale_down` | 4 个窗口低利用率 → 不触发缩容（阈值为 5）|
| `test_scale_down_reports_capacity_shortfall` / `test_scale_down_with_ample_capacity_is_quiet`（test_reconciler）+ `test_scale_down_capacity_shortfall_is_reported_in_summary` / `test_reconcile_flags_scale_down_below_capacity_floor`（test_cli） | 回归：缩容砍掉的不只是单卡 KV 余量，还有**供给**。plan 以 2 副本规划、`estimated_capacity_headroom = 0.21`（刚过 20% 门槛），连续 6 窗 GPU 15% / KV 30% / 延迟正常时，旧实现只给一行 `scale_replicas 2 → 1 (risk=low, confidence=0.70)`；同一份规划流量压到 1 个副本上余量实为 `1 − (1 − 0.21) × 2 = −58%`。现在按 `replicas/(replicas−1)` 投影容量余量，低于 `minimum_capacity_headroom` 时置 `scale_down_capacity_shortfall`（不拦动作——低负载缩容本身正确），CLI 与 `decision_log.md` 都写明「21% → −58%（门槛 20%），若流量回到规划峰值请先重跑 plan」；对照是余量 0.92 时的缩容照常发生且不带该提示 |
| `test_five_windows_low_util_triggers_scale_down` | 5 个窗口低利用率 → 触发缩容 |
| `test_interrupted_violation_resets_counter` | 中间正常窗口重置连续计数 |
| `test_duplicate_rows_in_one_window_do_not_confirm` | 同一 5 分钟窗口内的 3 行记录只算 1 个窗口，不触发调整（重复行不能凑满「3 个连续窗口」）|
| `test_window_gap_breaks_consecutive_streak` | 中间缺窗口（10:00 与 13:00/13:05）不拼成连续违反，仅计 2 窗口 |
| `test_contiguous_windows_still_confirm` | 真正相邻的 3 个窗口仍按原逻辑触发（对照用例）|
| `test_pending_violation_flagged_instead_of_healthy` | 未达确认阈值时标记 `pending_ttft_violations`，报告写「确认中」而非「无需调整」|
| `test_confirmed_streak_survives_cooldown_suppression` | 已达 3 窗阈值但被冷却压制时，`pending_ttft_violations` 仍写入并披露「已连续 3 窗违反但未执行操作」|
| `test_confirmed_low_util_streak_survives_suppression` | 达 5 窗缩容阈值被冷却压制时，`pending_low_util_windows` 同样披露 |
| `test_suppressed_pool_suggestion_renders_manual_selection` | 回归：被冷却压制的 `change_gpu_pool` 建议（to_value 留空待人工）在 CLI 与 decision_log 渲染为「需人工指定目标池 / target requires manual selection」，不显示空箭头 |
| `test_cooldown_discloses_trigger_reason`（test_reporter）| 回归：冷却压制的建议必须带出 `action.reason`（`Trigger: OOM detected (10 events in the last 5 windows)`）——OOM 没有 `pending_*` 兜底披露，只留字段名时正文看不出压的是 OOM 还是缩容 |
| `test_cooldown_without_reason_does_not_emit_empty_trigger`（test_reporter）| 对照：摘要缺 `reason`（旧调用方）时不输出空的 `Trigger: .` 残句 |
| `test_cooldown_notice_discloses_trigger_reason`（test_cli）| 回归：CLI 冷却提示同步写「（触发原因：…）」，并保留「需人工指定目标池」 |
| `test_pending_low_util_with_suppressed_scale_down_blames_cooldown`（test_cli）| 回归：被压制的就是 `scale_replicas` 时，低负载提示直接写明「处于冷却期未缩容」，不再退回「可能被冷却期、错误率门禁或 KV 投影约束拦下」的猜测列表 |
| `test_pending_low_util_with_other_suppressed_action_names_cooldown`（test_cli）| 对照：被压制的是别的动作（换池）时写「冷却期拦下了全部候选（含缩容）」并指向「见上一条被压制建议」，不再有「可能被…」的猜测列表 |
| `test_confirmed_ttft_streak_with_suppressed_scale_up_names_cooldown`（test_cli）| 回归：冷却期压制扩容时，已达 3 窗阈值的 TTFT 提示写「本该执行的变更处于上次操作的冷却期内被压制（被压制建议：`scale_replicas`，replicas 1 -> 2）」，删掉「可能被冷却期或错误率门禁压制：请核对原因」（`SafeguardEngine.is_allowed` 只有冷却与单次单操作，错误率从不拦动作） |
| `test_confirmed_ttft_streak_without_cooldown_points_at_decision_log`（test_cli）| 对照：没有冷却期时不臆造压制机制，改为「本次未产出可执行动作，请核对 decision_log」 |
| `test_reconcile_cooldown_suppressed_ttft_is_not_a_guess_list`（test_cli）| 端到端：同一份 telemetry 连跑两次，第二次落在冷却期内，CLI 与 decision_log 同时把根因指向被压制建议（`held by the post-action cooldown … is the suppressed suggestion above`） |
| `test_confirmed_streak_names_the_cooldown_as_the_holder`（test_reconciler）| 回归：`cooldown_blocked` 在场时报告把「已达阈值的违反」与上一条被压制建议连起来，而不是只说「no action was made this cycle」 |
| `test_reconcile_cooldown_disclosure_carries_trigger_reason`（test_cli）| 端到端：orchestrator → reporter 链路携带 `reason`，decision_log 出现 `Trigger: OOM detected` |
| `test_trend_unknown_below_three_samples` | 回归：样本不足 3 个时 `_trend` 返回 `unknown`（1 个窗口切不出前后两段、2 个窗口各段仅 1 点），不再谎报 `stable`；3 个点起才判 `increasing` |
| `test_analysis_marks_trend_unknown_when_windows_insufficient` | 回归：1–2 个窗口的分析摘要里 TTFT/ITL/队列深度趋势均为 `unknown` |
| `test_unknown_trend_surfaced_with_note`（test_reporter）| 回归：窗口不足时报告写 `trend=unknown` 并追加「a trend needs at least 3 windows」说明，不会兜底成 `stable` |
| `test_missing_trend_field_falls_back_to_unknown`（test_reporter）| 回归：分析字典缺 `trend` 字段时兜底 `unknown`，不能说成 `stable` |
| `test_pending_itl_violation_flagged` | ITL 连续违反 2 窗口（未达 3 窗）标记 `pending_itl_violations` 并写进报告 |
| `test_pending_low_utilization_flagged` | 利用率偏低 4 窗口（未达 5 窗）标记 `pending_low_util_windows`，不报「无需调整」|
| `test_memory_action_keeps_latency_violations_visible` | 回归：OOM 触底后只切 KV dtype 时，TTFT/ITL 连续 6 窗违反仍写入 `unaddressed_*_violations`，报告写「does not address it」而非沉默 |
| `test_ttft_action_still_discloses_itl_breach` | 回归：TTFT 与 ITL 同时连续越线、动作只为 TTFT 选档时，ITL 仍写入 `unaddressed_itl_violations`（`mitigating: true`）并写「was not sized for it」 |
| `test_only_confirmed_metric_is_disclosed` | 只披露真正连续越线的指标：TTFT 正常、ITL 越线时不得带出 TTFT |
| `test_unaddressed_latency_notice_after_action`（test_cli）| 回归：CLI 在有动作的轮次仍打印「已连续 6 个窗口违反 TTFT SLO（1600ms > 阈值 800ms）…并不处置这条延迟违反」 |
| `test_unaddressed_latency_key_in_unresolved_key_set`（test_cli）| 新键进 `UNRESOLVED_SIGNAL_KEYS`，避免「延迟与 SLO 正常」前提判断漏掉它 |
| `test_reconcile_discloses_latency_breach_beside_memory_action`（test_cli）| 端到端：OOM + 延迟连续违反的轮次，CLI 与 decision_log 同时给出动作与未处置的延迟违反 |
| `test_batch_reduction_for_kv_still_discloses_latency_breach` | 回归：KV 临界只能降批量时，2 倍 TTFT 越线仍披露，且措辞是「不是按这条 SLO 选的档」（`mitigating: true`）而非「不处置」 |
| `test_latency_selected_action_does_not_repeat_its_own_streak` | 对照：动作本身就是为延迟选的档时不重复披露，避免同一件事写两遍 |
| `test_reconcile_discloses_itl_breach_when_action_targets_ttft`（test_cli）| 端到端：动作只为 TTFT 选档时，CLI 与 decision_log 仍点出同时越线的 ITL（6 窗 80ms > 45ms） |
| `test_unaddressed_latency_notice_when_action_mitigates_queueing`（test_cli）| CLI 的「不是按这条 SLO 选的档」措辞与「并不处置」措辞互斥，两档文案各归其位 |
| `test_threshold_mean_float_error_still_discloses_latest_spike`（test_reconciler）| 回归：3 窗错误率 `0.05000000000000001/0.0/0.1` 的均值落在 5% 阈值的浮点容差带内，`is_error_rate_elevated` 判未超标而旧的 `error_rate_rising` 要求严格 `avg <= 0.05` 不成立，两个信号同时不置位、最新窗 10% 失败率仍打印「No action needed」；现均值与最新窗口共用同一容差判据 `_above_error_threshold`，容差带内的窗口也不计入 `windows_above`，并含「全窗恰在阈值不置位」对照组 |
| `test_kv_high_threshold_float_edge_avoids_dtype_switch`（test_reconciler）| 回归：3 窗 KV 均为 `0.9000000000000002`（均值同值 > 0.9 但在浮点容差带内），旧严格比较误报 `change_kv_cache_dtype` 且理由打印自相矛盾的 "KV cache utilization high (90%)"；现 KV 临界/偏高/缩容余量/不可执行/上升及 `_tp_halving_overflows_memory` 统一共用 `_above_ratio_threshold`，边界返回 `[]` 且不置 `kv_high_rising`/`kv_high_unactionable`；对照 `0.92` 仍切 fp8 且理由含 "high (92%)" |
| `test_tp_halving_at_half_kv_does_not_claim_overflow`（test_reconciler）| 回归：KV 恰为 `0.5000000000000001`（均值 > 0.5 但在容差带内）时，旧 `* 2 > 1.0` 误判 TP 减半会溢出并改提 `change_gpu_pool`，理由却写 "observed KV cache utilization 50%"；现返回 `change_tp 4 → 2` 且理由不含 "would not fit"；对照 `0.55` 仍提 `change_gpu_pool` 且理由含 "observed KV cache utilization 55%" |
| `test_historical_oom_is_not_current_memory_pressure`（test_reporter）| 回归：`oom_historical` 已置位的 20 窗遥测（总计 OOM 2 次但最近 5 窗无 OOM）+ 单副本低利用，旧输出层按累计 `total_oom` 把成本提示写成「本周期存在显存压力（OOM 或 KV 接近上限）」，与同报告「最近 5 窗无 OOM」矛盾；现共用 `has_active_memory_pressure`，恢复「单副本无法缩容」措辞且仍输出历史 OOM 披露 |
| `test_latest_error_spike_just_above_threshold_keeps_precision`（test_reporter）| 回归：错误率上升披露中 5.04% 曾被 `:.0%` 压成「5%, above the 5% health threshold」，均值 4.5% 也曾被压成阈值本身；现采用 `format_percent` 按需保留最多两位小数并去掉尾随 0，60%/5% 仍简洁、越线与未越线可区分 |
| `test_kv_suppressed_scale_down_projects_from_blocking_average`（test_reconciler）| 回归：前 9 窗 KV 99%、最新一窗 40%（均值 93%）触发 `low_util_blocked_by_kv` 时，旧投影用最新值 40% × 2 = 80%（低于 90% 高水位），与「KV 压力导致不缩容」矛盾；现按 `max(latest, avg)` 投影为 186% |
| `test_scale_down_capacity_shortfall_at_zero_headroom`（test_reconciler）| 回归：合法 `estimated_capacity_headroom=0`（新产物带 `planned_avg_rps`/`planned_peak_rps`）缩容时曾因 `headroom > 0` 门控跳过 `scale_down_capacity_shortfall`；现照常披露 0% → −100%，旧产物（无 planned 速率、默认 0）对照组仍不误报 |
| `test_action_reasons_keep_precision_just_above_thresholds`（test_reconciler）| 回归：动作 reason 的 `:.0%` 把 KV 临界 95.04% 印成 `critical (95%)`、把 TP 减半拦截的观测 KV 50.04% 印成 `utilization 50%`，判定越线而数字等于阈值；现统一走 `_format_percent`（最多两位小数、去尾随 0），51%→55% 既有对照仍通过 |
| `test_unresolved_signal_percentages_keep_precision_above_thresholds`（test_cli）| 回归：报告层修复后 CLI 仍用 `:.0%` 把 5.04% 印成「均值 5%」「最近窗口错误率 5% 已超过 5% 健康阈值」；现 CLI 共用报告层 `format_percent`，覆盖错误率均值、上升提示、KV 无手段/上升、缩容被 KV 压制与容量余量塌陷等所有比例展示 |
| `test_empty_supported_precisions_rejected_at_load`（test_loader）| 回归：`model.yaml` 的 `supported_precisions: []` 曾通过加载期逐项校验，plan 阶段才报无可行方案；现加载期即报「supported_precisions 不能为空」，非空列表对照仍通过 |
| `test_fractional_constraint_and_pipeline_loss_keep_precision`（test_reporter）| 回归：plan 报告把用户声明的 `minimum_capacity_headroom=0.125` 印成 12%、把 PP=8 的 87.5% 效率损失印成 88%；现统一走 `format_percent`，摘要与 `Required minimum` 均为 12.5%、流水线损耗为 87.5% |
| `test_remaining_report_percentages_keep_precision`（test_reporter）| 回归：reconcile 报告其余 `:.0%`/`:.1%` 展示（GPU/KV 原始指标、Elevated error rate 5.04%→5.0%、KV 无手段/上升、缩容被 KV 压制、容量余量塌陷）均改用 `format_percent`；黄金样例仅比例文本变化，语义断言与现有报告测试同步更新 |
| `test_tradeoff_headroom_and_tp_reason_keep_precision` / `test_prefix_cache_rationale_keeps_precision_below_thresholds`（test_scorer）| 回归：未选择更大 TP 的容量余量 25.04% vs 24.6% 曾被印成 25% vs 25%，覆盖率 29.96%/复用率 19.96% 曾被印成 30%/20%（与「需 >30%」矛盾）；现 planner 理由统一走共享 `format_percent`，CLI 显存余量 77.8% 同步精确为 77.84%，三场景计划产物仅比例文本变化 |
| `test_recent_oom_phrase_covers_oom_window_across_gap`（test_reconciler）| 回归：窗口 16 有 OOM、窗口 20 干净且中间缺窗时，旧实现写「1 event in the last 1 window」（最后一窗其实是干净的）；现「最近 N 窗内有 OOM」的 N 会拉长到覆盖实际计入的 OOM 窗口（封顶 5），仍保留末尾连续观测覆盖口径用于历史 OOM 的「无 OOM」声明 |
| `test_non_finite_metric_rejected` / `test_reconcile_load_rejects_nan_headroom`（test_loader）| 回归：DeploymentPlan 是唯一未禁用非有限数值的输入模型，plan 里 `estimated_capacity_headroom: .nan` 可静默读入，导致 `> 0` 恒为假、缩容时跳过容量余量塌陷投影；现 `allow_inf_nan=False` 对 score/成本/延迟/两类余量拒绝 NaN/±Inf，有限值对照正常加载 |
| `test_overflowing_param_count_rejected_at_load`（test_loader）| 回归：`"9"*400` 与 `"1"+"0"*300` 能通过参数量正则并加载（前者 float 成 inf，后者 ×1e9 溢出），直到读取 `param_count` 才裸 `OverflowError`；现要求解析值与 ×1e9 换算均有限，加载期拒绝，405B 合法对照仍可解析 |
| `test_sub_one_param_count_rejected_after_truncation` + `test_one_param_count_boundary_still_accepted`（test_loader）| 回归：参数量的正数校验拦不住截断为 0——`"0.0000000001B"`、`"0.0000000009"` 换算后 `int()` 得 0，与显式 `0B` 一样让所有权重显存按 0 计算、候选显存虚宽；现要求取整后的整数参数量 ≥ 1，恰好 1 个参数的边界仍可加载 |
| `test_larger_tp_worse_latency_pair_not_rounded_equal`（test_scorer）| 回归：「反而变差约 Nms（A → B）」两端曾用 `:.0f`——推荐 800.6ms 对更大 TP 的 801.4ms 会印成「变差约 1ms（801ms → 801ms）」，两端相同却称变差；现两端用 `format_number`，scenario_2 产物同步为 158.39ms → 171.92ms（报告与 deployment_plan.rationale） |
| `test_upscale_rationale_keeps_fractional_ms_precision`（test_scorer）| 回归：延迟 SLO 顶高副本数的理由行曾用 `:.0f`——显式 SLO 799.6ms / 44.7ms 被写成「SLO 上限 800ms / 45ms」，与用户配置不符；估算值与两个上限现均用 `format_number`，保留实际小数 |
| `test_duplicate_parallelism_rejected` + `test_duplicate_precisions_rejected` + `test_duplicate_kv_cache_dtypes_rejected`（test_loader）+ `test_duplicate_model_precisions_rejected`（test_loader）| 回归：`tp_values`/`pp_values`/`supported_precisions`/`supported_kv_cache_dtypes` 重复项未被校验——候选生成器按列表直接穷举，同一组合（如 tp_values [1,2,2] 或 kv dtype [auto,auto]）会产出完全相同的候选并挤占 top-2/3 备选名额；现四类列表在加载期拒绝重复 |
| `test_declared_end_to_end_budget_violation_keeps_precision`（test_reporter）| 回归：e2e=12285.3995ms、预算 12285.2ms 时告警曾被 `:.0f` 印成「12285ms > 12285.2ms」，看起来没有超额；共享 `format_number` 现让越线行保留所需小数（场景输出 8237.12/64429.49/47895.01ms），整数值仍简洁，既有 12285ms 对照不变 |
| `test_plan_e2e_warning_keeps_precision_when_budget_rounds_to_same_ms`（test_cli）+ `test_end_to_end_formula_is_reproducible_with_fractional_operands`（test_reporter）| 回归：推算 e2e 在摘要行与 CLI 仍按 `:.0f` 取整——预算设为 8237ms 时终端打印「8237ms 已超过 … p99_e2e_ms=8237ms」自相矛盾，报告摘要 8237ms 与下一行越线告警 8237.12ms 也不一致；现两处共用 `format_number`，场景产物摘要同步为 8237.12/64429.49/47895.01ms，公式复算误差 < 0.005ms，整数值（12285ms）对照保持不变 |
| `test_unaddressed_latency_notice_keeps_boundary_precision`（test_cli）+ `test_unaddressed_latency_report_keeps_boundary_precision`（test_reconciler）| 回归：未处置延迟告警的 `latest_ms`/`threshold_ms` 与报告 TTFT/ITL 汇总行曾按 `:.0f` 取整——实测 800.4ms 超过 800ms 阈值会印成「800ms > 阈值 800ms」，且同一报告写 `TTFT max=800ms`；现统一 `format_number`，越线行显示 `latest 800.4ms vs the 800ms limit`，场景一汇总行保留 908.33/39.83ms，整数值不变 |
| `test_p95_latency_line_keeps_boundary_precision_against_slo`（test_reporter）| 回归：`Estimated Latency` 的 P95 TTFT/ITL 曾按 `:.0f` 取整，估算 799.6ms 对 SLO 799.7ms（能通过严格过滤）被印成「800ms (SLO: 799.7ms)」，看起来越线；现改用 `format_number`，场景产物变为 285.12/158.39/277.41ms（ITL 16.3ms），与公式操作数一致 |
| `test_oversized_context_boundary_keeps_precision`（test_reporter）+ `test_plan_context_boundary_warning_keeps_precision`（test_cli）| 回归：百分位线性插值使 P99 上下文可为 4096.01 token，略超 4096 窗口时报告与终端曾按 `:.0f` 印成「4096 tokens > max_model_len = 4096」/「= 4096 token 已超过 max_model_len=4096」看不出越界；现统一 `format_number`，显示 4096.01 且示例场景产物不变 |
| `test_reconcile_low_util_with_historical_oom_not_called_current_pressure`（test_cli）| 回归：CLI 端到端 20 窗仅第 3 窗 OOM 2 次、GPU 5%、副本 1，旧输出同时出现「最近 5 窗无 OOM」与「本周期存在显存压力」；现输出「无法进一步缩容」与历史 OOM 提示，且不含「本周期存在显存压力」 |
| `test_scale_up_at_budget_treats_zero_memory_headroom_as_full`（test_reconciler）| 回归：plan 快照 `peak=80GB / headroom=0.0`（峰值等于单卡显存，合法 100% 占用）且观测 KV 30%、池 8 卡已满时，旧代码把 `headroom <= 0` 当旧产物缺字段而返回 `change_tp 4→2`（减半后需 160GB 必然 OOM）；现仅以 `peak <= 0` 标记缺失，判否并改建议 `change_gpu_pool`，理由含 "per-GPU memory already 100% used (plan estimate)" 与 "would not fit"；旧产物（peak=0）对照仍保留 `change_tp` |

**验证思路**: 在精确边界上测试（N-1 不触发、N 触发），确认连续性检查正确。

---

## 9. Cooldown 和防震荡逻辑

**文件**: `tests/test_safeguards.py`

| 用例 | 验证内容 |
|------|----------|
| `test_cooldown_blocks_action` | 冷却期内（距上次操作 <3 窗口）阻止新操作 |
| `test_cooldown_allows_after_period` | 冷却期后（距上次操作 ≥3 窗口）允许操作 |
| `test_cooldown_boundary_exactly_three_windows` | 冷却边界恰为 3 窗口（delta=2 阻断、delta=3 放行） |
| `test_doc_cooldown_example_matches_safeguards` | 回归：直接读 `docs/closed-loop-control.md` 的防震荡示例驱动 `SafeguardEngine`——示例标「冷却期」的窗口（7、8）必须阻断、标「满 3 窗口」的窗口（9）必须放行；此前同段结语写成「阻断其后 3 个窗口」（等价 4 窗口）与示例自相矛盾，代码/测试全绿也发现不了 |
| `test_no_previous_action_allowed` | 无历史操作时允许操作 |
| `test_single_action_per_cycle` | 同一周期第二个操作被拒绝 |
| `test_load_state_distinguishes_missing_from_corrupt` / `test_load_state_marks_non_utf8_unreadable`（test_reconciler） | 回归：`load_state()` 对「无状态文件」返回空 `StateSnapshot`，对四种损坏形态（非法 JSON、顶层非对象、字段缺失、字段非整数）分别给出 `unreadable`/`not_a_dict`/`missing_field`/`invalid_window`，非 UTF-8 归为 `unreadable`——此前全部折叠成 `None`，与首次运行无法区分 |
| `test_load_state_rejects_non_integer_window_types`（test_reconciler） | 回归：`last_action_window` 为数值字符串 `"12345"`、浮点 `12345.7`、布尔 `true/false` 或容器时，`int(value)` 曾静默转成整数（布尔 `false` 变窗口 0，冷却期直接失效）而不披露历史损坏；现仅接受 JSON 整数，其余归为 `invalid_window`，正常整数对照片仍通过 |
| `test_corrupt_state_file_warns_instead_of_silently_dropping_cooldown`（test_cli） | 状态文件损坏时终端打印「reconcile_state.json 无法使用…冷却期不生效」，`decision_log.md` 写 `Cooldown history unreadable`；首次运行（无状态文件）零告警 |
| `test_reconcile_discloses_unreadable_cooldown_state`（test_e2e） | 端到端：状态文件字段被改成字符串仍产出动作，`analysis_summary.state_ignored_reason == "invalid_window"` 且产物披露冷却不生效 |

**验证思路**: 模拟不同时间点的操作请求，验证 cooldown 和单次单操作约束。

---

## 10. 高风险操作识别

**文件**: `tests/test_safeguards.py`

| 用例 | 验证内容 |
|------|----------|
| `test_high_risk_flagged` | change_tp 被标记为高风险 + requires_restart |
| `test_scale_replicas_low_risk` | scale_replicas 是低风险 |
| `test_classify_risk_change_precision` | change_precision → high, restart=True |
| `test_classify_risk_change_gpu_pool` | change_gpu_pool → high, restart=True |
| `test_classify_risk_change_tp` | change_tp → high, restart=True |
| `test_classify_risk_change_kv_cache` | change_kv_cache_dtype → medium, restart=True |
| `test_classify_risk_adjust_batch` | adjust_max_num_seqs → low, restart=False |

**验证思路**: 逐类型验证风险分级和重启标记，确保高风险操作不会被静默执行。

### 扩容上限的双口径（预算 vs 池容量）

| 用例 | 验证内容 |
|------|----------|
| `test_scale_up_stops_at_pool_capacity_below_budget`（test_reconciler） | 回归：池 8 卡、预算 16 时，2 副本 × TP4 已占满整池，不再建议 3 副本 = 12 卡（集群没有这些卡），改为 change_tp 且理由写 `pool capacity (8/8 GPUs used)` |
| `test_scale_up_within_pool_capacity`（test_reconciler） | 池内还有空卡时照常 scale_replicas |
| `test_scale_up_uses_budget_when_pool_capacity_is_larger`（test_reconciler） | 池容量大于预算时以预算为准，理由点明 `GPU budget (8/8 GPUs used)` |
| `test_gpu_pool_capacity_recorded`（test_candidate_generator） | 每个候选方案记录的 `gpu_pool_capacity` 等于其所属池的 `count` |
| `test_gpu_pool_capacity_shown` / `test_gpu_pool_capacity_absent_for_legacy_plan`（test_reporter） | 报告给出池可用卡数；旧 plan（字段缺失）不凭空写出该行 |
| `test_no_alternatives_explained` / `test_alternatives_table_rendered_when_present`（test_reporter） | 回归：只有一个可行方案时不再渲染「只有表头」的空备选表，改为说明其余候选被 SLO/显存/质量/预算淘汰或去重；有备选时照常出表 |
| `test_plan_without_pool_capacity_loads`（test_loader） | 旧 plan 文件缺该字段时正常加载为 `None`，扩容退化为只看预算 |

### 字段校验失败的错误信息

**文件**: `tests/test_loader.py`（`TestFieldValidationErrorMessage`）

| 用例 | 验证内容 |
|------|----------|
| `test_telemetry_error_carries_path_and_lineno` | 回归：第 3 行记录缺字段时报 `path:3:`，原因译成「缺少必填字段」，消息中不含 `errors.pydantic.dev`（此前直接把 `ValidationError` 冒到 CLI，既无文件名也无行号） |
| `test_traffic_error_carries_path_and_lineno` | traffic.jsonl 同样带行号定位到坏记录 |
| `test_many_field_errors_are_truncated` | 一次 7 处字段错误时只列 3 条并追加「（共 7 处字段错误）」，避免淹没关键信息 |
| `test_yaml_error_has_no_lineno_suffix` | YAML 配置是单文档，路径后不拼接 `:None` 之类的伪行号 |
| `test_invalid_timestamp_reports_error` / `test_timestamp_error_points_to_offending_line` | 坏时间戳的报错带文件与**行号**（第 2 行坏就报 `:2:`）；此前时间戳只在加载后排序时解析，报错没有行号 |
| `test_timestamp_validation_applies_to_model_construction` | 校验器在模型边界生效：不经文件、直接构造 `TelemetryRecord` 也拒绝坏时间戳，避免库调用方绕过校验后在窗口换算处崩掉 |
| `test_range_violation_is_localized_with_bound` | 回归：越界译成中文并带上边界值（`gpu_utilization: 应小于等于 1.0`），不再夹英文 `Input should be ...` |
| `test_type_error_is_localized` / `test_enum_error_is_localized` | 回归：类型错误译为「应为整数（无法解析）」，枚举错误保留合法值清单但把说明译成中文 |
| `test_custom_validator_message_has_no_value_error_prefix` | 自定义校验器的中文原因不再被 pydantic 的 `Value error, ` 前缀包着 |
| `test_backends_error_carries_path` | 后端配置校验失败同样带文件名与中文原因，不裸抛 `ValidationError` |
| `test_unmapped_error_type_keeps_original_message` / `test_ctx_view_tolerates_missing_placeholder` | 对照：未收录的错误类型保留原文；ctx 缺占位符时渲染为空串，报错路径本身不会崩 |

### 无可行方案时的瓶颈分布

**文件**: `tests/test_diagnostics.py` + `tests/test_candidate_generator.py`（`TestDivisibilityGuards`）+ `tests/test_scorer.py` + `tests/test_cli.py`

此前无解只报「请检查约束条件」，运维无法判断该换池、加卡、换精度还是放宽 SLO。现在生成/评分各剪枝点分别计数，无解时报出淘汰分布。

| 用例 | 验证内容 |
|------|----------|
| `test_empty_when_nothing_recorded`（test_diagnostics） | 一条都没记录时 `describe()` 返回空串，报错尾部不会多出一个悬空「：」 |
| `test_every_reason_rendered`（test_diagnostics） | 10 类淘汰原因（各带数量）都能出现在文案里 |
| `test_zero_counts_are_omitted`（test_diagnostics） | 为 0 的原因不出现，避免「0 个 TTFT 超 SLO」这类噪音 |
| `test_divisibility_pruning_is_counted` / `test_layers_indivisible_pruning_is_counted`（test_candidate_generator） | TP 不整除 KV heads、PP 不整除层数的剪枝分别计数（每个 GPU 池各计一次） |
| `test_pool_capacity_pruning_is_counted`（test_candidate_generator） | 单副本卡数超过池可用卡数时计入「超过池可用卡数」，不与显存不足混淆 |
| `test_quality_pruning_is_counted`（test_candidate_generator） | 质量保持率低于下限单独计数（对应处置是换精度或放宽下限） |
| `test_rejection_reasons_are_counted` / `test_capacity_rejection_counted_separately`（test_scorer） | 评分阶段 TTFT 超 SLO 与容量余量不足分别计数，不互相顶替 |
| CLI 无解报错断言（test_cli） | 报错含「共评估 N 个组合」与具体瓶颈原因（如「显存放不下」），不再只有「请检查约束条件」 |
| `test_empty_profiles_rejected`（test_profile_lookup） | 空 `profiles` 列表在模型边界被拒绝，原因为「至少需要一条校准画像」（此前静默降级） |
| `test_no_matching_profiles` / `test_source_counts_dedup_repeated_lookup`（test_profile_lookup） | 画像存在但全不匹配时降级到默认档并计入 `default_hits`；同一组合重复查询只计一次，不把组合数算翻倍 |
| `test_empty_profiles_reports_clear_error` / `test_unmatched_profiles_points_at_missing_calibration`（test_cli） | CLI 侧：空画像文件直接报加载错误；画像一条都匹配不上时，无解报错追加「没有任何可用校准画像，请先补齐画像再判断该换池还是加卡」 |
| `test_plan_reports_exact_confidence` / `test_plan_flags_degraded_confidence`（test_cli） | 终端摘要必须给出推荐方案置信度：精确匹配时说明来源；把 H800 画像挪到别的卡后推荐方案只能走缩放/默认，输出必须含「上线前请在目标卡压测验证」且不得再声称「精确匹配校准画像」 |
| `test_empty_pools_rejected`（test_loader） | 空 `gpu_pools` 在模型边界与加载边界都被拒绝（`gpu_pools 不能为空`），不再让它走到「无法生成任何可行部署方案」 |
| `test_empty_gpu_pools_reports_clear_error` / `test_empty_candidate_space_gets_actionable_hint`（test_cli） | CLI 侧：cluster.yaml 一个池都没声明时报 `gpu_pools 不能为空`；模型与后端精度无交集导致零组合枚举时报「候选空间为空」并指向 `supported_precisions`，两者都不泄漏 traceback |
| `test_confidence_level_matches_profile_lookup_sources`（test_reporter） | 报告与 CLI 共用的置信度分档（1.0 exact / 0.7 interpolated / 0.5 scaled / 0.3 default）与边界值（0.8/0.6/0.4 归入高档），防止两处各写一份阈值后漂移 |
| `test_zero_span_marks_rps_as_assumed`（test_workload_analyzer） | 全部记录同时间戳（或只有一条记录）时观测跨度为 0，RPS 退化为「记录数 / 1 秒」的假设值，必须标记 `rps_span_unknown`；有任何正跨度时不得误报 |
| `test_sub_second_span_is_not_treated_as_measured_rps`（test_workload_analyzer） | 跨度 1ms 的两条请求曾被算成 2000 RPS（实测折算），导致 plan 把所有组合判成 TTFT 超 SLO 并报「无可行方案」；跨度为 `MIN_MEASURABLE_SPAN_MS` 以下时应退化为 2 RPS 并标记 `rps_span_unknown`，恰好 1s 时按实测且不标记 |
| `test_rps_span_unknown_disclosed` / `test_rps_basis_note_absent_when_span_measured`（test_reporter） | 跨度为 0 时报告必须声明「RPS 是假设值而非实测」并给出「用真实时间戳重新导出 trace」的补救动作；正常 trace 不得出现该声明 |
| `test_zero_span_traffic_flags_assumed_rps`（test_e2e） | 端到端：同时间戳 trace 走完整 plan 流程后，`workload_summary.rps_span_unknown` 为真且 `decision_report.md` 带该声明 |
| `test_no_solution_with_unknown_rps_span_points_at_traffic`（test_cli） | 回归：50 条同刻记录被读成 50 req/s、80/94 个组合「TTFT 超 SLO」而判无解时，报错只写「显存放不下 / 请先补齐画像」，运维会去加卡换池。现在无解报错必须补一句「观测跨度不足 1 秒、速率按记录数 / 1 秒假设、容量与 SLO 结论可能被高估、先用跨度足够的 traffic 重跑」 |
| `test_plan_warns_when_rps_basis_is_assumed` / `test_plan_no_rps_assumption_warning_for_measured_span`（test_cli） | 同一假设在**有解**时的终端摘要也必须出现（此前只有 `decision_report.md` 有）：同刻 3 条记录 → 摘要打印「按记录数 / 1 秒假设为均值 3 / 峰值 3 req/s、并非实测值」；示例 trace（有正跨度）不得出现该行 |
| `test_reconcile_echoes_applied_thresholds_and_snapshot_source` / `test_reconcile_echoes_explicit_slo_thresholds`（test_cli） | 终端摘要必须打印「生效阈值 + 来源」：快照场景显示 800/45ms 与「plan 快照」，显式 `--slo`（2000/60ms）显示该文件的数值与「显式 --slo 文件」 |
| `test_applied_thresholds_and_source_reported` / `test_threshold_line_absent_without_recorded_thresholds`（test_reporter） | `decision_log.md` 对 explicit/snapshot/default 三态都写出生效阈值与可读来源；产物未记录 `slo_thresholds` 时不得凭空编造阈值行 |
| `test_partial_slo_keeps_snapshot_threshold` / `test_partial_slo_discloses_inherited_threshold` / `test_partial_slo_without_snapshot_warns_on_assumed_threshold`（test_cli） | 回归：只写 `p95_ttft_ms` 的 `--slo` 文件曾把其余阈值整体退回内置默认——快照 ITL=30ms、实测 40ms 的真实违反被判成「可接受范围」。现在逐字段合并：TTFT 用文件值、ITL 沿用快照 30ms 并给出扩容动作；继承值在终端与 `decision_log.md` 都标明「来自 plan 快照」；无快照时继承的是内置默认，按告警（⚠️）披露 |
| `test_partial_explicit_slo_discloses_inherited_threshold` / `test_inherited_threshold_from_default_flagged`（test_reporter） | `decision_log.md` 的 `Thresholds not set by --slo` 只列继承字段（已声明的 TTFT 不得出现），并区分 `plan snapshot (deployment_plan.yaml)` 与 `built-in default` 两种来源 |
| `test_assumed_constraints_disclosed_when_slo_omits_fields` / `test_fully_declared_slo_has_no_assumed_constraints_line`（test_reporter） | 回归：`slo.yaml` 漏写的约束取内置默认值时，报告必须列出具体字段与生效数值（`min quality retention 0.99`、`min capacity headroom 20%`、`max GPU count 16`…），已声明的 TTFT/ITL 不得混进该行；`## Unverified Assumptions` 要写清「更宽松→过度预留、更严格→方案不达标却判为满足」两种后果。六项全声明时不出现任何「内置默认」字样 |
| `test_plan_warns_on_constraints_left_to_builtin_defaults` / `test_plan_no_default_constraint_warning_when_slo_complete`（test_cli） | `plan` 终端摘要同样点名未声明约束（`⚠️ slo.yaml 未声明 …`），已声明字段不得出现；示例场景六项齐全时零提示，避免告警噪音 |
| `test_capacity_headroom_of_one_rejected` / `test_capacity_headroom_below_one_accepted`（test_loader） | 回归：`minimum_capacity_headroom: 1.0` 表示「目标利用率 0」，任何有流量的 trace 都无解；此前放行后所有组合被判「容量余量低于下限」，最终只报「无法生成任何可行部署方案，请加卡/换池」。现在加载期直接拒绝并给出「请改成 0.2~0.5 这类可达的预留比例」，0.99 这类极保守但可达的值仍可加载 |
| `test_candidates_respect_backend_declared_capabilities`（test_invariants） | 属性测试：30 组变异配置下，推荐与备选方案的精度/TP/PP/KV dtype 必须落在**自己选中的后端**声明内，prefix cache 与 chunked prefill 只在后端 features 支持时启用（否则产物拿去启动会直接失败）；沿用固定种子，失败可复现 |
| `test_scale_up_at_budget_rejects_tp_halving_that_would_oom` / `..._keeps_tp_halving_when_memory_fits` / `..._keeps_tp_halving_for_legacy_plan`（test_reconciler） | 扩容撞上限时，「TP 减半」建议必须先过显存关：已占 80%（headroom=0.2）时减半约 160% → 改建议换更大显存池并写明占用百分比；已占 40% 时仍给 change_tp；旧产物缺显存字段时保留原建议（未知即不阻断） |
| `test_scale_up_at_budget_uses_observed_kv_over_stale_plan_estimate`（test_reconciler） | 回归：plan 快照说「放得下」（headroom=0.6，减半后 80%）但观测 `avg_kv` 已达 60% 时，仍必须判否——TP 减半令每卡 KV 需求翻倍到 120%，必然 OOM。改建议换更大显存池，理由写 `observed KV cache utilization 60%` 而不是 plan 估计；否则报告会一边告警 KV 偏高一边建议放大 KV 占用 |
| `test_scale_up_over_budget_does_not_claim_scaled_to_limit` / `..._pool_change_asks_to_raise_budget`（test_reconciler） | 回归：当前占用（2 副本 × TP4 = 8 卡）大于 `maximum_gpu_count=4` 时，理由必须写 `already uses 8 GPUs, above the GPU budget of 4` 而不是自相矛盾的 `8/4 GPUs used`；若因减半 TP 会 OOM 而改建议换池，还要写明「换池不改卡数，预算本身要调」 |
| `test_plan_records_assumed_constraints_for_reconcile` / `test_complete_slo_plan_not_flagged_as_assumed`（test_cli） | 回归：`plan` 已告警「slo.yaml 未声明 P95 ITL」，但 `slo_snapshot` 里的 45ms 与显式声明毫无区别，reconcile 只能写「来源：plan 快照」，把内置默认当成用户声明的目标。现在 plan 产物多写 `slo_assumed_constraints`（只列未声明字段），reconcile 终端输出 ⚠️「plan 快照里的 p95 ITL = 45ms（快照沿用的内置默认值，slo.yaml 从未声明）…从未被声明过」，`decision_log.md` 写 `Thresholds assumed, never declared` + `built-in default from the plan snapshot`；六项齐全时既不写该键也不误报 |
| `test_assumed_snapshot_threshold_flagged_as_never_declared` / `test_partial_explicit_over_assumed_snapshot_warns`（test_reporter） | 报告侧：逐字段来源新增 `snapshot_assumed`，与「用户声明过的快照值」分开；显式 `--slo` 缺项又继承到这种假设值时，提示从 ℹ️「未由 --slo 设置」升级为 ⚠️「never declared by anyone」，指向补全 `slo.yaml` 重跑 `plan` |
| `test_current_deployment_shows_pp_and_pool_capacity` / `test_current_deployment_omits_capacity_for_legacy_plan`（test_reporter） | `Current Deployment` 必须列出 PP 与 GPU 池容量（总卡数 = 副本 × TP × PP，扩容上限取预算/池容量较小者）；旧产物无 `gpu_pool_capacity` 时不写该行 |
| `test_concurrency_uses_documented_per_token_serving_time`（test_workload_analyzer） | 并发估算可被 `ASSUMED_DECODE_MS_PER_TOKEN` / `ASSUMED_PREFILL_MS_PER_TOKEN` 精确复现，且这两个对外披露的数值固定为 20ms / 0.5ms——改常量必须同步报告与文档 |
| `test_concurrency_line_states_serving_time_assumption` / `test_unverified_assumptions_disclose_per_token_serving_time`（test_reporter） | 并发数字旁必须写明「按 20ms decode + 0.5ms prefill 假设推得」，`## Unverified Assumptions` 必须说明该假设同时决定 `max_num_seqs`（并发 × 1.5）以及真实延迟更高时批量与并发都会更大 |
| `test_kv_unactionable_remedy_respects_pool_spare_capacity` / `test_kv_unactionable_remedy_keeps_scale_out_with_spare_gpus`（test_reconciler）+ `test_reconcile_kv_relief_does_not_offer_scale_out_when_pool_is_full` / `test_reconcile_kv_relief_offers_scale_out_when_gpus_remain`（test_cli） | 回归：`kv_high_unactionable` 的文案固定写「consider scaling out or moving to a larger-memory pool」，却不看池里还剩几张卡。实测池容量 4 卡、plan 为 replicas=1 × TP4（正好占满）时，报告同屏印着 `GPU Pool Capacity: 4 GPUs` 与 `consider scaling out`——再开一个副本要 4 张卡，池里一张都没有。现在 `decide_actions` 写 `gpu_footprint`（`used` / `capacity` / `spare` / `gpus_per_replica`），CLI 与 `decision_log.md` 按 `spare ≥ gpus_per_replica` 分档：够一个副本才说「池里还空着 N 张，扩容或换更大显存的池都可以」，不够则改写为「扩容当前不可行……当天能做的只有换更大显存的池（或先扩池）」；对照是默认 8 卡池（方案占 4 卡）保留可扩容口径 |
| `test_kv_critical_batch_reduction_is_not_labelled_unactionable`（test_reconciler） | KV 96% + fp8 权重（auto ≡ fp8，已是最低占用）时产出 `max_num_seqs 128 → 96`，该建议本身降 KV 占用，因此不得置 `kv_high_unactionable`、`decision_log.md` 也不得出现 `no automated relief available`（此前两者同屏自相矛盾） |
| `test_oom_reduction_never_goes_below_planner_floor`（test_reconciler）+ `test_invariants` 中的 `adjust_max_num_seqs` 断言 | 降批量建议不得低于 `MIN_MAX_NUM_SEQS`（=16，与规划器同源）：OOM 分支曾硬编码下限 8，把 `max_num_seqs=16` 降到 9，而规划器不会产出 <16 的配置，下一轮 plan 又抬回去 → OOM→9→16→OOM 震荡；已在下限时应升级为降 KV 精度/换池（与 KV 临界分支一致） |
| `test_quality_constraint_reroutes_floor_relief_to_pool_switch`（test_reconciler） | OOM / KV 临界 + 并发在下限的显存兜底链（切 fp8 → 换池）同样受 `minimum_quality_retention` 约束：plan 侧 0.999 约束下永远不会推荐 fp8 方案，`_memory_relief_action` 此前却无视同一约束切 fp8。修复后约束更严时跳过 dtype 切换直接落到换池兜底（缓解手段换一档，兜底链不断），reason 披露被拦；约束 ≤0.998 照常切 dtype |
| `test_quality_constraint_blocks_kv_fp8_switch` / `test_quality_constraint_below_fp8_retention_allows_switch`（test_reconciler）+ `test_kv_dtype_quality_blocked_not_reported_as_healthy`（test_reporter）+ `test_quality_blocked_kv_notice`（test_cli） | reconcile 切 fp8 KV 须与 plan 侧候选过滤同判 `minimum_quality_retention`：plan 侧 0.999 约束下永远不会推荐 fp8 方案，reconcile 此前却无视同一约束把 KV dtype 切到 fp8——替用户接受他已显式拒绝的质量损失。修复后约束更严（>0.998）时拦下切换、置 `kv_dtype_quality_blocked` 披露两个数值并进未解决信号键集（CLI 与 decision_log 同口径，不再说「无需调整/可接受范围」）；约束 ≤0.998（含等值）照常放行 |
| `test_model_yaml_quality_retention_is_rejected_loudly`（test_loader） | `minimum_quality_retention` 只能配在 `slo.yaml` 的 `constraints` 下：`ModelSpec` 曾保留一个同名但无人读取的字段（三个示例 model.yaml 也写着它），用户在 model.yaml 改值完全不生效，真正生效的是 slo.yaml（scenario_3 是 0.98）。字段已删除，写进 model.yaml 会在加载期报「不支持的字段」 |
| `test_backends_yaml_default_args_is_rejected_loudly`（test_loader） | `BackendSpec.default_args` 曾自称「后端默认启动参数」，三个示例 backends.yaml 与 docs 示例都写着 `disable-log-requests: true` 之类的真实 flag，但 `src` 中无任何读取点：AutoPilot 不生成启动命令，用户设的值既不生效、也不在产物留痕、更无告警。字段已删除，写进 backends.yaml 会在加载期报「不支持的字段」 |
| `test_backends_yaml_unknown_feature_key_is_rejected` / `test_backends_yaml_unread_feature_key_is_rejected`（test_loader） | `features` 只允许候选生成器真正读取的键（`prefix_cache` / `chunked_prefill`）：键拼成 `prefix_cach` 会被 `.get(key, False)` 静默当成「不支持」，方案里直接关掉前缀缓存（实测 `enable_prefix_cache` 由 true 变 false）；三个示例里的 `cuda_graph: true` 则从未被读取过（估算无条件包含 CUDA graph 开销），属空承诺。两者现在都在加载期报「不支持的 feature」 |
| `test_model_yaml_unsupported_architecture_is_rejected`（test_loader） | `ModelSpec.architecture` 曾是自由字符串且无读取点：改成 `moe` 或 `encoder_decoder` 后 plan 产物与 `decoder_only` **逐字节相同**（零告警），因为 KV cache 与权重估算都按 decoder-only 公式硬编码。现在只接受 `decoder_only`，其他取值在加载期报「不支持的架构」 |
| `test_observed_load_far_above_plan_is_flagged` / `test_load_within_plan_factor_is_not_flagged` / `test_plan_without_planned_rps_skips_load_comparison`（test_reconciler） | plan 记录 `planned_avg_rps` / `planned_peak_rps`（规划速率），reconcile 的 telemetry 峰值超过规划峰值 2 倍时必须在 `Telemetry Analysis Summary` 告警「观测速率是规划的多少倍、方案的容量/延迟都来自那个速率、说明输入已过期，请用真实 trace 重跑 plan」；2 倍以内不告警，旧 plan（字段为 `None`）不做比较。修复前示例场景 1 规划 0.5 RPS、实测 21 RPS（42 倍）却只输出「扩到 2 副本」 |
| `test_oversized_context_is_disclosed` / `test_normal_context_has_no_oversize_warning`（test_reporter） | P99 input + P99 output 超过 `max_model_len` 时，候选生成器把 KV 上下文取 `min(…, max_model_len)`（超出窗口的请求会被后端截断/拒绝），但报告曾一字不提，容量与延迟被读成全量流量的结论。现在 Workload Summary 里显式告警并说明 KV 估算按 `max_model_len` 封顶；装得下时不出现该告警 |
| `test_unverified_assumptions_disclose_backend_version_floor` / `test_backend_version_floor_omitted_when_not_declared`（test_reporter） | `backends.yaml` 的 `version` 只是声明：AutoPilot 不读实际部署版本，此前它在任何产物里都不出现，运维会以为版本已被校验（而 prefix cache / chunked prefill 的能力正是按版本假设的）。现在按方案实际用到的后端在 `## Unverified Assumptions` 里披露「declared, not verified」；字段默认值由凭空编造的 `>=0.1.0` 改为 `None`，未声明时不产生该条 |
| `test_partial_slo_uses_same_defaults_as_reconcile_fallback`（test_loader） / `test_default_slo_source_disclosed`（test_reporter） / `test_reconcile_warns_on_default_slo_thresholds`（test_cli） | 回归：内置默认阈值曾有两套（`SloConstraints` 1000/50 vs reconcile 回退 800/45），而 CLI/报告统一宣称「内置默认阈值（TTFT 800ms / ITL 45ms）」。现在三端都引用 `models/slo.py` 的 `DEFAULT_P95_TTFT_MS` / `DEFAULT_P95_ITL_MS`：部分配置（`constraints: {}`）与无 SLO 回退得到同一组 800/45，文案数值也由常量插值，任一侧改写即失败 |
| `test_end_to_end_latency_is_estimated_not_just_ttft_itl` / `test_declared_end_to_end_budget_violation_flagged` / `test_declared_end_to_end_budget_met_has_no_warning` / `test_unverified_assumptions_disclose_end_to_end_is_derived`（test_reporter） | 回归：`p99_e2e_ms` 此前只被透传、任何产物都不提及，报告只写 TTFT/ITL 两行，读者会以为三条 SLO 都被检查过。实测三个内置场景的推算端到端都超出自己声明的预算（8.2s>8s、63.2s>30s、47.9s>15s）。现在 `## Estimated Latency` 固定输出「P95 TTFT + P95 ITL × (P99 输出 token - 1)」推算值，显式声明预算且被超出时告警；默认 10000ms 不告警；`## Unverified Assumptions` 说明它是推算值且不参与候选淘汰 |
| `test_reconcile_plan_with_peak_but_no_avg_rps_does_not_crash`（test_cli）+ `test_plan_with_peak_but_no_avg_rps_does_not_crash`（test_reconciler） | `planned_avg_rps` 是可选字段，只写峰值的 plan 会让 `beyond.get('planned_avg_rps', 0)` 取到 `None`（键存在但值为 None 时默认值不生效），`f"{None:.2f}"` 抛 `TypeError: unsupported format string passed to NoneType.__format__`：reconcile 以裸 traceback 收场、产物不落盘。现在缺均值只报峰值，报告与 CLI 同口径（报告开头那段本就已按可为 None 处理） |
| `test_reconcile_quality_blocked_kv_does_not_claim_dtype_is_lowest`（test_cli）+ `test_quality_constraint_blocks_kv_fp8_switch`（test_reconciler） | 切 fp8 被 `minimum_quality_retention` 拦下时，"生效的 KV dtype 已是最低占用" 是假话：0.999 只能推荐 bf16（2 字节/token），旧实现同时置 `kv_dtype_quality_blocked` 与 `kv_high_unactionable`，终端连印两行（先「已是最低占用…请人工评估扩容或更换更大显存的 GPU 池」，再「切 fp8 被质量约束拦下」），decision_log 两条 note 并列，两条建议互相排斥。现质量拦截只保留专属披露键，`kv_dtype_quality_blocked` 仍在 `UNRESOLVED_SIGNAL_KEYS` 里，不会退回「可接受范围」 |
| `TestChunkedPrefillServingWindow`（test_candidate_generator）+ `test_plan_recommends_servable_config_for_long_window_models`（test_cli） | 推荐方案必须自己起得来：关闭 chunked prefill 时一次前向要装下整条 prompt，预算 < `max_model_len` 的配置会被 vLLM 直接拒绝启动，而 scenario_2（长生成、短输入 P90=763）此前正好推荐 `6104` / `32768` / 分块关闭，只能反过来劝读者自己改配置。现生成端在预算装不下模型窗口时强制打开分块（chunk 压到预算以内），terminal / report 的「请自行修方案」告警随之删除。回归含三支：大窗口 + 短输入必须落到 `enable_chunked_prefill=True` 且 `prefill_chunk_size <= max_num_batched_tokens`；对照（2048 窗口）仍保持关闭、不无谓分块；(窗口 2048/8192/32768 × 输入长/短) 的不变量要求「关闭分块的候选必须预算 ≥ 模型窗口」 |
| `test_plan_warns_when_memory_gb_contradicts_gpu_type` / `test_plan_no_memory_warning_when_memory_matches_type`（test_cli）+ `TestGpuPoolMemoryTypeConsistency`（test_loader） | `cluster.yaml` 里 `gpu_type`（如 `L40S-48GB`）与 `memory_gb`（如 80）描述同一张卡，但前者决定吞吐 / 延迟画像、后者决定显存可行性 / `max_num_seqs` / 余量：复制一个池只改型号名，估算就同时用了两块卡，「按 80GB 判装得下」的方案落到 48GB 卡上即 OOM。现从型号名解析容量并逐一比对，终端与报告都点名；对照要求一致时、型号名不带容量时都不告警 |
| `test_docs_plan_backends_example_loads`（test_loader） | 文档示例同样要能被吃下：`docs/plan.md` §7.1 把一段 backends YAML 当作「能力配置驱动」的范例，示例里却写着 `speculative_decoding: false`——而 `features` 只允许候选生成器真正读取的键，照抄示例直接得到「不支持的 feature: ['speculative_decoding']」，一句规划都跑不出来。现在测试从文档里抽出 `backends:` 代码块喂给 `load_backends`，示例再漂移即失败（对照：`test_backends_yaml_unread_feature_key_is_rejected` 仍要求未知键在加载期报错） |
| `test_plan_excludes_fp8_on_sm80_gpu` / `test_plan_allows_fp8_on_hopper_gpu` / `test_plan_warns_when_gpu_arch_is_unknown`（test_cli） | backends.yaml 的 `fp8 requires gpu_arch >= sm_89` 此前只是 `constraints: list[str]` 里的一行自由文本、从未被解析：A100（sm_80）上照样推荐 fp8 权重 / fp8 KV，vLLM 到引擎初始化才失败。现在按 `estimator/gpu_arch.py` 的型号表剪枝，无解信息里出现「要求 fp8 但该 GPU 架构低于 sm_89」；H800（sm_90）同配置仍可规划出 `precision=fp8`；型号未收录（如 MI300X-192GB）时不猜，按方面各告警一次「没有校验 fp8」 |
| `test_plan_flags_unmeasured_pipeline_parallel` / `test_plan_no_pp_note_when_pipeline_is_one`（test_cli） | 置信度口径：`runtime_profiles` 的键没有流水线维度，PP=2 的 TTFT / ITL 与容量余量直接搬自 TP=4 的单段画像，终端却只写「置信度 1.00（精确匹配校准画像）」。断言 PP>1 时摘要出现「PP=2 从未被实测」「置信度只覆盖单段画像」「50% 效率损失」，PP=1 时不得出现 |
| `test_plan_warns_when_gpu_price_is_zero` / `test_plan_no_price_warning_when_price_measured`（test_cli） | 成本口径：`hourly_cost_per_gpu: 0`（on-prem / 未询价）时「$0.00 / 小时、月 $0」不是免费而是没有价格，`minimize_hourly_cost` 在所有候选上退化成常数，排名只由延迟 / 吞吐 / 质量决定（scenario_1 置 0 后推荐从 TP=4 PP=1 翻成 PP=2）。断言终端打印「所有 GPU 池的 hourly_cost_per_gpu 都是 0 … 不是「免费」，而是「没有价格」」、报告 `## Cost Estimation` 出现 `Cost is unknown, not free`；池有真实单价时两处都不得出现 |
| `test_plan_reports_memory_headroom_is_not_worst_case` / `test_plan_no_worst_case_note_when_sized_at_full_window`（test_cli） | 第五条搬进终端的报告告警：余量按 `min(P99 输入 + P99 输出, max_model_len)` 估，示例场景 77.8% 看着宽裕，但只按 5465 token/序列 算，接近窗口（32768）时单序列 KV 是假设值的 6.0 倍，几条并发的长上下文请求即可 OOM。断言摘要同时给出余量、序列长度、倍数与 OOM 后果；上下文已按窗口封顶时不得再声称「不是最坏情况上界」 |
| `test_plan_warns_when_p99_context_exceeds_window` / `test_plan_no_context_warning_when_trace_fits_window`（test_cli） | 同一对照的第三条：`P99 输入 + P99 输出 > max_model_len` 此前只写进 `decision_report.md`，终端摘要照样打印 `score` 与置信度。现在超窗时摘要打印「P99 输入 + P99 输出 = 5000 token 已超过 max_model_len=4096 …只对装得下的那部分流量成立」；示例 trace 装得下窗口时不得出现该行 |
| `test_plan_warns_when_declared_e2e_budget_exceeded` / `test_plan_no_e2e_warning_when_budget_not_declared`（test_cli） | 同一对照必须出现在**终端摘要**：`p99_e2e_ms` 的超出此前只写在 `decision_report.md`，摘要只给 score 与置信度，读起来像「三条 SLO 都达标」。现在示例场景会打印「推算 P99 端到端 8237.12ms 已超过 slo.yaml 声明的 p99_e2e_ms=8000ms」并给出「降单 token 时间或调大预算」两条路；未显式声明该字段时不按内置默认值告警 |
| `test_p99_warning_drops_add_replicas_when_pool_is_full` / `test_p99_warning_drops_add_replicas_when_gpu_budget_is_full` / `test_p99_warning_keeps_add_replicas_when_a_replica_fits`（test_reporter）+ `test_plan_e2e_advice_names_the_gpu_limit_when_pool_is_full` / `test_plan_e2e_advice_keeps_add_replicas_when_a_replica_fits`（test_cli） | 回归：「加副本」这条建议此前不看额度：把集群改成 4 张卡（方案 replicas=1 × TP4 正好用满）后，报告同屏写着 `Total GPUs: 4`、`GPU Pool Capacity: 4 GPUs`，P99 告警仍建议「add replicas / a faster pool」，终端摘要也照旧建议「加副本或换更快的池」——池里一张余卡都没有，当天无法执行。现在 `scale_out_allowance()` 先算 `replicas × TP × PP` 与 `min(池容量, maximum_gpu_count)` 之差，剩不下一个副本时改写成「加副本需要再 N 张卡，池容量/`maximum_gpu_count` 只剩 M 张：请先扩池/抬高额度」，并有报告（池满、预算满）与终端（池满）三处断言；对照是默认 8 卡集群（方案占 4 张）仍保留原建议 |
| `test_plan_dry_run_without_output_option` / `test_plan_without_output_option_points_at_dry_run`（test_cli）+ `test_dry_run_needs_no_output_dir` / `test_write_output_without_output_dir_raises`（test_e2e） | 回归：`plan` 的 `--output` 曾是 required，`--dry-run` 也一样——与 README「仅打印推荐方案、不写入任何文件」矛盾：用户得先编一个输出目录，还会怀疑它是否被创建/覆盖（实际 dry-run 分支根本不碰该路径）。现在 dry-run 可省略 `--output`，非 dry-run 缺它会在**加载与计算之前**报 `缺少 --output … 请改用 --dry-run`（不是先算一遍再失败）；编排层 `plan_workflow(write_output=True, output_dir=None)` 给出 `ValueError` 而不是在 `mkdir` 处抛 `TypeError` |
| `test_kv_critical_uses_latest_window_not_history_average` / `test_kv_spike_in_older_window_does_not_raise_alarm_now`（test_reconciler） | 回归：KV 从 55% 爬到 98% 时全程均值只有 62%，旧实现拿均值比 95%，CLI 输出「无需调整：当前部署在可接受范围内」，而报告同屏印着 `KV cache utilization: max=98%`——下一个窗口就可能 OOM。现在临界判据取最近窗口，理由写明 `98% in the latest window`；反向也不回退成 `max`（历史尖峰 98% + 之后回落 55% 时不告警），`KV 偏高`（预防性切 fp8）仍按均值 |

---

## 端到端场景测试

**文件**: `tests/test_e2e.py`

| 场景 | 验证内容 |
|------|----------|
| 场景一（客服 Chat）| Plan 启用 prefix cache；Reconcile 检测 SLO 违反 |
| 场景二（长文本）| Plan 关闭 prefix cache；Reconcile 无操作（稳定）|
| 场景三（混合流量）| Plan 输出成本估算和备选方案 |
| Reconcile SLO 来源优先级 | 显式 --slo 逐字段覆盖 plan 快照（未写出的字段沿用快照），快照损坏时回退默认而不崩溃 |
| Reconcile 跨周期 cooldown | 状态持久化生效，连续调用第二次被冷却阻断 |
| `test_backend_without_chunked_prefill_lifts_budget_to_window`（test_candidate_generator）+ `test_backend_without_chunked_prefill_ok_when_window_fits` 与 `test_every_candidate_is_startable`（含 `no_chunk_backend` 参数化）+ `test_plan_lifts_batch_budget_when_backend_cannot_chunk`（test_cli） | 上一轮让「后端支持分块」时自动开分块，但 TensorRT-LLM 一类**不支持**分块的仍然产出 `max_num_batched_tokens=6104` / `max_model_len=32768` / 分块关闭——vLLM 直接拒绝启动，且该配置不参与打分，读者拿到的是一份起不来的推荐。现改为把预算按窗口定容（`max_num_batched_tokens = max_model_len`，预算是被窗口定容的下界而非上限，且不参与延迟/吞吐估算，分数与容量结论不变）。回归：不支持分块 + 32768 窗口必须预算 ≥ 窗口且 chunked=False；对照（2048 窗口）预算不被无谓抬高、分块保持关闭；(窗口 × 输入长/短 × 后端支持/不支持) 的不变量要求「关闭分块的候选其预算必须 ≥ 模型窗口」；场景二端到端跑不支持分块的后端仍规划成功且预算覆盖窗口 |
| `TestLatencyDrivenReplicas`（test_scorer）+ `test_relaxing_capacity_headroom_keeps_a_plan`（test_cli） | 副本数由 `minimum_capacity_headroom` 反推（吞吐/并发口径都要除以 `1 - headroom`），延迟只是评分阶段的事后过滤：把余量从 0.20 放宽到配置允许的 0.0，反推的副本数反而变少、每副本并发变高，TTFT 从 770ms 涨到 864ms 超 800ms SLO，整条组合被淘汰——工具报「无法生成任何可行部署方案」，而满足 SLO 的 8 副本就在同一个池里。现改为延迟超 SLO 时先在池卡数与 `maximum_gpu_count` 允许范围内逐个加副本重算，取满足 SLO 的最小副本数，加满上限仍不满足才淘汰，并把这件事写进 `Why this replicas`。回归：加副本后按实际副本数计成本、只加到刚好够用（少一个副本就超 SLO）、池上限与额度上限都不能突破（两个负向对照断言 `rejected_ttft` 计数）、端到端断言 headroom 0.20 与 0.0 得到同一套推荐配置 |
| `test_oom_recency_measured_in_windows_not_rows` + `test_recent_oom_window_count_matches_observed_coverage`（test_reconciler） | OOM 时效按「最后 N 行记录」算，缺窗时两头都判错：14:10 一次 OOM 之后缺 45 个窗口、18:00/18:05 两窗干净，旧实现把「最后 5 行」当成「最近 5 个窗口」，输出 `change_gpu_pool`（risk=high、需重启）并写「2 events in the last 5 windows」，而那次 OOM 实际在 47 个窗口（约 4 小时）之前；反向则把 20 个窗口的间隔说成「5 个窗口前」。现改为按 `window_index` 差值判断，`recent_window_count` 只声明时间上连续观测到的窗口数。回归：缺窗时 `windows_since_last_oom == 47` 且不产出任何动作、缺口不被算进「最近 N 个窗口」的覆盖（写 2 窗而非 3 窗） |
| `test_historical_oom_window_count_matches_observed_coverage`（test_reconciler） | 回归：历史 OOM 披露的「最近 N 窗没有 OOM」此前取 `min(5, windows_since_last_oom)`，缺窗时把 3 个从未采集的窗口说成已核查干净（写「最近 5 个窗口没有 OOM」）；现在与近期 OOM 措辞同用 `covered_windows`，报告写「none in the last 2 windows」且保留「47 windows ago」 |
| `test_fractional_token_percentiles_keep_precision`（test_reporter）+ `test_plan_e2e_warning_shows_fractional_p99_output_tokens`（test_cli） | 回归：token 百分位由线性插值产生小数，Workload Summary、未验证假设说明与 CLI e2e 告警却按 `:.0f` 取整——场景二顶部输出 P99 印成 3963、公式操作数写 3942.1、假设行又写 3963 tokens，读者按顶部数字复算对不上，终端「(P99 输出 N token − 1)」同样取整。现统一走 `format_number`（顶部/公式/假设/终端均保留必要小数，整数仍简写不带 .0），场景产物同步为精确百分位与 3963.1 / 2977.1 tokens |
| `test_unknown_gpu_warns_for_fp8_kv_cache_without_fp8_weights`（test_candidate_generator） | 回归：未知 GPU 架构只在 `precision == "fp8"` 时告警一次；模型只声明 bf16、后端允许 fp8 KV 时，bf16 + fp8 KV 候选静默放行且终端无任何提示——同一份 sm_89 约束对权重告警、对 KV 不告警。现权重精度与 KV dtype 两条 fp8 路径共用 `_warn_unknown_arch_once` 按 (型号, 方面) 分别去重（文案点明未校验的是权重还是 KV）；对照已知 H800 不触发未知型号告警 |
| `test_fp8_auto_kv_uses_same_quality_retention_as_explicit_fp8`（test_candidate_generator） | 回归：fp8 权重下 `kv_cache_dtype: auto` 就是 fp8 KV（显存估算与评分去重均按此），但质量保持率只对显式 `fp8` 叠加 0.998、auto 仍按 0.995 判：阈值 0.994 时显式 fp8 被剪、auto 却保留，同一物理配置因写法相反；现按生效 KV dtype 统一累乘（0.99301），两种写法同判，并对照阈值 0.993 时均保留 |
| `test_quality_constraint_includes_weight_precision_on_kv_fp8_switch` / `test_floor_relief_quality_gate_includes_weight_precision`（test_reconciler） | 回归：reconcile 切 fp8 KV 的两处质量门禁（KV 偏高预防性切换、并发下限显存兜底）此前只拿 KV 单项系数 0.998 与 `minimum_quality_retention` 比，忽略权重精度已有损失：fp8 权重 + fp16 KV 的方案自身保持率 0.995 在阈值 0.995 下合法（planner 等值放行），但切 fp8 KV 后合并保持率降为 0.995×0.998=0.99301 已违反约束；旧逻辑 0.995≤0.998 误放行，等于替用户接受被 planner 淘汰的配置。现与 planner 共用 `combined_quality_retention` 判定并按合并值拦截/披露（int8 权重 × fp8 KV 同理 0.98802），对照阈值 0.99 时两处均照常放行切换 |
| `test_partial_explicit_over_declared_snapshot_not_escalated_by_other_assumed_field`（test_reporter） | 回归：`decision_log.md` 判断是否把「未由 --slo 设置」升级成 ⚠️ 告警时，曾遍历 `slo_threshold_sources` 全部字段；plan 的 `slo.yaml` 只声明了 TTFT/ITL、未写 `maximum_gpu_count` 等约束时，快照把这些字段记为 `snapshot_assumed`，即使继承的 ITL 明明是声明过的 `snapshot`，报告也升级成「内置默认从未声明，请补全 slo.yaml 重跑 plan」，与同一轮终端给出的普通 ℹ️ 提示矛盾。现只按实际展示的继承阈值来源判定（与 CLI 同口径），对照继承列表确为 `snapshot_assumed` 时仍升级 ⚠️ |
| `test_structural_error_carries_actual_backends_path` / `test_valid_backends_still_load_without_error`（test_loader） | 回归：`load_backends` 只包装 pydantic `ValidationError`，而 `BackendsConfig.from_dict` 的结构错误（未知顶层键、`backends` 非映射/为空、backend spec 非映射）抛裸 `ValueError`：消息里没有真实 `--backends` 路径，顶层键文案还写死 `backends.yaml`，与其余 loader 统一用 `InputLoadError` 携带文件路径的约定不一致。现统一包装为带实际路径的 `InputLoadError`，并删去模型层的硬编码文件名；对照改名后的合法 backends.yaml 仍正常加载 |
| `test_partial_slo_without_snapshot_ignores_stale_assumed_list`（test_cli） | 回归：plan 的 `slo_snapshot` 缺失/损坏但残留 `slo_assumed_constraints` 时，局部 `--slo` 覆盖下继承字段被标成 `snapshot_assumed`，终端与 `decision_log.md` 都写「沿用 plan 快照的 45ms」，而实际已回退到内置默认阈值、快照并不存在。现仅在快照有效时采信 assumed 列表，且 `decision_log.md` 的继承说明改为「from the plan snapshot or built-in defaults」而不再声称继承自 plan；对照有效快照 + assumed 列表仍按 `snapshot_assumed` 披露 |
| `test_interpolated_confidence_includes_latency_caveat`（test_reporter） | 回归：同卡 TP 插值画像的置信度恰为 0.7，报告用 `confidence < 0.7` 判定是否在 Unverified Assumptions 声明「插值/跨卡缩放/默认画像的延迟估算可能有偏差」，把 0.7 与 0.75 排除在外；Confidence 一节已写 Medium/Profile interpolated，CLI 也按 `confidence_level != exact` 提示验证，唯报告漏声明。现统一按 `confidence_level(confidence) != "exact"` 判定；对照精确匹配（0.8/1.0）仍不出现该声明 |
| `test_format_number_never_prints_negative_zero`（test_reporter） | 回归：共享格式化 `format_number(-0.0)` / `format_number(-0.001)` 输出 `-0`，`format_percent` 随之输出 `-0%`，量级小于 0.005 的负值被舍入成负零后仍带负号，在报告/终端里既不是有效数值又像存在微小负偏差。现舍入到两位后若为 `-0.00` 统一输出 `0`；对照真正保留两位非零的负数（如 `-0.006`、`-5%`）仍带负号 |
| `test_unsupported_yaml_tag_raises_input_load_error`（test_loader） | 回归：`load_yaml` 只把 `yaml.compose` 包在 `YAMLError` 捕获中，而未知/自定义标签（如 `!custom`）在随后的 `safe_load` 构造阶段才抛 `ConstructorError`，导致 CLI 输出裸 traceback 而非带文件路径的 `InputLoadError`。现 `safe_load` 同样捕获并转为 `解析 YAML 失败: <path>: ...`；对照合法 YAML 加载不受影响 |
| `test_reconcile_empty_telemetry_does_not_misreport_state_as_future`（test_cli） | 回归：空 telemetry 的 `current_window` 哨兵为 0，orchestrator 仍拿状态文件里的合法 `last_action_window` 与它比较，误报「晚于当前观测窗口（0）」「冷却期不生效」并在报告写 Cooldown history discarded，仿佛检测到时钟回拨/状态篡改。现仅在有 telemetry 观测窗口时才做未来窗口校验；对照长窗口状态文件在空 telemetry 下不再误报 |
| `test_unknown_gpu_warns_for_both_fp8_weight_and_kv_aspects`（test_candidate_generator） | 回归：未知 GPU 的告警去重键此前只有 `gpu_type`，模型同时声明 bf16/fp8、后端支持 fp8 KV 时先触发的「fp8 KV cache」告警把「fp8 权重精度」告警压掉，CLI 只提示一个方面未校验。现按 `(gpu_type, 方面)` 去重，每个方面各告警一次且同一方面在多个 tp/pp/kv 组合下不刷屏；同步更新 `test_plan_warns_when_gpu_arch_is_unknown` 断言两条方面告警；对照已知 H800 不触发未知型号告警 |
| `test_load_yaml_distinct_key_types_not_misreported_as_duplicate` / `test_load_yaml_semantically_duplicate_keys_rejected`（test_loader） | 回归：YAML 重复键检测用 `str(key_node.value)` 比较，既把 safe_load 后共存的 `1` 与 `"1"` 误报为重复键（错误文案还称会被静默覆盖），又漏掉 `true`/`True`、`null`/`~`、`1`/`1.0`、`false`/`0` 这些写法不同但解析后相等、会被 safe_load 静默覆盖的键。现用 SafeLoader 按实际解析值判重（保留原始键名用于路径显示）；对照不同标量类型的独立键正常加载 |
| `test_low_util_does_not_advise_smaller_pool_under_kv_rising`（test_reporter）/ `test_reconcile_low_util_with_kv_rising_does_not_advise_smaller_pool`（test_cli） | 回归：副本 1、GPU 持续低位、KV 最新窗口 92% 但均值 66% 时，决策侧同时置位 `low_util_unactionable` 与 `kv_high_rising`。`has_active_memory_pressure` 未计入 `kv_high_rising`，报告/CLI 一边提示「必要时降低 max_num_seqs 或换更大显存的池」，一边建议「换更小更便宜的池」，同屏两条方向相反的换池建议。现已将 `kv_high_rising` 纳入显存压力；对照历史 OOM 场景仍保留「人工评估换更小池」措辞 |
| `test_rising_counts_are_consecutive_streaks_not_total_windows`（test_reconciler）/ `test_reconcile_rising_wording_reports_consecutive_streak`（test_cli） | 回归：`windows_above` / `windows_above_high` 记录的是截至最新窗口的连续越线数（`_trailing_streak`），旧文案却写成「N 个窗口中 N 个越线」「N of them above」。KV `[95,50,50,50,92]`、错误率 20 窗中首窗 60% 末窗 6% 时实际各有 2 个越线窗口，旧文案显示为 5/20 窗中仅 1 窗越线。现报告与 CLI 均明确为「截至最新已连续 N 个窗口越线 / consecutive streak above」；对照连续/非连续尖峰均验证 |
| `test_out_of_range_metric_rejected` / `test_metric_boundary_values_accepted` / `test_reconcile_load_rejects_negative_cost_and_over_confident`（test_loader） | 回归：DeploymentPlan 的估算字段此前只禁止 NaN/Inf，仍接受负成本、负延迟、越界余量与越界置信度：`estimated_hourly_cost: -500` 让报告打印「$-500.00」「月成本 $-360000」并触发「成本未知（单价为 0）」的矛盾说明；`estimated_memory_headroom: 1.5` 让 reconcile 占用估算 `1 - headroom` 变成负数，峰值显存超单卡容量也判不出 TP 减半会 OOM；`confidence: 1.5` 让 CLI/报告显示「置信度 1.50（exact）」。现为成本/峰值显存/延迟加 `ge=0`，两类余量与 `score`/`confidence` 加 `[0,1]`；对照边界值 0 与 1 及缺省旧 plan 均正常加载 |
| `test_rising_counts_are_consecutive_streaks_not_total_windows`（test_reconciler）括号回归 | 回归：上轮把错误率 rising 文案从「avg 3%，仍低于阈值).**」改写为「avg 3%; consecutive streak ... window(s)).**」时删掉了前括号却留下孤立右括号，decision_log 渲染出 `window(s)).**` 的语法残缺。现改为 `avg 3% (consecutive streak above the threshold: N window(s)).**`，并新增精确括号断言（反向验证旧文案失败）；对照 KV rising 段同样成对括号 |
| `TestBooleanNotCoercedToNumbers`（test_loader） | 回归：Pydantic 宽松模式把 YAML/JSON 布尔值静默转成 0/1 数值——telemetry 的 `error_rate: true` 变成 100% 错误率、`oom_count: true` 变成 1 次 OOM、`p95_ttft_ms: true` 变成 1ms；plan 的 `replicas: true` 变成单副本；SLO `maximum_gpu_count: true` 变成 1，直接触发/抑制 reconcile 动作并扭曲容量结论。现所有外部输入模型继承 `StrictInputModel`，字段注解不允许 bool 时拒绝布尔值（含 loader 带路径的 `InputLoadError`）；对照合法布尔开关（`enable_prefix_cache: true`）与数值边界 0/1 仍正常加载 |
| `test_backend_list_bool_rejected_and_real_bool_feature_accepted` / `test_profile_communication_penalty_bool_rejected`（test_loader）嵌套容器回归 | 回归：上轮 `StrictInputModel` 只检查顶层字段值，容器内的布尔值仍被宽松转换：backends 的 `tp_values: [true]` 静默变成 `[1]`、profiles 的 `communication_penalty: {nvlink: true}` 变成 `1.0`，与顶层布尔转数字同源。现按字段注解递归检查 list/dict/union 元素（注解显式允许 bool 的 `dict[str, bool]` feature 不受影响）；对照合法整数列表与浮点惩罚因子正常加载 |
| `test_load_state_rejects_duplicate_keys`（test_reconciler）/ `test_duplicate_key_state_file_warns_duplicate_instead_of_last_wins`（test_cli） | 回归：`reconcile_state.json` 出现重复键时 `json.loads` 静默 last-wins，例如 `{"last_action_window": 12345, "last_action_window": 12346}` 会悄悄选中后者，导致冷却期错位且产物看似正常历史。现用 `object_pairs_hook` 拒绝重复键并归为 `duplicate_key`，CLI 明确披露「JSON 中存在重复键…冷却期不生效」；对照正常状态文件仍正常读取 |
| `test_invalid_yaml_timestamp_value_reports_path` / `test_invalid_yaml_timestamp_key_reports_path` / `test_invalid_explicit_int_scalar_reports_path` / `test_valid_yaml_timestamp_still_loads`（test_loader）/ `test_invalid_yaml_date_reports_file_path`（test_cli） | 回归：PyYAML 在构造阶段对非法日期字面量（如 `2024-13-45`、`2024-02-30`）与非法显式 `!!int abc` 抛 `ValueError` 而非 `YAMLError`，`load_yaml` 只捕获 `YAMLError`，导致 CLI 仅输出「Error: month must be in 1..12」而丢失「解析 YAML 失败」与文件路径，用户无从定位哪份配置写错日期。现重复键遍历与 `safe_load` 同时捕获 `ValueError` 并转为带路径的 `InputLoadError`；对照合法日期 `2024-02-29` 仍正常加载 |
| `test_self_referential_yaml_alias_does_not_crash` / `test_duplicate_key_inside_anchored_mapping_still_detected` / `test_nested_alias_reuse_does_not_blow_up`（test_loader） | 回归：`yaml.compose` 会把别名解析成同一个 Node 对象，重复键遍历无 visited 保护，自引用别名 `a: &x [*x]` 无限递归抛 `RecursionError`（CLI 只捕获 `RuntimeError/ValueError`，直接裸 traceback），多层别名复用还会指数级重复遍历。现按节点 id 去重只检查一次；对照锚点映射内的重复键仍正常报错，多层复用不再指数展开 |
| `test_mixed_type_unknown_top_level_keys_rejected_cleanly` / `test_non_string_key_in_backend_spec_rejected_cleanly` / `test_string_keys_in_backend_spec_still_load`（test_loader） | 回归：`backends.yaml` 顶层同时出现字符串与整数未知键时 `sorted()` 抛 `TypeError`（`'<' not supported between str and int`）；backend 配置里写成 `1:` 这类非字符串键时 `BackendSpec(**spec)` 抛 `TypeError: keywords must be strings`——CLI 只捕获 `RuntimeError/ValueError`，用户直接看到裸 traceback。现未知键统一转字符串排序，非字符串字段名在加载期给出带路径的清晰 `ValueError`；对照合法字符串键（含 `features`）仍正常加载 |
| `test_top_level_non_string_key_reports_clean_error`（test_loader，10 参数化用例） | 回归：`_validate_model` 用 `Model(**data)` 解包，YAML 顶层出现 `1:` / `true:` 等非字符串键时会在进入 pydantic 前抛 `TypeError: keywords must be strings`，CLI 只捕获 `RuntimeError/ValueError` 会泄漏裸 traceback，影响 model/cluster/profiles/slo/plan 全部配置加载。现改用 `model.model_validate(data)` 并由 `invalid_key` 中文提示给出带路径的 `InputLoadError`（提示键必须是字符串） |
| `test_itl_gpu_saturation_float_edge_reduces_batch` / `test_low_gpu_threshold_float_edge_does_not_scale_down`（test_reconciler） | 回归：GPU 利用率的两个比值阈值比较仍用严格 `>`/`<`，未走 `_above_ratio_threshold` 容差口径：违反窗口 GPU 为 `0.9000000000000001`（报告印 90%）被判为饱和并触发 `scale_replicas`（副本翻倍），6 窗 GPU 为 `0.24999999999999997`（报告印 25%）被判为「低于 25%」触发 2→1 缩容，理由与显示百分比自相矛盾。现新增对称的 `_below_ratio_threshold`，两处阈值比较统一容差判据；对照 95% 仍扩容、24% 仍缩容 |
| `test_itl_slo_boundary_float_edge_not_rejected` / `test_capacity_headroom_boundary_float_edge_not_rejected`（test_scorer） | 回归：评分器对延迟 SLO 与容量余量下限用严格 `>`/`<`，未设浮点容差：base_itl=24ms × PCIe 惩罚 1.35 浮点得 `32.400000000000006` 超过 32.4ms 阈值、decode 余量 `0.19999999999999996` 低于 0.20 下限，数学上恰好达标的唯一候选被误淘汰，工具报「无法生成任何可行部署方案」。现统一走 `_within_limit` / `_at_least`（含 `_fit_replicas_to_latency` 与两处淘汰判定），阈值真正收紧（32.39ms / 0.2001）时仍淘汰 |
| `test_integer_capacity_boundary_does_not_add_extra_replica`（test_candidate_generator） | 回归：容量反推副本数用 `ceil(ratio / (1 - min_headroom))` 未吸附浮点噪声：decode 需求 2.1 倍能力、`min_headroom=0.3` 时理论 `2.1/0.7=3` 副本恰好达标，浮点 `3.0000000000000004` 被 `ceil` 成 4 副本（成本 +33%）。现对整数边界 `isclose` 吸附后再取整；需求抬到 25.3 rps（理论 3.012 副本）仍取 4 |
| `test_queue_waves_integer_boundary_float_edge`（test_scorer） | 回归：延迟估算 `queue_waves = ceil(每副本并发 / max_num_seqs)` 未吸附浮点噪声：峰值并发 16.000000000000004、批次上限 16 时算出 1.0000000000000002 被判 2 轮排队，TTFT 从 440ms 翻倍到 880ms，满足 500ms SLO 的唯一候选被误淘汰。现对整数边界 `isclose` 吸附后 `ceil`；并发真为 16.5（2 轮）且池无余量加副本时仍淘汰 |
| `test_concurrency_estimate_exact_multiple_does_not_add_extra_replica`（test_candidate_generator） | 回归：`_estimate_replicas` 用 `int(needed / max_num_seqs) + 1` 估算并发副本数，恰为整数倍时凭空多 1 副本：并发 20 × headroom 1.2 × burst 1.25 = 30 = `max_num_seqs`，理论 1 副本达标却被算成 2 副本（成本 ×2）。现吸附整数边界后 `ceil`；burst 1.3（需求 31.2/30=1.04）仍取 2 |
| `test_int4_combined_retention_exact_threshold_kept` / `test_quality_constraint_exact_retention_boundary_allows_fp8_switch`（test_candidate_generator / test_reconciler） | 回归：质量保持率由常数相乘得到，`0.96×0.995=0.9631999999999999` 对十进制阈值 0.9632、`0.96×0.998=0.9580799999999999` 对 0.95808 严格比较会误判低于阈值：planner 会剪掉等值合法的 int4 候选，reconcile 会拦截等值合法的切 fp8 KV 并披露 blocked。现统一走 `quality_retention_meets`（`isclose` 容差）；阈值真高 0.9633 / 0.95809 仍分别剔除与拦截 |
| `test_latency_slo_float_error_boundary_not_violation`（test_reconciler） | 回归：reconcile 的 TTFT/ITL 违反连续窗口统计用严格 `>`，未设浮点容差：上游 percentile 聚合给出的 `800.0000000000001ms` / `45.00000000000001ms` 报告按两位小数打印仍是 800ms / 45ms，与阈值相同却连续 3 窗被判违反并触发降批/扩容，与规划器 `_within_limit` 口径分叉。现统一走 `_exceeds_latency_slo`（与规划器同容差，阈值上的浮点噪声视为达标）；明确越线 800.001 / 45.001 仍各自触发 TTFT/ITL 动作 |
| `test_declared_end_to_end_budget_float_error_boundary_not_flagged`（test_reporter） | 回归：plan 报告估算 P99 端到端延迟用严格 `>` 对照 `p99_e2e_ms`，`300 + 15.000000000000002 × 799 = 12285.000000000002` 被 `format_number` 打印为 12285ms，却对预算 12285 输出「12285ms > p99_e2e_ms = 12285.0ms」自相矛盾的超额告警。现通过 `_exceeds_p99_budget` 与规划器/reconcile 共用同容差口径；明确越线 15.0001（12285.08ms）仍告警 |
| `test_output_dir_occupied_by_file_raises_value_error`（test_reconciler） / `test_parent_occupied_by_file_raises_value_error`（test_reconciler） | 回归：`save_last_action_window` 与 `_atomic_write_text` 写入失败时在 except 分支清理临时文件，若父路径被普通文件占用，`tmp.unlink(missing_ok=True)` 抛 `NotADirectoryError` 掩盖原始写入 `OSError`，从 ValueError 契约中泄漏裸 traceback。现清理失败也吞掉 `OSError`，两处均稳定转成带路径上下文的 `ValueError` |
| `test_yaml_set_root_rejected_as_non_mapping`（test_loader） | 回归：`load_yaml` 用 `yaml.compose` 检查顶层节点是否为 `MappingNode`，但 `!!set` 的根节点同样是 `MappingNode`、`safe_load` 却构造出 Python `set`，随后 `assert isinstance(data, dict)` 泄漏裸 `AssertionError`（无文件路径、非 `InputLoadError`，`-O` 下更难排查）。现改为显式类型检查并抛出带实际路径与类型的 `InputLoadError`；对照普通映射与列表根节点仍按原有口径加载/拒绝 |
| `test_format_reference_disambiguates_threshold_collision` / `test_declared_end_to_end_budget_beats_rounding_to_budget` / `test_latest_error_spike_two_decimal_collision_keeps_precision`（test_reporter）/ `test_latest_window_error_spike_two_decimal_collision_keeps_precision`（test_cli） | 回归：`format_number`/`format_percent` 固定两位小数，错误率 0.05004（5.004%）对 5% 阈值仍显示成「5% 已超过 5% 健康阈值 / 5%, above the 5% health threshold」，P99 估算 8000.004ms 对 8000ms 预算显示成「8000ms > p99_e2e_ms = 8000.0ms」；缩容余量、未解决 SLO 与 prefix 覆盖率也有同类阈值撞显示。现支持传 `reference` 阈值按需增加小数位直至可区分；对照已有精度足够（60% / 12285.4ms）保持简洁、值等于参照不补精度循环 |
| `test_end_to_end_formula_keeps_precision_beyond_six_significant_digits`（test_reporter） | 回归：plan 报告端到端公式的 TTFT/ITL 操作数用默认 `:g` 仅保留 6 位有效数字、token 操作数走两位小数 `format_number`，158.3884 + 16.30384 × 799.333 被印成「158.388 + 16.3038 × 799.33」，读者复算与展示结果相差约 0.09ms，违反报告承诺的 0.005ms 复算容差；场景 2/3 产物也实际失真约 0.1ms。现操作数统一保留 15 位有效数字（整数仍不带 `.0`），三场景产物随修复更新真实操作数 |
| `test_low_reuse_only_keeps_precision_below_threshold` / `test_both_low_keeps_reuse_precision_below_threshold`（test_scorer） | 回归：关闭 Prefix Cache 的复用率归因在「仅复用率不达标」与「覆盖率、复用率同时不达标」两个分支仍用两位小数 `format_percent`，复用率 29.996% 对 30% 阈值显示成「复用率仅 30%(需 >30%)」，与结论自相矛盾；同句覆盖率已保留精度、复用率却丢失。现两处均传 `reference=PREFIX_CACHE_MIN_REUSE` 按需增加小数位；对照恰好 30% 的边界保持简洁显示且仍判不达标 |
| `test_pending_itl_with_ttft_suppressed_action_not_misattributed` / `test_pending_low_util_with_suppressed_scale_up_does_not_blame_cooldown` / `test_reconcile_cooldown_dual_breach_itl_not_misattributed`（test_cli）、`test_pending_itl_does_not_claim_ttft_suppressed_action_is_needed`（test_reporter） | 回归：冷却期压制动作跨指标误归因——TTFT 与 ITL 同时连续违反时 `elif` 只产出 TTFT 候选（如 `adjust_max_num_seqs` 64→32），报告与 CLI 却把同一被压制建议写成 ITL「本该执行/需要的变更」；现决策层记录被压制动作 `origin` 并经编排层带入摘要，仅当来源与指标一致才作该断言，否则明确说明该建议针对另一信号、本轮未产出针对该指标的动作；同时低负载缩容提示不再把被压制的扩容建议当作未缩容原因。双延迟端到端用例覆盖真实链路 |
| `test_elevated_error_average_above_threshold_keeps_precision` / `test_latest_error_spike_average_below_threshold_keeps_precision`（test_reporter）、`test_error_average_precision_near_health_threshold`（test_cli） | 回归：错误率均值提示未按 5% 健康阈值保留精度——均值 5.0004% 越线却被印成「Elevated error rate (5%)」/「错误率偏高（均值 5%）」，与 5% 阈值持平；rising 提示中均值 4.99996% 未越线却印成「均值仅 5%」，与紧邻「5% 健康阈值」自相矛盾。现报告三处偏高提示与 CLI 两处偏高提示均传 `reference=ERROR_RATE_HEALTH_THRESHOLD`，两处 rising 均值按该摘要阈值传 reference |
| `test_scale_up_selected_does_not_emit_scale_down_shortfall_warning`（test_cli） | 回归：同轮同时生成扩容（TTFT 违反，2→3）与缩容（低负载，2→1）候选并选中扩容时，旧实现仍在生成缩容候选阶段就写入 `scale_down_capacity_shortfall`，CLI/报告一边建议扩容，一边警告「缩容会把容量余量压到声明下限以下 / The scale-down above is justified」。现把容量投影披露延后到该缩容动作真正被守卫选中时才写入摘要；既有缩容被选中的正向用例保持通过 |
| `test_low_util_with_actionable_kv_high_counts_as_memory_pressure`（test_reconciler）、`test_reconcile_low_util_with_actionable_kv_high_does_not_advise_smaller_pool`（test_cli） | 回归：单副本、GPU 持续低利用且 KV 偏高触发 `change_kv_cache_dtype`（自动省显存防 OOM）时，旧 `has_active_memory_pressure` 只看 rising/unactionable/quality_blocked/OOM，漏掉「KV 偏高但已有自动手段」。报告/CLI 一边建议切 fp8 省显存，一边建议人工换更小 GPU 池省钱。现把 KV 均值或最新值越过 `KV_CACHE_HIGH_THRESHOLD` 也计为显存压力，低利用提示改为「先解决显存压力再评估成本」，历史无压力场景仍保留换小池建议 |
| `test_tp_halving_overflow_reason_keeps_precision_near_half`（test_reconciler） | 回归：KV 均值或 plan 估算单卡占用刚越过 50% 溢出差（如 `0.50000001`）时，旧理由把数值印成「observed KV cache utilization 50% / per-GPU memory already 50% used」却同时声称 TP 减半「would not fit」，50% 翻倍仅 100% 无法自圆其说。现两处格式化传入 `reference=0.5`，显示 50.000001%；既有 50.04% 与误差带内 50% 对照用例保持通过 |
| `test_kv_action_reasons_keep_precision_within_rounding_margin`（test_reconciler） | 回归：KV 均值/最新值刚越过 90%/95% 阈值（`0.90000001` / `0.95000001`，明确超出 1e-12 容差）时，旧动作理由仍分别打印 `high (90%)` / `critical (95%)`，看起来像阈值本身触发 critical/high。现两处格式化传入对应阈值 reference，显示 `90.000001%` / `95.000001%`；既有 92% 正向与误差带内 90% 负向用例保持通过 |
| `test_elevated_error_rate_with_kv_action_does_not_claim_latency_action`（test_reporter）、`test_reconcile_error_rate_with_kv_action_does_not_claim_latency_action`（test_cli） | 回归：高错误率与 KV 偏高（切 fp8 dtype）同周期时并无延迟 SLO 违规，旧报告/CLI 固定写「The action above only addresses the latency/SLO signal / 本次动作只针对延迟/SLO 信号」，把动作触发原因说错并虚构延迟问题。现改为中性的「触发的配置/SLO 信号 / configuration signal it was triggered by」，既保留动作不修失败请求的提醒，也不误归因 |
| `test_kv_watermark_messages_keep_precision_within_rounding_margin`（test_reporter）、`test_reconcile_kv_watermark_messages_keep_precision_near_threshold`（test_cli） | 回归：KV 均值/最新值在 90% 阈值极小余量处（`0.90000001` / `0.89999999`）时，旧报告与 CLI 的「持续偏高」「刚越过高水位」文案把数值印成 90%：前者像 90% 本身就是 high，后者同一句里「最新 90% 已越线、均值 90% 未越线」自相矛盾。现四处格式化传入 `reference=KV_CACHE_HIGH_THRESHOLD`，显示 `90.000001%` / `89.999999%` |
| `test_scale_up_suppresses_scale_down_when_kv_pressure`（test_reconciler） | 回归：副本 2、TTFT 连续违反需扩容、GPU 15%、KV 92%（int4 无 dtype 手段）时，旧实现只对副本 1 做 scaling_up 抑制，副本 >1 仍写入 `low_util_blocked_by_kv`，报告同时建议 `scale_replicas 2→3` 与「缩容被 KV 压力拦下，先降 max_num_seqs 或换大池」。现将 scaling_up 判定提前并覆盖全部副本数：扩容存在时既不再追加缩容候选，也不写抑制披露；既有「副本 2 无扩容仍拦截并披露」「KV 有余量仍缩容」对照片保持通过 |
| `test_latency_fallback_action_suppresses_low_util_cheaper_pool_advice`（test_reconciler） | 回归：副本 1、TP1、GPU 15%、KV 30%、TTFT 连续违反且池容量仅 1 卡时，回退动作为 `change_gpu_pool`（建议换更高算力池），但旧 scaling_up 只认 `scale_replicas` 上调，仍置位 `low_util_unactionable`，报告同时劝人工换更小更便宜 GPU 池省钱，方向完全相反。现任何 TTFT/ITL 触发的缓解动作（含换池/改 TP 回退）均视为扩容侧动作，抑制低利用成本建议；既有只应对 KV 偏高、无延迟动作的用例仍保留标记 |
| `test_low_util_blocked_by_kv_message_keeps_precision_at_watermark`（test_reporter）、`test_reconcile_low_util_blocked_by_kv_keeps_precision_at_watermark`（test_cli） | 回归：低负载缩容被 KV 拦下时，最新/均值处于 90% 高水位极小余量处（`0.90000001` / `0.89999999`）旧报告与 CLI 均打印「KV cache 90%（均值 90%）」却声称 KV 压力阻止缩容，读起来像 90% 本身已算高压。现两处 latest/avg 格式化传入 `reference=KV_CACHE_HIGH_THRESHOLD`，显示 `90.000001%` / `89.999999%` |
| `test_prefix_cache_exactly_thirty_percent_reuse_stays_disabled`（test_candidate_generator）、`test_reuse_float_noise_at_threshold_attributed_to_reuse`（test_scorer） | 回归：Prefix Cache 阈值要求「需 >30%」，但复用率 `1 - 7/10` 的浮点结果为 `0.30000000000000004`，旧 `_decide_prefix_cache` 严格 `>` 把数学上的 30% 判为达标而启用；同口径覆盖率恰好 30% 却被正确关闭，且关闭理由因两项都被判达标而错误归咎「后端未声明支持」。现两处共用 `exceeds_prefix_cache_threshold`（`isclose` 容差），阈值附近展示吸附为 30%，31% 覆盖率与 40% 复用率的正向对照仍启用 |
| `test_load_at_exact_factor_with_float_noise_is_not_flagged`（test_reconciler）、`test_load_beyond_plan_ratio_keeps_decimal_precision`（test_reporter）、`test_reconcile_load_beyond_plan_ratio_keeps_decimal_precision`（test_cli） | 回归：观测峰值数学上恰为规划峰值 2 倍时，浮点噪声（如 0.6000000000000001）令旧严格 `>` 误报「负载远超规划假设」，且报告与终端用 `:.0f` 把 ratio 2.4 印成「2× / 2 倍」，与并排的 1.20 vs 0.50 req/s 不符。现判断复用 `_above_ratio_threshold` 容差，ratio 展示改用 `format_number` 保留两位小数；阈值上方 0.61 的正向对照仍告警 |
| `test_pending_low_util_deferred_for_scaling_names_the_direction`（test_cli）、`test_pending_low_util_deferred_for_scaling_states_reason`（test_reporter）及 scale-up 抑制用例断言（test_reconciler） | 回归：同轮存在扩容方向信号（含延迟触发的换池/改 TP 回退）时 decision_engine 根本不生成缩容候选，冷却期后 pending 低负载却沿用旧文案「所有候选建议（含缩容）都被压制」，凭空声称缩容候选存在且被冷却拦下。现决策层写明 `low_util_deferred_for_scaling`，CLI 说明「本轮存在扩容方向信号，未同时提出缩容」，报告同步注明真实原因；无扩容信号的普通缩容对照不置位 |
| `test_same_replicas_cost_ratio_above_one_keeps_precision` / `test_same_replicas_cost_float_noise_not_called_poor_value`（test_scorer） | 回归：同副本更大 TP 成本高 4% 时，`_explain_larger_tp` 用 `:.1f` 把 1.04 倍印成「其成本约为推荐的 1.0 倍」却同时断言「性价比不足」，展示倍数与结论自相矛盾；成本相同的浮点噪声（如 10.0 与 10.0+1e-13）也会触发该结论。现对倍数采用 `isclose` 容差，越线且舍入到 1.0 时改用 `format_number(ratio, reference=1.0)` 保留有效位（显示 1.04 倍）；恰好 1.0/2.0 倍的既有展示与「综合得分更低」对照保持不变 |
| `test_time_pattern_exact_half_mean_boundary_stays_false`（test_workload_analyzer） | 回归：3 个完整 300s 窗口请求数为 (5, 5, 8) 时，峰谷差与 `mean_rps * 0.5` 数学上都等于 `3/900`，仅因浮点表示相差一个 ULP，`_compute_time_pattern` 严格 `>` 就会把「恰好等于 50%」误判成有峰谷时间模式（报告多报 `Time pattern: yes`）。现改用 `math.isclose` 容差排除阈值噪声；对照 (5, 5, 9) 真实越线仍判 True |
| `test_load_beyond_plan_low_rates_do_not_round_to_zero`（test_reporter）/ `test_reconcile_load_beyond_plan_low_rates_do_not_round_to_zero`（test_cli） | 回归：低速率场景 `observed_peak_rps=0.004`、`planned_peak_rps=0.001` 时，报告与终端用 `:.2f` 并排印成「0.00 req/s ... 0.00 req/s — 4× more」，倍数结论失去可核对依据（均值 0.0005 同样变成 0.00）。新增 `format_rate` 仅在会舍入为 0.00 时保留有效小数，报告/终端四处峰值与均值展示统一替换；正常速率仍保持 `0.50` 两位格式（既有 `sized for 0.50 req/s` 断言不变） |
| `test_plan_report_low_measured_rps_not_rounded_to_zero` / `test_reconcile_report_low_request_rate_not_rounded_to_zero`（test_reporter） | 回归：低速率实测场景 `avg_rps=0.003`、`peak_rps=0.004`（reconcile 请求率同为 0.003/0.004）仍用 `:.2f` 展示，规划报告与基线报告分别印成「Average RPS: 0.00, Peak RPS: 0.00」「Request rate: avg=0.00, max=0.00」，读者会误判为零流量。现统一改用 `format_rate` 保留有效小数；对照 `10.00/15.00` 正常速率展示保持不变 |
| `test_plan_report_low_rate_time_pattern_valley_not_rounded_to_zero`（test_reporter） | 回归：低速率时间模式下 `valley_window_rps=1/300`（约 0.0033）在 Time pattern 行用 `:.2f` 印成「valley=0.00 RPS」，与 `has_time_pattern=True` 并排出现会误导读者以为谷值窗口无流量。`format_rate` 扩展为 ≥0.0001 的值用 6 位有效数字展示（0.00333333），更小值保留原定点展开；报告 Time pattern 行统一替换，正常速率展示不变 |
| `test_plan_worst_case_kv_ratio_just_above_one_keeps_precision`（test_cli） | 回归：显存余量告警的 KV 放大倍数用 `:.1f` 展示，`max_model_len` 仅比 KV 估算上下文大 4% 时（比值 1.04）印成「约为假设值的 1.0 倍」——告警在说余量不是最坏情况上界，数值却与假设相同。改用 `format_number(kv_ratio, reference=1.0)`，略大于 1 时如实显示 1.04 倍；大倍数场景（5465/32768 → 6 倍）展示同步收紧为整数 |
| `test_kv_ratio_just_above_one_keeps_precision`（test_reporter） | 回归：计划报告英文版长上下文风险告警的 KV 放大倍数仍用 `:.1f`（1090 轮只修了 CLI 同源文案），32768/31500≈1.04 时印成「~1.0× the KV of the assumed sequence」——告警在说余量不是最坏情况上界，数值却与假设相同。改用 `format_number(kv_ratio, reference=1.0)`；三场景 decision_report.md 的倍数展示同步更新（6.0×→6×、6.9×→6.92×、3.8×→3.76×） |
| Prometheus 指标导出 | metrics.txt 含 HELP/TYPE、窗口聚合样本、激活信号 label、动作 label 与 # EOF | test_metrics_exporter.py |
| Apply/回滚执行器 | apply 原子改写 plan（先校验后写入、含备份与日志）、dry-run 零写入、非法动作/越界值拒绝、回滚恢复原文并拒绝二次回滚 | test_executor.py |
| P/D 分离建议 | 单相主导负载 + 双池集群产出 advisory（含 unmodeled-overhead caveat）、单池/均衡负载/同规格池不产出 | test_disaggregation.py |
| 输出产物 schema | deployment_plan 必备字段、alternatives 权衡/评分、actions 必要字段 |
| 多池放置建议 | 池打满且有同 GPU 类型其他池时产出溢出放置（同类池优先、部分吸收披露 shortfall、单池/未打满不产出） | test_placement.py |

端到端测试确保各模块串联后整体行为符合预期，不会因模块接口不匹配导致错误。
