# 闭环控制策略

## 概述

Reconciler 监控运行时 Telemetry 并决定当前部署是否需要调整。设计理念是**保守优先** — 不必要的变更成本（服务重启、短暂降级）高于多等一个观测窗口的成本。

## Telemetry 输入

每条 Telemetry 记录代表一个 5 分钟观测窗口：

```json
{
  "timestamp": "2026-06-20T10:05:00Z",
  "request_rate": 15.0,
  "queue_depth": 12,
  "p95_ttft_ms": 750,
  "p95_itl_ms": 38,
  "gpu_utilization": 0.78,
  "kv_cache_utilization": 0.80,
  "oom_count": 0,
  "error_rate": 0.001
}
```

## 决策逻辑

### 信号检测

| 信号 | 阈值 | 需要连续窗口数 |
|------|------|---------------|
| TTFT SLO 违反 | p95_ttft > SLO 阈值（默认 800ms） | 3 |
| ITL SLO 违反 | p95_itl > SLO 阈值（默认 45ms） | 3 |
| KV Cache 临界 | 最近窗口 > 95% | 1（立即）|
| KV Cache 偏高 | 平均 > 90%（最近窗口越线但均值未过线时只标记 `kv_high_rising`，见下方说明） | 1 |
| GPU 低利用率 | 连续 < 25% | 5 |
| OOM 事件 | count > 0 | 1（立即）|
| 错误率偏高 | 平均 > 5% | 1（立即，仅标记不自动改配置）|

> TTFT/ITL 阈值优先从 `slo.yaml` 读取（`reconcile --slo` 显式指定，或从 `deployment_plan.yaml` 的 `slo_snapshot` 复用 plan 阶段的同源配置）；两者都缺失时才退化为内置默认 800/45。这组默认值只有一处定义：`models/slo.py` 的 `DEFAULT_P95_TTFT_MS` / `DEFAULT_P95_ITL_MS`——`SloConstraints` 的字段默认值、reconcile 的回退值、CLI 与报告文案都引用同一常量。此前是两套（`SloConstraints` 默认 1000/50、回退默认 800/45），一份只写 `objective` + `constraints: {}` 的配置文件会静默拿到 1000/50，而「完全没 SLO」时用的是 800/45。
>
> **阈值来源必须透明。** CLI 与 `decision_log.md` 每次都输出实际生效的阈值与来源，例如 `SLO thresholds applied: p95 TTFT ≤ 800ms, p95 ITL ≤ 45ms (source: plan snapshot (deployment_plan.yaml))`。判定语句（「TTFT SLO 连续 3 个窗口违反」）如果不带阈值就无法复核：同一份 telemetry 在快照 800ms 与显式 `--slo` 2000ms 下结论完全相反。退化为内置默认时还会额外告警「本次使用内置默认阈值」，因为此时判定基于假设的 800/45ms——若部署真实 SLO 更宽松（如 2000ms），正常窗口会被误判为违反并给出错误扩容建议，需人工复核后再执行。`analysis_summary.slo_source` 取值 `explicit`/`snapshot`/`default`，`analysis_summary.slo_thresholds` 记录生效数值。
>
> **显式 `--slo` 只覆盖它写出的字段。** 合并顺序是「逐字段」的：`--slo` 文件里出现的字段优先，其余字段沿用 `slo_snapshot`，没有快照才用内置默认。曾经的实现是整体替换——一份只写 `p95_ttft_ms` 的文件会让 ITL 悄悄退回内置默认 45ms，而快照里写的是 30ms；实测 40ms 的真实 ITL 违反因此被判成「在可接受范围内」，扩容建议直接消失。继承来的阈值由 `analysis_summary.slo_threshold_sources` 逐字段记录（`explicit`/`snapshot`/`snapshot_assumed`/`default`），终端与 `decision_log.md` 会单独标注（`Thresholds not set by --slo: ...`），来自内置默认时按告警输出。告警级别只看实际列出的 TTFT/ITL 继承项（与 CLI 同口径）：plan 的 `slo.yaml` 漏写 `maximum_gpu_count` 等非延迟约束时，其 `snapshot_assumed` 不得把继承自快照的已声明阈值也升级成「内置默认从未声明」。
>
> **快照里的阈值也可能是「没人声明过」的默认值。** `plan` 阶段已告警 `slo.yaml 未声明 P95 ITL`，但若只把 45ms 写进 `slo_snapshot`，reconcile 侧就只能写「来源：plan 快照」，读起来像用户自己声明的目标——据此判定的 ITL 违反与扩容建议都不会有人敢照办。因此 `plan` 在 `deployment_plan.yaml` 里额外写 `slo_assumed_constraints`（仅列出未声明的字段名，不影响既有产物），reconcile 据此把逐字段来源标成 `snapshot_assumed`：终端输出 `⚠️ plan 快照里的 p95 ITL = 45ms（快照沿用的内置默认值，slo.yaml 从未声明）…请补全 slo.yaml 后重跑`，`decision_log.md` 输出 `Thresholds assumed, never declared`。旧产物没有这个键，一律按 `snapshot` 处理，不会误报。

> **plan 阶段同样区分「声明值」与「默认值」。** `SloConstraints` 每个字段都有默认值，所以 `slo.yaml` 漏写 TTFT 时规划器仍会按 800ms 过滤候选，报告却写成 `SLO: P95 TTFT ≤ 800ms`，读起来与用户写的一模一样。现在 `plan` 用 `model_fields_set` 判断哪些约束是文件里真正写出的，其余在终端输出 `⚠️ slo.yaml 未声明 …（候选按这些内置默认值过滤）`、在 `decision_report.md` 的 Resource Constraints 里输出 `Assumed from built-in defaults`，并在 `## Unverified Assumptions` 说明两种后果：真实 SLO 更宽松 → 过度预留多买卡；更严格 → 推荐方案本身不达标而报告逐项写着「已满足」。

> **临界看当下窗口，偏高看长期均值。** KV 临界是「预防 OOM」，判的就该是此刻的占用：KV 从 55% 一路爬到 98% 时全程均值只有 64%，拿均值比 95% 会给出「无需调整：当前部署在可接受范围内」，而同一份报告同屏印着 `KV cache utilization: avg=64%, max=98%`——下一个窗口就可能 OOM，读者只会认为系统漏判。因此临界判据取**最近一个窗口**的 KV 利用率，理由里写明 `98% in the latest window`；也不会反过来用 `max`，否则几小时前偶然冲到 96% 会让系统永久告警。「KV 偏高」（平均 > 90%）是预防性优化（切 fp8），处理的是长期占用而非瞬时尖峰，仍按均值判定。

> **「连续窗口」按窗口计数，而非按行计数。** telemetry 每行代表一个 5 分钟窗口：
>
> - 同一窗口内的多行记录（导出重试/重复采集）只保留**最新**一行，合并条数写入 `analysis_summary.duplicate_windows_merged`，并在 CLI 与 `decision_log.md` 显式提示。否则一次观测就能凑满「3 个连续窗口」，绕过防震荡确认。
> - 只有窗口序号**相邻**（步长 1）才计入连续窗口。中间缺窗口（采集中断、漏行）会中断连续计数，避免把相隔数小时的记录拼接成「持续违反 15 分钟」。
> - **OOM 时效同样按窗口序号算，不按行数。** 「最近 `RECENT_OOM_WINDOWS`（5）个窗口内是否发生 OOM」用窗口序号差判断，`oom_historical.windows_since_last_oom` 也是窗口差；「最近 N 个窗口无 OOM」里的 N 取**时间上连续**观测到的窗口数（`_trailing_window_span`）。按「最后 N 行」算会把缺口抹平：一次 OOM 之后缺 45 个窗口、再补两行干净数据时，旧实现仍判「2 events in the last 5 windows」并给出要重启的换池建议，而那次 OOM 实际在 47 个窗口（约 4 小时）之前。
> - 信号已出现但连续窗口数未达确认阈值时，输出层标记为「确认中」（`pending_ttft_violations` / `pending_itl_violations` / `pending_low_util_windows`），既不操作，也不声称部署健康。
> - **已达确认阈值但被压制**（压制来源只有冷却期这一条：`SafeguardEngine.is_allowed` 只有冷却与「单次单操作」两条规则，错误率偏高只挂提示、从不拦动作）的轮次同样写入上述键：streak 数只存在于被丢弃的 `action.reason` 里，若不补披露，读者反而看不到违规已持续多久。报告写「已达 N 窗口确认阈值，但本次未执行任何操作」，而非「无需调整」。
> - **被压制的 `action.reason` 要整句带出，而不只是字段名与数字。** `pending_ttft_violations` / `pending_itl_violations` / `pending_low_util_windows` 只兜底了这三类信号：OOM 缓解动作（降并发 → 换 KV dtype → 换池）一旦被冷却压制，摘要里只剩一行 `OOM events: N`，正文只剩「有信号触发了一次变更」，读者分不清压的是 OOM（该立刻人工换池）还是普通缩容。因此 `analysis_summary.cooldown_blocked_action` 现携带 `reason`，CLI 写「（触发原因：…）」、`decision_log.md` 写 `Trigger: …`；低负载那一档在确认「被压制的就是 `scale_replicas`」后直接写明「处于冷却期未缩容」，不再退回「可能被冷却期、错误率门禁或 KV 投影约束拦下」的猜测列表。
> - **已知的压制原因不能再写成猜测列表。** TTFT/ITL 达阈值那一档此前仍写「但本次未执行任何操作（可能被冷却期或错误率门禁压制）：请核对原因后再决定是否人工介入」——同一屏上一行已经写明「被压制建议：`scale_replicas`，replicas 1 -> 2（触发原因：TTFT SLO violated for 4 consecutive windows）」，下一行却把它退回待排查项，而且点名了代码里并不存在的「错误率门禁」。现在冷却期压制时直接写「本该执行的变更处于上次操作的冷却期内被压制（被压制建议：…）：冷却期结束后会自动重新评估，通常无需人工介入」，`decision_log.md` 写 `held by the post-action cooldown … is the suppressed suggestion above`；只有确实没有冷却期时才退回「本次未产出可执行动作，请核对 decision_log」。
> - **趋势需要至少 3 个窗口。** 趋势用前后两段均值比较：1 个窗口切不出前后段，2 个窗口各段只有 1 个点，任何抖动都会被读成趋势。因此窗口数 < 3 时 `analysis_summary` 里的 `trend` 为 `unknown`（不是 `stable`），`decision_log.md` 写 `trend=unknown` 并说明「a trend needs at least 3 windows」。把「没数据」写成 `stable` 会让读者以为积压已经稳定。

### 操作映射

```
TTFT 违反  → 队列平稳且可降并发则降 max_num_seqs，否则扩容
              （队列持续增长说明由到达率上升导致，扩容更能缓解积压）
ITL 违反   → 违反窗口内 GPU util > 0.9 或不可降并发（max_num_seqs ≤ 32）时扩容，
              否则降 max_num_seqs
              （算力饱和时降并发无用；并发已达下限时只能扩容）
KV 临界    → 激进降低 max_num_seqs（× 0.75）
KV 偏高    → 切换 FP8 KV Cache（仅当生效 dtype 每元素占用比 fp8 更多时；
              auto 在 fp8 权重下已等价、int8 与 fp8 同为 1B、int4 更小，均不切换）
GPU 低     → 缩容（最小 1 副本；KV ≥ 高水位时不缩容，改为标记成本节省被推迟）
OOM        → 激进降低 max_num_seqs（× 0.6，下限与规划器一致：MIN_MAX_NUM_SEQS=16）
并发已在下限（OOM/KV 临界无法再降 max_num_seqs）→ 不静默无操作，依次升级：
              生效 dtype 比 fp8 占用更多则切 FP8 KV（中风险）；
              已是 fp8 则建议换更大显存 GPU 池（高风险，人工确认）
扩容至上限 → 达 maximum_gpu_count / 池容量时升级为高风险建议（人工确认）：
              TP>1、为偶数且减半后显存放得下 → 建议 change_tp；
              减半后每卡显存约翻倍超出物理显存 → 改建议 change_gpu_pool（更大显存池）；
              TP=1 或 TP 为奇数 → 建议 change_gpu_pool
```

> **ITL 分支的 GPU 判据只看「违反 ITL 的那几个窗口」。** 用全程 `max(gpu_util)`
> 会把很久以前的一次尖峰（扩容前的预热突发、历史压测）永久算作「此刻算力饱和」，
> 于是「降批次」分支再也走不到：实测 8 个窗口里只有第 1 个窗口 GPU 95%、其余与
> 最后 3 个违反窗口都是 45%，全程 max 口径给出 `scale_replicas`（副本 1→2，成本
> 翻倍），而真正的原因是单副本批处理过大——按违反窗口判定后正确降
> `max_num_seqs` 64→32。KV 临界判据同样只取最近的窗口，理由一致：结论要对
> **当下**的状态成立。

> **「减半 TP」必须先过显存关。** 权重与 KV 都按 1/tp 切分，TP 减半意味着每卡占用
> 约翻倍：当前已占 80%（`estimated_memory_headroom=0.2`）时减半后约 160%，必然 OOM
> ——而 OOM 正是触发扩容的那类症状，给出这种建议等于把问题原地放大。因此判定时用
> `1 - memory_headroom` 估算当前占用，超过 50% 就不再建议 `change_tp`，改为建议换
> 更大显存的池，并在理由里写明当前占用百分比。
>
> 两条判据取**更保守者**：plan 快照的 `estimated_memory_headroom` 是**规划时**的
> 估计，而触发扩容的这波流量本来就没被算进那个估计里。所以观测到的平均 KV 利用率
> 同样要过一遍同一把尺子——`avg_kv × 2 > 100%`（即观测值超过 50%）时一律判定为放
> 不下，理由改写为 `observed KV cache utilization 92%`。否则会出现自相矛盾的输出：
> 同一份报告一边告警「KV 利用率持续偏高（均值 92%）」，一边建议把 TP 4→2 让每卡
> KV 需求翻倍。旧产物缺 `estimated_peak_memory_per_gpu_gb` /
> `estimated_memory_headroom`（默认 0）时无法用快照判断，按「未知即不阻断」保留原
> 建议（观测值判据仍然生效）。

> **扩容上限有两个口径，取较小者。** `maximum_gpu_count` 是 SLO 给的**预算**，
> `deployment_plan.yaml` 里的 `gpu_pool_capacity`（生成方案时该池的可用卡数）是
> 集群**物理**上限，理由里会写明触到的是哪一个（`scaled to GPU budget (8/8 GPUs used)`
> 或 `scaled to pool capacity (8/8 GPUs used)`）。只看预算会给出池里根本没有卡的
> 配置：池 8 卡、预算 16 时，2 副本 × TP4 已占满整池，仍被建议扩到 3 副本 = 12 卡。
> 旧 plan 文件没有该字段时可以正常加载（为 `None`），此时退化为只看预算。
>
> 「用满上限」与「已经超上限」必须分开说。预算被下调、或实际部署与 plan 不一致时，
> 当前占用会大于上限（8 卡部署 vs `maximum_gpu_count=4`），此时理由写成
> `scaled to GPU budget (8/4 GPUs used)` 是自相矛盾的：读者会读成「8 个里用了 8 个」，
> 看不出这是一个需要立即处置的合规问题，`scaled to ...` 还暗示扩容已经发生过。因此
> 超上限时改写为 `the deployment already uses 8 GPUs, above the GPU budget of 4`。
> 同一情形下若减半 TP 会 OOM 而改建议换池，还要补一句「换池不改卡数，预算本身要调」
> ——换池后仍是 8 卡，依然在 4 卡预算之外，否则读者会以为换池同时解决了超预算。

> **「均值未越线」不等于 KV 没问题。** 预防性的「持续偏高 → 换 fp8」必须看全程
> 均值（它要回答的是长期占用，不是此刻），但这恰好会平均掉正在爬升的当下窗口：
> 9 个窗口 KV 50%→92% 时均值只有 70%，既不切换 dtype，也不置任何标记——报告一边
> 印着 `KV max=92%`，一边写 `No action needed / within acceptable parameters`，
> CLI 更直接输出「当前部署在可接受范围内」。因此最近窗口越线、均值未越线、且本轮
> 没有任何降 KV 手段（降批量/扩容/切 dtype/换池）时，置 `kv_high_rising` 并记录
> `latest_kv` / `avg_kv` / `windows_above_high`：**不操作**，但报告与 CLI 都要说明
> 「已越线、尚未持续、本次不换 dtype、部署不在可接受范围」。均值本身已越线时走
> `kv_high_unactionable`，两者互斥，不能同一份报告重复两条。

> OOM/KV 临界在并发已到下限时若什么都不产出，报告会把「正在发生 OOM」误报为
> 「部署健康」，因此这两条安全关键分支必须给出可执行的缓解建议（降 KV 精度或换池）。
>
> **观测流量必须先与规划速率对账。** plan 里的容量、延迟与副本数都按
> `traffic.jsonl` 分析出的速率算出，该速率被记录为 `planned_avg_rps` /
> `planned_peak_rps`。telemetry 的峰值请求速率超过规划峰值 2 倍
> （`LOAD_BEYOND_PLAN_FACTOR`）时，`Telemetry Analysis Summary` 必须显式告警：
> 说明观测速率是规划速率的多少倍、容量与延迟都来自那个规划速率，因此下面的违反
> 意味着**规划的输入已过期**，要拿真实流量的 trace 重跑 `plan`，而不是按当前方案
> 继续扩副本。示例场景 1 恰好是这种情况：规划峰值 0.5 RPS、实测 21 RPS（42 倍），
> 只输出「扩到 2 副本」会让人以为这是该方案的容量上限，实际连量级都不对。旧 plan
> 没有这两个字段时（`None`）不做比较、不臆造结论。
>
> **这条告警必须同时推翻结论句。** 只把它放在 `Telemetry Analysis Summary` 里并不
> 够：三份示例产物的结论段落原本照旧写着 `No action needed. Current deployment is
> within acceptable parameters.`，CLI 更只打「无需调整：当前部署在可接受范围内」。
> plan 的副本数、容量余量、延迟估算全部由那个规划速率推出，30 倍差距下「可接受」
> 描述的是另一个（小得多的）负载，两个通道都不能这么说。现在无动作时报告输出
> `Plan input is out of date (N× the planned peak)` 取代健康声明，CLI 同步提示
> 「观测负载远超规划假设」并要求先用与实测速率相符的 traffic 重跑 `plan`；
> `load_beyond_plan` 也计入「延迟/SLO 正常」这句前提判断，只有它不成立时那句话才
> 能说出口。
>
> **可选字段缺失要能降级，不能崩。** `planned_avg_rps` / `planned_peak_rps` 在
> schema 里都是 `float | None`，手写或精简过的 plan 可能只留峰值。格式化那行时必须
> 用 `is not None` 判断，而不是 `beyond.get('planned_avg_rps', 0)`——键存在但值为
> `None` 时 `.get` 的默认值不生效，`f"{None:.2f}"` 会抛
> `TypeError: unsupported format string passed to NoneType.__format__`，整个
> reconcile 以裸 traceback 收场、产物一个都不落。缺均值时只报峰值即可；同一个键在
> 报告开头的 `Telemetry Analysis Summary` 早已按「可为 None」处理，两处口径必须
> 一致。
>
> **错误率偏高不自动改配置。** 延迟/SLO 指标正常但平均错误率超过 5% 时，不产出
> 任何自动操作——高错误率多源于应用层或上游故障，盲目扩容/降并发可能加重故障。
> 但输出层会明确提示「错误率偏高、请人工排查」，而**不会**声称「当前部署在可接受
> 范围内」，避免把「37% 请求失败」误报为健康。
>
> **四类「无操作」提示互相独立，必须全部输出。** 冷却期压制、错误率偏高、KV 偏高
> 不可自动缓解、GPU 低利用不可缩容可以同时成立（例如错误率 37% 且 KV 已 92%），
> CLI 与 `decision_log.md` 会逐条打印，而不是只显示优先级最高的一条。此前用
> `elif` 串联，错误率偏高会把「KV 偏高但无自动手段」的容量风险整条吞掉——运维
> 只看到排查错误率，忽略即将 OOM 的信号。只有四者全不成立时才输出「无需调整」。
>
> **这些提示也不能被同周期的动作掩盖。** 产出动作说明「本轮有一件可以做的事」，
> 不等于其他异常已消失：连续 3 窗违反 TTFT 会给出降并发建议，而同一批 telemetry
> 里 37% 请求失败与这次调参无关。`decision_log.md` 因此在动作之外单独输出
> `## Unresolved Signals` 段落，CLI 也会在动作行后追加提示，并说明「本次动作只针对
> 延迟/SLO 信号，并不解决请求失败」。此前的错误率标记带 `not actions` 前置条件，
> 因此只要同周期产出动作，37% 的失败率就只剩摘要里一行原始数字。
>
> **反过来，无动作时「延迟指标正常」也是一句前提判断。** 错误率提示曾无条件写
> 「延迟指标正常，但错误率偏高」，可同一份 telemetry 完全可能既 37% 失败、又只
> 违反了 2 个窗口 TTFT（未达 3 窗确认阈值，因此不产出动作），终端于是先打印
> 「延迟指标正常」再打印「已连续 2 个窗口违反 TTFT SLO」，同屏自相矛盾。现在只有
> 冷却压制、未达阈值的 TTFT/ITL/低利用违反、无自动手段的 KV/低利用风险都不成立时
> 才保留该说法，否则改称「延迟/容量信号也未全部解决」。
>
> **「无自动缓解手段」只能在候选列表成型后下结论。** 这句话原本在生成 KV 偏高候选
> 时无条件置位（条件是「生效 KV dtype 已是最低占用」），但降批量、扩容、换更大显存
> 池同样是缓解手段：KV 96% + fp8 权重（auto≡fp8）时报告会一边建议
> `max_num_seqs 128 → 96`（明确降低 KV 占用），一边在 `## Unresolved Signals` 声称
> `no automated relief available`、建议人工扩容，同屏自相矛盾。现在该标记改为
> 「本轮候选中没有任何真正降显存的建议」时才置位（降批量、扩副本、切更低占用 KV
> dtype、换更大显存池算缓解；缩容、减半 TP 会抬高单卡占用，不算），被冷却期压制的
> 缓解手段也不会被说成「不存在」。
>
> **「扩容」这条建议也要先看池里还剩几张卡。** 该标记的文案里还写着
> `consider scaling out or moving to a larger-memory pool`，但扩容要的是卡：实测池容量
> 4 卡、plan 为 replicas=1 × TP4（正好占满），报告同屏印着 `GPU Pool Capacity: 4 GPUs`
> 与 `consider scaling out`——再开一个副本要 4 张卡，池里一张都没有。现在
> `decide_actions` 把 `gpu_footprint`（`used` / `capacity` / `spare` /
> `gpus_per_replica`）写进 `analysis_summary`，输出层按 `spare ≥ gpus_per_replica`
> 分档：够一个副本才说「池里还空着 N 张，扩容或换更大显存的池都可以」；不够就改写为
> 「扩容当前不可行：已占满池内 4 张卡中的 4 张，再开一个副本还要 4 张——当天能做的只有
> 换更大显存的池（或先扩池）」。
>
> **「dtype 已是最低占用」只在 dtype 真的最低时才能说。** 该标记的文案断言「生效的
> KV dtype 已是最低占用」，所以只应在每 token 占用已不高于 fp8（1 字节）时置位。
> 实测 `minimum_quality_retention: 0.999` → planner 只能给 bf16 权重（2 字节/token），
> KV 持续 92% 时切 fp8 被质量约束拦下、候选为空，旧实现于是同时置位
> `kv_dtype_quality_blocked` 与 `kv_high_unactionable`：终端连着印两行——先写
> 「生效的 KV dtype 已是最低占用，无自动可执行的缓解手段：请人工评估扩容或更换更大
> 显存的 GPU 池」，紧接着写「切 fp8 被质量约束拦下」，`decision_log.md` 的两条 note
> 同样并列。前一句既不是事实（放宽这一条约束就能把 KV 减半），又把运维直接推向买卡。
> 现在质量拦截发生时只保留 `kv_dtype_quality_blocked` 这一条专属披露（该键本身已在
> `UNRESOLVED_SIGNAL_KEYS` 里，不会退回「可接受范围」）。
>
> **降批量的下限必须与规划器同源。** OOM 分支曾把下限硬编码成 8，而规划器的
> `MIN_MAX_NUM_SEQS = 16`（低于它就「不如换 TP/PP 或加卡」）：plan 的
> `max_num_seqs=16` 时会给出 `16 → 9`。但规划器永远不会产出 <16 的配置，下一轮
> plan 又把它抬回 ≥16，于是 OOM→9→16→OOM 反复震荡；同一引擎的 KV 临界分支在同样
> 情形下却会升级为降 KV 精度/换池，两条安全关键分支行为还不一致。现在 OOM、KV
> 临界、TTFT 三个分支共用 `MIN_MAX_NUM_SEQS`，并发已在下限时直接升级缓解手段。
>
> **缩容必须给 KV 留余量。** 缩容把同样的并发压到更少的副本上，单副本 KV 占用约按
> `replicas/(replicas-1)` 放大（2→1 就是翻倍）。实测副本 2、GPU 连续 6 窗 15%、
> KV 92%（dtype 已是 int4）时，旧实现一边给 `scale_replicas 2 → 1`（risk=low），
> 一边在 `## Unresolved Signals` 说「KV 92% 请人工评估扩容」——照着执行，单副本
> KV 会到约 184%，把「即将 OOM」变成「马上 OOM」。这与同一文件里
> `_relieves_kv_pressure` 的口径也矛盾（缩容会抬高单卡占用，本来就不算缓解）。
> 现在缩容要求最近窗口与均值都不超过 `KV_CACHE_HIGH_THRESHOLD`，否则置
> `low_util_blocked_by_kv` 并在报告里写明「成本节省被推迟、投影占用 184%、先降
> max_num_seqs 或换更大显存池」。
>
> **缩容的代价不只 KV，还有容量。** 缩容同样砍供给：规划余量按
> `headroom' = 1 − (1 − headroom) × replicas/(replicas−1)` 塌陷。实测 plan 以
> 2 副本规划、`estimated_capacity_headroom = 0.21`（刚好越过
> `minimum_capacity_headroom = 0.20`），telemetry 连续 6 窗 GPU 15%、KV 30%、
> 延迟正常时，输出只有一行 `scale_replicas 2 → 1 (risk=low, confidence=0.70)`；
> 而同一份规划流量压到 1 个副本上余量是 **−58%**，等于规划峰值下超载 1.58 倍。
> 负载确实低时缩容是对的，所以这里**不拦动作**，只把投影写进
> `analysis_summary.scale_down_capacity_shortfall`：CLI 与报告都给出「规划时
> 21% → 缩容后 −58%（门槛 20%），若流量回到规划峰值这份配置不再成立，请先用实测
> 速率重跑 plan」。余量充足时（0.92 → 0.84）不出现这条提示。

### 优先级

每次 Reconcile 周期只执行一个操作。代码先收集全部触发信号，再按下列**显式优先级**排序取第一个通过守卫的操作（不再依赖代码书写顺序）：

1. OOM（安全关键）
2. KV Cache 临界（预防 OOM）
3. SLO 违反（用户可感知影响）
4. KV Cache 偏高（优化）
5. GPU 低利用率（成本节省）

## 安全机制

### 连续窗口确认

不基于单次波动采取操作。扩容需要 3 个连续窗口；缩容需要 5 个。可以防止：
- 对瞬态负载尖峰的过度反应
- 扩容和缩容之间的振荡

### 非对称阈值

缩容比扩容更难触发：
- 扩容：3 窗口 × 5 分钟 = 15 分钟持续违反
- 缩容：5 窗口 × 5 分钟 = 25 分钟持续低利用率

这种不对称是刻意的 — 资源不足（SLO 违反）的代价高于轻微过配（浪费 GPU）的代价。

### 冷却期

任何操作执行后，强制 3 个窗口（15 分钟）的冷却期。冷却期内不允许新操作，无论信号强度如何。这样做的目的：
- 让上一次操作有时间生效
- 防止多个变更叠加
- 给系统稳定时间

冷却状态持久化在输出目录的 `reconcile_state.json` 中（记录上次操作所在的 5 分钟窗口序号）。这样即使 `reconcile` 是无状态的单次调用，跨周期冷却依然生效：`reconcile_workflow` 每次先回读该文件，把 `last_action_window` 回填给 `SafeguardEngine`。

> **冷却锚点是 telemetry 窗口序号，不是墙钟时间。** 因此用同一份 telemetry 快照重复运行 reconcile 时，`last_action_window` 与当前窗口相同，冷却必然命中——输出会如实说明「检测到需调整的信号，但处于冷却期内」而非再次给出建议。演示或排障需要复现首次建议时，删除输出目录下的 `reconcile_state.json`（或换成包含更新窗口的 telemetry）即可复位；生产上采集停滞、长期复用旧快照时同理，这属于正确行为——没有新窗口就无从判断上次操作是否已生效。

> **被冷却压制的信号不等于「部署健康」。** 当某周期检测到触发信号、但操作因处于冷却期被阻断时，CLI 与 `decision_log.md` 会明确提示「检测到需调整的信号，但处于冷却期内，本次不操作」，而**不会**声称「当前部署在可接受范围内」。否则同一条违反 SLO 的 telemetry 第二次 reconcile 会被误报为健康。守卫通过 `blocked_by_cooldown` 标志把该状态透传给输出层。
>
> 被压制建议的渲染与主路径同口径：`change_gpu_pool` 的目标池留空待人工选定，CLI 与报告均写「（需人工指定目标池）/ (target requires manual selection)」，不显示空箭头（`h800-sxm -> ）`）。被压制建议还带上 `action.reason`：CLI 写「（触发原因：…）」、`decision_log.md` 写 `Trigger: …`，因为 OOM 缓解动作没有 `pending_*` 兜底披露，只留字段名时正文看不出这一轮压的是 OOM 还是缩容。

> **冷却历史被丢弃必须披露。** 若状态文件记录的 `last_action_window` 晚于当前 telemetry 窗口（时钟回拨、telemetry 回放或状态文件陈旧），该历史会被忽略并写入 `analysis_summary.state_ignored_reason="future_window"`（含 `state_last_action_window` / `current_window`）。CLI 与 `decision_log.md` 会显式提示「已忽略该历史状态，本次冷却期不生效，可能与上次操作重复」，因为此时本次操作不受跨周期冷却保护，运维需要复核是否重复执行。

> **「没有历史」与「历史读不出来」是两件事。** `reconcile_state.json` 被外部写坏（断电截断、别的工具按非 UTF-8 写回、`last_action_window` 被改成字符串、顶层不是对象、字段被删）时，早期实现一律返回 `None`，与「首次运行、还没有状态文件」完全无法区分：本轮冷却期不生效、上一次刚执行的扩容会被立刻重复，而终端与 `decision_log.md` 都显示成「首次调整」。现在读取统一走 `load_state()`，返回 `(last_action_window, ignored_reason)`，原因取值 `unreadable` / `not_a_dict` / `missing_field` / `invalid_window`，写入 `analysis_summary.state_ignored_reason`；CLI 打印「跨周期状态文件 reconcile_state.json 无法使用（原因）：冷却期不生效，可能与上次操作重复」，`decision_log.md` 打印 `Cooldown history unreadable` 并把安全检查清单里的「冷却期生效」改写成「本轮不生效」——不能一边丢了冷却历史、一边自夸保护已就位。

> **有动作的周期也要披露「没被动作处置的信号」。** 每轮只输出一条动作，但 TTFT/ITL 的连续窗口数只写在候选动作的 `reason` 里，`pending_*` 又只在「无动作」时才写。于是并发被 OOM 压到下限、本轮只切 KV dtype（或换池）时，延迟越线会随被丢弃的候选一起消失：6 个窗口 TTFT 1600ms（阈值 800ms）、KV 97%、OOM 12 次的输入，产物里只剩一行 `change_kv_cache_dtype`。现在只要最终动作不是为延迟违反选的档，已确认的延迟违反就写入 `unaddressed_ttft_violations` / `unaddressed_itl_violations`，并按动作的实际作用分两档措辞：切 dtype / 换池 / 结构变更 / 缩容写「并不处置这条违反，执行后需复测并另排容量动作」；降批量与扩副本写「不是按这条 SLO 选的档，执行后需复测」（KV 97% 决定的 64 → 48 与 1600ms → 800ms 的目标无关，25% 的降批量不足以构成处置）。豁免以**单个指标**为粒度：TTFT 与 ITL 在 elif 链里互斥，「TTFT 1600ms + ITL 80ms 同时连续 6 窗越线」时动作只为 TTFT 选档，ITL 的 streak 不在任何 reason 里，必须照旧披露。披露行的 `latest_ms`/`threshold_ms` 与报告顶部的 TTFT/ITL 汇总行均保留必要小数：若实测 800.4ms、阈值 800ms 而按整数打印，会得到「800ms > 阈值 800ms」这种两数相同却称越线的自相矛盾文本，且汇总行的 `TTFT max=800ms` 会掩盖同一份 telemetry 的越线事实。

> **当前部署必须能核算总卡数。** `decision_log.md` 的 `Current Deployment` 段除 GPU 池/后端/副本数/TP 外，还固定列出 **PP** 与 **GPU Pool Capacity**：总卡数 = 副本 × TP × PP，而 `scale_replicas` 的上限取「GPU 预算 / 池容量」较小者。只写副本与 TP 时，读者既算不出当前占用，也无法判断扩容建议在池里是否放得下（旧产物没有 `gpu_pool_capacity` 时不写该行，不臆造数值）。

### 单次单操作

即使检测到多个信号，也只输出一个操作。这使得：
- 更容易归因每次变更的效果
- 避免冲突调整

### 风险分级

| 风险等级 | 操作类型 | 特征 |
|----------|----------|------|
| 低 | scale_replicas, adjust_max_num_seqs | 无需重启，可立即回滚 |
| 中 | change_kv_cache_dtype | 需要重启，短暂停机 |
| 高 | change_tp, change_pp, change_precision, change_gpu_pool | 重大重配置，较长停机 |

风险等级由 `SafeguardEngine.classify_risk` 统一判定（单一来源），决策引擎不再手填 `risk_level`。中/高风险操作标记为 `requires_restart: true`，建议人工确认后执行。

## 防震荡示例

```
窗口 1: TTFT=850ms（违反）     → 无操作 (1/3)
窗口 2: TTFT=920ms（违反）     → 无操作 (2/3)
窗口 3: TTFT=780ms（正常）     → 计数器重置 (0/3)
窗口 4: TTFT=900ms（违反）     → 无操作 (1/3)
窗口 5: TTFT=950ms（违反）     → 无操作 (2/3)
窗口 6: TTFT=880ms（违反）     → 操作：降 max_num_seqs
窗口 7-8: 冷却期（距上次操作 <3 窗口） → 无操作（不管信号如何）
窗口 9: TTFT=600ms（正常）     → 系统已稳定，无需操作（距上次操作满 3 窗口）
```

> 上例队列深度平稳且可降并发，故按「操作映射」走 `adjust_max_num_seqs` 分支
> （若队列持续增长或并发已达下限，则改为 `scale_replicas` 扩容）；无论哪种，
> 冷却边界都以「操作所在窗口」为基准：距上次操作**不足 3 个窗口**一律阻断，
> **满 3 个窗口（15 分钟）即放行**下一次操作。上例操作发生在窗口 6，所以窗口
> 7、8 被阻断、窗口 9 放行。把这段写成「阻断其后 3 个窗口」会把冷却算成 4 个
> 窗口（20 分钟）：示例里窗口 9 明明已放行，散文却声称它仍被压制，读者照散文
> 判断会白白多等一个窗口。示例与代码由
> `test_doc_cooldown_example_matches_safeguards` 逐窗口钉死。

## 局限性

- 固定 5 分钟窗口粒度（不自适应流量模式）
- SLO 阈值优先来自 `slo.yaml` / plan 快照；仅在两者缺失时才回退到内置默认 800/45（此时 CLI/报告会显式告警阈值来源为默认，供人工复核）
- 不支持预测性扩容（仅反应式）
- 无回滚机制（如果操作使情况恶化，依赖下一个 reconcile 周期）
