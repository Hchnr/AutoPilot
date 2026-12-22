"""Reconcile 报告生成器."""

from autopilot.formatting import format_number, format_percent, format_rate
from autopilot.models.slo import DEFAULT_P95_ITL_MS, DEFAULT_P95_TTFT_MS
from autopilot.models.telemetry import ReconcileAction, ReconcileResult
from autopilot.reconciler.analyzer import MIN_TREND_SAMPLES
from autopilot.reconciler.decision_engine import (
    ERROR_RATE_HEALTH_THRESHOLD,
    KV_CACHE_HIGH_THRESHOLD,
    has_active_memory_pressure,
)

# 阈值来源的可读名（与 orchestrator 写入的 slo_source 取值一一对应）
SLO_SOURCE_LABELS = {
    "explicit": "explicit --slo file",
    "snapshot": "plan snapshot (deployment_plan.yaml)",
    "snapshot_assumed": "built-in default from the plan snapshot",
    "default": "built-in default",
}

#: 逐字段来源里需要单独说明的阈值 → 展示名
_THRESHOLD_LABELS = {"p95_ttft_ms": "p95 TTFT", "p95_itl_ms": "p95 ITL"}

#: 「其实是内置默认」的来源取值：据此判定的违反可能根本不成立
_ASSERTED_ORIGINS = ("snapshot_assumed", "default")


def _inherited_thresholds(analysis: dict) -> list[tuple[str, str, float]]:
    """列出并非用户声明、只是继承来的阈值.

    两种情形都要列：
    - 显式 ``--slo`` 只覆盖它写出来的字段，其余沿用快照或内置默认；
    - plan 快照里的阈值本身可能只是内置默认——plan 阶段明确告警过
      「slo.yaml 未声明 P95 ITL」，若在 reconcile 侧把它说成「来自 plan 快照」，
      等于把假设值当成用户声明的目标，据此给出的扩容/缩容建议没人敢照办。
    """
    sources = analysis.get("slo_threshold_sources") or {}
    thresholds = analysis.get("slo_thresholds") or {}
    explicit = analysis.get("slo_source") == "explicit"
    inherited = []
    for key, label in _THRESHOLD_LABELS.items():
        origin = sources.get(key)
        value = thresholds.get(key)
        if origin is None or origin == "explicit" or value is None:
            continue
        # 用户确实在 slo.yaml 声明过、只是这次没写进 --slo 的阈值（origin=snapshot）
        # 只需在 --slo 语境下解释继承关系；否则它没有歧义，不必逐条啰嗦。
        if origin == "snapshot" and not explicit:
            continue
        inherited.append((label, SLO_SOURCE_LABELS.get(str(origin), "unknown"), value))
    return inherited


def _asserted_thresholds(inherited: list[tuple[str, str, float]]) -> bool:
    """列出的继承阈值里是否有「没人声明过的内置默认」.

    只看真正展示出来的 TTFT/ITL 阈值来源，与 CLI 的 ``_inherited_threshold_note``
    同口径。此前遍历 ``slo_threshold_sources`` 全部字段：plan 的 slo.yaml 没写
    ``maximum_gpu_count`` 这类非延迟约束时，该字段在快照里是 ``snapshot_assumed``，
    即便继承的 ITL 明明是 plan 明确声明过的 ``snapshot``，报告也会升级成
    「内置默认从未声明，请补全 slo.yaml 重跑 plan」的告警，和同一轮终端提示矛盾。
    """
    asserted_labels = {SLO_SOURCE_LABELS[o] for o in _ASSERTED_ORIGINS}
    return any(origin_label in asserted_labels for _, origin_label, _ in inherited)


def generate_reconcile_report(result: ReconcileResult) -> str:
    """生成 decision_log.md."""
    lines = []
    lines.append("# Reconcile Decision Log\n")

    # Analysis Summary
    lines.append("## Telemetry Analysis Summary\n")
    analysis = result.analysis_summary
    if analysis.get("status") == "no_data":
        lines.append("- No telemetry data available\n")
    else:
        lines.append(f"- Windows analyzed: {analysis.get('windows', 0)}")
        # 嵌套指标统一用 .get() 取值：analysis_summary 是自由 dict，部分字段
        # 可能缺失，避免 KeyError 并使取值口径一致。
        if "ttft" in analysis:
            ttft = analysis["ttft"]
            lines.append(
                f"- TTFT: avg={format_number(ttft.get('avg', 0))}ms, "
                f"max={format_number(ttft.get('max', 0))}ms, "
                f"trend={ttft.get('trend', 'unknown')}"
            )
        if "itl" in analysis:
            itl = analysis["itl"]
            lines.append(
                f"- ITL: avg={format_number(itl.get('avg', 0))}ms, "
                f"max={format_number(itl.get('max', 0))}ms, "
                f"trend={itl.get('trend', 'unknown')}"
            )
        if "gpu_utilization" in analysis:
            gpu = analysis["gpu_utilization"]
            lines.append(
                f"- GPU utilization: avg={format_percent(gpu.get('avg', 0))}, "
                f"max={format_percent(gpu.get('max', 0))}"
            )
        if "kv_cache_utilization" in analysis:
            kv = analysis["kv_cache_utilization"]
            lines.append(
                f"- KV cache utilization: avg={format_percent(kv.get('avg', 0))}, "
                f"max={format_percent(kv.get('max', 0))}"
            )
        if "queue_depth" in analysis:
            qd = analysis["queue_depth"]
            lines.append(
                f"- Queue depth: avg={qd.get('avg', 0):.1f}, max={qd.get('max', 0):.0f}, "
                f"trend={qd.get('trend', 'unknown')}"
            )
        if "request_rate" in analysis:
            rr = analysis["request_rate"]
            lines.append(
                f"- Request rate: avg={format_rate(rr.get('avg', 0))}, "
                f"max={format_rate(rr.get('max', 0))}"
            )
        if "errors" in analysis:
            err = analysis["errors"]
            lines.append(
                f"- OOM events: {err.get('total_oom', 0)}, "
                f"error rate: {err.get('avg_error_rate', 0):.4f}"
            )
        # 趋势要前后两段比较，至少需要 3 个窗口。样本不足时报告 trend=unknown，
        # 不能让「没数据」看起来像「稳定」。
        windows = analysis.get("windows", 0)
        if 0 < windows < MIN_TREND_SAMPLES:
            lines.append(
                f"- Note: only {windows} window(s) analyzed; a trend needs at least "
                f"{MIN_TREND_SAMPLES} windows, so trends are reported as `unknown` "
                "(not `stable`)."
            )
        # 生效阈值与来源必须写进报告：下面会出现「TTFT SLO 连续 N 个窗口违反」
        # 这类判定，不写阈值就无法复核——同一份 telemetry 在快照 800ms 与显式
        # --slo 2000ms 下的结论完全相反。
        thresholds = analysis.get("slo_thresholds") or {}
        ttft_limit = thresholds.get("p95_ttft_ms")
        itl_limit = thresholds.get("p95_itl_ms")
        if ttft_limit is not None and itl_limit is not None:
            source = SLO_SOURCE_LABELS.get(str(analysis.get("slo_source")), "unknown")
            lines.append(
                f"- SLO thresholds applied: p95 TTFT ≤ {ttft_limit:g}ms, "
                f"p95 ITL ≤ {itl_limit:g}ms (source: {source})"
            )
        # 阈值来源：默认阈值是为「无 SLO 信息」兜底的保守值；若部署真实 SLO 更
        # 宽松，据此判定的「违反」可能不成立，必须显式声明供人工复核。
        if analysis.get("slo_source") == "default":
            lines.append(
                "- ⚠️ **SLO thresholds unknown**: no `--slo` file or plan snapshot "
                "was found; conservative built-in defaults "
                f"(TTFT {DEFAULT_P95_TTFT_MS:g}ms / ITL {DEFAULT_P95_ITL_MS:g}ms) "
                "were used. Any violation/action below is judged against these "
                "assumed thresholds, not your actual SLO — verify before acting."
            )
        # 显式 --slo 只覆盖文件里写出来的字段，其余沿用快照/内置默认。只标注总来源
        # 「explicit --slo file」会让继承值看起来也是用户这次声明的：一份只改 TTFT
        # 的文件里，ITL 仍按快照 35ms 判定，运维却以为 35ms 出自该文件。
        inherited = _inherited_thresholds(analysis)
        if inherited:
            parts = ", ".join(
                f"{label} {value:g}ms ({source})" for label, source, value in inherited
            )
            if analysis.get("slo_source") == "explicit":
                if _asserted_thresholds(inherited):
                    # 继承来的这个值连 slo.yaml 都没声明过：不是「想改就在 --slo
                    # 里写一下」这么轻，plan 从一开始就是按默认值选型的。
                    lines.append(
                        f"- ⚠️ **Thresholds not set by `--slo`**: {parts} — inherited "
                        "from the plan snapshot or built-in defaults rather than "
                        "declared by the explicit file, and the ones marked as built-in "
                        "defaults were never declared by anyone: complete `slo.yaml` "
                        "and re-run `plan` before acting on the violations below."
                    )
                else:
                    lines.append(
                        f"- ℹ️ Thresholds not set by `--slo`: {parts} — inherited, not "
                        "declared by the explicit file; write them in `--slo` to override."
                    )
            else:
                # plan 快照里的这个阈值本身来自内置默认（plan 阶段已告警
                # 「slo.yaml 未声明」），不是用户声明的目标。
                lines.append(
                    f"- ⚠️ **Thresholds assumed, never declared**: {parts} — `slo.yaml` "
                    "never declared them, so the plan itself was selected against these "
                    "built-in defaults. Any violation/action below is judged against the "
                    "assumed values, not your actual SLO — verify before acting."
                )
        # 同一窗口的重复行被合并：连续窗口确认按「窗口」计数，重复行会让一次观测
        # 看起来像多个连续窗口，需说明实际参与判定的窗口数小于原始行数。
        merged_windows = analysis.get("duplicate_windows_merged", 0)
        if merged_windows:
            lines.append(
                f"- ⚠️ **Duplicate telemetry merged**: {merged_windows} record(s) fell in "
                "the same 5-minute window as a newer record and were dropped before "
                "decision-making. Consecutive-window confirmation counts windows, not "
                "rows — keeping them would let one observation count as several "
                "consecutive windows."
            )
        # 观测流量超出规划假设：plan 的容量/延迟/副本数按 traffic.jsonl 的速率算，
        # 实测速率高一个量级时，这份方案本身已经过期，不能只当作「差几个副本」。
        beyond = analysis.get("load_beyond_plan")
        if beyond:
            planned_avg = beyond.get("planned_avg_rps")
            avg_text = (
                f", avg {format_rate(planned_avg)} req/s"
                if planned_avg is not None
                else ""
            )
            lines.append(
                "- ⚠️ **Observed load is far above the planning assumption**: "
                f"telemetry peaks at {format_rate(beyond.get('observed_peak_rps', 0))} req/s while "
                "this plan was sized for "
                f"{format_rate(beyond.get('planned_peak_rps', 0))} req/s peak{avg_text} — "
                f"{format_number(float(beyond.get('ratio', 0)))}× more. Capacity, latency and replica "
                "count in the plan all follow from that planning rate, so any "
                "violation below means the plan's input is out of date rather than "
                "that the deployment is a few replicas short: re-run `plan` with "
                "traffic that matches the observed rate before acting on the sizing"
            )
        # plan 自身占地越界：后续扩容/缩容判断都建立在不成立的基线上。
        over = analysis.get("plan_over_capacity")
        if over:
            lines.append(
                "- ⚠️ **The plan itself exceeds the GPU limit**: "
                f"{over.get('replicas', 0)} replicas × "
                f"{over.get('gpus_per_replica', 0)} GPUs = "
                f"{over.get('footprint', 0)} GPUs, above the "
                f"{over.get('limit_name')} of {over.get('limit_value', 0)}. Every "
                "scale decision below is evaluated against a baseline that cannot be "
                "satisfied, so fix the plan (or raise the limit) before acting on the "
                "recommendations"
            )
        # 状态文件的上次操作窗口在未来：历史冷却被丢弃，本次可能重复上次操作。
        ignored_reason = analysis.get("state_ignored_reason")
        if ignored_reason == "future_window":
            lines.append(
                "- ⚠️ **Cooldown history discarded**: the state file records the last "
                f"action at window {analysis.get('state_last_action_window')}, later than "
                f"the current telemetry window {analysis.get('current_window')}. The "
                "history was ignored (clock rollback or replayed telemetry), so the "
                "cooldown does NOT apply this cycle — confirm any action below is not a "
                "duplicate of the previous one."
            )
        elif ignored_reason:
            # 状态文件存在却读不出窗口（截断/非 UTF-8/字段类型被改）：这是**最需要
            # 报警**的降级——冷却历史丢了，产物却看起来像「从未有过操作」。
            lines.append(
                "- ⚠️ **Cooldown history unreadable**: `reconcile_state.json` exists but "
                f"no usable `last_action_window` could be read ({ignored_reason}). The "
                "previous action window is unknown, so the cooldown does NOT apply this "
                "cycle and an action below may repeat the last one — check the most "
                "recent change before executing, or delete the state file to rebuild it."
            )
    lines.append("")

    # Current Plan
    lines.append("## Current Deployment\n")
    plan = result.current_plan
    if plan:
        lines.append(f"- GPU Pool: {plan.get('gpu_pool', 'N/A')}")
        lines.append(f"- Backend: {plan.get('backend', 'N/A')}")
        lines.append(f"- Replicas: {plan.get('replicas', 'N/A')}")
        lines.append(f"- TP: {plan.get('tensor_parallel', 'N/A')}")
        # PP 与池容量必须列出：总卡数 = replicas × TP × PP，扩容是否可执行取决于
        # 池容量（scale_replicas 的上限就取「预算 / 池容量」较小者）。此前只写
        # Replicas 与 TP，读者既算不出当前占用，也无法判断建议的扩容在池里放得下。
        lines.append(f"- PP: {plan.get('pipeline_parallel', 'N/A')}")
        capacity = plan.get("gpu_pool_capacity")
        if capacity is not None:
            lines.append(f"- GPU Pool Capacity: {capacity} GPUs")
        lines.append(f"- Precision: {plan.get('precision', 'N/A')}")
        lines.append(f"- Max Num Seqs: {plan.get('max_num_seqs', 'N/A')}")
    lines.append("")

    # Actions
    lines.append("## Recommended Actions\n")
    has_actions = bool(result.actions)
    no_data = analysis.get("status") == "no_data"
    notes = _unresolved_notes(analysis, has_actions=has_actions)
    if not has_actions:
        # 与 CLI 一致：无 telemetry 数据时不能声称部署「在可接受范围内」
        # （那是从零证据得出的结论），需明确说明数据缺失、无法判断。
        if no_data:
            lines.append(
                "**Insufficient data.** No telemetry available to assess "
                "the current deployment; no action can be recommended.\n"
            )
        elif notes:
            # 「被冷却期压制」「错误率偏高」「有信号但无自动手段」是**互相独立**
            # 的提示，可以同时成立（例如错误率 37% 且 KV 已 92% 却无自动缓解手段），
            # 必须逐条输出（曾用 elif 串联导致靠后的容量风险被吞掉）。
            lines.extend(notes)
        else:
            lines.append(
                "**No action needed.** Current deployment is within "
                "acceptable parameters.\n"
            )
    else:
        for i, action in enumerate(result.actions, 1):
            lines.append(f"### Action {i}: {action.action}\n")
            lines.append(_format_change(action))
            lines.append(f"- **Reason**: {action.reason}")
            lines.append(f"- **Confidence**: {action.confidence:.2f}")
            lines.append(f"- **Risk level**: {action.risk_level}")
            if action.requires_restart:
                lines.append(
                    "- ⚠️ **Requires restart**: This change requires service restart and may cause brief downtime"
                )
            lines.append("")
        # 产出动作不等于其他异常消失：错误率 37% 时给出降并发建议，若报告只列动作，
        # 运维会以为失败请求已被这次调整覆盖（本报告只针对延迟/SLO 信号）。
        if notes:
            lines.append("## Unresolved Signals\n")
            lines.extend(notes)

    # Safety Notes
    lines.append("## Safety Notes\n")
    lines.append(
        "- Actions are limited to one per reconcile cycle to avoid compounding changes"
    )
    lines.append(
        "- Scale-down operations require more consecutive windows of low utilization"
    )
    lines.append(
        "- High-risk changes (TP / PP / precision / GPU pool) require manual confirmation"
    )
    # 冷却历史被丢弃时这句话是假的：如实写成「本轮不生效」，而不是让清单自夸
    # 一条当前没有执行的保护。
    if analysis.get("state_ignored_reason"):
        lines.append(
            "- A cooldown period is enforced between consecutive actions, but does NOT "
            "apply this cycle: the previous action window could not be determined"
        )
    else:
        lines.append("- A cooldown period is enforced between consecutive actions")
    lines.append("")

    return "\n".join(lines)


#: 未解决的延迟 / 容量类信号键集（单一来源）：CLI 摘要与 decision_log 的
#: 「延迟与 SLO 正常」前提判断共用这份清单，新增信号键只改这里。
UNRESOLVED_SIGNAL_KEYS: tuple[str, ...] = (
    "cooldown_blocked",
    "kv_high_unactionable",
    "kv_high_rising",
    "kv_dtype_quality_blocked",
    "low_util_unactionable",
    "low_util_blocked_by_kv",
    "scale_down_capacity_shortfall",
    "pending_ttft_violations",
    "pending_itl_violations",
    "pending_low_util_windows",
    "unaddressed_ttft_violations",
    "unaddressed_itl_violations",
    "load_beyond_plan",
    "plan_over_capacity",
    "error_rate_rising",
    "oom_historical",
    "predictive_scale_up_blocked",
)


def _predictive_scale_up_blocked_note(analysis: dict) -> str | None:
    """预测式扩容被余卡限制挡住时的披露：前瞻信号不能静默丢弃."""
    blocked = analysis.get("predictive_scale_up_blocked")
    if not isinstance(blocked, dict):
        return None
    latest = blocked.get("latest_ttft_ms")
    slo = blocked.get("ttft_slo_ms")
    next_total = blocked.get("next_total_gpus")
    detail = ""
    if latest is not None and slo:
        detail = (
            f" Latest TTFT p95 is {format_percent(latest, reference=slo)} of the "
            f"{slo:.0f}ms budget with increasing queue depth — the next windows "
            "are likely to breach the SLO."
        )
    if next_total is not None:
        detail += (
            f" Scaling out by one replica would need {next_total} GPUs; "
            "no headroom in the GPU pool or budget."
        )
    return (
        "**Predictive scale-up blocked.** TTFT is approaching the SLO with "
        "rising queue depth, but no replica headroom is available." + detail + "\n"
    )


def _has_unresolved_non_error_signal(analysis: dict) -> bool:
    """除错误率外，是否还存在未解决的延迟 / 容量类信号.

    错误率提示里的「延迟与 SLO 正常」是一个**前提判断**，只有在没有其他信号时
    才成立：同一份 telemetry 可能既错误率 37%、又只违反了 2 个窗口 TTFT（未达
    3 窗确认阈值，因此不产出动作），此时若照旧写「延迟指标正常」，报告会与紧接
    着的「TTFT 违反 2 个窗口」自相矛盾。
    """
    return bool(any(analysis.get(k) for k in UNRESOLVED_SIGNAL_KEYS))


def _unresolved_notes(analysis: dict, has_actions: bool) -> list[str]:
    """把「未被本次动作解决」的异常信号渲染为提示段落.

    这些信号彼此独立、可以同时成立，因此必须逐条输出，不能用 elif 串联。
    ``has_actions`` 会改变错误率提示的口径：无动作时可以写「延迟与 SLO 正常」，
    有动作时那个前提不成立，且要说明本次动作并不会修掉请求失败。无动作时还要
    再看是否另有延迟/容量信号——有则不能被「延迟正常」这句话掩盖。
    """
    if analysis.get("status") == "no_data":
        return []
    notes: list[str] = []
    if analysis.get("cooldown_blocked"):
        # 有信号触发但被冷却期压制：不能声称「在可接受范围内」，
        # 否则同一条违反 SLO 的 telemetry 第二次会被误报为部署健康。
        # 被压制的建议一并披露：运维需要知道压的是什么才能决定是否人工执行。
        blocked = analysis.get("cooldown_blocked_action")
        detail = ""
        trigger = ""
        if isinstance(blocked, dict) and blocked.get("action"):
            # change_gpu_pool 的目标池留空待人工选定，直接拼 to_value 会显示
            # 成 `-> ` 空箭头，与主路径 "（需人工指定目标池）" 口径不一致。
            if blocked.get("to_value") == "" and blocked.get("from_value") != "":
                detail = (
                    f" Suppressed suggestion: `{blocked['action']}` "
                    f"({blocked.get('field')} {blocked.get('from_value')} -> "
                    "(target requires manual selection))."
                )
            else:
                detail = (
                    f" Suppressed suggestion: `{blocked['action']}` "
                    f"({blocked.get('field')} {blocked.get('from_value')} -> "
                    f"{blocked.get('to_value')})."
                )
            # 触发原因必须与「被压制的是什么」一起写：OOM 不像 TTFT/ITL 那样有
            # pending_* 兜底披露，被压制后摘要里只剩一行 "OOM events: N"，
            # 读者看不出「有信号触发」指的正是 OOM，也就判断不了要不要立刻人工换池。
            if blocked.get("reason"):
                trigger = f" Trigger: {blocked['reason']}."
        notes.append(
            "**Action suppressed by cooldown.** A signal triggered a change, "
            "but it falls within the post-action cooldown window; the "
            "suggested action will be reconsidered in a later cycle. This is "
            "not a statement that the deployment is healthy." + detail + trigger + "\n"
        )
    if analysis.get("error_rate_elevated"):
        # 高错误率多为应用层/上游问题，没有安全的自动配置操作，但绝不能静默：
        # 若同时产出了延迟相关动作，动作并不能覆盖请求失败。
        err = analysis.get("errors", {}).get("avg_error_rate", 0)
        if has_actions:
            notes.append(
                f"**Elevated error rate ({format_percent(err, reference=ERROR_RATE_HEALTH_THRESHOLD)}).** The action above only addresses "
                "the configuration signal it was triggered by; it will not fix "
                "requests that fail. Error "
                "rates this high usually indicate application or upstream faults — "
                "investigate manually before treating this deployment as healthy.\n"
            )
        else:
            if _has_unresolved_non_error_signal(analysis):
                # 同周期还有延迟/容量信号（冷却期压制、未达阈值的违反、
                # 无自动手段的容量风险）：不能声称「延迟与 SLO 正常」。
                notes.append(
                    f"**Elevated error rate ({format_percent(err, reference=ERROR_RATE_HEALTH_THRESHOLD)}).** Latency and SLO metrics "
                    "are not the only problem here — other unresolved signals are "
                    "listed in this report. No automated configuration change is "
                    "recommended (high error rates usually indicate application or "
                    "upstream faults); investigate manually. This is not a statement "
                    "that the deployment is healthy.\n"
                )
            else:
                notes.append(
                    f"**Elevated error rate ({format_percent(err, reference=ERROR_RATE_HEALTH_THRESHOLD)}).** Latency and SLO metrics are "
                    "within bounds, but the error rate is abnormal. No automated "
                    "configuration change is recommended (high error rates usually "
                    "indicate application or upstream faults); investigate manually. "
                    "This is not a statement that the deployment is healthy.\n"
                )
    if analysis.get("kv_high_unactionable"):
        # KV 偏高但生效 dtype 已是最低占用：无自动手段，不能声称部署健康。
        # 「scale out」这条建议要看池里还剩几张卡：plan 正好占满池容量时，报告
        # 同屏写着 `GPU Pool Capacity: 4 GPUs` 与「consider scaling out」，而再开
        # 一个副本要 4 张卡——当天唯一能做的就是换更大显存的池。
        kv_avg = analysis.get("kv_cache_utilization", {}).get("avg", 0)
        footprint = analysis.get("gpu_footprint") or {}
        spare = footprint.get("spare")
        per_replica = footprint.get("gpus_per_replica")
        if spare is None or per_replica is None:
            remedy = "consider scaling out or moving to a larger-memory pool manually."
        elif spare >= per_replica:
            remedy = (
                f"this pool has {spare} spare GPU(s), so scaling out (another "
                f"replica needs {per_replica}) is one option; a pool with more "
                "per-GPU memory is the other."
            )
        else:
            remedy = (
                f"scaling out is not available: this deployment already holds "
                f"{footprint.get('used', 0)} of the pool's "
                f"{footprint.get('capacity', 0)} GPUs and another replica needs "
                f"{per_replica}, so the only lever today is a pool with more "
                "per-GPU memory (or a bigger pool)."
            )
        notes.append(
            f"**KV cache utilization high ({format_percent(kv_avg, reference=KV_CACHE_HIGH_THRESHOLD)}) but no automated "
            "relief available.** The effective KV dtype is already the "
            "lowest-overhead option, so no automatic change can reduce "
            f"memory pressure. Watch capacity headroom; {remedy} This is not a "
            "statement that the deployment is healthy.\n"
        )
    blocked_quality = analysis.get("kv_dtype_quality_blocked")
    if blocked_quality:
        # KV 偏高本可切 fp8 缓解，但用户在 slo.yaml 声明的 minimum_quality_retention
        # 高于 fp8 的质量保持率：plan 侧不会推荐 fp8 方案，reconcile 也不应替用户
        # 接受他已显式拒绝的质量损失。静默跳过会让「KV 已 92%」被误报为健康，
        # 所以这里如实披露被约束拦下的事实与两个数值，供人工权衡。
        notes.append(
            f"**KV cache utilization high, but switching to fp8 is blocked by the "
            f"quality constraint.** The declared `minimum_quality_retention` "
            f"({blocked_quality.get('minimum_quality_retention', 0)}) is stricter "
            f"than the combined weight + fp8 KV quality retention "
            f"({blocked_quality.get('fp8_quality_retention', 0)}), so no dtype "
            "change is applied. Watch capacity headroom; if memory pressure "
            "matters more than the extra quality, relax the constraint or move "
            "to a larger-memory pool manually. This is not a statement that the "
            "deployment is healthy.\n"
        )
    if analysis.get("low_util_unactionable"):
        # 低利用但副本数已为 1：无法缩容，不能声称部署健康（成本信号仍在）。
        # 但同周期已有显存压力（OOM / KV 高位）时，本报告的主建议往往是**换更大
        # 显存的池**；此处若照旧写「换更小更便宜的池省钱」，同一屏就是两条方向
        # 相反、都指向换池的建议（实测 OOM 12 次 + GPU 10% 时，Action 1 的理由是
        # larger-memory GPU pool，Unresolved Signals 却说 smaller/cheaper）。
        memory_pressure = has_active_memory_pressure(analysis)
        if memory_pressure:
            notes.append(
                "**GPU utilization persistently low, but this cycle also shows "
                "memory pressure (OOM or KV cache near its limit).** Moving to a "
                "smaller/cheaper GPU pool is not advisable until that memory "
                "pressure is resolved — evaluate cost optimization afterwards. "
                "This is not a statement that the deployment is healthy.\n"
            )
        else:
            notes.append(
                "**GPU utilization persistently low, but the deployment is "
                "already at a single replica.** Scale-down is not possible; "
                "evaluate a smaller/cheaper GPU pool manually if cost savings "
                "matter. This is not a statement that the deployment is healthy.\n"
            )
    blocked = analysis.get("low_util_blocked_by_kv")
    if blocked:
        # 成本信号与容量信号冲突：缩容会把单副本 KV 占用按 replicas/(replicas-1)
        # 放大（2→1 即翻倍）。旧实现两边都写，报告一边建议 2→1、一边说 KV 92%
        # 请人工扩容，读者照着执行就会把「即将 OOM」变成「马上 OOM」。
        notes.append(
            f"**Scale-down suppressed by KV cache pressure.** GPU utilization "
            f"stayed below the low-utilization threshold for "
            f"{blocked.get('windows', 0)} consecutive windows, but KV cache is at "
            f"{format_percent(blocked.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)} (avg "
            f"{format_percent(blocked.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}). "
            f"Dropping from {blocked.get('replicas', 0)} to "
            f"{max(blocked.get('replicas', 0) - 1, 1)} replica(s) would put roughly "
            f"{format_percent(blocked.get('projected_kv', 0))} of the KV budget on a single "
            "replica, so the cost saving is deferred: reduce max_num_seqs or move "
            "to a larger-memory pool first. This is not a statement that the "
            "deployment is healthy.\n"
        )
    shortfall = analysis.get("scale_down_capacity_shortfall")
    if shortfall:
        # 缩容同样砍供给：2 个副本、容量余量 21%（规划时刚好过 20% 门槛）缩到 1 个
        # 副本后，同一份规划负载下余量变成 −58%，而 Recommended Actions 只写
        # risk=low / confidence 0.70。负载确实偏低时缩容是对的，但读者必须看到
        # 「执行后这份方案不再满足它自己的容量约束」，否则会把成本优化当成无损操作。
        notes.append(
            f"**Scale-down drops capacity headroom below the declared minimum.** "
            f"The plan met `minimum_capacity_headroom` with "
            f"{format_percent(shortfall.get('planned_headroom', 0), reference=shortfall.get('minimum_headroom', 0))} headroom at "
            f"{shortfall.get('replicas', 0)} replica(s); the same planned traffic on "
            f"{shortfall.get('target_replicas', 0)} replica(s) would leave "
            f"{format_percent(shortfall.get('projected_headroom', 0), reference=shortfall.get('minimum_headroom', 0))} (minimum "
            f"{format_percent(shortfall.get('minimum_headroom', 0))}). The scale-down above is "
            "justified by the observed load, but if traffic returns to the planned "
            "peak this footprint will not hold: re-run `plan` with the observed "
            "traffic before treating the smaller shape as correctly sized.\n"
        )
    beyond = analysis.get("load_beyond_plan")
    if beyond:
        # 报告开头已经点出「观测负载远超规划假设」，末尾却照旧写「No action needed.
        # Current deployment is within acceptable parameters.」——结论与紧邻的证据
        # 相反：plan 的副本数/容量余量/延迟估算都是按小 30 倍的速率算的，「无需
        # 动作」只说明这份 telemetry 不需要改配置，不说明部署被正确选型。
        # 同周期有动作时不能说「No configuration change is justified」——上面
        # Recommended Actions 正列着一条变更；也不能说成只是显存兜底，扩容本身
        # 就是在同一份过期基线上算出来的。
        if has_actions:
            conclusion = (
                "Any action listed above is computed on top of this stale baseline, "
                "so it does not substitute for re-sizing the deployment. Re-run "
                "`plan` with traffic that matches the observed rate before treating "
                "the deployment as correctly sized. "
            )
        else:
            conclusion = (
                "No configuration change is justified by this telemetry, but re-run "
                "`plan` with traffic that matches the observed rate before treating "
                "the deployment as correctly sized. "
            )
        # planned_avg_rps 是可选字段（schema 里默认 None）：只在 plan 里写了峰值、
        # 没写均值时，`{None:.2f}` 会直接抛 TypeError——reconcile 打印的是裸
        # traceback。同一段话在报告开头已经按「均值可为 None」处理，这里必须一致。
        planned_avg = beyond.get("planned_avg_rps")
        planned_avg_text = (
            f" (avg {format_rate(planned_avg)} req/s)" if planned_avg is not None else ""
        )
        notes.append(
            f"**Plan input is out of date ({format_number(float(beyond.get('ratio', 0)))}× the planned "
            f"peak).** Telemetry peaks at {format_rate(beyond.get('observed_peak_rps', 0))} "
            f"req/s while this plan was sized for "
            f"{format_rate(beyond.get('planned_peak_rps', 0))} req/s{planned_avg_text}, so the "
            "replica count, "
            "capacity headroom and latency estimates in this report describe a much "
            "smaller workload. " + conclusion + "This is not a statement that the "
            "deployment is healthy.\n"
        )
    over = analysis.get("plan_over_capacity")
    if over:
        notes.append(
            f"**The plan requires {over.get('footprint', 0)} GPUs but the limit is "
            f"{over.get('limit_value', 0)} ({over.get('limit_name')}).** "
            f"{over.get('replicas', 0)} replicas × {over.get('gpus_per_replica', 0)} "
            "GPUs per replica already exceed what the cluster/budget allows, so the "
            "scale-up and scale-down headroom computed in this report starts from a "
            "baseline that cannot be satisfied. Healthy telemetry does not make this "
            "plan deployable: fix the plan or raise the limit first. This is not a "
            "statement that the deployment is healthy.\n"
        )
    rising = analysis.get("kv_high_rising")
    if rising:
        # 最近窗口越过高水位、但均值还没到「持续偏高」：不换 dtype（那是长期占用
        # 的判断），也绝不能输出「在可接受范围内」——同屏的 max 已经写着越线了。
        notes.append(
            f"**KV cache utilization crossed the high watermark in the latest "
            f"window ({format_percent(rising.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}) but not yet on average "
            f"({format_percent(rising.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)} over {rising.get('windows', 0)} "
            f"window(s), consecutive streak above it: "
            f"{rising.get('windows_above_high', 0)} window(s)).** "
            "Switching KV dtype is only recommended once the pressure is sustained, "
            "so no automated change is made this cycle — but do not read this as a "
            "clean bill of health: KV is climbing toward the critical "
            "threshold, so watch the next windows and be ready to lower "
            "max_num_seqs or move to a larger-memory pool. This is not a statement "
            "that the deployment is healthy.\n"
        )
    rising_error = analysis.get("error_rate_rising")
    if rising_error:
        # 均值口径把「正在发生的故障」平均掉了：20 个窗口里最新一个 60% 失败、
        # 其余干净时均值 3%，低于 5% 阈值，报告只印 avg 与「可接受」。
        notes.append(
            f"**Error rate spiked in the latest window "
            f"({format_percent(rising_error.get('latest_error_rate', 0), reference=rising_error.get('threshold', 0))}, above the "
            f"{format_percent(rising_error.get('threshold', 0))} health threshold) while the "
            f"{rising_error.get('windows', 0)}-window average stays at "
            f"{format_percent(rising_error.get('avg_error_rate', 0), reference=rising_error.get('threshold', 0))} ("
            f"consecutive streak above the threshold: "
            f"{rising_error.get('windows_above', 0)} window(s)).** "
            "Averaging historically clean windows must not be read as "
            "a healthy deployment: requests are failing right now, so check the "
            "latest window's upstream/application logs before trusting the rest of "
            "this report. This is not a statement that the deployment is healthy.\n"
        )
    historical_oom = analysis.get("oom_historical")
    if historical_oom:
        # 全程累计的 OOM 会被当成「正在发生」而给出换池（需重启）建议；反过来，
        # 若只是不再触发动作而不披露，报告会把「之前 OOM 过 2 次」与「在可接受
        # 范围内」放在同一屏。两者都误导，故改为「不改配置 + 明确说明发生在何时」。
        notes.append(
            f"**OOM events occurred earlier in this window set "
            f"({historical_oom.get('total_events', 0)} events, most recently "
            f"{historical_oom.get('windows_since_last_oom', 0)} windows ago), but "
            f"none in the last {historical_oom.get('recent_window_count', 0)} "
            "windows.** The deployment is not changed on that basis — a GPU pool "
            "move needs a restart and the recent windows show no OOM — but the "
            "earlier events are not explained by the current windows either: "
            "confirm the trigger (request burst, batch size, cache growth) was "
            "actually resolved before treating the deployment as healthy.\n"
        )
    # 已确认的延迟违反 + 本轮动作不处置它（OOM 触底后只能切 KV dtype/换池、成本信号
    # 要缩容）：被丢弃的候选动作 reason 里有 streak，若对此沉默，读者会把「换 dtype」
    # 或「缩容」当成延迟问题的处置结果。
    for key, metric in (
        ("unaddressed_ttft_violations", "TTFT"),
        ("unaddressed_itl_violations", "ITL"),
    ):
        unaddressed = analysis.get(key)
        if not unaddressed:
            continue
        head = (
            f"**{metric} SLO violated for {unaddressed.get('windows', 0)} "
            f"consecutive window(s) (latest {format_number(unaddressed.get('latest_ms', 0), reference=unaddressed.get('threshold_ms', 0))}ms "
            f"vs the {format_number(unaddressed.get('threshold_ms', 0))}ms limit), and this "
            f"cycle's action (`{unaddressed.get('action', '')}`) "
        )
        if unaddressed.get("mitigating"):
            # 动作顺带降排队（降批量 / 扩副本），但档位是别的信号选的：
            # 64→48 是对着 KV 水位算的，与 1600ms→800ms 的目标没有关系。
            notes.append(
                head
                + "was not sized for it.** The action reduces queueing, but it was "
                "selected for another signal, so this breach cannot be considered "
                "handled: re-check the metric after the action lands and keep a "
                "dedicated action for it on the table.\n"
            )
            continue
        notes.append(
            head
            + "does not address it.** The action above relieves memory pressure / "
            "cost rather than the queueing delay behind this violation, so the "
            "latency breach is still open: re-check the metric after the action "
            "lands and plan the capacity change it needs. This is not a statement "
            "that the deployment is healthy.\n"
        )
    # 信号已出现但没有对应动作：未达确认阈值（观察继续）与已达阈值但被压制
    # （只有冷却期会压制动作：`SafeguardEngine.is_allowed` 只有冷却与单次单操作
    # 两条规则，错误率只做提示、从不拦动作）都要如实披露——后者的 streak 数只
    # 存在于被丢弃的 action.reason 里，若不在此处补披露，读者反而看不到违规已
    # 持续多久。
    for key, metric, need in (
        ("pending_ttft_violations", "TTFT", 3),
        ("pending_itl_violations", "ITL", 3),
    ):
        windows_seen = analysis.get(key, 0)
        if not windows_seen:
            continue
        if windows_seen >= need:
            if analysis.get("cooldown_blocked"):
                # 冷却期是本轮唯一的压制来源，上一段已经把「被压制的是哪条建议、
                # 触发原因是什么」写清楚了：此处再把原因写成未知（或不写），读者
                # 就只能自己去把两段拼起来，甚至去核对一个并不存在的门禁。
                blocked = analysis.get("cooldown_blocked_action") or {}
                # 被压制动作可能由另一信号触发（如 TTFT 降并发，而同一轮 ITL 也
                # 连续违反）：把它写成「这条违反需要的变更」会错误归因，读者据此
                # 会以为降并发已覆盖 ITL（GPU 饱和时真正需要的是扩容）。
                if blocked.get("origin") == metric.lower():
                    target = (
                        blocked.get("to_value")
                        if blocked.get("to_value") != ""
                        else "a target that requires manual selection"
                    )
                    detail = (
                        f" The change this breach needs is the suppressed suggestion "
                        f"above (`{blocked['action']}`, {blocked.get('field')} "
                        f"{blocked.get('from_value')} -> {target}); it is what the "
                        "cooldown is holding back and it is re-evaluated once the "
                        "cooldown ends."
                    )
                    notes.append(
                        f"**{metric} SLO violated for {windows_seen} consecutive "
                        f"window(s) (at or above the {need}-window confirmation "
                        "threshold); the suggested change is held by the post-action "
                        f"cooldown, so no action was made this cycle.**{detail} This is "
                        "not a statement that the deployment is healthy.\n"
                    )
                else:
                    detail = ""
                    if blocked.get("action"):
                        target = (
                            blocked.get("to_value")
                            if blocked.get("to_value") != ""
                            else "a target that requires manual selection"
                        )
                        detail = (
                            f" The suppressed suggestion above (`{blocked['action']}`, "
                            f"{blocked.get('field')} {blocked.get('from_value')} -> "
                            f"{target}) was generated for another signal, not for this "
                            "breach, and will be re-evaluated once the cooldown ends."
                        )
                    notes.append(
                        f"**{metric} SLO violated for {windows_seen} consecutive "
                        f"window(s) (at or above the {need}-window confirmation "
                        "threshold); no action sized for this breach was emitted this "
                        "cycle, and the candidates raised were held by the post-action "
                        f"cooldown.**{detail} This is not a statement that the "
                        "deployment is healthy.\n"
                    )
                continue
            notes.append(
                f"**{metric} SLO violated for {windows_seen} consecutive "
                f"window(s) (at or above the {need}-window confirmation "
                "threshold), but no action was made this cycle.** This is not "
                "a statement that the deployment is healthy.\n"
            )
        else:
            notes.append(
                f"**{metric} SLO violated for {windows_seen} consecutive "
                f"window(s), below the {need}-window confirmation threshold.** "
                "No action this cycle — observation continues. This is not a "
                "statement that the deployment is healthy.\n"
            )
    # 单副本无法缩容 / 被 KV 投影拦下已有专门条目（见上），此处不再重复一条
    # 「no scale-down was made」——同一份 Unresolved Signals 里同一件事写两遍，
    # 读者会以为是两个不同的问题。
    low_util_explained = bool(
        analysis.get("low_util_unactionable") or analysis.get("low_util_blocked_by_kv")
    )
    pending_low = 0 if low_util_explained else analysis.get("pending_low_util_windows", 0)
    if pending_low >= 5:
        if analysis.get("low_util_deferred_for_scaling"):
            notes.append(
                f"**GPU utilization low for {pending_low} consecutive window(s) "
                f"(at or above the 5-window confirmation threshold); no scale-down "
                "was proposed this cycle because a scale-up direction signal was "
                "raised alongside it.** This is not a statement that the "
                "deployment is healthy.\n"
            )
        else:
            notes.append(
                f"**GPU utilization low for {pending_low} consecutive window(s) "
                f"(at or above the 5-window confirmation threshold), but no "
                "scale-down was made this cycle.** This is not a statement that "
                "the deployment is healthy.\n"
            )
    elif pending_low:
        notes.append(
            f"**GPU utilization low for {pending_low} consecutive window(s), "
            "below the 5-window confirmation threshold.** No scale-down this "
            "cycle — observation continues. This is not a statement that the "
            "deployment is healthy.\n"
        )
    blocked_predictive = _predictive_scale_up_blocked_note(analysis)
    if blocked_predictive:
        notes.append(blocked_predictive)
    return notes


def _format_change(action: ReconcileAction) -> str:
    """格式化操作的变更描述.

    ``change_gpu_pool`` 因需要人工选定目标池，to_value 为空；此时直接写
    ``to `` `` 会显示成「从 A 到 空」这种看似损坏的输出，改为说明需人工指定。
    """
    if action.to_value == "" and action.from_value != "":
        return (
            f"- **Change**: `{action.field}` move away from `{action.from_value}` "
            "(target requires manual selection)"
        )
    return (
        f"- **Change**: `{action.field}` from `{action.from_value}` to `{action.to_value}`"
    )
