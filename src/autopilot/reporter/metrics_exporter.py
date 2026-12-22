"""Reconcile 产物的 Prometheus 文本格式导出.

竞品（Dynamo Planner / AIBrix / llm-d）都原生接入 Prometheus；AutoPilot 此前
只有 actions.json / decision_log.md，每轮对账都要人工读 Markdown。本模块把
analysis 摘要与建议动作转成标准 Prometheus text format（``metrics.txt``），
可直接被 ``file_sd`` / node_exporter textfile collector 抓取。

只做忠实转译，不做任何新的判定：所有数值来自 reconcile 已产出的
analysis 摘要，避免监控口径与决策口径漂移。
"""

from collections.abc import Mapping

from autopilot.models import ReconcileAction

# 会写入 ``autopilot_signal_active`` 的分析信号键（单一来源，供测试对照）。
# 数值型 pending_* 以「> 0」为激活；布尔/字典以真值为激活。
SIGNAL_KEYS: tuple[str, ...] = (
    "kv_high_unactionable",
    "kv_dtype_quality_blocked",
    "kv_high_rising",
    "low_util_unactionable",
    "low_util_blocked_by_kv",
    "low_util_deferred_for_scaling",
    "load_beyond_plan",
    "oom_historical",
    "error_rate_elevated",
    "error_rate_rising",
    "plan_over_capacity",
    "cooldown_blocked",
    "pending_ttft_violations",
    "pending_itl_violations",
    "pending_low_util_windows",
    "unaddressed_ttft_violations",
    "unaddressed_itl_violations",
    "predictive_scale_up_blocked",
)


def _escape_label(value: str) -> str:
    """转义 label 值中的反斜杠、双引号与换行（Prometheus text format 要求）."""
    return (
        value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    )


def _fmt_value(value: object) -> str:
    """把数值渲染为 Prometheus 样本值（布尔/字符串拒绝，保持口径忠实）.

    浮点统一量化到 12 位有效数字：Windows 窗口均值等聚合结果在
    Python 3.11/3.12 下可能相差最后一位 ULP，全精度 repr 会让黄金样例
    无意义漂移；12 位对监控精度远超需要。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"非数值样本: {value!r}")
    if isinstance(value, float):
        return repr(float(f"{value:.12g}"))
    return str(value)


def _metric(lines: list[str], name: str, help_text: str, mtype: str) -> None:
    lines.append(f"# HELP {name} {help_text}")
    lines.append(f"# TYPE {name} {mtype}")


def _sample(
    lines: list[str],
    name: str,
    value: object,
    labels: Mapping[str, str] | None = None,
) -> None:
    if labels:
        rendered = ",".join(
            f'{k}="{_escape_label(v)}"' for k, v in labels.items()
        )
        lines.append(f"{name}{{{rendered}}} {_fmt_value(value)}")
    else:
        lines.append(f"{name} {_fmt_value(value)}")


def _stat_samples(
    lines: list[str],
    name: str,
    help_text: str,
    stats: Mapping[str, object] | None,
    allowed: tuple[str, ...],
) -> None:
    """输出 avg/max/min 这类按 stat 标签区分的多值指标；缺失键如实跳过."""
    _metric(lines, name, help_text, "gauge")
    if not stats:
        return
    for stat in allowed:
        if stat in stats:
            _sample(lines, name, stats[stat], {"stat": stat})


def generate_metrics(
    actions: list[ReconcileAction],
    summary: Mapping[str, object],
    current_plan: Mapping[str, object],
) -> str:
    """把 reconcile 的分析摘要与建议动作渲染为 Prometheus 文本格式.

    Args:
        actions: 本周期建议动作（可为空）。
        summary: ``analyze_telemetry`` 产物 + 决策引擎补充的披露键。
        current_plan: 当前部署方案 dict（用于暴露 replicas/TP/池容量等基线）。
    """
    lines: list[str] = []

    _metric(lines, "autopilot_telemetry_windows", "参与判定的 telemetry 窗口数", "gauge")
    _sample(lines, "autopilot_telemetry_windows", summary.get("windows", 0))
    current_window = summary.get("current_window")
    if current_window is not None:
        _metric(lines, "autopilot_current_window", "本次对账所在窗口序号", "gauge")
        _sample(lines, "autopilot_current_window", current_window)

    _stat_samples(
        lines,
        "autopilot_ttft_p95_ms",
        "TTFT P95 毫秒（窗口聚合）",
        summary.get("ttft"),  # type: ignore[arg-type]
        ("avg", "max", "min"),
    )
    _stat_samples(
        lines,
        "autopilot_itl_p95_ms",
        "ITL P95 毫秒（窗口聚合）",
        summary.get("itl"),  # type: ignore[arg-type]
        ("avg", "max", "min"),
    )
    _stat_samples(
        lines,
        "autopilot_gpu_utilization",
        "GPU 利用率（窗口聚合）",
        summary.get("gpu_utilization"),  # type: ignore[arg-type]
        ("avg", "max", "min"),
    )
    _stat_samples(
        lines,
        "autopilot_kv_cache_utilization",
        "KV cache 利用率（窗口聚合）",
        summary.get("kv_cache_utilization"),  # type: ignore[arg-type]
        ("avg", "max", "min"),
    )
    _stat_samples(
        lines,
        "autopilot_request_rate",
        "请求速率 req/s（窗口聚合）",
        summary.get("request_rate"),  # type: ignore[arg-type]
        ("avg", "max"),
    )
    _stat_samples(
        lines,
        "autopilot_queue_depth",
        "队列深度（窗口聚合）",
        summary.get("queue_depth"),  # type: ignore[arg-type]
        ("avg", "max"),
    )
    _stat_samples(
        lines,
        "autopilot_error_rate",
        "错误率（窗口聚合）",
        summary.get("errors"),  # type: ignore[arg-type]
        ("avg_error_rate", "max_error_rate"),
    )

    errors = summary.get("errors")
    _metric(lines, "autopilot_oom_events_total", "本批窗口累计 OOM 次数", "counter")
    total_oom = errors.get("total_oom", 0) if isinstance(errors, Mapping) else 0
    _sample(lines, "autopilot_oom_events_total", total_oom)

    _metric(lines, "autopilot_plan_replicas", "当前部署方案副本数", "gauge")
    _sample(lines, "autopilot_plan_replicas", current_plan.get("replicas", 0))
    _metric(lines, "autopilot_plan_tensor_parallel", "当前部署方案 TP 度", "gauge")
    _sample(lines, "autopilot_plan_tensor_parallel", current_plan.get("tensor_parallel", 1))
    _metric(lines, "autopilot_plan_pipeline_parallel", "当前部署方案 PP 度", "gauge")
    _sample(lines, "autopilot_plan_pipeline_parallel", current_plan.get("pipeline_parallel", 1))
    if current_plan.get("gpu_pool_capacity") is not None:
        _metric(lines, "autopilot_plan_gpu_pool_capacity", "当前 GPU 池容量（卡）", "gauge")
        _sample(lines, "autopilot_plan_gpu_pool_capacity", current_plan["gpu_pool_capacity"])

    _metric(
        lines,
        "autopilot_signal_active",
        "处于激活状态的对账信号（1=激活；仅列出激活项）",
        "gauge",
    )
    for key in SIGNAL_KEYS:
        value = summary.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            active = value > 0
        else:
            active = bool(value)
        if active:
            _sample(lines, "autopilot_signal_active", 1, {"signal": key})
    load_beyond = summary.get("load_beyond_plan")
    if isinstance(load_beyond, Mapping) and load_beyond.get("ratio") is not None:
        _metric(
            lines,
            "autopilot_load_beyond_plan_ratio",
            "观测峰值速率相对规划峰值的倍数",
            "gauge",
        )
        _sample(lines, "autopilot_load_beyond_plan_ratio", load_beyond["ratio"])

    _metric(
        lines,
        "autopilot_reconcile_action_info",
        "本周期建议动作（1 条样本 = 1 个动作；value 恒为 1）",
        "gauge",
    )
    for action in actions:
        _sample(
            lines,
            "autopilot_reconcile_action_info",
            1,
            {
                "action": action.action,
                "field": action.field,
                "from_value": str(action.from_value),
                "to_value": str(action.to_value),
                "risk": action.risk_level,
                "requires_restart": str(action.requires_restart).lower(),
                "confidence": f"{action.confidence:.2f}",
            },
        )

    if summary.get("state_ignored_reason"):
        _metric(
            lines,
            "autopilot_cooldown_state_ignored",
            "跨周期冷却状态文件无法使用（冷却期本轮不生效）",
            "gauge",
        )
        _sample(
            lines,
            "autopilot_cooldown_state_ignored",
            1,
            {
                "reason": str(summary.get("state_ignored_reason")),
            },
        )

    lines.append("# EOF")
    return "\n".join(lines) + "\n"
