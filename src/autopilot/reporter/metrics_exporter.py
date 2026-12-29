"""Prometheus text-format export of reconcile artifacts.

Competing products (Dynamo Planner / AIBrix / llm-d) integrate with Prometheus
natively; AutoPilot previously only produced actions.json / decision_log.md,
requiring a human to read Markdown after every reconcile cycle. This module
converts the analysis summary and recommended actions into the standard
Prometheus text format (``metrics.txt``), which can be scraped directly by
``file_sd`` / the node_exporter textfile collector.

It performs a faithful translation only, with no new judgments: every value
comes from the analysis summary already produced by reconcile, preventing
drift between the monitoring view and the decision view.
"""

from collections.abc import Mapping

from autopilot.models import ReconcileAction

# Analysis signal keys written into ``autopilot_signal_active`` (single source
# of truth, for test comparison). Numeric pending_* keys are active when
# "> 0"; other disclosure values are active when truthy.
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
    "zero_replica_status",
    "itl_quality_unverified",
)


def _escape_label(value: str) -> str:
    """Escape backslashes, double quotes and newlines in label values (required by Prometheus text format)."""
    return (
        value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    )


def _fmt_value(value: object) -> str:
    """Render a number as a Prometheus sample value (reject booleans/strings to stay faithful).

    Floats are uniformly quantized to 12 significant digits: aggregates such as
    window means can differ in the last ULP between Python 3.11/3.12, and
    full-precision repr would make golden samples drift meaninglessly; 12
    digits far exceeds the precision monitoring needs.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Non-numeric sample: {value!r}")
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
    """Emit a multi-value metric distinguished by stat labels (avg/max/min etc.); skip missing keys faithfully."""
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
    """Render the reconcile analysis summary and recommended actions as Prometheus text format.

    Args:
        actions: Recommended actions for this cycle (may be empty).
        summary: Output of ``analyze_telemetry`` plus disclosure keys added by
            the decision engine.
        current_plan: Current deployment plan dict (used to expose baselines
            such as replicas/TP/pool capacity).
    """
    lines: list[str] = []

    _metric(lines, "autopilot_telemetry_windows", "Number of telemetry windows considered in the analysis", "gauge")
    _sample(lines, "autopilot_telemetry_windows", summary.get("windows", 0))
    current_window = summary.get("current_window")
    if current_window is not None:
        _metric(lines, "autopilot_current_window", "Window index of this reconcile cycle", "gauge")
        _sample(lines, "autopilot_current_window", current_window)

    _stat_samples(
        lines,
        "autopilot_ttft_p95_ms",
        "TTFT P95 in milliseconds (window aggregates)",
        summary.get("ttft"),  # type: ignore[arg-type]
        ("avg", "max", "min"),
    )
    _stat_samples(
        lines,
        "autopilot_itl_p95_ms",
        "ITL P95 in milliseconds (window aggregates)",
        summary.get("itl"),  # type: ignore[arg-type]
        ("avg", "max", "min"),
    )
    _stat_samples(
        lines,
        "autopilot_gpu_utilization",
        "GPU utilization (window aggregates)",
        summary.get("gpu_utilization"),  # type: ignore[arg-type]
        ("avg", "max", "min"),
    )
    _stat_samples(
        lines,
        "autopilot_kv_cache_utilization",
        "KV cache utilization (window aggregates)",
        summary.get("kv_cache_utilization"),  # type: ignore[arg-type]
        ("avg", "max", "min"),
    )
    _stat_samples(
        lines,
        "autopilot_request_rate",
        "Request rate in req/s (window aggregates)",
        summary.get("request_rate"),  # type: ignore[arg-type]
        ("avg", "max"),
    )
    _stat_samples(
        lines,
        "autopilot_queue_depth",
        "Queue depth (window aggregates)",
        summary.get("queue_depth"),  # type: ignore[arg-type]
        ("avg", "max"),
    )
    _stat_samples(
        lines,
        "autopilot_error_rate",
        "Error rate (window aggregates)",
        summary.get("errors"),  # type: ignore[arg-type]
        ("avg_error_rate", "max_error_rate"),
    )

    errors = summary.get("errors")
    _metric(lines, "autopilot_oom_events_total", "Total OOM events across this batch of windows", "counter")
    total_oom = errors.get("total_oom", 0) if isinstance(errors, Mapping) else 0
    _sample(lines, "autopilot_oom_events_total", total_oom)

    _metric(lines, "autopilot_plan_replicas", "Replica count of the current deployment plan", "gauge")
    _sample(lines, "autopilot_plan_replicas", current_plan.get("replicas", 0))
    _metric(lines, "autopilot_plan_tensor_parallel", "Tensor parallel degree of the current deployment plan", "gauge")
    _sample(lines, "autopilot_plan_tensor_parallel", current_plan.get("tensor_parallel", 1))
    _metric(lines, "autopilot_plan_pipeline_parallel", "Pipeline parallel degree of the current deployment plan", "gauge")
    _sample(lines, "autopilot_plan_pipeline_parallel", current_plan.get("pipeline_parallel", 1))
    if current_plan.get("gpu_pool_capacity") is not None:
        _metric(lines, "autopilot_plan_gpu_pool_capacity", "Current GPU pool capacity (GPUs)", "gauge")
        _sample(lines, "autopilot_plan_gpu_pool_capacity", current_plan["gpu_pool_capacity"])

    _metric(
        lines,
        "autopilot_signal_active",
        "Active reconcile signals (1=active; only active items are listed)",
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
            "Observed peak rate as a multiple of the planned peak rate",
            "gauge",
        )
        _sample(lines, "autopilot_load_beyond_plan_ratio", load_beyond["ratio"])

    _metric(
        lines,
        "autopilot_reconcile_action_info",
        "Recommended actions for this cycle (1 sample = 1 action; value is always 1)",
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
            "Cross-cycle cooldown state file unusable (cooldown not in effect this cycle)",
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
