"""Builds the immutable signal snapshot for one reconcile decision cycle."""

from autopilot.models import DeploymentPlan
from autopilot.models.slo import DEFAULT_P95_ITL_MS, DEFAULT_P95_TTFT_MS
from autopilot.models.telemetry import TelemetryRecord
from autopilot.reconciler.decision.constants import (
    CONSECUTIVE_WINDOWS_SCALE_DOWN,
    ERROR_RATE_HEALTH_THRESHOLD,
    FORECAST_DAMPING_FACTOR,
    GPU_UTIL_LOW_THRESHOLD,
    GPU_UTIL_QUIET_THRESHOLD,
    LOAD_BEYOND_PLAN_FACTOR,
    RECENT_OOM_WINDOWS,
    SCALE_DOWN_DAMPING_FACTOR,
)
from autopilot.reconciler.decision.context import DecisionContext
from autopilot.reconciler.decision.signals import (
    _above_error_threshold,
    _above_ratio_threshold,
    _below_ratio_threshold,
    _exceeds_latency_slo,
    _last_scale_up_index,
    _trailing_streak,
    _trailing_window_span,
    dedupe_same_window,
    resolve_damping_factor,
    resolve_forecast_period_windows,
    resolve_headroom_threshold,
)
from autopilot.reconciler.safeguards import SafeguardEngine
from autopilot.reconciler.state import window_index


def _resolve_configuration(
    *,
    window_seconds: int,
    telemetry: list[TelemetryRecord],
    safeguard: SafeguardEngine | None,
    constraints,
    cost_mode: str,
    headroom_threshold: float | None,
    forecast_period_windows: int | None,
    forecast_horizon_windows: int | None,
    scale_down_damping_factor: float | None,
    forecast_damping_factor: float | None,
):
    resolved_scale_down_damping = resolve_damping_factor(
        scale_down_damping_factor,
        name="scale_down_damping_factor",
        default=SCALE_DOWN_DAMPING_FACTOR,
    )
    resolved_forecast_damping = resolve_damping_factor(
        forecast_damping_factor,
        name="forecast_damping_factor",
        default=FORECAST_DAMPING_FACTOR,
    )
    # Dedupe repeated rows within the same window first: consecutive-window
    # confirmation counts by window, repeated rows must not pad the count.
    telemetry, _ = dedupe_same_window(telemetry, window_seconds)
    if safeguard is None:
        safeguard = SafeguardEngine()
    ttft_slo = constraints.p95_ttft_ms if constraints else DEFAULT_P95_TTFT_MS
    itl_slo = constraints.p95_itl_ms if constraints else DEFAULT_P95_ITL_MS
    resolved_headroom = resolve_headroom_threshold(cost_mode, headroom_threshold)
    resolved_period = resolve_forecast_period_windows(forecast_period_windows)
    return (
        telemetry,
        safeguard,
        ttft_slo,
        itl_slo,
        resolved_headroom,
        resolved_period,
        resolved_scale_down_damping,
        resolved_forecast_damping,
    )


def _compute_streaks(
    telemetry: list[TelemetryRecord],
    windows: list[int],
    analysis: dict,
    ttft_slo: float,
    itl_slo: float,
    window_seconds: int,
) -> tuple[int, int, list[float], list[float], int, int, int | None]:
    """Compute latency/GPU streaks and low-utilization cooling disclosure."""
    ttft_violations = _trailing_streak(
        windows,
        [r.p95_ttft_ms for r in telemetry],
        lambda v: _exceeds_latency_slo(v, ttft_slo),
    )
    itl_violations = _trailing_streak(
        windows,
        [r.p95_itl_ms if r.itl_quality == "measured" else 0.0 for r in telemetry],
        lambda v: _exceeds_latency_slo(v, itl_slo),
    )
    gpu_utils = [r.gpu_utilization for r in telemetry]
    raw_consecutive_low = _trailing_streak(
        windows, gpu_utils, lambda v: _below_ratio_threshold(v, GPU_UTIL_LOW_THRESHOLD)
    )
    quiet_flags = [
        1.0
        if _below_ratio_threshold(u, GPU_UTIL_QUIET_THRESHOLD) and r.queue_depth == 0
        else 0.0
        for r, u in zip(telemetry, gpu_utils, strict=True)
    ]
    raw_consecutive_quiet = _trailing_streak(windows, quiet_flags, lambda v: v > 0.0)
    # A scale-up can leave GPU utilization low while newly added replicas cool
    # down. If the low-utilization streak accumulated before that scale-up is
    # allowed to trigger a scale-down immediately, the controller flaps
    # up->down->up. Only low-utilization windows observed since the latest
    # observed replica increase count toward the scale-down confirmation.
    last_scale_up_index = _last_scale_up_index(telemetry)
    streak_start = last_scale_up_index if last_scale_up_index is not None else 0
    if streak_start:
        consecutive_low = _trailing_streak(
            windows[streak_start:],
            gpu_utils[streak_start:],
            lambda v: _below_ratio_threshold(v, GPU_UTIL_LOW_THRESHOLD),
        )
        consecutive_quiet = _trailing_streak(
            windows[streak_start:],
            quiet_flags[streak_start:],
            lambda v: v > 0.0,
        )
    else:
        consecutive_low = raw_consecutive_low
        consecutive_quiet = raw_consecutive_quiet
    if last_scale_up_index is not None and (
        (
            raw_consecutive_low >= CONSECUTIVE_WINDOWS_SCALE_DOWN
            and consecutive_low < CONSECUTIVE_WINDOWS_SCALE_DOWN
        )
        or (
            raw_consecutive_quiet >= CONSECUTIVE_WINDOWS_SCALE_DOWN
            and consecutive_quiet < CONSECUTIVE_WINDOWS_SCALE_DOWN
        )
    ):
        analysis["low_util_cooling_after_scale_up"] = {
            "windows_since_scale_up": consecutive_low,
            "raw_windows": raw_consecutive_low,
            "required_windows": CONSECUTIVE_WINDOWS_SCALE_DOWN,
            "replicas": telemetry[last_scale_up_index].replicas,
        }
    return (
        ttft_violations,
        itl_violations,
        gpu_utils,
        quiet_flags,
        consecutive_low,
        consecutive_quiet,
        last_scale_up_index,
    )


def _summarize_oom(
    telemetry: list[TelemetryRecord],
    windows: list[int],
    total_oom: int,
    analysis: dict,
) -> tuple[int, str, int]:
    """Summarize recent OOM events and disclose historical-only OOMs."""
    current_window = windows[-1]
    recent_oom = [
        (record.oom_count, window)
        for record, window in zip(telemetry, windows, strict=True)
        if record.oom_count > 0 and current_window - window < RECENT_OOM_WINDOWS
    ]
    oom_recent = sum(count for count, _ in recent_oom)
    # The number of windows actually covered by the data may be less than
    # RECENT_OOM_WINDOWS (collection just started / gaps in the middle); in that
    # case don't claim "the last 5 windows" -- only declare the windows truly
    # observed consecutively: records before the gap are not "recent windows".
    covered_windows = min(RECENT_OOM_WINDOWS, _trailing_window_span(windows))
    # But the N in "OOM within the last N windows" must cover the windows of the
    # OOMs actually counted: e.g. an OOM in window 16 and window 20 clean with
    # windows 17-19 missing -- the consecutively observed tail is only 1 window;
    # going with it would write "1 event in the last 1 window", yet the last
    # window is actually clean. Extend up to current - earliest + 1 (capped at 5)
    # based on the earliest counted OOM window.
    if recent_oom:
        earliest_recent_oom_window = min(window for _, window in recent_oom)
        covered_windows = min(
            RECENT_OOM_WINDOWS,
            max(covered_windows, current_window - earliest_recent_oom_window + 1),
        )
    oom_recent_phrase = (
        f"{oom_recent} event{'s' if oom_recent != 1 else ''} in the last "
        f"{covered_windows} window{'s' if covered_windows != 1 else ''}"
    )
    if total_oom > 0 and oom_recent == 0:
        windows_since_last_oom = analysis.get("errors", {}).get(
            "windows_since_last_oom"
        )
        analysis["oom_historical"] = {
            "total_events": total_oom,
            "windows_since_last_oom": windows_since_last_oom,
            "recent_window_count": covered_windows,
        }
    return oom_recent, oom_recent_phrase, covered_windows


def _record_traffic_and_error_disclosures(
    plan: DeploymentPlan,
    telemetry: list[TelemetryRecord],
    windows: list[int],
    analysis: dict,
) -> None:
    """Disclose load beyond the plan and recent error-rate degradation."""
    # Observed traffic vs planning assumptions: the plan's capacity/latency/
    # replica counts were computed from traffic.jsonl's rate. If telemetry's
    # request rate far exceeds the planned peak, this SLO violation means "the
    # plan's inputs are stale", not "this config is just a few replicas short" --
    # handling it as the latter yields a scale-up conclusion based on a wrong
    # premise, so it must be explicitly exposed.
    planned_peak_rps = plan.planned_peak_rps
    observed_peak_rps = max((r.request_rate for r in telemetry), default=0.0)
    if planned_peak_rps and _above_ratio_threshold(
        observed_peak_rps, LOAD_BEYOND_PLAN_FACTOR * planned_peak_rps
    ):
        analysis["load_beyond_plan"] = {
            "observed_peak_rps": observed_peak_rps,
            "planned_peak_rps": planned_peak_rps,
            "planned_avg_rps": plan.planned_avg_rps,
            "ratio": observed_peak_rps / planned_peak_rps,
        }

    # Error rates share KV's "the mean averages away the present" problem: the
    # health criterion rightly looks at the all-time mean (one blip shouldn't
    # keep an alarm hanging forever), but when the latest window has 60% of
    # requests failing, 19 clean windows press the mean to 3% -- the artifact
    # only prints "error rate: 0.0300" and claims "the deployment is within
    # acceptable range", averaging an ongoing failure into health with history.
    # Here we only add disclosure, no config action (high error rates usually
    # come from the application layer/upstream; blindly changing the deployment
    # worsens the incident).
    error_rates = [r.error_rate for r in telemetry]
    avg_error_rate = sum(error_rates) / len(error_rates)
    if (
        _above_error_threshold(error_rates[-1])
        and not _above_error_threshold(avg_error_rate)
    ):
        analysis["error_rate_rising"] = {
            "latest_error_rate": error_rates[-1],
            "avg_error_rate": avg_error_rate,
            "threshold": ERROR_RATE_HEALTH_THRESHOLD,
            "windows": len(error_rates),
            "windows_above": _trailing_streak(
                windows, error_rates, _above_error_threshold
            ),
        }


def build_context(
    plan: DeploymentPlan,
    telemetry: list[TelemetryRecord],
    analysis: dict,
    constraints,
    safeguard: SafeguardEngine | None,
    window_seconds: int,
    cost_mode: str,
    headroom_threshold: float | None,
    forecast_period_windows: int | None,
    forecast_horizon_windows: int | None,
    scale_down_damping_factor: float | None,
    forecast_damping_factor: float | None,
) -> DecisionContext:
    """Resolve parameters, compute every trigger signal and record disclosures."""
    (
        telemetry,
        safeguard,
        ttft_slo,
        itl_slo,
        resolved_headroom,
        resolved_period,
        resolved_scale_down_damping,
        resolved_forecast_damping,
    ) = _resolve_configuration(
        window_seconds=window_seconds,
        telemetry=telemetry,
        safeguard=safeguard,
        constraints=constraints,
        cost_mode=cost_mode,
        headroom_threshold=headroom_threshold,
        forecast_period_windows=forecast_period_windows,
        forecast_horizon_windows=forecast_horizon_windows,
        scale_down_damping_factor=scale_down_damping_factor,
        forecast_damping_factor=forecast_damping_factor,
    )
    windows = [window_index(r.timestamp, window_seconds) for r in telemetry]
    (
        ttft_violations,
        itl_violations,
        gpu_utils,
        _quiet_flags,
        consecutive_low,
        consecutive_quiet,
        last_scale_up_index,
    ) = _compute_streaks(
        telemetry, windows, analysis, ttft_slo, itl_slo, window_seconds
    )
    kv_utils = [r.kv_cache_utilization for r in telemetry]
    avg_kv = sum(kv_utils) / len(kv_utils)
    current_kv = kv_utils[-1]
    total_oom = sum(r.oom_count for r in telemetry)
    oom_recent, oom_recent_phrase, covered_windows = _summarize_oom(
        telemetry, windows, total_oom, analysis
    )
    queue_trend = analysis.get("queue_depth", {}).get("trend", "stable")
    _record_traffic_and_error_disclosures(plan, telemetry, windows, analysis)
    return DecisionContext(
        plan=plan,
        telemetry=telemetry,
        analysis=analysis,
        constraints=constraints,
        safeguard=safeguard,
        window_seconds=window_seconds,
        ttft_slo=ttft_slo,
        itl_slo=itl_slo,
        headroom_threshold=resolved_headroom,
        forecast_period_windows=resolved_period,
        forecast_horizon_windows=forecast_horizon_windows,
        scale_down_damping_factor=resolved_scale_down_damping,
        forecast_damping_factor=resolved_forecast_damping,
        windows=windows,
        ttft_violations=ttft_violations,
        itl_violations=itl_violations,
        kv_utils=kv_utils,
        avg_kv=avg_kv,
        current_kv=current_kv,
        gpu_utils=gpu_utils,
        consecutive_low=consecutive_low,
        consecutive_quiet=consecutive_quiet,
        last_scale_up_index=last_scale_up_index,
        total_oom=total_oom,
        oom_recent=oom_recent,
        oom_recent_phrase=oom_recent_phrase,
        covered_windows=covered_windows,
        queue_trend=queue_trend,
    )
