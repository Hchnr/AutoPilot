"""Decision engine - generates adjustment actions from telemetry analysis."""

import logging
import math
from collections.abc import Callable

from autopilot.analyzer.capacity import (
    CapacityObservation,
    estimate_per_replica_capacity,
    target_replicas_for_rate,
)
from autopilot.analyzer.seasonality import forecast_next_rps_from_rates
from autopilot.estimator.memory import KV_DTYPE_BYTES
from autopilot.formatting import format_percent as _format_percent
from autopilot.models import DeploymentPlan, ReconcileAction
from autopilot.models.slo import (
    DEFAULT_P95_ITL_MS,
    DEFAULT_P95_TTFT_MS,
    SloConstraints,
)
from autopilot.models.telemetry import TelemetryRecord
from autopilot.planner.candidate_generator import (
    MIN_MAX_NUM_SEQS,
    combined_quality_retention,
    quality_retention_meets,
)
from autopilot.reconciler.safeguards import SafeguardEngine
from autopilot.reconciler.state import WINDOW_SECONDS, window_index

logger = logging.getLogger(__name__)

# Per-element byte size of fp8 KV; switching only saves memory when the
# existing KV dtype uses more bytes
_FP8_KV_BYTES = KV_DTYPE_BYTES["fp8"]


# Number of consecutive confirmation windows
CONSECUTIVE_WINDOWS_SCALE_UP = 3
CONSECUTIVE_WINDOWS_SCALE_DOWN = 5

# "Still relevant" window count for OOM: OOM is a transient event; summing over
# the whole run would let a single OOM from over a dozen windows ago -- long
# since recovered -- permanently trigger a high-risk pool change (requires
# restart), and the report would not say when it happened. Beyond this many
# windows, no longer act on it, but it must be explicitly disclosed (see
# oom_historical).
RECENT_OOM_WINDOWS = 5

# Thresholds
KV_CACHE_HIGH_THRESHOLD = 0.90
KV_CACHE_CRITICAL_THRESHOLD = 0.95
GPU_UTIL_LOW_THRESHOLD = 0.25
# Below this utilization with an empty queue for the scale-down confirmation
# window, capacity is idle enough to reclaim even without crossing the stricter
# 25% low-utilization threshold (e.g. an early over-scale on a burst trace).
GPU_UTIL_QUIET_THRESHOLD = 0.40
GPU_UTIL_HIGH_THRESHOLD = 0.90

# Error-rate health threshold: an average error rate above this is considered
# abnormal even when latency/SLO metrics look fine.
# Only used for "not misreporting abnormal as healthy"; it does not produce
# config actions on its own -- high error rates usually stem from
# application-layer/upstream failures, and blindly changing the deployment
# config (scale up / lower concurrency) may worsen the incident, so manual
# investigation is left to the operator.
ERROR_RATE_HEALTH_THRESHOLD = 0.05

# How many times above the planned peak the observed rate must be to declare
# "load is beyond this plan's applicable range". The plan's capacity, latency
# and replica counts were all computed from the planned trace's rate; within
# 2x it is still the same order of magnitude (latency signals can keep driving
# scaling), beyond that the plan's inputs are stale.
LOAD_BEYOND_PLAN_FACTOR = 2.0

# Predictive scale-up trigger: when TTFT enters the 80%-100% SLO budget band
# and the queue keeps growing, recommend scaling up early (confidence 0.65,
# lower than any reactive branch), moving the action ahead of the violation.
PREDICTIVE_SCALE_UP_TRIGGER_RATIO = 0.8

# Severe-overload fast path: when a single window breaches TTFT by at least
# this much AND the GPU is saturated, waiting for the full 3-window
# confirmation (plus a long cold start) leaves the service in overload for
# another 30s+ with no additional evidence that the stress is transient.
# Requiring both latency severity and GPU saturation keeps this from firing on
# a one-off latency outlier (an isolated spike does not pin the GPU). Queue
# growth is deliberately NOT required: a fast ramp can push p95 TTFT past the
# SLO while the exported queue depth is still 0 (observed on the local-m4
# trace), and waiting a window for the backlog metric delayed scale-up until
# the next severe window. Confidence is deliberately lower than the confirmed
# path.
SEVERE_TTFT_FAST_PATH_RATIO = 1.25
FAST_PATH_SCALE_UP_CONFIDENCE = 0.80
# HPA-style headroom protection: a slow ramp can sit at 70-85% GPU with p95
# TTFT still under SLO for many windows before the 80% latency band is hit.
# A 3-window average above this threshold adds one replica at moderate
# confidence, bounded by GPU pool headroom (no pool change from this signal).
# Averaging (rather than requiring every window high) avoids a single noisy
# dip postponing the first scale-up; chaining beyond the first replica still
# requires the latest window itself high to avoid stale-average over-scaling.
# The cap/cooldown still bounds overreaction.
GPU_UTIL_HEADROOM_THRESHOLD = 0.70
# Cost-saver profile: trade a little latency headroom for lower steady-state
# capacity by waiting for a slightly higher sustained GPU utilization before
# pre-scaling. Deliberately mild: raising it to 80% regressed burst latency
# back to reference-arm levels in 5-seed benchmarks.
GPU_UTIL_COST_SAVER_HEADROOM_THRESHOLD = 0.75
HEADROOM_SCALE_UP_CONFIDENCE = 0.60
HEADROOM_WINDOWS = 3
COST_MODES = frozenset({"balanced", "cost_saver"})
HEADROOM_THRESHOLD_MIN = 0.65
HEADROOM_THRESHOLD_MAX = 0.85

# Proportional scaling bounds: one cycle can grow capacity to match the observed
# pressure ratio (e.g. TTFT p95 / SLO), capped so a single pathological reading
# cannot ask for an unbounded jump. Never shrinks below +1 on scale-up.
MAX_PROPORTIONAL_SCALE_FACTOR = 4.0

# Feed-forward sizing (opt-in): combine a seasonal forecast with a per-replica
# capacity estimate to propose a target replica count ahead of latency
# violations. Disabled unless forecast_period_windows is explicitly provided.
FORECAST_SIZING_CONFIDENCE = 0.60
FORECAST_SAFETY_FACTOR = 1.2
FORECAST_HEADROOM_FRACTION = 0.10
# Anti-flapping guards for feed-forward sizing: a forecast may only propose a
# scale-up when the next window is actually rising above the latest observed
# rate and is not a deep trough relative to the seasonal baseline. Without
# these, a low-load phase whose capacity estimate is also low keeps asking for
# extra replicas, which the low-utilization branch then immediately removes.
FORECAST_MIN_RISE_RATIO = 1.10
FORECAST_MIN_BASELINE_RATIO = 0.50
# Asymmetric damping: safety-driven reactive scale-ups are never damped, while
# cost-saving scale-downs and low-confidence forecast moves are limited to a
# fraction of the requested gap per action (at least one replica). This gives
# the controller an observation window between steps without delaying SLO
# recovery.
SCALE_DOWN_DAMPING_FACTOR = 0.5
FORECAST_DAMPING_FACTOR = 0.5


def _above_ratio_threshold(value: float, threshold: float) -> bool:
    """Whether the ratio is **clearly** above the threshold (floating-point
    error at the threshold counts as equal).

    A multi-window mean computed via ``sum(vals) / len(vals)`` can exceed the
    threshold by one float error (e.g. all windows at 90.00000000000001% put
    the mean inside the threshold's floating-point tolerance band), while the
    report only prints integer percentages. If the threshold comparison used a
    strict ``>``, such "looks exactly equal to the threshold" inputs would be
    judged over the line: KV at 90% would falsely trigger an fp8 switch, and at
    50% would be misjudged that halving TP would overflow. Worse, summation
    precision varies with the Python version (since 3.12 ``sum`` uses
    compensated summation for floats, 3.11 uses naive accumulation), so the
    same telemetry could yield different actions on the two CI versions.
    Therefore all ratio threshold comparisons go through here; within
    tolerance counts as equal to the threshold.
    """
    if math.isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-15):
        return False
    return value > threshold


def _below_ratio_threshold(value: float, threshold: float) -> bool:
    """Whether the ratio is **clearly** below the threshold (floating-point
    error at the threshold counts as equal).

    Symmetric with ``_above_ratio_threshold``: with a strict ``<``, the low GPU
    utilization criterion would classify a sample like 0.24999999999999997
    (report prints 25%) that falls inside the threshold's floating-point error
    band as "below 25%", contradicting the reported percentage and possibly
    falsely triggering a scale-down.
    """
    if math.isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-15):
        return False
    return value < threshold


def _exceeds_latency_slo(value: float, limit: float) -> bool:
    """Whether the observed latency clearly exceeds the SLO limit (floating-point
    error at the limit counts as compliant).

    Uses the same tolerance convention as the planner's ``scorer._within_limit``:
    P95 values derived from upstream percentiles/aggregation can carry
    floating-point noise (e.g. 800.0000000000001); printed at two decimals the
    report still says "800ms vs the 800ms limit"; a strict ``>`` would judge a
    window mathematically exactly at budget as violating, and after 3
    consecutive windows trigger scale-up/lower batch. Both latency signals must
    share the same criterion.
    """
    if value <= limit:
        return False
    return not math.isclose(value, limit, rel_tol=1e-12, abs_tol=1e-9)


def _above_error_threshold(rate: float) -> bool:
    """Whether the error rate is **clearly** above the health threshold (equality
    within floating-point error counts as not exceeded).

    ``error_rate_elevated`` (mean-based) and ``error_rate_rising`` (latest
    window-based) must share the same criterion: if one uses ``isclose``
    tolerance for the mean's summation error while the other uses strict
    ``<=``, a cycle whose mean falls exactly inside the threshold's
    floating-point error band (observed error rates 0.08/0.0/0.07, mean
    0.05000000000000001, latest window 7%) would be judged failing on both
    sides -- the mean doesn't count as elevated, yet it also doesn't satisfy
    "mean not over the line", silently dismissing the latest window's failure
    as "within acceptable range".
    """
    return _above_ratio_threshold(rate, ERROR_RATE_HEALTH_THRESHOLD)


def _predictive_scale_up_allowed(
    plan: DeploymentPlan, constraints: SloConstraints | None
) -> bool:
    """Spare-GPU check for predictive scale-up: whether total GPUs after adding
    1 replica still fit within the pool capacity/budget.

    Unlike the reactive ``_append_scale_up``, the predictive branch does
    **not** fall back to change_tp / change_gpu_pool (high-risk reconfiguration
    should not be triggered by a low-confidence predictive signal); when the
    pool has no spare GPUs, only disclose -- no action.
    """
    gpus_per_replica = max(plan.tensor_parallel * plan.pipeline_parallel, 1)
    next_total = (plan.replicas + 1) * gpus_per_replica
    if constraints is not None and constraints.maximum_gpu_count is not None:
        if next_total > constraints.maximum_gpu_count:
            return False
    if plan.gpu_pool_capacity is not None:
        if next_total > plan.gpu_pool_capacity:
            return False
    return True


def _proportional_scale_up_target(
    plan: DeploymentPlan,
    pressure_ratio: float,
) -> int:
    """HPA-style proportional target: ceil(replicas * pressure), bounded.

    ``pressure_ratio`` is the observed latency over the SLO target for the
    triggering metric. A ratio below 1 (predictive band) still guarantees at
    least one additional replica. Growth per cycle is capped at
    ``MAX_PROPORTIONAL_SCALE_FACTOR`` to avoid unbounded jumps.
    """
    multiplier = min(MAX_PROPORTIONAL_SCALE_FACTOR, max(1.0, pressure_ratio))
    target = math.ceil(plan.replicas * multiplier)
    return max(plan.replicas + 1, target)


def _queue_backlog_ratio(telemetry: list[TelemetryRecord]) -> float:
    """Queue backlog growth over the recent 3-window baseline, at least 1.0.

    Latency ratio alone underestimates the required capacity during a burst
    because p95 TTFT reflects both queueing delay and service time; a queue
    that has multiplied several times over its baseline is direct evidence of
    overload (the signal KEDA's queue scaler uses). Baseline is clamped to at
    least 1 so a 0->1 queue does not create an unbounded multiplier.
    """
    if len(telemetry) < 2:
        return 1.0
    latest = max(0.0, float(telemetry[-1].queue_depth))
    if latest <= 0:
        return 1.0
    prior = telemetry[max(0, len(telemetry) - 4) : -1]
    baseline = max(
        1.0,
        sum(max(0.0, float(r.queue_depth)) for r in prior) / len(prior),
    )
    return max(1.0, latest / baseline)


def _recent_jump(values: list[float], *, ratio: float) -> bool:
    """Whether the latest window is clearly above the recent 3-window baseline."""
    if len(values) < 2:
        return False
    prior = values[max(0, len(values) - 4) : -1]
    baseline = sum(prior) / len(prior)
    latest = values[-1]
    if baseline <= 0:
        return latest > 0
    return latest >= baseline * ratio


def is_error_rate_elevated(analysis: dict) -> bool:
    """Whether the average error rate in the analysis summary is high enough that
    the deployment should not be claimed "healthy".

    After floating-point summation/division the mean can differ from the
    threshold by ~1e-17 (e.g. 3 windows of exactly 0.05 averaging to
    0.05000000000000001); with a strict > comparison, an error rate exactly at
    the threshold would falsely trigger "Elevated error rate (5.0%)" -- the
    report's percentage equals the threshold, self-contradictory. Hence
    equality (within floating-point error) counts as not exceeded.
    """
    return _above_error_threshold(
        float(analysis.get("errors", {}).get("avg_error_rate", 0.0))
    )


def has_active_memory_pressure(analysis: dict) -> bool:
    """Whether there is still memory pressure this cycle (recent OOM, high
    constrained KV, or the latest window over the line).

    Only look at recent OOMs: the cumulative ``total_oom`` includes historical
    OOMs long since recovered (the decision side already flags
    ``oom_historical`` and explicitly says "no OOM in the last 5 windows, not
    acting on it this time"). If this still used ``total_oom > 0``, the same
    report would say "no recent OOM" on one hand and, in the low-utilization
    note, "this cycle has memory pressure (OOM or KV near limit)" on the other.
    The report and CLI must share this criterion to avoid diverging in two
    places.

    The latest window just crossing the KV high watermark (``kv_high_rising``)
    also counts as memory pressure: the report will then advise "watch
    subsequent windows, lower max_num_seqs or move to a larger-memory pool if
    needed"; if the low-utilization note still suggests "move to a smaller,
    cheaper pool", the same screen shows opposite pool-change advice.
    """
    recent_oom = bool(analysis.get("errors", {}).get("total_oom", 0)) and not (
        analysis.get("oom_historical")
    )
    kv_utilization = analysis.get("kv_cache_utilization") or {}
    kv_values = kv_utilization.get("values") or []
    kv_avg = float(kv_utilization.get("avg", 0))
    kv_latest = float(kv_values[-1]) if kv_values else 0.0
    kv_elevated = _above_ratio_threshold(
        kv_avg, KV_CACHE_HIGH_THRESHOLD
    ) or _above_ratio_threshold(kv_latest, KV_CACHE_HIGH_THRESHOLD)
    return bool(
        kv_elevated
        or analysis.get("kv_high_unactionable")
        or analysis.get("kv_dtype_quality_blocked")
        or analysis.get("kv_high_rising")
        or recent_oom
    )



def resolve_headroom_threshold(
    cost_mode: str = "balanced",
    headroom_threshold: float | None = None,
) -> float:
    """Validate cost controls and return the effective GPU headroom threshold."""
    if cost_mode not in COST_MODES:
        raise ValueError(
            f"unknown cost_mode {cost_mode!r}; expected one of {sorted(COST_MODES)}"
        )
    if headroom_threshold is None:
        return (
            GPU_UTIL_COST_SAVER_HEADROOM_THRESHOLD
            if cost_mode == "cost_saver"
            else GPU_UTIL_HEADROOM_THRESHOLD
        )
    if not math.isfinite(headroom_threshold) or not (
        HEADROOM_THRESHOLD_MIN <= headroom_threshold <= HEADROOM_THRESHOLD_MAX
    ):
        raise ValueError(
            "headroom_threshold must be between "
            f"{HEADROOM_THRESHOLD_MIN} and {HEADROOM_THRESHOLD_MAX}, "
            f"got {headroom_threshold!r}"
        )
    return headroom_threshold


def resolve_forecast_period_windows(
    forecast_period_windows: int | None,
) -> int | None:
    """Validate the opt-in seasonal feed-forward period (in windows)."""
    if forecast_period_windows is None:
        return None
    if isinstance(forecast_period_windows, bool) or forecast_period_windows < 2:
        raise ValueError(
            "forecast_period_windows must be an integer >= 2, "
            f"got {forecast_period_windows!r}"
        )
    return forecast_period_windows


def resolve_forecast_horizon_windows(horizon: int | None) -> int | None:
    """Validate the opt-in forecast lookahead in control windows."""
    if horizon is None:
        return None
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError(
            f"forecast_horizon_windows must be an integer >= 1, got {horizon!r}"
        )
    return horizon


def resolve_damping_factor(
    factor: float | None, *, name: str, default: float
) -> float:
    """Validate a damping factor in [0, 1]; None keeps the default."""
    if factor is None:
        return default
    if (
        isinstance(factor, bool)
        or not isinstance(factor, (int, float))
        or not math.isfinite(factor)
        or not 0.0 <= factor <= 1.0
    ):
        raise ValueError(f"{name} must be a number in [0, 1], got {factor!r}")
    return float(factor)


def decide_actions(
    plan: DeploymentPlan,
    telemetry: list[TelemetryRecord],
    analysis: dict,
    constraints: SloConstraints | None = None,
    safeguard: SafeguardEngine | None = None,
    window_seconds: int = WINDOW_SECONDS,
    cost_mode: str = "balanced",
    headroom_threshold: float | None = None,
    forecast_period_windows: int | None = None,
    forecast_horizon_windows: int | None = None,
    scale_down_damping_factor: float | None = None,
    forecast_damping_factor: float | None = None,
) -> list[ReconcileAction]:
    """Decide actions from the telemetry analysis results.

    Decision logic:
    1. Collect all trigger signals
    2. Sort by explicit priority (OOM > KV critical > SLO violation > KV high > GPU low utilization)
    3. Take the highest-priority action that passes the guards

    Only one action is emitted per cycle.

    Args:
        constraints: SLO constraints used to derive TTFT/ITL thresholds; built-in
            conservative defaults are used when absent.
        safeguard: Anti-flapping guard; a new one is created when absent (no
            cross-cycle state).

    When risk signals exist but no automatable means is available (KV dtype
    already at lowest footprint, replica count already 1), the
    ``kv_high_unactionable`` / ``low_util_unactionable`` flags are written into
    ``analysis`` so the output layer can report honestly instead of falsely
    claiming deployment health.
    """
    if not telemetry or analysis.get("status") == "no_data":
        return []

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

    # --- Compute each signal ---
    # "Consecutive windows" must be temporally adjacent windows: if telemetry is
    # missing windows in the middle (collection outage / dropped export lines),
    # treating list-adjacent records as consecutive windows overestimates the
    # evidence duration (e.g. 2 records 3 hours apart plus 1 record counted as
    # "15 minutes of sustained violation").
    windows = [window_index(r.timestamp, window_seconds) for r in telemetry]
    ttft_violations = _trailing_streak(
        windows,
        [r.p95_ttft_ms for r in telemetry],
        lambda v: _exceeds_latency_slo(v, ttft_slo),
    )
    itl_violations = _trailing_streak(
        windows,
        [r.p95_itl_ms for r in telemetry],
        lambda v: _exceeds_latency_slo(v, itl_slo),
    )
    kv_utils = [r.kv_cache_utilization for r in telemetry]
    avg_kv = sum(kv_utils) / len(kv_utils)
    # The critical criterion looks at "the latest window" rather than the
    # all-time mean: when KV climbs from 55% to 98%, the mean is only 62% -- the
    # mean-based view averages away exactly the present state that most needs
    # action, producing no action, while the report's max prints 98% on the same
    # screen; readers would only conclude the system missed an impending OOM
    # window. The preventive "sustained high -> switch to fp8" still uses the
    # mean, because that one cares about long-term occupancy, not this instant.
    headroom_threshold = resolve_headroom_threshold(cost_mode, headroom_threshold)
    forecast_period_windows = resolve_forecast_period_windows(forecast_period_windows)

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
    raw_consecutive_quiet = _trailing_streak(
        windows, quiet_flags, lambda v: v > 0.0
    )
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
    total_oom = sum(r.oom_count for r in telemetry)
    # OOM is a transient event: only OOMs within the recent windows justify
    # changing config now. Cumulative totals would let a single OOM from over a
    # dozen windows ago -- steady ever after -- permanently trigger a pool-change
    # suggestion (risk=high, requires restart), while the report only writes
    # "OOM events: 2" without saying which window, leaving readers unable to
    # judge whether to execute it. "The last N windows" must be counted by
    # window index, not by "the last N rows": telemetry allows missing windows
    # (collection outage / dropped export lines); counting rows erases the gaps
    # -- observed: after one OOM, 46 windows missing followed by 2 clean windows
    # was still judged "2 events in the last 5 windows", triggering a restart-
    # requiring pool change; the reverse (gaps before the OOM) would also count
    # the gap into "recent windows".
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
            # "No OOM in the last N windows" can only declare the number of
            # windows actually covered by observation: same convention as
            # oom_recent_phrase above. With gaps, the windows inside the gap are
            # unknown and the window count since the last OOM must not stand in
            # for "windows actually checked" -- observed: 14:00/14:05/14:10
            # (OOM=2)/18:00/18:05 would be written as "no OOM in the last 5
            # windows", though only 2 windows were observed after the gap.
            "recent_window_count": covered_windows,
        }
    # Queue depth trend: sustained growth corroborates congestion and boosts
    # scale-up confidence
    queue_trend = analysis.get("queue_depth", {}).get("trend", "stable")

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

    # --- Generate candidate actions by priority (documented priority order) ---
    candidates: list[ReconcileAction] = []
    origins: list[str] = []
    # The low-utilization scale-down candidate and its capacity-projection
    # disclosure: only when this candidate is actually selected can the report
    # say "the scale-down above would breach the headroom floor"; if a
    # higher-priority scale-up is selected, a scale-down candidate may still be
    # generated in the same cycle, and writing it into the report would produce
    # "recommend scaling 2->3" alongside "scaling down 2->1 is dangerous".
    scale_down_candidate: ReconcileAction | None = None
    scale_down_shortfall: dict | None = None

    def _tag(origin: str) -> None:
        """Attribute candidates newly appended since the last tag to ``origin``."""
        origins.extend([origin] * (len(candidates) - len(origins)))

    logger.debug(
        "signals: oom=%d kv=%.2f ttft_viol=%d itl_viol=%d gpu_low=%d",
        total_oom,
        avg_kv,
        ttft_violations,
        itl_violations,
        consecutive_low,
    )

    # 1. OOM (safety-critical, highest priority) -- but only OOMs within recent
    #    windows count: cumulative totals would let a single OOM from 17 windows
    #    ago -- steady ever after -- keep triggering a pool change (requires
    #    restart).
    if oom_recent > 0:
        # The floor must match the planner's (MIN_MAX_NUM_SEQS): the planner
        # never produces a smaller max_num_seqs; if this dropped to 9, the next
        # plan would bounce back to >=16, oscillating OOM->9->16->OOM; already
        # at the floor, it should likewise escalate to lowering KV precision /
        # changing pool instead of pushing concurrency further down.
        reduced = max(int(plan.max_num_seqs * 0.6), MIN_MAX_NUM_SEQS)
        # Only emit an action when max_num_seqs can actually be lowered;
        # otherwise it would produce a no-op or even an action that raises
        # concurrency, worsening the OOM
        if reduced < plan.max_num_seqs:
            candidates.append(
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value=plan.max_num_seqs,
                    to_value=reduced,
                    reason=(
                        f"OOM detected ({oom_recent_phrase}), "
                        "aggressively reducing max_num_seqs"
                    ),
                    confidence=0.95,
                )
            )
        else:
            # Concurrency already at the floor: cannot lower it, and silently
            # doing nothing is not an option either -- otherwise the report
            # would misreport "OOM happening now" as "deployment healthy". Try
            # cheaper memory-relief means in turn, escalating to a high-risk
            # pool-change suggestion (manual confirmation) when none is viable.
            candidates.append(
                _memory_relief_action(
                    plan,
                    reason=f"OOM detected ({oom_recent_phrase})",
                    constraints=constraints,
                )
            )

    _tag("oom")

    # 2. KV cache critical (OOM prevention)
    current_kv = kv_utils[-1]
    critical_reason = (
        "KV cache utilization critical ("
        f"{_format_percent(current_kv, reference=KV_CACHE_CRITICAL_THRESHOLD)} "
        "in the latest window)"
    )
    if _above_ratio_threshold(current_kv, KV_CACHE_CRITICAL_THRESHOLD):
        reduced = max(int(plan.max_num_seqs * 0.75), MIN_MAX_NUM_SEQS)
        # Only emit an action when max_num_seqs can actually be lowered, to
        # avoid a no-op monopolizing the cooldown window; when concurrency
        # cannot be lowered, fall back to memory relief / pool change as above.
        if reduced < plan.max_num_seqs:
            candidates.append(
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value=plan.max_num_seqs,
                    to_value=reduced,
                    reason=f"{critical_reason}, reducing max_num_seqs to prevent OOM",
                    confidence=0.90,
                )
            )
        else:
            candidates.append(
                _memory_relief_action(plan, reason=critical_reason, constraints=constraints)
            )

    _tag("kv_critical")

    # 3. SLO violations (user-perceivable impact)
    queue_growing = queue_trend == "increasing"
    latest_ttft = telemetry[-1].p95_ttft_ms
    ttft_ratio = latest_ttft / ttft_slo if ttft_slo > 0 else 1.0
    severe_fast_path = (
        0 < ttft_violations < CONSECUTIVE_WINDOWS_SCALE_UP
        and _above_ratio_threshold(ttft_ratio, SEVERE_TTFT_FAST_PATH_RATIO)
        and _above_ratio_threshold(gpu_utils[-1], GPU_UTIL_HIGH_THRESHOLD)
    )
    if ttft_violations >= CONSECUTIVE_WINDOWS_SCALE_UP or severe_fast_path:
        # A continuously growing queue means the backlog comes from rising
        # arrival rate; scaling up relieves it more genuinely than lowering
        # concurrency
        if _can_adjust_batch(plan) and not queue_growing:
            candidates.append(
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value=plan.max_num_seqs,
                    to_value=max(plan.max_num_seqs - 32, MIN_MAX_NUM_SEQS),
                    reason=(
                        f"TTFT SLO violated for {ttft_violations} consecutive windows, "
                        "reducing concurrency to lower queuing delay"
                    ),
                    confidence=0.85,
                )
            )
        else:
            # On the severe fast path, latency ratio alone can understate the
            # needed capacity because p95 TTFT lags a surging backlog (KEDA's
            # queue scaler reacts to the backlog directly). Use queue growth
            # over its recent baseline as a second pressure signal, capped at
            # 2x so a single noisy queue sample cannot force the 4x ceiling.
            queue_ratio = (
                min(2.0, _queue_backlog_ratio(telemetry))
                if severe_fast_path and queue_growing
                else 1.0
            )
            pressure_ratio = max(ttft_ratio, queue_ratio)
            target_replicas = _proportional_scale_up_target(plan, pressure_ratio)
            pressure_note = (
                f"TTFT p95 {ttft_ratio:.1f}x SLO, queue {queue_ratio:.1f}x baseline"
                if pressure_ratio > ttft_ratio
                else f"TTFT p95 {ttft_ratio:.1f}x SLO"
            )
            step_note = (
                f" (proportional step: {pressure_note} -> "
                f"{target_replicas} replicas)"
                if target_replicas > plan.replicas + 1
                else ""
            )
            fast_path_note = (
                f" (fast-path: p95 {ttft_ratio:.2f}x SLO with saturated GPU; "
                "bypassing 3-window confirmation)"
                if severe_fast_path
                else ""
            )
            _append_scale_up(
                candidates,
                plan,
                constraints,
                reason=(
                    f"TTFT SLO violated for {ttft_violations} consecutive windows"
                    + fast_path_note
                    + (
                        " with growing queue depth, scaling up to handle load"
                        if queue_growing
                        else ", scaling up to handle load"
                    )
                    + step_note
                ),
                confidence=(
                    FAST_PATH_SCALE_UP_CONFIDENCE if severe_fast_path else 0.87
                ),
                kv_utilization=avg_kv,
                target_replicas=target_replicas,
            )
        _tag("ttft")
    elif itl_violations >= CONSECUTIVE_WINDOWS_SCALE_UP:
        # GPU near saturation -> compute bottleneck, scale up; otherwise the
        # per-replica batch is too large and slows per-token latency, so
        # lowering max_num_seqs is more direct (matches the documented trigger
        # matrix). The criterion only looks at **the windows violating ITL**:
        # using the all-time max would permanently count a long-past spike
        # (warmup burst before a scale-up, historical load test) as "compute
        # saturated right now", so the "lower batch" branch could never be
        # reached, and adding replicas would be used to treat a per-token
        # latency caused by intra-batch queuing -- observed: of 8 windows only
        # the 5th had GPU at 95%, the rest and all last 3 violating windows at
        # 45%; the all-time-max view yields scale_replicas (replicas 1->2,
        # doubling cost), while judging by violating windows should lower
        # max_num_seqs.
        gpu_saturated = _above_ratio_threshold(
            max(gpu_utils[-itl_violations:]), GPU_UTIL_HIGH_THRESHOLD
        )
        if not gpu_saturated and _can_adjust_batch(plan):
            candidates.append(
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value=plan.max_num_seqs,
                    to_value=max(plan.max_num_seqs - 32, MIN_MAX_NUM_SEQS),
                    reason=(
                        f"ITL SLO violated for {itl_violations} consecutive windows "
                        "at moderate GPU utilization, reducing batch to lower per-token latency"
                    ),
                    confidence=0.80,
                )
            )
        else:
            latest_itl = telemetry[-1].p95_itl_ms
            itl_ratio = latest_itl / itl_slo if itl_slo > 0 else 1.0
            target_replicas = _proportional_scale_up_target(plan, itl_ratio)
            step_note = (
                f" (proportional step: ITL p95 {itl_ratio:.1f}x SLO -> "
                f"{target_replicas} replicas)"
                if target_replicas > plan.replicas + 1
                else ""
            )
            _append_scale_up(
                candidates,
                plan,
                constraints,
                reason=f"ITL SLO violated for {itl_violations} consecutive windows"
                + step_note,
                confidence=0.82,
                kv_utilization=avg_kv,
                target_replicas=target_replicas,
            )
        _tag("itl")

    # No extra fallback tag is needed between 3 and 4: the TTFT/ITL branches
    # each _tag, and when neither fires there is no candidate to attribute.

    # 4. KV cache high (optimization, switch to FP8)
    # Only switch when the existing KV dtype's per-element footprint exceeds fp8's:
    # - auto follows the weight precision; with fp8 weights auto == fp8 (no-op)
    # - int8 and fp8 are both 1 byte (no-op)
    # - int4 is only 0.5 bytes; switching to fp8 doubles the footprint (harmful)
    current_kv_bytes = KV_DTYPE_BYTES.get(_effective_kv_dtype(plan), 2.0)
    if _above_ratio_threshold(avg_kv, KV_CACHE_HIGH_THRESHOLD):
        if current_kv_bytes > _FP8_KV_BYTES:
            # Quality-constraint consistency: plan-side candidate generation
            # filters fp8 KV candidates by minimum_quality_retention (combined
            # retention of weight precision x effective KV dtype); with a
            # user-declared 0.999 the planner never recommends fp8 plans. If
            # reconcile ignored the same constraint and switched dtype to fp8
            # when KV is high, it would accept on the user's behalf a quality
            # loss they explicitly rejected (weight loss under fp8/int8 weights
            # counts too -- not just the KV factor). Reuse the planner's
            # combined-retention check here; when blocked by the constraint,
            # disclose explicitly rather than skipping silently.
            fp8_retention = combined_quality_retention(plan.precision, "fp8")
            min_quality = (
                constraints.minimum_quality_retention
                if constraints is not None
                else None
            )
            if min_quality is not None and not quality_retention_meets(
                plan.precision, "fp8", min_quality
            ):
                analysis["kv_dtype_quality_blocked"] = {
                    "minimum_quality_retention": min_quality,
                    "fp8_quality_retention": fp8_retention,
                }
            else:
                candidates.append(
                    ReconcileAction(
                        action="change_kv_cache_dtype",
                        field="kv_cache_dtype",
                        from_value=plan.kv_cache_dtype,
                        to_value="fp8",
                        reason=f"KV cache utilization high ({_format_percent(avg_kv, reference=KV_CACHE_HIGH_THRESHOLD)}), switching to fp8 KV cache to save memory",
                        confidence=0.75,
                    )
                )
        else:
            # The effective KV dtype is already at the lowest footprint (see
            # check above); dtype cannot be lowered further this cycle. The
            # "no automated relief" conclusion must wait until the candidate
            # list is formed (see the unified flag below), because lowering the
            # batch / scaling up / changing pool are also relief means.
            pass

    _tag("kv_high")

    # Opt-in feed-forward sizing: combine a seasonal forecast of the next
    # window with a per-replica capacity estimate from stable windows. This is
    # deliberately conservative and off by default: it only proposes a scale-up
    # when the repeating profile is statistically significant, capacity is
    # known, latency is currently within SLO, the next window is actually rising
    # above the latest observation (anti-oscillation guard), and no earlier
    # branch already emitted a scale-up. It is evaluated before low-utilization
    # scale-down so the two branches cannot fight over the same replica.
    # Every attempt (including fallback/blocked/suppressed) is disclosed in
    # analysis["forecast_sizing"].
    forecast_rising = False
    forecast_direction_rising = False
    forecast_predicted_rps: float | None = None
    forecast_latest_rps: float | None = None
    if forecast_period_windows is not None:
        resolved_horizon = resolve_forecast_horizon_windows(
            forecast_horizon_windows
        )
        if resolved_horizon is not None:
            horizon_source = "explicit"
            inferred_horizon: int | None = resolved_horizon
        elif plan.startup_delay_seconds is not None and window_seconds > 0:
            # Cold-start-aware lookahead: cover the observed startup delay;
            # when it spans multiple windows add one action-window alignment
            # buffer so the pre-scale is ready before the ramp, not mid-ramp.
            # Clamped to the seasonal period below.
            horizon_source = "startup_delay"
            cold_start_windows = math.ceil(
                plan.startup_delay_seconds / float(window_seconds)
            )
            inferred_horizon = (
                cold_start_windows + 1 if cold_start_windows > 1 else 1
            )
        else:
            horizon_source = "default"
            inferred_horizon = None
        horizon_windows = (
            1
            if inferred_horizon is None
            else min(max(1, inferred_horizon), forecast_period_windows)
        )
        rates = [r.request_rate for r in telemetry]
        forecasts = [
            forecast_next_rps_from_rates(
                rates,
                period_windows=forecast_period_windows,
                window_seconds=float(window_seconds),
                horizon_windows=lookahead,
            )
            for lookahead in range(1, horizon_windows + 1)
        ]
        # Size for the peak expected during the cold-start window, not only
        # the load at the exact horizon slot, so one pre-scale reaches the
        # right replica count instead of stepping up reactively mid-ramp.
        forecast = max(forecasts, key=lambda candidate: candidate.predicted_rps)
        observed_replica_windows = sum(
            1 for r in telemetry if r.replicas is not None
        )
        capacity = estimate_per_replica_capacity(
            [
                CapacityObservation(
                    replicas=(
                        r.replicas if r.replicas is not None else plan.replicas
                    ),
                    request_rate=r.request_rate,
                    p95_ttft_ms=r.p95_ttft_ms,
                    queue_depth=r.queue_depth,
                    gpu_utilization=(
                        r.gpu_utilization if r.gpu_utilization > 0 else None
                    ),
                )
                for r in telemetry
            ],
            ttft_slo_ms=ttft_slo,
        )
        max_replicas = max(1, int(plan.replicas * MAX_PROPORTIONAL_SCALE_FACTOR))
        gpus_per_replica = max(plan.tensor_parallel * plan.pipeline_parallel, 1)
        if constraints is not None and constraints.maximum_gpu_count is not None:
            max_replicas = min(
                max_replicas,
                max(1, constraints.maximum_gpu_count // gpus_per_replica),
            )
        if plan.gpu_pool_capacity is not None:
            max_replicas = min(
                max_replicas, max(1, plan.gpu_pool_capacity // gpus_per_replica)
            )
        max_replicas = max(max_replicas, plan.replicas)
        desired = target_replicas_for_rate(
            forecast.predicted_rps,
            capacity,
            safety_factor=FORECAST_SAFETY_FACTOR,
            min_replicas=plan.replicas,
            headroom_fraction=FORECAST_HEADROOM_FRACTION,
        )
        latest_request_rate = telemetry[-1].request_rate
        forecast_direction_rising = (
            not forecast.used_fallback
            and forecast.predicted_rps > 0
            and forecast.predicted_rps
            >= latest_request_rate * FORECAST_MIN_RISE_RATIO
        )
        forecast_rising = (
            forecast_direction_rising
            and forecast.predicted_rps
            >= forecast.baseline_rps * FORECAST_MIN_BASELINE_RATIO
        )
        forecast_predicted_rps = round(forecast.predicted_rps, 3)
        forecast_latest_rps = round(latest_request_rate, 3)
        forecast_info: dict[str, object] = {
            "period_windows": forecast_period_windows,
            "horizon_windows": horizon_windows,
            "horizon_source": horizon_source,
            "has_seasonality": forecast.has_seasonality,
            "strength": round(forecast.strength, 4),
            "cycles_observed": forecast.cycles_observed,
            "predicted_rps": round(forecast.predicted_rps, 3),
            "baseline_rps": round(forecast.baseline_rps, 3),
            "latest_rps": round(latest_request_rate, 3),
            "rising": forecast_rising,
            "direction_rising": forecast_direction_rising,
            "used_fallback": forecast.used_fallback,
            "capacity_per_replica_rps": (
                round(capacity.per_replica_rps, 3)
                if capacity.per_replica_rps is not None
                else None
            ),
            "capacity_confidence": capacity.confidence,
            "desired_replicas": desired,
            "max_replicas": max_replicas,
            "assumed_replicas": plan.replicas,
            "replica_history_windows": observed_replica_windows,
            "telemetry_windows": len(telemetry),
            "capacity_used_utilization": capacity.used_utilization,
        }
        if (
            desired is not None
            and desired > plan.replicas
            and not forecast.used_fallback
            and not forecast_rising
        ):
            forecast_info["suppressed_reason"] = (
                "predicted load is not a meaningful rise over the latest "
                "window and seasonal baseline (anti-oscillation guard)"
            )
        if (
            desired is not None
            and desired > plan.replicas
            and not forecast.used_fallback
            and forecast_rising
        ):
            raw_target = min(desired, max_replicas)
            requested_step = raw_target - plan.replicas
            damped_step = max(
                1, math.ceil(requested_step * resolved_forecast_damping)
            )
            target = min(raw_target, plan.replicas + damped_step)
            forecast_info["target_replicas"] = target
            forecast_info["raw_target_replicas"] = raw_target
            forecast_info["damping_factor"] = resolved_forecast_damping
            if target <= plan.replicas:
                forecast_info["blocked_reason"] = (
                    "GPU pool/budget cap reached before forecast target"
                )
                analysis["forecast_scale_up_blocked"] = {
                    "trigger": "seasonal_forecast",
                    "predicted_rps": forecast.predicted_rps,
                    "capacity_per_replica_rps": capacity.per_replica_rps,
                    "desired_replicas": desired,
                    "max_replicas": max_replicas,
                }
            elif (
                not _exceeds_latency_slo(latest_ttft, ttft_slo)
                and itl_violations == 0
                and not analysis.get("load_beyond_plan")
                and not any(
                    candidate.action == "scale_replicas" for candidate in candidates
                )
            ):
                candidates.append(
                    ReconcileAction(
                        action="scale_replicas",
                        field="replicas",
                        from_value=plan.replicas,
                        to_value=target,
                        reason=(
                            "Forecast sizing: seasonal profile predicts "
                            f"{forecast.predicted_rps:.1f} rps "
                            f"{'within the forecast horizon' if horizon_windows > 1 else 'next window'} "
                            f"(baseline {forecast.baseline_rps:.1f}, strength "
                            f"{forecast.strength:.2f}, {forecast.cycles_observed} cycles) "
                            f"with {capacity.per_replica_rps:.1f} rps/replica "
                            f"capacity ({capacity.confidence} confidence); "
                            f"target {target} replica(s)"
                            + (
                                f" (damped from {raw_target})"
                                if target != raw_target
                                else ""
                            )
                        ),
                        confidence=FORECAST_SIZING_CONFIDENCE,
                    )
                )
        analysis["forecast_sizing"] = forecast_info

    _tag("forecast")

    # 5. GPU low utilization (cost saving, most conservative)
    reclaim_quiet = (
        consecutive_low < CONSECUTIVE_WINDOWS_SCALE_DOWN
        and consecutive_quiet >= CONSECUTIVE_WINDOWS_SCALE_DOWN
    )
    if consecutive_low >= CONSECUTIVE_WINDOWS_SCALE_DOWN or reclaim_quiet:
        # Scale-down floor: the SLO's minimum_replicas (default 1). Declaring
        # 0 enables scale-to-zero (KServe-style): the last replica may be
        # dropped entirely, with the cold start disclosed in the reason.
        minimum_replicas = (
            constraints.minimum_replicas
            if constraints is not None and constraints.minimum_replicas is not None
            else 1
        )
        # Scaling down compresses the same concurrency onto fewer replicas;
        # per-replica KV usage grows roughly by replicas/(replicas-1)
        # (2->1 is a doubling). Scaling down while KV is already high turns
        # "OOM imminent" into "OOM immediate" -- `_relieves_kv_pressure`
        # already states "scale-down raises per-GPU usage and does not count as
        # relief"; we cannot judge that and still scale down.
        # Observed: replicas 2, GPU 15% for 6 windows, KV 92% (dtype already
        # fp8) -- the report gave both scale_replicas 2->1 (risk=low) and
        # "KV 92%, manually evaluate scaling up or changing pool".
        latency_action = any(origin in ("ttft", "itl") for origin in origins)
        scaling_up = latency_action or any(
            action.action == "scale_replicas"
            and isinstance(action.from_value, int)
            and isinstance(action.to_value, int)
            and action.to_value > action.from_value
            for action in candidates
        )
        kv_has_headroom = not _above_ratio_threshold(
            kv_utils[-1], KV_CACHE_HIGH_THRESHOLD
        ) and not _above_ratio_threshold(avg_kv, KV_CACHE_HIGH_THRESHOLD)
        if (
            plan.replicas > minimum_replicas
            and kv_has_headroom
            and not scaling_up
            and not forecast_direction_rising
        ):
            latest_util = max(0.0, gpu_utils[-1])
            util_ratio = (
                latest_util / GPU_UTIL_LOW_THRESHOLD
                if GPU_UTIL_LOW_THRESHOLD > 0
                else 1.0
            )
            proportional_target = math.ceil(plan.replicas * util_ratio)
            raw_target_replicas = max(
                minimum_replicas,
                min(plan.replicas - 1, proportional_target),
            )
            requested_step = plan.replicas - raw_target_replicas
            damped_step = max(
                1, math.ceil(requested_step * resolved_scale_down_damping)
            )
            target_replicas = max(
                raw_target_replicas, plan.replicas - damped_step
            )
            if target_replicas != raw_target_replicas:
                analysis["scale_down_damped"] = {
                    "requested_target_replicas": raw_target_replicas,
                    "target_replicas": target_replicas,
                    "damping_factor": resolved_scale_down_damping,
                    "replicas": plan.replicas,
                }
            scale_to_zero = target_replicas == 0
            if reclaim_quiet:
                reason = (
                    f"GPU utilization below {_format_percent(GPU_UTIL_QUIET_THRESHOLD)} with "
                    f"empty queue for {consecutive_quiet} consecutive windows, "
                    "reclaiming idle capacity"
                )
            else:
                reason = (
                    f"GPU utilization below {_format_percent(GPU_UTIL_LOW_THRESHOLD)} for "
                    f"{consecutive_low} consecutive windows, scaling down"
                )
            if target_replicas != raw_target_replicas:
                reason += (
                    f" (damped step toward {raw_target_replicas} replicas)"
                )
            if scale_to_zero:
                # Dropping the last replica stops serving entirely: traffic
                # arriving before a cold start fails or queues externally.
                # The plan's capacity/headroom estimates describe serving
                # replicas, so the headroom projection below (which divides
                # by replicas-1) is meaningless at 0 and is skipped; the
                # reason itself must carry the serving-interruption warning.
                reason += (
                    "; this scales to 0 replicas — serving stops entirely and "
                    "resuming requires a full model-load cold start"
                )
            scale_down_candidate = ReconcileAction(
                action="scale_replicas",
                field="replicas",
                from_value=plan.replicas,
                to_value=target_replicas,
                reason=reason,
                confidence=0.70,
            )
            candidates.append(scale_down_candidate)
            # Scale-down also cuts supply: the same planned load compressed onto
            # replicas-1 replicas collapses headroom as
            # headroom' = 1 - (1 - headroom) * replicas/(replicas-1).
            # The plan exists because headroom >= minimum_capacity_headroom;
            # after scaling to 1 replica that constraint no longer holds for the
            # same traffic (0.21 -> -0.58, i.e. 1.58x overload at planned peak),
            # yet the artifact only shows "risk=low / GPU low, scale down to
            # save money". Don't block this action (saving money is right when
            # load is genuinely low), but the projection must be written out.
            # An old plan's estimated_capacity_headroom default of 0 may just be
            # a missing field; but newly generated plans always write
            # planned_avg/peak_rps, where headroom=0 is a legitimate measured
            # value (e.g. minimum_capacity_headroom=0 with capacity exactly
            # breaking even); the post-scale-down projection is then negative
            # and disclosure must not be skipped because "0 is not > 0".
            has_headroom_estimate = plan.estimated_capacity_headroom > 0 or (
                plan.planned_avg_rps is not None or plan.planned_peak_rps is not None
            )
            # Scale-to-zero has no meaningful headroom projection (serving
            # stops; the formula divides by replicas-1): the action reason
            # carries the serving-interruption disclosure instead.
            if (
                constraints is not None
                and has_headroom_estimate
                and not scale_to_zero
            ):
                projected_headroom = 1.0 - (
                    1.0 - plan.estimated_capacity_headroom
                ) * plan.replicas / (plan.replicas - 1)
                minimum_headroom = constraints.minimum_capacity_headroom
                if projected_headroom < minimum_headroom - 1e-9:
                    scale_down_shortfall = {
                        "replicas": plan.replicas,
                        "target_replicas": target_replicas,
                        "planned_headroom": plan.estimated_capacity_headroom,
                        "projected_headroom": projected_headroom,
                        "minimum_headroom": minimum_headroom,
                    }
        elif (
            plan.replicas > minimum_replicas
            and not scaling_up
            and forecast_direction_rising
        ):
            # The seasonal forecast expects load to rise next window; scaling
            # down now would only have to be undone after paying another cold
            # start (the main source of periodic-trace churn). Defer the
            # reclaim and disclose why it was skipped.
            analysis["low_util_deferred_for_forecast"] = {
                "predicted_rps": forecast_predicted_rps,
                "latest_rps": forecast_latest_rps,
                "windows": consecutive_low,
            }
        elif plan.replicas > minimum_replicas and not scaling_up:
            # The cost signal holds, but scale-down would push KV usage into the
            # danger zone: explicitly record the suppression reason and the
            # projected usage (2->1, 92% -> 184%) so the output layer can
            # explain "why no savings this time". The blocking condition takes
            # whichever of latest/avg crosses the line, and the projection must
            # be based on the higher of the two: observed case -- of 10 windows
            # the first 9 had KV at 99% and the latest dropped to 40% (mean
            # 93%); the block still fired due to the mean crossing, yet the old
            # code projected the latest 40% into 80% -- the report said "KV
            # pressure prevented scale-down" while giving a safe-looking 80%,
            # leaving readers unable to understand why it was blocked (the real
            # mean-based projection is 186%).
            blocking_kv = max(kv_utils[-1], avg_kv)
            # At a single replica the per-replica amplification formula
            # divides by zero; with minimum_replicas=0 the only remaining
            # step is scale-to-zero, which stops serving entirely — that is
            # not a relief for KV pressure, it is an outage, so the KV block
            # stands and the projection is reported as unavailable.
            projected_kv: float | None = (
                blocking_kv * plan.replicas / (plan.replicas - 1)
                if plan.replicas > 1
                else None
            )
            analysis["low_util_blocked_by_kv"] = {
                "avg_kv": avg_kv,
                "latest_kv": kv_utils[-1],
                "projected_kv": projected_kv,
                "replicas": plan.replicas,
                "windows": consecutive_low,
            }
            if plan.replicas == 1:
                analysis["low_util_scale_to_zero_blocked_by_kv"] = True
        elif plan.replicas == minimum_replicas and not scaling_up:
            # Replica count is already at the declared floor (default 1;
            # a plan may also legitimately sit at minimum_replicas > 1),
            # cannot scale down further: another
            # "signal present but not actionable" case; flag it explicitly so
            # the output layer reports honestly and suggests manual evaluation,
            # rather than misreporting deployment health. The floor is carried
            # along so the report can distinguish "single replica, no
            # scale-to-zero declared" from "explicitly declared minimum 0/2/…".
            # But if this cycle already wants to **add** replicas due to latency
            # violations, adding "GPU persistently low, consider a smaller pool
            # to save money" would be contradictory advice in the same report:
            # observed with replicas 1, GPU 15% throughout and consecutive TTFT
            # violations, the CLI printed both "scale_replicas 1 -> 2" and "GPU
            # utilization persistently low... manually evaluate a smaller GPU
            # pool", and the decision_log's Unresolved Signals still declared
            # not healthy -- operators cannot execute both.
            analysis["low_util_unactionable"] = True
            analysis["low_util_floor_replicas"] = minimum_replicas
        elif scaling_up:
            # This cycle has a scale-up-direction signal (including
            # latency-triggered pool change / TP fallback), so the scale-down
            # candidate was actively suppressed rather than blocked by cooldown.
            # If no action is ultimately taken due to cooldown,
            # pending_low_util_windows still discloses the low load; the output
            # layer must then explain why "scale-down was not proposed at the
            # same time" and must not claim "all candidates (including
            # scale-down) were suppressed by cooldown" -- the actually running
            # candidate list contains no scale-down.
            analysis["low_util_deferred_for_scaling"] = True

    _tag("low_util")

    # Predictive scale-up: the reactive branches wait for 3 consecutive
    # TTFT/ITL violation windows before acting, so during a ramp-up (latency
    # approaching but not violating SLO, queue deepening) 2-3 reconcile cycles
    # idle by. Competitors like Dynamo Planner / llm-d have built-in predictive
    # scaling; AutoPilot previously had only reactive -- this adds a minimal
    # forward look: when TTFT enters the 80%-100% SLO budget band and the queue
    # keeps growing, emit a low-confidence scale-up suggestion, moving the
    # action ahead of the violation.
    latest_ttft = telemetry[-1].p95_ttft_ms
    latest_ttft_ratio = latest_ttft / ttft_slo if ttft_slo > 0 else 1.0
    ttft_approaching = _above_ratio_threshold(
        latest_ttft, PREDICTIVE_SCALE_UP_TRIGGER_RATIO * ttft_slo
    ) and not _exceeds_latency_slo(latest_ttft, ttft_slo)
    # A single mild breach (below the severe fast-path ratio) with GPU not
    # saturated is often just noise on a fast ramp; waiting two more windows
    # for the 3-window confirmation can leave one replica serving the peak.
    # Let the predictor act on it when load evidence corroborates the rise;
    # mild here means the trailing streak is exactly 1 and the ratio stayed
    # below the severe threshold (a severe breach already takes the fast path).
    mild_breach = (
        ttft_violations == 1
        and latest_ttft_ratio < SEVERE_TTFT_FAST_PATH_RATIO
    )
    ttft_recent_rising = _recent_jump(
        [r.p95_ttft_ms for r in telemetry], ratio=1.25
    )
    queue_recent_rising = _recent_jump(
        [float(r.queue_depth) for r in telemetry], ratio=1.15
    )
    request_rate_recent_rising = _recent_jump(
        [r.request_rate for r in telemetry], ratio=1.25
    )
    # The half-vs-half trend needs several windows and dilutes a sudden step;
    # also accept a recent TTFT jump corroborated by queue growth or a request
    # rate jump, so the predictor fires on the first window that enters the
    # 80-100% band during a ramp. Request rate is needed because a fast
    # ramp can raise p95 TTFT to the SLO edge before any queue backlog is
    # exported (observed on the local-m4 trace: TTFT 97% of budget, request
    # rate 1.8x baseline, queue still 0 -- waiting for queue growth delayed
    # the first scale-up by a full window and the next window was already a
    # severe violation).
    predictive_evidence = queue_trend == "increasing" or (
        ttft_recent_rising
        and (queue_recent_rising or request_rate_recent_rising)
    )
    if queue_trend == "increasing":
        predictive_basis = "increasing queue depth"
    elif queue_recent_rising:
        predictive_basis = "rising queue depth"
    else:
        predictive_basis = "rising request rate"
    if (
        (ttft_violations == 0 or mild_breach)
        and itl_violations == 0
        and (ttft_approaching or mild_breach)
        and predictive_evidence
        and not analysis.get("load_beyond_plan")
        and len(telemetry) >= 2
    ):
        if _predictive_scale_up_allowed(plan, constraints):
            predictive_target = _proportional_scale_up_target(
                plan,
                latest_ttft / ttft_slo if ttft_slo > 0 else 1.0,
            )
            candidates.append(
                ReconcileAction(
                    action="scale_replicas",
                    field="replicas",
                    from_value=plan.replicas,
                    to_value=predictive_target,
                    reason=(
                        f"Predictive: TTFT p95 {_format_percent(latest_ttft / ttft_slo)} of "
                        f"the {ttft_slo:.0f}ms budget with {predictive_basis} — "
                        + (
                            "scaling up before the mild breach worsens"
                            if mild_breach
                            else "scaling up before the SLO is breached"
                        )
                    ),
                    confidence=0.65,
                )
            )
        else:
            # With no spare GPUs in the pool (or the budget disallowing it),
            # the forward-looking hint can only stop at disclosure: forcing
            # scale_replicas would produce an unexecutable suggestion;
            # change_tp / change_gpu_pool are high-risk reconfigurations that
            # should not be triggered by a low-confidence predictive signal.
            gpus_per_replica = max(
                plan.tensor_parallel * plan.pipeline_parallel, 1
            )
            analysis["predictive_scale_up_blocked"] = {
                "latest_ttft_ms": latest_ttft,
                "ttft_slo_ms": ttft_slo,
                "queue_trend": queue_trend,
                "request_rate_rising": request_rate_recent_rising,
                "replicas": plan.replicas,
                "gpus_per_replica": gpus_per_replica,
                "next_total_gpus": (plan.replicas + 1) * gpus_per_replica,
            }
    # Sustained high GPU utilization with no active violation: HPA-style
    # headroom protection. A slow ramp can sit at 70-85% GPU with p95 TTFT
    # still under SLO for many windows; without this, the controller only
    # reacts after TTFT crosses the 80% band or violates, leaving avoidable
    # queuing latency on the table.
    if (
        not any(a.action == "scale_replicas" for a in candidates)
        and len(telemetry) >= HEADROOM_WINDOWS
        and _above_ratio_threshold(
            sum(gpu_utils[-HEADROOM_WINDOWS:]) / HEADROOM_WINDOWS,
            headroom_threshold,
        )
        # When already beyond the first replica, require the newest window
        # itself above threshold before chaining another headroom step;
        # otherwise a stale 3-window average (old capacity still visible in
        # telemetry while a scale-up is starting) over-scales and wastes cost.
        # The first replica still uses the average so a slow ramp's first
        # scale-up is not postponed by a single noisy dip.
        and (
            plan.replicas == 1
            or _above_ratio_threshold(gpu_utils[-1], headroom_threshold)
        )
        and not _exceeds_latency_slo(latest_ttft, ttft_slo)
        and itl_violations == 0
        and not analysis.get("load_beyond_plan")
    ):
        if _predictive_scale_up_allowed(plan, constraints):
            candidates.append(
                ReconcileAction(
                    action="scale_replicas",
                    field="replicas",
                    from_value=plan.replicas,
                    to_value=plan.replicas + 1,
                    reason=(
                        f"GPU utilization averaging above {_format_percent(headroom_threshold)} "
                        f"over {HEADROOM_WINDOWS} windows "
                        f"(latest {_format_percent(gpu_utils[-1])}) with "
                        "latency below SLO — scaling up early to protect headroom"
                    ),
                    confidence=HEADROOM_SCALE_UP_CONFIDENCE,
                )
            )
        else:
            # Mirror the predictive branch's disclosure: a sustained high-GPU
            # signal with no spare GPU is still an advisory, not a silent no-op.
            gpus_per_replica = max(
                plan.tensor_parallel * plan.pipeline_parallel, 1
            )
            analysis["predictive_scale_up_blocked"] = {
                "trigger": "headroom",
                "latest_ttft_ms": latest_ttft,
                "ttft_slo_ms": ttft_slo,
                "queue_trend": queue_trend,
                "request_rate_rising": request_rate_recent_rising,
                "gpu_utilization": gpu_utils[-1],
                "replicas": plan.replicas,
                "gpus_per_replica": gpus_per_replica,
                "next_total_gpus": (plan.replicas + 1) * gpus_per_replica,
            }
    _tag("predictive")

    # "KV high but no automated relief" must be judged only after the candidate
    # list is formed: as long as this cycle contains any genuine memory-saving
    # suggestion (lower batch / switch to a lower-footprint dtype / scale up /
    # move to a larger-memory pool), "no automated means can reduce memory
    # pressure" would be a lie. Previously this flag was set unconditionally
    # during candidate generation; decision_log.md would recommend
    # max_num_seqs 128 -> 96 (lowering KV usage) while claiming in Unresolved
    # Signals that no automated relief was available and suggesting manual
    # scale-up.
    if (
        _above_ratio_threshold(avg_kv, KV_CACHE_HIGH_THRESHOLD)
        and not any(_relieves_kv_pressure(a) for a in candidates)
        # When the dtype switch was blocked by the quality constraint, "the
        # effective dtype is already at lowest footprint" is false: observed
        # with bf16 weights + minimum_quality_retention 0.999 the terminal
        # printed two lines in a row -- first "the effective KV dtype is
        # already at its lowest-overhead option, no automated relief: manually
        # evaluate scaling up or moving to a larger-memory pool", immediately
        # followed by "the fp8 switch is blocked by the quality constraint".
        # The real cause is that constraint (relaxing it would halve KV), not
        # that no cheaper dtype exists; the first sentence would push operators
        # toward buying GPUs. The quality block already has a dedicated
        # disclosure key, so do not set this flag again.
        and "kv_dtype_quality_blocked" not in analysis
    ):
        # Risk signals exist but there is genuinely no automated relief: must
        # not be silently swallowed, otherwise the output layer would misreport
        # "KV already at 92%" as deployment health.
        analysis["kv_high_unactionable"] = True

    # This deployment's footprint and remaining headroom in the pool. Every
    # "please scale out manually" suggestion in the output layer first needs to
    # know how many GPUs remain: observed with a 4-GPU pool and plan
    # replicas=1 x TP4 (exactly full), the report printed
    # `GPU Pool Capacity: 4 GPUs` alongside "consider scaling out", while one
    # more replica needs 4 GPUs -- none left. Here we only add the facts; the
    # judgment is left to the output layer.
    if plan.gpu_pool_capacity is not None:
        used_gpus = plan.replicas * plan.tensor_parallel * plan.pipeline_parallel
        analysis["gpu_footprint"] = {
            "used": used_gpus,
            "capacity": plan.gpu_pool_capacity,
            "spare": max(plan.gpu_pool_capacity - used_gpus, 0),
            "gpus_per_replica": plan.tensor_parallel * plan.pipeline_parallel,
        }

    # The latest window just crossed the high watermark but the all-time mean
    # hasn't: "sustained high -> switch to fp8" looks at long-term occupancy,
    # so dtype should not be changed on this basis now; but that is not health.
    # Observed: 9 windows of KV 50%->92% (mean 70%) with latency and GPU normal
    # -- the report printed "KV max=92%" alongside "No action needed / the
    # deployment is within acceptable range", describing a window climbing
    # toward critical as an acceptable state. Here we only add disclosure, no
    # new actions.
    if (
        _above_ratio_threshold(current_kv, KV_CACHE_HIGH_THRESHOLD)
        and not _above_ratio_threshold(avg_kv, KV_CACHE_HIGH_THRESHOLD)
        and not any(_relieves_kv_pressure(a) for a in candidates)
    ):
        analysis["kv_high_rising"] = {
            "latest_kv": current_kv,
            "avg_kv": avg_kv,
            "windows": len(kv_utils),
            # Number of consecutively over-line windows: 1 window differs in
            # urgency from "already 3 consecutive windows over the line"; the
            # report must distinguish them, not just give an "over the line"
            # boolean.
            "windows_above_high": _trailing_streak(
                windows,
                kv_utils,
                lambda v: _above_ratio_threshold(v, KV_CACHE_HIGH_THRESHOLD),
            ),
        }

    # The plan's own GPU footprint may already be out of bounds: when
    # replicas x TP x PP exceeds the pool capacity or SLO budget, every
    # subsequent "can we scale further" judgment rests on a false baseline, and
    # healthy-metric cycles would still output "the deployment is within
    # acceptable range". Observed: 3 replicas x TP4 = 12 GPUs, pool capacity 8,
    # SLO budget 8, all metrics normal -- the same artifact said Replicas: 3
    # and GPU Pool Capacity: 8 GPUs with the conclusion "acceptable": two
    # contradictory statements, neither hinting the plan needs fixing.
    gpus_per_replica = max(plan.tensor_parallel * plan.pipeline_parallel, 1)
    footprint = plan.replicas * gpus_per_replica
    plan_limits: list[tuple[str, int]] = []
    if constraints is not None and constraints.maximum_gpu_count is not None:
        plan_limits.append(("GPU budget", constraints.maximum_gpu_count))
    if plan.gpu_pool_capacity is not None:
        plan_limits.append(("pool capacity", plan.gpu_pool_capacity))
    if plan_limits:
        limit_name, limit_value = min(plan_limits, key=lambda item: item[1])
        if footprint > limit_value:
            analysis["plan_over_capacity"] = {
                "replicas": plan.replicas,
                "gpus_per_replica": gpus_per_replica,
                "footprint": footprint,
                "limit_name": limit_name,
                "limit_value": limit_value,
            }

    # --- Take the highest-priority action allowed by the guards ---
    for index, action in enumerate(candidates):
        if safeguard.is_allowed(action):
            if action is scale_down_candidate and scale_down_shortfall is not None:
                analysis["scale_down_capacity_shortfall"] = scale_down_shortfall
            logger.info(
                "decided to execute action: %s %s %s -> %s (risk=%s)",
                action.action,
                action.field,
                action.from_value,
                action.to_value,
                action.risk_level,
            )
            _record_latency_breach(
                analysis,
                action,
                origin=origins[index] if index < len(origins) else "",
                ttft_violations=ttft_violations,
                itl_violations=itl_violations,
                latest=telemetry[-1],
                ttft_slo=ttft_slo,
                itl_slo=itl_slo,
            )
            return [action]

    # Reaching here means no action this cycle (including guard suppression).
    # If a signal has appeared but the consecutive window count hasn't reached
    # the confirmation threshold, it must be honestly flagged as "confirming":
    # reporting 2 consecutive violation windows as "the deployment is within
    # acceptable range" passes unconfirmed risk off as health. Cycles where the
    # threshold was reached but the action was suppressed by cooldown / the
    # error-rate gate are written too -- otherwise the streak count only exists
    # inside the discarded action.reason and readers can't see how long the
    # violation has lasted (asymmetric with the 1-2 window disclosure).
    if ttft_violations > 0:
        analysis["pending_ttft_violations"] = ttft_violations
    if itl_violations > 0:
        analysis["pending_itl_violations"] = itl_violations
    if consecutive_low > 0:
        analysis["pending_low_util_windows"] = consecutive_low
    if safeguard.blocked_by_cooldown and safeguard.blocked_action is not None:
        for index, candidate in enumerate(candidates):
            if candidate is safeguard.blocked_action and index < len(origins):
                analysis["cooldown_blocked_origin"] = origins[index]
                break

    return []


def dedupe_same_window(
    telemetry: list[TelemetryRecord],
    window_seconds: int = WINDOW_SECONDS,
) -> tuple[list[TelemetryRecord], int]:
    """Merge multiple records within the same observation window into the latest
    one (input already sorted ascending by real time).

    Each telemetry record represents one observation window (300s by default,
    or ``window_seconds`` when shorter cadence is configured); scale-up needs 3
    consecutive windows, scale-down 5. Export retries / duplicate collection
    write the same window as multiple rows: counting rows would let a single
    observation fill "multiple consecutive windows", bypassing the anti-flap
    mechanism and producing wrong scaling suggestions.

    Returns the deduped list (window order preserved) and the number of merged
    rows, for honest disclosure by callers.
    """
    if not telemetry:
        return telemetry, 0
    by_window: dict[int, TelemetryRecord] = {}
    for record in telemetry:
        by_window[window_index(record.timestamp, window_seconds)] = record
    merged = len(telemetry) - len(by_window)
    if not merged:
        return telemetry, 0
    return list(by_window.values()), merged


def _last_scale_up_index(telemetry: list[TelemetryRecord]) -> int | None:
    """Index of the latest observed replica increase in telemetry history."""
    for index in range(len(telemetry) - 1, 0, -1):
        current = telemetry[index].replicas
        previous = telemetry[index - 1].replicas
        if current is not None and previous is not None and current > previous:
            return index
    return None


def _trailing_window_span(windows: list[int]) -> int:
    """Count from the end how many windows are "truly consecutive in time"
    (step 1, stopping at the first gap).

    Same rationale as ``_trailing_streak``: two adjacent rows in the list are
    not necessarily adjacent windows. The record before a daytime gap is not a
    "recent window" and cannot count as observation coverage.
    """
    span = 1
    for index in range(len(windows) - 1, 0, -1):
        if windows[index] - windows[index - 1] != 1:
            break
        span += 1
    return span


def _trailing_streak(
    windows: list[int], values: list[float], is_match: Callable[[float], bool]
) -> int:
    """Count from the end the length of the "consecutive windows" matching the
    condition.

    Consecutive windows must have adjacent window indices (step 1): when
    telemetry is missing windows in the middle (collection outage, dropped
    export lines), records on either side are adjacent in the list but not
    continuous in time; counting rows would stitch interrupted evidence into
    "N sustained windows", triggering scaling on insufficient evidence.
    """
    count = 0
    previous_window: int | None = None
    for window, value in zip(reversed(windows), reversed(values), strict=True):
        if not is_match(value):
            break
        if previous_window is not None and previous_window - window > 1:
            break
        count += 1
        previous_window = window
    return count


def _can_adjust_batch(plan: DeploymentPlan) -> bool:
    """Whether there is still room to adjust batch parameters."""
    return plan.max_num_seqs > 32


def _addresses_latency(action: ReconcileAction) -> bool:
    """Whether the suggestion itself mitigates the "queuing delay" signal.

    Judged only by the suggestion's direction of effect on concurrency/
    capacity, not by which branch produced it: lowering the batch and adding
    replicas both reduce per-replica queuing and can directly be treated as the
    remedy for a latency violation; switching KV dtype, changing pool, raising
    TP/PP and scaling down do not shorten this cycle's queuing delay
    (scale-down lengthens it further).
    """
    if action.action == "adjust_max_num_seqs":
        return int(action.to_value) < int(action.from_value)
    if action.action == "scale_replicas":
        return int(action.to_value) > int(action.from_value)
    return False


def _record_latency_breach(
    analysis: dict,
    action: ReconcileAction,
    *,
    origin: str,
    ttft_violations: int,
    itl_violations: int,
    latest: TelemetryRecord,
    ttft_slo: float,
    itl_slo: float,
) -> None:
    """Record the fact that "a latency violation was confirmed, but this cycle's
    action was not chosen for it".

    The latency violation streak is only written into the candidate action's
    reason. When this cycle's action comes from another signal (after OOM hits
    the floor only a KV dtype switch / pool change remains; KV critical can
    only lower the batch; sustained low GPU requires scale-down), only that one
    action is emitted and the ``pending_*`` flags are not set (they are only
    written when there is no action), so "TTFT 1600ms for 6 consecutive windows
    (limit 800ms)" leaves no trace in the CLI or decision_log.md -- readers
    would take "switch dtype" / "lower batch" as the remedy for the latency
    problem.

    Note ``mitigating`` only means "this action incidentally lowers queuing",
    not "it is sufficient": lowering the batch 64->48 is a level chosen by the
    KV level, unrelated to the 1600ms->800ms target, so a re-test
    after execution is still required and the output layer's wording must
    distinguish the two tiers.

    Exemptions are per **metric**, not per "latency branch" as a whole: TTFT
    and ITL are mutually exclusive in the elif chain; with "TTFT 1600ms + ITL
    80ms both over the line for 6 consecutive windows" the action's tier was
    chosen for TTFT only and ITL's streak is in no reason -- an exempt-the-
    whole-block approach would make the 1.8x ITL breach disappear too.
    """
    mitigating = _addresses_latency(action)
    breaches = (
        ("unaddressed_ttft_violations", "ttft", ttft_violations, latest.p95_ttft_ms, ttft_slo),
        ("unaddressed_itl_violations", "itl", itl_violations, latest.p95_itl_ms, itl_slo),
    )
    for key, owner, violations, latest_ms, threshold_ms in breaches:
        if origin == owner:
            # Only exempt the metric whose tier this action was chosen for.
            continue
        if violations < CONSECUTIVE_WINDOWS_SCALE_UP:
            continue
        analysis[key] = {
            "windows": violations,
            "latest_ms": latest_ms,
            "threshold_ms": threshold_ms,
            "action": action.action,
            "mitigating": mitigating,
        }


def _relieves_kv_pressure(action: ReconcileAction) -> bool:
    """Whether the suggestion genuinely reduces KV / memory pressure.

    Used to decide whether "KV high but no automated relief" holds: lowering
    the batch, adding replicas (each replica carries less concurrency),
    switching to a lower-footprint KV dtype, and moving to a larger-memory pool
    all reduce pressure; scale-down and halving TP raise per-GPU usage and do
    not count as relief.
    """
    if action.action in ("adjust_max_num_seqs", "scale_replicas"):
        from_value = int(action.from_value)
        to_value = int(action.to_value)
        if action.action == "adjust_max_num_seqs":
            return to_value < from_value
        return to_value > from_value
    return action.action in ("change_kv_cache_dtype", "change_gpu_pool")


def _memory_relief_action(
    plan: DeploymentPlan,
    reason: str,
    constraints: SloConstraints | None = None,
) -> ReconcileAction:
    """Memory-relief suggestion when concurrency is already at the floor
    (fallback when lowering concurrency is not viable).

    OOM / KV critical should be relieved by lowering max_num_seqs, but
    concurrency is already at the floor and cannot go lower. Emitting nothing
    would make the report mispresent "OOM happening now" as "deployment
    healthy". Try cheaper relief means in turn:
    - effective KV dtype's per-element footprint exceeds fp8's -> switch to fp8
      (medium risk, brief restart)
    - otherwise escalate to a GPU pool change suggestion (high risk, target
      pool must be chosen manually)

    Switching to fp8 is also bound by ``minimum_quality_retention`` (same check
    as the KV-high optimization branch and plan-side candidate filtering):
    when the user-declared quality constraint is stricter than fp8's retention,
    skip the dtype switch and fall through to the pool-change fallback -- a
    different tier of relief, not accepting on the user's behalf a quality loss
    they explicitly rejected, keeping the fallback chain intact.
    """
    effective_kv = _effective_kv_dtype(plan)
    current_kv_bytes = KV_DTYPE_BYTES.get(effective_kv, 2.0)
    min_quality = (
        constraints.minimum_quality_retention if constraints is not None else None
    )
    fp8_target_retention = combined_quality_retention(plan.precision, "fp8")
    quality_allows_fp8 = min_quality is None or quality_retention_meets(
        plan.precision, "fp8", min_quality
    )
    if current_kv_bytes > _FP8_KV_BYTES and quality_allows_fp8:
        return ReconcileAction(
            action="change_kv_cache_dtype",
            field="kv_cache_dtype",
            from_value=plan.kv_cache_dtype,
            to_value="fp8",
            reason=(
                f"{reason}; max_num_seqs already at floor, "
                "switching to fp8 KV cache to relieve memory pressure"
            ),
            confidence=0.75,
        )
    if current_kv_bytes > _FP8_KV_BYTES:
        dtype_reason = (
            f"{reason}; max_num_seqs already at floor, and switching to fp8 KV "
            f"cache is blocked by the declared minimum_quality_retention "
            f"({min_quality} > {fp8_target_retention}), so a "
            "larger-memory GPU pool is suggested instead"
        )
    else:
        # The wording must reference the **effective** KV dtype: the reason we
        # got here is "per-element footprint no higher than fp8", which could be
        # fp8, int8 (1B) or int4 (0.5B). Hardcoding "already fp8" previously
        # misstated the current dtype on int4/int8 deployments, misleading the
        # operator's judgment of the deployment's real state.
        dtype_reason = (
            f"{reason}; max_num_seqs already at floor and KV cache dtype "
            f"({effective_kv}) already at its lowest-overhead option, "
            "suggesting a larger-memory GPU pool instead"
        )
    return ReconcileAction(
        action="change_gpu_pool",
        field="gpu_pool",
        from_value=plan.gpu_pool,
        to_value="",
        reason=dtype_reason,
        confidence=0.60,
    )


def _tp_halving_overflows_memory(
    plan: DeploymentPlan, kv_utilization: float | None = None
) -> tuple[bool, str]:
    """Whether per-GPU memory cannot fit after halving TP, and the basis for
    that judgment.

    Both weights and KV are sharded by 1/tp; halving TP roughly doubles each
    GPU's usage. If (1 - memory_headroom) is already used, after halving it is
    about 2x -- past 100% an OOM is inevitable, and OOM is exactly the symptom
    that triggers scale-up; giving such a suggestion amplifies the problem in
    place.

    Take the more conservative of two criteria:
    - the plan snapshot's estimated_memory_headroom is an estimate **at planning time**;
    - the observed KV utilization is the real usage under **the current
      traffic** -- the traffic triggering the scale-up was never included in the
      plan estimate; the snapshot alone underestimates memory pressure.
      Doubling more than half of the KV utilization overflows.

    Old plan files lack estimated_peak_memory_per_gpu_gb /
    estimated_memory_headroom (deserialized as 0); judgment is impossible, so
    treat "unknown as non-blocking" and still suggest change_tp.
    Note only peak <= 0 can mean "unknown": new artifacts'
    estimated_memory_headroom is ``max(0, ...)`` and 0 legitimately means
    "100% used"; treating 0 as unknown would allow the inevitably-OOM TP halving.
    """
    if kv_utilization is not None and _above_ratio_threshold(kv_utilization, 0.5):
        return True, (
            "observed KV cache utilization "
            f"{_format_percent(kv_utilization, reference=0.5)}"
        )
    if plan.estimated_peak_memory_per_gpu_gb <= 0:
        return False, ""
    used_ratio = 1.0 - plan.estimated_memory_headroom
    if _above_ratio_threshold(used_ratio, 0.5):
        return True, (
            f"per-GPU memory already {_format_percent(used_ratio, reference=0.5)} "
            "used (plan estimate)"
        )
    return False, ""


def _append_scale_up(
    candidates: list[ReconcileAction],
    plan: DeploymentPlan,
    constraints: SloConstraints | None,
    reason: str,
    confidence: float,
    kv_utilization: float | None = None,
    target_replicas: int | None = None,
) -> None:
    """Append a scale-up candidate, respecting hard GPU-count constraints.

    - Still within the GPU cap -> scale_replicas +1
    - Cap reached -> suggest switching to a smaller-TP / higher-compute GPU pool
      (high risk, manual confirmation required)
    """
    gpus_per_replica = max(plan.tensor_parallel * plan.pipeline_parallel, 1)
    next_total = (plan.replicas + 1) * gpus_per_replica
    # There are two cap conventions: the SLO's maximum_gpu_count is the
    # **budget**, the pool capacity recorded in the plan (gpu_pool_capacity) is
    # the cluster's **physical** limit; take the smaller. Budget alone would
    # suggest configs with no GPUs left in the pool: with an 8-GPU pool and a
    # budget of 16, 2 replicas x TP4 (8 GPUs already used) would still be
    # advised to scale to 3 replicas = 12 GPUs -- a suggestion unexecutable on
    # this cluster.
    limits: list[tuple[str, int]] = []
    if constraints is not None:
        limits.append(("GPU budget", constraints.maximum_gpu_count))
    if plan.gpu_pool_capacity is not None:
        limits.append(("pool capacity", plan.gpu_pool_capacity))
    limit = min(limits, key=lambda item: item[1]) if limits else None

    if limit is None or next_total <= limit[1]:
        desired = (
            target_replicas if target_replicas is not None else plan.replicas + 1
        )
        desired = max(plan.replicas + 1, desired)
        if limit is not None:
            max_affordable = limit[1] // gpus_per_replica
            desired = min(desired, max(plan.replicas + 1, max_affordable))
        candidates.append(
            ReconcileAction(
                action="scale_replicas",
                field="replicas",
                from_value=plan.replicas,
                to_value=desired,
                reason=reason,
                confidence=confidence,
            )
        )
        return

    # GPU cap reached: scale-up not viable, escalate to a high-risk
    # reconfiguration suggestion
    # With TP already minimal (1), TP cannot go lower; suggest a
    # higher-compute / larger-memory GPU pool instead
    limit_name, max_gpus = limit
    usage = plan.replicas * gpus_per_replica
    # "Cap reached" covers two very different situations, previously both
    # written as "scaled to X (N/M GPUs used)":
    # - N == M: the cap is genuinely fully used; scale-up is not viable;
    # - N > M: the deployment itself **already exceeds** the cap (budget
    #   lowered, or the actual deployment disagrees with the plan).
    # The latter's "8/4 GPUs used" reads like "8 of 8 used"; readers cannot see
    # this is a compliance issue needing immediate attention, and the "scaled
    # to cap" wording implies the scale-up already happened.
    if usage > max_gpus:
        budget_note = (
            f"the deployment already uses {usage} GPUs, above the {limit_name} "
            f"of {max_gpus}"
        )
    else:
        budget_note = f"scaled to {limit_name} ({usage}/{max_gpus} GPUs used)"
    can_halve = plan.tensor_parallel > 1 and plan.tensor_parallel % 2 == 0
    overflows, memory_note = (
        _tp_halving_overflows_memory(plan, kv_utilization) if can_halve else (False, "")
    )
    if can_halve and not overflows:
        action = ReconcileAction(
            action="change_tp",
            field="tensor_parallel",
            from_value=plan.tensor_parallel,
            to_value=plan.tensor_parallel // 2,
            reason=f"{reason}; {budget_note}, suggesting smaller TP instead",
            confidence=min(confidence, 0.7),
        )
    elif can_halve:
        # Memory cannot fit the halved config: halving TP doubles per-GPU
        # weights+KV; if current usage is already over 50% (plan estimate or
        # observed KV utilization, either one), an OOM is inevitable after
        # halving -- and OOM is exactly the symptom triggering scale-up. Don't
        # give that suggestion; suggest a larger-memory pool instead (high risk,
        # manual confirmation required).
        action = ReconcileAction(
            action="change_gpu_pool",
            field="gpu_pool",
            from_value=plan.gpu_pool,
            to_value="",
            reason=(
                f"{reason}; {budget_note}, halving TP={plan.tensor_parallel} would "
                f"roughly double per-GPU memory ({memory_note}) "
                "and would not fit, suggesting a larger-memory GPU pool instead"
                # A pool change swaps GPU types, not GPU count: when over
                # budget this step still cannot bring the deployment back within
                # budget, so "the budget itself must be raised" must be stated
                # too, or readers will think the pool change solved it.
                + (
                    f"; the pool change keeps the same {usage} GPUs, so "
                    f"{limit_name} must be raised (or capacity freed)"
                    if usage > max_gpus
                    else ""
                )
            ),
            confidence=min(confidence, 0.6),
        )
    elif plan.tensor_parallel > 1:
        # With odd TP, tp//2 does not divide tp evenly, hence cannot be
        # guaranteed to divide the KV head count: for a GQA model with
        # kv_heads=5 the only legal TPs are 1/5, and 5//2=2 yields an illegal
        # config whose KV heads cannot be split evenly. This layer has no model
        # head count, so instead of inventing a halved value, suggest a pool
        # change for the operator to pick per pool specs (consistent with the
        # "be conservative under high uncertainty" principle).
        action = ReconcileAction(
            action="change_gpu_pool",
            field="gpu_pool",
            from_value=plan.gpu_pool,
            to_value="",
            reason=(
                f"{reason}; {budget_note}, TP={plan.tensor_parallel} is odd so it "
                "cannot be halved without breaking KV-head divisibility, "
                "suggesting a higher-compute GPU pool instead"
            ),
            confidence=min(confidence, 0.6),
        )
    else:
        action = ReconcileAction(
            action="change_gpu_pool",
            field="gpu_pool",
            from_value=plan.gpu_pool,
            to_value="",
            reason=(
                f"{reason}; {budget_note}, TP already minimal, "
                "suggesting a higher-compute GPU pool instead"
            ),
            confidence=min(confidence, 0.65),
        )
    candidates.append(action)


def _effective_kv_dtype(plan: DeploymentPlan) -> str:
    """Resolve ``auto`` to the actually effective KV dtype (auto follows the
    model weight precision)."""
    return plan.precision if plan.kv_cache_dtype == "auto" else plan.kv_cache_dtype
