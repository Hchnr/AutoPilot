"""Signal predicates, window helpers and decision-context construction."""

import math
from collections.abc import Callable
from dataclasses import dataclass

from autopilot.models import DeploymentPlan
from autopilot.models.slo import (
    SloConstraints,
)
from autopilot.models.telemetry import TelemetryRecord
from autopilot.reconciler.decision.constants import (
    COST_MODES,
    ERROR_RATE_HEALTH_THRESHOLD,
    GPU_UTIL_COST_SAVER_HEADROOM_THRESHOLD,
    GPU_UTIL_HEADROOM_THRESHOLD,
    HEADROOM_THRESHOLD_MAX,
    HEADROOM_THRESHOLD_MIN,
    KV_CACHE_HIGH_THRESHOLD,
    MAX_PROPORTIONAL_SCALE_FACTOR,
)
from autopilot.reconciler.state import WINDOW_SECONDS, window_index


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


@dataclass(frozen=True)
class _GpuReplicaLimit:
    name: str
    gpu_count: int
    gpus_per_replica: int

    @property
    def replicas(self) -> int:
        return self.gpu_count // self.gpus_per_replica


def _scale_up_gpu_limit(
    plan: DeploymentPlan, constraints: SloConstraints | None
) -> _GpuReplicaLimit | None:
    """Return the tighter of the SLO GPU budget and the pool's physical size."""
    limits: list[tuple[str, int]] = []
    if constraints is not None:
        limits.append(("GPU budget", constraints.maximum_gpu_count))
    if plan.gpu_pool_capacity is not None:
        limits.append(("pool capacity", plan.gpu_pool_capacity))
    if not limits:
        return None
    name, gpu_count = min(limits, key=lambda item: item[1])
    return _GpuReplicaLimit(
        name, gpu_count, plan.tensor_parallel * plan.pipeline_parallel
    )


def _predictive_scale_up_allowed(
    plan: DeploymentPlan, constraints: SloConstraints | None
) -> bool:
    """Whether the pool and budget can accommodate one more replica."""
    limit = _scale_up_gpu_limit(plan, constraints)
    return limit is None or limit.replicas > plan.replicas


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
