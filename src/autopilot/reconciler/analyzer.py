"""Telemetry analyzer - analyzes live metric trends."""

import math
from collections.abc import Callable, Sequence

from autopilot.models.telemetry import TelemetryRecord
from autopilot.reconciler.state import WINDOW_SECONDS, window_index

# Trends are compared via the mean of the first and second halves; with too few
# samples the comparison is meaningless (with 1 window you cannot even split
# into halves; with 2 windows each half has a single point, so any jitter reads
# as a trend). In that case the report must say "unknown" instead of giving a
# deceptively confident "stable".
MIN_TREND_SAMPLES = 3


def analyze_telemetry(
    records: list[TelemetryRecord], window_seconds: int = WINDOW_SECONDS
) -> dict:
    """Analyze telemetry data and produce a trend summary.

    Returns:
        A summary dict with per-metric trends and violations.
    """
    if not records:
        return {"status": "no_data", "windows": 0}

    n = len(records)

    # Per-metric series
    ttft_values = [r.p95_ttft_ms for r in records]
    itl_values = [r.p95_itl_ms for r in records if r.itl_quality == "measured"]
    gpu_util_values = [r.gpu_utilization for r in records]
    kv_util_values = [r.kv_cache_utilization for r in records]
    request_rates = [r.request_rate for r in records]
    queue_depths = [float(r.queue_depth) for r in records]
    error_rates = [r.error_rate for r in records]
    oom_counts = [r.oom_count for r in records]

    summary = {
        "status": "analyzed",
        "windows": n,
        "ttft": {
            "values": ttft_values,
            "avg": sum(ttft_values) / n,
            "max": max(ttft_values),
            "min": min(ttft_values),
            "trend": _trend(ttft_values),
        },
        "gpu_utilization": {
            "values": gpu_util_values,
            "avg": sum(gpu_util_values) / n,
            "max": max(gpu_util_values),
            "min": min(gpu_util_values),
        },
        "kv_cache_utilization": {
            "values": kv_util_values,
            "avg": sum(kv_util_values) / n,
            "max": max(kv_util_values),
            "min": min(kv_util_values),
        },
        "request_rate": {
            "values": request_rates,
            "avg": sum(request_rates) / n,
            "max": max(request_rates),
        },
        "queue_depth": {
            "values": queue_depths,
            "avg": sum(queue_depths) / n,
            "max": max(queue_depths),
            "trend": _trend(queue_depths),
        },
        "errors": {
            "total_oom": sum(oom_counts),
            "last_oom_index": _last_index(oom_counts, lambda v: v > 0),
            "windows_since_last_oom": _windows_since_last_oom(
                records, oom_counts, window_seconds
            ),
            "avg_error_rate": sum(error_rates) / n,
            "max_error_rate": max(error_rates),
        },
    }
    if itl_values:
        summary["itl"] = {
            "values": itl_values,
            "avg": sum(itl_values) / len(itl_values),
            "max": max(itl_values),
            "min": min(itl_values),
            "trend": _trend(itl_values),
            **({"measured_windows": len(itl_values)} if len(itl_values) < n else {}),
        }
    recent = records[-5:]
    unverified = [r.itl_quality for r in recent if r.itl_quality != "measured"]
    if unverified:
        summary["itl_quality_unverified"] = {
            "recent_windows": len(recent),
            "unverified_windows": len(unverified),
            "latest_quality": records[-1].itl_quality,
        }
    return summary


def _last_index(values: Sequence[float], predicate: Callable[[float], bool]) -> int | None:
    """Return the index of the last window satisfying the predicate; None if none does."""
    for index in range(len(values) - 1, -1, -1):
        if predicate(values[index]):
            return index
    return None


def _windows_since_last_oom(
    records: Sequence[TelemetryRecord],
    oom_counts: Sequence[int],
    window_seconds: int = WINDOW_SECONDS,
) -> int | None:
    """Return the **number of windows** since the last OOM (current window = 0);
    None if no OOM ever occurred.

    Must be computed by window index (time), not by record count: telemetry
    allows missing windows (collection outages / dropped export lines), and
    decision_engine's "consecutive violations" logic already counts
    consecutiveness by window index. Counting records turns the missing gap
    into 0 -- observed case: after one OOM, 46 windows were missing followed by
    2 clean windows, yet the report still said "last one 5 windows ago"
    ("2 events in the last 5 windows"), leaving operators unable to tell
    whether that OOM happened just now or hours ago.
    """
    index = _last_index(list(oom_counts), lambda v: v > 0)
    if index is None:
        return None
    return window_index(
        records[-1].timestamp, window_seconds
    ) - window_index(records[index].timestamp, window_seconds)



def _trend(values: list[float]) -> str:
    """Simple trend detection; returns ``unknown`` when there are too few samples."""
    if len(values) < MIN_TREND_SAMPLES:
        return "unknown"
    first_half = sum(values[: len(values) // 2]) / (len(values) // 2)
    second_half = sum(values[len(values) // 2 :]) / (len(values) - len(values) // 2)
    # A zero baseline makes the ratio meaningless: treat any nonzero value in
    # the second half as increasing (e.g. queue depth growing from 0 to a
    # positive number was previously misjudged as stable)
    if first_half <= 0:
        return "increasing" if second_half > 0 else "stable"
    ratio = second_half / first_half
    # Both half-means go through floating-point sum/divide, so the ratio can
    # differ from the threshold by ~1e-16 (e.g. first-half mean 2.0, second-half
    # 2.3: mathematically exactly 1.15, floating-point computes
    # 1.1500000000000001). A strict comparison would falsely classify "exactly
    # at the threshold" as a trend change, and trend is consumed by the decision
    # engine (a rising queue changes the scale-up exit), so treat equality
    # (within floating-point error) as stable.
    if ratio > 1.15 and not math.isclose(ratio, 1.15, rel_tol=1e-12, abs_tol=1e-15):
        return "increasing"
    elif ratio < 0.85 and not math.isclose(ratio, 0.85, rel_tol=1e-12, abs_tol=1e-15):
        return "decreasing"
    return "stable"
