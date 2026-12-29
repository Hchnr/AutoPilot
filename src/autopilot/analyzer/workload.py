"""Workload analyzer - analyzes traffic characteristics."""

import math
import statistics
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence

from autopilot.models.traffic import TrafficRecord, WorkloadSummary

# Assumed per-token service times used in concurrency estimation
# (Little's Law: L = λ × W). These numbers are not measured on any actual GPU,
# yet they directly determine estimated_concurrency, which in turn drives
# max_num_seqs in production configs via "concurrency × 1.5" (see
# candidate_generator). So the report must state them explicitly (the
# plan_reporter references both constants in "Estimated concurrency" and
# "Unverified Assumptions", keeping docs and implementation aligned).
ASSUMED_DECODE_MS_PER_TOKEN = 20.0
ASSUMED_PREFILL_MS_PER_TOKEN = 0.5

# RPS is divided by the observation span. When the span is under 1 second
# (including 0), the denominator is meaningless: dividing by a millisecond-
# scale span turns 2 requests into 2000 rps, and the real rate depends entirely
# on the export window chosen. In that case we fall back to a 1-second span
# and have WorkloadSummary.rps_span_unknown drive an explicit disclaimer in
# the report.
MIN_MEASURABLE_SPAN_MS = 1000


def _percentile(data: Sequence[float], p: float) -> float:
    """Compute a percentile."""
    if not data:
        return 0.0
    return _percentile_sorted(sorted(data), p)


def _percentile_sorted(sorted_data: Sequence[float], p: float) -> float:
    """Percentile over an already-sorted sequence (no re-sorting)."""
    idx = (p / 100.0) * (len(sorted_data) - 1)
    lower = int(idx)
    upper = min(lower + 1, len(sorted_data) - 1)
    frac = idx - lower
    return sorted_data[lower] * (1 - frac) + sorted_data[upper] * frac


def _max_window_rps(timestamps: list[int], window_ms: int) -> float:
    """Max RPS within a fixed-duration sliding window (requests in window / window duration).

    Implemented as a two-pointer sliding window: for each start index i, count
    the requests falling within [ts_i, ts_i + window_ms) and divide by the fixed
    window duration. Always dividing by the full window makes the metric
    insensitive to "isolated records at window edges" — it neither overestimates
    the peak like partial-span normalization does, nor systematically
    underestimates it. Complexity O(n log n) (sorting).
    """
    if not timestamps:
        return 0.0
    ts = sorted(timestamps)
    n = len(ts)
    window_s = window_ms / 1000.0
    right = 0
    peak = 0.0
    for left in range(n):
        while right < n and ts[right] < ts[left] + window_ms:
            right += 1
        count = right - left
        rps = count / window_s
        if rps > peak:
            peak = rps
    return peak


def _compute_rps(records: list[TrafficRecord], window_ms: int = 60_000) -> dict:
    """Compute RPS over time windows."""
    if not records:
        return {"avg_rps": 0.0, "peak_rps": 0.0, "burst_ratio": 1.0}

    timestamps = [r.timestamp_ms for r in records]
    min_ts = min(timestamps)
    max_ts = max(timestamps)
    duration_ms = max_ts - min_ts

    # RPS is unmeasurable when the span is under 1 second: dividing by a
    # millisecond-scale span turns 2 requests into 2000 rps, inflating capacity
    # requirements until "no feasible plan", while ops only sees "TTFT over
    # SLO, add cards / switch pools". Degrade to "record count / 1 second", the
    # same convention as a zero span, and let rps_span_unknown drive the
    # explicit disclaimer in the report.
    if duration_ms < MIN_MEASURABLE_SPAN_MS:
        return {
            "avg_rps": float(len(records)),
            "peak_rps": float(len(records)),
            "burst_ratio": 1.0,
        }

    duration_s = duration_ms / 1000.0
    avg_rps = len(records) / duration_s

    # When the observation span is shorter than one window (e.g. 30s of load
    # test data), using the full 60s as the denominator means requests within
    # a window never exceed the total, so peak would always fall below avg and
    # get floored by max(peak, avg) — burst_ratio would be pinned at 1.0 for any
    # short trace, wiping out the spike signal entirely (contradicting the
    # "10x traffic spike" input). Shrink the window to "a quarter of the
    # observation span" (at least 1s) so a short trace still has 4 comparable
    # windows; under uniform traffic each window holds a quarter of the
    # requests, peak still equals avg, and no artificial burst appears.
    duration_ms = max_ts - min_ts
    effective_window_ms = window_ms
    if duration_ms < window_ms:
        effective_window_ms = max(1000, duration_ms // 4)

    # Fixed-duration sliding-window peak, same convention as the docs
    # (requests in window / window duration)
    peak_rps = max(_max_window_rps(timestamps, effective_window_ms), avg_rps)
    burst_ratio = peak_rps / avg_rps if avg_rps > 0 else 1.0

    return {"avg_rps": avg_rps, "peak_rps": peak_rps, "burst_ratio": burst_ratio}


def _compute_time_pattern(
    records: list[TrafficRecord], window_ms: int = 300_000
) -> dict:
    """Detect traffic time patterns (peaks and valleys)."""
    if len(records) < 10:
        return {
            "has_time_pattern": False,
            "peak_window_rps": 0.0,
            "valley_window_rps": 0.0,
        }

    timestamps = [r.timestamp_ms for r in records]
    min_ts = min(timestamps)
    max_ts = max(timestamps)

    counts: defaultdict[int, int] = defaultdict(int)
    for ts in timestamps:
        counts[ts // window_ms] += 1

    window_s = window_ms / 1000.0
    # Only use buckets fully covered by [min_ts, max_ts], so leading/trailing
    # partial buckets aren't misread as "valleys". Every bucket id in the range
    # must be enumerated (defaultdict only materializes non-empty buckets):
    # a fully idle window in the middle (0 requests) is a real observation
    # (0 RPS), not missing data — dropping it would misclassify traffic with
    # downtime holes as "not enough samples, no time pattern". There was also
    # an early guard "return if non-empty buckets < 3", which likewise fired
    # for "two bursts + a fully idle stretch in between": 2 non-empty buckets
    # were directly judged "no time pattern" even though the range already
    # contained 4 complete windows (3 of them 0-RPS idle).
    rps_values = [
        counts.get(bucket_id, 0) / window_s
        for bucket_id in range(min_ts // window_ms, max_ts // window_ms + 1)
        if bucket_id * window_ms >= min_ts
        and (bucket_id + 1) * window_ms <= max_ts
    ]
    if len(rps_values) < 3:
        # Fewer than 3 complete windows: not enough samples to reliably
        # judge peaks and valleys, so declare no time pattern. An earlier
        # version fell back to all buckets here, but leading/trailing partial
        # buckets naturally hold fewer requests and were taken as valleys,
        # making uniform traffic across window boundaries look like it had
        # clear peaks and valleys (peak vs valley up to 10x apart, purely a
        # bucketing-boundary artifact), so no fallback.
        return {
            "has_time_pattern": False,
            "peak_window_rps": 0.0,
            "valley_window_rps": 0.0,
        }
    peak_rps = max(rps_values)
    valley_rps = min(rps_values)
    mean_rps = statistics.mean(rps_values)

    # If the peak-valley difference exceeds 50% of the mean, call it a time pattern.
    # But the absolute difference must also clear the quantization floor of
    # "1 record": uniformly spaced traffic bucketed by full windows differs
    # by at most 1 record per bucket (floor/ceil rounding), which is a large
    # share of the mean at low volume, misclassifying perfectly uniform
    # traffic as having obvious peaks and valleys. Differences below 1.0
    # records are bucketing artifacts.
    threshold = max(mean_rps * 0.5, 1.0 / window_s)
    has_pattern = (peak_rps - valley_rps) > threshold and not math.isclose(
        peak_rps - valley_rps,
        threshold,
        rel_tol=1e-12,
        abs_tol=1e-15,
    )

    return {
        "has_time_pattern": has_pattern,
        "peak_window_rps": peak_rps,
        "valley_window_rps": valley_rps,
    }


def analyze_workload(
    records: list[TrafficRecord], *, context_window_tokens: int | None = None
) -> WorkloadSummary:
    """Analyze traffic characteristics and produce a WorkloadSummary."""
    if not records:
        raise ValueError("traffic records are empty; nothing to analyze")

    # Token length distribution. Each series is sorted once and reused for
    # all three percentiles (the naive version re-sorted per percentile —
    # 6 sorts instead of 2 — which dominated analyze_workload on large traces).
    input_tokens = sorted(r.input_tokens for r in records)
    output_tokens = sorted(r.output_tokens for r in records)
    context_tokens = sorted(r.input_tokens + r.output_tokens for r in records)
    timestamps = [r.timestamp_ms for r in records]

    # RPS
    rps_info = _compute_rps(records)
    # Observation span: under 1 second (including 0 when all records share a
    # timestamp) _compute_rps degrades to "record count / 1 second". That
    # assumption reads N same-moment requests as N rps and 2 requests 1ms apart
    # as 2 rps (not 2000 rps); it must be declared explicitly in the output
    # (see WorkloadSummary.rps_span_unknown).
    span_ms = max(timestamps) - min(timestamps)

    # Prefix reuse
    total_requests = len(records)
    requests_with_prefix = sum(1 for r in records if r.prefix_id)
    unique_prefixes = len(set(r.prefix_id for r in records if r.prefix_id))
    prefix_reuse_rate = 0.0
    if requests_with_prefix > 0:
        # Reuse rate = 1 - (unique / total_with_prefix); higher means more reuse
        prefix_reuse_rate = 1.0 - (unique_prefixes / requests_with_prefix)

    # Concurrency estimation (Little's Law: L = λ * W)
    avg_input = statistics.mean(input_tokens)
    avg_output = statistics.mean(output_tokens)
    # Assume processing time ≈ output_tokens * ASSUMED_DECODE_MS_PER_TOKEN
    # + input_tokens * ASSUMED_PREFILL_MS_PER_TOKEN (not measured on the actual GPU)
    estimated_processing_time_s = (
        avg_output * (ASSUMED_DECODE_MS_PER_TOKEN / 1000.0)
        + avg_input * (ASSUMED_PREFILL_MS_PER_TOKEN / 1000.0)
    )
    estimated_concurrency = rps_info["avg_rps"] * estimated_processing_time_s
    # The same estimate at peak scale: latency/SLO decisions use it. SLO
    # commitments cover requests at peak moments, and capacity headroom is
    # already computed from peak_rps; if latency used average concurrency,
    # TTFT would be systematically underestimated by burst_ratio under
    # bursty traffic, recommending "peak surely exceeds SLO" plans as
    # "within SLO".
    peak_concurrency = rps_info["peak_rps"] * estimated_processing_time_s

    # Workload classification
    avg_io_ratio = avg_input / max(avg_output, 1)
    is_prefill_heavy = avg_io_ratio > 3.0  # input is 3x or more of output

    interactive_count = sum(1 for r in records if r.priority == "interactive")
    is_latency_sensitive = interactive_count / total_requests > 0.5

    # Time pattern
    time_pattern = _compute_time_pattern(records)

    return WorkloadSummary(
        input_tokens_p50=_percentile_sorted(input_tokens, 50),
        input_tokens_p90=_percentile_sorted(input_tokens, 90),
        input_tokens_p99=_percentile_sorted(input_tokens, 99),
        output_tokens_p50=_percentile_sorted(output_tokens, 50),
        output_tokens_p90=_percentile_sorted(output_tokens, 90),
        output_tokens_p99=_percentile_sorted(output_tokens, 99),
        context_tokens_p99=_percentile_sorted(context_tokens, 99),
        context_window_tokens=context_window_tokens,
        over_context_window_requests=(
            total_requests - bisect_right(context_tokens, context_window_tokens)
            if context_window_tokens is not None
            else None
        ),
        avg_rps=rps_info["avg_rps"],
        peak_rps=rps_info["peak_rps"],
        burst_ratio=rps_info["burst_ratio"],
        rps_span_unknown=span_ms < MIN_MEASURABLE_SPAN_MS,
        prefix_reuse_rate=prefix_reuse_rate,
        total_requests=total_requests,
        requests_with_prefix=requests_with_prefix,
        estimated_concurrency=estimated_concurrency,
        peak_concurrency=peak_concurrency,
        is_prefill_heavy=is_prefill_heavy,
        is_latency_sensitive=is_latency_sensitive,
        has_time_pattern=time_pattern["has_time_pattern"],
        peak_window_rps=time_pattern["peak_window_rps"],
        valley_window_rps=time_pattern["valley_window_rps"],
    )
