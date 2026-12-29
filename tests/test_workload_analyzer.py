"""Workload analyzer tests."""

import pytest

from autopilot.analyzer.workload import (
    ASSUMED_DECODE_MS_PER_TOKEN,
    ASSUMED_PREFILL_MS_PER_TOKEN,
    _compute_rps,
    _compute_time_pattern,
    _max_window_rps,
    _percentile,
    analyze_workload,
)
from autopilot.models.traffic import TrafficRecord


def _make_records(
    count: int = 100,
    input_range=(500, 2000),
    output_range=(100, 500),
    prefix_ids=None,
    priority="interactive",
    burst=False,
) -> list[TrafficRecord]:
    """Generate test traffic data."""
    import random

    random.seed(42)
    base_ts = 1719100800000
    records = []
    for i in range(count):
        if burst and i < count // 5:
            ts = base_ts + random.randint(0, 60_000)  # 20% concentrated in 1 minute
        else:
            ts = base_ts + random.randint(0, 3_600_000)  # spread over 1 hour
        records.append(
            TrafficRecord(
                timestamp_ms=ts,
                input_tokens=random.randint(*input_range),
                output_tokens=random.randint(*output_range),
                prefix_id=random.choice(prefix_ids) if prefix_ids else None,
                priority=priority,
            )
        )
    return records


class TestWorkloadAnalyzer:
    """Workload analyzer test suite."""

    def test_token_distribution(self):
        """Verify token length distribution computation."""
        records = _make_records(100, input_range=(1000, 3000), output_range=(200, 600))
        result = analyze_workload(records)

        assert result.input_tokens_p50 > 0
        assert result.input_tokens_p90 >= result.input_tokens_p50
        assert result.input_tokens_p99 >= result.input_tokens_p90
        assert result.output_tokens_p50 > 0
        assert result.output_tokens_p90 >= result.output_tokens_p50

    def test_context_analyzes_paired_lengths_and_inclusive_window(self):
        records = [
            TrafficRecord(timestamp_ms=i * 1_000, input_tokens=p, output_tokens=q)
            for i, (p, q) in enumerate([(3000, 1096), (1096, 3000), (4097, 0)])
        ]
        summary = analyze_workload(records, context_window_tokens=4096)
        assert summary.context_tokens_p99 == pytest.approx(4096.98)
        assert summary.over_context_window_requests == 1
        assert analyze_workload(records).over_context_window_requests is None

    def test_rps_calculation(self):
        """Verify RPS computation."""
        records = _make_records(200)
        result = analyze_workload(records)

        assert result.avg_rps > 0
        assert result.peak_rps >= result.avg_rps
        assert result.burst_ratio >= 1.0

    def test_burst_detection(self):
        """Verify bursty traffic detection."""
        steady_records = _make_records(200, burst=False)
        bursty_records = _make_records(200, burst=True)

        steady_result = analyze_workload(steady_records)
        bursty_result = analyze_workload(bursty_records)

        assert bursty_result.burst_ratio > steady_result.burst_ratio

    def test_boundary_aligned_timestamps_no_explosion(self):
        """Verify: timestamps landing exactly on window boundaries (last bucket span=0) don't blow up peak_rps.

        Regression: the last bucket's span was previously clamped to 1e-6s,
        producing peak_rps≈1e6 and burst_ratio≈5e7.
        """
        records = [
            TrafficRecord(
                timestamp_ms=i * 60_000,
                input_tokens=100,
                output_tokens=50,
                priority="interactive",
            )
            for i in range(10)
        ]
        result = analyze_workload(records)
        # 1 record per 60s window ≈ 0.0167 RPS; the peak/valley ratio should be a bounded single digit
        assert result.peak_rps < 1.0
        assert result.burst_ratio < 100.0

    def test_stray_trailing_record_no_peak_explosion(self):
        """Verify: a stray trailing record at a window edge doesn't explode peak_rps.

        Regression: the early implementation normalized by "actual span
        within the bucket"; with a single isolated record at the end the span
        was only 1ms, pushing peak_rps to ~1000 and burst_ratio into the
        hundreds, which then inflated downstream capacity requirements.
        Switching to the fixed-window-duration convention should remove
        that sensitivity entirely.
        """
        records = [
            TrafficRecord(
                timestamp_ms=i * 100,
                input_tokens=100,
                output_tokens=50,
                priority="interactive",
            )
            for i in range(100)
        ]
        # Append one isolated record 1ms past the 60s boundary
        records.append(
            TrafficRecord(
                timestamp_ms=60_001,
                input_tokens=100,
                output_tokens=50,
                priority="interactive",
            )
        )
        result = analyze_workload(records)
        # 100 records within 10s (≈10 RPS) + 1 isolated record; the peak must not run away because of it
        assert result.peak_rps < 20.0
        assert result.burst_ratio < 20.0

    def test_short_trace_burst_is_detected(self):
        """Verify: bursts are still detected when the observation span is shorter than one window (e.g. a 30s load test).

        Regression: the denominator was previously fixed at 60s, so for 30s
        data requests within a window never exceeded the total, peak always
        fell below avg and was floored by max(peak, avg) — burst_ratio was
        pinned at 1.0 for any short trace, giving "10x traffic in the first
        10% of time" the same result as a fully uniform trace, silently
        cancelling downstream burst headroom. Short traces now use
        "duration / 4" as the window.
        """
        # 300 requests: uniformly spread over 30s vs crammed into the first 10%
        uniform = [
            TrafficRecord(
                timestamp_ms=int(i / 300 * 30_000), input_tokens=500, output_tokens=100
            )
            for i in range(300)
        ]
        spiky = [
            TrafficRecord(
                timestamp_ms=int((i / 300) ** 10 * 30_000),
                input_tokens=500,
                output_tokens=100,
            )
            for i in range(300)
        ]
        uniform_result = analyze_workload(uniform)
        spiky_result = analyze_workload(spiky)

        # Uniform traffic must not gain a burst from the smaller window
        assert uniform_result.burst_ratio < 1.2
        assert spiky_result.burst_ratio > 2.0
        assert spiky_result.peak_rps > uniform_result.peak_rps * 2

    def test_long_trace_keeps_one_minute_window(self):
        """Verify: the window convention is unchanged for spans ≥ 60s (still normalized by the full 60s)."""
        # 600 requests uniformly over 600s = 1 RPS; a 60s sliding window holds ~60 requests ≈ 1 RPS
        records = [
            TrafficRecord(timestamp_ms=i * 1_000, input_tokens=100, output_tokens=50)
            for i in range(600)
        ]
        result = analyze_workload(records)
        assert result.avg_rps == pytest.approx(1.0, rel=1e-2)
        assert result.peak_rps == pytest.approx(1.0, rel=0.05)
        assert result.burst_ratio < 1.1

    def test_time_pattern_detects_peak(self):
        """Verify: traffic with clear peaks and valleys is detected, with consistent peak/valley conventions."""
        records = []
        # Dense first 5 minutes (600 records), sparse last 55 minutes (300 records)
        records += [
            TrafficRecord(timestamp_ms=i * 500, input_tokens=100, output_tokens=50)
            for i in range(600)
        ]
        records += [
            TrafficRecord(
                timestamp_ms=300_000 + i * 11_000, input_tokens=100, output_tokens=50
            )
            for i in range(300)
        ]
        result = analyze_workload(records)
        assert result.has_time_pattern is True
        assert result.peak_window_rps > result.valley_window_rps

    def test_time_pattern_empty_middle_bucket_detected(self):
        """Regression: a fully idle window in the middle (0 requests) is a real observation, not missing data.

        defaultdict only materializes non-empty buckets; the early
        implementation iterated ``buckets.items()``, dropping entire
        zero-count buckets inside the fully covered range, so traffic with
        downtime holes was misjudged as "not enough samples, no time pattern".
        """
        W = 300_000
        base = (1_700_000_000_000 // W) * W  # bucket-aligned start
        records = []
        for bucket, n in enumerate((10, 0, 10)):
            for i in range(n):
                records.append(
                    TrafficRecord(
                        timestamp_ms=base + bucket * W + i * 1000,
                        input_tokens=100,
                        output_tokens=50,
                    )
                )
        # Append one record at the start of the next bucket so bucket 2 counts as fully covered
        records.append(
            TrafficRecord(
                timestamp_ms=base + 3 * W, input_tokens=100, output_tokens=50
            )
        )
        result = _compute_time_pattern(records)
        assert result["has_time_pattern"] is True
        assert result["valley_window_rps"] == 0.0

    def test_time_pattern_two_bursts_with_idle_gap_detected(self):
        """Regression: two bursts with a fully idle stretch in between have only 2 non-empty buckets but enough complete windows.

        12 requests at 10:00 and 12 at 10:20, with 3 idle 5-minute windows in
        between (0 RPS). The early guard ``if len(buckets) < 3`` looked only at
        non-empty buckets (=2) and returned "no time pattern" immediately,
        contradicting the adjacent "idle windows are real observations"
        comment: the fully covered 10:00-10:20 range has 4 complete windows
        (12, 0, 0, 0), a clear peak-valley difference.
        """
        W = 300_000
        base = (1_700_000_000_000 // W) * W
        records = []
        for bucket in (0, 4):
            for i in range(12):
                records.append(
                    TrafficRecord(
                        timestamp_ms=base + bucket * W + i * 1000,
                        input_tokens=100,
                        output_tokens=50,
                    )
                )
        result = _compute_time_pattern(records)
        assert result["has_time_pattern"] is True
        assert result["valley_window_rps"] == 0.0
        assert result["peak_window_rps"] == pytest.approx(12 / 300.0)

    def test_time_pattern_insufficient_complete_windows_still_skipped(self):
        """Counter-case: fewer than 3 complete windows must still not report a time pattern (no loosening after removing the guard)."""
        W = 300_000
        base = (1_700_000_000_000 // W) * W
        records = []
        # Only bucket 0 is fully covered (bucket 1 is partially covered at the end, excluded)
        for bucket in (0, 1):
            for i in range(12):
                records.append(
                    TrafficRecord(
                        timestamp_ms=base + bucket * W + i * 1000,
                        input_tokens=100,
                        output_tokens=50,
                    )
                )
        result = _compute_time_pattern(records)
        assert result["has_time_pattern"] is False
        assert result["peak_window_rps"] == 0.0
        assert result["valley_window_rps"] == 0.0

    def test_time_pattern_partial_bucket_not_valley(self):
        """Verify: leading/trailing partial buckets aren't misjudged as valleys (after switching to absolute alignment + fixed window duration)."""
        # Uniformly spread over 40 minutes, spanning 8 complete 5-minute buckets (no partial buckets)
        records = [
            TrafficRecord(timestamp_ms=i * 30_000, input_tokens=100, output_tokens=50)
            for i in range(80)
        ]
        result = analyze_workload(records)
        # Uniform traffic must not be classified as having a time pattern
        assert result.has_time_pattern is False

    def test_time_pattern_uniform_across_boundary_not_detected(self):
        """Regression: uniform traffic crossing window boundaries with fewer than 3 complete windows must not be misreported as a time pattern.

        The early version fell back to all buckets (including leading/trailing
        partial ones) when "complete windows < 3". Uniform traffic landing near
        a window boundary makes leading/trailing partial buckets naturally
        hold fewer requests, so they were taken as valleys, putting peak and
        valley up to 10x apart and misclassifying **perfectly uniform** traffic
        as having obvious peaks and valleys.
        """
        wm = 300_000
        n = 22
        lo = int(0.9 * wm)  # start late in bucket 0, creating partial buckets on both ends
        hi = int(3.1 * wm)
        step = (hi - lo) / (n - 1)
        records = [
            TrafficRecord(
                timestamp_ms=int(lo + i * step), input_tokens=100, output_tokens=50
            )
            for i in range(n)
        ]
        result = analyze_workload(records)
        assert result.has_time_pattern is False
        assert result.peak_window_rps == 0.0
        assert result.valley_window_rps == 0.0

    def test_time_pattern_low_volume_uniform_not_detected(self):
        """Regression: whole-window count differences (at most 1 record) in low-volume uniform traffic must not be misjudged as peaks/valleys.

        Uniformly spaced requests bucketed by full windows differ by at most
        1 record per bucket (rounding error). At low volume that 1-record
        difference is a large share of the mean (e.g. 1 vs 2 -> 100% relative
        difference), misreporting **perfectly uniform** traffic as a time
        pattern. Absolute differences below 1 record are bucketing
        quantization artifacts and should be classified as no time pattern.
        """
        # 20 records spread over 1 hour (12 five-minute windows), each bucket holding only 1-2 records
        n = 20
        span = 3_600_000
        base = 1_700_000_000_000
        records = [
            TrafficRecord(
                timestamp_ms=base + int(i * span / (n - 1)),
                input_tokens=500,
                output_tokens=200,
            )
            for i in range(n)
        ]
        result = analyze_workload(records)
        assert result.has_time_pattern is False

    def test_prefix_reuse_high(self):
        """Verify high prefix reuse rate."""
        # All requests use the same prefix
        records = _make_records(100, prefix_ids=["shared-prefix"])
        result = analyze_workload(records)

        # 1 unique / 100 total_with_prefix = 0.99 reuse
        assert result.prefix_reuse_rate > 0.9
        assert result.requests_with_prefix == 100

    def test_prefix_reuse_low(self):
        """Verify low prefix reuse rate."""
        # Each request uses a unique prefix
        records = []
        for i in range(100):
            records.append(
                TrafficRecord(
                    timestamp_ms=1719100800000 + i * 1000,
                    input_tokens=1000,
                    output_tokens=200,
                    prefix_id=f"unique-{i}",
                )
            )
        result = analyze_workload(records)
        # 100 unique / 100 total = 0.0 reuse rate
        assert result.prefix_reuse_rate == 0.0

    def test_prefix_reuse_none(self):
        """Verify behavior when there is no prefix."""
        records = _make_records(100, prefix_ids=None)
        result = analyze_workload(records)
        assert result.prefix_reuse_rate == 0.0
        assert result.requests_with_prefix == 0

    def test_workload_classification_prefill_heavy(self):
        """Verify prefill-heavy classification."""
        records = _make_records(100, input_range=(5000, 10000), output_range=(100, 200))
        result = analyze_workload(records)
        assert result.is_prefill_heavy is True

    def test_workload_classification_decode_heavy(self):
        """Verify decode-heavy classification."""
        records = _make_records(100, input_range=(100, 300), output_range=(1000, 3000))
        result = analyze_workload(records)
        assert result.is_prefill_heavy is False

    def test_latency_sensitive(self):
        """Verify latency-sensitive classification."""
        records = _make_records(100, priority="interactive")
        result = analyze_workload(records)
        assert result.is_latency_sensitive is True

        records = _make_records(100, priority="batch")
        result = analyze_workload(records)
        assert result.is_latency_sensitive is False

    def test_concurrency_estimation(self):
        """Verify concurrency estimation."""
        records = _make_records(200)
        result = analyze_workload(records)
        assert result.estimated_concurrency > 0

    def test_concurrency_uses_documented_per_token_serving_time(self):
        """Verify: concurrency estimation is reproducible from the formula — it is directly determined by the "per-token service time" assumption.

        That assumption determines both the report's Estimated concurrency and,
        via "concurrency × 1.5", max_num_seqs in production configs, so it must be
        reproducible exactly from the constants or docs and implementation drift.
        """
        records = [
            TrafficRecord(
                timestamp_ms=1719100800000 + i * 1000,
                input_tokens=1000,
                output_tokens=100,
            )
            for i in range(10)
        ]
        result = analyze_workload(records)
        expected_s = (
            ASSUMED_DECODE_MS_PER_TOKEN * 100 + ASSUMED_PREFILL_MS_PER_TOKEN * 1000
        ) / 1000.0
        assert result.estimated_concurrency == pytest.approx(
            result.avg_rps * expected_s, rel=1e-9
        )
        # These two values are what docs and the report promise externally;
        # changing them requires syncing report and docs
        assert ASSUMED_DECODE_MS_PER_TOKEN == 20.0
        assert ASSUMED_PREFILL_MS_PER_TOKEN == 0.5

    def test_empty_records_raises(self):
        """Verify empty records raise."""
        with pytest.raises(ValueError):
            analyze_workload([])


class TestDegenerateInputs:
    """Degenerate-input branches: empty data / zero duration and other extreme inputs must not crash and must stay semantically sensible."""

    def test_empty_helpers_return_zero(self):
        """Internal helpers return neutral values on empty data."""
        assert _percentile([], 50) == 0.0
        assert _max_window_rps([], 60_000) == 0.0
        assert _compute_rps([]) == {
            "avg_rps": 0.0,
            "peak_rps": 0.0,
            "burst_ratio": 1.0,
        }
        assert _compute_time_pattern([]) == {
            "has_time_pattern": False,
            "peak_window_rps": 0.0,
            "valley_window_rps": 0.0,
        }

    def test_all_same_timestamp_zero_duration(self):
        """All records sharing one timestamp (zero span) must not divide by zero; degrade to per-record counting.

        The duration_s <= 0 branch sets both avg/peak to the record count
        (equivalent to a 1-second convention), with burst_ratio 1 (no burst
        evidence).
        """
        records = [
            TrafficRecord(timestamp_ms=1719100800000, input_tokens=100, output_tokens=50)
            for _ in range(10)
        ]
        result = _compute_rps(records)
        assert result["avg_rps"] == 10.0
        assert result["peak_rps"] == 10.0
        assert result["burst_ratio"] == 1.0

    def test_same_timestamp_full_analysis(self):
        """Same-timestamp traffic must survive the full analyze_workload with bounded fields."""
        records = [
            TrafficRecord(timestamp_ms=1719100800000, input_tokens=100, output_tokens=50)
            for _ in range(10)
        ]
        result = analyze_workload(records)
        assert result.avg_rps == 10.0
        assert result.burst_ratio == 1.0
        assert result.has_time_pattern is False

    def test_sub_second_span_is_not_treated_as_measured_rps(self):
        """Regression: a millisecond-scale span turns 2 requests into 2000 rps.

        A trace with a 1ms span converted to 2000 RPS by the measured
        convention, so the plan judged every combo "TTFT over SLO" and finally
        reported "no feasible deployment plan; add cards / switch pools" —
        the real cause was just a too-short trace where RPS is unmeasurable.
        Spans under 1 second should degrade the same way as a zero span:
        "record count / 1 second" plus rps_span_unknown.
        """
        two_ms = [
            TrafficRecord(
                timestamp_ms=1719100800000 + i, input_tokens=100, output_tokens=50
            )
            for i in range(2)
        ]
        summary = analyze_workload(two_ms)
        assert summary.avg_rps == 2.0  # not 2000.0
        assert summary.peak_rps == 2.0
        assert summary.burst_ratio == 1.0
        assert summary.rps_span_unknown is True

        # Span exactly 1 second: measurable, converted from measurement
        # (2 records / 1 s = 2 rps) and not flagged
        one_s = [
            TrafficRecord(
                timestamp_ms=1719100800000 + i * 1000,
                input_tokens=100,
                output_tokens=50,
            )
            for i in range(2)
        ]
        measured = analyze_workload(one_s)
        assert measured.avg_rps == 2.0
        assert measured.rps_span_unknown is False

    def test_zero_span_marks_rps_as_assumed(self):
        """With a zero observation span, RPS is the "record count / 1 second" assumption and must be flagged rps_span_unknown.

        The flag drives the ⚠️ disclaimer in the report: without it, 10
        same-moment requests would be treated as a measured 10 rps, severely
        overestimating capacity/cost when the real span is longer.
        """
        same_ts = [
            TrafficRecord(timestamp_ms=1719100800000, input_tokens=100, output_tokens=50)
            for _ in range(10)
        ]
        assert analyze_workload(same_ts).rps_span_unknown is True

        # A single record likewise has no measurable span
        single = [TrafficRecord(timestamp_ms=1719100800000, input_tokens=100, output_tokens=50)]
        assert analyze_workload(single).rps_span_unknown is True

        # With any positive span, RPS is measured and must not be misflagged
        spread = [
            TrafficRecord(timestamp_ms=1719100800000 + i * 60_000, input_tokens=100, output_tokens=50)
            for i in range(10)
        ]
        assert analyze_workload(spread).rps_span_unknown is False

    def test_time_pattern_exact_half_mean_boundary_stays_false(self):
        """Regression: a peak-valley difference exactly equal to 50% of the mean must not be misreported as a time pattern by floating-point noise.

        Three complete 300s buckets with counts (5, 5, 8): peak-valley = 3/300,
        mean*0.5 = (18/300/3)*0.5 = 3/300 — mathematically "equal", not "over".
        But 8/300 - 5/300 and (18/300)/6 differ by one ULP in floating point, so
        a strict `>` misjudges.
        """
        base = 1719100800000  # exactly aligned with a 300s window boundary
        records = []
        for bucket, count in enumerate((5, 5, 8)):
            for i in range(count):
                records.append(
                    TrafficRecord(
                        timestamp_ms=base + bucket * 300_000 + i * 1000,
                        input_tokens=100,
                        output_tokens=50,
                    )
                )
        # One record at the start of the next window pushes max_ts to where the
        # third bucket fully ends (that bucket itself is incomplete)
        records.append(
            TrafficRecord(timestamp_ms=base + 900_000, input_tokens=100, output_tokens=50)
        )
        result = _compute_time_pattern(records)
        assert result["peak_window_rps"] == pytest.approx(8 / 300.0)
        assert result["valley_window_rps"] == pytest.approx(5 / 300.0)
        assert result["has_time_pattern"] is False

        # Control: raise the peak to (5, 5, 9); the peak-valley difference then
        # truly exceeds the 50% threshold and must be a time pattern
        above = [
            record
            for record in records
            if record.timestamp_ms < base + 2 * 300_000
            or record.timestamp_ms >= base + 900_000
        ]
        above.extend(
            TrafficRecord(
                timestamp_ms=base + 2 * 300_000 + i * 1000,
                input_tokens=100,
                output_tokens=50,
            )
            for i in range(9)
        )
        assert _compute_time_pattern(above)["has_time_pattern"] is True

    def test_time_pattern_below_min_records(self):
        """No time-pattern detection below 10 records; peaks and valleys zeroed."""
        records = [
            TrafficRecord(timestamp_ms=1719100800000 + i * 1000, input_tokens=100, output_tokens=50)
            for i in range(5)
        ]
        assert _compute_time_pattern(records)["has_time_pattern"] is False

    def test_percentile_interpolation(self):
        """Percentile interpolation: linear interpolation at the single- and two-element boundaries is correct."""
        assert _percentile([5.0], 50) == 5.0
        assert _percentile([0.0, 10.0], 50) == 5.0
        assert _percentile([0.0, 10.0], 100) == 10.0

    def test_peak_concurrency_uses_peak_rps(self):
        """Regression: peak concurrency uses the same formula as average concurrency, just with avg_rps swapped for peak_rps.

        Latency/SLO decisions use peak-scale concurrency (SLO commitments
        cover requests at peak moments), while capacity headroom is already
        computed from peak_rps; both must share the same convention, otherwise
        TTFT under bursty traffic is underestimated by burst_ratio and
        "peak surely exceeds SLO" plans get recommended as "within SLO".
        """
        base = 1719100800000
        # 100 records within the first 10 seconds; the last record stretches the
        # span to ~20 minutes: low avg, high 60s-window peak
        records = [
            TrafficRecord(timestamp_ms=base + i * 100, input_tokens=1000, output_tokens=100)
            for i in range(100)
        ]
        records.append(
            TrafficRecord(timestamp_ms=base + 1_190_000, input_tokens=1000, output_tokens=100)
        )
        result = analyze_workload(records)
        processing_s = (
            ASSUMED_DECODE_MS_PER_TOKEN * 100 + ASSUMED_PREFILL_MS_PER_TOKEN * 1000
        ) / 1000.0

        assert result.peak_concurrency == pytest.approx(
            result.peak_rps * processing_s, rel=1e-9
        )
        assert result.estimated_concurrency == pytest.approx(
            result.avg_rps * processing_s, rel=1e-9
        )
        # Under bursty shape, peak concurrency must clearly exceed average
        assert result.peak_concurrency > result.estimated_concurrency * 1.5

    def test_uniform_traffic_peak_and_average_concurrency_agree(self):
        """Counter-case: peak concurrency must not fall below average concurrency (otherwise the SLO decision gets relaxed)."""
        for records in (_make_records(200), _make_records(50)):
            result = analyze_workload(records)
            assert result.peak_concurrency >= result.estimated_concurrency
