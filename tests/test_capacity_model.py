"""Unit tests for per-replica capacity estimation and target sizing."""

import pytest

from autopilot.analyzer.capacity import (
    CapacityEstimate,
    CapacityObservation,
    estimate_per_replica_capacity,
    target_replicas_for_rate,
)


def _obs(replicas, rate, ttft=500.0, queue=0):
    return CapacityObservation(
        replicas=replicas,
        request_rate=rate,
        p95_ttft_ms=ttft,
        queue_depth=queue,
    )


class TestEstimatePerReplicaCapacity:
    def test_uses_median_of_stable_windows(self):
        observations = [
            _obs(2, 20.0),  # 10 rps/replica
            _obs(2, 24.0),  # 12
            _obs(4, 52.0),  # 13
            _obs(2, 40.0, ttft=901.0),  # excluded: TTFT too close to SLO
            _obs(2, 60.0, queue=3),  # excluded: queued
            _obs(3, 900.0, ttft=100.0),  # outlier included, median resists
        ]
        estimate = estimate_per_replica_capacity(
            observations, ttft_slo_ms=1000.0, min_stable_windows=3
        )
        assert estimate.sample_count == 4
        assert estimate.per_replica_rps == pytest.approx(12.5)
        assert estimate.confidence == "low"

    def test_high_confidence_after_enough_stable_windows(self):
        observations = [_obs(1, 10.0) for _ in range(6)]
        estimate = estimate_per_replica_capacity(
            observations, ttft_slo_ms=1000.0, min_stable_windows=3
        )
        assert estimate.per_replica_rps == pytest.approx(10.0)
        assert estimate.confidence == "high"
        assert estimate.sample_count == 6

    def test_utilization_normalization_uses_rate_over_replicas_times_util(self):
        observations = [
            CapacityObservation(
                replicas=2, request_rate=5.0, p95_ttft_ms=500.0, gpu_utilization=0.25
            ),  # 10 rps/replica
            CapacityObservation(
                replicas=2, request_rate=8.0, p95_ttft_ms=500.0, gpu_utilization=0.5
            ),  # 8
            CapacityObservation(
                replicas=1, request_rate=3.5, p95_ttft_ms=500.0, gpu_utilization=0.5
            ),  # 7
        ]
        estimate = estimate_per_replica_capacity(
            observations, ttft_slo_ms=1000.0, min_stable_windows=3
        )
        assert estimate.per_replica_rps == pytest.approx(8.0)
        assert estimate.used_utilization is True
        assert "utilization-normalized" in estimate.reason

    def test_low_utilization_windows_are_skipped(self):
        observations = [
            CapacityObservation(
                replicas=1,
                request_rate=10.0,
                p95_ttft_ms=500.0,
                gpu_utilization=0.01,
            ),
            CapacityObservation(
                replicas=1,
                request_rate=10.0,
                p95_ttft_ms=500.0,
                gpu_utilization=0.5,
            ),
            CapacityObservation(
                replicas=1,
                request_rate=10.0,
                p95_ttft_ms=500.0,
                gpu_utilization=0.5,
            ),
        ]
        estimate = estimate_per_replica_capacity(
            observations, ttft_slo_ms=1000.0, min_stable_windows=3
        )
        assert estimate.per_replica_rps is None
        assert estimate.sample_count == 2
        assert estimate.confidence == "none"

    def test_zero_utilization_falls_back_to_rate_per_replica(self):
        observations = [
            CapacityObservation(
                replicas=2,
                request_rate=10.0,
                p95_ttft_ms=500.0,
                gpu_utilization=0.0,
            )
            for _ in range(3)
        ]
        estimate = estimate_per_replica_capacity(
            observations, ttft_slo_ms=1000.0, min_stable_windows=3
        )
        assert estimate.per_replica_rps == pytest.approx(5.0)
        assert estimate.used_utilization is False

    def test_insufficient_stable_windows_returns_none(self):
        estimate = estimate_per_replica_capacity(
            [_obs(1, 10.0), _obs(1, 10.0, queue=1)],
            ttft_slo_ms=1000.0,
            min_stable_windows=3,
        )
        assert estimate.per_replica_rps is None
        assert estimate.confidence == "none"
        assert "insufficient stable windows" in estimate.reason

    def test_empty_observations_returns_none(self):
        estimate = estimate_per_replica_capacity([], ttft_slo_ms=1000.0)
        assert estimate.per_replica_rps is None
        assert estimate.reason == "no capacity observations"

    def test_validation(self):
        with pytest.raises(ValueError, match="replicas must be positive"):
            CapacityObservation(replicas=0, request_rate=1.0, p95_ttft_ms=1.0)
        with pytest.raises(ValueError, match="request_rate must be non-negative"):
            CapacityObservation(replicas=1, request_rate=-1.0, p95_ttft_ms=1.0)
        with pytest.raises(ValueError, match="ttft_slo_ms must be positive"):
            estimate_per_replica_capacity([], ttft_slo_ms=0)
        with pytest.raises(ValueError, match="min_stable_windows must be at least 1"):
            estimate_per_replica_capacity([], ttft_slo_ms=1000, min_stable_windows=0)
        with pytest.raises(ValueError, match=r"max_ttft_ratio must be in \(0, 1\]"):
            estimate_per_replica_capacity(
                [], ttft_slo_ms=1000, max_ttft_ratio=1.5
            )
        with pytest.raises(ValueError, match="gpu_utilization must be in"):
            CapacityObservation(
                replicas=1,
                request_rate=1.0,
                p95_ttft_ms=1.0,
                gpu_utilization=1.5,
            )
        with pytest.raises(ValueError, match="min_utilization must be in"):
            estimate_per_replica_capacity(
                [], ttft_slo_ms=1000, min_utilization=0.0
            )


class TestTargetReplicasForRate:
    def test_scales_using_safety_and_headroom(self):
        estimate = CapacityEstimate(
            per_replica_rps=10.0,
            sample_count=6,
            confidence="high",
            reason="test",
        )
        # 18 rps * 1.2 / (10 * 0.9) = 2.4 -> 3
        assert (
            target_replicas_for_rate(
                forecast_rps=18.0,
                estimate=estimate,
                safety_factor=1.2,
                headroom_fraction=0.1,
            )
            == 3
        )

    def test_zero_forecast_returns_minimum(self):
        estimate = CapacityEstimate(10.0, 6, "high", "test")
        assert (
            target_replicas_for_rate(forecast_rps=0.0, estimate=estimate)
            == 1
        )
        assert (
            target_replicas_for_rate(
                forecast_rps=0.0,
                estimate=estimate,
                min_replicas=0,
                max_replicas=4,
            )
            == 0
        )

    def test_unknown_capacity_returns_none(self):
        estimate = CapacityEstimate(None, 0, "none", "no data")
        assert target_replicas_for_rate(forecast_rps=20.0, estimate=estimate) is None

    def test_max_replicas_caps_target(self):
        estimate = CapacityEstimate(10.0, 6, "high", "test")
        assert (
            target_replicas_for_rate(
                forecast_rps=100.0, estimate=estimate, max_replicas=4
            )
            == 4
        )

    def test_validation(self):
        estimate = CapacityEstimate(10.0, 6, "high", "test")
        with pytest.raises(ValueError, match="forecast_rps must be non-negative"):
            target_replicas_for_rate(-1.0, estimate)
        with pytest.raises(ValueError, match="safety_factor must be at least 1.0"):
            target_replicas_for_rate(10.0, estimate, safety_factor=0.9)
        with pytest.raises(ValueError, match="min_replicas must be non-negative"):
            target_replicas_for_rate(10.0, estimate, min_replicas=-1)
        with pytest.raises(ValueError, match="max_replicas must be >= min_replicas"):
            target_replicas_for_rate(10.0, estimate, min_replicas=3, max_replicas=2)
        with pytest.raises(ValueError, match="headroom_fraction must be in"):
            target_replicas_for_rate(10.0, estimate, headroom_fraction=1.0)
