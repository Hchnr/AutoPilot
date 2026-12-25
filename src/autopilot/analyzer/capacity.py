"""Conservative per-replica capacity estimation for feed-forward sizing.

Estimate how much request rate one replica can sustain while staying under
the TTFT SLO, using only observed stable windows (no queue backlogs and TTFT
comfortably below SLO). When a stable window also reports GPU utilization,
capacity is normalized with ``rate / (replicas * utilization)`` so an
under-loaded window does not masquerade as the replica's full capacity.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CapacityObservation:
    """One observed window used to estimate per-replica capacity."""

    replicas: int
    request_rate: float
    p95_ttft_ms: float
    queue_depth: int = 0
    gpu_utilization: float | None = None

    def __post_init__(self) -> None:
        if self.replicas <= 0:
            raise ValueError(f"replicas must be positive, got {self.replicas}")
        if self.request_rate < 0:
            raise ValueError(
                f"request_rate must be non-negative, got {self.request_rate}"
            )
        if self.p95_ttft_ms < 0:
            raise ValueError(
                f"p95_ttft_ms must be non-negative, got {self.p95_ttft_ms}"
            )
        if self.queue_depth < 0:
            raise ValueError(
                f"queue_depth must be non-negative, got {self.queue_depth}"
            )
        if self.gpu_utilization is not None and not (
            0.0 <= self.gpu_utilization <= 1.0
        ):
            raise ValueError(
                "gpu_utilization must be in [0, 1], got "
                f"{self.gpu_utilization}"
            )


@dataclass(frozen=True)
class CapacityEstimate:
    """Estimated sustainable RPS per replica and how it was derived."""

    per_replica_rps: float | None
    sample_count: int
    confidence: str
    reason: str
    used_utilization: bool = False


def estimate_per_replica_capacity(
    observations: Sequence[CapacityObservation],
    *,
    ttft_slo_ms: float,
    min_stable_windows: int = 3,
    max_ttft_ratio: float = 0.9,
    min_utilization: float = 0.05,
) -> CapacityEstimate:
    """Estimate per-replica RPS from stable, uncongested windows.

    A window is usable only when ``queue_depth == 0`` and
    ``p95_ttft_ms <= ttft_slo_ms * max_ttft_ratio``. ``max_ttft_ratio`` below
    1 reserves SLO headroom for bursts and sampling noise. When
    ``gpu_utilization`` is available (and at least ``min_utilization`` so
    near-idle noise is not divided by), the sample is normalized as
    ``request_rate / (replicas * gpu_utilization)``; otherwise the estimate
    falls back to the observed ``request_rate / replicas`` lower bound. The
    estimate uses the median of usable samples to resist a few outlier
    windows. Fewer than ``min_stable_windows`` samples returns
    ``per_replica_rps=None`` instead of guessing.
    """
    if ttft_slo_ms <= 0:
        raise ValueError(f"ttft_slo_ms must be positive, got {ttft_slo_ms}")
    if min_stable_windows < 1:
        raise ValueError(
            f"min_stable_windows must be at least 1, got {min_stable_windows}"
        )
    if not 0 < max_ttft_ratio <= 1:
        raise ValueError(
            f"max_ttft_ratio must be in (0, 1], got {max_ttft_ratio}"
        )
    if not 0 < min_utilization <= 1:
        raise ValueError(
            f"min_utilization must be in (0, 1], got {min_utilization}"
        )
    if not observations:
        return CapacityEstimate(
            per_replica_rps=None,
            sample_count=0,
            confidence="none",
            reason="no capacity observations",
        )

    ttft_limit = ttft_slo_ms * max_ttft_ratio
    per_replica_samples: list[float] = []
    utilization_samples = 0
    for observation in observations:
        if (
            observation.queue_depth != 0
            or observation.request_rate <= 0
            or observation.p95_ttft_ms > ttft_limit
        ):
            continue
        utilization = observation.gpu_utilization
        if utilization is not None and utilization > 0:
            if utilization < min_utilization:
                continue
            per_replica_samples.append(
                observation.request_rate
                / (observation.replicas * utilization)
            )
            utilization_samples += 1
        else:
            per_replica_samples.append(
                observation.request_rate / observation.replicas
            )
    if len(per_replica_samples) < min_stable_windows:
        return CapacityEstimate(
            per_replica_rps=None,
            sample_count=len(per_replica_samples),
            confidence="none",
            reason=(
                "insufficient stable windows: "
                f"{len(per_replica_samples)} < {min_stable_windows}"
            ),
        )
    capacity = float(statistics.median(per_replica_samples))
    confidence = (
        "high" if len(per_replica_samples) >= 2 * min_stable_windows else "low"
    )
    used_utilization = utilization_samples > 0
    method_note = (
        "utilization-normalized" if used_utilization else "rate-per-replica"
    )
    return CapacityEstimate(
        per_replica_rps=capacity,
        sample_count=len(per_replica_samples),
        confidence=confidence,
        reason=(
            f"median of {len(per_replica_samples)} {method_note} stable "
            f"windows with p95_ttft <= {ttft_limit:.0f}ms and empty queue"
        ),
        used_utilization=used_utilization,
    )


def target_replicas_for_rate(
    forecast_rps: float,
    estimate: CapacityEstimate,
    *,
    safety_factor: float = 1.2,
    min_replicas: int = 1,
    max_replicas: int | None = None,
    headroom_fraction: float = 0.0,
) -> int | None:
    """Convert a forecast RPS into target replicas using a capacity estimate.

    Returns ``None`` when capacity is unknown (caller should keep its existing
    heuristic) or when ``max_replicas`` cannot satisfy the minimum. The
    effective safety multiplier is ``safety_factor / (1 - headroom_fraction)``
    capped below infinity by validating ``headroom_fraction < 1``.
    """
    if forecast_rps < 0:
        raise ValueError(f"forecast_rps must be non-negative, got {forecast_rps}")
    if safety_factor < 1.0:
        raise ValueError(
            f"safety_factor must be at least 1.0, got {safety_factor}"
        )
    if min_replicas < 0:
        raise ValueError(
            f"min_replicas must be non-negative, got {min_replicas}"
        )
    if max_replicas is not None and max_replicas < min_replicas:
        raise ValueError("max_replicas must be >= min_replicas")
    if not 0 <= headroom_fraction < 1:
        raise ValueError(
            f"headroom_fraction must be in [0, 1), got {headroom_fraction}"
        )
    capacity = estimate.per_replica_rps
    if capacity is None or capacity <= 0:
        return None
    if forecast_rps == 0:
        return min_replicas
    effective_capacity = capacity * (1.0 - headroom_fraction)
    desired = math.ceil(forecast_rps * safety_factor / effective_capacity)
    desired = max(desired, min_replicas)
    if max_replicas is not None:
        desired = min(desired, max_replicas)
    return desired
