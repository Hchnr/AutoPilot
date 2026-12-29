"""Shared models, workload traces and presets for the offline autoscaler benchmark.

Extracted from ``scripts/autoscaler_benchmark.py`` so the trace/capacity model
can be read independently from the policies, simulator and CLI.
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from autopilot.loader import load_profiles  # noqa: E402

ROOT = _ROOT


POLICIES = ("keda", "llm-d", "dynamo", "autopilot")
REQUIRED_METRICS = (
    "time_to_capacity_s",
    "ttft_violation_rate",
    "p95_ttft_ms",
    "p95_itl_ms",
    "replica_oscillations",
    "replica_seconds",
    "requests",
)
#: Expected input length implied by the Pareto generator (256 * (1 + 3)),
#: used for the demand -> required-replicas calculation. Clipping at 4096
#: trims only the tail.
EXPECTED_INPUT_TOKENS = 1024.0


# ---------------------------------------------------------------------------
# Capacity profiles and workload traces
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CapacityProfile:
    """Abstract server capacity used by the fluid simulator."""

    name: str
    prefill_tps: float  # prefill tokens/second per replica
    decode_tps: float  # decode tokens/second per replica
    slots: int  # max concurrent sequences per replica
    base_ttft_ms: float
    base_itl_ms: float


PAPER_GPU_PROFILE = CapacityProfile(
    name="paper-gpu",
    prefill_tps=15000.0,
    decode_tps=3000.0,
    slots=32,
    base_ttft_ms=50.0,
    base_itl_ms=5.0,
)


def load_local_m4_profile() -> CapacityProfile:
    """Read the measured M4 profile shipped with scenario 4."""
    profiles = load_profiles(
        ROOT / "examples/scenario_4_local_llamacpp/runtime_profiles.yaml"
    )
    entry = profiles.profiles[0]
    return CapacityProfile(
        name="local-m4",
        prefill_tps=entry.maximum_prefill_tokens_per_second,
        decode_tps=entry.maximum_decode_tokens_per_second,
        slots=16,
        base_ttft_ms=entry.base_ttft_ms,
        base_itl_ms=entry.base_itl_ms,
    )


@dataclass(frozen=True)
class TraceSpec:
    """Shared workload + run configuration for every arm and seed."""

    shape: str = "paper"
    duration: float = 300.0
    qps_low: float = 5.0
    qps_high: float = 15.0
    startup_delay: float = 60.0
    max_replicas: int = 4
    slo_ttft_ms: float = 2000.0
    slo_itl_ms: float = 200.0
    input_tokens_min: int = 256
    input_tokens_max: int = 4096
    input_pareto_alpha: float = 1.5
    output_tokens: int = 256
    expected_input_tokens: float = EXPECTED_INPUT_TOKENS
    dt: float = 0.5
    seed: int = 0
    # Control cadence of the AutoPilot arm (the reference arms use their own
    # documented poll intervals).
    autopilot_window_seconds: int = 15
    autopilot_cooldown_windows: int = 1
    autopilot_cost_mode: str = "balanced"
    autopilot_headroom_threshold: float | None = None
    autopilot_forecast_period_windows: int | None = None
    autopilot_forecast_horizon_windows: int | None = None
    autopilot_scale_down_damping_factor: float | None = None
    autopilot_forecast_damping_factor: float | None = None
    #: Period of the ``periodic`` trace shape in seconds (required for that shape).
    period_seconds: float = 0.0

    def config_dict(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "duration_s": self.duration,
            "qps_low": self.qps_low,
            "qps_high": self.qps_high,
            "startup_delay_s": self.startup_delay,
            "max_replicas": self.max_replicas,
            "slo_ttft_ms": self.slo_ttft_ms,
            "slo_itl_ms": self.slo_itl_ms,
            "input_tokens": [self.input_tokens_min, self.input_tokens_max],
            "output_tokens": self.output_tokens,
            "tick_s": self.dt,
            "autopilot_window_seconds": self.autopilot_window_seconds,
            "autopilot_cooldown_windows": self.autopilot_cooldown_windows,
            "autopilot_cost_mode": self.autopilot_cost_mode,
            "autopilot_headroom_threshold": self.autopilot_headroom_threshold,
            "autopilot_forecast_period_windows": (
                self.autopilot_forecast_period_windows
            ),
            "autopilot_forecast_horizon_windows": (
                self.autopilot_forecast_horizon_windows
            ),
            "autopilot_scale_down_damping_factor": (
                self.autopilot_scale_down_damping_factor
            ),
            "autopilot_forecast_damping_factor": (
                self.autopilot_forecast_damping_factor
            ),
            "period_seconds": self.period_seconds,
        }


def offered_qps(spec: TraceSpec, t: float) -> float:
    """Piecewise-linear offered load (QPS) at time ``t``; 0 after the trace."""
    if t < 0 or t >= spec.duration:
        return 0.0
    if spec.shape == "periodic":
        if spec.period_seconds <= 0:
            raise ValueError("periodic trace requires period_seconds > 0")
        cycle = spec.period_seconds
        u = (t % cycle) / cycle
        # Same low/ramp/high/ramp shape inside each cycle so repeated peaks
        # stay phase-aligned with the controller's fixed observation windows.
        f1, f2, f3 = 0.35, 0.45, 0.85
    elif spec.shape == "paper":
        # 0-20% low, 20-40% ramp up, 40-80% high, 80-100% ramp down.
        f1, f2, f3 = 0.20, 0.40, 0.80
        u = t / spec.duration
    elif spec.shape == "slow-ramp":
        # Longer ramp so 300s controllers get several decision windows.
        f1, f2, f3 = 0.10, 0.60, 0.85
        u = t / spec.duration
    else:
        raise ValueError(f"unknown trace shape: {spec.shape}")
    if u < f1:
        return spec.qps_low
    if u < f2:
        return spec.qps_low + (spec.qps_high - spec.qps_low) * (u - f1) / (f2 - f1)
    if u < f3:
        return spec.qps_high
    return spec.qps_high - (spec.qps_high - spec.qps_low) * (u - f3) / (1.0 - f3)


def request_work_seconds(profile: CapacityProfile, spec: TraceSpec) -> float:
    """Replica-seconds of work per request (prefill + decode phases)."""
    return (
        spec.expected_input_tokens / profile.prefill_tps
        + spec.output_tokens / profile.decode_tps
    )


def required_replicas(qps: float, profile: CapacityProfile, spec: TraceSpec) -> int:
    """Replicas needed to serve ``qps`` at the profile's capacity (min 1)."""
    if qps <= 0:
        return 1
    return max(1, math.ceil(qps * request_work_seconds(profile, spec)))


# ---------------------------------------------------------------------------
# Simulator plumbing
# ---------------------------------------------------------------------------


@dataclass
class ClusterView:
    """What every policy sees at a tick boundary.

    ``arrivals`` / token sums / ``ttft_ms_this_tick`` / ``itl_samples_this_tick``
    describe the *previous* tick (a controller reads metrics with a lag); the
    queue and active counts are the current state. ``recent_*`` aggregates
    cover the last 30 seconds.
    """

    t: float
    dt: float
    ready: int
    allocated: int
    waiting: int
    waiting_tokens: int
    active: int
    arrivals: int
    arrivals_input_tokens: int
    arrivals_output_tokens: int
    ttft_ms_this_tick: list[float]
    itl_samples_this_tick: list[tuple[float, float]]
    busy_fraction: float
    recent_qps: float
    recent_ttft_p95_ms: float
    profile: CapacityProfile
    spec: TraceSpec




def _poisson(rng: random.Random, lam: float) -> int:
    """Knuth sampler; lam stays small (<= ~8 per tick) in every preset."""
    threshold = math.exp(-lam)
    count = 0
    product = 1.0
    while product > threshold:
        product *= rng.random()
        count += 1
    return max(0, count - 1)


def _sample_input_tokens(rng: random.Random, spec: TraceSpec) -> int:
    raw = spec.input_tokens_min * (1.0 + rng.paretovariate(spec.input_pareto_alpha))
    return int(min(spec.input_tokens_max, max(spec.input_tokens_min, raw)))


def _frange(start: float, stop: float, step: float):
    value = start
    while value < stop:
        yield value
        value += step




PRESETS: dict[str, dict[str, Any]] = {
    "paper-5min": {
        "description": "5->15->5 QPS over 5 min, 60s cold start, 1-4 replicas",
        "capacity_profile": "paper-gpu",
        "shape": "paper",
        "duration": 300.0,
        "qps_low": 5.0,
        "qps_high": 15.0,
        "startup_delay": 60.0,
        "max_replicas": 4,
    },
    "slow-ramp-30min": {
        "description": "5->15->5 QPS over 30 min (slow ramp), 60s cold start",
        "capacity_profile": "paper-gpu",
        "shape": "slow-ramp",
        "duration": 1800.0,
        "qps_low": 5.0,
        "qps_high": 15.0,
        "startup_delay": 60.0,
        "max_replicas": 4,
    },
    "periodic-40min": {
        "description": (
            "1->12->1 QPS repeated 4x (10 min cycle) over 40 min, 60s cold start"
        ),
        "capacity_profile": "paper-gpu",
        "shape": "periodic",
        "duration": 2400.0,
        "qps_low": 1.0,
        "qps_high": 12.0,
        "startup_delay": 60.0,
        "max_replicas": 4,
        "period_seconds": 600.0,
    },
    "local-m4-5min": {
        "description": "M4 profile, 0.4->1.2->0.4 QPS, 20s cold start",
        "capacity_profile": "local-m4",
        "shape": "paper",
        "duration": 300.0,
        "qps_low": 0.4,
        "qps_high": 1.2,
        "startup_delay": 20.0,
        "max_replicas": 4,
    },
}

TABLE_COLUMNS = [
    ("time_to_capacity_s", "time→cap (s)", "{:.1f}"),
    ("ttft_violation_rate", "TTFT viol. %", "{:.1f}"),
    ("p95_ttft_ms", "p95 TTFT (ms)", "{:.0f}"),
    ("p95_itl_ms", "p95 ITL (ms)", "{:.0f}"),
    ("replica_oscillations", "oscillations", "{:.1f}"),
    ("cost_per_1k_requests", "replica-s / 1k req", "{:.0f}"),
]





def _nearest_rank_p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[min(idx, len(ordered) - 1)]


def _weighted_p95(samples: list[tuple[float, float]]) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    total = sum(weight for _, weight in ordered)
    if total <= 0:
        return 0.0
    target = 0.95 * total
    seen = 0
    for value, weight in ordered:
        seen += weight
        if seen >= target:
            return value
    return ordered[-1][0]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
