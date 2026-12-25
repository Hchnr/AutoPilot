#!/usr/bin/env python3
"""Benchmark AutoPilot's autoscaler against KEDA, llm-d and Dynamo references.

Implements the minimal acceptance benchmark from the architecture comparison:
one shared workload trace (default: 5 -> 15 -> 5 QPS over 5 minutes, Pareto
input lengths 256..4096 tokens, 256 output tokens, 60s cold-start delay,
1..4 replicas), four policies behind the same interface, and the same five
metrics for every arm:

* ``time_to_capacity_s``  -- seconds between demand first requiring peak
  replicas and that capacity becoming ready (``None`` if never);
* ``ttft_violation_rate`` -- fraction of completed requests over the TTFT SLO;
* ``p95_ttft_ms`` / ``p95_itl_ms``;
* ``replica_oscillations`` -- direction reversals of the replica count;
* ``replica_seconds`` and ``cost_per_1k_requests`` -- cost proxy.

What runs where
---------------

``simulate`` (default) is fully offline and deterministic. The *workload and
controller rules* are what is being compared; the *server* is an abstract
fluid model (per-replica prefill/decode token budgets, 32 parallel slots,
base TTFT/ITL) whose capacities come from an explicit capacity profile:

* ``paper-gpu`` (default): a generic GPU profile chosen so 1..4 replicas is
  the working range for the 5 -> 15 -> 5 QPS trace (prefill 15000 tok/s,
  decode 3000 tok/s). It is an *assumption*, not a measurement: only relative
  behaviour between controllers under identical capacity is meaningful.
* ``local-m4``: reads the measured Apple M4 profile from
  ``examples/scenario_4_local_llamacpp/runtime_profiles.yaml`` (use it with a
  scaled QPS range; the ``local-m4-5min`` preset does that).

Policy arms:

* ``keda`` -- reactive queue-depth scaler in the style of KEDA's Prometheus
  scaler + HPA: 15s poll, scale on sum(waiting) > target, 60s scale-down
  stabilization, no forecast, no startup-delay awareness.
* ``llm-d`` -- reference implementation of llm-d's documented SLO-aware
  signals (queued requests, token backlog, observed latency vs SLO): 15s
  poll computes the replica count from observed offered token rate against
  the capacity profile plus a latency guardrail. This is a reimplementation
  of the published control signals, not the EPP binary.
* ``dynamo`` -- reference two-loop planner in the style of NVIDIA Dynamo:
  a slow throughput loop (60s: EWMA + linear-trend forecast over a
  startup-delay-aware lead time and a conservative margin, floored by a
  performance model) and a fast load loop (15s: +/-1 on queue or latency).
  Again a reference reimplementation, not NVIDIA's code.
* ``autopilot`` -- drives the *real* ``analyze_telemetry`` +
  ``decide_actions`` from ``autopilot.reconciler`` over simulated telemetry,
  including the safeguard engine, on the configured short control cadence
  (default 15s windows, 1-window cooldown). Pass
  ``--autopilot-window-seconds 300 --autopilot-cooldown-windows 3`` to
  reproduce the legacy 5-minute cadence.

For live-cluster numbers (the actual KEDA/llm-d/Dynamo binaries) use
``analyze``: export one JSON per arm with the same metric keys and this script
will validate and render the same table. Live runs are not reproducible from
this repository alone; the simulator numbers are clearly labelled as such.

Usage
-----

    python scripts/autoscaler_benchmark.py simulate --preset paper-5min --seeds 0,1,2,3,4
    python scripts/autoscaler_benchmark.py simulate --preset slow-ramp-30min --seeds 0,1
    python scripts/autoscaler_benchmark.py simulate --preset periodic-40min \\
        --autopilot-forecast-period-windows 40 --seeds 0,1
    python scripts/autoscaler_benchmark.py simulate --preset local-m4-5min --seeds 0
    python scripts/autoscaler_benchmark.py analyze --inputs keda.json llm-d.json \\
        dynamo.json autopilot.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autopilot.loader import load_profiles  # noqa: E402
from autopilot.models.plan import DeploymentPlan  # noqa: E402
from autopilot.models.slo import SloConstraints  # noqa: E402
from autopilot.models.telemetry import TelemetryRecord  # noqa: E402
from autopilot.reconciler.analyzer import analyze_telemetry  # noqa: E402
from autopilot.reconciler.decision_engine import decide_actions  # noqa: E402
from autopilot.reconciler.safeguards import SafeguardEngine  # noqa: E402
from autopilot.reconciler.state import window_index  # noqa: E402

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
        EXPECTED_INPUT_TOKENS / profile.prefill_tps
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
    itl_samples_this_tick: list[tuple[float, int]]
    busy_fraction: float
    recent_qps: float
    recent_ttft_p95_ms: float
    profile: CapacityProfile
    spec: TraceSpec


class Policy(Protocol):
    name: str

    def on_tick(self, view: ClusterView) -> int:
        """Return the desired replica count (the simulator clamps it)."""
        ...


@dataclass
class _Request:
    arrival: float
    input_tokens: int
    output_tokens: int
    ttft_ms: float | None = None


@dataclass
class _Active:
    request: _Request
    prefill_left: float
    decode_left: float
    decoding: bool = False


@dataclass
class _PolicyStats:
    """Mutable statistics gathered while one policy runs one seed."""

    ttft_ms: list[float] = field(default_factory=list)
    itl_samples: list[tuple[float, int]] = field(default_factory=list)
    requests: int = 0
    replica_seconds: float = 0.0
    events: list[tuple[float, int]] = field(default_factory=list)
    capacity_gap_seconds: float = 0.0
    cross_t: float | None = None
    ready_capacity_t: float | None = None


def _nearest_rank_p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[min(idx, len(ordered) - 1)]


def _weighted_p95(samples: list[tuple[float, int]]) -> float:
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


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------


class KedaPolicy:
    """Reactive queue-depth autoscaler (KEDA Prometheus scaler + HPA style)."""

    name = "keda"

    def __init__(self, profile: CapacityProfile, spec: TraceSpec) -> None:
        self.profile = profile
        self.spec = spec
        self.poll_interval = 15.0
        self.target_queue = 5.0
        self.stabilization = 60.0
        self.next_poll = self.poll_interval
        self.desired = 1
        self.idle_since: float | None = None

    def on_tick(self, view: ClusterView) -> int:
        if view.t + 1e-9 < self.next_poll:
            return self.desired
        self.next_poll += self.poll_interval
        if view.waiting > self.target_queue:
            # Proportional HPA-style step: ceil(replicas * observed/target),
            # at least +1 because the metric is already over target.
            ratio = view.waiting / self.target_queue
            desired = math.ceil(self.desired * ratio)
            self.desired = min(self.spec.max_replicas, max(self.desired + 1, desired))
            self.idle_since = None
        elif view.waiting == 0 and view.active <= max(
            1, view.ready * self.profile.slots * 0.25
        ):
            if self.idle_since is None:
                self.idle_since = view.t
            elif view.t - self.idle_since >= self.stabilization:
                self.desired = max(1, self.desired - 1)
                self.idle_since = view.t
        else:
            self.idle_since = None
        return self.desired


class LlmDSloPolicy:
    """Reference SLO-aware control using llm-d's documented EPP signals.

    Not the EPP binary: computes the desired replica count from offered token
    rate (observed over 30s) against the capacity profile, with a latency
    guardrail when the recent p95 TTFT breaches the SLO. Uses the same 15s
    KEDA poll cadence llm-d recommends.
    """

    name = "llm-d"

    def __init__(self, profile: CapacityProfile, spec: TraceSpec) -> None:
        self.profile = profile
        self.spec = spec
        self.poll_interval = 15.0
        self.stabilization = 60.0
        self.headroom = 1.1
        self.next_poll = self.poll_interval
        self.desired = 1
        self.idle_since: float | None = None
        self.recent: deque[tuple[float, int, int, int]] = deque()

    def on_tick(self, view: ClusterView) -> int:
        self.recent.append(
            (
                view.t,
                view.arrivals,
                view.arrivals_input_tokens,
                view.arrivals_output_tokens,
            )
        )
        cutoff = view.t - 30.0
        while self.recent and self.recent[0][0] < cutoff:
            self.recent.popleft()
        if view.t + 1e-9 < self.next_poll:
            return self.desired
        self.next_poll += self.poll_interval
        span = max(1.0, min(30.0, view.t))
        tok_in = sum(item[2] for item in self.recent) / span
        tok_out = sum(item[3] for item in self.recent) / span
        replica_need = (
            tok_in / self.profile.prefill_tps + tok_out / self.profile.decode_tps
        ) * self.headroom
        wanted = max(1, math.ceil(replica_need))
        if view.recent_ttft_p95_ms > self.spec.slo_ttft_ms:
            # SLO-aware control law: scale proportionally to the latency
            # overrun, capped per poll.
            ratio = min(4.0, view.recent_ttft_p95_ms / self.spec.slo_ttft_ms)
            wanted = max(wanted, math.ceil(max(view.ready, 1) * ratio))
            wanted = max(wanted, min(self.spec.max_replicas, view.ready + 1))
        wanted = min(self.spec.max_replicas, wanted)
        if wanted < self.desired:
            if self.idle_since is None:
                self.idle_since = view.t
            elif view.t - self.idle_since >= self.stabilization:
                self.desired = max(wanted, self.desired - 1)
                self.idle_since = view.t
        else:
            self.desired = wanted
            self.idle_since = None
        return self.desired


class DynamoTwoLoopPolicy:
    """Reference two-loop planner in the style of NVIDIA Dynamo.

    Slow loop (60s): throughput-based capacity floor from an EWMA + linear
    trend forecast over a lead time that covers cold start. Fast loop (15s):
    load-based +/-1 SLA correction. Both loops are reference logic from the
    published design, not NVIDIA's implementation.
    """

    name = "dynamo"

    def __init__(self, profile: CapacityProfile, spec: TraceSpec) -> None:
        self.profile = profile
        self.spec = spec
        self.fast_interval = 15.0
        self.slow_interval = 60.0
        self.margin = 1.2
        self.next_fast = self.fast_interval
        self.next_slow = self.slow_interval
        self.desired = 1
        self.floor = 1
        self.history: deque[float] = deque(maxlen=240)
        self.ema = 0.0

    def on_tick(self, view: ClusterView) -> int:
        instant_qps = view.arrivals / view.dt if view.dt else 0.0
        self.history.append(instant_qps)
        alpha = 0.3
        self.ema = alpha * instant_qps + (1 - alpha) * self.ema
        if view.t + 1e-9 >= self.next_slow:
            self.next_slow += self.slow_interval
            recent = list(self.history)[-min(len(self.history), 120) :]
            n = len(recent)
            slope_per_s = 0.0
            if n >= 2:
                xs = list(range(n))
                mean_x = (n - 1) / 2
                denom = sum((x - mean_x) ** 2 for x in xs)
                num = sum((x - mean_x) * y for x, y in zip(xs, recent, strict=False))
                slope_per_s = (num / denom if denom else 0.0) / view.dt
            lead = self.spec.startup_delay + self.slow_interval
            forecast = max(0.0, self.ema + slope_per_s * lead)
            work = request_work_seconds(self.profile, self.spec)
            floor = max(1, math.ceil(forecast * work * self.margin))
            self.floor = min(self.spec.max_replicas, floor)
            self.desired = max(self.desired, self.floor)
        if view.t + 1e-9 >= self.next_fast:
            self.next_fast += self.fast_interval
            if view.waiting > 5 or view.recent_ttft_p95_ms > self.spec.slo_ttft_ms:
                self.desired = min(self.spec.max_replicas, self.desired + 1)
            elif (
                view.waiting == 0
                and view.recent_ttft_p95_ms < 0.5 * self.spec.slo_ttft_ms
                and self.desired > self.floor
            ):
                self.desired = max(self.floor, self.desired - 1)
        return max(self.floor, self.desired)


class AutoPilotPolicy:
    """Drives the real reconcile decision engine from simulated telemetry.

    Uses the configured short-cadence observation windows (``window_seconds``)
    and cooldown (``cooldown_windows``), all telemetry fields (including the
    sampled queue depth and busy-slot utilization proxy) and the safeguard
    engine. Non-replica actions are recorded and ignored (there is nothing to
    apply them to in this simulator).
    """

    name = "autopilot"

    def __init__(self, profile: CapacityProfile, spec: TraceSpec) -> None:
        self.profile = profile
        self.spec = spec
        self.window_seconds = spec.autopilot_window_seconds
        self.cooldown_windows = spec.autopilot_cooldown_windows
        self.base_epoch = (
            1_700_000_000 // self.window_seconds
        ) * self.window_seconds
        self.desired = 1
        self.last_action_window: int | None = None
        self.telemetry: list[TelemetryRecord] = []
        self.actions: list[dict[str, Any]] = []
        self.window_no = 0
        self._reset_buffers()
        self.constraints = SloConstraints(
            p95_ttft_ms=spec.slo_ttft_ms,
            p95_itl_ms=spec.slo_itl_ms,
            p99_e2e_ms=60_000.0,
            minimum_quality_retention=0.9,
            minimum_capacity_headroom=0.1,
            maximum_gpu_count=spec.max_replicas,
            minimum_replicas=1,
        )
        self.plan = DeploymentPlan(
            gpu_pool="bench-pool",
            gpu_type=profile.name,
            backend="llama.cpp",
            replicas=1,
            tensor_parallel=1,
            pipeline_parallel=1,
            precision="int4",
            kv_cache_dtype="auto",
            max_num_seqs=profile.slots,
            max_num_batched_tokens=max(2048, profile.slots * 256),
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
            gpu_pool_capacity=spec.max_replicas,
            planned_peak_rps=spec.qps_high,
            startup_delay_seconds=spec.startup_delay,
        )

    def _reset_buffers(self) -> None:
        self._elapsed = 0.0
        self._arrivals = 0
        self._ttft: list[float] = []
        self._itl: list[tuple[float, int]] = []
        self._queue_samples: list[float] = []
        self._busy_samples: list[float] = []
        self._ticks = 0

    def on_tick(self, view: ClusterView) -> int:
        self._elapsed += view.dt
        self._arrivals += view.arrivals
        self._ttft.extend(view.ttft_ms_this_tick)
        self._itl.extend(view.itl_samples_this_tick)
        self._queue_samples.append(float(view.waiting))
        self._busy_samples.append(view.busy_fraction)
        self._ticks += 1
        boundary = (self.window_no + 1) * self.window_seconds
        if view.t + view.dt + 1e-9 >= boundary and self._ticks > 0:
            self._flush_window()
        return self.desired

    def _flush_window(self) -> None:
        elapsed = max(1.0, self._elapsed)
        timestamp = datetime.fromtimestamp(
            self.base_epoch + self.window_no * self.window_seconds, UTC
        ).strftime("%Y-%m-%dT%H:%M:%S+00:00")
        record = TelemetryRecord(
            timestamp=timestamp,
            request_rate=round(self._arrivals / elapsed, 4),
            queue_depth=round(_mean(self._queue_samples)),
            replicas=self.plan.replicas,
            p95_ttft_ms=round(_nearest_rank_p95(self._ttft), 2),
            p95_itl_ms=round(_weighted_p95(self._itl), 2),
            gpu_utilization=round(_mean(self._busy_samples), 4),
            kv_cache_utilization=0.0,
            oom_count=0,
            error_rate=0.0,
        )
        self.telemetry.append(record)
        analysis = analyze_telemetry(self.telemetry, self.window_seconds)
        current_window = window_index(record.timestamp, self.window_seconds)
        safeguard = SafeguardEngine(
            cooldown_windows=self.cooldown_windows,
            last_action_window=self.last_action_window,
            current_window=current_window,
        )
        actions = decide_actions(
            self.plan,
            list(self.telemetry),
            analysis,
            self.constraints,
            safeguard,
            window_seconds=self.window_seconds,
            cost_mode=self.spec.autopilot_cost_mode,
            headroom_threshold=self.spec.autopilot_headroom_threshold,
            forecast_period_windows=self.spec.autopilot_forecast_period_windows,
            forecast_horizon_windows=(
                self.spec.autopilot_forecast_horizon_windows
            ),
            scale_down_damping_factor=(
                self.spec.autopilot_scale_down_damping_factor
            ),
            forecast_damping_factor=(
                self.spec.autopilot_forecast_damping_factor
            ),
        )
        for action in actions:
            self.actions.append(
                {
                    "window": self.window_no,
                    "timestamp": record.timestamp,
                    "action": action.action,
                    "field": action.field,
                    "from": action.from_value,
                    "to": action.to_value,
                    "reason": action.reason,
                    "confidence": action.confidence,
                }
            )
        if actions:
            first = actions[0]
            if first.action == "scale_replicas" and isinstance(first.to_value, int):
                new_replicas = max(1, min(self.spec.max_replicas, first.to_value))
                self.plan = self.plan.model_copy(update={"replicas": new_replicas})
                self.desired = new_replicas
                self.last_action_window = current_window
            elif first.action == "adjust_max_num_seqs" and isinstance(
                first.to_value, int
            ):
                self.plan = self.plan.model_copy(
                    update={"max_num_seqs": max(1, first.to_value)}
                )
                self.last_action_window = current_window
        self.window_no += 1
        self._reset_buffers()


POLICY_FACTORIES: dict[str, Callable[[CapacityProfile, TraceSpec], Policy]] = {
    "keda": KedaPolicy,
    "llm-d": LlmDSloPolicy,
    "dynamo": DynamoTwoLoopPolicy,
    "autopilot": AutoPilotPolicy,
}


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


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


def simulate(
    policy_name: str,
    profile: CapacityProfile,
    spec: TraceSpec,
    *,
    drain_limit: float = 900.0,
) -> dict[str, Any]:
    """Run one policy on one seed; returns metrics plus diagnostic extras."""
    rng = random.Random(spec.seed)
    policy = POLICY_FACTORIES[policy_name](profile, spec)
    dt = spec.dt
    ready = 1
    starting: list[list[float]] = []  # [ready_time, count]
    waiting: deque[_Request] = deque()
    active: list[_Active] = []
    stats = _PolicyStats()
    recent_ttfts: deque[tuple[float, float]] = deque()
    recent_arrivals: deque[tuple[float, int]] = deque()
    last_arrivals = 0
    last_input = 0
    last_output = 0
    last_ttfts: list[float] = []
    last_itl: list[tuple[float, int]] = []
    last_busy = 0.0

    peak_required = 1
    for probe_t in _frange(0.0, spec.duration, 1.0):
        peak_required = max(
            peak_required,
            required_replicas(offered_qps(spec, probe_t), profile, spec),
        )

    max_time = spec.duration + drain_limit
    t = 0.0
    while t < max_time:
        # 1. Promote replicas whose cold start finished.
        still_starting: list[list[float]] = []
        for ready_time, count in starting:
            if ready_time <= t + 1e-9:
                ready += int(count)
            else:
                still_starting.append([ready_time, count])
        starting = still_starting
        allocated = ready + int(sum(item[1] for item in starting))
        if t >= spec.duration and not waiting and not active:
            break

        # 2. Arrivals for [t, t+dt).
        lam = offered_qps(spec, t)
        arrivals_this_tick = _poisson(rng, lam * dt) if lam > 0 else 0
        arrivals_input = 0
        arrivals_output = 0
        for _ in range(arrivals_this_tick):
            input_tokens = _sample_input_tokens(rng, spec)
            waiting.append(
                _Request(
                    arrival=t + rng.random() * dt,
                    input_tokens=input_tokens,
                    output_tokens=spec.output_tokens,
                )
            )
            arrivals_input += input_tokens
            arrivals_output += spec.output_tokens
            stats.requests += 1

        # 3. Build the view (metrics from the previous tick, current queue) and
        #    ask the policy for a replica count.
        cutoff = t - 30.0
        while recent_ttfts and recent_ttfts[0][0] < cutoff:
            recent_ttfts.popleft()
        while recent_arrivals and recent_arrivals[0][0] < cutoff:
            recent_arrivals.popleft()
        span = max(1.0, min(30.0, t)) if t > 0 else 1.0
        view = ClusterView(
            t=t,
            dt=dt,
            ready=ready,
            allocated=allocated,
            waiting=len(waiting),
            waiting_tokens=sum(req.input_tokens for req in waiting),
            active=len(active),
            arrivals=last_arrivals,
            arrivals_input_tokens=last_input,
            arrivals_output_tokens=last_output,
            ttft_ms_this_tick=last_ttfts,
            itl_samples_this_tick=last_itl,
            busy_fraction=last_busy,
            recent_qps=sum(item[1] for item in recent_arrivals) / span,
            recent_ttft_p95_ms=_nearest_rank_p95(
                [value for _, value in recent_ttfts]
            ),
            profile=profile,
            spec=spec,
        )
        desired = max(1, min(spec.max_replicas, int(policy.on_tick(view))))

        # 4. Apply the desired replica count.
        if desired > allocated:
            starting.append([t + spec.startup_delay, desired - allocated])
            stats.events.append((t, desired))
        elif desired < allocated:
            deficit = allocated - desired
            while deficit > 0 and starting:
                last = starting[-1]
                take = min(int(last[1]), deficit)
                last[1] -= take
                deficit -= take
                if last[1] <= 0:
                    starting.pop()
            if deficit > 0:
                ready -= min(ready, deficit)
            stats.events.append((t, desired))
        allocated = ready + int(sum(item[1] for item in starting))

        # 5. Admit waiting requests into free slots (FIFO).
        free_slots = max(0, ready * profile.slots - len(active))
        while free_slots > 0 and waiting:
            request = waiting.popleft()
            active.append(
                _Active(
                    request=request,
                    prefill_left=float(request.input_tokens),
                    decode_left=float(request.output_tokens),
                )
            )
            free_slots -= 1

        # 6. Fluid service over this tick. One replica contributes dt
        #    replica-seconds of work, shared equally among active requests;
        #    each request spends its share on prefill first, then decode.
        tick_ttfts: list[float] = []
        tick_itl: list[tuple[float, int]] = []
        tick_busy = 0.0
        if ready > 0 and active:
            share = ready * dt / len(active)  # replica-seconds per request
            finished: list[_Active] = []
            used_work = 0.0
            for item in active:
                remaining_share = share
                if item.prefill_left > 0 and remaining_share > 0:
                    work_needed = item.prefill_left / profile.prefill_tps
                    if work_needed <= remaining_share + 1e-12:
                        finish_t = t + (work_needed / share) * dt
                        ttft_ms = max(
                            0.0,
                            (finish_t - item.request.arrival) * 1000.0
                            + profile.base_ttft_ms,
                        )
                        item.request.ttft_ms = ttft_ms
                        stats.ttft_ms.append(ttft_ms)
                        tick_ttfts.append(ttft_ms)
                        recent_ttfts.append((t, ttft_ms))
                        item.prefill_left = 0.0
                        item.decoding = True
                        used_work += work_needed
                        remaining_share -= work_needed
                    else:
                        item.prefill_left -= remaining_share * profile.prefill_tps
                        used_work += remaining_share
                        remaining_share = 0.0
                if item.decoding and item.decode_left > 0 and remaining_share > 0:
                    rate = (remaining_share / dt) * profile.decode_tps
                    itl_ms = 1000.0 / rate + profile.base_itl_ms
                    done = min(item.decode_left, remaining_share * profile.decode_tps)
                    used_work += done / profile.decode_tps
                    weight = int(round(done))
                    if weight > 0:
                        stats.itl_samples.append((itl_ms, weight))
                        tick_itl.append((itl_ms, weight))
                    item.decode_left -= done
                    if item.decode_left <= 1e-6:
                        item.decode_left = 0.0
                        finished.append(item)
            for item in finished:
                active.remove(item)
            tick_busy = max(0.0, min(1.0, used_work / (ready * dt)))

        # 7. Bookkeeping: cost, capacity gap, recent arrivals.
        if t < spec.duration:
            stats.replica_seconds += allocated * dt
            required = required_replicas(offered_qps(spec, t), profile, spec)
            if required >= peak_required and stats.cross_t is None:
                stats.cross_t = t
            if (
                stats.cross_t is not None
                and stats.ready_capacity_t is None
                and ready >= peak_required
            ):
                stats.ready_capacity_t = t
            if ready < required:
                stats.capacity_gap_seconds += dt

        recent_arrivals.append((t, arrivals_this_tick))
        last_busy = tick_busy
        last_arrivals = arrivals_this_tick
        last_input = arrivals_input
        last_output = arrivals_output
        last_ttfts = tick_ttfts
        last_itl = tick_itl
        t += dt

    # Requests still unserved at the drain limit: count their lower-bound wait
    # as TTFT. Only happens for severely underprovisioned arms.
    end_t = t
    for item in active:
        if item.request.ttft_ms is None:
            if not item.decoding:
                ttft_ms = max(
                    0.0,
                    (end_t - item.request.arrival) * 1000.0 + profile.base_ttft_ms,
                )
                stats.ttft_ms.append(ttft_ms)
    for request in waiting:
        stats.ttft_ms.append(max(0.0, (end_t - request.arrival) * 1000.0))

    violations = sum(1 for value in stats.ttft_ms if value > spec.slo_ttft_ms)
    up_events = 0
    down_events = 0
    oscillations = 0
    last_direction = 0
    previous = 1
    for _, new_allocated in stats.events:
        if new_allocated == previous:
            continue
        direction = 1 if new_allocated > previous else -1
        if direction > 0:
            up_events += 1
        else:
            down_events += 1
        if last_direction and direction != last_direction:
            oscillations += 1
        last_direction = direction
        previous = new_allocated
    time_to_capacity = None
    if stats.cross_t is not None and stats.ready_capacity_t is not None:
        time_to_capacity = stats.ready_capacity_t - stats.cross_t
    metrics = {
        "time_to_capacity_s": time_to_capacity,
        "ttft_violation_rate": (
            violations / len(stats.ttft_ms) if stats.ttft_ms else 0.0
        ),
        "p95_ttft_ms": _nearest_rank_p95(stats.ttft_ms),
        "p95_itl_ms": _weighted_p95(stats.itl_samples),
        "replica_oscillations": oscillations,
        "replica_seconds": stats.replica_seconds,
        "requests": stats.requests,
        "cost_per_1k_requests": (
            stats.replica_seconds / stats.requests * 1000.0
            if stats.requests
            else 0.0
        ),
        "capacity_gap_seconds": stats.capacity_gap_seconds,
        "scale_up_events": up_events,
        "scale_down_events": down_events,
        "first_scale_up_s": next(
            (event_t for event_t, count in stats.events if count > 1), None
        ),
        "peak_required_replicas": peak_required,
    }
    extra: dict[str, Any] = {
        "scale_events": [
            [round(event_t, 1), count] for event_t, count in stats.events
        ]
    }
    if isinstance(policy, AutoPilotPolicy):
        extra["autopilot_actions"] = policy.actions
        extra["autopilot_telemetry"] = [
            record.model_dump(mode="json") for record in policy.telemetry
        ]
    return {"policy": policy_name, "seed": spec.seed, "metrics": metrics, **extra}


# ---------------------------------------------------------------------------
# Presets, aggregation and reporting
# ---------------------------------------------------------------------------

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


def aggregate_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean/std across seeds per policy, one row per policy."""
    by_policy: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        by_policy.setdefault(run["policy"], []).append(run)
    rows: list[dict[str, Any]] = []
    for policy in [p for p in POLICIES if p in by_policy]:
        entries = by_policy[policy]
        row: dict[str, Any] = {"policy": policy, "seeds": len(entries)}
        for key, _, _ in TABLE_COLUMNS:
            values: list[float] = []
            for entry in entries:
                value = entry["metrics"].get(key)
                if value is not None:
                    values.append(float(value))
            row[f"{key}_mean"] = _mean(values) if values else None
            row[f"{key}_std"] = statistics.pstdev(values) if len(values) > 1 else 0.0
            row[f"{key}_values"] = [entry["metrics"].get(key) for entry in entries]
        row["scale_up_events_mean"] = _mean(
            [float(e["metrics"].get("scale_up_events", 0)) for e in entries]
        )
        row["scale_down_events_mean"] = _mean(
            [float(e["metrics"].get("scale_down_events", 0)) for e in entries]
        )
        row["capacity_gap_seconds_mean"] = _mean(
            [float(e["metrics"].get("capacity_gap_seconds", 0)) for e in entries]
        )
        rows.append(row)
    return rows


def _format_cell(key: str, value: float, fmt: str) -> str:
    if key == "ttft_violation_rate":
        return f"{value * 100.0:.1f}%"
    return fmt.format(value)


def render_markdown(rows: list[dict[str, Any]], header_note: str) -> str:
    lines = [header_note, ""]
    header = ["policy"] + [label for _, label, _ in TABLE_COLUMNS]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        cells = [row["policy"]]
        for key, _, fmt in TABLE_COLUMNS:
            mean = row.get(f"{key}_mean")
            if mean is None:
                cells.append("n/a")
                continue
            text = _format_cell(key, mean, fmt)
            std = row.get(f"{key}_std") or 0.0
            if row.get("seeds", 1) > 1:
                text = f"{text} ± {_format_cell(key, std, fmt)}"
            cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "Metrics: mean ± population std across seeds. "
        "`time→cap` = seconds from demand requiring peak replicas to that capacity "
        "being ready (lower is better, `n/a` if never reached). "
        "`oscillations` = direction reversals of the replica count. "
        "`replica-s / 1k req` = replica-seconds consumed during the trace per 1000 "
        "requests (cost proxy, lower is better)."
    )
    return "\n".join(lines) + "\n"


def run_simulation(
    *,
    preset: str,
    seeds: list[int],
    policies: list[str],
    overrides: dict[str, Any],
    live_header: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    spec_meta = PRESETS[preset]
    capacity_profile_name = overrides.pop("capacity_profile", None) or spec_meta[
        "capacity_profile"
    ]
    profile = (
        load_local_m4_profile()
        if capacity_profile_name == "local-m4"
        else PAPER_GPU_PROFILE
    )
    base = {key: value for key, value in spec_meta.items() if key != "description"}
    base.pop("capacity_profile", None)
    base.update({key: value for key, value in overrides.items() if value is not None})
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        spec = TraceSpec(seed=seed, **base)
        for policy in policies:
            runs.append(simulate(policy, profile, spec))
    rows = aggregate_runs(runs)
    metadata = {
        "preset": preset,
        "description": spec_meta["description"],
        "capacity_profile": profile.name,
        "profile": {
            "prefill_tps": profile.prefill_tps,
            "decode_tps": profile.decode_tps,
            "slots": profile.slots,
            "base_ttft_ms": profile.base_ttft_ms,
            "base_itl_ms": profile.base_itl_ms,
        },
        "trace": {**base, "seeds": seeds},
        "policies": policies,
        "note": live_header
        or (
            "Simulation results: KEDA, llm-d and Dynamo arms are reference "
            "reimplementations of their published control logic; AutoPilot arm "
            "drives the real reconcile decision engine. Server capacity is an "
            "abstract fluid model; compare arms within one profile, do not read "
            "absolute latencies as hardware predictions."
        ),
        "runs": runs,
    }
    return rows, metadata


# ---------------------------------------------------------------------------
# Live-run analysis (import externally measured metrics)
# ---------------------------------------------------------------------------


def load_live_run(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "metrics" not in payload or "policy" not in payload:
        raise ValueError(f"{path}: expected keys 'policy' and 'metrics'")
    metrics = payload["metrics"]
    missing = [key for key in REQUIRED_METRICS if key not in metrics]
    if missing:
        raise ValueError(f"{path}: metrics missing keys: {', '.join(missing)}")
    if "cost_per_1k_requests" not in metrics:
        requests = metrics.get("requests") or 0
        metrics["cost_per_1k_requests"] = (
            float(metrics["replica_seconds"]) / requests * 1000.0 if requests else 0.0
        )
    payload.setdefault("seed", 0)
    return payload


def analyze_live(inputs: list[Path]) -> str:
    runs = [load_live_run(path) for path in inputs]
    rows = aggregate_runs(runs)
    schema = (
        '{"policy": "...", "metrics": {'
        + ", ".join(f'"{key}"' for key in REQUIRED_METRICS)
        + "}}"
    )
    return render_markdown(
        rows,
        "Live-cluster results (externally measured; not reproducible from this "
        f"repository alone). Schema per arm: {schema}.",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _forecast_horizon_windows(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(
            f"forecast horizon windows must be >= 1, got {parsed}"
        )
    return parsed


def _forecast_period_windows(value: str) -> int:
    parsed = int(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError(
            f"forecast period windows must be >= 2, got {parsed}"
        )
    return parsed


def _damping_factor(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"damping factor must be a number in [0, 1], got {value!r}"
        ) from exc
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError(
            f"damping factor must be a number in [0, 1], got {value!r}"
        )
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", help="run the offline policy comparison")
    sim.add_argument("--preset", choices=sorted(PRESETS), default="paper-5min")
    sim.add_argument("--seeds", default="0", help="comma-separated seeds (default 0)")
    sim.add_argument("--policies", default=",".join(POLICIES))
    sim.add_argument("--capacity-profile", choices=["paper-gpu", "local-m4"])
    sim.add_argument("--duration", type=float)
    sim.add_argument("--qps-low", type=float)
    sim.add_argument("--qps-high", type=float)
    sim.add_argument("--startup-delay", type=float)
    sim.add_argument("--max-replicas", type=int)
    sim.add_argument("--slo-ttft-ms", type=float)
    sim.add_argument("--autopilot-window-seconds", type=int)
    sim.add_argument("--autopilot-cooldown-windows", type=int)
    sim.add_argument(
        "--autopilot-cost-mode",
        choices=["balanced", "cost_saver"],
        help="Cost profile for the autopilot arm (default: preset balanced)",
    )
    sim.add_argument(
        "--autopilot-headroom-threshold",
        type=float,
        help="Explicit headroom threshold in [0.65, 0.85] overriding --autopilot-cost-mode",
    )
    sim.add_argument(
        "--autopilot-forecast-period-windows",
        type=_forecast_period_windows,
        help=(
            "Opt-in seasonal feed-forward period in control windows (>=2); "
            "omit to disable forecast sizing"
        ),
    )
    sim.add_argument(
        "--autopilot-forecast-horizon-windows",
        type=_forecast_horizon_windows,
        help=(
            "Opt-in forecast lookahead in control windows (>=1); the "
            "periodic-40min preset uses 4 for its 60s cold start at 15s windows"
        ),
    )
    sim.add_argument(
        "--autopilot-scale-down-damping-factor",
        type=_damping_factor,
        help=(
            "Scale-down damping factor in [0, 1] (default 0.5): step is "
            "max(1, ceil(gap * factor)); 1 disables damping"
        ),
    )
    sim.add_argument(
        "--autopilot-forecast-damping-factor",
        type=_damping_factor,
        help=(
            "Forecast scale-up damping factor in [0, 1] (default 0.5); "
            "safety-driven reactive scale-ups are never damped"
        ),
    )
    sim.add_argument("--out", help="directory for results.json and report.md")
    sim.add_argument(
        "--note",
        default=None,
        help="override the header note in the generated markdown",
    )

    ana = sub.add_parser("analyze", help="compare externally recorded live results")
    ana.add_argument("--inputs", nargs="+", required=True, type=Path)
    ana.add_argument("--out", help="directory for report.md")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "simulate":
        seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        policies = [part.strip() for part in args.policies.split(",") if part.strip()]
        unknown = [p for p in policies if p not in POLICY_FACTORIES]
        if unknown:
            parser.error(f"unknown policies: {', '.join(unknown)}")
        overrides = {
            "capacity_profile": args.capacity_profile,
            "duration": args.duration,
            "qps_low": args.qps_low,
            "qps_high": args.qps_high,
            "startup_delay": args.startup_delay,
            "max_replicas": args.max_replicas,
            "slo_ttft_ms": args.slo_ttft_ms,
            "autopilot_window_seconds": args.autopilot_window_seconds,
            "autopilot_cooldown_windows": args.autopilot_cooldown_windows,
            "autopilot_cost_mode": args.autopilot_cost_mode,
            "autopilot_headroom_threshold": args.autopilot_headroom_threshold,
            "autopilot_forecast_period_windows": (
                args.autopilot_forecast_period_windows
            ),
            "autopilot_forecast_horizon_windows": (
                args.autopilot_forecast_horizon_windows
            ),
            "autopilot_scale_down_damping_factor": (
                args.autopilot_scale_down_damping_factor
            ),
            "autopilot_forecast_damping_factor": (
                args.autopilot_forecast_damping_factor
            ),
        }
        started = time.monotonic()
        rows, metadata = run_simulation(
            preset=args.preset,
            seeds=seeds,
            policies=policies,
            overrides={k: v for k, v in overrides.items() if v is not None},
            live_header=args.note,
        )
        metadata["elapsed_s"] = round(time.monotonic() - started, 2)
        header = (
            f"# Autoscaler benchmark — {args.preset}\n\n"
            f"{metadata['description']} · profile `{metadata['capacity_profile']}`"
            f" · seeds {seeds}\n\n"
            "> Simulation: KEDA / llm-d / dynamo arms are reference "
            "reimplementations of published control logic; the autopilot arm "
            "drives the real `analyze_telemetry` + `decide_actions`. Server "
            "capacity is an abstract fluid model — compare arms within one "
            "profile, not against hardware datasheets."
        )
        report = render_markdown(rows, header)
        print(report)
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "results.json").write_text(
                json.dumps({"metadata": metadata, "aggregate": rows}, indent=2) + "\n",
                encoding="utf-8",
            )
            (out / "report.md").write_text(report, encoding="utf-8")
        return 0
    if args.command == "analyze":
        report = analyze_live(args.inputs)
        print(report)
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "report.md").write_text(report, encoding="utf-8")
        return 0
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
