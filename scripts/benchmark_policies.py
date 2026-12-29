"""Policy arms for the offline autoscaler benchmark.

``KedaPolicy``, ``LlmDSloPolicy`` and ``DynamoTwoLoopPolicy`` are reference
reimplementations of published control loops; ``AutoPilotPolicy`` drives the
real reconcile decision engine from :mod:`autopilot.reconciler`.
"""

from __future__ import annotations

import math
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
_ROOT = _SCRIPT_DIR.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from benchmark_model import (  # noqa: E402
    CapacityProfile,
    ClusterView,
    TraceSpec,
    _mean,
    _nearest_rank_p95,
    _weighted_p95,
    request_work_seconds,
)

from autopilot.models.plan import DeploymentPlan  # noqa: E402
from autopilot.models.slo import SloConstraints  # noqa: E402
from autopilot.models.telemetry import TelemetryRecord  # noqa: E402
from autopilot.reconciler.analyzer import analyze_telemetry  # noqa: E402
from autopilot.reconciler.decision_engine import decide_actions  # noqa: E402
from autopilot.reconciler.safeguards import SafeguardEngine  # noqa: E402
from autopilot.reconciler.state import window_index  # noqa: E402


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
    itl_samples: list[tuple[float, float]] = field(default_factory=list)
    requests: int = 0
    replica_seconds: float = 0.0
    events: list[tuple[float, int]] = field(default_factory=list)
    capacity_gap_seconds: float = 0.0
    cross_t: float | None = None
    ready_capacity_t: float | None = None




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
        self._itl: list[tuple[float, float]] = []
        self._queue_samples: list[float] = []
        self._busy_samples: list[float] = []

    def on_tick(self, view: ClusterView) -> int:
        if view.t <= 0:
            return self.desired  # No completed tick to count yet.
        self._elapsed += view.dt
        self._arrivals += view.arrivals
        self._ttft.extend(view.ttft_ms_this_tick)
        self._itl.extend(view.itl_samples_this_tick)
        self._queue_samples.append(float(view.waiting))
        self._busy_samples.append(view.busy_fraction)
        boundary = (self.window_no + 1) * self.window_seconds
        if view.t + 1e-9 >= boundary:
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



