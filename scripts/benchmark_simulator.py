"""Deterministic fluid simulation and aggregation for the benchmark.

Extracted from ``scripts/autoscaler_benchmark.py``: the simulator runs every
policy against one shared workload trace and reports the same metrics.
"""

from __future__ import annotations

import hashlib
import math
import random
import statistics
import sys
from bisect import bisect_left
from collections import deque
from dataclasses import asdict, replace
from heapq import heappop, heappush
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
_ROOT = _SCRIPT_DIR.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from benchmark_model import (  # noqa: E402
    PAPER_GPU_PROFILE,
    POLICIES,
    PRESETS,
    TABLE_COLUMNS,
    CapacityProfile,
    ClusterView,
    TraceSpec,
    _frange,
    _mean,
    _nearest_rank_p95,
    _poisson,
    _sample_input_tokens,
    _weighted_p95,
    load_local_m4_profile,
    offered_qps,
    required_replicas,
)
from benchmark_policies import (  # noqa: E402
    POLICY_FACTORIES,
    AutoPilotPolicy,
    _Active,
    _PolicyStats,
    _Request,
)
from benchmark_provenance import code_provenance  # noqa: E402

from autopilot.loader import load_traffic  # noqa: E402


def _serve_interval(
    start: float,
    end: float,
    ready: int,
    waiting: deque[_Request],
    active: list[_Active],
    profile: CapacityProfile,
    pending_ttfts: list[tuple[float, float]],
    pending_itls: list[tuple[float, float, float]],
    stats: _PolicyStats,
) -> float:
    """Admit arrived requests and advance the fleet until the next arrival."""
    duration = end - start
    if duration <= 0.0 or ready == 0:
        return 0.0

    free_slots = max(0, ready * profile.slots - len(active))
    for _ in range(min(free_slots, len(waiting))):
        request = waiting.popleft()
        active.append(_Active(request, float(request.input_tokens), float(request.output_tokens)))
    if not active:
        return 0.0

    # Share the fleet's work evenly throughout this interval. Reassign the
    # shares at the next boundary when the set of active requests may change.
    replica_share = ready / len(active)
    work_budget = replica_share * duration
    used_work = 0.0
    still_active = []
    for item in active:
        prefill_work = min(work_budget, item.prefill_left / profile.prefill_tps)
        used_work += prefill_work
        item.prefill_left -= prefill_work * profile.prefill_tps
        if not item.decoding and item.prefill_left <= 1e-9:
            item.prefill_left = 0.0
            first_token_time = start + prefill_work / replica_share + profile.base_ttft_ms / 1000.0
            ttft_ms = (first_token_time - item.request.arrival) * 1000.0
            item.request.ttft_ms = ttft_ms
            item.decoding = True
            stats.ttft_ms.append(ttft_ms)
            heappush(pending_ttfts, (first_token_time, ttft_ms))

        decode_budget = work_budget - prefill_work
        decoded = min(item.decode_left, decode_budget * profile.decode_tps)
        if item.decoding and decoded > 0.0:
            itl_ms = 1000.0 / (replica_share * profile.decode_tps) + profile.base_itl_ms
            decode_work = decoded / profile.decode_tps
            delivered_at = (
                start + (prefill_work + decode_work) / replica_share + profile.base_ttft_ms / 1000.0
            )
            heappush(pending_itls, (delivered_at, itl_ms, decoded))
            stats.itl_samples.append((itl_ms, decoded))
            item.decode_left -= decoded
            used_work += decode_work
        if not item.decoding or item.decode_left > 1e-6:
            still_active.append(item)
    active[:] = still_active
    return used_work


def simulate(
    policy_name: str,
    profile: CapacityProfile,
    spec: TraceSpec,
    *,
    drain_limit: float = 900.0,
    replay_requests: list[_Request] | None = None,
) -> dict[str, Any]:
    """Run one policy on one seed; returns metrics plus diagnostic extras."""
    rng = random.Random(spec.seed)
    policy = POLICY_FACTORIES[policy_name](profile, spec)
    dt = spec.dt
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("simulation tick must be finite and positive")
    ready = 1
    starting: list[list[float]] = []  # [ready_time, count]
    waiting: deque[_Request] = deque()
    active: list[_Active] = []
    stats = _PolicyStats()
    recent_ttfts: deque[tuple[float, float]] = deque()
    recent_arrivals: deque[tuple[float, int]] = deque()
    pending_ttfts: list[tuple[float, float]] = []
    pending_itls: list[tuple[float, float, float]] = []
    last_arrivals = 0
    last_input = 0
    last_output = 0
    last_ttfts: list[float] = []
    last_itl: list[tuple[float, float]] = []
    last_busy = 0.0

    # Recorded traces use one-second observed token-work buckets as the
    # hindsight reference for capacity-gap reporting. Policies still consume
    # only the completed arrivals and metrics in their ClusterView.
    work_by_second: dict[int, float] = {}
    if replay_requests is not None:
        for request in replay_requests:
            bucket = int(request.arrival)
            work_by_second[bucket] = work_by_second.get(bucket, 0.0) + (
                request.input_tokens / profile.prefill_tps
                + request.output_tokens / profile.decode_tps
            )

    def demand_at(time_s: float) -> int:
        if replay_requests is not None:
            return max(1, math.ceil(work_by_second.get(int(time_s), 0.0)))
        return required_replicas(offered_qps(spec, time_s), profile, spec)

    peak_required = 1
    for probe_t in _frange(0.0, spec.duration, 1.0):
        peak_required = max(
            peak_required,
            demand_at(probe_t),
        )

    max_time = spec.duration + drain_limit
    replay_times = [request.arrival for request in replay_requests or []]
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

        tick_end = min(t + dt, max_time)
        # 2. Read observed state and ask the policy before scheduling future
        # arrivals. The previous tick's metrics are complete at this point.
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

        # 3. Apply the desired replica count.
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

        # 4. Sample arrivals for the portion of the tick inside the trace.
        # The trace RNG is independent of service and uses the same draw order
        # in every arm. Sorting preserves arrival order for FIFO admission.
        arrival_span = max(0.0, min(tick_end, spec.duration) - t)
        if replay_requests is None:
            lam = offered_qps(spec, t)
            arrivals_this_tick = _poisson(rng, lam * arrival_span) if lam > 0 else 0
            new_requests = []
            for _ in range(arrivals_this_tick):
                input_tokens = _sample_input_tokens(rng, spec)
                new_requests.append(
                    _Request(t + rng.random() * arrival_span, input_tokens, spec.output_tokens)
                )
        else:
            left = bisect_left(replay_times, t)
            right = bisect_left(replay_times, t + arrival_span)
            # Each arm must get fresh mutable _Request instances.
            new_requests = [
                _Request(item.arrival, item.input_tokens, item.output_tokens)
                for item in replay_requests[left:right]
            ]
            arrivals_this_tick = len(new_requests)

        # 5. Process only work present in each interval, then enqueue the next
        # arrival. Finish the tick before publishing metrics to the controller.
        cursor = t
        used_work = 0.0
        for request in sorted(new_requests, key=lambda request: request.arrival):
            used_work += _serve_interval(
                cursor, request.arrival, ready, waiting, active, profile, pending_ttfts, pending_itls, stats
            )
            waiting.append(request)
            cursor = request.arrival
        used_work += _serve_interval(
            cursor, tick_end, ready, waiting, active, profile, pending_ttfts, pending_itls, stats
        )
        tick_ttfts = []
        while pending_ttfts and pending_ttfts[0][0] <= tick_end:
            observed_at, value = heappop(pending_ttfts)
            recent_ttfts.append((observed_at, value))
            tick_ttfts.append(value)
        tick_itl = []
        while pending_itls and pending_itls[0][0] <= tick_end:
            _, itl_ms, tokens = heappop(pending_itls)
            tick_itl.append((itl_ms, tokens))
        capacity_work = ready * (tick_end - t)
        tick_busy = min(1.0, used_work / capacity_work) if capacity_work > 0 else 0.0

        # 6. Bookkeeping: cost, capacity gap, recent arrivals.
        if t < spec.duration:
            stats.replica_seconds += allocated * arrival_span
            required = demand_at(t)
            if required >= peak_required and stats.cross_t is None:
                stats.cross_t = t
            if (
                stats.cross_t is not None
                and stats.ready_capacity_t is None
                and ready >= peak_required
            ):
                stats.ready_capacity_t = t
            if ready < required:
                stats.capacity_gap_seconds += arrival_span

        recent_arrivals.append((t, arrivals_this_tick))
        stats.requests += arrivals_this_tick
        last_busy = tick_busy
        last_arrivals = arrivals_this_tick
        last_input = sum(request.input_tokens for request in new_requests)
        last_output = sum(request.output_tokens for request in new_requests)
        last_ttfts = tick_ttfts
        last_itl = tick_itl
        t = tick_end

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
    trace_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    spec_meta = PRESETS[preset]
    capacity_profile_name = overrides.get("capacity_profile") or spec_meta[
        "capacity_profile"
    ]
    profile = (
        load_local_m4_profile()
        if capacity_profile_name == "local-m4"
        else PAPER_GPU_PROFILE
    )
    base = {key: value for key, value in spec_meta.items() if key != "description"}
    base.pop("capacity_profile", None)
    base.update({
        key: value for key, value in overrides.items()
        if key != "capacity_profile" and value is not None
    })
    replay_requests = None
    trace_source = None
    if trace_path is not None:
        before = hashlib.sha256(trace_path.read_bytes()).hexdigest()
        records = sorted(load_traffic(trace_path), key=lambda record: record.timestamp_ms)
        after = hashlib.sha256(trace_path.read_bytes()).hexdigest()
        if before != after:
            raise ValueError(f"{trace_path}: trace changed while being read")
        if not records:
            raise ValueError(f"{trace_path}: trace has no requests")
        if any(record.output_tokens < 1 for record in records):
            raise ValueError(f"{trace_path}: every replay request must have at least one output token")
        first_timestamp = records[0].timestamp_ms
        replay_requests = [
            _Request((record.timestamp_ms - first_timestamp) / 1000.0,
                     record.input_tokens, record.output_tokens)
            for record in records
        ]
        last_arrival = replay_requests[-1].arrival
        duration = base.get("duration") if "duration" in overrides else last_arrival + 1.0
        if duration <= last_arrival:
            raise ValueError("trace duration must extend beyond its last arrival")
        counts: dict[int, int] = {}
        for request in replay_requests:
            bucket = int(request.arrival)
            counts[bucket] = counts.get(bucket, 0) + 1
        base.update(
            duration=duration,
            qps_low=0.0,
            qps_high=max(counts.values()),
            expected_input_tokens=sum(r.input_tokens for r in replay_requests) / len(replay_requests),
            output_tokens=round(sum(r.output_tokens for r in replay_requests) / len(replay_requests)),
        )
        trace_source = {
            "type": "recorded_jsonl",
            "sha256": before,
            "requests": len(records),
            "time_origin": "earliest request, normalized to zero",
            "capacity_baseline": "one-second observed token-work buckets",
            "ignored_fields": ["prefix_id", "priority"],
        }
    trace_spec = TraceSpec(**base)
    trace = asdict(trace_spec)
    trace.pop("seed")
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        spec = replace(trace_spec, seed=seed)
        for policy in policies:
            runs.append(simulate(policy, profile, spec, replay_requests=replay_requests))
    rows = aggregate_runs(runs)
    metadata = {
        "result_kind": "simulation",
        "workload_source": trace_source or {"type": "synthetic"},
        "provenance": code_provenance(),
        "preset": preset,
        "description": (
            f"{'recorded trace' if trace_source else trace_spec.shape + ' workload'}, {trace_spec.duration:g} s, "
            f"{trace_spec.qps_low:g}–{trace_spec.qps_high:g} RPS, "
            f"{trace_spec.startup_delay:g} s cold start, 1–{trace_spec.max_replicas} replicas"
        ),
        "capacity_profile": profile.name,
        "profile": {
            "prefill_tps": profile.prefill_tps,
            "decode_tps": profile.decode_tps,
            "slots": profile.slots,
            "base_ttft_ms": profile.base_ttft_ms,
            "base_itl_ms": profile.base_itl_ms,
        },
        "trace": {**trace, "seeds": seeds},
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



