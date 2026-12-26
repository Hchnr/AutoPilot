"""Deterministic fluid simulation and aggregation for the benchmark.

Extracted from ``scripts/autoscaler_benchmark.py``: the simulator runs every
policy against one shared workload trace and reports the same metrics.
"""

from __future__ import annotations

import random
import statistics
import sys
from collections import deque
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

# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------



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



