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
import sys
import time
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
_ROOT = _SCRIPT_DIR.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from benchmark_analysis import (  # noqa: E402
    analyze_live,
    collect_live_runs,
    load_live_run,
    render_live,
)  # noqa: E402
from benchmark_model import (  # noqa: E402
    EXPECTED_INPUT_TOKENS,
    PAPER_GPU_PROFILE,
    POLICIES,
    PRESETS,
    REQUIRED_METRICS,
    TABLE_COLUMNS,
    CapacityProfile,
    TraceSpec,
    _frange,
    _mean,
    _nearest_rank_p95,
    _poisson,
    _sample_input_tokens,
    _weighted_p95,
    load_local_m4_profile,
    offered_qps,
    request_work_seconds,
    required_replicas,
)
from benchmark_policies import (  # noqa: E402
    POLICY_FACTORIES,
    AutoPilotPolicy,
    DynamoTwoLoopPolicy,
    KedaPolicy,
    LlmDSloPolicy,
    Policy,
)
from benchmark_simulator import (  # noqa: E402
    aggregate_runs,
    render_markdown,
    run_simulation,
    simulate,
)

__all__ = [
    "EXPECTED_INPUT_TOKENS",
    "PAPER_GPU_PROFILE",
    "POLICIES",
    "PRESETS",
    "REQUIRED_METRICS",
    "TABLE_COLUMNS",
    "CapacityProfile",
    "TraceSpec",
    "_frange",
    "_mean",
    "_nearest_rank_p95",
    "_poisson",
    "_sample_input_tokens",
    "_weighted_p95",
    "aggregate_runs",
    "analyze_live",
    "AutoPilotPolicy",
    "DynamoTwoLoopPolicy",
    "KedaPolicy",
    "LlmDSloPolicy",
    "POLICY_FACTORIES",
    "Policy",
    "load_live_run",
    "load_local_m4_profile",
    "offered_qps",
    "render_markdown",
    "request_work_seconds",
    "required_replicas",
    "run_simulation",
    "simulate",
]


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
    sim.add_argument("--trace", type=Path, help="Replay existing traffic JSONL using actual arrival times and token lengths")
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
        try:
            seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
        except ValueError:
            parser.error("--seeds must be a comma-separated list of integers")
        policies = [part.strip() for part in args.policies.split(",") if part.strip()]
        if not seeds or len(set(seeds)) != len(seeds):
            parser.error("--seeds must contain unique values")
        if not policies or len(set(policies)) != len(policies):
            parser.error("--policies must contain unique values")
        for option in ("duration", "slo_ttft_ms", "max_replicas"):
            value = getattr(args, option)
            if value is not None and (not math.isfinite(value) or value <= 0):
                parser.error(f"--{option.replace('_', '-')} must be finite and positive")
        for option in ("qps_low", "qps_high", "startup_delay"):
            value = getattr(args, option)
            if value is not None and (not math.isfinite(value) or value < 0):
                parser.error(f"--{option.replace('_', '-')} must be finite and non-negative")
        if args.trace is not None and len(seeds) != 1:
            parser.error("recorded traces are deterministic; use one seed per trace")
        if args.trace is not None and (args.qps_low is not None or args.qps_high is not None):
            parser.error("--qps-low/--qps-high cannot override recorded trace arrival rates")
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
        try:
            rows, metadata = run_simulation(
                preset=args.preset,
                seeds=seeds,
                policies=policies,
                overrides={k: v for k, v in overrides.items() if v is not None},
                live_header=args.note,
                trace_path=args.trace,
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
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
        try:
            runs, sources = collect_live_runs(args.inputs)
            report = render_live(runs, sources)
        except ValueError as exc:
            parser.error(str(exc))
        print(report)
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "report.md").write_text(report, encoding="utf-8")
            (out / "results.json").write_text(
                json.dumps({
                    "result_kind": "externally_measured",
                    "sources": sources,
                    "runs": runs,
                    "aggregate": aggregate_runs(runs),
                }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        return 0
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
