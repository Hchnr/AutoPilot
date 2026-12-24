# Autoscaler Benchmark: AutoPilot vs KEDA, llm-d and Dynamo

[`scripts/autoscaler_benchmark.py`](../scripts/autoscaler_benchmark.py) implements
the minimal acceptance benchmark against the mainstream autoscaling references:
one shared workload trace, four policies behind the same interface, the same
metrics, and the same capacity model.

## What is compared

| Arm | What runs | Notes |
|---|---|---|
| `keda` | Reference implementation of KEDA (Prometheus scaler) + HPA behaviour | 15s poll, proportional `ceil(replicas × waiting / target)` scale-up, 60s scale-down stabilization, no forecast, no startup-delay awareness |
| `llm-d` | Reference implementation of llm-d's documented SLO-aware signals | 15s poll, desired replicas from observed offered token rate (30s window) against the capacity profile with headroom 1.1, plus a latency-overrun control law (`min(4, p95 / SLO)`) and 60s scale-down stabilization |
| `dynamo` | Reference two-loop planner in the style of NVIDIA Dynamo Planner | Slow throughput loop (60s: EWMA α=0.3 + linear-trend forecast over `startup_delay + 60s` lead time, 20% margin, performance-model floor) and fast load loop (15s: ±1 on queue > 5 or p95 > SLO) |
| `autopilot` | **The real as-shipped controller**: `analyze_telemetry` + `decide_actions` + `SafeguardEngine` from `autopilot.reconciler` | Telemetry is built from each simulated 300s window (request rate, queue depth, p95 TTFT/ITL, busy-slot GPU utilization); the resulting actions are recorded in `results.json` |

The three reference arms are **reimplementations of published control logic, not
the actual KEDA / llm-d EPP / Dynamo binaries**. They are deliberately given the
friendly assumptions their docs promise (direct proportional jumps for KEDA/HPA,
SLO-ratio control for llm-d, trend forecasting for Dynamo). The AutoPilot arm is
not a model of our controller — it executes the real decision engine, including
the fixed 300s window and 3-consecutive-window safeguard.

## Workload and metrics

Default preset `paper-5min`: 5 → 15 → 5 QPS over 5 minutes (20% low, 20% ramp,
40% high, 20% down), Pareto input lengths 256–4096 (α = 1.5), 256 output tokens,
60s cold start, 1–4 replicas, TTFT SLO 2000ms. Arrivals are Poisson, sampled
independently per seed; the same seed gives the same arrivals to every arm.

The server is an **abstract fluid model**: each replica has a prefill token
budget, a decode token budget and 32 slots; a request consumes prefill then
decode work. `paper-gpu` (prefill 15000 tok/s, decode 3000 tok/s) is chosen so
1–4 replicas span the 5–15 QPS demand range — it is an assumption, not a
measurement. `local-m4` reads the measured profile shipped in
`examples/scenario_4_local_llamacpp/runtime_profiles.yaml`.

Metrics (every arm, defined in the script):

- `time_to_capacity_s` — seconds from demand first requiring peak replicas to
  that capacity being ready (`n/a` if never reached)
- `ttft_violation_rate` — share of requests whose TTFT exceeds the SLO
- `p95_ttft_ms`, `p95_itl_ms`
- `replica_oscillations` — direction reversals of the replica count
- `replica_seconds` / `cost_per_1k_requests` — cost proxy

## Results (5 seeds, mean ± population std)

`paper-5min`:

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 41.5 ± 0.0 | 37.7% ± 13.1% | 22212 ± 9650 | 16 ± 0 | 0.0 ± 0.0 | 287 ± 10 |
| llm-d | 47.5 ± 7.3 | 45.5% ± 5.1% | 26771 ± 4553 | 16 ± 1 | 0.4 ± 0.5 | 278 ± 4 |
| dynamo | 44.5 ± 11.2 | 37.8% ± 15.8% | 19455 ± 10745 | 16 ± 1 | 0.0 ± 0.0 | 285 ± 13 |
| autopilot | n/a | 86.5% ± 0.5% | 209118 ± 3780 | 20 ± 0 | 0.0 ± 0.0 | 92 ± 1 |

`slow-ramp-30min` (5 → 15 → 5 QPS over 30 min, so 300s windows get several
decision points):

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 0.0 ± 0.0 | 0.8% ± 0.6% | 418 ± 115 | 9 ± 1 | 0.0 ± 0.0 | 326 ± 13 |
| llm-d | 34.4 ± 27.3 | 2.8% ± 1.0% | 1357 ± 283 | 14 ± 1 | 4.6 ± 0.8 | 236 ± 2 |
| dynamo | 0.0 ± 0.0 | 0.1% ± 0.0% | 239 ± 15 | 7 ± 0 | 1.8 ± 1.8 | 328 ± 4 |
| autopilot | n/a | 91.0% ± 1.0% | 336899 ± 73924 | 20 ± 0 | 0.0 ± 0.0 | 130 ± 7 |

`local-m4-5min` (measured M4 profile, 0.4 → 1.2 → 0.4 QPS, 20s cold start):

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 24.5 ± 6.0 | 26.3% ± 4.9% | 15659 ± 3031 | 94 ± 0 | 0.2 ± 0.4 | 3068 ± 101 |
| llm-d | 18.9 ± 18.9 | 4.6% ± 4.7% | 1645 ± 764 | 50 ± 24 | 1.2 ± 0.4 | 3239 ± 308 |
| dynamo | 8.6 ± 10.5 | 8.7% ± 7.0% | 3262 ± 1989 | 60 ± 20 | 2.8 ± 1.5 | 3229 ± 339 |
| autopilot | n/a | 83.2% ± 1.8% | 171149 ± 19625 | 94 ± 0 | 0.0 ± 0.0 | 1101 ± 54 |

Reproduce:

```bash
python scripts/autoscaler_benchmark.py simulate \
  --preset paper-5min --seeds 0,1,2,3,4 --out /tmp/bench_paper
python scripts/autoscaler_benchmark.py simulate \
  --preset slow-ramp-30min --seeds 0,1,2,3,4 --out /tmp/bench_slow
python scripts/autoscaler_benchmark.py simulate \
  --preset local-m4-5min --seeds 0,1,2,3,4 --out /tmp/bench_m4
```

## Acceptance verdict

The minimal acceptance bar was: under a shared trace, at least one dimension
must show a statistically meaningful advantage over the references, and any
dimension where AutoPilot loses must be disclosed honestly.

**AutoPilot does not meet that bar today.** It loses on time-to-capacity (the
fixed 300s window cannot observe congestion until long after a 15s poller has
already reacted, and it never reaches peak capacity in these 5–30 minute
traces), on TTFT violation rate and p95 TTFT (often by an order of magnitude),
and ties at zero oscillations while spending the least capacity only because it
under-provisions. In `slow-ramp-30min` the only action fires at the 1200s
window boundary (1 → 2 replicas) after a backlog of thousands of requests has
already accumulated; the next action is blocked by the 3-window cooldown and
lane cooldown, and a second scale-up only happens during the drain.

What the benchmark does establish is that the comparison is reproducible and
that the as-shipped controller's gap is a control-cadence gap: the decision
logic is correct given its telemetry, but the 300s window + 3-window
confirmation + 3-window cooldown compound into a 15–20 minute reaction time.
Closing it requires short-cadence sampling/prediction in `reconcile`, not
different thresholds. Re-run this script after any such change; the expected
direction is `time_to_capacity_s` going from `n/a` to a finite number and
`ttft_violation_rate` approaching the reference arms.

## Live-cluster results

To compare actual deployed binaries instead of reference implementations, run
each autoscaler on a real cluster, export one JSON per arm (repeat the same
`policy` for multiple runs/seeds; metrics are averaged), and render the same
table:

```json
{
  "policy": "keda",
  "seed": 0,
  "metrics": {
    "time_to_capacity_s": 42.0,
    "ttft_violation_rate": 0.38,
    "p95_ttft_ms": 22000,
    "p95_itl_ms": 16,
    "replica_oscillations": 0,
    "replica_seconds": 290,
    "requests": 1000
  }
}
```

```bash
python scripts/autoscaler_benchmark.py analyze \
  --inputs keda_0.json keda_1.json llm-d_0.json dynamo_0.json autopilot_0.json \
  --out /tmp/bench_live
```

`analyze` validates `policy`, `metrics`, and the seven required metric keys,
derives `cost_per_1k_requests` from `replica_seconds / requests` when omitted,
and labels the table as externally measured. Live numbers are not reproducible
from this repository alone and are never mixed with simulator output.

## Limitations and honesty notes

- The simulator is a fluid model, not a GPU queueing simulation: compare arms
  within one capacity profile, never against hardware datasheets or papers.
- Reference arms encode the authors' reading of public docs (KEDA/HPA
  proportional scaling, llm-d EPP SLO signals, Dynamo two-loop planner with ±1
  fast loop). They grant those arms strong assumptions; a different reading of
  the docs could shift absolute numbers by a factor, though not the ordering
  driven by the 300s window.
- `autopilot` here runs reconcile over synthetic telemetry; real-cluster
  noise, model warmup and prefix-cache effects are not simulated. Use
  `analyze` for live results.
- `time_to_capacity_s` is `n/a` whenever peak advantage is never reached, which
  is the normal case for the as-shipped controller in these traces; it is not
  averaged as zero.
