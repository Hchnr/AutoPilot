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
| `autopilot` | **The real controller**: `analyze_telemetry` + `decide_actions` + `SafeguardEngine` from `autopilot.reconciler` | Runs on the short control cadence (`--autopilot-window-seconds`, default 15s; `--autopilot-cooldown-windows`, default 1 — matching the reference poll intervals). Telemetry is built from each window (request rate, queue depth, p95 TTFT/ITL, busy-work utilization fraction); actions are recorded in `results.json`. Pass `--autopilot-window-seconds 300 --autopilot-cooldown-windows 3` for the legacy 5-minute cadence. |

The three reference arms are **reimplementations of published control logic, not
the actual KEDA / llm-d EPP / Dynamo binaries**. They are deliberately given the
friendly assumptions their docs promise (direct proportional jumps for KEDA/HPA,
SLO-ratio control for llm-d, trend forecasting for Dynamo). The AutoPilot arm is
not a model of our controller — it executes the real decision engine, including
its 3-consecutive-window confirmation, 5-window scale-down and safeguard engine;
only the observation-window width and cooldown are configured explicitly so the
same code can be evaluated at 15s and at the legacy 300s cadence.

The control cadence is configurable end-to-end: `reconcile --window-seconds N
--cooldown-windows M`, and `verify --emit-telemetry --telemetry-window-seconds N`.
Defaults for the CLI remain 300s / 3 windows for compatibility with historical
5-minute telemetry files; the benchmark's AutoPilot arm defaults to 15s / 1,
which corresponds to `--window-seconds 15 --cooldown-windows 1` in production.
`reconcile` also ignores state left by a different window width instead of
applying a stale window index as a cooldown.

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

`paper-5min` (short-cadence AutoPilot: 15s window, 1-window cooldown):

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 41.5 ± 0.0 | 37.7% ± 13.1% | 22212 ± 9650 | 16 ± 0 | 0.0 ± 0.0 | 287 ± 10 |
| llm-d | 47.5 ± 7.3 | 45.5% ± 5.1% | 26771 ± 4553 | 16 ± 1 | 0.4 ± 0.5 | 278 ± 4 |
| dynamo | 44.5 ± 11.2 | 37.8% ± 15.8% | 19455 ± 10745 | 16 ± 1 | 0.0 ± 0.0 | 285 ± 13 |
| autopilot | 77.0 ± 7.3 | 69.4% ± 5.0% | 42113 ± 4410 | 19 ± 0 | 0.0 ± 0.0 | 252 ± 7 |

`slow-ramp-30min` (5 → 15 → 5 QPS over 30 min):

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 0.0 ± 0.0 | 0.8% ± 0.6% | 418 ± 115 | 9 ± 1 | 0.0 ± 0.0 | 326 ± 13 |
| llm-d | 34.4 ± 27.3 | 2.8% ± 1.0% | 1357 ± 283 | 15 ± 1 | 4.6 ± 0.8 | 236 ± 2 |
| dynamo | 0.0 ± 0.0 | 0.1% ± 0.0% | 239 ± 15 | 7 ± 0 | 1.8 ± 1.8 | 328 ± 4 |
| autopilot | 0.0 ± 0.0 | 2.1% ± 1.5% | 706 ± 290 | 11 ± 2 | 0.2 ± 0.4 | 301 ± 33 |

`local-m4-5min` (measured M4 profile, 0.4 → 1.2 → 0.4 QPS, 20s cold start):

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 24.5 ± 6.0 | 26.3% ± 4.9% | 15659 ± 3031 | 94 ± 0 | 0.2 ± 0.4 | 3068 ± 101 |
| llm-d | 18.9 ± 18.9 | 4.6% ± 4.7% | 1645 ± 764 | 50 ± 24 | 1.2 ± 0.4 | 3239 ± 308 |
| dynamo | 8.6 ± 10.5 | 8.7% ± 7.0% | 3262 ± 1989 | 60 ± 20 | 2.8 ± 1.5 | 3229 ± 339 |
| autopilot | 60.0 ± 48.9 | 32.1% ± 12.9% | 19374 ± 11729 | 88 ± 12 | 0.0 ± 0.0 | 2792 ± 198 |

Before the cadence change (300s window, 3-window cooldown, old busy-slot
utilization proxy) the AutoPilot arm scored 86.5% violations / `n/a`
time-to-capacity on `paper-5min`, 91.0% / 336899ms p95 on `slow-ramp-30min`,
and 83.2% on `local-m4-5min`.

Reproduce (the AutoPilot arm uses 15s / 1 by default; add
`--autopilot-window-seconds 300 --autopilot-cooldown-windows 3` to see the
legacy cadence):

```bash
python scripts/autoscaler_benchmark.py simulate \
  --preset paper-5min --seeds 0,1,2,3,4 --out /tmp/bench_paper
python scripts/autoscaler_benchmark.py simulate \
  --preset slow-ramp-30min --seeds 0,1,2,3,4 --out /tmp/bench_slow
python scripts/autoscaler_benchmark.py simulate \
  --preset local-m4-5min --seeds 0,1,2,3,4 --out /tmp/bench_m4
```

For a real cluster use the matching cadence flags:

```bash
autopilot verify ... --emit-telemetry --telemetry-window-seconds 15
autopilot reconcile --plan ... --telemetry ... --output ... \
  --window-seconds 15 --cooldown-windows 1
```

## Acceptance verdict

The minimal acceptance bar was: under a shared trace, at least one dimension
must show a statistically meaningful advantage over the references, and any
dimension where AutoPilot loses must be disclosed honestly.

**The cadence fix closes the 10x gap on long ramps, but does not make AutoPilot
the best controller on every trace.** On `slow-ramp-30min`, lowering the
observation window from 300s to 15s and the cooldown from 3 windows to 1 cuts
TTFT violations from 91.0% to 2.1% and p95 TTFT from 336899ms to 706ms, reaches
peak capacity before demand requires it (time-to-capacity 0s), and produces
significantly lower p95 TTFT and fewer oscillations than `llm-d` (706ms vs
1357ms; 0.2 vs 4.6 oscillations) while staying within the reference cost band.
On `local-m4-5min`, oscillations drop to zero and cost is the lowest of the
four arms (2792 vs 3068–3239 replica-s/1k), though p95/violations still trail
KEDA/llm-d/Dynamo.

Two honest gaps remain: on the 5-minute burst `paper-5min`, AutoPilot is still
last on latency (69.4% violations vs 37.7% for KEDA) because 3-window
confirmation at 15s (45s) plus startup delay and +1 scale steps still react
slower than KEDA's immediate proportional jump; on `local-m4-5min` the 20s cold
start and 15s cadence still miss the short ramp compared with the references.
Closing those requires faster confirmation or predictive scale-up/proportional
increments, not a shorter window alone. The benchmark now shows both sides:
a clear, statistically visible win on smooth ramps, and an honest loss on short
bursts.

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
  the docs could shift absolute numbers by a factor, though not the ordering driven
  by observation cadence and confirmation rules.
- `autopilot` here runs reconcile over synthetic telemetry; real-cluster
  noise, model warmup and prefix-cache effects are not simulated. Use
  `analyze` for live results.
- `time_to_capacity_s` is `n/a` whenever peak capacity is never reached; it is
  not averaged as zero.
- The benchmark's AutoPilot arm reports `busy_fraction` (work consumed / replica
  capacity) as `gpu_utilization`; the earlier busy-slot proxy understated GPU
  utilization whenever concurrency was below `max_num_seqs` and caused spurious
  low-utilization scale-downs. `docs/benchmark.md` results are from the corrected
  proxy.
- CLI defaults for `reconcile` remain 300s / 3 windows so existing 5-minute
  telemetry fixtures keep their meaning; the fast 15s / 1 cadence is opt-in via
  `--window-seconds` / `--cooldown-windows` (and is the benchmark AutoPilot
  arm's default).
