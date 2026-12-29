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
| `autopilot` | **The real controller**: `analyze_telemetry` + `decide_actions` + `SafeguardEngine` from `autopilot.reconciler` | Runs on the short control cadence (`--autopilot-window-seconds`, default 15s; `--autopilot-cooldown-windows`, default 1 — matching the reference poll intervals). Telemetry is built from each window (request rate, queue depth, p95 TTFT/ITL, busy-work utilization fraction); actions are recorded in `results.json`. Scale-up uses a proportional step (`ceil(replicas × max(1, p95 / SLO))`, capped at 4× per cycle and by the GPU budget); scale-down also shrinks proportionally (`ceil(replicas × util / low_threshold)`) and is asymmetrically damped to `max(1, ceil(gap × factor))` replicas per action (default `0.5`, configurable with `--autopilot-scale-down-damping-factor`; forecast steps use `--autopilot-forecast-damping-factor`), while reactive scale-ups stay undamped; a predictive branch pre-scales in the 80–100% TTFT band before the SLO is breached, including recent-jump corroboration from queue depth or request rate so a rapid ramp is not diluted by the half-vs-half trend; a single *mild* TTFT breach (below the 1.25× severe threshold, with GPU not saturated) is also eligible so a marginally-over-SLO ramp window does not wait two more windows while load evidence keeps rising. Pass `--autopilot-window-seconds 300 --autopilot-cooldown-windows 3` for the legacy 5-minute cadence. |

The three reference arms are **reimplementations of published control logic, not
the actual KEDA / llm-d EPP / Dynamo binaries**. They are deliberately given the
friendly assumptions their docs promise (direct proportional jumps for KEDA/HPA,
SLO-ratio control for llm-d, trend forecasting for Dynamo). The AutoPilot arm is
not a model of our controller — it executes the real decision engine, including
its 3-consecutive-window confirmation, 5-window scale-down, asymmetric scale-down/forecast damping and safeguard engine;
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
independently per seed. Every arm sees the same timed arrivals for a given
seed. The controller observes the queue at tick boundaries, and the fluid
model advances between arrivals within each tick. Requests join the FIFO
queue at their arrival time. TTFT measurements become visible to the
controller when the modeled tokens are delivered.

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

## Results (5 seeds, mean ± population standard deviation)

These tables use seeds 0–4 and the arrival-ordered simulator. The [historical
benchmark and ablations](https://github.com/Hchnr/AutoPilot/blob/1724d19800acd9e067bc225157ca77dddb8c1c78/docs/benchmark.md)
used a tick that admitted requests before their recorded arrival, so the
timing and policy outcomes are specific to that earlier model.

### `paper-5min`

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 47.5 ± 7.3 | 44.5% ± 2.9% | 27611 ± 3140 | 16 ± 0 | 1.0 ± 0.0 | 268 ± 3 |
| llm-d | 47.5 ± 7.3 | 43.9% ± 3.8% | 25471 ± 4504 | 16 ± 0 | 0.8 ± 0.4 | 274 ± 3 |
| dynamo | 50.5 ± 7.3 | 45.1% ± 6.9% | 23405 ± 7146 | 16 ± 0 | 0.4 ± 0.5 | 267 ± 11 |
| autopilot | 20.5 ± 7.3 | 22.5% ± 4.4% | 7972 ± 2052 | 16 ± 0 | 0.0 ± 0.0 | 305 ± 5 |

### `slow-ramp-30min`

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 124.4 ± 68.1 | 26.1% ± 2.0% | 9492 ± 1056 | 16 ± 0 | 9.8 ± 0.4 | 251 ± 9 |
| llm-d | 34.4 ± 27.3 | 1.1% ± 0.4% | 792 ± 124 | 9 ± 1 | 3.8 ± 1.0 | 231 ± 4 |
| dynamo | 41.2 ± 51.3 | 16.2% ± 3.9% | 8987 ± 2967 | 16 ± 0 | 14.8 ± 2.3 | 261 ± 9 |
| autopilot | 0.0 ± 0.0 | 0.3% ± 0.4% | 300 ± 39 | 6 ± 0 | 4.6 ± 0.8 | 320 ± 4 |

### `local-m4-5min`

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 24.5 ± 6.0 | 29.2% ± 3.3% | 16832 ± 1663 | 94 ± 0 | 1.0 ± 0.0 | 2771 ± 82 |
| llm-d | 18.9 ± 18.9 | 5.4% ± 4.9% | 1773 ± 697 | 48 ± 24 | 1.6 ± 1.2 | 3311 ± 329 |
| dynamo | 8.6 ± 10.5 | 14.8% ± 9.7% | 6129 ± 3961 | 67 ± 27 | 3.2 ± 1.5 | 3140 ± 329 |
| autopilot | 4.3 ± 8.6 | 2.4% ± 1.7% | 1252 ± 433 | 32 ± 10 | 0.2 ± 0.4 | 3390 ± 221 |

### Periodic trace with seasonal forecasting

`periodic-40min` repeats 1 → 12 → 1 QPS over four 10-minute cycles. Enabling
the forecast with `--autopilot-forecast-period-windows 40` lets AutoPilot use
the last two cycles for pre-scaling. The first-peak time-to-capacity is 74.5 s
in both modes because the forecaster first needs two complete cycles.

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 80.5 ± 7.3 | 27.9% ± 1.3% | 24592 ± 1382 | 16 ± 0 | 7.6 ± 1.2 | 315 ± 13 |
| llm-d | 74.5 ± 0.0 | 27.7% ± 0.7% | 24269 ± 678 | 16 ± 0 | 7.4 ± 0.8 | 354 ± 6 |
| dynamo | 59.5 ± 0.0 | 21.0% ± 3.0% | 16276 ± 2198 | 16 ± 0 | 13.0 ± 1.3 | 339 ± 13 |
| autopilot (forecast off) | 74.5 ± 0.0 | 27.0% ± 0.8% | 23933 ± 811 | 16 ± 0 | 6.2 ± 0.4 | 395 ± 3 |
| autopilot (forecast on) | 74.5 ± 0.0 | 13.4% ± 0.5% | 19253 ± 708 | 16 ± 0 | 6.0 ± 0.0 | 386 ± 8 |

The forecast lowers violations from 27.0% to 13.4% and reduces replica
oscillations from 6.2 to 6.0. The mean capacity gap falls from 307 s
to 155 s. The reference Dynamo arm reaches the first peak earlier and
reports a lower p95 TTFT. Forecasting still depends on usable capacity samples,
a representative periodic history, and a cold-start hint or explicit horizon.

### Cost-saver profile

`--autopilot-cost-mode cost_saver` raises the averaged GPU headroom threshold
from 70% to 75%. It lowers replica cost on the paper and slow-ramp workloads.
On paper, it takes longer to reach peak capacity and increases violations.
On the M4 workload it reduces replica cost with similar latency.

| preset | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| `paper-5min` | 29.5 ± 11.2 | 30.5% ± 7.8% | 15091 ± 5618 | 16 ± 0 | 0.0 ± 0.0 | 296 ± 11 |
| `slow-ramp-30min` | 0.0 ± 0.0 | 0.1% ± 0.1% | 332 ± 28 | 7 ± 0 | 3.4 ± 1.5 | 301 ± 6 |
| `local-m4-5min` | 4.3 ± 8.6 | 2.4% ± 1.7% | 1254 ± 432 | 32 ± 10 | 0.2 ± 0.4 | 3335 ± 299 |

## Results interpretation

AutoPilot in balanced mode had the lowest mean p95 TTFT and violation rate
on the paper, slow-ramp, and M4 workloads. It also used the most replica-seconds
per 1,000 requests across the four arms in those three runs. On the slow ramp,
its mean 4.6 replica oscillations exceeded llm-d's 3.8. These are descriptive
results from five seeds and the reference policies above.

## Reproduce

```bash
python scripts/autoscaler_benchmark.py simulate \
  --preset paper-5min --seeds 0,1,2,3,4 --out /tmp/bench_paper
python scripts/autoscaler_benchmark.py simulate \
  --preset slow-ramp-30min --seeds 0,1,2,3,4 --out /tmp/bench_slow
python scripts/autoscaler_benchmark.py simulate \
  --preset local-m4-5min --seeds 0,1,2,3,4 --out /tmp/bench_m4
python scripts/autoscaler_benchmark.py simulate \
  --preset periodic-40min --seeds 0,1,2,3,4 --out /tmp/bench_periodic_off
python scripts/autoscaler_benchmark.py simulate \
  --preset periodic-40min --seeds 0,1,2,3,4 \
  --autopilot-forecast-period-windows 40 --out /tmp/bench_periodic_on
```

For cost-saver numbers, repeat the first three commands with
`--policies autopilot --autopilot-cost-mode cost_saver` and a distinct
output directory.

## Reproducibility and result provenance

Simulation `results.json` records the complete effective trace and capacity
profile, per-policy per-seed runs, Python/platform details, the Git commit,
whether tracked files were modified, and a SHA-256 fingerprint of the benchmark
scripts, AutoPilot Python sources, and project configuration. The fingerprint
captures local code edits even when a Git revision exists. Data-dependent
external inputs should be retained alongside the result.

`analyze --out` saves `results.json` with each original externally measured
run, its SHA-256 input file hash, optional input `provenance` metadata, and
the aggregate. Include runtime and model versions, hardware, load-generator
configuration, warm-up and trace identity in `provenance`; these fields are
provided by the operator and are not independently verified. Missing
provenance is explicitly labeled in the report.

## Replay recorded traffic in the simulator

`simulate --trace traffic.jsonl --seeds 0` uses the same traffic JSONL schema
as planning, including `timestamp_ms`, `input_tokens`, and
`output_tokens`. Every request must have at least one output token so its
TTFT is defined. Requests are sorted by timestamp and normalized to begin at
zero. Every simulated arm receives the exact same recorded arrival offsets
and token counts. Source file SHA-256, record count, and effective settings
are saved in `results.json`. The original request text is unnecessary.

```bash
python scripts/autoscaler_benchmark.py simulate \
  --trace examples/scenario_1_customer_service/traffic.jsonl \
  --seeds 0 --out /tmp/recorded-benchmark
```

With no explicit `--duration`, the trace ends one second after its last
arrival. An explicit duration must be greater than that offset. Simulated
capacity gap and time-to-capacity use one-second observed token-work buckets
as a hindsight baseline. The supplied profile remains an abstract model;
prefix IDs and priority are currently ignored. Use one seed per recorded
trace because replaying the same arrivals under different seeds does not
produce independent workload samples. Compare several distinct traces to
characterize variation.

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

`analyze` checks policy names, metric types and ranges, and unique
policy/seed pairs. It derives `cost_per_1k_requests` from `replica_seconds / requests` when omitted,
and labels the table as externally measured. Live numbers are not reproducible
from this repository alone and are never mixed with simulator output.

## Limitations and honesty notes

- The simulator shares fluid capacity among active requests within each
  service interval and reassigns it at request arrival and tick boundaries.
  Hardware scheduler behavior and mid-interval redistribution are outside
  that model.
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
- The proportional step is capped at 4× per cycle and by the GPU budget, and
  the predictive branch emits a GPU-limited target at confidence 0.65 when
  TTFT approaches the SLO or a single mild breach is corroborated by load. A
  sustained-GPU headroom branch adds
  `current + 1` at confidence 0.60 after a 3-window average at ≥70% GPU while
  latency is inside SLO (beyond the first replica, the newest window also has
  to be ≥70% so stale-average telemetry during startup does not chain
  over-scaling). The severe-overload fast path requires p95 ≥1.25× SLO and
  GPU ≥90%, and all paths obey cooldown and the 4×/GPU caps.
- CLI defaults for `reconcile` remain 300s / 3 windows so existing 5-minute
  telemetry fixtures keep their meaning; the fast 15s / 1 cadence is opt-in via
  `--window-seconds` / `--cooldown-windows` (and is the benchmark AutoPilot
  arm's default).
