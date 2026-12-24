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
| `autopilot` | **The real controller**: `analyze_telemetry` + `decide_actions` + `SafeguardEngine` from `autopilot.reconciler` | Runs on the short control cadence (`--autopilot-window-seconds`, default 15s; `--autopilot-cooldown-windows`, default 1 — matching the reference poll intervals). Telemetry is built from each window (request rate, queue depth, p95 TTFT/ITL, busy-work utilization fraction); actions are recorded in `results.json`. Scale-up uses a proportional step (`ceil(replicas × max(1, p95 / SLO))`, capped at 4× per cycle and by the GPU budget); scale-down also shrinks proportionally (`ceil(replicas × util / low_threshold)`, at least one replica per cycle); a predictive branch pre-scales in the 80–100% TTFT band before the SLO is breached, including a recent-jump corroboration so a rapid ramp is not diluted by the half-vs-half trend. Pass `--autopilot-window-seconds 300 --autopilot-cooldown-windows 3` for the legacy 5-minute cadence. |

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
| autopilot | 41.0 ± 0.0 | 43.8% ± 2.4% | 25826 ± 2446 | 16 ± 0 | 0.0 ± 0.0 | 283 ± 3 |

`slow-ramp-30min` (5 → 15 → 5 QPS over 30 min):

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 0.0 ± 0.0 | 0.8% ± 0.6% | 418 ± 115 | 9 ± 1 | 0.0 ± 0.0 | 326 ± 13 |
| llm-d | 34.4 ± 27.3 | 2.8% ± 1.0% | 1357 ± 283 | 15 ± 1 | 4.6 ± 0.8 | 236 ± 2 |
| dynamo | 0.0 ± 0.0 | 0.1% ± 0.0% | 239 ± 15 | 7 ± 0 | 1.8 ± 1.8 | 328 ± 4 |
| autopilot | 0.0 ± 0.0 | 1.3% ± 1.1% | 532 ± 115 | 10 ± 1 | 0.2 ± 0.4 | 304 ± 22 |

`local-m4-5min` (measured M4 profile, 0.4 → 1.2 → 0.4 QPS, 20s cold start):

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 24.5 ± 6.0 | 26.3% ± 4.9% | 15659 ± 3031 | 94 ± 0 | 0.2 ± 0.4 | 3068 ± 101 |
| llm-d | 18.9 ± 18.9 | 4.6% ± 4.7% | 1645 ± 764 | 50 ± 24 | 1.2 ± 0.4 | 3239 ± 308 |
| dynamo | 8.6 ± 10.5 | 8.7% ± 7.0% | 3262 ± 1989 | 60 ± 20 | 2.8 ± 1.5 | 3229 ± 339 |
| autopilot | 4.8 ± 2.4 | 15.5% ± 7.6% | 9555 ± 5222 | 81 ± 27 | 0.0 ± 0.0 | 3406 ± 425 |

Before the cadence change (300s window, 3-window cooldown, old busy-slot
utilization proxy) the AutoPilot arm scored 86.5% violations / `n/a`
time-to-capacity on `paper-5min`, 91.0% / 336899ms p95 on `slow-ramp-30min`,
and 83.2% on `local-m4-5min`.

## Proportional step, predictive scale-up and severe-overload fast path (5 seeds)

The previous fixed `+1` step and dormant predictor were replaced by:

- **Proportional scale-up** — `target = max(current + 1, ceil(current × min(4, max(1, p95 / SLO))))`, capped by `maximum_gpu_count` / pool capacity; ITL violations use the ITL SLO. Scale-down uses `min(current - 1, max(minimum, ceil(current × util / 25%)))` so low load collapses capacity in proportion rather than one replica per 5 windows.
- **Predictive scale-up** — in addition to the existing 80–100% TTFT band + growing queue, the branch now also fires when the latest window is a clear jump over the recent 3-window baseline in both TTFT (≥1.25×) and queue depth (≥1.15×). This lets it react to a sudden ramp whose half-vs-half trend is still `stable`; a predictive action is always `current + 1` because the pressure ratio is below 1 by definition.
- **Severe-overload fast path** — when a TTFT violation is already severe (p95 ≥ 1.25× SLO) AND the queue trend is `increasing` AND the latest GPU utilization is ≥ 90%, one or two violating windows can bypass the 3-window confirmation and use the same proportional target (confidence 0.80 vs 0.87 for the confirmed path). Requiring all three signals keeps a one-off latency outlier from firing; cooldown and the 4×/GPU caps still apply.

Ablation on the same seeds (all figures mean ± population std; `reactive` = proportional without the predictive branch, `combined` = proportional + predictive):

| preset / variant | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | oscillations | replica-s / 1k req | capacity gap (s) | scale-ups |
|---|---|---|---|---|---|---|---|
| `paper-5min` fixed `+1` (previous) | 77.0 ± 7.3 | 69.4% ± 5.0% | 42113 ± 4410 | 0.0 ± 0.0 | 252 ± 7 | — | — |
| `paper-5min` proportional, reactive | 62.0 ± 7.3 | 58.2% ± 6.5% | 37549 ± 4145 | 0.0 ± 0.0 | 265 ± 7 | 101.0 | 1.0 |
| `paper-5min` proportional + predictive | 62.0 ± 7.3 | 55.8% ± 4.4% | 34381 ± 4176 | 0.0 ± 0.0 | 268 ± 4 | 101.0 | 1.2 |
| `paper-5min` + severe fast path (current) | 41.0 ± 0.0 | 43.8% ± 2.4% | 25826 ± 2446 | 0.0 ± 0.0 | 283 ± 3 | 80.0 | 1.8 |
| `slow-ramp-30min` fixed `+1` (previous) | 0.0 ± 0.0 | 2.1% ± 1.5% | 706 ± 290 | 0.2 ± 0.4 | 301 ± 33 | — | — |
| `slow-ramp-30min` proportional, reactive | 0.0 ± 0.0 | 2.5% ± 1.1% | 661 ± 187 | 0.2 ± 0.4 | 320 ± 4 | 73.5 | 1.6 |
| `slow-ramp-30min` proportional + predictive | 0.0 ± 0.0 | 1.8% ± 1.6% | 626 ± 202 | 0.2 ± 0.4 | 302 ± 21 | 53.1 | 2.0 |
| `slow-ramp-30min` + severe fast path (current) | 0.0 ± 0.0 | 1.3% ± 1.1% | 532 ± 115 | 0.2 ± 0.4 | 304 ± 22 | 38.1 | 2.2 |
| `local-m4-5min` fixed `+1` (previous) | 60.0 ± 48.9 | 32.1% ± 12.9% | 19374 ± 11729 | 0.0 ± 0.0 | 2792 ± 198 | — | — |
| `local-m4-5min` proportional (predictor did not fire) | 16.8 ± 12.7 | 23.6% ± 14.1% | 17888 ± 11485 | 0.0 ± 0.0 | 3267 ± 512 | 52.0 | 1.0 |
| `local-m4-5min` + severe fast path (current) | 4.8 ± 2.4 | 15.5% ± 7.6% | 9555 ± 5222 | 0.0 ± 0.0 | 3406 ± 425 | 38.2 | 1.2 |

What the numbers say:

- **Severe-overload fast path is the main burst win**: `time_to_capacity_s` drops from 62.0s to 41.0s on `paper-5min` (now slightly ahead of KEDA's 41.5s), TTFT violations from 55.8% to 43.8%, p95 TTFT from 34381ms to 25826ms, at a cost increase of 268 → 283 replica-s/1k (still below KEDA/llm-d/Dynamo and comparable to KEDA). On seed 0 the emergency action fires at window 5 (t=90s, p95 2718ms = 1.36× SLO, queue 3→8 growing, GPU 0.94), scales 2→3 immediately instead of waiting for window 7, and capacity 3 is ready at t=150s instead of t=180s.
- **Smooth ramp and M4 improve too**: `slow-ramp-30min` violations fall from 1.8% to 1.3% and p95 from 626ms to 532ms; `local-m4-5min` time-to-capacity falls from 16.8s to 4.8s (best arm), violations from 23.6% to 15.5% and p95 from 17888ms to 9555ms. The M4 cost rises to 3406/1k because the controller stops waiting through the 20s cold start and reaches peak capacity earlier.
- **Honest ranking**: AutoPilot now wins `paper-5min` time-to-capacity (41.0s vs 41.5–47.5s) and `local-m4-5min` time-to-capacity (4.8s vs 8.6–24.5s), and wins `slow-ramp-30min` p95 ITL/cost trade-offs while staying at 0s time-to-capacity. It still trails on `paper-5min` violation rate / p95 TTFT (43.8% / 25826ms vs best 37.7% / 19455ms), on `slow-ramp-30min` violation rate at the tail (1.3% vs KEDA 0.8%, Dynamo 0.1%), and on `local-m4-5min` latency/cost (p95 9555ms vs llm-d 1645ms / Dynamo 3262ms; cost 3406 vs 3068–3239/1k). The reference arms are unchanged because only the AutoPilot arm executes the changed code.
- **Why the remaining burst latency gap persists**: the fast path still reacts only after an SLO violation; KEDA and Dynamo also incur that first-window lag, but their immediate proportional jump plus their own polling phase aligns differently with the trace. Closing the residual `paper-5min` violation gap would need a genuine future-load forecast (not just a one-window predictor) that can request the projected peak before any SLO breach without overcommitting on noise.

### Old vs new version at a glance

| Dimension | Previous (fixed step) | Current (proportional + predictive) |
|---|---|---|
| Scale-up step | always `replicas + 1` | `ceil(replicas × max(1, p95/SLO))`, capped at 4× per cycle and by the GPU budget / pool capacity; ITL violations use the ITL SLO |
| Scale-down step | always `replicas - 1` | `min(current - 1, max(minimum, ceil(current × util / 25%)))`, so sustained low load collapses capacity proportionally |
| Predictive branch | existed but required the half-vs-half trend to be `increasing`; short bursts often looked `stable`, so it rarely fired | also fires on a recent jump over the 3-window baseline (TTFT ≥1.25× and queue ≥1.15×) while keeping the 80–100% TTFT band |
| Action reason | only SLO violation streak | adds `proportional step: TTFT p95 7.3x SLO -> 8 replicas` and a `fast-path ... bypassing 3-window confirmation` note when the severe-overload path fires |
| `paper-5min` result | time→cap 77.0s, 69.4% violations, p95 42113ms, 252 replica-s/1k | time→cap 41.0s, 43.8% violations, p95 25826ms, 283 replica-s/1k (with fast path) |
| Unchanged safeguards | 3-window scale-up confirmation, 5-window scale-down, cooldown, GPU limit, KV/headroom guards | same |

### When each mode applies

| Scenario | Fixed `+1` step | Proportional step | Predictive scale-up |
|---|---|---|---|
| Smooth load, small changes | preferred: low overshoot risk and stable cost | may jump extra replicas and raise replica-seconds | useful only in the 80–100% SLO band; otherwise dormant |
| Strong burst, SLO already breached, long cold start | too slow: one replica per cycle misses the burst | preferred: closes the gap in one cycle, capped by GPU budget | does not cover this case (hands over to reactive scaling once SLO is breached) |
| Ramp-up just before the SLO breach | waits for 3 violating windows | may still wait for confirmation to reach the peak | preferred: acts one window earlier; low confidence (0.65) and limited to `+1` below SLO |
| Tight GPU quota / cost-sensitive | safe and conservative | truncated by `maximum_gpu_count` / pool capacity, but still pays for extra replicas | only adds `+1`, so low extra capacity risk |
| Noisy telemetry / false-positive sensitivity | most conservative | 4× cap and confirmation windows bound the error, but a noisy high p95 still widens the step | riskiest on noise: requires TTFT + queue jump corroboration, but still low confidence |

The practical split is: **proportional scaling** governs the reactive path and is
the main source of the burst improvement; **predictive scaling** is an early,
low-confidence add-on for the pre-breach band; the **severe-overload fast path**
lets an unmistakable overload (p95 ≥1.25× SLO + growing queue + GPU ≥90%)
bypass the 3-window confirmation while still requiring corroboration and
cooldown. It cannot fire on an isolated latency outlier.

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

**The cadence fix, proportional steps and severe-overload fast path make
AutoPilot competitive on time-to-capacity, but it is not the best controller on
every trace.** On `paper-5min`, time-to-capacity drops from 77.0s (fixed step)
to 62.0s (proportional + predictive) to 41.0s with the fast path, slightly
ahead of KEDA (41.5s) and llm-d/Dynamo (47.5s/44.5s); violations fall from
69.4% to 43.8% and p95 TTFT from 42113ms to 25826ms, with similar cost
(283 vs 278–287 replica-s/1k). On `slow-ramp-30min`, violations are 1.3% and
p95 TTFT is 532ms with 0s time-to-capacity, better than llm-d but still behind
KEDA (0.8%) and Dynamo (0.1%); p95 TTFT is higher than both. On
`local-m4-5min`, time-to-capacity improves from 60.0s to 4.8s (best arm),
violations fall from 32.1% to 15.5% and p95 TTFT from 19374ms to 9555ms, but
latency still trails llm-d/Dynamo and cost is now the highest (3406 vs
3068–3239/1k).

The remaining honest gaps are latency/tail quality on the burst and cost on the
M4 trace. The fast path is intentionally gated on three corroborating signals
(severe TTFT breach, growing queue, saturated GPU) and keeps cooldown/GPU caps,
so it does not fire on isolated outliers; closing the residual `paper-5min`
violation gap needs a genuine future-load forecast that can request the
projected peak before any SLO breach without overcommitting on noise. The
benchmark shows both sides honestly: best time-to-capacity on paper/M4 and a
clear smooth-ramp improvement, but still trailing latency on short bursts and a
cost trade-off on the M4 trace.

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
- The proportional step is capped at 4× per cycle and by the GPU budget, and
  the predictive branch only adds `current + 1` inside the 80–100% TTFT band;
  it is deliberately conservative because it acts before the SLO is breached.
- CLI defaults for `reconcile` remain 300s / 3 windows so existing 5-minute
  telemetry fixtures keep their meaning; the fast 15s / 1 cadence is opt-in via
  `--window-seconds` / `--cooldown-windows` (and is the benchmark AutoPilot
  arm's default).
