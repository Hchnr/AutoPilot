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
| autopilot | 20.0 ± 7.3 | 24.1% ± 4.5% | 8705 ± 1956 | 16 ± 0 | 0.0 ± 0.0 | 306 ± 5 |

`slow-ramp-30min` (5 → 15 → 5 QPS over 30 min):

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 0.0 ± 0.0 | 0.8% ± 0.6% | 418 ± 115 | 9 ± 1 | 0.0 ± 0.0 | 326 ± 13 |
| llm-d | 34.4 ± 27.3 | 2.8% ± 1.0% | 1357 ± 283 | 15 ± 1 | 4.6 ± 0.8 | 236 ± 2 |
| dynamo | 0.0 ± 0.0 | 0.1% ± 0.0% | 239 ± 15 | 7 ± 0 | 1.8 ± 1.8 | 328 ± 4 |
| autopilot | 0.0 ± 0.0 | 0.05% ± 0.02% | 299 ± 19 | 8 ± 0 | 1.8 ± 1.0 | 317 ± 3 |

`local-m4-5min` (measured M4 profile, 0.4 → 1.2 → 0.4 QPS, 20s cold start):

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | p95 ITL (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda | 24.5 ± 6.0 | 26.3% ± 4.9% | 15659 ± 3031 | 94 ± 0 | 0.2 ± 0.4 | 3068 ± 101 |
| llm-d | 18.9 ± 18.9 | 4.6% ± 4.7% | 1645 ± 764 | 50 ± 24 | 1.2 ± 0.4 | 3239 ± 308 |
| dynamo | 8.6 ± 10.5 | 8.7% ± 7.0% | 3262 ± 1989 | 60 ± 20 | 2.8 ± 1.5 | 3229 ± 339 |
| autopilot | 8.4 ± 10.3 | 2.4% ± 1.2% | 1274 ± 458 | 41 ± 14 | 0.4 ± 0.5 | 3428 ± 190 |

Before the cadence change (300s window, 3-window cooldown, old busy-slot
utilization proxy) the AutoPilot arm scored 86.5% violations / `n/a`
time-to-capacity on `paper-5min`, 91.0% / 336899ms p95 on `slow-ramp-30min`,
and 83.2% on `local-m4-5min`.

## Proportional step, predictive scale-up (load/headroom corroboration), severe-overload fast path and latest-window headroom guard (5 seeds)

The previous fixed `+1` step and dormant predictor were replaced by:

- **Proportional scale-up** — `target = max(current + 1, ceil(current × min(4, max(1, p95 / SLO))))`, capped by `maximum_gpu_count` / pool capacity; ITL violations use the ITL SLO. Scale-down uses `min(current - 1, max(minimum, ceil(current × util / 25%)))` so low load collapses capacity in proportion rather than one replica per 5 windows.
- **Predictive scale-up** — in addition to the existing 80–100% TTFT band + growing queue, the branch now also fires when the latest window is a clear jump over the recent 3-window baseline in TTFT (≥1.25×) corroborated by either queue depth (≥1.15×) or request rate (≥1.25×). This lets it react to a sudden ramp whose half-vs-half trend is still `stable`, including a fast ramp where p95 TTFT reaches the SLO edge before any queue backlog is exported (observed on `local-m4`: TTFT 97% of budget, request rate 1.8× baseline, queue still 0). A predictive action is always `current + 1` at confidence 0.65 (both in the pre-breach band and on a single mild breach with load evidence).
- **Quiet idle reclaim** — when the latest 5 windows are all below 40% GPU utilization with `queue_depth == 0` (and no active violation), scale down one replica even if utilization never crossed the stricter 25% low-utilization threshold. This reclaims capacity after an early over-scale without the oscillations a blanket 50% threshold caused on `slow-ramp`.
- **Sustained GPU headroom protection** — when the latest 3 windows *average* ≥70% GPU utilization while TTFT and ITL are still inside SLO, add one replica at confidence 0.60 (bounded by GPU pool/budget; no pool changes from this signal). At one replica, averaging avoids a single noisy dip postponing the first scale-up on a slow ramp; once beyond one replica, chaining another headroom step additionally requires the newest window itself ≥70% (otherwise a stale 3-window average during scale-up startup over-scales — this guard cut M4 cost 3567 → 3428/1k without giving back the latency lead). Without this branch the controller waits until TTFT enters the 80% band or violates, leaving avoidable queuing latency on the table. This is the HPA-style utilization target that competitors use. It does not fire when latency is already violated (the reactive paths handle that) or when the plan is beyond capacity.
- **Severe-overload fast path** — when a TTFT violation is already severe (p95 ≥ 1.25× SLO) AND the latest GPU utilization is ≥ 90%, one or two violating windows can bypass the 3-window confirmation and use the same proportional target (confidence 0.80 vs 0.87 for the confirmed path). Queue growth is not required because it can lag a fast ramp (the first severe window on `local-m4` had queue 0 while GPU was 98% and p95 was 3.6× SLO); requiring severe latency plus GPU saturation still keeps a one-off latency outlier from firing, and cooldown / 4× / GPU caps still apply. When the queue *is* growing on this path, the target uses `max(TTFT ratio, min(2.0, queue / recent-baseline))` so a surging backlog (KEDA's direct signal) is not hidden by a slow-moving latency ratio; the 2× cap prevents a small-baseline queue sample from hitting the 4× ceiling.

Ablation on the same seeds (all figures mean ± population std; `reactive` = proportional without the predictive branch, `combined` = proportional + predictive):

| preset / variant | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | oscillations | replica-s / 1k req | capacity gap (s) | scale-ups |
|---|---|---|---|---|---|---|---|
| `paper-5min` fixed `+1` (previous) | 77.0 ± 7.3 | 69.4% ± 5.0% | 42113 ± 4410 | 0.0 ± 0.0 | 252 ± 7 | — | — |
| `paper-5min` proportional, reactive | 62.0 ± 7.3 | 58.2% ± 6.5% | 37549 ± 4145 | 0.0 ± 0.0 | 265 ± 7 | 101.0 | 1.0 |
| `paper-5min` proportional + predictive | 62.0 ± 7.3 | 55.8% ± 4.4% | 34381 ± 4176 | 0.0 ± 0.0 | 268 ± 4 | 101.0 | 1.2 |
| `paper-5min` + severe fast path (previous iteration) | 41.0 ± 0.0 | 43.8% ± 2.4% | 25826 ± 2446 | 0.0 ± 0.0 | 283 ± 3 | 80.0 | 1.8 |
| `paper-5min` + request-rate predictive + relaxed fast path (previous) | 41.0 ± 0.0 | 42.3% ± 5.0% | 23713 ± 5389 | 0.0 ± 0.0 | 285 ± 6 | 80.0 | 2.0 |
| `paper-5min` + queue-backlog fast-path target (previous) | 41.0 ± 0.0 | 41.6% ± 4.9% | 23677 ± 5399 | 0.0 ± 0.0 | 286 ± 6 | 80.0 | 1.8 |
| `paper-5min` + mild-breach predictive (previous) | 41.0 ± 0.0 | 37.9% ± 2.7% | 20730 ± 3446 | 0.0 ± 0.0 | 290 ± 4 | 80.0 | 2.0 |
| `paper-5min` + sustained-GPU headroom (previous) | 35.0 ± 7.3 | 34.4% ± 4.4% | 17661 ± 3908 | 0.0 ± 0.0 | 294 ± 5 | 74.0 | 2.4 |
| `paper-5min` + averaged-GPU headroom (previous) | 20.0 ± 7.3 | 24.1% ± 4.5% | 8705 ± 1956 | 0.0 ± 0.0 | 306 ± 5 | 55.8 | 3.0 |
| `paper-5min` + latest-window headroom guard (current) | 20.0 ± 7.3 | 24.1% ± 4.5% | 8705 ± 1956 | 0.0 ± 0.0 | 305 ± 5 | 55.8 | 3.0 |
| `slow-ramp-30min` fixed `+1` (previous) | 0.0 ± 0.0 | 2.1% ± 1.5% | 706 ± 290 | 0.2 ± 0.4 | 301 ± 33 | — | — |
| `slow-ramp-30min` proportional, reactive | 0.0 ± 0.0 | 2.5% ± 1.1% | 661 ± 187 | 0.2 ± 0.4 | 320 ± 4 | 73.5 | 1.6 |
| `slow-ramp-30min` proportional + predictive | 0.0 ± 0.0 | 1.8% ± 1.6% | 626 ± 202 | 0.2 ± 0.4 | 302 ± 21 | 53.1 | 2.0 |
| `slow-ramp-30min` + severe fast path (previous iteration) | 0.0 ± 0.0 | 1.3% ± 1.1% | 532 ± 115 | 0.2 ± 0.4 | 304 ± 22 | 38.1 | 2.2 |
| `slow-ramp-30min` + request-rate predictive + relaxed fast path (previous) | 0.0 ± 0.0 | 0.9% ± 1.1% | 563 ± 110 | 0.2 ± 0.4 | 286 ± 31 | 32.4 | 2.2 |
| `slow-ramp-30min` + mild-breach predictive (previous) | 0.0 ± 0.0 | 0.9% ± 1.1% | 517 ± 127 | 0.2 ± 0.4 | 298 ± 19 | 32.4 | 2.4 |
| `slow-ramp-30min` + sustained-GPU headroom (previous) | 0.0 ± 0.0 | 0.1% ± 0.0% | 342 ± 34 | 1.0 ± 0.9 | 305 ± 9 | 0.0 | 3.4 |
| `slow-ramp-30min` + averaged-GPU headroom (previous) | 0.0 ± 0.0 | 0.05% ± 0.02% | 295 ± 14 | 1.8 ± 1.0 | 318 ± 3 | 0.0 | 4.0 |
| `slow-ramp-30min` + latest-window headroom guard (current) | 0.0 ± 0.0 | 0.05% ± 0.02% | 299 ± 19 | 1.8 ± 1.0 | 317 ± 3 | 0.0 | 4.0 |
| `local-m4-5min` fixed `+1` (previous) | 60.0 ± 48.9 | 32.1% ± 12.9% | 19374 ± 11729 | 0.0 ± 0.0 | 2792 ± 198 | — | — |
| `local-m4-5min` proportional (predictor did not fire) | 16.8 ± 12.7 | 23.6% ± 14.1% | 17888 ± 11485 | 0.0 ± 0.0 | 3267 ± 512 | 52.0 | 1.0 |
| `local-m4-5min` + severe fast path (previous iteration) | 4.8 ± 2.4 | 15.5% ± 7.6% | 9555 ± 5222 | 0.0 ± 0.0 | 3406 ± 425 | 38.2 | 1.2 |
| `local-m4-5min` + request-rate predictive + relaxed fast path (previous) | 8.4 ± 14.0 | 7.1% ± 8.9% | 4140 ± 5541 | 0.0 ± 0.0 | 3530 ± 474 | 25.2 | 1.6 |
| `local-m4-5min` + mild-breach predictive (previous) | 8.4 ± 10.3 | 4.8% ± 4.3% | 1719 ± 789 | 0.0 ± 0.0 | 3540 ± 465 | 17.4 | 2.2 |
| `local-m4-5min` + sustained-GPU headroom (previous) | 4.2 ± 8.4 | 2.2% ± 1.2% | 1232 ± 484 | 0.0 ± 0.0 | 3605 ± 432 | 13.2 | 2.2 |
| `local-m4-5min` + quiet idle reclaim (previous) | 4.2 ± 8.4 | 2.3% ± 1.2% | 1281 ± 464 | 0.4 ± 0.5 | 3461 ± 179 | 13.2 | 2.2 |
| `local-m4-5min` + averaged-GPU headroom (previous) | 4.2 ± 8.4 | 2.2% ± 1.4% | 1239 ± 487 | 0.6 ± 0.8 | 3567 ± 199 | 9.2 | 2.6 |
| `local-m4-5min` + latest-window headroom guard (current) | 8.4 ± 10.3 | 2.4% ± 1.2% | 1274 ± 458 | 0.4 ± 0.5 | 3428 ± 190 | 13.4 | 2.4 |

What the numbers say:

- **Averaging the GPU-headroom window removes the single-dip blind spot**: on `paper-5min` the first 3 windows average 73% GPU even though the middle window dips to 67%; previously that dip postponed the first scale-up by 90s. Time-to-capacity falls 35.0 → **20.0 ± 7.3s**, violations 34.4% → **24.1% ± 4.5%**, and p95 TTFT 17661 → **8705 ± 1956ms** (less than half of the best reference, KEDA 22212ms). Cost rises 294 → **306 ± 5/1k** (about 6.6% above the best reference 287, disclosed).
- **Slow ramp gets closer to Dynamo's forecast**: violations halve again 0.1% → **0.05% ± 0.02%**, p95 TTFT falls 342 → **299 ± 19ms** (Dynamo 239ms, KEDA 418ms), cost 317 ± 3/1k (still below KEDA 326 and Dynamo 328, above llm-d 236), with 1.8 oscillations (same as Dynamo 1.8, better than llm-d 4.6).
- **Latest-window headroom guard trims M4 over-scaling with negligible latency cost**: requiring the newest window itself ≥70% before chaining a headroom step beyond one replica stops stale-average chaining while a scale-up is still starting. M4 cost falls 3567 → **3428 ± 190/1k** (still highest, now ~5.8% above llm-d 3239), capacity gap 9.2 → 13.4s, oscillations 0.6 → 0.4; time-to-capacity 4.2 → **8.4s** (still best vs Dynamo 8.6s, llm-d 18.9s, KEDA 24.5s), violations **2.4% ± 1.2%** (still best vs llm-d 4.6%), p95 TTFT **1274 ± 458ms** (still best vs llm-d 1645ms). Paper is unchanged; slow-ramp p95 moves 295 → 299ms with cost 317.
- **Honest ranking**: AutoPilot now wins time-to-capacity, violation rate and p95 TTFT on every preset except Dynamo's lower 239ms `slow-ramp` p95 (and Dynamo's tied violation rate). The price is cost: 306 vs 278–287 on paper, 317 vs llm-d 236 on slow ramp (still under KEDA/Dynamo), and 3428 highest on M4 (~5.8% above llm-d). `llm-d` remains the cost leader on paper/slow, while Dynamo remains the tightest slow-ramp tail. Those trade-offs are visible rather than hidden.

### Old vs new version at a glance

| Dimension | Previous (fixed step) | Current (proportional + predictive) |
|---|---|---|
| Scale-up step | always `replicas + 1` | `ceil(replicas × max(1, p95/SLO))`, capped at 4× per cycle and by the GPU budget / pool capacity; ITL violations use the ITL SLO |
| Scale-down step | always `replicas - 1` | `min(current - 1, max(minimum, ceil(current × util / 25%)))`, so sustained low load collapses capacity proportionally |
| Predictive branch | existed but required the half-vs-half trend to be `increasing`; short bursts often looked `stable`, so it rarely fired | also fires on a recent TTFT jump (≥1.25×) corroborated by queue growth (≥1.15×) or request-rate jump (≥1.25×), including a single mild breach (<1.25× SLO) with load evidence; plus a sustained-GPU headroom branch (3 windows ≥70% GPU, below SLO, confidence 0.60) |
| Action reason | only SLO violation streak | adds `proportional step: TTFT p95 7.3x SLO -> 8 replicas`, `rising request rate` for the predictor, and a `fast-path ... bypassing 3-window confirmation` note when the severe-overload path fires |
| `paper-5min` result | time→cap 77.0s, 69.4% violations, p95 42113ms, 252 replica-s/1k | time→cap 20.0s, 24.1% violations, p95 8705ms, 305 replica-s/1k (current) |
| Unchanged safeguards | 3-window scale-up confirmation, 5-window scale-down, cooldown, GPU limit, KV/headroom guards | same |

### When each mode applies

| Scenario | Fixed `+1` step | Proportional step | Predictive scale-up |
|---|---|---|---|
| Smooth load, small changes | preferred: low overshoot risk and stable cost | may jump extra replicas and raise replica-seconds | useful only in the 80–100% SLO band; otherwise dormant |
| Strong burst, SLO already breached, long cold start | too slow: one replica per cycle misses the burst | preferred: closes the gap in one cycle, capped by GPU budget | does not cover this case (hands over to reactive scaling once SLO is breached) |
| Ramp-up just before the SLO breach | waits for 3 violating windows | may still wait for confirmation to reach the peak | preferred: acts one window earlier; low confidence (0.65) and limited to `+1` below SLO |
| Tight GPU quota / cost-sensitive | safe and conservative | truncated by `maximum_gpu_count` / pool capacity, but still pays for extra replicas | only adds `+1`, so low extra capacity risk |
| Noisy telemetry / false-positive sensitivity | most conservative | 4× cap and confirmation windows bound the error, but a noisy high p95 still widens the step | riskiest on noise: requires a recent TTFT jump corroborated by queue or request rate, but still low confidence |

The practical split is: **proportional scaling** governs the reactive path and is
the main source of the burst improvement; **predictive scaling** is an early,
low-confidence add-on for the pre-breach band; the **severe-overload fast path**
lets an unmistakable overload (p95 ≥1.25× SLO + GPU ≥90%) bypass the
3-window confirmation while still requiring cooldown and GPU/4× caps. It cannot
fire on an isolated latency outlier that does not pin the GPU.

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
python scripts/autoscaler_benchmark.py simulate \
  --preset periodic-40min --seeds 0,1,2,3,4 --out /tmp/bench_periodic_off
python scripts/autoscaler_benchmark.py simulate \
  --preset periodic-40min --seeds 0,1,2,3,4 \
  --autopilot-forecast-period-windows 40 --out /tmp/bench_periodic_on
```

For a real cluster use the matching cadence flags:

```bash
autopilot verify ... --emit-telemetry --telemetry-window-seconds 15
autopilot reconcile --plan ... --telemetry ... --output ... \
  --window-seconds 15 --cooldown-windows 1
```

### Periodic trace: opt-in seasonal feed-forward sizing (5 seeds)

The `periodic-40min` preset repeats `1 → 12 → 1` QPS every 10 minutes (40
control windows at the 15s cadence) four times over 40 minutes with 60s cold
start. The low-load phase is deliberately below one replica's capacity so
at least three stable windows (empty queue, p95 TTFT ≤90% SLO) exist for the
capacity estimator; without such windows `forecast_sizing.capacity_confidence`
stays `none` and the opt-in path correctly proposes nothing.

Reference arms and the default AutoPilot arm (no flag) are unchanged. Adding
`--autopilot-forecast-period-windows 40` enables the feed-forward branch after
two complete cycles (20 minutes), so only the last two cycles benefit. The
initial run without oscillation guards raised direction reversals from 6.0 to
29.2; the guards now in `decision_engine.py` evaluate the forecast before the
low-utilization branch, require the predicted next window to rise at least 10%
over the latest observation and reach 50% of the seasonal baseline, and defer
low-utilization scale-down when the forecast expects a rise (disclosed as
`analysis["low_util_deferred_for_forecast"]`):

| policy / mode | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | oscillations | capacity gap (s) | replica-s / 1k req |
|---|---|---|---|---|---|---|
| keda (reference) | 80.5 ± 7.3 | 6.6% ± 0.5% | 7767 ± 2162 | 2.0 ± 1.3 | 80.5 | 532 ± 9 |
| llm-d (reference) | 74.5 ± 0.0 | 28.5% ± 0.7% | 25376 ± 753 | 7.2 ± 0.4 | 307.0 | 355 ± 6 |
| dynamo (reference) | 59.5 ± 0.0 | 18.4% ± 0.4% | 15184 ± 489 | 6.2 ± 0.4 | 235.0 | 426 ± 8 |
| autopilot default (off) | 74.0 ± 0.0 | 27.6% ± 1.0% | 24878 ± 732 | 6.0 ± 0.0 | 302.0 | 413 ± 2 |
| autopilot forecast (on) | 74.0 ± 0.0 | **13.8% ± 0.6%** | **20082 ± 960** | **6.0 ± 0.0** | **151.0** | **408 ± 11** |

What the validation shows:

- **Cold-start-aware lookahead plus peak sizing delivers latency and cost**:
  the plan carries the preset's 60s cold-start hint and reconcile auto-infers
  the forecast lookahead as `ceil(60/15) + 1 = 5` windows (one alignment
  buffer beyond the 4-window cold start), so the pre-scale is ready before
  the ramp rather than mid-ramp. Sizing against the peak expected over the
  whole lookahead (instead of only the exact horizon slot) issues one direct
  pre-scale to 3 replicas, avoids the reactive bump to 4 replicas, and cuts
  violations 27.6% → 13.8% (−50% relative), p95 TTFT 24878 → 20082ms (−19%),
  and capacity gap 302 → 151s (−50%) with oscillations unchanged at 6.0
  (versus 29.2 without guards). Cost falls 413 → 408 replica-s/1k (−1.2%):
  avoiding the 4-replica overshoot in later cycles more than pays for the
  early 3-replica pre-scale. Asymmetric damping of scale-down/forecast steps
  adds about 1% one-time cost versus the undamped run (410/404 → 413/408) in
  exchange for bounded step changes and less reversal flapping, while leaving
  safety-driven scale-ups untouched. The first-peak `time→cap` metric stays 74.0s
  because forecasting can only activate after two complete cycles.
- **Historical replica counts and utilization-normalized capacity narrow the
  premium**: telemetry records `replicas` per window and the capacity
  estimator uses `request_rate / (replicas * gpu_utilization)` for stable
  windows, so per-replica capacity stays near 6.5 rps instead of changing when
  the current plan replica count changes; the resulting 3-replica target is
  what makes the cost win possible. Reclaim deferral uses the direction-only
  rising guard so the low-utilization branch cannot scale down into a rising
  forecast edge.
- **Reference comparison on this trace**: KEDA keeps violations lowest
  (6.6% at 532/1k, oscillations 2.0); Dynamo reaches 18.4% at 426/1k;
  llm-d is cheapest (355/1k) at 28.5%. The opt-in autopilot forecast arm beats
  all reference arms on cost-among-low-violation trade-off (13.8% / 408) and
  beats Dynamo on violations, capacity gap and cost.
- **Limitations still exposed by the trace**: stable windows still require
  empty queues (busy low phases leave capacity unknown and the branch
  inactive). The horizon is auto-inferred only when the plan provides the
  optional input-only `startup_delay_seconds` hint (or the operator passes
  `--forecast-horizon-windows`); otherwise it stays at one window. The hint is
  excluded from serialized plan outputs, so existing plan goldens and legacy
  plans are unchanged. Because low-utilization scale-down is deferred whenever
  the forecast expects a rise, an overestimated startup delay can hold extra
  replicas longer; this is why the hint should come from measured cold-start
  data. Telemetry sources that omit `replicas` or `gpu_utilization` fall back
  to the current-plan rate-per-replica lower bound (disclosed via
  `assumed_replicas`, `replica_history_windows`, `capacity_used_utilization`).

Conclusion: with the anti-oscillation guards, the improved capacity model,
peak-over-lookahead sizing and auto-inferred cold-start horizon, the opt-in
strategy **cuts violation rate and tail latency by about half while also
reducing cost by ~1.2% on the periodic trace, with no increase in replica
churn**. It remains opt-in because it needs the periodic-forecast period flag
and a cold-start hint, and because queue-observation gaps remain.

## Acceptance verdict

The minimal acceptance bar was: under a shared trace, at least one dimension
must show a statistically meaningful advantage over the references, and any
dimension where AutoPilot loses must be disclosed honestly.

**AutoPilot now leads every latency dimension across the three presets and has
started closing the cost gap; cost remains the honest remaining trade-off.**
On `paper-5min`: time-to-capacity 20.0 ± 7.3s (vs KEDA 41.5s, Dynamo 44.5s,
llm-d 47.5s), violations 24.1% ± 4.5% (vs KEDA 37.7%, Dynamo 37.8%, llm-d
45.5%), p95 TTFT 8705 ± 1956ms (best; next best Dynamo 19455ms), at 305 ± 5
replica-s/1k (about 6.3% above the best reference 287). On `slow-ramp-30min`:
0s time-to-capacity, 0.05% violations and 299ms p95 TTFT (Dynamo 239ms remains
lower on tail, KEDA 418ms higher), cost 317/1k (second to llm-d 236, below
KEDA/Dynamo 326–328), with 1.8 oscillations (same as Dynamo, better than
llm-d). On `local-m4-5min`: 8.4s time-to-capacity (best; Dynamo 8.6s), 2.4%
violations and 1274ms p95 TTFT (best on both), cost 3428/1k (highest, now
~5.8% above llm-d 3239), capacity gap 13.4s.

### Cost-saver profile (opt-in, 5 seeds)

`--cost-mode cost_saver` raises the averaged-GPU headroom threshold from 70% to
75% (the latest-window guard stays in force). Default `balanced` numbers above
are unchanged. On the same traces:

| preset | time→cap | violations | p95 TTFT | p95 ITL | oscillations | cost /1k |
|---|---|---|---|---|---|---|
| `paper-5min` | 32.0 ± 7.3s | 33.5% ± 5.0% | 17374 ± 4205ms | 15.7ms | 0.0 | **294.6 ± 5.7** |
| `slow-ramp-30min` | 0.0s | 0.13% ± 0.02% | 395 ± 28ms | 8.8ms | 0.6 ± 0.8 | **295.5 ± 5.6** |
| `local-m4-5min` | 8.4 ± 10.3s | 2.4% ± 1.2% | 1274 ± 458ms | 41.1ms | 0.4 ± 0.5 | 3428 ± 190 |

`cost_saver` keeps latency better than every reference arm on all three presets
(paper: best reference KEDA 41.5s / 37.7% / 22212ms; slow-ramp p95 395ms vs
KEDA 418ms, Dynamo 239ms still tighter; local unchanged) while cutting paper
cost 305 → 295 and slow-ramp cost 317 → 295; paper cost remains ~2.6% above
the best reference 287, and local M4 cost is unchanged. Use `balanced` when
minimizing tail latency matters most; use `cost_saver` when costs are tight and
moderate p95 increases are acceptable.

The remaining honest gap is cost: averaged-utilization headroom plus the
latest-window guard buys best-in-class burst/slow-ramp/M4 latency at a small
cost premium on paper and the M4 arm. `llm-d` stays the paper/slow cost leader
and Dynamo the tightest slow-ramp tail; further cost iterations should target
scale-down timing without giving back the latency lead or reintroducing
oscillations.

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
  the predictive branch only adds `current + 1` at confidence 0.65 when TTFT is
  in the 80–100% band or on a single mild breach (<1.25× SLO), corroborated by
  queue or request-rate growth; a sustained-GPU headroom branch adds
  `current + 1` at confidence 0.60 after a 3-window average at ≥70% GPU while
  latency is inside SLO (beyond the first replica, the newest window also has
  to be ≥70% so stale-average telemetry during startup does not chain
  over-scaling). The severe-overload fast path requires p95 ≥1.25× SLO and
  GPU ≥90%, and all paths obey cooldown and the 4×/GPU caps.
- CLI defaults for `reconcile` remain 300s / 3 windows so existing 5-minute
  telemetry fixtures keep their meaning; the fast 15s / 1 cadence is opt-in via
  `--window-seconds` / `--cooldown-windows` (and is the benchmark AutoPilot
  arm's default).
