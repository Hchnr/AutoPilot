# AutoPilot — Automated Optimization for LLM Inference Deployment

Given a model architecture, cluster topology, traffic characteristics, runtime profiles, and SLO constraints, AutoPilot searches the configuration space to produce an optimal deployment plan, and continuously closes the loop against runtime telemetry.

## Installation

Requires Python 3.11+.

```bash
git clone <repo-url> && cd AutoPilot
pip install -e ".[dev]"
```

Dependencies: pydantic, click, pyyaml, pytest (dev).

## Usage

### Plan — Generate a Deployment Configuration

```bash
autopilot plan \
  --model examples/scenario_1_customer_service/model.yaml \
  --cluster examples/scenario_1_customer_service/cluster.yaml \
  --backends examples/scenario_1_customer_service/backends.yaml \
  --traffic examples/scenario_1_customer_service/traffic.jsonl \
  --profiles examples/scenario_1_customer_service/runtime_profiles.yaml \
  --slo examples/scenario_1_customer_service/slo.yaml \
  --output outputs/scenario_1/plan/
```

Outputs:
- `deployment_plan.yaml` — recommended configuration (TP, PP, precision, batch parameters, cache strategy), plus `gpu_pool_capacity` at plan time (reconcile clamps scale-ups with `maximum_gpu_count`), planned rates `planned_avg_rps` / `planned_peak_rps` (so reconcile can detect traffic beyond the plan's applicability), an optional input-only `startup_delay_seconds` cold-start hint (excluded from generated plan outputs; auto-derives the forecast lookahead), and the KV sizing basis `kv_sizing_context_tokens` (documents the per-sequence context length used for peak-memory estimation, to avoid it being mistaken for a worst-case bound)
- `alternatives.json` — ranked alternatives with trade-off explanations
- `decision_report.md` — the full reasoning chain

> Add `--dry-run` to print the recommendation without writing any files (in that case `--output` may be omitted; omitting `--output` without `--dry-run` fails with a clear error). The terminal summary includes the **plan confidence** alongside the score (exact profile match 1.0 / same-GPU interpolation 0.7 / cross-GPU scaling 0.5 / conservative defaults 0.3); for non-exact matches it warns to validate against real benchmarks first — a score of 1.0 and 0.3 look equally authoritative if you ignore confidence, but the latter may misestimate latency/capacity by multiples.

### Reconcile — Closed-Loop Adjustment

```bash
autopilot reconcile \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --telemetry examples/scenario_1_customer_service/telemetry.jsonl \
  --output outputs/scenario_1/reconcile/
```

Outputs:
- `actions.json` — recommended actions (with confidence and risk level)
- `decision_log.md` — telemetry analysis and decision log
- `metrics.txt` — Prometheus text-format metrics (active signals, KV/utilization aggregates, action list), directly consumable via Prometheus `file_sd` or the node_exporter textfile collector
- `reconcile_state.json` — cross-cycle cooldown state (records the window of the last recommended action; written only when actions are proposed)

> Cooldowns are counted in telemetry **window indices**, not wall-clock time. Re-running reconcile against the **same** telemetry snapshot hits the cooldown window (the last action was proposed in that same window) and prints "signals detected, but within cooldown" instead of re-proposing the action — this is intentional anti-thrashing behavior, not a deployment fault. To re-derive the first recommendation, delete `reconcile_state.json` in the output directory, or feed telemetry containing newer windows.
>
> If that file is corrupted externally (truncated, non-UTF-8, type-modified fields), it is NOT silently treated as a first run: the terminal prints `reconcile_state.json unusable (reason)`, `decision_log.md` records `Cooldown history unreadable`, and states that cooldown is not enforced this cycle and actions may repeat — a lost cooldown history must not be claimed as protection in place.

### Apply — Execute Recommendations with Rollback

```bash
# Preview what would change (writes nothing)
autopilot apply \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --actions outputs/scenario_1/reconcile/actions.json \
  --output outputs/scenario_1/apply/ \
  --dry-run

# Apply: rewrite deployment_plan.yaml in place
autopilot apply \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --actions outputs/scenario_1/reconcile/actions.json \
  --output outputs/scenario_1/apply/

# Apply gradually (canary): write the replica change in 3 validated stages;
# non-replica changes (KV dtype, pool, TP) land only in the final stage.
# Rollback still restores the original pre-apply backup at any stage.
autopilot apply \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --actions outputs/scenario_1/reconcile/actions.json \
  --output outputs/scenario_1/apply/ \
  --canary-steps 3

# Undo: restore the plan from the byte-exact backup
autopilot rollback --output outputs/scenario_1/apply/
```

Behavior:
- The merged plan is fully validated **before** anything is written; on a validation failure the plan file and output directory are left untouched.
- `apply` keeps a byte-exact backup (`plan_before_apply.yaml`) and an `apply_log.json` (timestamp, applied actions, plan path, rollback flag) in the output directory.
- `rollback` restores the original plan and marks the log rolled back; a second rollback is rejected instead of restoring the same backup twice.
- Only executable field mutations (`replicas`, `max_num_seqs`, `tensor_parallel`, `kv_cache_dtype`, `gpu_pool`) are accepted; unknown actions or field mismatches are rejected rather than applied on trust.
- With `--canary-steps N > 1` the replica change is staged (KServe-style canary rollout): each intermediate stage is validated and written before the next, and the log records every stage.

### Verify — Run the Plan Locally on llama.cpp or vLLM

AutoPilot never runs inference itself: latency estimates come from
`runtime_profiles.yaml`, which you calibrate. `verify` closes that loop
on a local machine: it starts a real inference server from the plan's
parameters (replicas, batch sizes, KV dtype) through a backend adapter,
drives concurrent streaming requests through it, and measures actual
TTFT/ITL against the SLO.

```bash
# Prereqs: a llama-server binary (e.g. `brew install llama.cpp`) and a GGUF model
autopilot verify \
  --plan outputs/scenario_4/plan/deployment_plan.yaml \
  --model ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --slo examples/scenario_4_local_llamacpp/slo.yaml \
  --requests 10 --concurrency 2 --max-tokens 64 \
  --output outputs/scenario_4/verify/ \
  --emit-telemetry   # optional: also write reconcile-compatible telemetry.jsonl
```

```bash
# vLLM backend: model is an HF checkpoint directory/id and --binary defaults to `vllm`
autopilot verify \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --model /path/to/hf-checkpoint \
  --slo examples/scenario_1_customer_service/slo.yaml \
  --output outputs/scenario_1/verify/
```

Outputs `verify_report.md` and `verify_metrics.json` in `--output`, with
a PASS/FAIL verdict against the SLO (or measurements only when no SLO is
passed). Non-zero exit code on FAIL.

Scope and disclosures:
- Supported backend adapters live in `autopilot.verifier.backend_adapter`:
  `llama.cpp` (fully exercised local path) and `vllm` (`vllm serve` launch
  mapping, OpenAI-compatible streaming requests, and `/metrics` aliases for
  `num_requests_waiting`, `num_requests_running`, `gpu_cache_usage_perc` /
  `kv_cache_usage_perc`). SGLang plans are still rejected up front until its
  adapter is added; `--binary` defaults to `llama-server` or `vllm` based on
  the plan backend.
- Everything the plan asks for that the runtime cannot express is listed in
  the report's **Unverified Assumptions** section. For llama.cpp: precision
  comes from the GGUF you pass, fp8 KV falls back to f16, pool placement /
  gpu_memory_utilization don't exist, prompt chunking cannot be disabled, and
  `tp/pp != 1` plans are rejected (`llama.cpp` has no tensor/pipeline
  parallelism). For vLLM: `bf16`/`fp16` map to `--dtype`, `fp8` maps to
  `--quantization fp8` with `--dtype auto`, `kv_cache_dtype` maps `auto`/`fp8`
  (other dtypes fall back to `auto`), `tp`/`pp`/`max_num_seqs`/
  `max_num_batched_tokens`/`max-model-len` and positive prefix-cache /
  chunked-prefill flags map directly; `prefill_chunk_size`, generic
  `int8`/`int4` precision flags, disable-feature switches and local GPU pool
  placement are disclosed as unverified assumptions. Multi-replica vLLM runs
  launch N separate `vllm serve` processes on the same host.
- A real local end-to-end run was completed on Apple Silicon (M4, 16 GB) with
  the vLLM Metal plugin (`vllm-metal` wheels for vLLM 0.35.0) and
  `Qwen/Qwen3-0.6B`: `verify` launched `vllm serve` through the adapter mapping,
  streamed 8 requests at concurrency 2, parsed the labeled `/metrics` gauges,
  emitted reconcile-compatible telemetry, and passed a local SLO (p95 TTFT 1500
  ms / p95 ITL 50 ms; measured p50/p95 TTFT 48/373 ms, p50/p95 ITL 14/18 ms,
  103 tok/s, 0 errors). That run also exposed and fixed Prometheus label
  stripping for vLLM gauges. CI's default suite still uses stub servers to stay
  dependency-free. Real-server checks are in `tests/test_vllm_integration.py`
  (gated by `AUTOPILOT_VLLM_BINARY` / `AUTOPILOT_VLLM_MODEL`; the base test
  passed locally, while FP8/TP/PP tests skipped because `vllm-metal` on an M4
  rejects online FP8 and `tensor_parallel_size > 1`). A manual self-hosted GPU
  workflow (`.github/workflows/vllm-gpu.yml`) runs the same suite on CUDA with
  FP8-capable and multi-GPU runners; those paths still need an actual GPU
  runner execution and are not claimed as locally verified.
- **Multi-replica plans are verified as written**: `replicas: N` launches N
  `llama-server` processes on `--port .. --port+N-1` and spreads requests
  round-robin across them. The disclosure notes that all replicas share this
  one host's devices/memory, so inter-replica contention is measured rather
  than modeled.
- `--emit-telemetry` writes one record per real window (default 300s, matching
  reconcile's default window; use `--window-seconds` to change the cadence)
  with that window's own p95 TTFT/ITL,
  request rate and error rate — so reconcile can count consecutive violating
  windows and act. `queue_depth` is sampled from the backend's `/metrics`
  (`requests_deferred` for llama.cpp, `num_requests_waiting` for vLLM; summed
  over replicas and averaged per window), which is
  what makes reconcile's predictive scale-up signal (queue rising while TTFT
  is still inside the budget) observable. `gpu_utilization` is measured too:
  it is the window's mean `/metrics` `requests_processing` (summed over
  replicas) divided by the deployed parallel slots (`replicas ×
  max_num_seqs`) — a busy-slot utilization proxy, since the local harness does
  not read a GPU compute utilization ratio. That keeps the scale-down check (sustained `< 0.25`)
  reading a real occupancy signal on the local backend instead of an
  always-idle constant; it is `0.0` only when a window has no
  `requests_processing` sample or the slot count is unknown, and both the
  report (`Utilization (busy slots):`) and the telemetry note say which case
  applied.

#### Dynamic closed loop on a local host

A 4-window staged run turns the static check into the real loop: low load in
window 0, sustained high load in windows 1–3, `--emit-telemetry` to
`telemetry.jsonl`, then

```bash
autopilot reconcile --plan outputs/scenario_4/plan/deployment_plan.yaml \
  --telemetry outputs/scenario_4/dyn/telemetry.jsonl \
  --output outputs/scenario_4/dyn/reconcile/
autopilot apply --plan outputs/scenario_4/plan/deployment_plan.yaml \
  --actions outputs/scenario_4/dyn/reconcile/actions.json \
  --output outputs/scenario_4/dyn/apply/
# verify again: the plan now has replicas: 2, so verify launches two processes
```

By default reconcile needs **3 consecutive windows** (default 300s each) of the
same signal before it scales up (5 windows for scale-down; 3 windows cooldown
between actions), subject to the documented early paths (predictive, averaged
GPU headroom, severe fast path). The cadence is configurable with
`--window-seconds` / `--cooldown-windows` (the benchmark uses 15s / 1), and
`--cost-mode balanced|cost_saver` selects the GPU-headroom pre-scaling
threshold (70% vs 75%); `cost_saver` trims cost at the price of later
pre-scaling (see `docs/benchmark.md`). An explicit `--headroom-threshold`
(0.65–0.85) overrides the profile for workload-specific Pareto tuning, so the
default "timely" behavior here is ~15 minutes of sustained violation by design
— the anti-flapping confirmation is deliberate, not a detection delay bug. A
single `verify` burst shorter than one window therefore produces one row and
no action; the `scenario_4` SLO (`p95_itl_ms: 60`) is calibrated so the real
local measurements separate cleanly: one replica under concurrency 32 measures
p95 ITL ~70–95ms (violates), while low load measures ~17ms.

Measured on an Apple M4 16GB with `qwen2.5-0.5b-instruct-q4_k_m.gguf`
(4 × 300s windows, 1400 requests: window 0 concurrency 2 / max_tokens 64,
windows 1–3 concurrency 32 / max_tokens 384):

| window | load | p95 TTFT | p95 ITL | reconcile |
|---|---|---|---|---|
| 0 | low | 158ms | 17ms | healthy |
| 1 | high | 82ms | 71ms | violation 1/3 (pending) |
| 2 | high | 76ms | 68ms | violation 2/3 (pending) |
| 3 | high | 81ms | 74ms | violation 3/3 → `scale_replicas 1 → 2` |

`apply` rewrote the plan to `replicas: 2`, and a second `verify` launched two
real `llama-server` processes. **Honest caveat:** on this single host both
processes share the same GPU/Metal device — aggregate throughput rose
(210 → 273 tok/s) but p95 ITL did *not* return under 60ms (106ms at
concurrency 32, 62ms at concurrency 16), because the planner treats each
replica as a separate GPU and that assumption does not hold when N processes
share one device. `verify` discloses this in the report; the loop itself
(detect → decide → apply → re-verify) is exercised end to end.

**Predictive scale-up from sampled queue depth.** With `queue_depth` coming
from `/metrics` (`requests_deferred`), a 3-window ramp (concurrency
20 → 24 → 32, ~125-token prompts unique per request to defeat the prefix
cache, chunks paced to 16s so the request rate stays below the plan's
load-beyond-plan threshold) produced real windows:

| window | concurrency | queue_depth | p95 TTFT (budget 1750ms) | p95 ITL |
|---|---|---|---|---|
| 0 | 20 | 1 | 1729ms (98.8%) | 460ms |
| 1 | 24 | 3 | 1548ms (88.4%) | 559ms |
| 2 | 32 | 5 | 1472ms (84.1%) | 625ms |

The 1750ms budget was calibrated from a separate 5-minute probe at
concurrency 32 on the same model (pooled p95 TTFT 1516ms, 896 requests), and
the ITL budget was set to 2000ms so this run isolates the latency-budget
signal. No window breached the budget, the latest window sat at 84% of it
with a rising queue, and `reconcile` emitted (with the plan's replicas still
1 and no breach in sight):

```
scale_replicas replicas 1 -> 2 (risk=low, confidence=0.65)
reason: Predictive: TTFT p95 84.13% of the 1750ms budget with increasing
        queue depth — scaling up before the SLO is breached
```

That is the forward-looking branch acting one signal ahead of an SLO
violation, on real `llama-server` measurements rather than synthetic data.
Note window 0 was at 98.8% of budget without breaching — the predictive
branch was only emitted at window 2 because the queue trend needs at least
three windows (`MIN_TREND_SAMPLES = 3`); with a two-window history the trend
is `unknown` and reconcile correctly refuses to act on it.

The experiment is reproducible from the repo: the load ramp lives in
[`scripts/predictive_scale_up_experiment.py`](scripts/predictive_scale_up_experiment.py)
(concurrency stages, window length, pacing and prompt uniqueness are all
documented there and configurable via flags), and the calibrated budget + widened
ITL budget live in
[`examples/scenario_4_local_llamacpp/predictive_slo.yaml`](examples/scenario_4_local_llamacpp/predictive_slo.yaml)
(this is an experiment-only SLO; the scenario's serving SLO stays at
`p95_itl_ms: 60`). Reproduce with:

```bash
autopilot plan \
  --model examples/scenario_4_local_llamacpp/model.yaml \
  --cluster examples/scenario_4_local_llamacpp/cluster.yaml \
  --backends examples/scenario_4_local_llamacpp/backends.yaml \
  --traffic examples/scenario_4_local_llamacpp/traffic.jsonl \
  --profiles examples/scenario_4_local_llamacpp/runtime_profiles.yaml \
  --slo examples/scenario_4_local_llamacpp/slo.yaml \
  --output /tmp/pred_plan/

python scripts/predictive_scale_up_experiment.py \
  --plan /tmp/pred_plan/deployment_plan.yaml \
  --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --out /tmp/predictive

autopilot reconcile \
  --plan /tmp/pred_plan/deployment_plan.yaml \
  --telemetry /tmp/predictive/telemetry.jsonl \
  --slo examples/scenario_4_local_llamacpp/predictive_slo.yaml \
  --output /tmp/predictive/reconcile/
```

### Autoscaler Benchmark vs KEDA, llm-d and Dynamo

[`scripts/autoscaler_benchmark.py`](scripts/autoscaler_benchmark.py) compares
four autoscalers on one shared, deterministic workload (default: 5 → 15 → 5 QPS
over 5 minutes, Pareto 256–4096 input / 256 output tokens, 60s cold start, 1–4
replicas, 2000ms TTFT SLO). The `keda`, `llm-d` and `dynamo` arms are reference
reimplementations of their published control logic; the `autopilot` arm drives
the real `analyze_telemetry` + `decide_actions` + `SafeguardEngine` over
configurable short-cadence telemetry windows (default 15s / 1-window cooldown). Same metrics for every arm: time-to-capacity,
TTFT violation rate, p95 TTFT/ITL, replica oscillations, and replica-seconds
per 1k requests. `analyze` imports externally measured JSON files into the same
table for live-cluster comparisons.

5-seed results on `paper-5min` (short-cadence AutoPilot: 15s window, 1-window
cooldown; references use their documented 15s poll):

| policy | time→cap (s) | TTFT viol. % | p95 TTFT (ms) | oscillations | replica-s / 1k req |
|---|---|---|---|---|---|
| keda | 41.5 ± 0.0 | 37.7% ± 13.1% | 22212 ± 9650 | 0.0 ± 0.0 | 287 ± 10 |
| llm-d | 47.5 ± 7.3 | 45.5% ± 5.1% | 26771 ± 4553 | 0.4 ± 0.5 | 278 ± 4 |
| dynamo | 44.5 ± 11.2 | 37.8% ± 15.8% | 19455 ± 10745 | 0.0 ± 0.0 | 285 ± 13 |
| autopilot | 20.0 ± 7.3 | 24.1% ± 4.5% | 8705 ± 1956 | 0.0 ± 0.0 | 305 ± 5 |

**Verdict after cadence + proportional/predictive + severe fast-path changes:**
shortening observation windows to 15s and cooldown to 1 window closes the
long-ramp gap (violations 91.0% → 0.05%, p95 TTFT 336899ms → 295ms on
`slow-ramp-30min`). Proportional steps (`ceil(replicas × p95/SLO)`, capped at
4× and by the GPU budget) cut time-to-capacity; predictive pre-scaling fires on
a TTFT jump corroborated by queue or request rate, including a single mild
breach (<1.25× SLO); an averaged-GPU headroom branch (3-window average ≥70% GPU
while latency is inside SLO, confidence 0.60) adds capacity early; quiet idle
reclaim trims over-provisioned capacity; and the severe-overload fast path
(p95 ≥1.25× SLO + GPU ≥90%, confidence 0.80) bypasses the 3-window
confirmation. Beyond one replica, GPU-headroom chaining also requires the
newest window itself ≥70% so a stale average during startup cannot
over-scale. `paper-5min` is now **20.0s time-to-capacity / 24.1% violations
/ p95 8705ms**, `slow-ramp-30min` is 0.05% / p95 299ms, and `local-m4-5min`
is 8.4s / 2.4% violations / p95 1274ms — AutoPilot leads every latency
dimension across the presets. Remaining honest gap: cost premium (305 vs
278–287 replica-s/1k on paper; M4 3428 vs 3068–3239, highest arm; slow-ramp
317 vs llm-d 236); opt-in `--cost-mode cost_saver` lowers paper cost to 295/1k
and slow-ramp to 295/1k while still beating reference-arm latency (see
benchmark doc for trade-offs). see [docs/benchmark.md](docs/benchmark.md) for the ablation table,
all presets and the full verdict. Reproduce:

```bash
python scripts/autoscaler_benchmark.py simulate \
  --preset paper-5min --seeds 0,1,2,3,4 --out /tmp/bench_paper
```

On the periodic `1 → 12 → 1` QPS trace (`periodic-40min`, 10-minute cycle, 5
seeds), enabling `--autopilot-forecast-period-windows 40` with the
anti-oscillation guards, utilization-normalized capacity model (using
per-window `replicas` history), peak-over-lookahead sizing, and the
cold-start-derived lookahead (60s cold start / 15s windows auto-infers
`ceil(60/15) + 1 = 5` windows from the plan's `startup_delay_seconds` hint)
cuts TTFT violations
27.6% → 13.8% and p95 TTFT 24878 → 20082ms (capacity gap 302 → 151s) while
keeping oscillations at 6.0 (instead of 29.2 without guards), and lowers cost
to 408 replica-s/1k versus the default arm's 413 (-1.2%) by pre-scaling
directly to the needed 3 replicas instead of reacting to 4; scale-down and
forecast actions also apply asymmetric damping (half the requested step, minimum
one replica) while safety-driven scale-ups stay undamped. The feature remains
opt-in until queue-observation limitations are addressed and the startup hint
is available.

See [docs/benchmark.md](docs/benchmark.md) for the full method, the
`slow-ramp-30min` / `local-m4-5min` / `periodic-40min` presets and the
live-results JSON schema.

### Cost Tiers and Scale-to-Zero

- **Spot/preemptible pools**: declare `pricing_model: spot` on a `cluster.yaml` pool and its (lower) price flows into cost scoring. Because spot capacity is reclaimable, the disaggregation advisory keeps the long-running decode pool on on-demand capacity unless a spot discount exceeds 10%, and the plan report warns when the recommended plan runs on a spot pool (naming the on-demand fallback pools, or that none exist).
- **Scale-to-zero**: declare `minimum_replicas: 0` in `slo.yaml` `constraints` to let reconcile drop the last replica during sustained low utilization. The action reason discloses that serving stops and resuming requires a cold start; the default floor remains 1 replica.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         Plan Phase                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Inputs ──→ Workload analyzer ──→ WorkloadSummary           │
│        ──→ Memory estimator ──→ Feasibility checks         │
│        ──→ Candidate generator ──→ Valid configurations │
│        ──→ Profile lookup ──→ Latency estimation           │
│        ──→ Scorer ──→ Ranked plans + decision report        │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│                      Reconcile Phase                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Telemetry ──→ Trend analyzer ──→ Analysis summary          │
│            ──→ Decision engine ──→ Candidate actions       │
│            ──→ Safeguards ──→ Filtered actions               │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

The system is split into two independent commands sharing one data model layer. `plan` performs offline optimization over static inputs; `reconcile` performs online adjustment of a running plan against observed telemetry. See [docs/architecture.md](docs/architecture.md).

## Workload Analysis

The workload analyzer extracts traffic characteristics from request logs:

| Characteristic | Method |
|------|------|
| Token length distribution | P50/P90/P99 of input/output tokens |
| Request rate | Sliding-window RPS + peak/burst ratio |
| Prefix reuse | Coverage (share of requests carrying a prefix) × reuse rate (1 - unique/total) |
| Concurrency estimate | Little's law: L = λ × W |
| Temporal pattern | Peak/valley detection over 5-minute windows |
| Load type | Prefill-heavy (input/output > 3) vs decode-heavy |

These characteristics drive downstream decisions (prefix cache, chunked prefill, batch size). See [docs/workload-analysis.md](docs/workload-analysis.md).

> The trace's time span is a prerequisite for RPS: if all records share one timestamp (or there is a single record), the system cannot measure a rate, emits an assumed value ("records / 1 second"), and explicitly declares `RPS basis is assumed, not measured` in the decision report — capacity, GPU count, and cost are all overestimated in this case; re-export the trace with real timestamps before sizing hardware.

> Concurrency is likewise an assumption: `estimated_concurrency` follows Little's law with per-token service time estimated at 20ms (decode) + 0.5ms (prefill), not measured on the target GPU. The number is also multiplied by 1.5 to derive `max_num_seqs`, so the report declares it in the concurrency row and again under `## Unverified Assumptions`; if real per-token latency is higher, required concurrency and batch size are larger.

## Memory Estimation

Per-GPU memory is computed as:

```
model weights    = params × precision bytes / TP / PP
KV cache total   = 2 × layers × KV heads × head dim × KV dtype bytes / TP / PP
                   × max_num_seqs × context length
runtime overhead = ~5-7 GB (activations, CUDA graphs, framework buffers)
total            = (weights + KV cache + overhead) × 1.10
```

A configuration is feasible when `total ≤ GPU memory × 0.95`. See [docs/memory-estimation.md](docs/memory-estimation.md).

## Candidate Generation and Scoring

**Generation**: the Cartesian product of `GPU pool × backend × precision × TP × PP × KV cache dtype`, pruned by:
- TP must divide `num_kv_heads`
- PP must divide `num_layers`
- `TP × PP` must not exceed the pool's GPU count
- Memory must fit
- Precision quality loss must meet the threshold

**Scoring**:

```
score = w_cost × cost score + w_headroom × headroom score + w_latency × latency margin + w_conf × confidence
```

Weights shift with the optimization objective (`minimize_hourly_cost` vs `maximize_goodput`). Each plan carries a rationale explaining why each parameter was chosen. See [docs/scoring.md](docs/scoring.md).

## Closed-Loop Control Policy

The reconciler watches runtime telemetry and decides whether to adjust:

| Signal | Condition | Action |
|------|------|------|
| TTFT SLO violation | ≥3 consecutive windows over threshold, OR severe-overload fast path (1–2 windows with p95 ≥1.25× SLO AND GPU ≥90%) | Reduce `max_num_seqs` when the queue is stable and reducible (confirmed path only); otherwise scale out proportionally (`ceil(replicas × max(TTFT ratio, min(2×, queue/baseline)))`, capped 4× and by GPU budget), confidence 0.87 confirmed / 0.80 fast path |
| ITL SLO violation | ≥3 consecutive windows | Scale out when GPUs are near saturation (util > 90%) or concurrency is not reducible (`max_num_seqs` ≤ 32); otherwise reduce `max_num_seqs` |
| KV cache critical | Average utilization > 95% | Reduce `max_num_seqs`; if already at the floor, switch to FP8 KV / recommend a different pool |
| KV cache high | Average utilization > 90% | Switch to FP8 KV cache (only when the current KV dtype uses more bytes) |
| Low GPU utilization | ≥5 consecutive windows < 25% | Scale down |
| OOM events | Any OOM | Aggressively reduce `max_num_seqs`; at the floor, switch to FP8 KV / recommend a different pool |
| Elevated error rate | Average error rate > 5% | No automatic config change; flag for manual investigation of application/upstream faults (never reported as healthy; still surfaced in cycles that also produce actions, with the note that the action does not fix request failures; not repeated as a "latency normal" claim when unresolved latency/capacity signals exist in the same cycle) |
| Predictive scale-up (TTFT approaching SLO) | Latest TTFT in the 80%–100% band with no violation, OR one mild breach (<1.25× SLO), AND load evidence (TTFT jumps ≥1.25× over the prior 3-window baseline and queue ≥1.15× or request rate ≥1.25×) | Proactive `scale_replicas` +1 at low confidence (0.65), gated by GPU pool/budget headroom; when headroom is missing, the advisory is disclosed as `predictive_scale_up_blocked` instead of emitting an unexecutable action |
| Sustained GPU headroom | Latest 3-window average ≥70% GPU utilization (`cost_saver` mode: ≥75%; explicit `--headroom-threshold` overrides both) while TTFT/ITL remain inside SLO (TPOT/ITL predictive headroom not yet covered); when already beyond one replica, the newest window also has to clear the threshold | Proactive `scale_replicas` +1 at confidence 0.60, gated by GPU pool/budget headroom (discloses `predictive_scale_up_blocked` when no spare GPU); does not fire on active latency violations |

**Safeguards:**
- **Consecutive-window confirmation** — a single-window blip triggers nothing, except a load-corroborated mild breach (adds +1 at 0.65) or a severe overload window with saturated GPU (fast path at 0.80); both stay subject to cooldown and caps
- **Asymmetric thresholds** — scale-down (5 windows) is more conservative than scale-up (3 windows)
- **Cooldown** — no new action within 3 windows of the last one (state persisted in the output directory, effective across cycles)
- **Asymmetric damping** — safety-driven reactive scale-ups are never damped, while cost-saving scale-down and forecast steps are limited to `max(1, ceil(requested_gap × factor))` replicas per action; factors are configurable in `[0, 1]` via `--scale-down-damping-factor` and `--forecast-damping-factor` (default `0.5`, `1` disables damping, `0` caps at one replica); damped steps are disclosed via `analysis_summary.scale_down_damped` or `forecast_sizing.raw_target_replicas` / `damping_factor`
- **One action per cycle** — at most one adjustment per reconcile run
- **Explicit priority** — OOM > KV critical > SLO violation > KV high > low GPU utilization

TTFT/ITL thresholds are read from `slo.yaml` first (`reconcile --slo`, or the `slo_snapshot` embedded in plan output `deployment_plan.yaml`), so plan and reconcile share the same SLO source. `--slo` overrides only the fields it writes; everything else falls back to `slo_snapshot` (built-in defaults only when no snapshot exists), and inherited thresholds are labeled by origin in both the terminal and `decision_log.md` — a partial override that only changes TTFT will not silently reset the ITL threshold to defaults. The plan stage likewise surfaces constraints that `slo.yaml` omits and that were therefore filtered by built-in defaults (`⚠️ slo.yaml does not declare ...`; in reports: `Assumed from built-in defaults`): these numbers directly determine GPU count and cost and must not be mistaken for user-declared targets. This provenance flows into reconcile via `slo_assumed_constraints` in `deployment_plan.yaml`: when a snapshot default is reused again, both the terminal and the report say "never declared" rather than a vague "from plan snapshot".

See [docs/closed-loop-control.md](docs/closed-loop-control.md).

## Known Limitations

- Latency estimation is based on profile throughput (prefill time + fixed overhead + communication penalty); production still needs real profiling to calibrate
- Memory estimation does not model PagedAttention's block-level savings or prefix-cache shared memory
- Profile interpolation across GPU types has lower confidence (0.5), labeled medium confidence
- Reconcile thresholds are experience-based and need continuous tuning in real deployments
- Predictive scaling reacts to current TTFT/queue/request-rate trends (including a single mild breach with load evidence). The [seasonal detection/forecast and capacity modules](docs/seasonality.md) can optionally feed reconcile decisions via `--forecast-period-windows` (opt-in), with the lookahead auto-derived from an optional plan `startup_delay_seconds` hint (`ceil(cold_start / window_seconds) + 1` when it spans multiple windows) or set explicitly via `--forecast-horizon-windows`: a significant repeating profile sized to the peak expected over the lookahead is combined with a utilization-normalized per-replica capacity estimate to propose feed-forward target replicas, with fallback/blocked/guard disclosures in `analysis_summary.forecast_sizing` and configurable asymmetric step damping (`--scale-down-damping-factor`, `--forecast-damping-factor`; default 0.5, disclosed via `raw_target_replicas` / `damping_factor`); default behavior is unchanged
- Speculative decoding's extra memory overhead is not modeled
- `p99_e2e_ms` is not a hard constraint: the scorer does not eliminate a plan for exceeding the end-to-end budget; the reported `Estimated P99 end-to-end latency` is the derived value "P95 TTFT + P95 ITL × (P99 output tokens - 1)"; when `p99_e2e_ms` is declared and the derived value exceeds it, both the plan terminal summary and the report warn explicitly (all three built-in scenarios currently trigger this, at 1.03× / 2.15× / 3.19×, meaning their declared end-to-end budgets are stricter than what their own ITL SLO allows)
- Only decoder-only architectures are modeled: `model.yaml`'s `architecture` accepts `decoder_only` only; MoE / encoder-decoder fails at load time with "unsupported architecture"

## Extending: New GPUs, Models, or Inference Backends

### New GPU

Add an entry in `cluster.yaml` — no code change required:

```yaml
gpu_pools:
  - id: a100-nvlink
    gpu_type: A100-80GB
    count: 8
    memory_gb: 80
    topology: nvlink
    hourly_cost_per_gpu: 2.8
```

For accurate latency estimation, add a matching profile in `runtime_profiles.yaml`. `profiles` must not be empty (loading fails fast); `gpu_pools` likewise must not be an empty list ("gpu_pools cannot be empty: at least one GPU pool is required"), otherwise the candidate space is empty from step one. If no profile matches the cluster's `gpu_type`/backend/precision/tp combination, the tool falls back to conservative default profiles and surfaces the gap in the "no feasible solution" error instead of silently sizing hardware on default throughput. Partially missing profiles are not reported combination-by-combination; instead `plan` ends with one summary line: "profile coverage gap: N combinations have no calibrated profile ... e.g. H800-80GB/sglang/fp8" (per-combination detail available with `-vv`). If not even one candidate combination can be enumerated (e.g., the model and backend `supported_precisions` do not intersect), the error states "candidate space is empty" and points at those input fields rather than asking you to relax SLOs.

### New Model

Create `model.yaml` with the key fields: `parameter_count`, `num_layers` (PP divisibility), `num_kv_heads` (TP divisibility), `hidden_size` (computes head_dim).

### New Inference Backend

Add to `backends.yaml`:

```yaml
backends:
  tensorrt-llm:
    supported_precisions: [bf16, fp8, int4]
    supported_kv_cache_dtypes: [auto, fp8]
    tp_values: [1, 2, 4, 8]
    pp_values: [1, 2, 4]
    features:
      prefix_cache: true
      chunked_prefill: false
```

Then add the corresponding runtime profile. The candidate generator automatically includes the new backend in the search space.

See [docs/extending.md](docs/extending.md).

## Design Analysis

- [Scenario analysis](docs/scenario-analysis.md) — input differences per scenario, plan selection logic, reconcile behavior interpretation
- [Key design considerations](docs/key-considerations.md) — 12 core design decisions, their implementation, and verification
- [Autoscaler benchmark](docs/benchmark.md) — minimal acceptance comparison against KEDA, llm-d and Dynamo

## Testing

```bash
pytest tests/ -v --cov=autopilot
# 1264 tests, E2E coverage on the main path, 99% coverage (only the CLI `__main__` entry guard is uncovered)
```

Static checks (CI gates):

```bash
ruff check .   # lint
python -m mypy # type checking
```

Coverage scope: config validity, GPU constraints, memory estimation, TP/PP/replica resource computation, SLO evaluation, plan ranking, profile fallback, consecutive-window evaluation, cooldown anti-thrashing, high-risk action identification.

### End-to-End Scenario Commands

**Scenario 1: Customer-service chat** (high prefix reuse, TTFT-sensitive)

```bash
# Plan
autopilot plan \
  --model examples/scenario_1_customer_service/model.yaml \
  --cluster examples/scenario_1_customer_service/cluster.yaml \
  --backends examples/scenario_1_customer_service/backends.yaml \
  --traffic examples/scenario_1_customer_service/traffic.jsonl \
  --profiles examples/scenario_1_customer_service/runtime_profiles.yaml \
  --slo examples/scenario_1_customer_service/slo.yaml \
  --output outputs/scenario_1/plan/

# Reconcile
autopilot reconcile \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --telemetry examples/scenario_1_customer_service/telemetry.jsonl \
  --output outputs/scenario_1/reconcile/
```

**Scenario 2: Long generation** (decode-heavy, low prefix reuse)

```bash
# Plan
autopilot plan \
  --model examples/scenario_2_long_generation/model.yaml \
  --cluster examples/scenario_2_long_generation/cluster.yaml \
  --backends examples/scenario_2_long_generation/backends.yaml \
  --traffic examples/scenario_2_long_generation/traffic.jsonl \
  --profiles examples/scenario_2_long_generation/runtime_profiles.yaml \
  --slo examples/scenario_2_long_generation/slo.yaml \
  --output outputs/scenario_2/plan/

# Reconcile
autopilot reconcile \
  --plan outputs/scenario_2/plan/deployment_plan.yaml \
  --telemetry examples/scenario_2_long_generation/telemetry.jsonl \
  --output outputs/scenario_2/reconcile/
```

**Scenario 3: Mixed traffic** (chat + RAG + long generation, cost-sensitive)

```bash
# Plan
autopilot plan \
  --model examples/scenario_3_mixed_traffic/model.yaml \
  --cluster examples/scenario_3_mixed_traffic/cluster.yaml \
  --backends examples/scenario_3_mixed_traffic/backends.yaml \
  --traffic examples/scenario_3_mixed_traffic/traffic.jsonl \
  --profiles examples/scenario_3_mixed_traffic/runtime_profiles.yaml \
  --slo examples/scenario_3_mixed_traffic/slo.yaml \
  --output outputs/scenario_3/plan/

# Reconcile
autopilot reconcile \
  --plan outputs/scenario_3/plan/deployment_plan.yaml \
  --telemetry examples/scenario_3_mixed_traffic/telemetry.jsonl \
  --output outputs/scenario_3/reconcile/

# Scenario 4: local llama.cpp plan (CPU/Metal, up to two process slots)
autopilot plan \
  --model examples/scenario_4_local_llamacpp/model.yaml \
  --cluster examples/scenario_4_local_llamacpp/cluster.yaml \
  --backends examples/scenario_4_local_llamacpp/backends.yaml \
  --traffic examples/scenario_4_local_llamacpp/traffic.jsonl \
  --profiles examples/scenario_4_local_llamacpp/runtime_profiles.yaml \
  --slo examples/scenario_4_local_llamacpp/slo.yaml \
  --output outputs/scenario_4/plan/
```

See [docs/testing.md](docs/testing.md).

## Project Structure

```
src/autopilot/
├── cli.py                        # Click CLI entry point
├── orchestrator.py               # Workflow orchestration
├── loader.py                     # YAML/JSONL loading
├── models/                       # Pydantic v2 data models
├── analyzer/workload.py          # Traffic analysis
├── estimator/memory.py           # Memory formula
├── estimator/profile_lookup.py   # Profile matching (multi-level fallback)
├── planner/candidate_generator.py # Search + pruning
├── planner/scorer.py             # Multi-objective scoring and ranking
├── reconciler/analyzer.py        # Telemetry trend analysis
├── reconciler/decision_engine.py # Adjustment decisions
├── reconciler/safeguards.py      # Anti-thrashing mechanisms
├── reconciler/state.py           # Cross-cycle state (cooldown windows)
├── verifier/                     # Local llama.cpp launch + measurement (verify)
├── reporter/                     # Report generation
```
