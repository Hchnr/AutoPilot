# AutoPilot Detailed Design Plan

## 1. Project Overview

Implement a CLI tool that, based on model attributes, GPU resources, inference backend capabilities, business traffic, historical profiles, and SLO constraints, automatically generates an optimal inference deployment plan, and supports closed-loop dynamic adjustment based on live telemetry.

---

## 2. Technology Choices

| Dimension | Choice | Rationale |
|------|------|------|
| Language | Python 3.11+ | Rich ecosystem, suited to data processing and modeling |
| CLI framework | Click | Lightweight, mature, supports subcommands |
| Config parsing | PyYAML + Pydantic v2 | YAML parsing + strong type validation |
| Search/optimization | In-house heuristics + constraint filtering | No heavy dependencies, high controllability |
| Testing | pytest | The standard choice |
| Package management | pyproject.toml + pip | Simple and standard |

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                          CLI Layer (Click)                        │
│         autopilot plan / autopilot reconcile                     │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                     Orchestrator                                  │
│  plan_workflow() / reconcile_workflow()                           │
└───┬──────────┬──────────┬──────────┬──────────┬────────────────┘
    │          │          │          │          │
    ▼          ▼          ▼          ▼          ▼
┌───────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌──────────┐
│Workload│ │Memory  │ │Candidate│ │Scorer/ │ │Reconciler│
│Analyzer│ │Estimator│ │Generator│ │Ranker  │ │          │
└───────┘ └────────┘ └────────┘ └────────┘ └──────────┘
    │          │          │          │          │
    ▼          ▼          ▼          ▼          ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Data Models (Pydantic)                        │
│  ModelSpec, ClusterSpec, TrafficProfile, RuntimeProfile, SLO...   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 4. Module Design

### 4.1 Data Model Layer (`src/autopilot/models/`)

| File | Content |
|------|------|
| `model_spec.py` | Model definition: parameter count, layer count, hidden_size, num_attention_heads, kv_heads, precision, max_len |
| `cluster.py` | GPU Pool: type, count, memory, topology, cost |
| `backend.py` | Inference backend capabilities: supported precisions, TP/PP, features, constraints, version, launch-argument templates (configuration-driven) |
| `traffic.py` | Individual traffic records + workload analysis results |
| `profile.py` | Historical runtime profiles |
| `slo.py` | Business objectives and constraints |
| `plan.py` | Deployment plan data structures |
| `telemetry.py` | Live metrics data |

### 4.2 Workload Analyzer (`src/autopilot/analyzer/workload.py`)

**Input**: `traffic.jsonl`

**Output**: `WorkloadSummary`

**Analysis content**:
- Token length distribution: input/output P50, P90, P99
- Request rate: average RPS, peak RPS, burst coefficient (peak/avg)
- Prefix reuse rate: 1 - (unique prefix count / total requests with prefix)
- Concurrency estimation: based on arrival rate and estimated service time (Little's Law)
- Workload characteristic classification:
  - prefill_heavy vs decode_heavy (based on input/output token ratio)
  - latency_sensitive vs throughput_oriented (based on priority distribution)
- Time pattern: whether traffic has obvious peaks and valleys

**Decision impact**:
- High prefix reuse rate → tend to enable prefix cache
- Prefill-heavy → larger prefill chunk budget needed
- Decode-heavy → ITL matters, more decode throughput may be needed
- High burstiness → more capacity headroom or more replicas needed
- High concurrency → affects max_num_seqs configuration

### 4.3 Memory Estimator (`src/autopilot/estimator/memory.py`)

**Memory model**:

```
total_memory_per_gpu = model_weight_memory + kv_cache_memory + runtime_overhead + safety_margin

model_weight_memory = parameter_count * bytes_per_param / tp
  - bf16: 2 bytes/param
  - fp8: 1 byte/param

kv_cache_per_token = 2 * num_layers * num_kv_heads * head_dim * kv_dtype_bytes / tp / pp
  - head_dim = hidden_size / num_attention_heads (taken directly from the model spec's num_attention_heads field)
  - kv_dtype_bytes: auto (follows the model weight precision) or fp8 (1 byte)
  - pp: pipeline parallel splitting; each GPU holds only num_layers/pp layers

kv_cache_memory = kv_cache_per_token * max_num_seqs * max_context_length
  (use the P99 of per-request input + output totals, capped at max_model_len)

runtime_overhead = from profile (runtime_memory_overhead_gb) or default 7 GB
safety_margin = 10% of subtotal (weights + KV + runtime overhead)
```

**Feasibility check**:
- `total_memory_per_gpu <= gpu_memory_gb * 0.95` (`gpu_memory_gb` is taken from the pool's
  `memory_gb`; it is the sole basis for memory feasibility — the model name is only a
  key for profile lookup)
- `tp * pp * replicas <= gpu_count`
- `tp` must be one of the values the backend supports
- `pp` must be one of the values the backend supports
- In PP scenarios, the layer count must be divisible by pp

**Assumptions and risk notes**:
- With chunked prefill disabled, the per-batch token budget (`max_num_batched_tokens`) is the **served context ceiling**, not `max_model_len`: one forward pass must fit the entire prompt, and requests exceeding the budget cannot enter the batch (vLLM refuses to start outright when "chunked prefill is disabled and the budget < max_model_len"). The budget is derived from P90 input × max_num_seqs and clamped to [2048, 16384], independent of `max_model_len`, so the candidate generator folds this constraint **into the generation logic**:
  - When the backend declares support for `chunked_prefill`, chunking is force-enabled if the budget cannot hold the model window (the chunk is squeezed within the budget); "disabled" is kept only for models whose window fits into a single batch budget
  - When the backend **does not** support chunking (e.g., TensorRT-LLM), chunking cannot rescue the situation, so the budget is sized to the window (`max_num_batched_tokens = max_model_len`): the budget is a lower bound sized by the window rather than an upper bound, and it does not participate in latency/throughput estimation, so raising it changes neither scores nor capacity conclusions
  - The two branches together guarantee: the recommended plan either has chunking enabled, or its budget covers the whole window — i.e., a configuration that cannot even start itself is never recommended (scenario 2 once recommended `max_num_batched_tokens=6104` / `max_model_len=32768` / chunked prefill disabled, leaving the reader to fix it themselves)
- `memory_gb` and the capacity in the `gpu_type` name must refer to the same card: the former determines whether things fit, the upper bound of `max_num_seqs`, and memory headroom; the latter determines the throughput/latency profile and the (fp8) compute tier. When the two contradict (copying a pool and changing only the model name, e.g., `L40S-48GB` keeping H800's `memory_gb: 80`), the estimate uses two different cards at once, and the "it fits" in the artifacts corresponds to the other card — deployment will OOM. Both the terminal and the report call out the inconsistency at the memory headroom site; when the model name carries no capacity (in-house cards, code names), it cannot be judged and no warning is issued
- head_dim = hidden_size / num_attention_heads, with num_attention_heads read directly from the model spec
- Activation memory is relatively small at inference time and is not modeled separately for now
- CUDA Graph occupies extra GPU memory, counted as part of runtime overhead

### 4.4 Candidate Plan Generator (`src/autopilot/planner/candidate_generator.py`)

**Search space**:
```python
for gpu_pool in cluster.gpu_pools:
    for backend in backends:
        for precision in intersect(model.supported_precisions, backend.supported_precisions):
            for tp in backend.tp_values:
                for pp in backend.pp_values:
                    for kv_cache_dtype in backend.supported_kv_cache_dtypes:
                        # compute the feasible replica range
                        # compute batch parameters
                        # generate the candidate
```

**Pruning strategy** (in order):
1. **Hard-constraint filtering**: tp*pp > gpu_count → exclude
2. **Memory feasibility**: not enough memory → exclude
3. **Topology constraint**: large TP (>2) on PCIe performs poorly → marked penalty (not excluded outright; expressed via the profile's communication_penalty)
4. **SLO latency pre-check (executed by the scorer)**: estimate TTFT/ITL from profiles; clearly over the SLO → exclude (must be satisfied regardless of confidence — low confidence only lowers the score, never waives the check); the generator's `slo` parameter is used only for quality retention, capacity headroom, and GPU-count ceiling pruning. **Try adding replicas before eliminating**: when latency exceeds the SLO, add replicas one at a time within the pool's GPU count and `maximum_gpu_count`, recompute latency, take the minimum replica count that satisfies the SLO, and exclude only when the ceiling is exhausted (see "latency fallback" in `docs/scoring.md` — otherwise relaxing `minimum_capacity_headroom` reduces replica count, worsens latency, and makes the plan disappear)
5. **GPU count ceiling**: exceeding maximum_gpu_count → exclude; the pool's own card count (`pool.count`) is likewise a hard constraint, and the generated plan records it as `gpu_pool_capacity`, with reconcile taking the smaller of the two when scaling up (otherwise it would suggest configurations whose cards the pool does not even have: pool of 8 cards, budget of 16, scaled up to 3 replicas × TP4 = 12 cards)
6. **Quality constraint**: precision reduction beyond minimum_quality_retention → exclude

**Planning assumptions recorded per plan**: each plan writes its analyzed `planned_avg_rps` / `planned_peak_rps` into `deployment_plan.yaml`. These two values are not decoration: capacity, latency, and replica count are all computed from that rate, and reconcile compares the telemetry's observed rate against it — example scenario 1 plans for a 0.5 RPS peak while telemetry measures 21 RPS (42×), in which case a TTFT violation says the plan's input is stale, not that "this configuration is a few replicas short". Old plan files lack these two fields (deserialized as `None`), and reconcile makes no comparison and invents no conclusion.

**Memory estimation basis** is recorded as `kv_sizing_context_tokens`. The planner takes the P99 of per-request input + output token totals, rounds up, then caps the result at `max_model_len`. The peak-memory estimate assumes this length for each concurrent sequence. The terminal and report also count traced requests that exceed the model window.

**Batch parameter decisions**:
- `max_num_seqs`: based on concurrency estimate × headroom, constrained by memory (converge to the maximum memory can hold when it does not fit, floor 16; only when even 16 does not fit is the combination judged infeasible — never discard the whole combination because "the concurrency ceiling is too high")
- `max_num_batched_tokens`: based on prefill chunk demand and memory

**Cache parameter decisions**:
- enable_prefix_cache: enabled when prefix coverage > 30% and reuse rate > 30%, and the backend declares support
- chunked_prefill: enabled when input length P90 > 2048 (the backend must support chunked_prefill)
- prefill_chunk_size: 4096 / 2048 / 1024 chosen based on input token P50 and whether the workload is prefill-heavy

### 4.5 Plan Scoring and Ranking (`src/autopilot/planner/scorer.py`)

**Scoring dimensions** (weighted composite):

| Dimension | Weight source | Computation |
|------|----------|----------|
| SLO satisfaction | Hard constraint, violated plans eliminated | TTFT/ITL estimated from profiles, compared against the SLO |
| Cost efficiency | objective.primary | hourly_cost = gpu_count * replicas * hourly_cost_per_gpu |
| Throughput headroom | capacity_headroom constraint | (max_throughput - estimated_demand) / max_throughput |

**Ranking logic**:
1. Filter out candidates failing the hard constraints
2. Sort by composite score descending → memory headroom descending → secondary objective (breaks remaining ties)
3. Deduplicate candidates that are behaviorally equivalent (e.g., `kv_cache_dtype` auto≡fp8 under fp8 weights)
4. Output top-1 as the recommended plan, top-2/3 as alternatives

   The alternatives table's Trade-off column compares cost, TTFT, ITL, and capacity headroom together: the latency summary word (lower/higher latency) is used only when TTFT and ITL move in the same direction; mixed directions are written separately (e.g., `lower TTFT, higher ITL` — the typical shape of an alternative with a larger batch ceiling); one-sided differences state only the evidenced side, never glossed over as "latency".

**Elimination distribution when no solution exists**: the generator and scorer count each pruning reason separately (`CandidateDiagnostics`, see `src/autopilot/planner/diagnostics.py`), and when all candidates are eliminated the error message goes from "please check the constraint conditions" to "N combinations evaluated in total: a exceed pool card count, b do not fit in memory, c fall below the quality retention floor, d exceed maximum_gpu_count even at 1 replica, e violate the TTFT SLO, f violate the ITL SLO, g fall below the capacity headroom floor" (zero-count items are omitted). These reasons map to completely different remediation actions: pool change/adding GPUs, precision change, relaxing the quality floor, raising the GPU budget, relaxing latency thresholds. Each candidate counts only into the first reason it hits, so the sum never exceeds the total evaluated.

**Profiles first when profiles are missing**: the elimination distribution only answers "where it got stuck"; if the estimation itself rests on conservative default profiles (`ProfileLookup._default_profile`, confidence 0.3), pool changes / adding GPUs will systematically overbuy cards based on underestimates of throughput. Therefore `ProfileLookup` counts each match level by query combination (deduplicated); when there is no solution and default-profile hits exist, the error appends "N combinations have no usable calibration profile (runtime_profiles did not match the gpu_type/backend/precision/tp combination), estimates fell back to conservative defaults — backfill profiles first, then judge whether to change pools or add GPUs". An empty `profiles` list is rejected at the loading boundary (`profiles cannot be empty: at least one calibration profile is required`) — an empty file is not a legal input; it only disguises a configuration error as insufficient capacity.

### 4.6 Profile Lookup and Missing-Data Handling (`src/autopilot/estimator/profile_lookup.py`)

**Lookup strategy**:
1. Exact match: gpu_type + backend + precision + tp
2. Approximate match: same gpu_type different tp → linear interpolation of throughput, nonlinear adjustment of latency
3. Same-generation GPU scaling: no data for H800 but data for A100 → scale by a conservative coefficient (throughput ×0.8, latency ×1.2); the baseline profile first takes the closest TP, and among equal TP distances takes the **lowest-throughput** one (avoiding extrapolating weak cards from the strongest card); the scaled result is then capped at "no better than the target GPU's own measured tiers" (throughput takes the smaller, latency the larger, runtime overhead the larger, with measured tiers first scaled to the target TP), preventing higher-precision estimates from beating lower-precision measurements on the same card
4. Conservative defaults: completely no data → pessimistic estimates, flagged with low confidence

**Confidence annotation** (the actual values of `ProfileLookupResult.source` and their confidence):
- `exact`: exact profile match (confidence = 1.0)
- `interpolated`: interpolation or scaling within the same GPU/backend/precision (confidence = 0.7; the communication penalty takes the larger of the two tiers by topology, so the interpolated result is never more optimistic than either measured tier)
- `scaled`: conservative cross-GPU scaling (confidence = 0.5)
- `default`: completely no data, conservative defaults (confidence = 0.3)

Lookup results are cached by `(gpu_type, backend, precision, tp)`: the same parameter set is queried once each by the candidate generator and the scorer in the Plan flow; without caching, interpolation/scaling would be computed twice, and the same combination would be double-counted as degraded.

Degradation notices are **aggregated into one**: printing one WARNING per combination floods 16 lines of the same thing on the example scenarios' first run (while the actually missing profiles become harder to see). Per-combination details go to DEBUG, and `plan_workflow` emits one summary at the end (gap combination count, counts of `scaled`/`default` each, how many gpu/backend/precision kinds involved, at most 3 examples to backfill). TP interpolation (confidence 0.7) is not counted into the warning — it is the normal path.

### 4.7 Reconciler (`src/autopilot/reconciler/`)

#### 4.7.1 State Analysis (`analyzer.py`)

Reads consecutive telemetry windows and analyzes:
- SLO violations: which metrics exceed thresholds, for how many consecutive windows
- Resource pressure: GPU utilization, KV cache utilization trends
- Error states: OOM counts, error rate
- Queue depth trend: whether it keeps growing

#### 4.7.2 Decision Engine (`decision_engine.py`)

**Trigger condition matrix**:

| Signal | Consecutive windows | Action | Risk level |
|------|----------|------|----------|
| TTFT > SLO (reduce batch if queue is stable and concurrency can drop, otherwise scale up) | ≥3 | adjust_max_num_seqs / scale_replicas (low); change_tp / change_gpu_pool at the GPU ceiling (high) | low / high |
| ITL > SLO (reduce batch if GPU util ≤ 0.9 and concurrency can drop, otherwise scale up) | ≥3 | adjust_max_num_seqs / scale_replicas (low); change_tp / change_gpu_pool at the GPU ceiling (high) | low / high |
| KV Cache util > 0.95 (critical, OOM prevention) | 1 (immediate) | adjust_max_num_seqs (when concurrency can drop); escalate to change_kv_cache_dtype when concurrency is at the floor (when the merged retention rate "weight precision × KV dtype" stays not lower than `minimum_quality_retention` after switching to fp8) / change_gpu_pool (skip the dtype switch directly to a pool change when the constraint is stricter, reason disclosing the block and the merged retention rate) | low / medium / high |
| KV Cache util > 0.90 (high, switch to FP8 KV) | 1 (immediate) | change_kv_cache_dtype (only when the existing dtype's per-element footprint exceeds fp8's, and the merged retention rate "weight precision × KV dtype" after switching stays not below `minimum_quality_retention` — judged the same as the plan side's candidate filtering when the constraint is stricter, setting `kv_dtype_quality_blocked` to disclose the merged retention rate, in which case `kv_high_unactionable` is no longer set — the dtype is not the lowest footprint); flag `kv_high_unactionable` for manual review when the dtype already has the lowest footprint | medium |
| OOM count > 0 | 1 (immediate) | adjust_max_num_seqs (when concurrency can drop); escalate to change_kv_cache_dtype / change_gpu_pool when concurrency is at the floor | low / medium / high |
| GPU util < 0.25 (consecutive) | ≥5 | scale_replicas -1; flag `low_util_unactionable` for manual evaluation of a smaller GPU pool when replicas are already 1 | low |
| Sustained SLO violation, scale already at the GPU ceiling | ≥3 | change_tp (TP > 1 and even; halving TP still divides the KV head count) or change_gpu_pool (TP = 1, or odd TP where halving cannot be guaranteed to still divide the head count) | high (requires restart) |
| Average error rate > 5% (latency normal) | 1 (immediate) | no automatic config action; flag only for manual investigation of application-layer/upstream failures | — |

> `kv_high_unactionable` and `low_util_unactionable` can hold **simultaneously** (e.g., KV already 92%, GPU below 25% for 5 consecutive windows, and replicas already 1): the CLI and `decision_log.md` output both hints **one by one** as-is, neither merged into one nor degraded into "the deployment is within acceptable range".

> Risk levels are judged uniformly by `SafeguardEngine.classify_risk`: OOM / KV critical map to `adjust_max_num_seqs` (low risk) **when concurrency can drop**; **at the concurrency floor** they escalate to `change_kv_cache_dtype` (medium) or `change_gpu_pool` (high). For the full decision paths related to capacity/queue, see [Closed-Loop Control Strategy](closed-loop-control.md).

#### 4.7.3 Anti-Oscillation Mechanism (`safeguards.py`)

```python
class SafeguardEngine:
    # Cooldown: minimum windows since the last action (cross-cycle state persisted in reconcile_state.json)
    cooldown_windows = 3

    # Consecutive confirmation windows (asymmetric: scale-down is more conservative than scale-up)
    # —— see decision_engine.py
    CONSECUTIVE_WINDOWS_SCALE_UP = 3    # confirmation windows for scale-up/parameter adjustment
    CONSECUTIVE_WINDOWS_SCALE_DOWN = 5  # confirmation windows for scale-down

    # Only one action allowed per cycle
    # Risk tiers are determined uniformly by classify_risk
    HIGH_RISK_ACTIONS   = {change_tp, change_pp, change_gpu_pool, change_precision}
    MEDIUM_RISK_ACTIONS = {change_kv_cache_dtype}
    LOW_RISK_ACTIONS   = {scale_replicas, adjust_max_num_seqs}
```

> Note: the current implementation expresses cooldown and confirmation in "windows" whose length is configurable (`--window-seconds`, default 300s); cooldown is configurable via `--cooldown-windows` (default 3). `min_sample_count`, `recovery_observation_windows`, etc. are not yet implemented and do not take effect in code for now.

### 4.8 Report Generation (`src/autopilot/reporter/`)

- `plan_reporter.py`: generates `deployment_plan.yaml`, `alternatives.json`, `decision_report.md`
- `reconcile_reporter.py`: generates `actions.json`, `decision_log.md`

**decision_report.md template**:
```markdown
# Deployment Decision Report

## Workload Summary
- ...

## Resource Constraints
- ...

## Recommended Configuration
- ...

## Scoring Breakdown
- ...

## Memory Estimation
- ... (KV/peak memory is estimated from the trace's P99 context, so it must write out `KV cache sizing context: N tokens
  per sequence`; when that length is smaller than `max_model_len`, an additional warning must follow: memory headroom is not
  a worst-case upper bound, and a few concurrent requests near the window length can eat the headroom)

## Capacity & Headroom
- ...

## Cost Estimation
- ...

## Decision Rationale
- Why this tp: ... (TP>1 explains "sharded across N GPUs, reducing per-GPU memory pressure"; at TP=1 it writes "fits within a single GPU's memory, no cross-card splitting needed (saves TP communication overhead)" — no sharding, no claim of relieved per-GPU memory pressure. When larger-TP candidates exist, "why not a larger TP" is appended in the same entry; a larger-TP plan with the same replica count is preferred as the comparison baseline, so the cost multiple reflects only the TP cost; when only different-replica-count comparisons exist, it must state "N replicas vs. recommended M replicas" and that the difference does not represent the intrinsic cost of TP)
- Why this pp: ...
- Why this replicas: ... (only when the replica count was pushed up by a latency SLO: state "raised from the capacity-headroom-derived N to M" along with the actual P95 TTFT/ITL and the SLO ceiling. Not written when not pushed up, avoiding readers assuming replicas are always decided by latency)
- Why this precision: ...
- Why this prefix_cache: ...

## Estimated Latency
- P95 TTFT: ...ms (SLO: ...ms)
- P95 ITL: ...ms (SLO: ...ms)

> Both latency estimates are computed against **peak concurrency** (`workload.peak_concurrency`): an SLO is a promise to every request, including those at the peak, and capacity headroom is already estimated with `peak_rps`. Under bursty traffic the report writes both average concurrency and `Peak concurrency: N at peak RPS` in the Workload Summary — writing only average concurrency makes readers take it as the SLO evaluation's denominator and miss that concurrency at the peak is an order of magnitude higher (per-replica concurrency beyond the batch ceiling requires multiple queuing rounds).
>
> With `PP>1`, the report explains that the profile lookup has no PP dimension and the estimator leaves pipeline bubbles unmodeled. The Confidence Assessment shows the profile file's declared model, backend version, and PP calibration scope.

## Alternatives
| # | GPU Pool | Backend | TP | PP | Precision | KV Dtype | Replicas | Cost/hr | Score | Trade-off |
|---|----------|---------|----|----|-----------|----------|----------|---------|-------|-----------|
(When no feasible plan exists besides the recommendation, no empty table is rendered; instead one line is written: all other candidates were eliminated by SLO/memory/quality retention/GPU budget, or deduplicated as behaviorally equivalent to the recommendation)

## Confidence Assessment
- ...

## Unverified Assumptions
- ...

## Pre-deployment Verification Recommendations
- ...
```

---

## 5. Directory Structure

```
AutoPilot/
├── README.md
├── AI_USAGE.md
├── pyproject.toml
├── src/
│   └── autopilot/
│       ├── __init__.py
│       ├── cli.py                      # Click CLI entry
│       ├── loader.py                   # Unified loading boundary: YAML/JSONL → model validation
│       ├── orchestrator.py             # plan/reconcile workflow orchestration
│       ├── models/
│       │   ├── __init__.py
│       │   ├── model_spec.py
│       │   ├── cluster.py
│       │   ├── backend.py
│       │   ├── traffic.py
│       │   ├── profile.py
│       │   ├── slo.py
│       │   ├── plan.py
│       │   └── telemetry.py
│       ├── analyzer/
│       │   ├── __init__.py
│       │   └── workload.py
│       ├── estimator/
│       │   ├── __init__.py
│       │   ├── memory.py
│       │   └── profile_lookup.py
│       ├── planner/
│       │   ├── __init__.py
│       │   ├── candidate_generator.py
│       │   └── scorer.py
│       ├── reconciler/
│       │   ├── __init__.py
│       │   ├── analyzer.py
│       │   ├── decision_engine.py
│       │   ├── safeguards.py
│       │   └── state.py                # cross-cycle cooldown state persistence
│       └── reporter/
│           ├── __init__.py
│           ├── plan_reporter.py
│           └── reconcile_reporter.py
├── tests/
│   ├── __init__.py
│   ├── test_workload_analyzer.py
│   ├── test_memory_estimator.py
│   ├── test_candidate_generator.py
│   ├── test_scorer.py
│   ├── test_profile_lookup.py
│   ├── test_reconciler.py
│   ├── test_safeguards.py
│   ├── test_loader.py
│   ├── test_reporter.py
│   ├── test_cli.py
│   ├── test_backend_extensibility.py
│   └── test_e2e.py
├── examples/
│   ├── scenario_1_customer_service/
│   │   ├── model.yaml
│   │   ├── cluster.yaml
│   │   ├── backends.yaml
│   │   ├── traffic.jsonl
│   │   ├── telemetry.jsonl
│   │   ├── runtime_profiles.yaml
│   │   └── slo.yaml
│   ├── scenario_2_long_generation/
│   │   └── ...
│   └── scenario_3_mixed_traffic/
│       └── ...
├── outputs/
│   ├── scenario_1/{plan,reconcile}/
│   ├── scenario_2/{plan,reconcile}/
│   └── scenario_3/{plan,reconcile}/
└── docs/
    ├── background.md
    ├── architecture.md
    ├── plan.md
    ├── workload-analysis.md
    ├── memory-estimation.md
    ├── scoring.md
    ├── closed-loop-control.md
    ├── key-considerations.md
    ├── scenario-analysis.md
    ├── testing.md
    └── extending.md
```

---

## 6. Development Phases and Priorities

### Phase 1: Basic Skeleton (~4h)
1. Project initialization: pyproject.toml, directory structure, CLI registration
2. Pydantic data model definitions
3. YAML/JSONL parsing and loading
4. Example data file writing (3 scenarios)

### Phase 2: Core Logic (~10h)
5. Workload analyzer
6. Memory estimator
7. Candidate plan generator (with pruning)
8. Profile lookup and missing-data handling
9. Plan scoring and ranking
10. Plan workflow chaining

### Phase 3: Closed-Loop Adjustment (~6h)
11. Telemetry analysis
12. Decision engine
13. Anti-oscillation safety mechanisms
14. Reconcile workflow chaining

### Phase 4: Output and Testing (~6h)
15. Report generation (decision_report.md, alternatives.json, actions.json, decision_log.md)
16. Unit test coverage
17. End-to-end tests (3 scenarios pass through)

### Phase 5: Documentation and Wrap-up (~2h)
18. README.md
19. AI_USAGE.md
20. Final check and cleanup

---

## 7. Key Design Decisions

### 7.1 Backend Capabilities Are Configuration-Driven

Do not hardcode `if backend == "vllm"`; instead declare each backend's capabilities and constraints through YAML configuration. The general planning logic reads the configuration to make decisions:

```yaml
backends:
  vllm:
    version: ">=0.6.0"
    supported_precisions:
      - bf16
      - fp8
    supported_kv_cache_dtypes:
      - auto
      - fp8
    tp_values: [1, 2, 4, 8]
    pp_values: [1, 2]
    features:  # only keys the candidate generator actually reads; anything else (e.g., cuda_graph) fails at load time
      prefix_cache: true
      chunked_prefill: true
    constraints:
      - "tp * pp <= gpu_count"
      - "prefix_cache requires kv_cache"
      - "fp8 requires gpu_arch >= sm_89"

  sglang:
    version: ">=0.4.0"
    supported_precisions:
      - bf16
      - fp8
    supported_kv_cache_dtypes:
      - auto
      - fp8
    tp_values: [1, 2, 4, 8]
    pp_values: [1]
    features:
      prefix_cache: true
      chunked_prefill: true
    constraints:
      - "tp <= gpu_count"
      - "pp == 1"  # sglang does not support PP for now
      - "fp8 requires gpu_arch >= sm_89"
```

```python
class BackendSpec:
    name: str
    version: str | None  # version floor: declaration only, never validated against the actual deployment; once declared, it is disclosed as "not verified" in the plan report's Unverified Assumptions
    supported_precisions: list[str]
    supported_kv_cache_dtypes: list[str]
    tp_values: list[int]
    pp_values: list[int]
    features: dict[str, bool]  # only prefix_cache / chunked_prefill accepted: the candidate generator reads only these two keys, and other keys (spelling deviations or empty promises) fail at load time
    constraints: list[str]  # documentation-grade declarations: apart from "fp8 requires gpu_arch >= sm_89", the code does not parse specific expressions (fp8 weights / fp8 KV on sm_80 and below are pruned at generation, see estimator/gpu_arch.py; unlisted models are not guessed, and weight precision and KV dtype each get one warning per aspect)
```

Backend-specific logic, if needed, is extended via the Adapter pattern:
```python
class BackendAdapter(Protocol):
    def validate_config(self, config: DeploymentConfig) -> list[str]: ...
    def estimate_overhead(self, config: DeploymentConfig) -> float: ...
```

### 7.2 Transparency of the Memory Model

All estimation formulas and assumptions are commented in code and explained in reports. Distinguish:
- **Known**: computed directly from the model spec
- **Estimated**: interpolated from profiles
- **Assumed**: engineering defaults when data is missing

### 7.3 Search Strategy

Use **constraint filtering + grid search + scoring and ranking**:
- The search space itself is small (a few GPU types × a few TP × a few PP × a few precisions ≈ tens to hundreds of candidates)
- Hard constraints first quickly filter down to a few dozen legal candidates
- Then score and rank
- No complex optimization algorithms needed; keep interpretability

### 7.4 The Reconciler's Conservative Principle

- Prefer doing less over doing more
- Scale-down is more conservative than scale-up
- Actions involving restarts are flagged high-risk
- Only one action suggested per cycle (avoid changing multiple variables at once)
- Every decision carries a confidence score and a reason

---

## 8. Risks and Mitigations

| Risk | Mitigation |
|------|------|
| head_dim computation depends on num_attention_heads | The num_attention_heads field has been added to the model spec; head_dim = hidden_size / num_attention_heads |
| Sparse profile data | Multi-level fallback + confidence annotation implemented |
| Complex constraint expression parsing | Phase 1 uses simple string matching first; an expression engine can come later |
| Inaccurate memory estimation | 10% safety margin retained; marked as an estimate in the report |
| 48h time pressure | Strictly follow priorities; Phase 4/5 can be trimmed as needed |

---

## 9. Confirmed Issues

1. **num_attention_heads**: ✅ Confirmed to be added to the model spec as the `num_attention_heads` field.
   - For qwen3-32b: num_attention_heads = 40 (hidden_size 5120 / head_dim 128 = 40)
   - head_dim = hidden_size / num_attention_heads, computed directly from the spec with no extra assumptions

2. **Quality retention (quality_retention)**: ✅ Penalty coefficients are centrally defined in the candidate generator (fp8 weights 0.995, int8 0.99, int4 0.96, with KV cache multiplying a further 0.995~0.998); acceptability is judged by `slo.yaml`'s `constraints.minimum_quality_retention`; `model.yaml` / `backends.yaml` do **not** provide this threshold (a same-named field that was silently ignored has been removed).
   - The completed backend config contains full definitions for both the vllm and sglang backends
   - Added fields such as `version` and `supported_kv_cache_dtypes` (`default_args` has been removed: AutoPilot does not generate launch commands; values written downstream never take effect)

3. **Traffic time granularity**: ✅ Confirmed that timestamp_ms is absolute time (Unix millisecond timestamp).
   - Analysis needs aggregation statistics over time windows (e.g., per-minute/hour buckets for RPS)
   - Supports recognizing traffic time patterns (peaks/valleys, periodicity)

---

## 10. Verification Strategy

Verification goal: through automated tests and end-to-end scenario runs, prove the system meets all functional requirements and evaluation focus points in `docs/background.md`.

### 10.1 Unit Test Verification Matrix

Each unit test corresponds to one specific requirement in background.md:

| Test file | Requirement verified | Corresponding background.md section |
|----------|-------------|----------------------|
| `test_workload_analyzer.py` | Token length distribution P50/P90/P99, RPS computation, burst coefficient, prefix reuse rate, concurrency estimation, workload classification | IV.1 Workload analysis |
| `test_memory_estimator.py` | Model weight memory, precision effects, KV cache memory, TP/PP splitting, safety margin, GPU count limits | IV.2 Memory and resource feasibility |
| `test_candidate_generator.py` | Multi-candidate generation, infeasible plan exclusion, search space coverage, GPU count constraints | IV.3 Automatic plan generation |
| `test_scorer.py` | SLO satisfaction, cost ranking, throughput headroom, plan ranking logic | IV.3 Plan scoring and ranking |
| `test_profile_lookup.py` | Exact match, approximate interpolation, cross-GPU scaling, conservative defaults, confidence annotation | IV.4 Incomplete data handling |
| `test_reconciler.py` | Telemetry analysis, action generation (scale/adjust/switch), reason and confidence | IV.5 Closed-loop online adjustment |
| `test_safeguards.py` | Consecutive-window confirmation, cooldown, different scale-up/scale-down thresholds (asymmetric window counts), high-risk identification | IV.6 Preventing configuration oscillation |

### 10.2 Key Assertion Design

#### A. Workload Analysis Results Actually Influence Decisions (Not Just Display)

```python
def test_workload_drives_decision():
    """Verify: analysis results must actually influence deployment decisions, not just appear in reports"""
    # High prefix reuse rate → enable_prefix_cache = true
    high_prefix_traffic = generate_traffic(prefix_reuse_rate=0.8)
    plan_high = run_plan(traffic=high_prefix_traffic)
    assert plan_high.enable_prefix_cache is True

    # Low prefix reuse rate → enable_prefix_cache = false
    low_prefix_traffic = generate_traffic(prefix_reuse_rate=0.05)
    plan_low = run_plan(traffic=low_prefix_traffic)
    assert plan_low.enable_prefix_cache is False

def test_decode_heavy_affects_config():
    """Verify: decode-heavy workloads affect batch parameters"""
    decode_heavy_traffic = generate_traffic(avg_input=100, avg_output=2000)
    plan = run_plan(traffic=decode_heavy_traffic)
    # decode-heavy should focus on ITL; max_num_seqs should not be too large
    assert plan.max_num_seqs <= expected_conservative_limit

def test_burst_traffic_affects_replicas():
    """Verify: bursty traffic affects replica count or headroom"""
    bursty_traffic = generate_traffic(burst_ratio=5.0)
    plan_bursty = run_plan(traffic=bursty_traffic)
    steady_traffic = generate_traffic(burst_ratio=1.2)
    plan_steady = run_plan(traffic=steady_traffic)
    assert plan_bursty.replicas >= plan_steady.replicas
```

#### B. Memory Estimation Accuracy and Constraint Enforcement

```python
def test_memory_model_correctness():
    """Verify: each term of the memory formula is computed correctly"""
    # Known: qwen3-32b, bf16, tp=4
    # model_weight = 32e9 * 2 / 4 = 16 GB per GPU
    result = estimate_memory(model=qwen3_32b, precision="bf16", tp=4)
    assert abs(result.model_weight_per_gpu_gb - 16.0) < 0.1

def test_infeasible_rejected():
    """Verify: configurations that do not fit are always excluded"""
    # L40S-48GB running bf16 tp=1 needs 64GB of weights alone, definitely infeasible
    candidates = generate_candidates(model=qwen3_32b, gpu=l40s_48gb)
    for c in candidates:
        if c.precision == "bf16" and c.tp == 1:
            assert False, "infeasible plan was not filtered"

def test_tp_divides_heads():
    """Verify: TP must divide num_kv_heads"""
    candidates = generate_candidates(model=qwen3_32b)
    for c in candidates:
        assert qwen3_32b.num_kv_heads % c.tp == 0
```

#### C. Plan Ranking and Scoring

```python
def test_minimize_cost_ranking():
    """Verify: with primary=minimize_cost, the recommended plan is the cheapest feasible one"""
    plans = run_plan(slo=cost_first_slo)
    assert plans.recommended.hourly_cost <= plans.alternatives[0].hourly_cost

def test_slo_hard_constraint():
    """Verify: all recommended plans satisfy the SLO hard constraints"""
    plans = run_plan(slo=strict_slo)
    assert plans.recommended.estimated_p95_ttft_ms <= strict_slo.p95_ttft_ms
    assert plans.recommended.estimated_p95_itl_ms <= strict_slo.p95_itl_ms

def test_at_least_two_alternatives():
    """Verify: at least two alternatives are output"""
    plans = run_plan()
    assert len(plans.alternatives) >= 2
```

#### D. Incomplete-Data Degradation

```python
def test_missing_profile_fallback():
    """Verify: the system does not crash when profiles are missing, uses conservative estimates and flags low confidence"""
    result = run_plan(profiles=empty_profiles)
    assert result.recommended is not None
    assert result.confidence < 0.7  # confidence should be clearly lower than with complete profiles

def test_interpolation_between_tp():
    """Verify: same GPU different TP can be interpolated"""
    # profiles exist for tp=2 and tp=8; query tp=4
    lookup = profile_lookup(gpu="H800", tp=4, profiles=partial_profiles)
    assert lookup.source == "interpolated"
    assert lookup.confidence < 1.0
```

#### E. Reconcile Closed-Loop Verification

```python
def test_slo_violation_triggers_action():
    """Verify: sustained multi-window SLO violations trigger actions"""
    telemetry = generate_telemetry(p95_ttft_ms=[920, 950, 930], windows=3)
    actions = reconcile(plan=current_plan, telemetry=telemetry, slo_ttft=800)
    assert len(actions) > 0
    assert actions[0].action in ["scale_replicas", "adjust_max_num_seqs"]

def test_single_spike_no_action():
    """Verify: single-window fluctuations do not trigger actions (anti-oscillation)"""
    telemetry = generate_telemetry(p95_ttft_ms=[920, 500, 500], windows=3)
    actions = reconcile(plan=current_plan, telemetry=telemetry, slo_ttft=800)
    assert len(actions) == 0

def test_cooldown_respected():
    """Verify: no new actions during cooldown"""
    actions = reconcile(
        plan=current_plan,
        telemetry=violation_telemetry,
        last_action_time=recent_time,  # within cooldown
    )
    assert len(actions) == 0

def test_scale_down_more_conservative():
    """Verify: scale-down is more conservative than scale-up"""
    # Mild low load does not scale down
    low_load = generate_telemetry(gpu_util=[0.3, 0.35, 0.32], windows=3)
    actions_low = reconcile(plan=current_plan, telemetry=low_load)
    # Longer duration / lower load required to scale down
    assert len(actions_low) == 0  # 3 windows are not enough to scale down

def test_high_risk_action_flagged():
    """Verify: changes involving restarts are flagged high-risk"""
    telemetry = generate_telemetry(sustained_overload=True, windows=10)
    actions = reconcile(plan=current_plan, telemetry=telemetry)
    tp_changes = [a for a in actions if a.action == "change_tp"]
    for a in tp_changes:
        assert a.risk_level == "high"
        assert a.requires_restart is True
```

### 10.3 End-to-End Scenario Verification

The three scenarios map directly to the requirements in section 5 of background.md:

#### Scenario 1: Customer-Service Chat with High Prefix Reuse

| Expected behavior | Verification method |
|----------|----------|
| prefix_cache enabled | Assert `plan.enable_prefix_cache == True` |
| NVLink GPUs chosen (large TP needs high bandwidth) | Assert `plan.gpu_pool == "h800-sxm"` |
| TTFT meets the strict SLO | Assert `plan.estimated_p95_ttft_ms <= slo.p95_ttft_ms` |
| Enough headroom at traffic peaks | Assert `plan.capacity_headroom >= slo.minimum_capacity_headroom` |
| decision_report explains why prefix cache is enabled | Check the report contains prefix-cache-related rationale |

#### Scenario 2: Long-Form Text Generation

| Expected behavior | Verification method |
|----------|----------|
| ITL matters more than TTFT | Plan selection leans toward decode throughput rather than prefill speed |
| Large KV cache footprint → fp8 kv_cache_dtype may be chosen | Assert fp8 KV is chosen when memory is tight |
| max_num_seqs bounded by the floor of 16 (all three low-RPS scenarios take 16) | Assert `plan.max_num_seqs >= 16` and that longer inputs mean larger KV memory |
| prefix_cache disabled (low coverage: only 9% of requests carry a prefix, below the 30% threshold) | Assert `plan.enable_prefix_cache == False` |

#### Scenario 3: Cost-Sensitive Mixed Traffic

| Expected behavior | Verification method |
|----------|----------|
| L40S may be chosen (lower cost) | Verify GPU pool selection logic under cost constraints |
| Clear trade-off between cost and latency | alternatives show different cost/latency trade-offs |
| Traffic changes → reconcile gives adjustment suggestions | Test reconcile with telemetry from changing traffic |

#### End-to-End Run Verification Script

```bash
#!/bin/bash
# End-to-end manual verification script (equivalent to the pipeline in tests/test_e2e.py)
set -e

echo "=== Scenario 1: Customer-Service Chat with High Prefix Reuse ==="
autopilot plan \
  --model examples/scenario_1_customer_service/model.yaml \
  --cluster examples/scenario_1_customer_service/cluster.yaml \
  --backends examples/scenario_1_customer_service/backends.yaml \
  --traffic examples/scenario_1_customer_service/traffic.jsonl \
  --profiles examples/scenario_1_customer_service/runtime_profiles.yaml \
  --slo examples/scenario_1_customer_service/slo.yaml \
  --output outputs/scenario_1/plan/

# Verify output files exist and are non-empty
[ -s outputs/scenario_1/plan/deployment_plan.yaml ]
[ -s outputs/scenario_1/plan/alternatives.json ]
[ -s outputs/scenario_1/plan/decision_report.md ]

echo "=== Scenario 1: Reconcile ==="
autopilot reconcile \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --telemetry examples/scenario_1_customer_service/telemetry.jsonl \
  --output outputs/scenario_1/reconcile/

[ -s outputs/scenario_1/reconcile/actions.json ]
[ -s outputs/scenario_1/reconcile/decision_log.md ]

echo "=== Scenario 2: Long-Form Text Generation ==="
autopilot plan \
  --model examples/scenario_2_long_generation/model.yaml \
  --cluster examples/scenario_2_long_generation/cluster.yaml \
  --backends examples/scenario_2_long_generation/backends.yaml \
  --traffic examples/scenario_2_long_generation/traffic.jsonl \
  --profiles examples/scenario_2_long_generation/runtime_profiles.yaml \
  --slo examples/scenario_2_long_generation/slo.yaml \
  --output outputs/scenario_2/plan/

echo "=== Scenario 3: Cost-Sensitive Mixed Traffic ==="
autopilot plan \
  --model examples/scenario_3_mixed_traffic/model.yaml \
  --cluster examples/scenario_3_mixed_traffic/cluster.yaml \
  --backends examples/scenario_3_mixed_traffic/backends.yaml \
  --traffic examples/scenario_3_mixed_traffic/traffic.jsonl \
  --profiles examples/scenario_3_mixed_traffic/runtime_profiles.yaml \
  --slo examples/scenario_3_mixed_traffic/slo.yaml \
  --output outputs/scenario_3/plan/

echo "✅ All e2e scenarios passed"
```

### 10.4 Evaluation-Focus Coverage Verification

Against section 8 "Evaluation Focus" in background.md, design verifications item by item:

| Evaluation focus | Verification method | Test location |
|----------|----------|----------|
| Correctly understand model inference's resource and performance constraints | Memory formula unit tests + infeasible plan filtering | `test_memory_estimator.py` |
| Relationships among memory, KV cache, concurrency, and context length | Parameterized tests: change max_num_seqs and observe memory changes | `test_memory_estimator.py` |
| Distinct roles of TP, PP, and replicas | TP reduces per-GPU memory, PP supports very large models, replicas add throughput | `test_candidate_generator.py` |
| GPU topology's effect on parallelism choices | Large TP on PCIe carries a communication_penalty | `test_scorer.py` |
| Prefix cache's applicability to different workloads | Differentiated decisions under high/low reuse rates | `test_workload_analyzer.py` + e2e |
| Whether hard constraints are satisfied first | SLO unsatisfied → plan eliminated | `test_scorer.py` |
| Whether the optimization objective is clear and configurable | Switch the primary objective and observe ranking changes | `test_scorer.py` |
| Whether missing data is handled sensibly | Empty profile / partial profile scenarios | `test_profile_lookup.py` |
| Whether closed-loop control is safe | Full anti-oscillation test suite | `test_safeguards.py` |
| Whether the system is easy to extend to new GPUs and inference backends | Adding a backend YAML makes it usable with no code changes | `test_backend_extensibility.py` |
| Whether facts, estimates, assumptions, and risks are clearly stated | decision_report content checks | e2e output verification |

### 10.5 Output Artifact Format Verification

```python
def test_deployment_plan_schema():
    """Verify: deployment_plan.yaml contains at least the fields required by background.md"""
    plan = load_yaml("outputs/scenario_1/plan/deployment_plan.yaml")
    required_fields = [
        "gpu_pool", "replicas", "tensor_parallel", "pipeline_parallel",
        "precision", "kv_cache_dtype", "max_num_seqs",  # batch parameters
        "enable_prefix_cache",  # cache parameters
    ]
    for field in required_fields:
        assert field in plan, f"missing required field: {field}"

def test_alternatives_has_tradeoff():
    """Verify: alternatives include trade-off explanations"""
    alternatives = load_json("outputs/scenario_1/plan/alternatives.json")
    assert len(alternatives) >= 2
    for alt in alternatives:
        assert "tradeoff" in alt or "score" in alt

def test_decision_report_completeness():
    """Verify: decision_report.md contains all required sections"""
    report = read_file("outputs/scenario_1/plan/decision_report.md")
    required_sections = [
        "Workload",           # workload summary
        "Resource",           # key resource constraints
        "Recommended",        # final recommended configuration
        "Score" or "Scoring", # plan scoring
        "Memory",             # estimated memory usage
        "Capacity",           # estimated capacity and resource headroom
        "Cost",               # estimated cost
        "Rationale",          # decision rationale
        "Alternative",        # alternative plans
        "Confidence",         # confidence level
        "Assumption",         # unverified assumptions
        "Verification",       # pre-deployment recommendations
    ]
    for section in required_sections:
        assert section.lower() in report.lower(), f"report missing section: {section}"

def test_reconcile_action_schema():
    """Verify: actions.json contains the required fields"""
    actions = load_json("outputs/scenario_1/reconcile/actions.json")
    for action in actions:
        assert "action" in action
        assert "reason" in action
        assert "confidence" in action
        if action.get("requires_restart"):
            assert "risk_level" in action
```

### 10.6 Test Run Commands

```bash
# Full test suite
pytest tests/ -v --tb=short

# Per-module verification
pytest tests/test_loader.py -v
pytest tests/test_workload_analyzer.py -v
pytest tests/test_memory_estimator.py -v
pytest tests/test_candidate_generator.py -v
pytest tests/test_scorer.py -v
pytest tests/test_profile_lookup.py -v
pytest tests/test_reconciler.py -v
pytest tests/test_safeguards.py -v
pytest tests/test_reporter.py -v
pytest tests/test_cli.py -v
pytest tests/test_backend_extensibility.py -v

# End-to-end (pytest integration tests, covering the 3 scenarios' pipeline)
pytest tests/test_e2e.py -v

# Coverage
pytest tests/ --cov=src/autopilot --cov-report=term-missing
```

---

The plan is ready, all issues to be confirmed have been clarified, and the verification strategy is complete — implementation can begin.


## P/D Disaggregation What-If

`autopilot pd-what-if --scenario pd-scenario.yaml` analyzes one
user-supplied split. It prints a JSON advisory and does not launch a workload
or alter the recommended deployment plan. Start from measurements on the
target model, hardware, backend, and topology. The workload's request rate,
per-worker service times, KV transfer size, effective per-lane bandwidth, and
transfer setup time must describe the same workload. Each section's
`source` is an author declaration and may be `measured`, `assumed`,
`mixed`, or `unknown`. Costs have a separate `cost_source`.

```yaml
currency: USD
demand:
  request_rate_rps: 2
  source: measured
prefill:
  replicas: 1
  mean_service_ms: 100
  hourly_cost_per_replica: 2
  source: measured
  cost_source: assumed
decode:
  replicas: 1
  mean_service_ms: 200
  hourly_cost_per_replica: 3
  source: measured
  cost_source: assumed
transfer:
  kv_bytes_per_request: 100000000
  bandwidth_bytes_per_second: 1000000000
  fixed_latency_ms: 0
  parallel_transfers: 1
  cost_per_gb: 0.1
  source: measured
  cost_source: assumed
```

Service times are mean per-request times on a single worker, excluding any
queue. Transfer time is KV bytes divided by effective bandwidth per
independent lane, plus setup latency. The model uses a steady-state M/M/c
queue at each stage with Poisson arrivals and independent exponential service
times, and adds the resulting mean queue and service times. It assumes all
requests traverse all three stages, with no shared-link contention, batching,
cache hits, errors, or service-time change under load. The total is an
expected mean response time, not TTFT, ITL, P95, or an SLO guarantee. If a
stage's offered utilization reaches 100%, its mean wait and the total mean
are unavailable and the result is `unstable`.

The tool enumerates missing performance inputs and reports
`insufficient_data` rather than filling them with guessed numbers. Cost
inputs can be omitted independently; cost then remains unavailable.
Replica prices are per-provisioned-replica per hour, including any hardware
or other component the author chooses to include. Network price is per
decimal GB transferred. Hourly transfer cost assumes every arrival transfers
the specified bytes, including in an unstable scenario. The report includes
its assumptions and never claims source declarations were independently
validated. A realistic comparison requires measuring a collocated baseline
under the same traffic; this tool does not model or choose that baseline.


## Multi-Model Shared Budget What-If

Run `autopilot multi-model-budget --scenario budget.yaml` to evaluate
existing model plans against declared pool quotas. This command produces
JSON advisory output. It assumes every model replica uses dedicated integer
GPUs, with TP × PP GPUs per replica. It does not schedule workloads or
establish whether different models can share a GPU.

Paths in the scenario are resolved relative to the scenario file.

```yaml
currency: USD
pools:
  - id: h800-sxm
    gpu_type: H800-80GB
    gpu_capacity: 8
    hourly_cost_per_gpu: 3.5
    source: measured
    version: cluster-snapshot-2026-12-29
    shared_resources:
      cpu_cores: 32
      host_memory_gib: 128
      network_gbps: 20
services:
  - name: model-a
    plan: model-a/deployment_plan.yaml
    target_replicas: 1
    source: assumed
    version: service-config-v1
    resources_per_replica:
      cpu_cores: 8
      host_memory_gib: 32
      network_gbps: 2
  - name: model-b
    plan: model-b/deployment_plan.yaml
    target_replicas: 2
    source: assumed
    resources_per_replica:
      cpu_cores: 6
      host_memory_gib: 16
      network_gbps: 3
```

Each plan's GPU pool ID determines its pool. GPU type comparisons use exact
strings and do not resolve aliases. Set pool and service `source` to
`measured`, `assumed`, `mixed`, or `unknown`. These are user declarations.
Optional versions help record their provenance. Each service output also
records the plan's SHA-256 revision and its per-GPU memory estimate, which
may be stale if the plan has been edited after planning.

GPU, CPU, host memory, and network budgets report the known demand, missing
service inputs and status. A known demand above a declared capacity is
`exceeded`, including when other service demand is unknown. A missing
capacity or nonzero service's missing demand is `unknown`. A pool whose
declared GPU type differs from an active plan is `incompatible`, unless
a capacity exceedance is already known. A pool without a declared GPU type
has unknown compatibility. An aggregate `within_budget` result needs all
capacities, per-replica values and matching GPU types. An unused service
has no resource demand.

Hourly cost sums only the declared GPU unit prices multiplied by requested
GPU counts. Missing prices make the overall total unknown when GPUs are
requested. CPU, RAM, networking and storage are excluded. Pool-level budget
fit is not evidence that node-level GPU availability, placement topology,
other running workloads or multi-model memory isolation are feasible.
