# Three-Scenario Plan Analysis

## Scenario Overview

The three scenarios use the same model (Qwen3-32B) and the same cluster (H800×8 + L40S×16), and verify how the system's decisions differ across workloads through distinct traffic characteristics and SLO constraints.

## Input Parameter Comparison

| | Scenario 1: Customer-service chat | Scenario 2: Long-form generation | Scenario 3: Mixed traffic |
|--|--|--|--|
| Request count | 500 | 300 | 400 |
| Input P50/P90/P99 | 3562/4653.6/4967.1 | 487/763.1/792.01 | 1280.5/4422.2/5743.08 |
| Output P50/P90/P99 | 303/468.1/498 | 2759.5/3738.2/3943.1 | 457.5/2104.9/2977.1 |
| Input/output ratio | 11.5 (heavily prefill-bound) | 0.2 (heavily decode-bound) | 2.2 (mixed) |
| Prefix coverage | 100% | 9% | 51% |
| Prefix reuse rate | 0.99 | 0.50 | 0.99 |
| Interactive share | 91% | 60% | 76% |
| TTFT SLO | 800ms (strict) | 2000ms (loose) | 1500ms (moderate) |
| ITL SLO | 45ms | 35ms (strict) | 50ms (loose) |
| Max GPU count | 8 | 8 | 16 |
| Capacity headroom requirement | 20% | 15% | 15% |

## Recommended Plan Comparison

| | Scenario 1 | Scenario 2 | Scenario 3 |
|--|--|--|--|
| GPU pool | H800 NVLink | H800 NVLink | H800 NVLink |
| TP / PP | 4 / 1 | 4 / 1 | 4 / 1 |
| Precision | FP8 | FP8 | FP8 |
| Replicas | 1 | 1 | 1 |
| Prefix cache | ✅ enabled | ❌ disabled | ✅ enabled |
| Chunked prefill | ✅ enabled | ✅ enabled | ✅ enabled |
| Prefill chunk size | 1024 | 1024 | 1024 |
| max_num_batched_tokens | 16384 | 6104 | 16384 |
| max_num_seqs | 16 | 16 | 16 |
| KV cache dtype | auto (fp8) | auto (fp8) | auto (fp8) |
| Estimated per-GPU memory | 17.7 GB | 17.3 GB | 19.5 GB |
| Estimated TTFT | 285.12ms | 158.39ms | 277.41ms |
| Estimated ITL | 16ms | 16.3ms | 16ms |
| Hourly cost | $14.0 | $14.0 | $14.0 |
| Capacity headroom | 92.2% | 88.0% | 96.3% |

## Reconcile Action Comparison

| | Scenario 1 | Scenario 2 | Scenario 3 |
|--|--|--|--|
| Action | scale_replicas → 2 | none (stable) | none (stable) |
| Reason | TTFT violated in 4 consecutive windows | all metrics healthy | all metrics healthy |
| Risk level | low | — | — |

## Decision Logic per Scenario

### Scenario 1: Customer-service chat

**Core characteristics**: extremely long inputs (P90=4654), short outputs, 100% of requests carry a prefix, strict TTFT requirement.

**Decision logic**:
1. **Prefix cache enabled** — coverage 100% + reuse 99%; nearly all requests hit the cache, greatly saving prefill compute
2. **Chunked prefill enabled** — input P90=4654 far exceeds the 2048 threshold; chunking is needed to keep a single prefill from blocking decode
3. **Prefill chunk size = 1024** — the traffic is prefill-heavy (input far larger than output), so a smaller chunk is chosen to reduce TTFT blocking from very long inputs
4. **Reconcile scale-up** — telemetry shows TTFT violating the SLO (800ms) in consecutive windows; a single replica lacks throughput at traffic peaks

**Why H800 instead of L40S**: the TTFT SLO is only 800ms; L40S's PCIe communication penalty of 1.4× plus lower prefill throughput would push TTFT from 285ms to ~784ms, right at the SLO boundary with no headroom.

### Scenario 2: Long-form generation

**Core characteristics**: extremely short inputs (P90=763), extremely long outputs (P90=3738), almost no prefix, strict ITL requirement.

**Decision logic**:
1. **Prefix cache disabled** — coverage is only 9%; 91% of requests would gain nothing, so enabling it just wastes memory
2. **Chunked prefill enabled (not judged by input length)** — input P90=763 is far below the 2048 threshold and a single prefill would suffice; but the budget is only 6104 while the model window is 32768, and with chunking disabled vLLM refuses to start (one forward pass cannot hold the entire prompt), so the generator forces chunking on with the chunk squeezed within the budget
3. **max_num_batched_tokens=6104** — long output sequences consume large amounts of decode time; limiting the batched token count avoids over-delaying individual requests
4. **Low TTFT (155ms)** — short inputs mean prefill takes almost no time
5. **Reconcile takes no action** — ITL 16ms is far below the 35ms SLO; the system is healthy

**Why memory is lower (17.3 GB)**: short inputs make the KV cache's `context_length` estimate smaller (P99 input + P99 output ≈ 4735 vs. 5465 in scenario 1).

### Scenario 3: Mixed traffic

**Core characteristics**: extremely wide input length spread (P50=1280, P99=5743), moderately long outputs, 51% of requests carry a prefix.

**Decision logic**:
1. **Prefix cache enabled** — coverage 51% + reuse 99%; more than half of requests benefit with a very high hit rate
2. **Chunked prefill enabled** — input P90=4422 > 2048; long-tail requests need chunking
3. **Prefill chunk size = 1024** — this scenario is classified as decode-heavy (input/output ratio 2.2 < 3) and input P50=1280 ≤ 2048, so the default 1024 chunk is chosen
4. **Highest memory (19.5 GB)** — input P99=5743 + output P99=2977 gives the largest `context_length` estimate
5. **Reconcile takes no action** — SLO is loose (TTFT 1500ms), capacity headroom 96.3%

**Why only 4 GPUs are used despite max_gpu_count=16**: FP8 TP=4 with a single replica already meets the SLO; no more resources are needed. A cost-first objective does not over-provision.

## Plan Consistency Analysis

All three scenarios chose H800 TP=4 FP8 PP=1 single replica. Reasons:
- Qwen3-32B FP8 at TP=4 needs only ~7.5 GB of weights per GPU; the 80 GB H800 has ample headroom
- TP=4 satisfies the divisibility constraint of `num_kv_heads=8` (TP ∈ {1,2,4,8} are all valid) and balances memory footprint against latency
- FP8 halves memory versus BF16, and the quality loss of <0.5% is within the 0.99 threshold
- PP=1 avoids the latency increase from a pipeline bubble
- H800 NVLink's communication penalty is 1.0, better than L40S PCIe's 1.4

**Differentiation shows up in feature toggles and batch parameters**, not in the base infrastructure choice — which is reasonable, since the model and cluster are identical and only the workload characteristics differ.
