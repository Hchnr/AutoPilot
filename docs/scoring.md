# Candidate Generation and Scoring

## Candidate Generation

### Search space

The generator enumerates the following Cartesian product:

```
GPU pool × backend × precision × TP × PP × KV cache dtype
```

Using the example inputs (2 GPU pools; vllm supports 2 precisions × 4 TP × 2 PP × 2 KV, sglang supports 2 precisions × 4 TP × 1 PP × 2 KV), a total of 2 × (32 + 16) = 96 raw combinations are produced before pruning.

> Note: `max_num_seqs` / `max_num_batched_tokens` are **deterministic functions** derived from workload and memory (see below), not search dimensions; only TP/PP/precision/replica count form the search space.

### Pruning rules (hard constraints)

Each combination is checked one by one; any failure eliminates it:

| Rule | Reason |
|------|------|
| `num_kv_heads % TP == 0` | GQA requires KV heads to be evenly distributed across TP ranks |
| `num_layers % PP == 0` | Pipeline stages must have equal layer counts |
| `TP × PP ≤ pool.count` | Cannot exceed available GPUs |
| `total memory ≤ GPU memory × 0.95` | Must fit |
| `quality retention ≥ threshold` | bf16/fp16 treated as lossless; fp8 ≈0.995, int8 ≈0.99, int4 ≈0.96; additionally the loss of the **effective** KV dtype applies (`auto` follows the weight precision; fp8 weights + auto is judged as 0.995×0.998, same as explicit fp8). The reconcile fp8-KV switch gate and the concurrency floor fallback reuse the same merged retention rate (weight precision × target KV dtype); the KV factor alone must not be used |
| `total GPUs ≤ max_gpu_count` | Resource budget defined by the SLO |

### Batch parameter selection

Candidates that pass pruning get batch parameters computed from the workload:

- **max_num_seqs**: decided in two steps — first estimate a ceiling from the workload, then converge to what actually fits in memory
  1. `_decide_max_num_seqs`: `min(max(estimated_concurrency × 1.5, 16), memory tier ceiling)`
     - Floor 16: a conservative minimum batch capacity when the concurrency estimate is low
     - Memory tier ceiling: 256 (≥80GB), 128 (≥48GB), 64 (other)
  2. `_fit_max_num_seqs`: memory footprint is monotonically non-decreasing in `max_num_seqs`, so first try the step-1 value;
     if it does not fit, binary-search `[16, decision value)` for the "maximum concurrency that actually fits" and log/record
     "converged from planned X to Y due to memory constraints" (the report's wording comes from here);
     only when even the floor 16 does not fit is the `(pool, backend, precision, TP, PP, KV dtype)` combination pruned
  - Why the second step exists: with high concurrency + long context the tier ceiling overestimates, and the old
    implementation discarded the whole combination, falsely reporting "no feasible plan" — when in fact
    lowering the concurrency makes it run
- **max_num_batched_tokens**: `max(min(input_p90 × max_num_seqs × 0.5, 16384), 2048)`
  - Clamped between 2048 and 16384
- **enable_prefix_cache**: only when prefix coverage > 30% and reuse rate > 30%, **and** the backend declares
  `features.prefix_cache`
- **enable_chunked_prefill**: when input P90 > 2048 tokens, **and** the backend declares
  `features.chunked_prefill`
  - Exception 1 (forced on): with chunking off, a single forward pass must hold the entire prompt; if the derived
    `max_num_batched_tokens` < `max_model_len`, vLLM refuses to start — so chunking is turned on regardless of how
    short the inputs are (the chunk is squeezed within the budget), guaranteeing the recommended plan itself can start
  - Exception 2 (budget sized to the window): when the backend does not support chunking there is no chunking escape
    hatch, so `max_num_batched_tokens` is raised to `max_model_len` (the budget is a lower bound sized by the window
    and does not participate in latency/throughput scoring, so it does not affect candidate scores or capacity conclusions)
- **prefill_chunk_size**: chunk size selected by input P50
  - Regular workloads: P50 > 4096 → 4096, > 2048 → 2048, otherwise 1024
  - Prefill-heavy workloads (long per-request inputs, TTFT easily blocked by long inputs) drop one tier: P50 > 4096 → 2048, otherwise 1024

### Replica count estimation

The replica count must satisfy two bases simultaneously; take the larger:

```
needed_by_concurrency = floor(estimated_concurrency × (1 + headroom) × burst_ratio / max_num_seqs) + 1
needed_by_throughput  = ceil(max(peak_rps × output_p50 / decode_tps,
                                 peak_rps × input_p90 / prefill_tps) / (1 - headroom))
needed_replicas       = max(needed_by_concurrency, needed_by_throughput)
```

Both bases are indispensable. The concurrency basis only counts "requests running simultaneously", while the scoring stage evaluates capacity headroom using **throughput**: for workloads with long inputs but low concurrency and short outputs (6 rps, input P90 4k, output 25 tokens) the concurrency basis needs only 1 replica, yet a single replica's prefill throughput cannot reach `minimum_capacity_headroom`, so the whole combination gets eliminated at the scoring stage — even though the pool still has GPUs that more replicas could use; the result is either "no feasible deployment plan can be generated", or falling back to a worse-scoring combination. Measured on 8×H800-80GB with that trace: using only the concurrency basis recommended TP=8 / 1 replica (score 0.661, confidence 0.70, estimated TTFT 338ms); after adding the throughput basis it recommends TP=4 / 2 replicas (score 0.732, confidence 1.00, estimated TTFT 269ms), both at the same total price.

The throughput basis applies only when the profile comes from measurement / interpolation / scaling (`source != "default"`): `default` is a conservative guess (prefill only 5000 tok/s); scaling replica counts by a guessed value would inflate costs for GPUs without profiles — in that case the scoring stage still evaluates capacity headroom with the same guessed profile.

The result is clamped to `[1, pool.count / (TP × PP)]` and further constrained by `max_gpu_count`.

#### Latency fallback: add replicas first, eliminate later

The formulas above reverse-engineer the replica count that "meets the capacity headroom target"; latency (TTFT/ITL) is only evaluated at the scoring stage. So when the SLO is actually latency-bound — e.g., relaxing `minimum_capacity_headroom` reduces the derived replica count and raises per-replica concurrency — the old implementation eliminated the whole combination outright, even when GPUs remained in the pool and one more replica would suffice. Measured: scenario_1 traffic scaled 20×, single pool of 8 GPUs, `minimum_capacity_headroom: 0.20` recommends TP=1 / 8 replicas (P95 TTFT 770ms); after changing to the allowed `0.0`, the replica count drops to 7, TTFT rises to 864ms exceeding the 800ms SLO, and the tool reports "no feasible deployment plan can be generated" — **relaxing a constraint made the plan disappear**, while the 8-replica plan satisfying the SLO sits in the same pool.

Therefore, once the scoring stage finds TTFT or ITL violating the SLO, it first adds replicas one at a time within `[replicas + 1, min(pool.count, max_gpu_count) / (TP × PP)]`, recomputing latency and taking the **minimum replica count that satisfies the SLO**; only when the upper limit is exhausted and it still fails is the combination eliminated (at that point the bottleneck truly is the pool/quota, and the "TTFT exceeds SLO" diagnosis is valid). The raised replica count is written into the plan's `Why this replicas`, stating that it "was raised from the capacity-headroom-derived N to M"; otherwise readers would assume the replica count still comes from capacity, and could not explain why it changes after switching pools or adjusting the SLO.

## Scoring

### Profile-based latency estimation

The expected latency of each candidate is estimated through the Profile Lookup engine:

1. **Exact match** (confidence 1.0) — a profile exists for the corresponding GPU/backend/precision/TP
2. **TP interpolation** (confidence 0.7) — same GPU/backend/precision, different TP → linear interpolation
3. **Cross-GPU scaling** (confidence 0.5) — different GPU type → scale by TP first, then apply a 0.8× conservative penalty;
   the result is capped at "no better than the best measured tier on that card" (see `_cap_by_measured`)
4. **Default values** (confidence 0.3) — no relevant profile → conservative assumptions

Latency estimation:

```
in-batch concurrency = min(per-replica concurrency, max_num_seqs)
queuing rounds       = ceil(per-replica concurrency / max_num_seqs)
TTFT = (base_ttft + input_p90 / max prefill throughput × 1000) × communication penalty × load factor × queuing rounds
ITL  = base_itl × communication penalty × load factor
```

where:
- `communication penalty` = 1.0 (NVLink) or 1.3-1.4 (PCIe)
- `load factor` = 1 + 0.1 × max(0, in-batch concurrency - 10)
- `max prefill throughput` comes from the profile's `maximum_prefill_tokens_per_second` (already TP-adjusted),
  making the TTFT estimate consistent with the profile's throughput field instead of using a physically
  unfounded linear extrapolation.
- `max_num_seqs` is the **per-replica batch ceiling** (candidate generation uses exactly it as per-replica capacity
  when estimating replica counts), so concurrency must be split into "in-batch concurrency" and "queuing rounds":
  the batch is never pushed beyond the ceiling, and in-batch degradation saturates at the ceiling; excess requests
  are not processed simultaneously but wait for the next scheduling round, hence only TTFT is amplified
  (ITL reflects per-step in-batch latency and saturates at the ceiling). Otherwise the estimate would claim that a
  plan with "per-replica concurrency 45 > batch ceiling 20" still has TTFT within the SLO.

- The denominator of `per-replica concurrency` uses **peak concurrency** `max(peak_concurrency, estimated_concurrency)`,
  not the average-load `estimated_concurrency`. An SLO promise must hold at the worst moment, and capacity headroom
  is already planned with `peak_rps`; if latency estimation switched to average concurrency, TTFT under bursty traffic
  would be underestimated by nearly an order of magnitude (measured: a trace with 1 rps normally and 15 rps for 2
  minutes has average concurrency 8.3 and peak concurrency 66.1; the old basis computed 174ms "within SLO", while
  queuing at peak yields ~835ms, already over 800ms).
  When legacy artifacts or hand-crafted `WorkloadSummary` lack `peak_concurrency` (default 0), fall back to
  `estimated_concurrency`, matching previous behavior.

- The profile lookup key is `(gpu_type, backend, precision, tp)` with **no `pp` dimension**: candidates with `PP>1`
  get the single-card, single-stage profile, and their TTFT/ITL and throughput exclude the pipeline bubble. The plan
  still evaluates such candidates (when the model does not fit on one card and TP cannot split, it is the only way
  out), but the report must state this in `## Estimated Latency` and `Confidence Assessment`, and treat capacity
  headroom as an "upper bound", not measured extrapolation.

The profile model estimates latency from prefill throughput, fixed overhead,
communication and per-replica load. Calibrate profiles with measurements from
the target deployment. The [local verification guide](local-verification.md)
covers measuring TTFT and ITL on a running server.

The planner treats `p99_e2e_ms` as an advisory budget. It estimates P99
end-to-end latency as `P95 TTFT + P95 ITL × max(P99 output tokens − 1, 0)`.
When that estimate exceeds an explicitly declared budget, both the terminal
summary and `decision_report.md` warn. Candidate filtering uses the TTFT and
ITL limits and retains candidates with an end-to-end warning.

### Capacity headroom

Capacity headroom considers both the prefill and decode bottlenecks, taking the tighter side:

```
decode_capacity  = maximum_decode_tokens_per_second × replicas
prefill_capacity = maximum_prefill_tokens_per_second × replicas
decode_demand    = peak_rps × output_tokens_p50
prefill_demand   = peak_rps × input_tokens_p90
headroom = min((decode_capacity-decode_demand)/decode_capacity,
               (prefill_capacity-prefill_demand)/prefill_capacity)
```

### Scoring function

Candidates passing the latency and headroom hard constraints enter scoring:

```python
cost_score     = 1 / (1 + hourly_cost / 100)      # lower cost → higher score
headroom_score = min(capacity_headroom, 1.0)       # larger headroom → higher score
latency_score  = (ttft_margin + itl_margin) / 2    # larger SLO margin → higher score
```

The final score is `w_cost × cost_score + w_headroom × headroom_score +
w_latency × latency_score + w_conf × confidence`. The optimization objective
sets the weights.

| Objective | cost | headroom | latency | confidence |
|------|------|----------|---------|------------|
| minimize_hourly_cost | 0.5 | 0.2 | 0.2 | 0.1 |
| maximize_goodput | 0.2 | 0.3 | 0.4 | 0.1 |

Weights are determined solely by `objective.primary`. `objective.secondary` is used for **secondary ordering of tied candidates**:
when two plans have the same composite score, `secondary=minimize_hourly_cost` prefers the cheaper one,
and `secondary=maximize_goodput` prefers the one with more headroom.

> Latency-sensitive workloads (`is_latency_sensitive`) shift 0.05 from the cost weight to latency
> (only when the cost weight > 0), so the effective weights may differ slightly from the table.

### Spot pricing

Set `pricing_model: spot` on a pool in `cluster.yaml`. Cost scoring uses
the pool's `hourly_cost_per_gpu`. If the recommended pool uses spot capacity,
the plan report discloses reclamation risk and lists any on-demand fallback
pools in the cluster.

Spot reclamation can interrupt in-flight requests and discard their KV state.
For the decode pool in a prefill-heavy workload, the disaggregation advisory
prefers on-demand capacity unless the lowest spot rate is below the lowest
on-demand rate divided by `1.10`. For a decode-heavy workload, it prefers
on-demand capacity among pools tied for the largest per-GPU memory.

### Ranking and deduplication

Candidates are ranked by the following priorities (all descending):

1. Composite score `score`
2. Memory headroom `memory_headroom = (gpu_memory - peak_memory) / gpu_memory` (ties prefer the safer)
3. Secondary objective (breaks remaining ties)

After ranking, candidates that are **behaviorally equivalent** are deduplicated: `kv_cache_dtype=auto` is equivalent to `fp8` with fp8 weights; for candidates differing only in KV dtype notation while all other configuration and estimates are identical, only the top-ranked one is kept.

### Rationale generation

Each plan carries a readable decision explanation:
- Why this TP value (memory pressure, communication topology)
- Why not a larger TP (cost multiple of larger TP vs. TTFT improvement, only when larger-TP candidates exist).
  Two comparison bases: when a **larger-TP plan with the same replica count exists**, that one is used — then the
  difference in total GPUs (replicas × TP × PP) comes only from TP, and the cost multiple and latency improvement
  can genuinely be attributed to TP; when **only larger-TP plans with different replica counts exist**, the
  cost/latency differences mix in the replica-count effect, so the rationale must state "N replicas vs.
  recommended M replicas", "differences include the replica-count effect and do not represent the intrinsic cost of
  TP", and give the capacity headroom comparison. Previously it wrote indiscriminately "its cost is about 0.6× the
  recommendation, P95 TTFT shows no improvement, poor value for money" — but that comparison was actually TP=2/7
  replicas (21.0/h) against TP=4/2 replicas (12.0/h): a plan 40% cheaper was labeled "poor value", when what really
  disqualified it was capacity headroom (47% vs 74%). When the replica count is the same and total GPUs unchanged
  (smaller PP), "poor value" is likewise not asserted; instead it says "lower composite score". The direction of the
  latency difference must also match the plan's estimated values: round first, then judge direction; if the
  difference is under 1ms write "no visible improvement" (not "improved by about 0ms"); if the larger TP's TTFT is
  worse, write "worse by about Nms (A → B)" — measured on scenario_2, the recommended TP=4 (158.39ms) vs. the
  same-replica-count TP=8 (171.92ms) was previously described as "no visible improvement", leading readers to think
  they were equal when in fact cost doubled and latency regressed 14ms.
  As with all other report numbers, both ends in parentheses keep necessary decimals: with integer rounding,
  800.6ms vs. 801.4ms would be written "worse by about 1ms (801ms → 801ms)", claiming regression while both ends
  are identical.

- Why this PP value (layer divisibility vs. pipeline overhead)
- Why this precision (cost vs. quality trade-off)
- Why prefix cache is on/off (distinguishing coverage from reuse rate, pointing to the real bottleneck)
- Why this `max_num_seqs`: two cases are explicitly distinguished — derived from "estimated concurrency × 1.5"
  (bounded by the per-card memory tier ceiling 64/128/256), or **converged by memory from the planned value**
  (stating planned value → actual value, TP/PP, effective KV dtype). Convergence previously existed only as an INFO
  log at candidate-generation time and was invisible in artifacts (yaml/json/report); operators seeing a batch far
  below the concurrency-derived value could not tell whether it came from traffic or was squeezed by memory, nor
  explain why the batch changes abruptly when the same workload switches pools.
- When convergence did not trigger, the rationale names only **the constraint that actually took effect**: when
  `concurrency × 1.5` falls short of 16, state "below the floor of 16, so the floor is used"; when the derived value
  exceeds the tier ceiling, state "exceeds the N-tier ceiling for XGB cards"; when neither applies, state "the tier
  ceiling was not reached". Previously it always wrote "batch headroom of N taken from estimated concurrency
  X × 1.5 (bounded by the Y GB tier ceiling)", but the three example scenarios have concurrency 1.1/4.7/1.8,
  giving 1/6/2 after `× 1.5` — 16 actually came from the floor, and the 80GB tier ceiling of 256 never took effect —
  so listing both constraints told the operator nothing.
  The rationale also does not restate the multiplication: `int(concurrency × 1.5)` floors, and concurrency itself
  is a floating-point estimate; hardcoding "4.7 × 1.5 = N" would not match a reader's mental 7.05.

## Output

Plans are ordered by score descending. The top-scoring plan is `recommended`; the next 1-3 are `alternatives`. Each plan includes:
- Full configuration parameters
- Estimated latency (TTFT, ITL)
- Estimated cost (hourly, monthly)
- Capacity headroom percentage
- Confidence score
- Decision rationale
