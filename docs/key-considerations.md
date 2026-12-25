# Key Technical Considerations

## 1. Are the Resource and Performance Constraints of Model Inference Correctly Understood

**Weight memory**: `parameter count × bytes per parameter / TP / PP`. For Qwen3-32B under bf16 TP=4, each GPU holds ~14.9 GB; under FP8, ~7.5 GB.

**KV cache**: `2 × num_layers × num_kv_heads × head_dim × dtype_bytes × concurrency × context length / TP / PP`. The factor 2 accounts for K and V; `head_dim = hidden_size / num_attention_heads`.

**Why KV cache dominates**: a 32B model's weights are ~65 GB (bf16), but KV cache per GPU at 64 concurrency × 7000 context is ~27 GB — already 40% of total. The longer the output, the more pronounced the decode phase's KV pressure.

**Why the load factor is only 10%**: the queued-scaling model assumes prefill compute grows linearly with concurrency; in reality batch efficiency saturates at large concurrency, so the estimate is kept conservative (rather than linearly extrapolated to unrealistically high latency).

## 2. Are the Relationships Among Memory, KV Cache, Concurrency, and Context Length Clear

**KV cache scales linearly in both dimensions**:

```
KV memory = per-token bytes × max_num_seqs × context_length
```

- Doubling `max_num_seqs` doubles KV memory
- Doubling context length doubles KV memory
- Both cannot be increased at once — this is the core trade-off of online serving

**Why context length uses P99 rather than max**: designing for `max_model_len` would hugely over-reserve memory, and requests that long are rare; using P99 covers 99% of requests, with the tail treated as risk (warning in the report). But the `_fit_max_num_seqs` binary search keeps `max_num_seqs` within the memory budget: under high concurrency + long context, a 256 tier ceiling overestimates, so it must converge to the "largest concurrency memory actually holds", otherwise the whole combination gets eliminated (the false negative "no feasible plan" despite "lowering concurrency would run").

**Long-tail risk must be disclosed**: `kv_sizing_context_tokens` (the context length the estimate assumed) is recorded in the plan, written into the report's `## Memory Estimation`, and a "memory headroom is not a worst-case upper bound" warning is emitted whenever it is smaller than `max_model_len`. On a 32k-window model, a P99 context of 5465 tokens is ~1/6 of the window, i.e., per-sequence KV is ~6× the assumed value under window-length requests — "77.8% headroom" can be eaten by a few concurrent long-context requests. For the same reason, the "over-window requests are truncated/rejected" warning must also reach the **terminal summary**: "P99 input + P99 output = 5000 tokens already exceeds max_model_len=4096 … the following conclusions hold only for the traffic that fits" — the SLO can be violated, but a request that never completes is a fundamentally different failure mode than a slow one.

**Memory feasibility gates the candidate at the "concurrency × context" level, not just the weights level**: a single probe (deciding value, feasibility) costs only one estimation, while a binary search is O(log n) extra probes — necessary only on the "does not fit" path.

## 3. Are the Distinct Roles of TP, PP, and Replicas Clear

**TP (Tensor Parallel)**:
- Splits the weight matrix and activation tensors across GPUs
- Communication all-reduces within layers; NVLink is essential, PCIe adds a 1.3-1.4× latency penalty
- Reduces per-GPU memory and KV cache footprint
- Must divide `num_kv_heads` (a GQA hard constraint)
- **Prerequisite for reducing TTFT** — a long input's prefill compute is spread across multiple cards, shortening time-to-first-token

**PP (Pipeline Parallel)**:
- Splits layers across GPUs; per-stage communication is just point-to-point activations
- Introduces a pipeline bubble: throughput at most `(PP-1)/PP` of ideal (50% at PP=2)
- Memory per GPU also drops by layer count
- Suits scenarios where "TP is capped by num_kv_heads / num_attention_heads" (e.g., 70B with a single attention head, TP unsplittable)
- **Does not improve TTFT** — pipeline depth even adds to it

**Replicas**:
- Independent copies at the same TP/PP; scale horizontally with traffic
- Do not reduce per-GPU memory or per-token latency
- The only lever for raising **throughput** and lowering queuing
- Each replica is an independent process/instance; restarts do not affect the others

**Why the decision hierarchy is replicas → TP → PP**: first satisfy throughput with replicas (the cheapest lever); when single-replica TTFT cannot meet the SLO, use TP to split prefill compute; PP is the last resort, used only when "TP cannot split or the model does not fit even at max TP".

**The relationship between scale-down and KV is not linear**: KV per replica is inversely proportional to replica count — `2 → 1` doubles per-GPU KV. Measured with 2 replicas, GPU at 15% for 6 consecutive windows, and KV at 92% (dtype already the lowest-footprint int4), the old implementation suggested `scale_replicas 2 → 1` (risk=low) while the same report said "KV 92%, manually evaluate scale-up" — following it pushes per-replica KV to ~184%, turning "about to OOM" into "OOM immediately". Therefore the scale-down branch must check KV headroom and refuse when the headroom is insufficient.

## 4. Does GPU Topology Affect Parallelism Choices

**NVLink vs. PCIe**:

| Topology | Communication penalty | All-reduce latency (TP=8) | Suitable TP range |
|------|----------|----------------------|----------|
| NVLink | 1.0× | ~5μs | 1-8 |
| PCIe | 1.3-1.4× | ~15μs | 1-4 |

**Why L40S (PCIe) is unsuitable for TP=8**: all-reduce latency at TP=8 grows super-linearly on PCIe, TTFT penalty ~2.2×, eliminating most of the cost advantage of the lower unit price.

**Why H800 (NVLink) suits TP=4-8**: NVLink all-reduce latency at TP=8 grows only mildly, and TTFT improvement comes mainly from splitting prefill compute.

**Why inter-GPU communication is ignored at PP=1**: TP's all-reduce happens inside layers, twice per forward pass; with PP=1 there is no cross-card pipeline transfer, so the dominant communication cost is TP's all-reduce. This is why NVLink is the prerequisite for a large TP.

## 5. Is Prefix Cache Applicable to the Workload

**Two metrics**:
- Coverage = requests carrying a prefix / total requests (how many can benefit)
- Reuse rate = 1 - unique prefixes / requests with a prefix (how high the hit rate is)

**Both must be checked**:
- Coverage > 30% and reuse rate > 30% → enable prefix cache
- Scenario 2: coverage is only 9% — 91% of requests gain nothing, so enabling it just wastes memory

**Why a single threshold is wrong**: prefix reuse rate is conditional on "the request carries a prefix". Scenario 2 has only 28 of 300 requests with a prefix and 50% reuse among them; a single-threshold judgment would enable prefix cache, but it helps only those 28 requests while the remaining 272 pay memory overhead for nothing.

**Prefix cache matters most in customer-service chat**: 100% coverage + 99% reuse means nearly every request reuses the knowledge-base prefix's KV, saving large amounts of prefill compute — precisely the scenario with the strictest TTFT requirements.

## 6. Are Hard Constraints Satisfied First

**Order**: feasibility (memory) → quality → SLO (latency) → budget (GPU count) → objective function.

Reason: a plan that satisfies the objective function but violates the SLO is worthless — the SLO is the **minimum bar** for going live, not an optimization target.

**Hard-constraint implementation**:
- In candidate generation, prune combinations failing the memory/quality/budget constraints
- In scoring, prune candidates whose TTFT/ITL exceed the SLO
- Only survivors with a positive score enter ranking

**The "quality retention" constraint sits in `slo.yaml`**: it is a business decision (how much precision loss is acceptable), not a model attribute. A model.yaml field of the same name that nothing read has been removed — writing it into model.yaml fails at load time with "unsupported field", preventing the silent failure of "edited model.yaml but slo.yaml took effect". The effective retention merged from weight precision and KV dtype (`bf16 × fp8 ≈ 0.993`) is applied uniformly across candidate filtering, the reconcile fp8-KV switch gate, and the concurrency-floor fallback.

## 7. Is the Optimization Objective Clear and Configurable

**Two objectives**:
- `minimize_hourly_cost`: cost weight 0.5, headroom weight 0.2, latency weight 0.2, confidence 0.1
- `maximize_goodput`: cost weight 0.2, headroom weight 0.3, latency weight 0.4, confidence 0.1

**Secondary objective**: breaks ties among candidates with equal composite scores (`minimize_hourly_cost` prefers the cheaper; `maximize_goodput` prefers the one with more headroom). Note the tie case exists in practice: two plans of the same pool/precision/TP differ only in `max_num_seqs` or KV dtype notation, with identical cost.

**Which parameters enter the objective and which do not**:
- Enters: hourly cost, capacity headroom, TTFT/ITL margins, confidence
- Does not enter directly: latency percentiles other than TTFT/ITL (e.g., p99) — captured only through headroom and margin

## 8. Is Missing Data Handled Sensibly

**The confidence hierarchy of Profile Lookup**:

| Availability | Confidence | Impact |
|----------|--------|------|
| Exact match | 1.0 | Latency estimates are trustworthy; scoring is trustworthy |
| Same GPU/backend, different TP | 0.7 | Interpolated, reasonable accuracy |
| Different GPU type | 0.5 | Conservative scaling; plan marked medium confidence |
| No relevant profile | 0.3 | Default assumptions; plan marked low confidence |

**Cross-GPU scaling uses a conservative penalty of ×0.8**: cross-GPU extrapolation usually overestimates performance (the target card may be slower in memory bandwidth or compute), so a 0.8 penalty is applied on top of scaling. But it must also be **capped at "no better than the best measured tier on the target card"**: otherwise L40S's bf16 estimate can be computed faster than L40S's measured fp8 — which is physically impossible, since fp8's throughput ceiling is higher, not lower, than bf16's. For the same reason the runtime overhead estimate must not be **below** the same card's measured value.

**The cross-GPU scaling baseline is the lowest-throughput one among measured tiers at equal TP distance**: when two tiers are equally far from the target TP, taking the slower one as the baseline is the conservative choice; picking the faster one would inflate the scaled result.

**Degradation warnings are aggregated, not spammed**: when hundreds of combinations have no matching profile, printing "profile not found" per combination is log spam; instead the gaps are aggregated into a single summary — how many combinations, involving which GPU/backend/precision kinds, and the first few example combinations to backfill.

**When data is missing, confidence is stated explicitly**: the plan report's `Confidence Assessment` maps the ProfileLookup `source` to confidence, stating "profile data for this GPU/backend/precision/TP" vs. "no matching profile, conservative default values used", and the CLI terminal gives a "profile source" note next to the recommended plan's confidence — on exact match it says which calibration profile was used; on scaled/default, it must append "profile data missing for this configuration; run load tests on the target card before rollout", not present a guessed value as a measured conclusion.

**Precision changes affect more than memory**: FP8 halves weight memory, but its quality loss (≈0.5%) must still pass the `minimum_quality_retention` constraint; FP8 KV cache similarly halves KV memory with a quality loss of ≈0.2% — the two losses compound (`0.995 × 0.998`). The quality penalty is a hard-constraint gate, not an item in the scoring function: quality is non-negotiable and must not be traded against cost.

**OOM means the plan itself failed, not that the traffic spiked**: when KV utilization persists at 95%+ under a given concurrency and context, the plan's memory budget was insufficient for the real load; the remedy is not "reduce load" but "recompute batch parameters / switch to a lower-footprint KV dtype / add memory". This is why OOM takes priority over SLO violations in the reconcile action mapping.

## Closed-Loop System Overview

The plan and reconcile phases form a closed loop:

```
plan (offline)                reconcile (online)
─────────────                 ─────────────────
traffic.jsonl                 telemetry.jsonl
     ↓                             ↓
Workload Analysis            Telemetry Analysis
     ↓                             ↓
Candidate Generation         Signal Detection
     ↓                             ↓
Scoring & Ranking            Action Mapping
     ↓                             ↓
deployment_plan.yaml ────→   actions.json
                             decision_log.md
                                   ↓
                             (operator applies, or the
                              platform applies automatically)
```

**State at the closed-loop seam**: `deployment_plan.yaml` records not only the configuration but also `slo_snapshot` (the SLO thresholds used at plan time) and `planned_avg_rps` / `planned_peak_rps` (the rates the plan assumed). The reconcile phase reads these back to judge "how far the observed load has drifted from planning assumptions" — the drift itself is often the root cause of anomalies.

## Rationale Requirements

The plan report must answer for every decision "why this and not something else":

- Why TP=4: memory fits and latency meets the SLO; TP=8 would double cost for marginal latency gain
- Why not TP=8: cost/latency trade-off analysis (if a larger-TP candidate exists, state the comparison explicitly)
- Why PP=1: the pipeline bubble (up to (PP-1)/PP throughput loss) outweighs the memory benefit when the model fits at TP=4
- Why FP8: passes the quality constraint with half the memory of bf16
- Why prefix cache on/off: distinguish coverage from reuse rate and state which is the bottleneck
- Why replicas=N: derived from concurrency × (1 + headroom) × burst_ratio / max_num_seqs

Every rationale must include the numbers it relies on, not just the conclusion.

## 9. Is the Closed-Loop Control Safe, and Does It Produce Configuration Oscillation

**The layered anti-oscillation mechanisms**:

### Consecutive-Window Confirmation
- Scale-up: requires **3** consecutive windows (15 minutes) of violation
- Scale-down: requires **5** consecutive windows (25 minutes) of low utilization
- A single fluctuation triggers no action

### Asymmetric Thresholds
- Scale-up threshold is lower (3 windows): SLO violations hit users hard
- Scale-down threshold is higher (5 windows): recovering from an erroneous scale-down costs more than slight over-provisioning

### Asymmetric Damping
- Safety-driven reactive scale-up (TTFT/ITL violations, severe fast path, headroom protection) is **never** damped: delaying it increases user-visible SLO violations
- Scale-down and low-confidence forecast steps are damped to a configurable fraction of the requested gap per action: `step = max(1, ceil(gap × factor))`; both factors default to `0.5` (`--scale-down-damping-factor` / `--forecast-damping-factor`, range `[0, 1]`, `1` disables damping, `0` caps at one replica), so single-replica steps are unchanged while a 4→1 reclaim becomes 4→2 and a 1→3 forecast move becomes 1→2
- Effective factors are disclosed in `analysis_summary.control_cadence`; benchmark overrides use `--autopilot-scale-down-damping-factor` / `--autopilot-forecast-damping-factor`
- Damped targets are explicit: `analysis_summary.scale_down_damped` records `requested_target_replicas`, `target_replicas`, `damping_factor` and `replicas`; `forecast_sizing` records `raw_target_replicas` and `damping_factor`, with a matching suffix in the action reason
- Scale-down also cools after a recent observed scale-up (low-utilization confirmation restarts at the latest `replicas` increase), so stale pre-scale-up windows cannot immediately undo a scale-up
- Trade-off: bounded steps cost ~1% extra on `periodic-40min` (cost 410→413 default, 404→408 forecast-on) with latency, capacity gap and oscillation counts unchanged

### Cooldown
- A mandatory 3-window (15-minute) cooldown follows any action
- No new action during cooldown, no matter how strong the signal
- Gives the previous action time to take effect

### One Action per Cycle
- Even with multiple signals detected, each reconcile cycle outputs one action
- Makes it easier to attribute each change's effect
- Avoids stacking conflicting adjustments

**Interrupt reset**: a healthy window in the middle of a consecutive-violation streak resets the counter.

**Why interrupt reset matters**: consider `850 → 920 → 780 → 900 → 950`. Without reset, "3 of 5 windows violated" would trigger; with reset, the sequence counts only 2 consecutive violations and does not trigger. This is the difference between "frequent intermittent violations" and "sustained violations" — the former is jitter (waiting is safer), the latter is a real shortfall (act now).

**Thresholds must have a provenance chain; provenance must persist with the artifacts**:

```
slo.yaml (written by the user)
   ↓ (only the written fields enter the model; omitted fields are not fabricated as defaults)
SloConstraints + slo_assumed_constraints (distinguishes "declared" from "default")
   ↓ (written in full into the artifact)
deployment_plan.yaml (slo_snapshot + slo_assumed_constraints)
   ↓
reconcile --plan (reads back the snapshot; fields not written by --slo inherit per-field from the snapshot)
   ↓
effective thresholds + per-field provenance (explicit / snapshot / snapshot_assumed / default)
   ↓
CLI / decision_log.md (the threshold lines are printed verbatim with sources)
```

**Merging partial configs cannot be "unwritten = reset to default"**: when a config file declares only part of a field set while other fields have their own defaults, the values of the unwritten fields must come from the nearest trusted layer with provenance attached; treating "unwritten" as "reset to default" lets one partial edit silently undo other configuration.

**"Default" is not "declared"**: `SloConstraints` ships defaults for every field, so "unwritten" and "written to the default" look identical in artifacts — the report always writes `SLO: P95 TTFT ≤ 800ms`, and readers take that as their own declared target. Consequences split two ways: a looser real SLO (e.g., 2000ms) means plans filtered at 800ms over-provision and buy extra GPUs; a stricter one (e.g., 300ms) means the recommended plan itself fails the bar while the report still claims item by item that "it is satisfied". Criterion: for every field that takes effect by default, output must distinguish "what the user wrote" from "what I filled in for you" — `model_fields_set` is exactly that boundary; the report gets a line `Assumed from built-in defaults`, the terminal a line `⚠️ slo.yaml does not declare …`. The three example scenarios declare all six constraints, so this gap is invisible in the golden artifacts and can only be tested by constructing partial SLOs.

**This boundary must survive across processes**: `plan` knows in memory which items are defaults, but it writes only `slo_snapshot` into `deployment_plan.yaml`, and once the numbers hit disk their provenance is gone. A subsequent `reconcile --plan` (without `--slo`) then labels 45ms as "source: plan snapshot (deployment_plan.yaml)" — a threshold nobody ever declared, treated as a target, and the violations and scale-up recommendations decided from it do not hold. The artifact pipeline now carries one extra field, `slo_assumed_constraints` (listing only undeclared field names), and reconcile distinguishes per-field sources as `snapshot` vs. `snapshot_assumed`, the latter surfaced as an alert in both the terminal and `decision_log.md`. Criterion: any "source/basis" information that exists only in the generation phase's terminal regresses to "value equals declaration" in the consumption phase; either write it into the artifact or the consumer cannot judge. Legacy artifacts missing the key fall back to `snapshot` and must not be reverse-inferred as "all declared".

**Alert escalation must be judged by "the thresholds actually displayed/used", not by all fields**: when `decision_log.md` decided whether to escalate `Thresholds not set by --slo` from ℹ️ to ⚠️ "built-in defaults never declared", it once iterated over every field of `slo_threshold_sources`. But `slo.yaml` usually declares only TTFT/ITL; the unwritten `maximum_gpu_count`, `minimum_capacity_headroom`, etc. are all `snapshot_assumed` in the snapshot — so even when the displayed inherited ITL was clearly user-declared (`snapshot`), the report escalated to an alert telling the user to complete `slo.yaml` and re-run `plan`, while the same cycle's terminal gave only a plain ℹ️ — the same threshold-source data, two contradictory conclusions. Report and CLI now check only the sources of the inherited thresholds actually listed. Criterion: an alert's level must be determined by the entries it accuses; the background state of unrelated fields must not downgrade declared values into assumed ones.

**"Degradation" must distinguish "absent" from "unreadable"**: when the cross-cycle state `reconcile_state.json` is corrupted (truncated, non-UTF-8, a field changed to a string, top level not an object), early implementations returned `None`, just like "first run, no state file yet". But the consequences differ completely: the former loses anti-oscillation history — cooldown is not in effect this cycle, and a scale-up just executed is immediately repeated — while terminal and artifacts both display "first adjustment". Criterion: if one degradation path covers both "normal absence" and "data corruption", the caller cannot obtain the evidence needed for disclosure — change the return value to `(value, discard reason)`, route the reason into `analysis_summary`, and print a line each in CLI and `decision_log.md`; along the way, rewrite the artifact's self-congratulatory "cooldown in effect" into "not in effect this cycle".

**Corruption detection must not rely on `int()`'s lenient coercion**: in the same corrupted state, `"last_action_window": "12345"`, `12345.7`, or `false` — `int(value)` silently turns them into integers (`false` → 0, cooldown as if never effective), so a field whose type was tampered with is still accepted as valid history. JSON integers parse to `int`; explicitly exclude `bool` and require `isinstance(value, int)`, classifying everything else as `invalid_window` for disclosure.

**Unmeasurable quantities must be stated as assumptions**: RPS = request count / observation span, where the span is derived from the trace's timestamps. If all records share a timestamp (a trace exported at second/window granularity, an export retry leaving one line, or a single record), the span is 0 and the only fallback is "record count / 1 second". That basis reads N same-instant requests as N rps: if the real span were 1 hour, capacity/GPU count/cost are overestimated by orders of magnitude, or it is simply judged "no feasible plan". So `WorkloadSummary.rps_span_unknown` marks the case, and `decision_report.md` always outputs `⚠️ RPS basis is assumed, not measured`, stating explicitly "assumed on a 1-second span, value equals record count", the impact (capacity/GPU count/cost overestimated), and the remedy (re-export with a trace carrying real timestamps). The criterion is "will a reader take this sentence as a measurement", not "does the code divide by zero".

**"Almost zero" and "zero" are the same problem**: after fixing the zero-span case, a trace with a 1ms span still divides by milliseconds to get 2000 RPS (2 requests / 0.001s), plan judges all 73 combinations as "TTFT exceeds SLO", and finally outputs "no feasible deployment plan can be generated, add GPUs/change pools" — the real reason is only that the trace is too short and RPS is unmeasurable. So the condition is relaxed from "span == 0" to "span < `MIN_MEASURABLE_SPAN_MS` (1000ms)", degraded the same way to "record count / 1 second" with the `rps_span_unknown` marker; after the fix the same input yields a normal plan at 2 RPS plus `RPS basis is assumed, not measured`. Criterion: when a division's denominator is derived from user data, ask "how small must the denominator get before the quotient loses meaning", write the measurable lower bound as a constant, and do not merely guard against division by zero.

**The same assumption must appear at every place the reader will actually look**: `rps_span_unknown` was first declared in `decision_report.md`, but the report is the artifact that is **unreadable** when there is no solution and often skipped when there is. Fifty same-instant records get read as 50 req/s, 80 of 94 combinations judged "TTFT exceeds SLO", and the error says only "does not fit in memory / backfill profiles first" — every sentence pushes ops toward adding GPUs, changing pools, backfilling profiles, when the real fix is simply a trace with a sufficient span; when there is a solution, the terminal summary gives only score and confidence, and 3 req/s computed from 3 same-instant records reads as authoritative as measured throughput. Both paths are now covered: the no-solution error appends "observation span under 1 second, rates assumed as record count / 1 second, capacity and SLO conclusions may be overestimated", and the terminal summary always prints the assumption. Criterion: an assumption that changes the direction of a conclusion (here from "add GPUs" to "re-sample") cannot live only in the detailed artifact.

**Unattainable thresholds must be blocked at the input boundary**: `minimum_capacity_headroom` is a reservation ratio, and capacity headroom `(capacity - demand) / capacity` is strictly less than 1 whenever there is traffic — so `1.0` means a target utilization of 0, unsolvable for any trace. The value was previously admitted by `le=1`, and all 46 combinations were judged "capacity headroom below the floor", with the CLI printing only "no feasible deployment plan: … 46 combinations below the capacity floor" — reading like "the cluster is too small, add GPUs/change pools" when what must change is this unattainable ratio in the SLO (measured on 8×H800 + scenario_1: switching to `1.0` reproduces the error immediately). It is now rejected at `SloConstraints`' validator for `>= 1.0` with the message "use an attainable reservation such as 0.2~0.5"; the candidate generator's branch "no requirement when `min_headroom >= 1.0`, leave elimination to the scoring stage" became unreachable code and was removed. Criterion: a field with a range that is "legal in value but mathematically unsatisfiable" will eventually have its bad news surface as something else (cluster too small / model too large); name the field at load time.

**"Defaults" written twice will diverge**: the built-in SLO thresholds used to exist in two sets — `SloConstraints` field defaults of 1000/50, while reconcile fell back to 800/45 when there was neither `--slo` nor a plan snapshot, and the CLI and report copy called 800/45 "built-in default thresholds". The consequence was not an immediate error but the same phrase meaning different numbers at different entry points: a config writing `objective` + `constraints: {}` silently got 1000/50, while writing nothing got the stricter 800/45. Now `models/slo.py`'s `DEFAULT_P95_TTFT_MS` / `DEFAULT_P95_ITL_MS` is the single source; `SloConstraints` defaults, the reconcile fallback, and the CLI/report copy all reference it; the regression clamps both ends — `load_slo` (partial config) and `generate_reconcile_report` (no-SLO alert copy) — so a rewrite on either side fails. Criterion: every number appearing in user-visible copy must have exactly one definition site in the code, or eventually one site will forget to change.

**Assumptions fed into the configuration must be written next to the configuration**: concurrency (`estimated_concurrency`) is derived by Little's law `λ × W`, where `W = output×20ms + input×0.5ms` is a pure assumption with no measured basis on any GPU; and it is not display-only — `max_num_seqs` is taken directly as "concurrency × 1.5". The report used to write only `Estimated concurrency: 1.1`, and `## Unverified Assumptions` never mentioned serving time, so readers took it as measured concurrency and, by extension, trusted the batch ceiling derived from it. The two constants are now single-sourced (`ASSUMED_DECODE_MS_PER_TOKEN` / `ASSUMED_PREFILL_MS_PER_TOKEN`), the report states "assumed … not a measurement" next to the number and explains in the assumptions list that it also determines `max_num_seqs`, and that with higher real per-token latency both the required concurrency and batch are larger (the reported values are underestimates). Criterion, same as before: ask whether this number will be used to configure a deployment, not which section of the report it appears in.

**Input errors must be locatable**: field validation failures for external inputs (model/cluster/backends/runtime_profiles/slo/deployment_plan and traffic/telemetry) are uniformly converted into `InputLoadError` with messages like `Telemetry data field validation failed: /path/telemetry.jsonl:3: p95_ttft_ms: missing required field; ...` — naming the file and, for JSONL, the line, listing at most 3 items per call plus a total count. Reasons are translated by pydantic error **type** and carry back boundary values from ctx (`gpu_utilization: must be <= 1.0`, `input_tokens: expected an integer (unparseable)`, `priority: must be one of 'interactive', 'batch', 'background'`); custom validators' translated reasons have pydantic's `Value error, ` prefix stripped; unmapped error types keep the original text rather than being swallowed into an empty string. Raising pydantic's `ValidationError` directly (`Field required [type=missing, input_value=...] For further information visit https://errors.pydantic.dev/...`) gives neither file name nor line number, leaving thousands of telemetry lines with nowhere to start; translating only "missing required field" while leaving range/type errors in English mixes unactionable sentences like `Input should be greater than or equal to 0` into the localized error output.

**Timestamps are validated at the model boundary**: `TelemetryRecord.timestamp` must parse as ISO 8601 — window indices (`reconciler.state.window_index`) and the "consecutive windows" checks all depend on it. It was previously a bare `str`, so format errors surfaced only at the post-load sort stage, with a message carrying the file path but no line number; it now goes through a field validator, whose message includes the line (`... telemetry.jsonl:2: timestamp: not a valid ISO 8601 timestamp: '01/02/2026'`).

---

## 9. Is the Closed-Loop Control Safe, and Does It Produce Configuration Oscillation (continued)

**"No automated relief" must be a judgment over the candidate list, not over a single branch**: `kv_high_unactionable` was originally set while generating "KV high" candidates (the condition being merely "the effective KV dtype is already the lowest-footprint"), yet in the same telemetry KV at 96% would also trigger the KV-critical branch, yielding `max_num_seqs 128 → 96` — a suggestion that itself lowers KV usage — while the log wrote `no automated relief available` under `## Unresolved Signals` and recommended manual scale-up, self-contradictory within one report. The flag is now judged after the candidate list is formed: it is set only when no suggestion genuinely reduces memory (reduce batch, add replicas, switch to a lower-footprint KV dtype, move to a larger-memory pool); scale-down and TP halving raise per-GPU usage and do not count as relief. All similar judgments should follow this: gather all candidates first, then conclude "cannot be done".

**Optional fields must use `is not None`, not `.get(key, default)`**: `planned_avg_rps` / `planned_peak_rps` are both `float | None` in the schema; for hand-written or trimmed plans keeping only the peak, `beyond.get('planned_avg_rps', 0)` returns `None` (the key exists with value None, so the default does not apply), and `f"{None:.2f}"` throws `TypeError: unsupported format string passed to NoneType.__format__` outright, ending reconcile with a bare traceback and not a single artifact written. The same key in the report's opening `Telemetry Analysis Summary` is already written as a conditional branch for "may be None" — the two sites must agree: with the mean missing, report only the peak. Criterion: if a field is optional in the schema, the read site must handle None — especially not by assuming it has a value because "our planner always writes these two fields".

**"Already the lowest footprint" is a claim about the dtype, and it is false when a constraint blocked the switch**: both copy variants of `kv_high_unactionable` assert "the effective KV dtype already has the lowest footprint", but it previously only checked "the candidate list is empty". Measured, `minimum_quality_retention: 0.999` lets the planner recommend only bf16 (2 bytes/token); with KV persistently at 92%, the switch to fp8 was blocked by that same constraint and the candidates were empty, so both `kv_dtype_quality_blocked` and `kv_high_unactionable` were set: the terminal first printed "already the lowest footprint, no automatically executable relief: manually evaluate scale-up or a larger-memory GPU pool", then immediately "the fp8 switch was blocked by the quality constraint" — two mutually exclusive recommendations (relax the constraint / buy cards), when the real cause was that user-declared constraint, and relaxing it halves KV. Now the quality block keeps only its dedicated disclosure key. Criterion: if a flag's copy asserts a specific cause, its criterion must include that cause, not merely assert "no way was found".

**Every "floor" in the closed loop must share a source with the planner**: the OOM branch originally wrote the `max_num_seqs` floor as 8, while the planner's floor is `MIN_MAX_NUM_SEQS = 16` (below it, single-replica throughput is too low — better to change TP/PP or add GPUs). The planner will never produce 9, so the real sequence is OOM → down to 9 → the next plan raises it back to ≥16 → OOM again — the loop manufactures its own oscillation; meanwhile the same engine's KV-critical branch, in the identical situation, escalates to lower-KV precision / pool change, so the two branches also behave inconsistently. The three batch-reduction branches now share `MIN_MAX_NUM_SEQS`, and it is written into the property tests (`test_invariants` asserts no `adjust_max_num_seqs` suggestion goes below the floor). Criterion: values produced by the closed loop must be legal values the planner could re-produce; otherwise the system is being pushed onto a state that does not exist.

---

## 10. Is the System Easy to Extend to New GPUs and Inference Backends

**Pure configuration-driven, no code changes**:

| Extension | Action | Scope of change |
|--------|------|----------|
| New GPU type | Add an entry in `cluster.yaml` | 1 config file |
| New inference backend | Add an entry in `backends.yaml` | 1 config file |
| New model | Create `model.yaml` | 1 config file |
| New runtime profile | Add an entry in `runtime_profiles.yaml` | 1 config file |

The candidate generator automatically takes the Cartesian product of `gpu_pools × backends × precisions × TP × PP × KV_dtype`. Adding options in any dimension makes the system automatically explore combinations including them.

The configuration loading boundary is uniformly "prefer an error, never silently ignore": unknown top-level keys in `backends.yaml`, unknown precisions / KV dtypes, non-mapping entries, and an explicit `name` inconsistent with the mapping key in a backend's config all produce clear load-time errors — once such fields are silently ignored, the symptoms are an empty backend set, a quietly narrowed search space, or plan names that do not match expectations, all hard to trace back from the final artifacts.

Without profiles the system still works (degraded to default values + low-confidence annotation) and never blocks decisions.

**Replica count is the larger of two bases** (concurrency + throughput); using concurrency alone systematically underestimates for long-input / low-concurrency / short-output loads: single-replica prefill throughput cannot reach `minimum_capacity_headroom`, the combination is eliminated wholesale at the scoring stage, and a pool that still has GPUs to add replicas gets reported as "no feasible plan", or falls back to a worse-scoring combination (measured on 8×H800-80GB at 6 rps with input P90 4k: before the fix TP=8/1 replica, confidence 0.70, estimated TTFT 338ms; after, TP=4/2 replicas, confidence 1.00, 269ms — same total price). Without profiles, replica counts are not inflated by the default guess values, avoiding inflated cost.

**Persistence-window criteria look only at "the current stretch" of windows.** When ITL violates, GPU saturation distinguishes "compute-bound (scale up)" from "in-batch queuing (reduce max_num_seqs)", and the criterion's scope must be **the windows violating ITL**, not the whole-run `max(gpu_util)`: the latter permanently treats a long-ago spike as "compute is saturated right now", making the "reduce batch" branch unreachable. Measured, with only the first of 8 windows at GPU 95% and the last 3 violating windows all at 45%, the whole-run-max basis gives `scale_replicas` (replicas 1→2, doubling cost) without treating the root cause; after switching to the violating-window basis, `max_num_seqs 64 → 32` is correctly given. The KV criticality criterion (only the most recent window) follows the same principle: conclusions must hold for **the present** — historical spikes must neither linger as alarms nor linger as the premise "compute is saturated".

**Profiles are calibrated per topology, so estimates must state which topology they use.** The runtime profile key is `(gpu_type, backend, precision, tp)` with no `pp` dimension: a 70B model (`num_attention_heads=1`, TP unsplittable, does not fit on one card) can only go `PP=2`, yet its P95 TTFT of 433ms and capacity headroom of 55.54% all come from the **single-card, single-stage** profile — and the report even labeled `High confidence (1.00): Profile data available for this configuration`. The pipeline bubble eats at most `(PP-1)/PP` of throughput (50% at PP=2), so that headroom is an upper bound, not "measured extrapolation of PP=2". Now with `PP>1` the latency section appends ⚠️, the confidence line adds "this profile describes a single-stage TP topology", `Why this pp` states the bubble is unmodeled, and beyond `## Pre-deployment Verification Recommendations` it advises measuring first and sizing replicas from that measurement — better to downgrade the conclusion explicitly than let an uncalibrated topology pass itself off as measured.

**Scale-down is the only operation that raises per-replica resource usage; it must be given headroom.** Look at it against scale-up: scale-up spreads KV by `replicas/(replicas+1)`, so scale-down raises it by `replicas/(replicas-1)` (2→1 doubles it). Measured with 2 replicas, GPU at 15% for 6 consecutive windows, and KV at 92% (dtype already the lowest-footprint int4), the old implementation gave `scale_replicas 2 → 1` (risk=low) while the same report said "KV 92%, manually evaluate scale-up" — following it pushes per-replica KV to ~184%, turning "about to OOM" into "OOM immediately"; meanwhile the same module's `_relieves_kv_pressure` already stated "scale-down raises per-GPU usage and cannot count as relief" — the two passages contradicted each other. Scale-down now requires both the latest window and the average to stay within the KV high watermark; otherwise `low_util_blocked_by_kv` is set and the report states "the cost saving is deferred, projected usage 184%, reduce max_num_seqs or move to a larger-memory pool first" — saving money can wait; OOM cannot be gambled on. The blocking condition is "the latest window or the average, whichever crosses first", and the projection must be based on the higher of the two: with the first 9 windows at 99% and the latest at 40% (average 93%), it is still blocked because the average crosses, whereas the old implementation projected 80% from 40% (below the 90% watermark), saying in one passage that KV pressure blocked scale-down while showing a seemingly safe number; projecting via `max(latest, avg)` to 186% is consistent with the blocking basis.

**The same low-utilization signal can also collide with a scale-up recommendation.** When replicas are 1, low utilization has no scale-down action, so `low_util_unactionable` is set with the hint "move to a smaller pool to save money"; but if this cycle's consecutive TTFT violations already queued `scale_replicas 1 → 2` (`max_num_seqs` already at its adjustable floor), the same screen shows two opposite recommendations: "add replicas" and "move to a smaller pool to save money". Measured with GPU at 15% throughout, TTFT 1500ms, and 1 replica, this is exactly what the CLI and decision_log's Unresolved Signals both printed — ops cannot execute both. Now the flag is not set when a replica-raising scale-up action exists among the candidates — the signal has not vanished; it is just already covered by a clear action this cycle, and adding a reverse recommendation only makes people doubt the whole report. Two related cases are also closed out: when a single replica cannot scale down, and when KV projection blocks it, the reason is already given by the dedicated copy, so the generic "low for N consecutive windows but not scaled down (possibly blocked by cooldown, the error-rate gate, or KV projection constraints): verify the reason" is no longer repeated — its guesses happen to exclude the real cause (replicas already 1), and repeating it merely points the reader down a wrong debugging path.

**Pool-change directions also collide: OOM wants more memory, cost signals want less.** Last round's suppression only checked "whether a scale-up action exists among the candidates", missing another kind of same-screen contradiction: with 1 replica, GPU at 10% throughout, and 12 OOMs, the main recommendation is `change_gpu_pool` (the reason clearly says larger-memory GPU pool), while the low-utilization hint on the same screen says "move to a smaller pool to save money" — both point to a pool change, in opposite directions. Now whenever the cycle has memory pressure (`total_oom > 0`, `kv_high_unactionable`, or `kv_dtype_quality_blocked`), the cost hint is rewritten to "do not switch to a smaller GPU pool for now; resolve the memory pressure first, then evaluate cost optimization": the signal is still disclosed, but no operation direction opposite to the main recommendation is given. **When both recommendations on one screen are "change pool", the directions must agree, or it is as good as no recommendation.**

**If the plan itself does not fit, say so too.** The previous items fixed "unhealthy metrics reported as healthy"; the reverse gap remains: metrics all fine, but the plan itself is out of bounds. After manually changing a plan's replicas to 3 (TP=4, pool capacity 8 GPUs, SLO budget 8 GPUs), the artifacts read `Replicas: 3` / `GPU Pool Capacity: 8 GPUs` on one side while outputting "current deployment is within acceptable range" — the two statements contradict each other, and the scale-up headroom and cost estimates are all built on a baseline that cannot be deployed. `decide_actions` now computes `replicas × TP × PP`, compares it against the smaller of `maximum_gpu_count` and `gpu_pool_capacity`, and on violation sets `plan_over_capacity` (with footprint, limit name, and limit value); both CLI and report must call out "fix the plan first, or expand the pool / raise the budget", and no longer claim acceptability. **"Metrics are healthy" proves this telemetry needs no config change; it cannot also prove the plan itself is valid.**

**Assertions like "no config change this cycle" go stale when multiple signals share a screen.** The previous item's alert copy hard-coded "no config change this cycle means this telemetry does not constitute grounds for a config change", yet the same cycle may well have an action: planned at 0.50 req/s with a measured peak of 21 req/s and TTFT violating for 6 consecutive windows, the terminal prints `Suggested action: scale_replicas 1 -> 2` on one line and "no config change this cycle" on the next — the reader cannot tell whether the action should be executed. The corresponding report sentence, "No configuration change is justified by this telemetry", likewise clashes with Recommended Actions. The copy now branches on `has_actions`: with actions, it becomes "this action is built on that stale baseline and does not constitute a re-selection"; without, it says "does not constitute grounds for a config change". **Any conclusion sentence of the form "did not do X this cycle" must be determined by whether X actually happened this cycle, not hard-coded into some signal's branch.**

**An average-based criterion must not average away "the present, which is climbing".** After closing the scale-down path, half of the same problem remained on the KV alert: the preventive "persistently high → switch to fp8" is judged on the whole-run average (correct for long-term occupancy), yet when 9 windows climb from 50% to 92% the average is only 70% — so neither the dtype is switched nor any flag set: the report prints `KV max=92%` on one screen and `No action needed / Current deployment is within acceptable parameters` in the next paragraph, and the CLI outright prints "no adjustment needed: current deployment is within acceptable range". This is the worst kind of error: the numbers are in the report, and the conclusion contradicts them. A new `kv_high_rising` is now added — when the latest window crosses, the average has not, and this cycle has no KV-lowering lever (reduce batch / scale up / switch dtype / change pool), no action is taken, but both report and CLI must state clearly "crossed the line, not yet sustained, no dtype switch this cycle, deployment not within acceptable range". The same round also revealed that the CLI's `_has_unresolved_non_error_signal` had missed the previously added `low_util_blocked_by_kv`, so with an elevated error rate the CLI still printed "latency metrics normal" and, with no actions, "no adjustment needed" — **the signal lists of the two output channels must be aligned item by item; every added flag must be registered in three places at once: the report, the CLI judgment, and the CLI copy.**

**"No adjustment needed" only means this telemetry needs no config change; it says nothing about whether the deployment was correctly sized.** Following the previous item further, one same-screen contradiction remained: the plan's replica count, capacity headroom, and latency estimates all come from the rates in `traffic.jsonl`. The three example scenarios' telemetry peaks are 21 / 5.5 / 8.5 req/s, while plan was sized at 0.50 / 0.18 / 0.25 req/s (42× / 30× / 34×) — the report's first paragraph already states this warning, yet the ending still outputs `No action needed. Current deployment is within acceptable parameters.`, and the terminal prints only "no adjustment needed: current deployment is within acceptable range". Saying "the load is 30× the plan" and "the deployment is within acceptable range" on the same screen makes readers believe the latter. `load_beyond_plan` now also enters the report's unresolved signals and the CLI's judgment and copy: the report switches to `Plan input is out of date (N× the planned peak)` in place of the health claim, and the CLI demands "re-run plan with traffic matching the measured rates before discussing whether the sizing is correct". The criterion can be unified into one sentence: **every flag that narrows the trusted scope of an artifact's conclusions must be registered in all three places — the report, the CLI judgment, and the CLI copy** — or the two channels will produce mutually refuting conclusions.

**The error rate has an "average smooths the present" variant too.** Fixing the KV case only fixed KV; the error rate kept the same hole: the health criterion looks at the whole-run average (a single jitter should not hang an alarm indefinitely), yet when only the latest of 20 windows fails at 60% and the rest are 0, the average is 3% — below the 5% threshold — so no action is produced (correct) and no flag set (wrong): the terminal prints "no adjustment needed: current deployment is within acceptable range", the report's `error rate: 0.0300` shows no anomaly, and requests are failing in droves at that very moment. A new `error_rate_rising` (latest window crosses, average does not) now discloses without acting — elevated error rates mostly stem from the application layer / upstream, and blindly changing deployment config worsens the incident — but both report and CLI must state "clean historical windows averaged away an in-progress failure; the deployment is not within acceptable range". **For every metric whose health criterion is an average, separately check the gap "latest window crosses, average does not" — it is exactly the window where the failure just started.** There is also a floating-point edge here: the average criterion uses `isclose` to treat "equal to the threshold" as not over (3 windows of 0.05 average to `0.05000000000000001`), while the old `error_rate_rising` condition used a strict `avg <= 0.05` — the mean of `[0.05000000000000001, 0.0, 0.1]` falls exactly inside the tolerance band, both sides fail, and a 10% failure rate in the latest window is silently deemed "acceptable". Both criteria and `windows_above` now share one predicate, `_above_error_threshold`: when one side widens the tolerance, the other must follow, or the tolerance band becomes the new gap. The same gap is subtler on the KV threshold: an input like `0.9000000000000002` — "the average off by one or two ulps" — makes the strict `>` fire `change_kv_cache_dtype` at the 90% boundary, while the reason prints "KV cache utilization high (90%)" (self-contradictory); and 3.11's naive summation vs. 3.12's compensated summation can give different actions for the same telemetry. KV critical/high/scale-down headroom/unactionable/rising and `_tp_halving_overflows_memory`'s 50% criterion now uniformly go through `_above_ratio_threshold`: floating-point error at the threshold counts as equal. **Everywhere a ratio is compared against a threshold, ask: what happens at equality; when the same threshold appears in several places, they must share one predicate function.** Displaying ratios that are crossing the line equally must not use `:.0%`'s coarse rounding: a latest error rate of 5.04% gets compressed to "5%, above the 5% threshold" — the reader sees a number identical to the threshold while the text claims a violation; a 4.96% mean also displays as 5.0%. Keep up to two decimals as needed and strip trailing zeros (60% and 5% stay concise), so "crossed" and "not crossed" remain distinguishable in text. Action reasons must obey the same rule: KV critical 95.04% once printed `critical (95%)`, and the TP-halving block printed `utilization 50%` at an observed KV of 50.04% — the judgment says "over" while the number in the reason equals the threshold; `decision_engine._format_percent` and the report layer follow the same rule. **When fixing display precision, search both the CLI summary and the report**: after the report layer was fixed, the CLI still had several `:.0%` sites (error-rate mean, error-rate rise, KV high/rising, scale-down suppressed by KV, capacity headroom collapse), and the same "5% exceeds the 5% threshold" would recur verbatim in the terminal; the CLI now reuses the report layer's `format_percent`. The plan report suffered the same way: the user-declared `minimum_capacity_headroom: 0.125` was printed as 12% in both the summary and `Required minimum`, and PP=8's 87.5% pipeline efficiency loss as 88%; a precision fix must sweep every reporter, not just the reconcile report. The reconcile report itself also had several leftovers (GPU/KV raw metrics, `Elevated error rate`'s 5.04%→5.0%, KV no-relief/rising, scale-down suppressed by KV, capacity headroom collapse); one precision fix must zero out every format string in turn, not just the segment that got reported. Planner rationales must be swept too: the unchosen larger-TP plan's `25.04% vs 24.6%` was flattened by `:.0%` into `25% vs 25%`, and prefix coverage 29.96% / reuse 19.96% printed as `30%` / `20%` (next to "must be >30%"). `format_percent` has been extracted to `autopilot.formatting` for the report layer, planner, and CLI to share, avoiding further sites rounding independently.

**OOM is an instantaneous event; a whole-run cumulative count must not be treated as "happening now".** With 20 windows of telemetry where only window 4 has `oom_count=2` and the other 16 are all clean (GPU 50%, KV 40%, latency normal), the old implementation judged on whole-run `total_oom` and still output `change_gpu_pool h800-sxm -> (target pool requires manual selection)` marked "requires restart", while decision_log wrote only "OOM events: 2" without saying which window — ops cannot judge whether to execute a restart-requiring migration. Now only OOMs within the last `RECENT_OOM_WINDOWS` (5) windows count as action grounds (the action reason also states "N events in the last 5 windows"); earlier OOMs become an `oom_historical` disclosure: no config change, but both report and CLI must state "the most recent was 16 windows ago, no OOM in the last 5 windows", and must not claim "acceptable". **For every rule of the form "cumulative count > 0 → act", ask: does this event have a time validity; if so, "happening now" must be distinguished from "happened historically".**

**"How many windows ago" must be computed from window indices, not from "the last N rows".** Telemetry allows missing windows (collection interruption, export dropped lines), and the "consecutive violation" check already judges adjacency by window index, but OOM recency was once counted in row counts, so gaps broke it at both ends: an OOM at 14:10 followed by 45 missing windows and two clean windows at 18:00/18:05 — the old implementation took "the last 5 rows" as "the last 5 windows", output `change_gpu_pool h800-sxm -> (target pool requires manual selection)` (risk=high, restart required) and wrote "2 events in the last 5 windows" — when in fact those 2 OOMs were 47 windows (~4 hours) back and the last two windows were completely clean; conversely, with the OOM at the start of the data and 20 windows of gap before 5 clean rows, "the most recent was 5 windows ago" would make readers think only 25 minutes passed. Both sites now compute by `window_index` difference, and `recent_window_count` claims only the count of **temporally contiguous** observed windows (`_trailing_window_span`); records before the gap no longer count toward "recent window" coverage. The same basis must govern both disclosures: both "OOM within the last N windows" and the historical OOM's "no OOM in the last N windows" — the latter once took `min(5, windows_since_last_oom)`, which in the 14:00/14:05/14:10(OOM=2)/18:00/18:05 example above wrote "no OOM in the last 5 windows", describing 3 never-collected windows as verified clean; both now use `covered_windows`. **Everywhere a conclusion is drawn from "the last N samples", first confirm the samples are temporally adjacent — row count is not window count.**

**When the decision side classifies an event as historical, the output side must use the same recency basis.** OOM is already split into "recent" by `RECENT_OOM_WINDOWS` and `oom_historical`, but the report's and CLI's low-utilization hints still used cumulative `total_oom > 0` to judge "memory pressure this cycle (OOM or KV near cap)": with 2 OOMs in window 3 of 20, the last 5 windows clean, and GPU at 10% throughout with 1 replica, the same report wrote "no OOM in the last 5 windows, no config change based on this" on one side and "memory pressure this cycle" on the other, describing a recovered event as ongoing. The output layer now shares `has_active_memory_pressure` (KV high with limits, latest window crossing, or recent OOM; historical OOM does not count), so report and CLI no longer each maintain a condition. Latest-window KV crossing (`kv_high_rising`) also counts as memory pressure: otherwise the report first suggests "move to a larger-memory pool if necessary" while the low-utilization branch suggests "move to a smaller, cheaper pool" — two opposite directions on one screen. **For any judgment of the form "aggregate field → does it currently hold", first confirm whether the decision side has already classified it by recency; if so, the classification must be reused, not fallen back to the cumulative value.**

**The per-batch token budget and the sequence count are cross-field constraints; per-field validity does not mean the engine will accept the config.** A plan with `max_num_batched_tokens=32` + `max_num_seqs=64` could previously be silently read (each field within its own range), reconcile would still say "current deployment is within acceptable range", and decision_log would not even print `max_num_batched_tokens` — ops has no clue the plan cannot start. On the real engine side this is a hard constraint: a single forward's token budget cannot hold a full batch of sequences, and vLLM/SGLang reject it at startup. `DeploymentPlan` now has a `model_validator` reporting at load time "max_num_batched_tokens (32) is less than max_num_seqs (64)…", while the boundary (the two being equal) still passes.

**"Why this action should be done" and "what this action is" are two halves of one disclosure; missing either half means nothing was disclosed.** The cooldown-suppression path early on wrote only `action/field/from/to` into `analysis_summary.cooldown_blocked_action`, and the `reason` evaporated along with the discarded action: TTFT/ITL/low-load signals have `pending_*` backstops, OOM does not — the body is left with "A signal triggered a change… Suppressed suggestion: `change_gpu_pool`", the summary with one line `OOM events: 12`, with no connection between them. OOM is the highest-priority signal in the whole pipeline (whether to immediately change pools manually hinges on it), yet it became the only signal whose severity cannot be judged after suppression. `cooldown_blocked_action` now carries `reason`; the CLI writes "(trigger reason: …)" and `decision_log.md` writes `Trigger: …`. One reverse defect was also fixed along the way: after confirming the suppressed action is exactly `scale_replicas`, the low-load tier directly writes "within cooldown, not scaled down" instead of falling back to "possibly blocked by cooldown, the error-rate gate, or KV projection constraints" — the cause is already stated in the previous sentence, and falling back to a guess list turns a known answer into an open investigation item, sending ops into pointless manual checks. The same ruler now covers TTFT/ITL: on cooldown suppression the summary writes "the change that should have run was suppressed within the last action's cooldown (suppressed suggestion: `scale_replicas`, replicas 1 -> 2)", and `decision_log.md` writes `held by the post-action cooldown … is the suppressed suggestion above`; only without a cooldown does it fall back to "no executable action was produced this cycle, please check the decision_log". The name "error-rate gate" was deleted along the way: `SafeguardEngine.is_allowed` has only cooldown and "one action per cycle" as rules; an elevated error rate only attaches a notice and never blocks actions — naming a mechanism that does not exist in the code sends ops to verify something they cannot find.

**"Doing one thing this cycle" does not mean "seeing one thing this cycle": the executed action carries away the unaddressed signals.** The decision priority outputs one action per cycle, but the TTFT/ITL streak counts are written only in the **candidate** action's `reason`, and `pending_*` is set only when there is no action. So after OOM pushes `max_num_seqs` to its floor, the cycle's only action is switching the KV dtype (or changing pool); for the input with 6 windows of TTFT 1600ms (threshold 800ms), ITL 80ms (threshold 45ms), KV 97%, and 12 OOMs, the CLI prints one line `change_kv_cache_dtype` and decision_log's Unresolved Signals is empty — not a word of the latency breach remains, and readers take "switch dtype" as the fix for the latency problem. Now, whenever the final action was not chosen for the latency violation, the confirmed latency violations go into `unaddressed_ttft_violations` / `unaddressed_itl_violations`, disclosed in sync by CLI and decision_log. The disclosure has two tiers by the action's actual effect, because "not addressed" and "tier not chosen for it" are two different faults: dtype switch / pool change / structural change / scale-down are written as "targeted at memory pressure / cost, does not address this latency violation; a separate capacity action is still needed after execution"; batch reduction and adding replicas, though they incidentally reduce queuing, had their tier computed against another signal (KV 97% decided 64 → 48, unrelated to 1600ms → 800ms) and are written as "not the tier chosen for this SLO; re-measure after execution". **The judgment basis is "who was this action chosen for", not "can it incidentally help" — the latter would judge a 2× SLO breach as handled, while a 25% batch reduction clearly does not constitute mitigation.** When the action itself was chosen for latency, the sentence is not added (the reason already states the streak), but the exemption must land on a **single metric**: TTFT and ITL are mutually exclusive in the elif chain, so with "TTFT 1600ms + ITL 80ms both breaching for 6 consecutive windows" the action was chosen only for TTFT, and a blanket exemption would make the 1.8× ITL breach vanish too. What is disclosed is "confirmed risks not addressed", not "candidates not chosen this cycle" — the former must always appear; the latter only when the reader would be misled otherwise.

**"Each field individually valid" only proves the input has no type errors; it does not prove the real engine can load this config.**

**Prose in docs drifts too; the "example + one summary sentence" structure must be derivable line by line from the example.** The cooldown implementation is "block when fewer than 3 windows since the last action, allow at exactly 3 full windows (15 minutes)", and the regression case `test_cooldown_boundary_exactly_three_windows` long since pinned the boundary; but the summary sentence under the anti-oscillation example in `docs/closed-loop-control.md` (window 6 action → windows 7-8 cooldown → window 9 allowed) still read "blocks the following 3 windows", equivalent to 4 windows (20 minutes) — within the same passage the example says window 9 may act while the prose says it must still wait, and ops scheduling by the prose would wait one window for nothing. Code and tests all green cannot catch this kind of contradiction: they constrain the implementation, not the narrative. The summary now matches the example's basis, and a new `test_doc_cooldown_example_matches_safeguards` drives `SafeguardEngine` directly from the doc's example text (windows the example marks "cooldown" must be blocked, windows marked "3 full windows" must be allowed) — if the prose drifts again, the test fails. **For any "example + summary sentence" structure in docs, the summary must be derivable line by line from the example, or it is an unverified second implementation.**

---

## 11. Are AI Coding Tools Used Effectively and Their Outputs Verified

**Usage**: Claude Code (Opus 4), interactive CLI development.

**Key suggestion adopted**: the multi-level fallback strategy of Profile Lookup — AI proposed the four-level fallback + decreasing confidence, forming a complete information chain.

**Suggestion rejected**: prefix cache's single-threshold check — AI initially checked only `prefix_reuse_rate > 0.3`, which would wrongly enable it in scenario 2 (9% coverage + 50% reuse). Corrected to the coverage × reuse double check.

**Verification strategy**:
- 1264 unit tests + end-to-end tests, coverage 99% (only the CLI `__main__` entry guard uncovered)
- Adversarial tests (empty data, extreme inputs)
- Fixed-seed property tests (`tests/test_invariants.py`): 40 random config mutations / 40 telemetry sets, uniformly verifying "feasible plans really satisfy SLO/memory/GPU limits", "actions never idle, scale-ups never exceed pool capacity or budget", "no repeated actions within cooldown", "health claims never share a screen with risk signals" — case-by-case tests cover only the scenarios imagined when writing them; property assertions catch later changes
- Manual review of the decision report's reasoning self-consistency

---

## 12. Are Facts, Estimates, Assumptions, and Risks Clearly Distinguished

The decision report (`decision_report.md`) separates the four categories structurally:

| Section | Nature | Content |
|------|------|------|
| Resource Constraints | Fact | Model/cluster/SLO parameters taken directly from input files |
| Workload Summary | Fact | Statistics computed from traffic.jsonl |
| Memory Estimation | Estimate | Formula-based, with the method stated |
| Estimated Latency | Estimate | Profile-based prediction, with SLO comparison |
| Confidence Assessment | Confidence | Data source quality stated explicitly |
| Unverified Assumptions | Assumption | Unverified premises listed explicitly |
| Pre-deployment Verification | Risk mitigation | A verification method for each assumption |

**Concrete assumptions list** (declared in the report):
- Activation memory is negligible relative to weights and KV cache
- CUDA Graph memory is included in the runtime overhead estimate
- Communication penalty factors come from historical profiles, not measured on the current deployment
- Per-token serving time is assumed at 20ms (decode) + 0.5ms (prefill), not measured on the current GPUs; this assumption also determines concurrency and the `max_num_seqs` derived from it (concurrency × 1.5) — with higher real latency both are underestimates, and the report declares it both beside the concurrency number and in the assumptions list

**Risk mitigation recommendations** (given explicitly in the report):
1. Run a load test with representative traffic to verify TTFT/ITL
2. Monitor GPU memory at peak load to confirm headroom
3. Verify KV cache utilization stays <90% at peak concurrency
4. Run a quality evaluation to confirm FP8 meets the retention threshold
5. Validate prefix cache hit rate with production traffic


