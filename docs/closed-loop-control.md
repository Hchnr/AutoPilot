# Closed-Loop Control Strategy

## Overview

The reconciler monitors runtime telemetry and decides whether the current deployment needs adjustment. The design philosophy is **conservative-first** — the cost of unnecessary changes (service restarts, transient degradation) is higher than the cost of waiting one more observation window.

## Telemetry Input

Each telemetry record represents a 5-minute observation window:

```json
{
  "timestamp": "2026-06-20T10:05:00Z",
  "request_rate": 15.0,
  "queue_depth": 12,
  "p95_ttft_ms": 750,
  "p95_itl_ms": 38,
  "gpu_utilization": 0.78,
  "kv_cache_utilization": 0.80,
  "oom_count": 0,
  "error_rate": 0.001
}
```

## Decision Logic

### Signal Detection

| Signal | Threshold | Consecutive windows required |
|------|------|---------------|
| TTFT SLO violation | p95_ttft > SLO threshold (default 800ms) | 3 |
| ITL SLO violation | p95_itl > SLO threshold (default 45ms) | 3 |
| KV cache critical | Latest window > 95% | 1 (immediate) |
| KV cache high | Average > 90% (when the latest window crosses the line but the average has not, only `kv_high_rising` is set, see note below) | 1 |
| GPU underutilized | Consecutive < 25% | 5 |
| OOM events | count > 0 | 1 (immediate) |
| Elevated error rate | Average > 5% | 1 (immediate, flag only — no automatic config change) |

> TTFT/ITL thresholds are read from `slo.yaml` first (explicitly via `reconcile --slo`, or reused from the `slo_snapshot` in `deployment_plan.yaml`, which shares the plan phase's source of truth); only when both are missing do they fall back to the built-in defaults 800/45. These defaults have a single definition: `DEFAULT_P95_TTFT_MS` / `DEFAULT_P95_ITL_MS` in `models/slo.py` — the `SloConstraints` field defaults, the reconcile fallback, and the CLI/report copy all reference the same constants. Previously there were two sets (`SloConstraints` defaulting to 1000/50, fallback defaulting to 800/45): a config containing only `objective` + `constraints: {}` would silently get 1000/50, while "no SLO at all" got 800/45.
>
> **Threshold provenance must be transparent.** The CLI and `decision_log.md` always print the actually applied thresholds and their source, e.g., `SLO thresholds applied: p95 TTFT ≤ 800ms, p95 ITL ≤ 45ms (source: plan snapshot (deployment_plan.yaml))`. A verdict statement ("TTFT SLO violated for 3 consecutive windows") cannot be audited without its threshold: the same telemetry yields opposite conclusions under a snapshot of 800ms and an explicit `--slo` of 2000ms. When falling back to built-in defaults, an additional warning "built-in default thresholds in use" is emitted, because the verdict is then based on assumed 800/45ms — if the real deployment SLO is looser (e.g., 2000ms), healthy windows would be misjudged as violations and wrong scale-up recommendations produced, requiring manual review before execution. `analysis_summary.slo_source` takes the values `explicit`/`snapshot`/`default`, and `analysis_summary.slo_thresholds` records the applied numbers.
>
> **An explicit `--slo` overrides only the fields it contains.** The merge order is per-field: fields present in the `--slo` file win, remaining fields inherit from `slo_snapshot`, and built-in defaults apply only when there is no snapshot. The old implementation replaced wholesale — a file containing only `p95_ttft_ms` would silently push ITL back to the built-in default of 45ms even though the snapshot said 30ms; measured, a real 40ms ITL violation was thereby judged "within acceptable range" and the scale-up recommendation vanished. Inherited thresholds are recorded field by field in `analysis_summary.slo_threshold_sources` (`explicit`/`snapshot`/`snapshot_assumed`/`default`); terminal and `decision_log.md` list them separately (`Thresholds not set by --slo: ...`), with an alert raised when they come from built-in defaults. The alert level considers only the actually listed inherited TTFT/ITL entries (same criterion as the CLI): when the plan's `slo.yaml` omits non-latency constraints like `maximum_gpu_count`, their `snapshot_assumed` status must not escalate already-declared thresholds inherited from the snapshot into "built-in defaults, never declared".
>
> **Thresholds in the snapshot may also be defaults "declared by no one".** The `plan` phase already warns "slo.yaml does not declare P95 ITL", but if only 45ms is written into `slo_snapshot`, reconcile can only report "source: plan snapshot", which reads like a user-declared target — nobody would dare act on the ITL violation or scale-up recommendation decided from it. Therefore `plan` additionally writes `slo_assumed_constraints` into `deployment_plan.yaml` (listing only undeclared field names, without affecting existing artifacts), and reconcile marks the per-field source as `snapshot_assumed` accordingly: the terminal prints `⚠️ p95 ITL = 45ms in the plan snapshot (a built-in default carried by the snapshot, never declared in slo.yaml) … complete slo.yaml and re-run`, and `decision_log.md` prints `Thresholds assumed, never declared`. Legacy artifacts lack this key and are always treated as `snapshot`, with no false alarm.

> **The `plan` phase likewise distinguishes "declared values" from "default values".** Every `SloConstraints` field has a default, so when `slo.yaml` omits TTFT the planner still filters candidates at 800ms while the report writes `SLO: P95 TTFT ≤ 800ms`, indistinguishable from a user-written value. Now `plan` uses `model_fields_set` to determine which constraints were actually written in the file; the rest are surfaced in the terminal as `⚠️ slo.yaml does not declare ... (candidates filtered by these built-in defaults)` and in `decision_report.md`'s Resource Constraints as `Assumed from built-in defaults`, with both consequences stated in `## Unverified Assumptions`: a looser real SLO → over-provisioning and extra GPUs; a stricter one → the recommended plan itself fails the bar while the report itemizes it as "satisfied".

> **Criticality looks at the current window; "high" looks at the long-term average.** KV criticality exists to "prevent OOM", so it should judge the current occupancy: when KV climbs from 55% to 98%, the whole-run average is only 64%, so comparing the average to 95% yields "no adjustment needed: current deployment is within acceptable range" — while the same report prints `KV cache utilization: avg=64%, max=98%` on the same screen. The next window could OOM, and the reader would conclude the system missed it. Therefore the criticality criterion uses the KV utilization of the **latest window**, with the reason citing `98% in the latest window`; it does not use `max` either, otherwise a chance spike to 96% hours ago would trigger a permanent alarm. "KV high" (average > 90%) is preventive optimization (switching to fp8) that addresses long-term occupancy rather than transient spikes, so it is still judged by the average.

> **"Consecutive windows" counts windows, not rows.** Each telemetry row represents one observation window (default 5 minutes; configurable via `--window-seconds`):
>
> - Multiple rows within the same window (export retries / duplicate collection) keep only the **latest** row; the merged count is written to `analysis_summary.duplicate_windows_merged` and explicitly surfaced in the CLI and `decision_log.md`. Otherwise a single observation could fill "3 consecutive windows", bypassing anti-oscillation confirmation.
> - Only window indices that are **adjacent** (step 1) count toward the consecutive streak. Missing windows in between (collection gaps, dropped rows) break the streak, preventing records hours apart from being stitched into "sustained violation for 15 minutes".
> - **OOM recency is likewise computed from window indices, not row counts.** "Whether an OOM occurred within the last `RECENT_OOM_WINDOWS` (5) windows" uses window-index differences, and `oom_historical.windows_since_last_oom` is also a window difference; the N in "no OOM in the last N windows" counts only **temporally contiguous** observed windows (`_trailing_window_span`). Computing it over "the last N rows" erases gaps: after one OOM followed by 45 missing windows and then two clean rows, the old implementation still reported "2 events in the last 5 windows" and suggested a pool change requiring a restart, when that OOM was actually 47 windows (~4 hours) back.
> - When a signal has appeared but the consecutive-window count has not reached its confirmation threshold, the output layer flags it as "pending confirmation" (`pending_ttft_violations` / `pending_itl_violations` / `pending_low_util_windows`) — no action, and no claim that the deployment is healthy.
> - **Rounds that reach the confirmation threshold but are suppressed** (cooldown is the only suppression source: `SafeguardEngine.is_allowed` has only cooldown and "one action per cycle" as rules; an elevated error rate only attaches a notice and never blocks actions) are written to the same keys: the streak count exists only inside the discarded `action.reason`, so without supplemental disclosure the reader cannot see how long the violation has persisted. The report says "the N-window confirmation threshold was reached, but no action was executed this cycle", not "no adjustment needed".
> - **A suppressed `action.reason` must be carried over in full, not just as a field name and numbers.** `pending_ttft_violations` / `pending_itl_violations` / `pending_low_util_windows` only backstop those three signals: when an OOM mitigation action (reduce concurrency → switch KV dtype → change pool) is suppressed by cooldown, the summary retains only one line `OOM events: N` and the body only "a signal triggered a change", leaving the reader unable to tell whether OOM (which warrants immediate manual pool change) or an ordinary scale-down was suppressed. Therefore `analysis_summary.cooldown_blocked_action` now carries `reason`: the CLI writes "(trigger reason: ...)" and `decision_log.md` writes `Trigger: ...`; for the low-utilization tier, once it confirms the suppressed action is exactly `scale_replicas`, it states directly "scale-down withheld by cooldown", no longer falling back to the guess list "possibly blocked by cooldown, the error-rate gate, or KV projection constraints".
> - **A known suppression reason must not be rendered as a guess list.** The TTFT/ITL threshold tier previously still wrote "but no action was executed this cycle (possibly suppressed by cooldown or the error-rate gate): verify the reason before deciding on manual intervention" — the line above on the same screen already said "suppressed suggestion: `scale_replicas`, replicas 1 -> 2 (trigger reason: TTFT SLO violated for 4 consecutive windows)", yet the next line demoted it back to an open question and named an "error-rate gate" that does not exist in the code. Now, on cooldown suppression, it states "the change that should have run was suppressed by the post-action cooldown (suppressed suggestion: ...): it will be re-evaluated automatically after the cooldown ends, usually requiring no manual intervention", and `decision_log.md` writes `held by the post-action cooldown ... is the suppressed suggestion above`; only when there truly is no cooldown does it fall back to "no executable action was produced this cycle, please check the decision_log".
> - **Trends require at least 3 windows.** Trends compare the means of a before and after segment: 1 window cannot be split into segments, and with 2 windows each segment has a single point, so any jitter reads as a trend. Therefore with fewer than 3 windows, `trend` in `analysis_summary` is `unknown` (not `stable`), and `decision_log.md` writes `trend=unknown` with the note "a trend needs at least 3 windows". Writing "no data" as `stable` would lead readers to believe the backlog has stabilized.

### Action Mapping

```
TTFT violation  → reduce max_num_seqs if the queue is stable and concurrency can drop; otherwise scale up
                  (a persistently growing queue indicates the rise comes from the arrival rate; scaling up relieves backlog better)
ITL violation   → scale up when GPU util > 0.9 within violating windows or concurrency cannot drop (max_num_seqs ≤ 32);
                  otherwise reduce max_num_seqs
                  (reducing concurrency is useless when compute is saturated; only scaling up helps at the concurrency floor)
KV critical     → aggressively reduce max_num_seqs (× 0.75)
KV high         → switch to FP8 KV cache (only when the effective dtype's per-element footprint exceeds fp8's;
                  auto is already equivalent under fp8 weights, int8 and fp8 are both 1B, int4 is smaller — none of these switch)
GPU low         → scale down toward the configured floor (default 1 replica) if KV has headroom
OOM             → aggressively reduce max_num_seqs (× 0.6, floor aligned with the planner: MIN_MAX_NUM_SEQS=16)
Concurrency already at floor (OOM/KV critical can no longer reduce max_num_seqs) → no silent no-op; escalate in order:
                  switch to FP8 KV if the effective dtype's footprint exceeds fp8's (medium risk);
                  if already fp8, recommend a larger-memory GPU pool (high risk, manual confirmation)
Scale-up at limit → when maximum_gpu_count / pool capacity is reached, escalate to a high-risk recommendation (manual confirmation):
                  TP > 1, even, and memory fits after halving → suggest change_tp;
                  halving would roughly double per-GPU memory beyond physical capacity → suggest change_gpu_pool (larger-memory pool) instead;
                  TP = 1 or odd → suggest change_gpu_pool
```

> **The ITL branch's GPU criterion looks only at "the windows violating ITL".** Using the whole-run `max(gpu_util)` permanently treats a long-ago spike (a warm-up burst before scale-up, a historical benchmark) as "compute is saturated right now", so the "reduce batch" branch becomes unreachable: measured, with only the 1st of 8 windows at GPU 95% and the rest — including the last 3 violating windows — at 45%, the whole-run-max criterion yields `scale_replicas` (replicas 1→2, doubling cost), when the real cause is an oversized single-replica batch — after switching to the violating-window criterion, `max_num_seqs` is correctly reduced 64→32. The KV criticality criterion likewise takes only the most recent window, for the same reason: conclusions must hold for the **current** state.

> **"Halve TP" must first pass the memory gate.** Both weights and KV are split by 1/tp, so halving TP roughly doubles per-GPU usage: at 80% already occupied (`estimated_memory_headroom=0.2`), after halving it is ~160% and OOM is guaranteed — and OOM is precisely the class of symptom that triggered the scale-up, so such a recommendation amplifies the problem in place. Therefore the judgment estimates current usage with `1 - memory_headroom`; above 50% it no longer suggests `change_tp` and instead suggests a larger-memory pool, stating the current usage percentage in the reason.
>
> The two criteria take the **more conservative** one: the plan snapshot's `estimated_memory_headroom` is an estimate made **at planning time**, and the traffic wave that triggered the scale-up was never part of that estimate. So the observed average KV utilization must pass through the same ruler — whenever `avg_kv × 2 > 100%` (i.e., the observation exceeds 50%), the verdict is "does not fit" and the reason is rewritten to `observed KV cache utilization 92%`. Otherwise the output contradicts itself: the same report warns "KV utilization persistently high (average 92%)" while suggesting TP 4→2, doubling per-GPU KV demand. Legacy artifacts missing `estimated_peak_memory_per_gpu_gb` / `estimated_memory_headroom` (default 0) cannot be judged from the snapshot, so the original suggestion is kept under "unknown means do not block" (the observation-based criterion still applies).

> **The scale-up ceiling has two bases; take the smaller.** `maximum_gpu_count` is the **budget** set by the SLO, while `gpu_pool_capacity` in `deployment_plan.yaml` (the pool's available GPUs at plan time) is the cluster's **physical** ceiling; the reason states which one was hit (`scaled to GPU budget (8/8 GPUs used)` or `scaled to pool capacity (8/8 GPUs used)`). Looking only at the budget yields configurations the pool cannot supply: with an 8-GPU pool and a budget of 16, 2 replicas × TP4 already fill the pool, yet a scale-up to 3 replicas = 12 GPUs is still suggested. Legacy plan files without this field load normally (as `None`), degrading to budget-only checks.
>
> "At the limit" and "over the limit" must be stated separately. When the budget is lowered, or the actual deployment diverges from the plan, current usage can exceed the ceiling (an 8-GPU deployment vs. `maximum_gpu_count=4`); writing `scaled to GPU budget (8/4 GPUs used)` is self-contradictory: readers parse it as "8 of 8 used" and miss that this is a compliance problem requiring immediate action, and `scaled to ...` also implies the scale-up already happened. Therefore over the limit it is rewritten to `the deployment already uses 8 GPUs, above the GPU budget of 4`. In the same situation, if halving TP would OOM and the suggestion switches to a pool change, one more sentence is added: "a pool change does not change the GPU count; the budget itself must be raised" — after the change it is still 8 GPUs, still outside the 4-GPU budget, otherwise readers would believe the pool change also resolved the budget overrun.

> **"The average has not crossed the line" does not mean KV is fine.** The preventive "persistently high → switch to fp8" must look at the whole-run average (it answers a question about long-term occupancy, not the current moment), but that very averaging smooths away the window currently climbing: with KV going 50%→92% over 9 windows the average is only 70%, so neither the dtype is switched nor any flag is set — the report prints `KV max=92%` on one line and `No action needed / within acceptable parameters` on another, and the CLI outright says "current deployment is within acceptable range". Therefore, when the latest window crosses the line, the average has not, and this cycle has no KV-lowering lever (reduce batch / scale up / switch dtype / change pool), `kv_high_rising` is set and `latest_kv` / `avg_kv` / `windows_above_high` are recorded: **no action**, but both the report and the CLI must say "crossed the line, not yet sustained, no dtype switch this cycle, the deployment is not within acceptable range". When the average itself has crossed, the `kv_high_unactionable` path applies; the two are mutually exclusive and must not both appear in one report.

> If the OOM/KV-critical branches produce nothing when concurrency is already at the floor, the report would misreport "an OOM is happening right now" as "the deployment is healthy", so these two safety-critical branches must yield executable mitigation recommendations (lower-KV precision or a pool change).
>
> **Observed traffic must first be reconciled against the planned rate.** The capacity, latency, and replica count in the plan are all computed from the rates analyzed from `traffic.jsonl`, which are recorded as `planned_avg_rps` / `planned_peak_rps`. When telemetry's peak request rate exceeds the planned peak by 2× (`LOAD_BEYOND_PLAN_FACTOR`), the `Telemetry Analysis Summary` must explicitly warn: state how many times the observed rate exceeds the planned one, that capacity and latency both derive from that planned rate, and that the violations below therefore mean **the plan's input is stale** — re-run `plan` with a trace of real traffic rather than continuing to add replicas on the current plan. Example scenario 1 is exactly this case: planned peak 0.5 RPS vs. measured 21 RPS (42×); outputting only "scale to 2 replicas" makes readers believe that is the plan's capacity ceiling, when it is off by an order of magnitude. Legacy plans without these two fields (`None`) skip the comparison and invent no conclusion.
>
> **This warning must also override the conclusion sentence.** Putting it only in the `Telemetry Analysis Summary` is not enough: the conclusion paragraphs of the three example artifacts originally still read `No action needed. Current deployment is within acceptable parameters.`, and the CLI printed only "no adjustment needed: current deployment is within acceptable range". The plan's replica count, capacity headroom, and latency estimates all derive from that planned rate; at a 30× gap, "acceptable" describes a different (much smaller) load, and neither channel may say so. Now, with no actions, the report outputs `Plan input is out of date (N× the planned peak)` in place of the health statement, and the CLI prompts "observed load far exceeds planning assumptions" and requires re-running `plan` with traffic matching the measured rate; `load_beyond_plan` also joins the premises behind "latency/SLO healthy" — only when it does not hold may that sentence be uttered.
>
> **Missing optional fields must degrade, not crash.** `planned_avg_rps` / `planned_peak_rps` are `float | None` in the schema; hand-written or trimmed plans may keep only the peak. When formatting that line, test with `is not None` rather than `beyond.get('planned_avg_rps', 0)` — when the key exists with value `None`, `.get`'s default does not apply, and `f"{None:.2f}"` raises `TypeError: unsupported format string passed to NoneType.__format__`, ending the whole reconcile with a bare traceback and not a single artifact written. With the mean missing, reporting only the peak suffices; the same key in the report's opening `Telemetry Analysis Summary` already handles None, and both sites must stay consistent.
>
> **An elevated error rate does not automatically change configuration.** When latency/SLO metrics are healthy but the average error rate exceeds 5%, no automatic action is produced — high error rates usually stem from application-layer or upstream failures, and blindly scaling up or reducing concurrency may worsen the incident. The output layer does explicitly note "error rate elevated, please investigate manually", and **never** claims "current deployment is within acceptable range", avoiding misreporting "37% of requests failing" as healthy.
>
> **The four kinds of "no action" notices are independent and must all be output.** Cooldown suppression, elevated error rate, KV high with no automatic relief, and GPU underutilized with no scale-down can all hold simultaneously (e.g., a 37% error rate and KV at 92%); the CLI and `decision_log.md` print each one rather than only the highest-priority item. They were previously chained with `elif`, so an elevated error rate swallowed the entire capacity risk of "KV high but no automatic lever" — operators saw only "investigate the error rate" and missed the imminent OOM signal. "No adjustment needed" is output only when none of the four holds.
>
> **These notices must not be masked by same-cycle actions either.** Producing an action means "there was something that could be done this cycle", not that other anomalies have vanished: 3 consecutive windows of TTFT violation yield a reduce-concurrency suggestion, while 37% request failures in the same telemetry have nothing to do with that tuning. `decision_log.md` therefore outputs a separate `## Unresolved Signals` section alongside actions, and the CLI appends a notice after the action line stating "this action targets only latency/SLO signals and does not resolve request failures". The error-rate flag previously carried an `not actions` precondition, so whenever an action was produced in the same cycle, a 37% failure rate survived only as a raw number in the summary.
>
> **Conversely, with no actions, "latency metrics are healthy" is itself a premise judgment.** The error-rate notice once unconditionally wrote "latency metrics are healthy, but the error rate is elevated", yet the same telemetry could plausibly have both 37% failures and only 2 windows of TTFT violation (below the 3-window confirmation threshold, hence no action), so the terminal would print "latency metrics are healthy" and then "TTFT SLO violated for 2 consecutive windows" — self-contradictory on one screen. Now the phrase is kept only when none of the following hold: cooldown suppression, sub-threshold TTFT/ITL/low-utilization violations, and KV/low-utilization risks with no automatic lever; otherwise it is reworded to "latency/capacity signals are also not fully resolved".
>
> **"No automated relief" may only be concluded after the candidate list is formed.** This flag was originally set unconditionally when generating KV-high candidates (the condition being "the effective KV dtype already has the lowest footprint"), but reducing the batch, scaling up, and switching to a larger-memory pool are also relief levers: with KV at 96% and fp8 weights (auto≡fp8), the report would suggest `max_num_seqs 128 → 96` (explicitly lowering KV usage) while claiming `no automated relief available` in `## Unresolved Signals` and recommending manual scale-up — self-contradictory on one screen. The flag is now set only when "no candidate this cycle genuinely reduces memory" (reduce batch, add replicas, switch to a lower-footprint KV dtype, and a larger-memory pool count as relief; scale-down and TP halving raise per-GPU usage and do not), and a relief lever suppressed by cooldown is never described as "nonexistent".
>
> **The "scale up" recommendation must also check how many GPUs remain in the pool.** That flag's copy still read `consider scaling out or moving to a larger-memory pool`, but scaling out needs GPUs: measured, with a pool capacity of 4 and the plan at replicas=1 × TP4 (exactly full), the report printed `GPU Pool Capacity: 4 GPUs` and `consider scaling out` on the same screen — another replica needs 4 GPUs and the pool has none. Now `decide_actions` writes `gpu_footprint` (`used` / `capacity` / `spare` / `gpus_per_replica`) into `analysis_summary`, and the output layer branches on `spare ≥ gpus_per_replica`: only with room for one replica does it say "the pool has N spare GPUs; scaling out or moving to a larger-memory pool are both viable"; otherwise it rewrites to "scaling out is currently infeasible: 4 of the pool's 4 GPUs are used, and another replica needs 4 — the only same-day option is a larger-memory pool (or expanding the pool first)".
>
> **"The dtype already has the lowest footprint" may only be said when it truly is lowest.** That flag's copy asserts "the effective KV dtype already has the lowest footprint", so it should be set only when the per-token footprint is no higher than fp8's (1 byte). Measured, `minimum_quality_retention: 0.999` → the planner can only give bf16 weights (2 bytes/token); with KV persistently at 92%, the switch to fp8 was blocked by the quality constraint and the candidate list was empty, so the old implementation set both `kv_dtype_quality_blocked` and `kv_high_unactionable`: the terminal printed two consecutive lines — first "the effective KV dtype already has the lowest footprint, no automatically executable relief: manually evaluate scaling out or a larger-memory GPU pool", immediately followed by "the fp8 switch was blocked by the quality constraint" — with the two notes likewise side by side in `decision_log.md`. The first sentence is not even true (relaxing that one constraint would halve KV), and it pushes operators straight toward buying cards. Now, when the quality block occurs, only the dedicated `kv_dtype_quality_blocked` disclosure is kept (the key is already in `UNRESOLVED_SIGNAL_KEYS` and never falls back to "acceptable range").
>
> **The batch-reduction floor must share a source with the planner.** The OOM branch once hardcoded a floor of 8, while the planner's `MIN_MAX_NUM_SEQS = 16` (below it, "better to change TP/PP or add GPUs"): with a plan's `max_num_seqs=16`, it would suggest `16 → 9`. But the planner never produces configurations below 16, and the next plan run would push it back to ≥16, producing an OOM→9→16→OOM oscillation; meanwhile the same engine's KV-critical branch would escalate to lower-KV precision / pool change in the same situation — two safety-critical branches behaving inconsistently. Now the OOM, KV-critical, and TTFT branches all share `MIN_MAX_NUM_SEQS`, and with concurrency already at the floor they escalate the mitigation directly.
>
> **Scale-down must leave KV headroom.** After damping, the controller projects per-replica KV usage as `max(latest_kv, average_kv) × current_replicas / target_replicas`. If the projection exceeds 90%, it retains the smallest larger target that stays within the threshold. If every smaller replica count exceeds the threshold, it records `low_util_blocked_by_kv` and reports the projection for the requested target. At a target of zero, the per-replica projection is unavailable and current KV pressure can still prevent shutdown.
>
> **Scale-down reduces capacity at the planned peak.** The projection uses the final target, `1 − (1 − planned_headroom) × current_replicas / final_target`. For example, scaling from four to two replicas reduces a planned 60% headroom to 20%. If that falls below `minimum_capacity_headroom`, `analysis_summary.scale_down_capacity_shortfall` records the projection and the report explains the risk if traffic returns to the planned peak. This advisory can accompany a scale-down recommendation during lower observed demand.

### Early Scale-Up Signals

| Signal | Condition | Recommendation |
| --- | --- | --- |
| Severe TTFT overload | 1–2 consecutive breaches with latest p95 TTFT ≥1.25× SLO and GPU utilization ≥90% | Evaluate immediately. Reduce concurrency if the queue is steady or shrinking and the batch can shrink. Otherwise propose proportional scale-up at confidence `0.80`. |
| TTFT approaching its limit | Latest TTFT is 80–100% of SLO, or there is one mild breach below 1.25× SLO, with an increasing queue trend or a recent TTFT jump corroborated by queue or request-rate growth | Add capacity at confidence `0.65`. The recent-jump test compares with up to three prior windows and requires TTFT ≥1.25× its baseline plus queue depth ≥1.15× or request rate ≥1.25× its respective baseline. |
| Sustained GPU utilization | Latest three windows average ≥70% while TTFT and ITL are within SLO. For multi-replica deployments, the latest window must also reach the threshold | Add one replica at confidence `0.60`. `--cost-mode cost_saver` sets the threshold at 75%. `--headroom-threshold` overrides either profile. |

Proportional scale-up starts at `ceil(replicas × latency ratio)`, with a
minimum increase of one replica and a maximum of 4× the current count. On the
severe fast path with a growing queue, it uses the larger of the TTFT ratio and
the queue-to-baseline ratio capped at 2×. Every scale-up path, including
prediction during a mild TTFT breach, caps the target at the number of whole
replicas that fit the recorded pool capacity and SLO GPU budget. When both
bounds are available, the smaller one wins. Each replica requires
`tensor_parallel × pipeline_parallel` GPUs. When this
reduces a predicted target, the action reason identifies the limiting resource.
If a TTFT prediction or sustained GPU utilization signal calls for more capacity
and no extra replica fits, `analysis_summary.predictive_scale_up_blocked` records
the signal for review.

### Scale-to-Zero

Set `minimum_replicas: 0` under `constraints` in `slo.yaml` to let reconcile
recommend dropping the final replica after sustained low utilization. The
default floor is one replica. The action reason states that serving stops at
zero replicas and resuming requires a cold start.

At zero replicas, current requests or a nonempty queue can trigger a
recommendation to start one replica. A meaningful seasonal upturn can trigger
the same recommendation when forecasting is enabled. The first replica must
fit the GPU limits and the recommendation is subject to cooldown. Without a
demand signal, the controller records that it is waiting. If one replica
cannot fit, it reports what blocked resumption.

Telemetry accepts `replicas: 0`, and a missing count inherits the current plan
count. Zero-replica windows retain their request rates for demand forecasting
and are excluded from capacity estimation. Estimation requires at least three
usable serving windows with positive request rates, an empty queue, and p95
TTFT at most 90% of the SLO. Usable utilization readings of at least 5% are
used to normalize capacity. The single-replica resume path can operate with
no capacity estimate.

### Priority

Reconcile recommends up to one action per cycle. It collects triggered
signals, orders them by explicit priority, and selects the first action that
passes the safeguards.

1. OOM (safety-critical)
2. KV cache critical (OOM prevention)
3. SLO violation (user-perceivable impact)
4. KV cache high (optimization)
5. GPU underutilization (cost saving)

## Safeguards

### Consecutive-Window Confirmation

Reactive latency scaling normally requires three consecutive breach windows.
The [early scale-up signals](#early-scale-up-signals) can trigger evaluation
sooner. Scale-down requires five low-utilization windows. Cooldown and GPU
limits apply to early actions as well.

### Asymmetric Damping

Safety-driven reactive scale-up (TTFT/ITL violations, severe fast path,
headroom protection) is never damped: delaying it increases user-visible SLO
violations. Cost-saving scale-down and low-confidence forecast actions are
damped to a configurable fraction of the requested gap per action
(`step = max(1, ceil(gap × factor))`; default `factor = 0.5`, configurable in
`[0, 1]` with `--scale-down-damping-factor` / `--forecast-damping-factor`, `1`
disables damping and `0` caps each action at one replica). With the default a
single-replica step is unchanged, a 4→1 reclaim becomes 4→2, and a 1→3
forecast move becomes 1→2:

- scale-down raw target comes from the proportional low-utilization rule, then
  the step is limited by `scale_down_damping_factor` (default `0.5`); multi-replica
  reclaims become progressive and disclose
  `analysis_summary.scale_down_damped` (requested target, damped target,
  factor, replicas) plus a "(damped step toward N replicas)" reason suffix.
  The KV guard runs after damping and can retain more replicas.
- forecast sizing keeps its rise/direction guards and peak lookahead, then
  limits the step from the current count by `forecast_damping_factor` (default `0.5`);
  `forecast_sizing` discloses `raw_target_replicas` and `damping_factor`, and
  the action reason notes "(damped from N)" when the step is reduced.

This gives the controller one observation window between large steps without
touching emergency scale-up. On `periodic-40min` it leaves latency, gap and
oscillation counts unchanged and adds ~1% cost versus undamped steps
(413 vs 410 replica-s/1k for the default arm, 408 vs 404 for forecast-on).
Both effective factors are recorded in `analysis_summary.control_cadence` and
`reconcile_state.json` behavior is unchanged; `--scale-down-damping-factor 1
--forecast-damping-factor 1` restores the undamped proportional/forecast steps.

### Asymmetric Thresholds

Scale-down is harder to trigger than scale-up:
- Scale-up: 3 windows × 5 minutes = 15 minutes of sustained violation
- Scale-down: 5 windows × 5 minutes = 25 minutes of sustained low utilization

This asymmetry is deliberate — the cost of insufficient resources (SLO violations) exceeds the cost of slight over-provisioning (wasted GPUs).

### Post-Scale-Up Cooling for Scale-Down

When telemetry carries per-window `replicas`, a scale-down must be confirmed by
low-utilization windows observed **after** the latest observed replica increase.
Newly added replicas often cool GPU utilization further, so a streak that
accumulated before the scale-up could otherwise trigger an immediate
scale-down and flap `up -> down -> up`. The decision engine resets the
low/quiet streak at the last observed scale-up and discloses the suppressed
early scale-down as `analysis_summary.low_util_cooling_after_scale_up`
(including `windows_since_scale_up`, `raw_windows`, `required_windows` and
`replicas`). Telemetry without `replicas` keeps the previous behavior unchanged.

### Cooldown

After any action executes, a mandatory cooldown applies (3 windows / 15 minutes by default; configurable via `--cooldown-windows`). No new action is allowed during cooldown, regardless of signal strength. The purpose:
- Give the previous action time to take effect
- Prevent stacked changes
- Allow the system to stabilize

Cooldown state is persisted in `reconcile_state.json` in the output directory (recording the telemetry window index of the last action). This way, even though `reconcile` is a stateless single invocation, cross-cycle cooldown still works: `reconcile_workflow` reads the file back each time and fills `last_action_window` into the `SafeguardEngine`.

> **The cooldown anchor is the telemetry window index, not wall-clock time.** Therefore, re-running reconcile on the same telemetry snapshot makes `last_action_window` equal the current window and cooldown necessarily triggers — the output faithfully says "adjustment signals detected, but within cooldown" rather than issuing another suggestion. To reproduce the first-round suggestion for demos or debugging, delete `reconcile_state.json` in the output directory (or use telemetry containing newer windows) to reset; the same applies in production when collection stalls or an old snapshot is reused long-term — this is correct behavior: with no new windows, there is no way to judge whether the last action took effect.

> **A signal suppressed by cooldown does not mean "the deployment is healthy".** When a cycle detects a triggering signal but the action is blocked by cooldown, the CLI and `decision_log.md` explicitly state "adjustment signals detected, but within cooldown, no action this cycle" and **never** claim "current deployment is within acceptable range". Otherwise, reconciling the same SLO-violating telemetry a second time would be misreported as healthy. The safeguards pass this state to the output layer via the `blocked_by_cooldown` flag.
>
> Suppressed suggestions render with the same conventions as the main path: a `change_gpu_pool` target pool left blank pending manual selection is rendered by both CLI and report as "(target requires manual selection)", never as an empty arrow (`h800-sxm -> )`). Suppressed suggestions also carry `action.reason`: the CLI writes "(trigger reason: ...)" and `decision_log.md` writes `Trigger: ...`, because OOM mitigation actions have no `pending_*` backstop disclosure — with only the field name, the body cannot show whether OOM or a scale-down was suppressed this round.

> **Discarded cooldown history must be disclosed.** If the state file's recorded `last_action_window` is later than the current telemetry window (clock rollback, telemetry replay, or a stale state file), that history is ignored and `analysis_summary.state_ignored_reason="future_window"` is written (with `state_last_action_window` / `current_window`). The CLI and `decision_log.md` explicitly note "this history was ignored, cooldown is not in effect this cycle, and the last action may be repeated", because this cycle's action is not protected by cross-cycle cooldown and operators must review whether it duplicates the previous one.

> **"No history" and "history unreadable" are two different things.** When `reconcile_state.json` is corrupted externally (power-loss truncation, written back by another tool in non-UTF-8, `last_action_window` changed to a string, top level not an object, field deleted), early implementations all returned `None`, indistinguishable from "first run, no state file yet": cooldown would not be in effect this cycle, a scale-up just executed would be immediately repeated, and both terminal and `decision_log.md` would display "first adjustment". Reads now go through `load_state()` uniformly, returning `(last_action_window, ignored_reason)` with reasons `unreadable` / `not_a_dict` / `missing_field` / `invalid_window`, written to `analysis_summary.state_ignored_reason`; the CLI prints "cross-cycle state file reconcile_state.json is unusable (reason): cooldown not in effect, the last action may be repeated", and `decision_log.md` prints `Cooldown history unreadable` and rewrites the safety checklist's "cooldown in effect" as "not in effect this cycle" — it must not simultaneously lose the cooldown history and boast that the protection is in place.

> **Cycles with actions must also disclose "signals not addressed by the action".** Each round outputs one action, but the TTFT/ITL streak counts exist only in the candidate action's `reason`, and `pending_*` is written only when there is no action. So when OOM pushes concurrency to the floor and this round only switches the KV dtype (or changes the pool), the latency breach disappears along with the discarded candidate: for an input with 6 windows of TTFT 1600ms (threshold 800ms), KV 97%, and 12 OOMs, the artifact would retain only one line `change_kv_cache_dtype`. Now, whenever the final action was not chosen for the latency violation, confirmed latency violations are written to `unaddressed_ttft_violations` / `unaddressed_itl_violations`, with wording split into two tiers by the action's actual effect: dtype switch / pool change / structural change / scale-down get "does not address this violation; re-measure after execution and schedule a separate capacity action"; batch reduction and adding replicas get "not the tier chosen for this SLO; re-measure after execution" (the 64 → 48 decided by KV 97% has nothing to do with the 1600ms → 800ms target, and a 25% batch reduction does not constitute mitigation). The exemption granularity is a **single metric**: TTFT and ITL are mutually exclusive in the elif chain, so with "TTFT 1600ms + ITL 80ms both breaching for 6 consecutive windows" the action is chosen only for TTFT, the ITL streak appears in no reason, and it must still be disclosed. The disclosure line's `latest_ms`/`threshold_ms` and the report's top TTFT/ITL summary lines both keep necessary decimals: with a measured 800.4ms against a threshold of 800ms printed as integers, you get the self-contradictory "800ms > threshold 800ms" — two equal numbers claimed as a breach — and the summary line's `TTFT max=800ms` would mask the breach in the same telemetry.

> **The current deployment must be accountable in total GPUs.** The `Current Deployment` section of `decision_log.md` lists, beyond GPU pool / backend / replicas / TP, the fixed entries **PP** and **GPU Pool Capacity**: total GPUs = replicas × TP × PP, and the `scale_replicas` ceiling is the smaller of the GPU budget / pool capacity. With only replicas and TP written, the reader can compute neither the current usage nor whether the scale-up suggestion fits in the pool (legacy artifacts without `gpu_pool_capacity` omit the line and invent no number).

### One Action per Cycle

Even when multiple signals are detected, only one action is output. This:
- Makes it easier to attribute each change's effect
- Avoids conflicting adjustments

### Risk Classification

| Risk level | Action types | Characteristics |
|----------|----------|------|
| Low | scale_replicas, adjust_max_num_seqs | No restart needed, immediately reversible |
| Medium | change_kv_cache_dtype | Restart needed, brief downtime |
| High | change_tp, change_pp, change_precision, change_gpu_pool | Major reconfiguration, longer downtime |

Risk levels are determined uniformly by `SafeguardEngine.classify_risk` (single source of truth); the decision engine no longer fills in `risk_level` by hand. Medium/high-risk actions are flagged `requires_restart: true`, with manual confirmation recommended before execution.

## Anti-Oscillation Example

```
Window 1: TTFT=850ms (violation)    → no action (1/3)
Window 2: TTFT=920ms (violation)    → no action (2/3)
Window 3: TTFT=780ms (healthy)      → counter reset (0/3)
Window 4: TTFT=900ms (violation)    → no action (1/3)
Window 5: TTFT=950ms (violation)    → no action (2/3)
Window 6: TTFT=880ms (violation)    → action: reduce max_num_seqs
Windows 7-8: cooldown (< 3 windows since last action) → no action (regardless of signals)
Window 9: TTFT=600ms (healthy)      → system stable, no action needed (3 full windows since last action)
```

> In the example above the queue depth is stable and concurrency can be reduced, so the action mapping takes the `adjust_max_num_seqs` branch (a persistently growing queue or concurrency already at the floor would switch to `scale_replicas` scale-up); either way, the cooldown boundary is anchored to the window containing the action: fewer than **3 windows** since the last action always blocks, and exactly **3 full windows (15 minutes) allows** the next action. The action occurs in window 6, so windows 7 and 8 are blocked and window 9 is allowed. Writing this as "blocks the following 3 windows" would make the cooldown 4 windows (20 minutes): in the example, window 9 is clearly allowed while the prose claims it is still suppressed — a reader following the prose would needlessly wait one extra window. The example and code are pinned window by window by `test_doc_cooldown_example_matches_safeguards`.

## Limitations

- Window granularity and cooldown are configurable (`--window-seconds` / `--cooldown-windows`), but defaults remain 300s / 3 windows for backward compatibility; there is no automatic cadence adaptation to traffic patterns
- SLO thresholds come from `slo.yaml` / the plan snapshot first; only when both are missing do they fall back to the built-in defaults 800/45 (in that case the CLI/report explicitly warns that the threshold source is the default, for manual review)
- The default policy uses observed latency, queue depth, request rate, and GPU utilization. [Seasonal forecasting](seasonality.md#opt-in-reconcile-integration) is available through `--forecast-period-windows`.
- Reconcile thresholds are heuristic and should be calibrated against production telemetry.
- Reconcile recommends adjustments. Use the [rollback command](cli.md#apply-and-rollback) to restore a plan file changed by `apply`.
