"""Reconcile report generator."""

from autopilot.formatting import format_number, format_percent, format_rate
from autopilot.models.slo import DEFAULT_P95_ITL_MS, DEFAULT_P95_TTFT_MS
from autopilot.models.telemetry import ReconcileAction, ReconcileResult
from autopilot.reconciler.analyzer import MIN_TREND_SAMPLES
from autopilot.reconciler.decision_engine import (
    ERROR_RATE_HEALTH_THRESHOLD,
    KV_CACHE_HIGH_THRESHOLD,
    has_active_memory_pressure,
)

# Human-readable names for threshold sources (1:1 with the slo_source values written by orchestrator)
SLO_SOURCE_LABELS = {
    "explicit": "explicit --slo file",
    "snapshot": "plan snapshot (deployment_plan.yaml)",
    "snapshot_assumed": "built-in default from the plan snapshot",
    "default": "built-in default",
}

#: Thresholds needing individual explanation in the per-field source listing → display name
_THRESHOLD_LABELS = {"p95_ttft_ms": "p95 TTFT", "p95_itl_ms": "p95 ITL"}

#: Source values meaning "actually a built-in default": violations judged on these may not hold at all
_ASSERTED_ORIGINS = ("snapshot_assumed", "default")


def _inherited_thresholds(analysis: dict) -> list[tuple[str, str, float]]:
    """List thresholds that nobody declared and were merely inherited.

    Both cases must be listed:
    - An explicit ``--slo`` only overrides the fields it actually contains; the
      rest are inherited from the snapshot or built-in defaults;
    - A threshold in the plan snapshot may itself be a built-in default — the
      plan stage explicitly warned "slo.yaml does not declare P95 ITL".
      Reporting it as "from the plan snapshot" would present an assumed value
      as a user-declared target, and nobody should act on the resulting
      scale-up/scale-down advice.
    """
    sources = analysis.get("slo_threshold_sources") or {}
    thresholds = analysis.get("slo_thresholds") or {}
    explicit = analysis.get("slo_source") == "explicit"
    inherited = []
    for key, label in _THRESHOLD_LABELS.items():
        origin = sources.get(key)
        value = thresholds.get(key)
        if origin is None or origin == "explicit" or value is None:
            continue
        # A threshold the user did declare in slo.yaml but omitted from --slo
        # this time (origin=snapshot) is unambiguous; explain the inheritance
        # only in the --slo context instead of itemizing it needlessly.
        if origin == "snapshot" and not explicit:
            continue
        inherited.append((label, SLO_SOURCE_LABELS.get(str(origin), "unknown"), value))
    return inherited


def _asserted_thresholds(inherited: list[tuple[str, str, float]]) -> bool:
    """Whether any listed inherited threshold is a built-in default nobody declared.

    Only the actually displayed TTFT/ITL threshold sources count, matching the
    CLI's ``_inherited_threshold_note``. Previously all ``slo_threshold_sources``
    fields were iterated: when plan's slo.yaml did not declare non-latency
    constraints such as ``maximum_gpu_count``, those fields are
    ``snapshot_assumed`` in the snapshot, and even though the inherited ITL was
    clearly a user-declared ``snapshot`` value, the report would escalate to the
    "built-in default, never declared; complete slo.yaml and re-run plan"
    warning, contradicting the plain ℹ️ note the terminal showed in the same
    cycle.
    """
    asserted_labels = {SLO_SOURCE_LABELS[o] for o in _ASSERTED_ORIGINS}
    return any(origin_label in asserted_labels for _, origin_label, _ in inherited)


def generate_reconcile_report(result: ReconcileResult) -> str:
    """Generate decision_log.md."""
    lines = []
    lines.append("# Reconcile Decision Log\n")

    # Analysis Summary
    lines.append("## Telemetry Analysis Summary\n")
    analysis = result.analysis_summary
    if analysis.get("status") == "no_data":
        lines.append("- No telemetry data available\n")
    else:
        lines.append(f"- Windows analyzed: {analysis.get('windows', 0)}")
        # Nested metrics are read with .get(): analysis_summary is a free-form
        # dict and some fields may be missing, avoiding KeyError and keeping a
        # uniform read pattern.
        if "ttft" in analysis:
            ttft = analysis["ttft"]
            lines.append(
                f"- TTFT: avg={format_number(ttft.get('avg', 0))}ms, "
                f"max={format_number(ttft.get('max', 0))}ms, "
                f"trend={ttft.get('trend', 'unknown')}"
            )
        if "itl" in analysis:
            itl = analysis["itl"]
            lines.append(
                f"- ITL: avg={format_number(itl.get('avg', 0))}ms, "
                f"max={format_number(itl.get('max', 0))}ms, "
                f"trend={itl.get('trend', 'unknown')}"
            )
        if "gpu_utilization" in analysis:
            gpu = analysis["gpu_utilization"]
            lines.append(
                f"- GPU utilization: avg={format_percent(gpu.get('avg', 0))}, "
                f"max={format_percent(gpu.get('max', 0))}"
            )
        if "kv_cache_utilization" in analysis:
            kv = analysis["kv_cache_utilization"]
            lines.append(
                f"- KV cache utilization: avg={format_percent(kv.get('avg', 0))}, "
                f"max={format_percent(kv.get('max', 0))}"
            )
        if "queue_depth" in analysis:
            qd = analysis["queue_depth"]
            lines.append(
                f"- Queue depth: avg={qd.get('avg', 0):.1f}, max={qd.get('max', 0):.0f}, "
                f"trend={qd.get('trend', 'unknown')}"
            )
        if "request_rate" in analysis:
            rr = analysis["request_rate"]
            lines.append(
                f"- Request rate: avg={format_rate(rr.get('avg', 0))}, "
                f"max={format_rate(rr.get('max', 0))}"
            )
        if "errors" in analysis:
            err = analysis["errors"]
            lines.append(
                f"- OOM events: {err.get('total_oom', 0)}, "
                f"error rate: {err.get('avg_error_rate', 0):.4f}"
            )
        # Trends compare the first and second halves, requiring at least 3
        # windows. With insufficient samples report trend=unknown; "no data"
        # must not look like "stable".
        windows = analysis.get("windows", 0)
        if 0 < windows < MIN_TREND_SAMPLES:
            lines.append(
                f"- Note: only {windows} window(s) analyzed; a trend needs at least "
                f"{MIN_TREND_SAMPLES} windows, so trends are reported as `unknown` "
                "(not `stable`)."
            )
        # Effective thresholds and their sources must appear in the report:
        # verdicts like "TTFT SLO violated for N consecutive windows" below are
        # unverifiable without them — the same telemetry gives opposite
        # conclusions under the snapshot's 800ms and an explicit --slo of
        # 2000ms.
        thresholds = analysis.get("slo_thresholds") or {}
        ttft_limit = thresholds.get("p95_ttft_ms")
        itl_limit = thresholds.get("p95_itl_ms")
        if ttft_limit is not None and itl_limit is not None:
            source = SLO_SOURCE_LABELS.get(str(analysis.get("slo_source")), "unknown")
            lines.append(
                f"- SLO thresholds applied: p95 TTFT ≤ {ttft_limit:g}ms, "
                f"p95 ITL ≤ {itl_limit:g}ms (source: {source})"
            )
        # Threshold sources: default thresholds are conservative fallbacks for
        # "no SLO information"; if the deployment's real SLO is looser, a
        # "violation" judged against them may not hold, so they must be declared
        # explicitly for human review.
        if analysis.get("slo_source") == "default":
            lines.append(
                "- ⚠️ **SLO thresholds unknown**: no `--slo` file or plan snapshot "
                "was found; conservative built-in defaults "
                f"(TTFT {DEFAULT_P95_TTFT_MS:g}ms / ITL {DEFAULT_P95_ITL_MS:g}ms) "
                "were used. Any violation/action below is judged against these "
                "assumed thresholds, not your actual SLO — verify before acting."
            )
        # An explicit --slo only covers the fields written in the file; the rest
        # inherit from the snapshot/built-in defaults. Labeling only the overall
        # source "explicit --slo file" makes inherited values look like user
        # declarations made now: in a file that only changed TTFT, ITL is still
        # judged against the snapshot's 35ms while operators believe 35ms came
        # from the file.
        inherited = _inherited_thresholds(analysis)
        if inherited:
            parts = ", ".join(
                f"{label} {value:g}ms ({source})" for label, source, value in inherited
            )
            if analysis.get("slo_source") == "explicit":
                if _asserted_thresholds(inherited):
                    # This inherited value was never even declared in slo.yaml:
                    # it is not as light as "add it to --slo if you want to
                    # change it" — the plan was selected against the default
                    # values from the start.
                    lines.append(
                        f"- ⚠️ **Thresholds not set by `--slo`**: {parts} — inherited "
                        "from the plan snapshot or built-in defaults rather than "
                        "declared by the explicit file, and the ones marked as built-in "
                        "defaults were never declared by anyone: complete `slo.yaml` "
                        "and re-run `plan` before acting on the violations below."
                    )
                else:
                    lines.append(
                        f"- ℹ️ Thresholds not set by `--slo`: {parts} — inherited, not "
                        "declared by the explicit file; write them in `--slo` to override."
                    )
            else:
                # This threshold in the plan snapshot itself comes from a
                # built-in default (the plan stage already warned "slo.yaml does
                # not declare it"), not from a user-declared target.
                lines.append(
                    f"- ⚠️ **Thresholds assumed, never declared**: {parts} — `slo.yaml` "
                    "never declared them, so the plan itself was selected against these "
                    "built-in defaults. Any violation/action below is judged against the "
                    "assumed values, not your actual SLO — verify before acting."
                )
        # Duplicate rows in the same window are merged: consecutive-window
        # confirmation counts "windows", and duplicates would make one
        # observation look like several consecutive windows, so the number of
        # windows actually considered must be stated as smaller than the raw
        # row count.
        merged_windows = analysis.get("duplicate_windows_merged", 0)
        if merged_windows:
            lines.append(
                f"- ⚠️ **Duplicate telemetry merged**: {merged_windows} record(s) fell in "
                "the same 5-minute window as a newer record and were dropped before "
                "decision-making. Consecutive-window confirmation counts windows, not "
                "rows — keeping them would let one observation count as several "
                "consecutive windows."
            )
        # Observed traffic far above the planning assumption: the plan's
        # capacity/latency/replica count derive from traffic.jsonl's rates. When
        # the measured rate is an order of magnitude higher, the plan itself is
        # out of date and must not be treated as merely "a few replicas short".
        beyond = analysis.get("load_beyond_plan")
        if beyond:
            planned_avg = beyond.get("planned_avg_rps")
            avg_text = (
                f", avg {format_rate(planned_avg)} req/s"
                if planned_avg is not None
                else ""
            )
            lines.append(
                "- ⚠️ **Observed load is far above the planning assumption**: "
                f"telemetry peaks at {format_rate(beyond.get('observed_peak_rps', 0))} req/s while "
                "this plan was sized for "
                f"{format_rate(beyond.get('planned_peak_rps', 0))} req/s peak{avg_text} — "
                f"{format_number(float(beyond.get('ratio', 0)))}× more. Capacity, latency and replica "
                "count in the plan all follow from that planning rate, so any "
                "violation below means the plan's input is out of date rather than "
                "that the deployment is a few replicas short: re-run `plan` with "
                "traffic that matches the observed rate before acting on the sizing"
            )
        # The plan's own footprint exceeds the GPU limit: every scale-up/down
        # judgment below starts from an unsatisfiable baseline.
        over = analysis.get("plan_over_capacity")
        if over:
            lines.append(
                "- ⚠️ **The plan itself exceeds the GPU limit**: "
                f"{over.get('replicas', 0)} replicas × "
                f"{over.get('gpus_per_replica', 0)} GPUs = "
                f"{over.get('footprint', 0)} GPUs, above the "
                f"{over.get('limit_name')} of {over.get('limit_value', 0)}. Every "
                "scale decision below is evaluated against a baseline that cannot be "
                "satisfied, so fix the plan (or raise the limit) before acting on the "
                "recommendations"
            )
        # The state file's last-action window is in the future: cooldown history
        # is discarded and this cycle may repeat the previous action.
        ignored_reason = analysis.get("state_ignored_reason")
        if ignored_reason == "future_window":
            lines.append(
                "- ⚠️ **Cooldown history discarded**: the state file records the last "
                f"action at window {analysis.get('state_last_action_window')}, later than "
                f"the current telemetry window {analysis.get('current_window')}. The "
                "history was ignored (clock rollback or replayed telemetry), so the "
                "cooldown does NOT apply this cycle — confirm any action below is not a "
                "duplicate of the previous one."
            )
        elif ignored_reason:
            # The state file exists but yields no usable window (truncated /
            # non-UTF-8 / field type changed): this is the **most alarming**
            # degradation — the cooldown history is lost while the artifacts
            # look like "no action was ever taken".
            lines.append(
                "- ⚠️ **Cooldown history unreadable**: `reconcile_state.json` exists but "
                f"no usable `last_action_window` could be read ({ignored_reason}). The "
                "previous action window is unknown, so the cooldown does NOT apply this "
                "cycle and an action below may repeat the last one — check the most "
                "recent change before executing, or delete the state file to rebuild it."
            )
    lines.append("")

    # Current Plan
    lines.append("## Current Deployment\n")
    plan = result.current_plan
    if plan:
        lines.append(f"- GPU Pool: {plan.get('gpu_pool', 'N/A')}")
        lines.append(f"- Backend: {plan.get('backend', 'N/A')}")
        lines.append(f"- Replicas: {plan.get('replicas', 'N/A')}")
        lines.append(f"- TP: {plan.get('tensor_parallel', 'N/A')}")
        # PP and pool capacity must be listed: total GPUs = replicas × TP × PP,
        # and whether a scale-up is executable depends on pool capacity (the
        # scale_replicas ceiling is the smaller of "budget / pool capacity").
        # Previously only Replicas and TP were listed: readers could neither
        # compute the current footprint nor tell whether a suggested scale-up
        # fits in the pool.
        lines.append(f"- PP: {plan.get('pipeline_parallel', 'N/A')}")
        capacity = plan.get("gpu_pool_capacity")
        if capacity is not None:
            lines.append(f"- GPU Pool Capacity: {capacity} GPUs")
        lines.append(f"- Precision: {plan.get('precision', 'N/A')}")
        lines.append(f"- Max Num Seqs: {plan.get('max_num_seqs', 'N/A')}")
    lines.append("")

    # Actions
    lines.append("## Recommended Actions\n")
    has_actions = bool(result.actions)
    no_data = analysis.get("status") == "no_data"
    notes = _unresolved_notes(analysis, has_actions=has_actions)
    if not has_actions:
        # Consistent with the CLI: with no telemetry data the deployment cannot
        # be claimed to be "within acceptable parameters" (a zero-evidence
        # conclusion); state clearly that data is missing and nothing can be
        # judged.
        if no_data:
            lines.append(
                "**Insufficient data.** No telemetry available to assess "
                "the current deployment; no action can be recommended.\n"
            )
        elif notes:
            # "Suppressed by cooldown", "elevated error rate" and "signal with
            # no automated remedy" are **mutually independent** notes and can
            # hold simultaneously (e.g. a 37% error rate while KV is at 92% with
            # no automated relief); each must be emitted (chaining with elif
            # once swallowed the later capacity risk).
            lines.extend(notes)
        else:
            lines.append(
                "**No action needed.** Current deployment is within "
                "acceptable parameters.\n"
            )
    else:
        for i, action in enumerate(result.actions, 1):
            lines.append(f"### Action {i}: {action.action}\n")
            lines.append(_format_change(action))
            lines.append(f"- **Reason**: {action.reason}")
            lines.append(f"- **Confidence**: {action.confidence:.2f}")
            lines.append(f"- **Risk level**: {action.risk_level}")
            if action.requires_restart:
                lines.append(
                    "- ⚠️ **Requires restart**: This change requires service restart and may cause brief downtime"
                )
            lines.append("")
        # Emitting actions does not mean other anomalies are gone: with a 37%
        # error rate the recommendation lowers concurrency, but actions alone
        # would suggest failed requests were addressed by this adjustment (this
        # report only covers latency/SLO signals).
        if notes:
            lines.append("## Unresolved Signals\n")
            lines.extend(notes)

    # Safety Notes
    lines.append("## Safety Notes\n")
    lines.append(
        "- Actions are limited to one per reconcile cycle to avoid compounding changes"
    )
    lines.append(
        "- Scale-down operations require more consecutive windows of low utilization"
    )
    lines.append(
        "- High-risk changes (TP / PP / precision / GPU pool) require manual confirmation"
    )
    # When the cooldown history was discarded this sentence would be false:
    # state honestly that it "does not apply this cycle" instead of letting the
    # checklist boast a safeguard that is not in effect.
    if analysis.get("state_ignored_reason"):
        lines.append(
            "- A cooldown period is enforced between consecutive actions, but does NOT "
            "apply this cycle: the previous action window could not be determined"
        )
    else:
        lines.append("- A cooldown period is enforced between consecutive actions")
    lines.append("")

    return "\n".join(lines)


#: Key set of unresolved latency/capacity-class signals (single source): the CLI
#: summary's and decision_log's "latency and SLO are normal" premise checks share
#: this list; new signal keys only need a change here.
UNRESOLVED_SIGNAL_KEYS: tuple[str, ...] = (
    "cooldown_blocked",
    "kv_high_unactionable",
    "kv_high_rising",
    "kv_dtype_quality_blocked",
    "low_util_unactionable",
    "low_util_blocked_by_kv",
    "scale_down_capacity_shortfall",
    "pending_ttft_violations",
    "pending_itl_violations",
    "pending_low_util_windows",
    "unaddressed_ttft_violations",
    "unaddressed_itl_violations",
    "load_beyond_plan",
    "plan_over_capacity",
    "error_rate_rising",
    "oom_historical",
    "predictive_scale_up_blocked",
)


def _predictive_scale_up_blocked_note(analysis: dict) -> str | None:
    """Disclosure when predictive scale-up is blocked by spare-GPU limits: forward-looking signals must not be dropped silently."""
    blocked = analysis.get("predictive_scale_up_blocked")
    if not isinstance(blocked, dict):
        return None
    if blocked.get("trigger") == "headroom":
        gpu = blocked.get("gpu_utilization")
        next_total = blocked.get("next_total_gpus")
        detail = ""
        if gpu is not None:
            detail = (
                f" The 3-window average GPU utilization was {format_percent(gpu)} "
                "with latency inside SLO."
            )
        if next_total is not None:
            detail += (
                f" Scaling out by one replica would need {next_total} GPUs; "
                "no headroom in the GPU pool or budget."
            )
        return (
            "**GPU headroom scale-up blocked.** Sustained GPU utilization is above "
            "the headroom threshold, but no replica headroom is available." + detail + "\n"
        )
    latest = blocked.get("latest_ttft_ms")
    slo = blocked.get("ttft_slo_ms")
    next_total = blocked.get("next_total_gpus")
    detail = ""
    if latest is not None and slo:
        detail = (
            f" Latest TTFT p95 is {format_percent(latest / slo)} of the "
            f"{slo:.0f}ms budget with rising load (queue or request rate) — the next windows "
            "are likely to breach the SLO."
        )
    if next_total is not None:
        detail += (
            f" Scaling out by one replica would need {next_total} GPUs; "
            "no headroom in the GPU pool or budget."
        )
    return (
        "**Predictive scale-up blocked.** TTFT is approaching the SLO with "
        "rising load, but no replica headroom is available." + detail + "\n"
    )


def _has_unresolved_non_error_signal(analysis: dict) -> bool:
    """Besides error rate, whether any unresolved latency/capacity-class signal remains.

    "Latency and SLO are normal" inside the error-rate note is a **premise**
    that only holds when no other signal exists: the same telemetry may show a
    37% error rate while TTFT has only been violated for 2 windows (below the
    3-window confirmation threshold, hence no action). If the note still said
    "latency metrics are normal", the report would contradict the immediately
    following "TTFT violated for 2 windows".
    """
    return bool(any(analysis.get(k) for k in UNRESOLVED_SIGNAL_KEYS))


def _unresolved_notes(analysis: dict, has_actions: bool) -> list[str]:
    """Render anomaly signals "not resolved by this cycle's actions" as note paragraphs.

    These signals are mutually independent and can hold simultaneously, so each
    must be emitted — no elif chains. ``has_actions`` changes the error-rate
    note's wording: with no actions it may say "latency and SLO are within
    bounds"; with actions that premise fails and the note must explain that the
    action does not fix failed requests. With no actions, it must also check for
    other latency/capacity signals — if present they must not be masked by the
    "latency is normal" claim.
    """
    if analysis.get("status") == "no_data":
        return []
    notes: list[str] = []
    if analysis.get("cooldown_blocked"):
        # A signal fired but was suppressed by the cooldown: the deployment
        # cannot be claimed "within acceptable parameters", otherwise the same
        # SLO-violating telemetry would be misreported as healthy on a second
        # reconcile. Disclose the suppressed suggestion too: operators need to
        # know what was suppressed to decide whether to apply it manually.
        blocked = analysis.get("cooldown_blocked_action")
        detail = ""
        trigger = ""
        if isinstance(blocked, dict) and blocked.get("action"):
            # change_gpu_pool leaves the target pool empty pending manual
            # selection; concatenating to_value directly would render a bare
            # `-> ` arrow, inconsistent with the main path's wording of
            # "(target requires manual selection)".
            if blocked.get("to_value") == "" and blocked.get("from_value") != "":
                detail = (
                    f" Suppressed suggestion: `{blocked['action']}` "
                    f"({blocked.get('field')} {blocked.get('from_value')} -> "
                    "(target requires manual selection))."
                )
            else:
                detail = (
                    f" Suppressed suggestion: `{blocked['action']}` "
                    f"({blocked.get('field')} {blocked.get('from_value')} -> "
                    f"{blocked.get('to_value')})."
                )
            # The trigger reason must accompany "what was suppressed": unlike
            # TTFT/ITL, OOM has no pending_* fallback disclosure, and once the
            # action is suppressed the summary shows only "OOM events: N" —
            # readers cannot tell whether the fired signal was OOM (switch pools
            # manually now) or an ordinary scale-down (safe to wait).
            if blocked.get("reason"):
                trigger = f" Trigger: {blocked['reason']}."
        notes.append(
            "**Action suppressed by cooldown.** A signal triggered a change, "
            "but it falls within the post-action cooldown window; the "
            "suggested action will be reconsidered in a later cycle. This is "
            "not a statement that the deployment is healthy." + detail + trigger + "\n"
        )
    if analysis.get("error_rate_elevated"):
        # High error rates are usually application/upstream issues with no safe
        # automated configuration change, but they must never be silent: if
        # latency-related actions were also produced, those actions do not cover
        # the failing requests.
        err = analysis.get("errors", {}).get("avg_error_rate", 0)
        if has_actions:
            notes.append(
                f"**Elevated error rate ({format_percent(err, reference=ERROR_RATE_HEALTH_THRESHOLD)}).** The action above only addresses "
                "the configuration signal it was triggered by; it will not fix "
                "requests that fail. Error "
                "rates this high usually indicate application or upstream faults — "
                "investigate manually before treating this deployment as healthy.\n"
            )
        else:
            if _has_unresolved_non_error_signal(analysis):
                # Latency/capacity signals also exist this cycle (cooldown
                # suppression, below-threshold violations, capacity risks with
                # no automated remedy): "latency and SLO are normal" cannot be
                # claimed.
                notes.append(
                    f"**Elevated error rate ({format_percent(err, reference=ERROR_RATE_HEALTH_THRESHOLD)}).** Latency and SLO metrics "
                    "are not the only problem here — other unresolved signals are "
                    "listed in this report. No automated configuration change is "
                    "recommended (high error rates usually indicate application or "
                    "upstream faults); investigate manually. This is not a statement "
                    "that the deployment is healthy.\n"
                )
            else:
                notes.append(
                    f"**Elevated error rate ({format_percent(err, reference=ERROR_RATE_HEALTH_THRESHOLD)}).** Latency and SLO metrics are "
                    "within bounds, but the error rate is abnormal. No automated "
                    "configuration change is recommended (high error rates usually "
                    "indicate application or upstream faults); investigate manually. "
                    "This is not a statement that the deployment is healthy.\n"
                )
    if analysis.get("kv_high_unactionable"):
        # KV high but the effective dtype is already the lowest-overhead
        # option: no automated remedy exists, so the deployment cannot be
        # claimed healthy. The "scale out" advice depends on spare cards in the
        # pool: when the plan exactly fills pool capacity the report would show
        # `GPU Pool Capacity: 4 GPUs` and "consider scaling out" side by side,
        # while one more replica needs 4 cards — the only lever today is a pool
        # with more per-GPU memory.
        kv_avg = analysis.get("kv_cache_utilization", {}).get("avg", 0)
        footprint = analysis.get("gpu_footprint") or {}
        spare = footprint.get("spare")
        per_replica = footprint.get("gpus_per_replica")
        if spare is None or per_replica is None:
            remedy = "consider scaling out or moving to a larger-memory pool manually."
        elif spare >= per_replica:
            remedy = (
                f"this pool has {spare} spare GPU(s), so scaling out (another "
                f"replica needs {per_replica}) is one option; a pool with more "
                "per-GPU memory is the other."
            )
        else:
            remedy = (
                f"scaling out is not available: this deployment already holds "
                f"{footprint.get('used', 0)} of the pool's "
                f"{footprint.get('capacity', 0)} GPUs and another replica needs "
                f"{per_replica}, so the only lever today is a pool with more "
                "per-GPU memory (or a bigger pool)."
            )
        notes.append(
            f"**KV cache utilization high ({format_percent(kv_avg, reference=KV_CACHE_HIGH_THRESHOLD)}) but no automated "
            "relief available.** The effective KV dtype is already the "
            "lowest-overhead option, so no automatic change can reduce "
            f"memory pressure. Watch capacity headroom; {remedy} This is not a "
            "statement that the deployment is healthy.\n"
        )
    blocked_quality = analysis.get("kv_dtype_quality_blocked")
    if blocked_quality:
        # High KV utilization could be relieved by switching to fp8, but the
        # minimum_quality_retention declared in slo.yaml exceeds fp8's quality
        # retention: the plan side will not recommend fp8, and reconcile must
        # not silently accept a quality loss the user already explicitly
        # rejected. Skipping silently would misreport "KV at 92%" as healthy,
        # so disclose the blocked fact and both values for human judgment.
        notes.append(
            f"**KV cache utilization high, but switching to fp8 is blocked by the "
            f"quality constraint.** The declared `minimum_quality_retention` "
            f"({blocked_quality.get('minimum_quality_retention', 0)}) is stricter "
            f"than the combined weight + fp8 KV quality retention "
            f"({blocked_quality.get('fp8_quality_retention', 0)}), so no dtype "
            "change is applied. Watch capacity headroom; if memory pressure "
            "matters more than the extra quality, relax the constraint or move "
            "to a larger-memory pool manually. This is not a statement that the "
            "deployment is healthy.\n"
        )
    if analysis.get("low_util_unactionable"):
        # Low utilization but already a single replica: scale-down is
        # impossible and the deployment cannot be claimed healthy (the cost
        # signal remains). But when memory pressure (OOM / high KV) also exists
        # this cycle, this report's main advice is usually **a larger-memory
        # pool**; writing "move to a smaller/cheaper pool to save money" here
        # would put two opposite pool-move advices on one screen (measured: with
        # 12 OOMs + 10% GPU, Action 1's rationale was a larger-memory pool while
        # Unresolved Signals said smaller/cheaper).
        memory_pressure = has_active_memory_pressure(analysis)
        if memory_pressure:
            notes.append(
                "**GPU utilization persistently low, but this cycle also shows "
                "memory pressure (OOM or KV cache near its limit).** Moving to a "
                "smaller/cheaper GPU pool is not advisable until that memory "
                "pressure is resolved — evaluate cost optimization afterwards. "
                "This is not a statement that the deployment is healthy.\n"
            )
        else:
            if analysis.get("low_util_floor_replicas", 1) == 0:
                # minimum_replicas=0 declared and already reached: nothing
                # left to scale down to, and the cost signal remains.
                notes.append(
                    "**GPU utilization persistently low, but the deployment "
                    "is already at the declared minimum of 0 replicas "
                    "(scale-to-zero floor).** There is nothing further to "
                    "scale down. This is not a statement that the deployment "
                    "is healthy.\n"
                )
            else:
                notes.append(
                    "**GPU utilization persistently low, but the deployment is "
                    "already at a single replica.** Scale-down is not possible "
                    "(declare `minimum_replicas: 0` in the SLO to enable "
                    "scale-to-zero); evaluate a smaller/cheaper GPU pool "
                    "manually if cost savings matter. This is not a statement "
                    "that the deployment is healthy.\n"
                )
    blocked = analysis.get("low_util_blocked_by_kv")
    if blocked:
        # Cost and capacity signals conflict: scale-down would amplify the
        # single-replica KV usage by replicas/(replicas-1) (2→1 doubles it).
        # The old implementation wrote both sides, advising 2→1 while warning
        # KV 92% needs manual scaling — executing it turns "about to OOM" into
        # "OOM now".
        if blocked.get("projected_kv") is None:
            # Single replica with scale-to-zero declared (minimum_replicas=0):
            # no amplification projection exists; the only step left would
            # stop serving entirely, which is not KV relief.
            notes.append(
                "**Scale-down suppressed by KV cache pressure.** GPU utilization "
                f"stayed below the low-utilization threshold for "
                f"{blocked.get('windows', 0)} consecutive windows, but KV cache is at "
                f"{format_percent(blocked.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)} (avg "
                f"{format_percent(blocked.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}). "
                "The deployment is at a single replica, so the only remaining "
                "step would be scaling to 0 — that stops serving entirely "
                "rather than relieving KV pressure. Resolve the memory "
                "pressure (reduce max_num_seqs or move to a larger-memory "
                "pool) before considering scale-to-zero. This is not a "
                "statement that the deployment is healthy.\n"
            )
        else:
            notes.append(
                f"**Scale-down suppressed by KV cache pressure.** GPU utilization "
                f"stayed below the low-utilization threshold for "
                f"{blocked.get('windows', 0)} consecutive windows, but KV cache is at "
                f"{format_percent(blocked.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)} (avg "
                f"{format_percent(blocked.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}). "
                f"Dropping from {blocked.get('replicas', 0)} to "
                f"{max(blocked.get('replicas', 0) - 1, 1)} replica(s) would put roughly "
                f"{format_percent(blocked.get('projected_kv', 0))} of the KV budget on a single "
                "replica, so the cost saving is deferred: reduce max_num_seqs or move "
                "to a larger-memory pool first. This is not a statement that the "
                "deployment is healthy.\n"
            )
    shortfall = analysis.get("scale_down_capacity_shortfall")
    if shortfall:
        # Scale-down also cuts supply: with 2 replicas and 21% headroom (just
        # over the 20% gate at planning time), shrinking to 1 replica leaves
        # −58% headroom under the same planned load, while Recommended Actions
        # only said risk=low / confidence 0.70. When load is genuinely low,
        # scale-down is right, but readers must see "after execution this plan
        # no longer satisfies its own capacity constraint", or they will treat a
        # cost optimization as lossless.
        notes.append(
            f"**Scale-down drops capacity headroom below the declared minimum.** "
            f"The plan met `minimum_capacity_headroom` with "
            f"{format_percent(shortfall.get('planned_headroom', 0), reference=shortfall.get('minimum_headroom', 0))} headroom at "
            f"{shortfall.get('replicas', 0)} replica(s); the same planned traffic on "
            f"{shortfall.get('target_replicas', 0)} replica(s) would leave "
            f"{format_percent(shortfall.get('projected_headroom', 0), reference=shortfall.get('minimum_headroom', 0))} (minimum "
            f"{format_percent(shortfall.get('minimum_headroom', 0))}). The scale-down above is "
            "justified by the observed load, but if traffic returns to the planned "
            "peak this footprint will not hold: re-run `plan` with the observed "
            "traffic before treating the smaller shape as correctly sized.\n"
        )
    beyond = analysis.get("load_beyond_plan")
    if beyond:
        # The report header already flags "observed load far above the planning
        # assumption", yet the tail would still say "No action needed. Current
        # deployment is within acceptable parameters." — the conclusion
        # contradicts the adjacent evidence: the plan's replicas/headroom/
        # latency were computed from a rate 30x smaller, and "no action" only
        # means this telemetry does not justify a config change, not that the
        # deployment was correctly sized. With actions this cycle, "No
        # configuration change is justified" must not be said either —
        # Recommended Actions lists a change right above; nor may it be framed
        # as merely a memory fallback, since the scale-up itself was computed on
        # the same stale baseline.
        if has_actions:
            conclusion = (
                "Any action listed above is computed on top of this stale baseline, "
                "so it does not substitute for re-sizing the deployment. Re-run "
                "`plan` with traffic that matches the observed rate before treating "
                "the deployment as correctly sized. "
            )
        else:
            conclusion = (
                "No configuration change is justified by this telemetry, but re-run "
                "`plan` with traffic that matches the observed rate before treating "
                "the deployment as correctly sized. "
            )
        # planned_avg_rps is an optional field (schema default None): when the
        # plan only declares a peak, `{None:.2f}` raises TypeError and reconcile
        # dies with a bare traceback. The same paragraph at the report head
        # already handles "avg may be None"; this one must be consistent.
        planned_avg = beyond.get("planned_avg_rps")
        planned_avg_text = (
            f" (avg {format_rate(planned_avg)} req/s)" if planned_avg is not None else ""
        )
        notes.append(
            f"**Plan input is out of date ({format_number(float(beyond.get('ratio', 0)))}× the planned "
            f"peak).** Telemetry peaks at {format_rate(beyond.get('observed_peak_rps', 0))} "
            f"req/s while this plan was sized for "
            f"{format_rate(beyond.get('planned_peak_rps', 0))} req/s{planned_avg_text}, so the "
            "replica count, "
            "capacity headroom and latency estimates in this report describe a much "
            "smaller workload. " + conclusion + "This is not a statement that the "
            "deployment is healthy.\n"
        )
    over = analysis.get("plan_over_capacity")
    if over:
        notes.append(
            f"**The plan requires {over.get('footprint', 0)} GPUs but the limit is "
            f"{over.get('limit_value', 0)} ({over.get('limit_name')}).** "
            f"{over.get('replicas', 0)} replicas × {over.get('gpus_per_replica', 0)} "
            "GPUs per replica already exceed what the cluster/budget allows, so the "
            "scale-up and scale-down headroom computed in this report starts from a "
            "baseline that cannot be satisfied. Healthy telemetry does not make this "
            "plan deployable: fix the plan or raise the limit first. This is not a "
            "statement that the deployment is healthy.\n"
        )
    rising = analysis.get("kv_high_rising")
    if rising:
        # The latest window crossed the high watermark but the average has not
        # reached "sustained high": no dtype switch (that judgment is about
        # sustained occupancy), and "within acceptable parameters" must never be
        # emitted — the max on the same screen already crossed the line.
        notes.append(
            f"**KV cache utilization crossed the high watermark in the latest "
            f"window ({format_percent(rising.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}) but not yet on average "
            f"({format_percent(rising.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)} over {rising.get('windows', 0)} "
            f"window(s), consecutive streak above it: "
            f"{rising.get('windows_above_high', 0)} window(s)).** "
            "Switching KV dtype is only recommended once the pressure is sustained, "
            "so no automated change is made this cycle — but do not read this as a "
            "clean bill of health: KV is climbing toward the critical "
            "threshold, so watch the next windows and be ready to lower "
            "max_num_seqs or move to a larger-memory pool. This is not a statement "
            "that the deployment is healthy.\n"
        )
    rising_error = analysis.get("error_rate_rising")
    if rising_error:
        # The average window "fails right now" out of existence: with 20 windows
        # where the latest fails at 60% and the rest are clean, the average is
        # 3%, under the 5% threshold, and the report only printed avg and
        # "acceptable".
        notes.append(
            f"**Error rate spiked in the latest window "
            f"({format_percent(rising_error.get('latest_error_rate', 0), reference=rising_error.get('threshold', 0))}, above the "
            f"{format_percent(rising_error.get('threshold', 0))} health threshold) while the "
            f"{rising_error.get('windows', 0)}-window average stays at "
            f"{format_percent(rising_error.get('avg_error_rate', 0), reference=rising_error.get('threshold', 0))} ("
            f"consecutive streak above the threshold: "
            f"{rising_error.get('windows_above', 0)} window(s)).** "
            "Averaging historically clean windows must not be read as "
            "a healthy deployment: requests are failing right now, so check the "
            "latest window's upstream/application logs before trusting the rest of "
            "this report. This is not a statement that the deployment is healthy.\n"
        )
    historical_oom = analysis.get("oom_historical")
    if historical_oom:
        # Cumulative all-time OOMs get treated as "happening now" and trigger a
        # pool move (needs restart); conversely, merely dropping the action
        # without disclosure puts "OOMed 2 times earlier" and "within acceptable
        # range" on the same screen. Both mislead, hence "no config change +
        # explicit timing".
        notes.append(
            f"**OOM events occurred earlier in this window set "
            f"({historical_oom.get('total_events', 0)} events, most recently "
            f"{historical_oom.get('windows_since_last_oom', 0)} windows ago), but "
            f"none in the last {historical_oom.get('recent_window_count', 0)} "
            "windows.** The deployment is not changed on that basis — a GPU pool "
            "move needs a restart and the recent windows show no OOM — but the "
            "earlier events are not explained by the current windows either: "
            "confirm the trigger (request burst, batch size, cache growth) was "
            "actually resolved before treating the deployment as healthy.\n"
        )
    # Confirmed latency violation + this cycle's action does not address it
    # (after OOM bottoms out only a KV dtype switch / pool move is possible;
    # cost signals want scale-down): the dropped candidate actions' reasons
    # contain the streak; staying silent about it would let readers take the
    # dtype switch or scale-down as the resolution of the latency problem.
    for key, metric in (
        ("unaddressed_ttft_violations", "TTFT"),
        ("unaddressed_itl_violations", "ITL"),
    ):
        unaddressed = analysis.get(key)
        if not unaddressed:
            continue
        head = (
            f"**{metric} SLO violated for {unaddressed.get('windows', 0)} "
            f"consecutive window(s) (latest {format_number(unaddressed.get('latest_ms', 0), reference=unaddressed.get('threshold_ms', 0))}ms "
            f"vs the {format_number(unaddressed.get('threshold_ms', 0))}ms limit), and this "
            f"cycle's action (`{unaddressed.get('action', '')}`) "
        )
        if unaddressed.get("mitigating"):
            # The action incidentally reduces queueing (lower batch / more
            # replicas) but its tier was chosen for another signal: 64→48 was
            # computed against the KV watermark and has nothing to do with the
            # 1600ms→800ms target.
            notes.append(
                head
                + "was not sized for it.** The action reduces queueing, but it was "
                "selected for another signal, so this breach cannot be considered "
                "handled: re-check the metric after the action lands and keep a "
                "dedicated action for it on the table.\n"
            )
            continue
        notes.append(
            head
            + "does not address it.** The action above relieves memory pressure / "
            "cost rather than the queueing delay behind this violation, so the "
            "latency breach is still open: re-check the metric after the action "
            "lands and plan the capacity change it needs. This is not a statement "
            "that the deployment is healthy.\n"
        )
    # A signal appeared with no corresponding action: both below-threshold
    # (observation continues) and at-threshold-but-suppressed cases must be
    # disclosed — only the cooldown suppresses actions (``SafeguardEngine.is_allowed``
    # has just two rules, cooldown and one-action-per-cycle; high error rate only
    # adds a note and never blocks). In the latter case the streak count exists
    # only inside the dropped action.reason; without disclosure here readers
    # cannot even see how long the violation has lasted.
    for key, metric, need in (
        ("pending_ttft_violations", "TTFT", 3),
        ("pending_itl_violations", "ITL", 3),
    ):
        windows_seen = analysis.get(key, 0)
        if not windows_seen:
            continue
        if windows_seen >= need:
            if analysis.get("cooldown_blocked"):
                # The cooldown is the only suppression source this cycle, and
                # the previous paragraph already stated "which suggestion was
                # suppressed and why": writing the cause as unknown (or omitting
                # it) here forces readers to stitch the two paragraphs together
                # themselves, or to chase a gate that does not exist.
                blocked = analysis.get("cooldown_blocked_action") or {}
                # The suppressed action may have been triggered by another
                # signal (e.g. TTFT lowering concurrency while ITL also violates
                # in the same cycle): calling it "the change this breach needs"
                # would mis-attribute it, making readers believe lower
                # concurrency already covered ITL (when GPUs saturate, the real
                # need is scale-out).
                if blocked.get("origin") == metric.lower():
                    target = (
                        blocked.get("to_value")
                        if blocked.get("to_value") != ""
                        else "a target that requires manual selection"
                    )
                    detail = (
                        f" The change this breach needs is the suppressed suggestion "
                        f"above (`{blocked['action']}`, {blocked.get('field')} "
                        f"{blocked.get('from_value')} -> {target}); it is what the "
                        "cooldown is holding back and it is re-evaluated once the "
                        "cooldown ends."
                    )
                    notes.append(
                        f"**{metric} SLO violated for {windows_seen} consecutive "
                        f"window(s) (at or above the {need}-window confirmation "
                        "threshold); the suggested change is held by the post-action "
                        f"cooldown, so no action was made this cycle.**{detail} This is "
                        "not a statement that the deployment is healthy.\n"
                    )
                else:
                    detail = ""
                    if blocked.get("action"):
                        target = (
                            blocked.get("to_value")
                            if blocked.get("to_value") != ""
                            else "a target that requires manual selection"
                        )
                        detail = (
                            f" The suppressed suggestion above (`{blocked['action']}`, "
                            f"{blocked.get('field')} {blocked.get('from_value')} -> "
                            f"{target}) was generated for another signal, not for this "
                            "breach, and will be re-evaluated once the cooldown ends."
                        )
                    notes.append(
                        f"**{metric} SLO violated for {windows_seen} consecutive "
                        f"window(s) (at or above the {need}-window confirmation "
                        "threshold); no action sized for this breach was emitted this "
                        "cycle, and the candidates raised were held by the post-action "
                        f"cooldown.**{detail} This is not a statement that the "
                        "deployment is healthy.\n"
                    )
                continue
            notes.append(
                f"**{metric} SLO violated for {windows_seen} consecutive "
                f"window(s) (at or above the {need}-window confirmation "
                "threshold), but no action was made this cycle.** This is not "
                "a statement that the deployment is healthy.\n"
            )
        else:
            notes.append(
                f"**{metric} SLO violated for {windows_seen} consecutive "
                f"window(s), below the {need}-window confirmation threshold.** "
                "No action this cycle — observation continues. This is not a "
                "statement that the deployment is healthy.\n"
            )
    # Single replica cannot scale down / scale-down blocked by KV projection
    # already have dedicated entries above; adding another "may be blocked by
    # cooldown, error-rate gate or KV projection" would be redundant and would
    # exclude the real causes (already 1 replica / KV projection over budget)
    # from the guess list, actively misleading diagnosis.
    low_util_explained = bool(
        analysis.get("low_util_unactionable") or analysis.get("low_util_blocked_by_kv")
    )
    pending_low = 0 if low_util_explained else analysis.get("pending_low_util_windows", 0)
    if pending_low >= 5:
        if analysis.get("low_util_deferred_for_scaling"):
            notes.append(
                f"**GPU utilization low for {pending_low} consecutive window(s) "
                f"(at or above the 5-window confirmation threshold); no scale-down "
                "was proposed this cycle because a scale-up direction signal was "
                "raised alongside it.** This is not a statement that the "
                "deployment is healthy.\n"
            )
        else:
            notes.append(
                f"**GPU utilization low for {pending_low} consecutive window(s) "
                f"(at or above the 5-window confirmation threshold), but no "
                "scale-down was made this cycle.** This is not a statement that "
                "the deployment is healthy.\n"
            )
    elif pending_low:
        notes.append(
            f"**GPU utilization low for {pending_low} consecutive window(s), "
            "below the 5-window confirmation threshold.** No scale-down this "
            "cycle — observation continues. This is not a statement that the "
            "deployment is healthy.\n"
        )
    blocked_predictive = _predictive_scale_up_blocked_note(analysis)
    if blocked_predictive:
        notes.append(blocked_predictive)
    return notes


def _format_change(action: ReconcileAction) -> str:
    """Format the action's change description.

    ``change_gpu_pool`` leaves to_value empty because the target pool requires
    manual selection; writing ``to `` directly would render as a seemingly
    broken "from A to (empty)", so explain that manual selection is needed
    instead.
    """
    if action.to_value == "" and action.from_value != "":
        return (
            f"- **Change**: `{action.field}` move away from `{action.from_value}` "
            "(target requires manual selection)"
        )
    return (
        f"- **Change**: `{action.field}` from `{action.from_value}` to `{action.to_value}`"
    )
