"""Reconcile report generator."""

from autopilot.formatting import format_number, format_percent, format_rate
from autopilot.models.slo import DEFAULT_P95_ITL_MS, DEFAULT_P95_TTFT_MS
from autopilot.models.telemetry import ReconcileResult
from autopilot.reconciler.analyzer import MIN_TREND_SAMPLES
from autopilot.reporter.reconcile_notes import (  # noqa: F401
    UNRESOLVED_SIGNAL_KEYS,
    _format_change,
    _has_unresolved_non_error_signal,
    _predictive_scale_up_blocked_note,
    _unresolved_notes,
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
                + (
                    f" (measured windows only: {itl['measured_windows']})"
                    if 'measured_windows' in itl else ""
                )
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
