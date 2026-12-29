"""Terminal summary rendering helpers for the CLI.

Split out of :mod:`autopilot.cli` so command wiring stays separate from the
many independent caution notes echoed after a reconcile cycle.
"""

import click

from autopilot.formatting import format_number, format_percent, format_rate
from autopilot.reconciler.decision_engine import (
    CONSECUTIVE_WINDOWS_SCALE_DOWN,
    CONSECUTIVE_WINDOWS_SCALE_UP,
    ERROR_RATE_HEALTH_THRESHOLD,
    KV_CACHE_HIGH_THRESHOLD,
    has_active_memory_pressure,
)
from autopilot.reporter.plan_reporter import confidence_level
from autopilot.reporter.reconcile_reporter import UNRESOLVED_SIGNAL_KEYS

#: Confidence tier → description of the profile provenance in the terminal
#: summary (same criteria as the report's Confidence section)
_CONFIDENCE_NOTES = {
    "exact": "exact profile match on GPU, backend, precision and TP",
    "interpolated": "profile interpolated/extrapolated from measured tiers on the same GPU",
    "scaled": "profile scaled from measured values on another GPU type with a conservative factor",
    "default": "no calibrated profile available; estimates use conservative defaults",
}

# English explanation of reconcile threshold sources (matching the
# analysis_summary.slo_source values)
_SLO_SOURCE_TEXT = {
    "explicit": "explicit --slo file",
    "snapshot": "plan snapshot (deployment_plan.yaml)",
    "default": "built-in default thresholds",
}

#: Per-field thresholds needing individual explanation → display name
_THRESHOLD_LABELS = {"p95_ttft_ms": "p95 TTFT", "p95_itl_ms": "p95 ITL"}

#: Chinese-phrase-free per-field threshold origins (appended in "inherited … 45ms" style)
_THRESHOLD_ORIGIN_TEXT = {
    "explicit": "this --slo file",
    "snapshot": "plan snapshot",
    "snapshot_assumed": "plan snapshot",
    "default": "built-in default threshold",
}

#: Source explanation for "nobody declared it, it is just a built-in default"
#: (appended inside "= 45ms (…)")
_THRESHOLD_ASSUMED_TEXT = {
    "snapshot_assumed": "built-in default inherited via the snapshot; slo.yaml never declared it",
    "default": "built-in default, never declared",
}

#: Source values meaning "actually a built-in default": violations judged on these may not hold at all
_ASSERTED_THRESHOLD_ORIGINS = ("snapshot_assumed", "default")

#: Explanation when reconcile_state.json yields no window (values from reconciler/state.py)
_STATE_IGNORED_TEXT = {
    "unreadable": "the file is not valid UTF-8 JSON; it may be truncated or written back in another encoding",
    "duplicate_key": "the JSON contains duplicate keys (parsing silently keeps the last value, so the real record cannot be determined)",
    "not_a_dict": "the JSON top level is not an object",
    "missing_field": "the last_action_window field is missing",
    "invalid_window": "last_action_window is not an integer",
    "window_mismatch": "it was written for a different observation-window width",
}


def _inherited_threshold_note(summary: dict) -> tuple[str, bool] | None:
    """Explain thresholds inherited from the snapshot/built-in defaults (rather than user-declared).

    Both cases need an explanation:
    - An explicit --slo only overrides the fields actually written in the file;
      the rest inherit from the plan snapshot (or built-in defaults with no
      snapshot). Printing only "source: explicit --slo file" in the terminal
      would present inherited values as user declarations: a file that only
      changes TTFT leaves ITL at the snapshot's 35ms while operators believe
      35ms was also specified in this run;
    - A threshold in the plan snapshot may itself be a built-in default (the
      plan stage already warned "slo.yaml does not declare P95 ITL"). In that
      case a terminal line "source: plan snapshot" would present the assumed
      value as a user-declared target.

    Returns:
        (note text, whether it is an "nobody declared it" built-in default) —
        when values come from built-in defaults the verdict's basis may not
        hold at all, so it must be emitted as a warning rather than a hint.
    """
    sources = summary.get("slo_threshold_sources") or {}
    thresholds = summary.get("slo_thresholds") or {}
    explicit = summary.get("slo_source") == "explicit"
    if not explicit and summary.get("slo_source") != "snapshot":
        return None
    inherited = []
    for key, label in _THRESHOLD_LABELS.items():
        origin = sources.get(key)
        value = thresholds.get(key)
        if origin is None or origin == "explicit" or value is None:
            continue
        # A threshold the user did declare (just omitted from --slo this time)
        # is unambiguous; explain the inheritance only in the --slo context.
        # Only values that are "actually built-in defaults" must be named.
        if origin == "snapshot" and not explicit:
            continue
        inherited.append((label, str(origin), value))
    if not inherited:
        return None
    if explicit:
        parts = [
            (
                f"{label} (inherited {_THRESHOLD_ORIGIN_TEXT[origin]}'s {value:g}ms)"
                if origin == "snapshot"
                else f"{label} = {value:g}ms ({_THRESHOLD_ASSUMED_TEXT.get(origin, 'unknown source')})"
            )
            for label, origin, value in inherited
        ]
        if any(origin in _ASSERTED_THRESHOLD_ORIGINS for _, origin, _ in inherited):
            # The inherited values were never written in slo.yaml either: it is
            # not a light "add it to --slo to override" — the plan stage itself
            # was selected against built-in defaults.
            tail = (
                ": the verdicts use the thresholds above, none declared in this "
                "file, and the ones marked as built-in defaults were never "
                "declared by anyone — complete slo.yaml first and re-run plan"
            )
        else:
            tail = (
                ": the verdicts use the inherited thresholds above, not declared "
                "in this file; write them explicitly in --slo to override"
            )
        note = "--slo file does not declare " + ", ".join(parts) + tail
    else:
        # The snapshot values are themselves built-in defaults; phrasing them
        # as "inherited from the plan snapshot's 45ms" would nest another "of"
        # layer and still fail to convey "nobody declared it", so the value and
        # provenance are placed side by side.
        parts = [
            f"{label} = {value:g}ms ({_THRESHOLD_ASSUMED_TEXT.get(origin, 'unknown source')})"
            for label, origin, value in inherited
        ]
        note = (
            "In the plan snapshot, " + ", ".join(parts) + ": these thresholds were "
            "never declared; the plan stage was selected against built-in defaults, "
            "so the violation verdicts may not hold either — complete slo.yaml and re-run"
        )
    assumed = any(
        origin in _ASSERTED_THRESHOLD_ORIGINS for _, origin, _ in inherited
    )
    return note, assumed


def _confidence_note(confidence: float) -> str:
    """Turn confidence into one actionable sentence.

    For non-exact matches append a verification suggestion: when the terminal
    only shows a score, 1.0 and 0.3 look equally authoritative, while the latter
    means the latency/capacity estimates may be off by multiples — ordering
    hardware directly on it can buy the wrong card count.
    """
    level = confidence_level(confidence)
    note = _CONFIDENCE_NOTES[level]
    if level != "exact":
        note += "; see the Confidence section of the decision report for the estimation basis, and validate on the target GPU before rollout"
    return note



def _has_unresolved_non_error_signal(summary: dict) -> bool:
    """Besides error rate, whether any unresolved latency/capacity-class signal remains.

    Must match ``reconcile_reporter._has_unresolved_non_error_signal``: "latency
    metrics are normal" is a premise that only holds when no other signal
    exists. The key set is imported from the reporter's shared constant so the
    two lists cannot drift.
    """
    return bool(any(summary.get(k) for k in UNRESOLVED_SIGNAL_KEYS))



def _echo_cooldown_note(summary: dict) -> bool:
    noticed = False
    if summary.get("cooldown_blocked"):
        # Consistent with decision_log's disclosure: state what the suppressed
        # suggestion was, so operators can judge whether to apply the same
        # change manually ahead of schedule.
        blocked = summary.get("cooldown_blocked_action")
        detail = ""
        if isinstance(blocked, dict) and blocked.get("action"):
            # change_gpu_pool's target pool is empty pending manual selection;
            # concatenating to_value directly renders a bare "-> " arrow, so
            # add "the target pool requires manual selection" to match the
            # main path.
            if blocked.get("to_value") == "" and blocked.get("from_value") != "":
                detail = (
                    f" (suppressed suggestion: {blocked['action']}, "
                    f"{blocked.get('field')} {blocked.get('from_value')} -> "
                    "(target pool requires manual selection))"
                )
            else:
                detail = (
                    f" (suppressed suggestion: {blocked['action']}, "
                    f"{blocked.get('field')} {blocked.get('from_value')} -> "
                    f"{blocked.get('to_value')})"
                )
            # Write the trigger reason with the same wording as decision_log:
            # OOM has no pending_* fallback disclosure, and saying only "a
            # signal was suppressed" leaves operators unable to tell whether
            # it was OOM or an ordinary scale-down.
            if blocked.get("reason"):
                detail += f" (trigger: {blocked['reason']})"
        click.echo(
            "A signal requiring adjustment was detected, but the post-action cooldown is still active: no operation this cycle, "
            f"will retry in a later cycle.{detail}"
        )
        noticed = True
    return noticed


def _echo_error_notes(summary: dict, has_actions: bool) -> bool:
    noticed = False
    if summary.get("error_rate_elevated"):
        err = summary.get("errors", {}).get("avg_error_rate", 0)
        if has_actions:
            click.echo(
                f"⚠️ Elevated error rate (mean {format_percent(err, reference=ERROR_RATE_HEALTH_THRESHOLD)}): this cycle's actions only address the triggered configuration/SLO signals and "
                "do not fix failing requests; investigate the application/upstream layer."
            )
        elif _has_unresolved_non_error_signal(summary):
            # Latency/capacity signals also exist this cycle (cooldown
            # suppression, below-threshold violations, capacity risks with no
            # automated remedy): "latency metrics are normal" cannot be claimed,
            # or it would contradict the immediately following "TTFT violated
            # for N consecutive windows".
            click.echo(
                f"⚠️ Elevated error rate (mean {format_percent(err, reference=ERROR_RATE_HEALTH_THRESHOLD)}): latency/capacity signals are also not fully resolved, "
                "and no automated configuration action is recommended; investigate the application/upstream layer."
            )
        else:
            click.echo(
                "Latency metrics are normal but the error rate is elevated: no automated configuration action is recommended; investigate the application/upstream layer."
            )
        noticed = True
    historical_oom = summary.get("oom_historical")
    if historical_oom:
        # Cumulative all-time OOMs once triggered a pool move (needs restart)
        # from a dozen windows ago; dropping the action without disclosure
        # puts "OOM events: 2" and "within acceptable range" on the same
        # screen. Both mislead.
        click.echo(
            f"⚠️ OOM events occurred earlier in this batch of windows ({historical_oom.get('total_events', 0)} in total, "
            f"most recently {historical_oom.get('windows_since_last_oom', 0)} windows ago), "
            f"but the last {historical_oom.get('recent_window_count', 0)} windows had none: "
            "no config change is made on that basis (a pool move needs restart and there were no recent OOMs), "
            "but these OOMs are also not explained by the current windows — confirm whether the trigger "
            "(traffic burst / batch size / cache growth) is truly resolved before calling the deployment healthy."
        )
        noticed = True
    rising_error = summary.get("error_rate_rising")
    if rising_error:
        # The average windowed away the failure happening right now: with 20
        # windows where the latest fails at 60% and the rest clean, the average is
        # 3%, under the 5% threshold, and the terminal previously printed only
        # "No adjustment needed: the current deployment is within acceptable parameters".
        click.echo(
            f"⚠️ The latest window's error rate {format_percent(rising_error.get('latest_error_rate', 0), reference=rising_error.get('threshold', 0))} already exceeds the "
            f"{format_percent(rising_error.get('threshold', 0))} health threshold, but the "
            f"{rising_error.get('windows', 0)}-window average is only "
            f"{format_percent(rising_error.get('avg_error_rate', 0), reference=rising_error.get('threshold', 0))}"
            f" ({rising_error.get('windows', 0)} windows total, "
            f"{rising_error.get('windows_above', 0)} consecutive above the threshold up to the latest): clean historical windows "
            "averaged away the ongoing failure; do not conclude the deployment is healthy — check the latest window's "
            "upstream/application logs first."
        )
        noticed = True
    return noticed


def _echo_kv_unactionable_note(summary: dict) -> bool:
    noticed = False
    if summary.get("kv_high_unactionable"):
        kv_avg = summary.get("kv_cache_utilization", {}).get("avg", 0)
        # "Scale out" first requires checking how many cards remain in the pool:
        # when the plan exactly fills the pool capacity, the "pool capacity N
        # GPUs" above contradicts "manually evaluate scale-out" — one more
        # replica needs TP × PP cards, and the pool has none.
        footprint = summary.get("gpu_footprint") or {}
        spare = footprint.get("spare")
        per_replica = footprint.get("gpus_per_replica")
        if spare is None or per_replica is None:
            remedy = "If needed, manually evaluate scaling out or moving to a larger-memory GPU pool."
        elif spare >= per_replica:
            remedy = (
                f"{spare} cards remain idle in the pool; one more replica needs {per_replica}, "
                "so scaling out or moving to a larger-memory pool both work."
            )
        else:
            remedy = (
                f"scaling out is currently infeasible: this deployment already holds "
                f"{footprint.get('used', 0)} of the pool's "
                f"{footprint.get('capacity', 0)} cards, and one more replica needs "
                f"{per_replica} — the only lever today is a larger-memory pool (or expand the pool first)."
            )
        click.echo(
            f"⚠️ KV cache utilization is persistently high (mean {format_percent(kv_avg, reference=KV_CACHE_HIGH_THRESHOLD)}), but the effective KV dtype "
            "is already the lowest-overhead option and no automated remedy exists: watch capacity risk. " + remedy
        )
        noticed = True
    return noticed


def _echo_quality_blocked_note(summary: dict) -> bool:
    noticed = False
    quality_blocked = summary.get("kv_dtype_quality_blocked")
    if quality_blocked:
        # fp8 eliminated by the quality constraint on the plan side is also not
        # switched here: disclose that it was blocked, otherwise high KV shows
        # no hint at all and gets misread as healthy.
        click.echo(
            f"⚠️ KV cache utilization is persistently high, but switching to fp8 is blocked by the quality constraint in slo.yaml: "
            f"the declared minimum_quality_retention "
            f"({quality_blocked.get('minimum_quality_retention', 0)}) is stricter than the combined quality retention "
            "after switching to fp8 KV (weight precision × KV dtype, "
            f"{quality_blocked.get('fp8_quality_retention', 0)}), "
            "so no dtype is switched this cycle: watch capacity risk; if memory pressure matters more than this quality loss, "
            "relax the constraint or manually move to a larger-memory GPU pool."
        )
        noticed = True
    return noticed


def _echo_kv_rising_note(summary: dict) -> bool:
    noticed = False
    rising = summary.get("kv_high_rising")
    if rising:
        # The latest window crossed the line while the average has not: no dtype
        # switch, but "acceptable" must never be said either.
        click.echo(
            f"⚠️ The latest window's KV cache utilization {format_percent(rising.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)} has crossed"
            f" the high watermark, but the mean {format_percent(rising.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}"
            f" ({rising.get('windows', 0)} windows total, "
            f"{rising.get('windows_above_high', 0)} consecutive above the line up to the latest)"
            " is not yet a sustained high: no KV dtype switch this cycle, but this must not be read as healthy — "
            "KV is approaching the critical threshold, watch the next windows and be ready to lower max_num_seqs or move to a larger-memory pool."
        )
        noticed = True
    return noticed


def _echo_load_beyond_plan_note(summary: dict, has_actions: bool) -> bool:
    noticed = False
    beyond = summary.get("load_beyond_plan")
    if beyond:
        # The plan's replica count/capacity headroom/latency estimates are all
        # computed from traffic's rates. When the observed rate is 30x higher,
        # printing only "No adjustment needed: the current deployment is within
        # acceptable parameters" reframes "stale input" as "already tuned", and
        # operators holding that sentence will not re-run plan.
        # planned_avg_rps is optional (schema default None; hand-written or
        # trimmed plans often lack it): `{None:.2f}` raises TypeError and the
        # whole reconcile dies with a bare traceback.
        planned_avg = beyond.get("planned_avg_rps")
        planned_avg_text = (
            f", mean {format_rate(planned_avg)} req/s" if planned_avg is not None else ""
        )
        click.echo(
            f"⚠️ Observed load far exceeds the planning assumption: telemetry peaks at "
            f"{format_rate(beyond.get('observed_peak_rps', 0))} req/s, while this plan was sized for "
            f"{format_rate(beyond.get('planned_peak_rps', 0))} req/s peak{planned_avg_text}, "
            f"a {format_number(float(beyond.get('ratio', 0)))}x difference — "
            "the replica count, capacity headroom and latency estimates in the report only hold for that smaller load: "
            + (
                # With actions in the same cycle (scale-out / OOM lowering
                # concurrency), "no config change this cycle" must not be said,
                # or "suggested action" and "no config change this cycle"
                # contradict each other on one screen; nor may it be framed as
                # only a memory fallback — scale-up itself was computed on the
                # same stale baseline.
                "the actions given this cycle are computed on this stale baseline and do not constitute a re-sizing, "
                if has_actions
                else "the 'no config change this cycle' statement means 'this telemetry is not a basis for changing the config', "
            )
            + "so re-run plan with traffic matching the measured rate before judging the sizing."
        )
        noticed = True
    return noticed


def _echo_plan_over_capacity_note(summary: dict) -> bool:
    noticed = False
    over = summary.get("plan_over_capacity")
    if over:
        # When the plan itself exceeds the GPU limit, subsequent scale-up/down
        # judgments all start from an unsatisfiable baseline; healthy rounds
        # previously printed only "the current deployment is within acceptable
        # parameters", hiding the contradiction between Replicas: 3 in the
        # report header and GPU Pool Capacity: 8 GPUs.
        limit_label = {
            "GPU budget": "SLO budget maximum_gpu_count",
            "pool capacity": "pool capacity gpu_pool_capacity",
        }.get(over.get("limit_name"), str(over.get("limit_name")))
        click.echo(
            f"⚠️ The current plan itself exceeds the GPU limit: "
            f"{over.get('replicas', 0)} replicas × {over.get('gpus_per_replica', 0)} GPUs each = "
            f"{over.get('footprint', 0)} GPUs, above the "
            f"{over.get('limit_value', 0)} GPUs of {limit_label} — "
            "the scale-up headroom and cost estimates in the report are built on this unsatisfiable baseline; "
            "fix the plan or adjust pool capacity/budget and re-run first."
        )
        noticed = True
    return noticed


def _echo_low_util_unactionable_note(summary: dict) -> bool:
    noticed = False
    if summary.get("low_util_unactionable"):
        # When memory pressure already exists this cycle, the main advice is
        # usually "move to a larger-memory pool" (OOM / high KV); suggesting
        # "move to a smaller pool to save money" at the same time yields two
        # opposite pool-move advices. Measured with 12 OOMs, 10% GPU utilization
        # and 1 replica, the CLI showed change_gpu_pool on one line and "move to
        # a smaller GPU pool" on the next, leaving operators no direction.
        memory_pressure = has_active_memory_pressure(summary)
        if memory_pressure:
            click.echo(
                "⚠️ GPU utilization is persistently low, but this cycle shows memory pressure (OOM or KV near its limit): "
                "moving to a smaller GPU pool is not advisable now; resolve the memory problem first and evaluate cost optimization afterwards."
            )
        elif summary.get("low_util_floor_replicas", 1) == 0:
            # minimum_replicas=0 was declared and the deployment already sits
            # at it: nothing left to scale down to.
            click.echo(
                "⚠️ GPU utilization is persistently low, but the deployment is already at the declared minimum of 0 replicas "
                "(scale-to-zero floor); there is nothing further to scale down."
            )
        else:
            click.echo(
                "⚠️ GPU utilization is persistently low, but the replica count is already at the scale-down floor (1) and "
                "cannot be scaled down further (declare `minimum_replicas: 0` in the SLO to enable scale-to-zero): "
                "for cost savings, manually evaluate moving to a smaller GPU pool."
            )
        noticed = True
    return noticed


def _echo_low_util_kv_blocked_note(summary: dict) -> bool:
    noticed = False
    blocked = summary.get("low_util_blocked_by_kv")
    if blocked:
        replicas = blocked.get("replicas", 0)
        if blocked.get("projected_kv") is None:
            click.echo(
                f"⚠️ GPU utilization has been low for {blocked.get('windows', 0)} consecutive windows, but KV cache has reached "
                f"{format_percent(blocked.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)} (mean "
                f"{format_percent(blocked.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}): "
                "scaling to 0 stops serving entirely. Resolve the memory pressure first."
            )
        else:
            click.echo(
                f"⚠️ GPU utilization has been low for {blocked.get('windows', 0)} consecutive windows, but KV cache has reached "
                f"{format_percent(blocked.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)} (mean "
                f"{format_percent(blocked.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}): "
                f"scaling down from {replicas} to "
                f"{blocked.get('target_replicas', max(replicas - 1, 1))} replica(s) would put about "
                f"{format_percent(blocked.get('projected_kv', 0))} of the KV budget on a single replica, so no scale-down this cycle. "
                "Lower max_num_seqs or move to a larger-memory pool first."
            )
        noticed = True
    return noticed


def _echo_scale_down_shortfall_note(summary: dict) -> bool:
    noticed = False
    shortfall = summary.get("scale_down_capacity_shortfall")
    if shortfall:
        # Scale-down cuts supply: with 21% headroom at planning time (just over
        # the 20% gate), halving the replicas turns the headroom under the same
        # planned load into −58%. The summary only said "GPU low, scale down",
        # presenting cost optimization as lossless; the projection after
        # execution and the review requirement must be spelled out.
        click.echo(
            f"⚠️ Scale-down would push the capacity headroom below the declared minimum: the plan was sized with "
            f"{shortfall.get('replicas', 0)} replicas at "
            f"{format_percent(shortfall.get('planned_headroom', 0), reference=shortfall.get('minimum_headroom', 0))} headroom (gate "
            f"{format_percent(shortfall.get('minimum_headroom', 0))}); under the current observed load, scaling down to "
            f"{shortfall.get('target_replicas', 0)} replicas leaves about "
            f"{format_percent(shortfall.get('projected_headroom', 0), reference=shortfall.get('minimum_headroom', 0))}. The scale-down is justified by the measured low load, "
            "but if traffic returns to the planned peak this configuration no longer holds: re-run plan with the measured rate first, then treat it as a correct sizing."
        )
        noticed = True
    # A confirmed latency violation + this cycle's actions do not address it:
    # actions are printed as usual, but they must not crowd out the latency breach.
    return noticed


def _echo_unaddressed_latency_notes(summary: dict) -> bool:
    noticed = False
    for key, metric in (
        ("unaddressed_ttft_violations", "TTFT"),
        ("unaddressed_itl_violations", "ITL"),
    ):
        unaddressed = summary.get(key) or {}
        if not unaddressed:
            continue
        elapsed = (
            f"violated the {metric} SLO for {unaddressed.get('windows', 0)} consecutive windows"
            f" (latest window {format_number(unaddressed.get('latest_ms', 0), reference=unaddressed.get('threshold_ms', 0))}ms > threshold "
            f"{format_number(unaddressed.get('threshold_ms', 0))}ms)"
        )
        if unaddressed.get("mitigating"):
            click.echo(
                f"⚠️ {elapsed}, but the {unaddressed.get('action', '')} suggested this cycle was not sized for this "
                "SLO (it serves another signal and only incidentally lowers queueing): re-test the "
                "metric after execution; a dedicated action may still be needed."
            )
        else:
            click.echo(
                f"⚠️ {elapsed}, but the {unaddressed.get('action', '')} suggested this cycle targets "
                "memory pressure/cost and does not address this latency violation: re-test latency after execution; capacity actions like scale-out/pool moves still need separate scheduling."
            )
        noticed = True
    # A signal appeared with no corresponding action: both below-threshold and
    # at-threshold-but-suppressed cases must be disclosed faithfully.
    return noticed


def _echo_pending_latency_notes(summary: dict) -> bool:
    noticed = False
    for key, metric, need in (
        ("pending_ttft_violations", "TTFT", CONSECUTIVE_WINDOWS_SCALE_UP),
        ("pending_itl_violations", "ITL", CONSECUTIVE_WINDOWS_SCALE_UP),
    ):
        windows_seen = summary.get(key, 0)
        if not windows_seen:
            continue
        if windows_seen >= need:
            # The only thing that suppresses a confirmed signal is the cooldown:
            # `SafeguardEngine.is_allowed` has just two rules, cooldown and
            # "one action per cycle"; a high error rate only adds a note and
            # never blocks actions.
            # The previous text here said "may be suppressed by the cooldown or
            # the error-rate gate": one problem is that it names a gate that
            # does not exist in the code; the other is that the same screen
            # already says "suppressed suggestion: scale_replicas… trigger: TTFT
            # SLO violated for 4 consecutive windows", turning a known answer
            # back into an open question for operators to chase.
            blocked = summary.get("cooldown_blocked_action") or {}
            if summary.get("cooldown_blocked") and blocked.get("origin") == metric.lower():
                detail = ""
                if blocked.get("action"):
                    target = (
                        blocked.get("to_value")
                        if blocked.get("to_value") != ""
                        else "(target pool requires manual selection)"
                    )
                    detail = (
                        f" (suppressed suggestion: {blocked['action']}, {blocked.get('field')} "
                        f"{blocked.get('from_value')} -> {target})"
                    )
                click.echo(
                    f"⚠️ Violated the {metric} SLO for {windows_seen} consecutive windows (reached the "
                    f"{need}-window confirmation threshold); the change that should have run is suppressed by the previous action's cooldown"
                    f"{detail}: it will be re-evaluated automatically after the cooldown ends, usually no manual action needed."
                )
            elif summary.get("cooldown_blocked"):
                detail = ""
                if blocked.get("action"):
                    target = (
                        blocked.get("to_value")
                        if blocked.get("to_value") != ""
                        else "(target pool requires manual selection)"
                    )
                    detail = (
                        f" (suppressed suggestion: {blocked['action']}, {blocked.get('field')} "
                        f"{blocked.get('from_value')} -> {target}, targeting another signal, "
                        f"not this {metric} violation)"
                    )
                click.echo(
                    f"⚠️ Violated the {metric} SLO for {windows_seen} consecutive windows (reached the "
                    f"{need}-window confirmation threshold), but this cycle produced no executable action targeting {metric}; "
                    f"this cycle's candidates were suppressed by the previous action's cooldown{detail}: they will be re-evaluated automatically after the cooldown ends, "
                    "and if the violation persists check the signals and guard records in decision_log."
                )
            else:
                click.echo(
                    f"⚠️ Violated the {metric} SLO for {windows_seen} consecutive windows (reached the "
                    f"{need}-window confirmation threshold), but no executable action was produced this cycle: check the signals and guard records in decision_log "
                    "before deciding whether to intervene manually."
                )
            noticed = True
        else:
            click.echo(
                f"⚠️ Violated the {metric} SLO for {windows_seen} consecutive windows, "
                f"below the {need}-window confirmation threshold: no operation this cycle, keep observing."
            )
            noticed = True
    # "Single replica cannot scale down" / "scale-down blocked by KV projection"
    # already have dedicated wording above; adding another line "may be blocked
    # by cooldown, error-rate gate or KV projection: check the cause" is both
    # redundant and excludes the real causes (already 1 replica / KV projection
    # over budget) from the guess list, actively misleading diagnosis.
    return noticed


def _echo_pending_low_util_note(summary: dict) -> bool:
    noticed = False
    low_util_explained = bool(
        summary.get("low_util_unactionable") or summary.get("low_util_blocked_by_kv")
    )
    pending_low = 0 if low_util_explained else summary.get("pending_low_util_windows", 0)
    if pending_low >= CONSECUTIVE_WINDOWS_SCALE_DOWN:
        blocked = summary.get("cooldown_blocked_action") or {}
        # The cooldown explains this cycle's no-scale-down only when the
        # suppressed suggestion was itself a scale-down; when something else
        # (e.g. a pool move) was suppressed, still prompt a manual check as an
        # unknown cause.
        cooldown_explains = bool(
            summary.get("cooldown_blocked")
            and blocked.get("action") == "scale_replicas"
            and blocked.get("to_value") != ""
            and int(blocked.get("to_value", 0))
            < int(blocked.get("from_value", 0) or 0)
        )
        if cooldown_explains:
            # The cause is known (the suppressed suggestion above already says
            # it is a scale-down triggered by low load): adding a guess list of
            # "maybe cooldown / error rate / projection" turns a known answer
            # back into an open question, sending operators on a pointless
            # manual check.
            click.echo(
                f"⚠️ GPU utilization has been low for {pending_low} consecutive windows (reached the "
                f"{CONSECUTIVE_WINDOWS_SCALE_DOWN}-window confirmation threshold), but this cycle is within the cooldown "
                "and no scale-down happened (see the suppressed suggestion above): it will be re-evaluated after the cooldown ends, usually no manual action needed."
            )
        else:
            # Only two cases remain, and neither should be a guess list (the
            # "error-rate gate" in particular does not exist in the code: a high
            # error rate only adds a note, never blocks actions):
            # - a scale-up-direction signal exists in the same cycle: the
            #   scale-down candidates were actively suppressed and not proposed
            #   (the cooldown only held that scale-up suggestion);
            # - something else was suppressed during the cooldown: all generated
            #   candidates were held by the cooldown;
            # - no candidates were generated at all: the reason is in
            #   decision_log, so point readers there.
            if summary.get("low_util_deferred_for_scaling"):
                click.echo(
                    f"⚠️ GPU utilization has been low for {pending_low} consecutive windows (reached the "
                    f"{CONSECUTIVE_WINDOWS_SCALE_DOWN}-window confirmation threshold), but a scale-up-direction signal exists this cycle "
                    "(see the suppressed suggestion above), so no scale-down was proposed alongside it: re-evaluation "
                    "follows after the cooldown ends, usually no manual action needed."
                )
            elif summary.get("cooldown_blocked"):
                click.echo(
                    f"⚠️ GPU utilization has been low for {pending_low} consecutive windows (reached the "
                    f"{CONSECUTIVE_WINDOWS_SCALE_DOWN}-window confirmation threshold), but this cycle is within the cooldown "
                    "and candidate suggestions were suppressed (see the suppressed suggestion above): "
                    "re-evaluation follows after the cooldown ends, usually no manual action needed."
                )
            else:
                click.echo(
                    f"⚠️ GPU utilization has been low for {pending_low} consecutive windows (reached the "
                    f"{CONSECUTIVE_WINDOWS_SCALE_DOWN}-window confirmation threshold), but no scale-down happened this cycle: "
                    "check the signals and guard records in decision_log before deciding whether to intervene manually."
                )
        noticed = True
    elif pending_low:
        click.echo(
            f"GPU utilization has been low for {pending_low} consecutive windows, "
            f"below the {CONSECUTIVE_WINDOWS_SCALE_DOWN}-window confirmation threshold: no scale-down this cycle, keep observing."
        )
        noticed = True
    return noticed


def _echo_unresolved_signals(summary: dict, has_actions: bool) -> bool:
    """Print every unresolved anomaly note; True when at least one was shown.

    The notes are mutually independent and can hold simultaneously, so all of
    them are printed and none is masked by actions emitted in the same cycle.
    """
    checks = (
        _echo_cooldown_note(summary),
        _echo_error_notes(summary, has_actions),
        _echo_kv_unactionable_note(summary),
        _echo_quality_blocked_note(summary),
        _echo_kv_rising_note(summary),
        _echo_load_beyond_plan_note(summary, has_actions),
        _echo_plan_over_capacity_note(summary),
        _echo_low_util_unactionable_note(summary),
        _echo_low_util_kv_blocked_note(summary),
        _echo_scale_down_shortfall_note(summary),
        _echo_unaddressed_latency_notes(summary),
        _echo_pending_latency_notes(summary),
        _echo_pending_low_util_note(summary),
    )
    if summary.get("itl_quality_unverified"):
        click.echo(
            "⚠️ ITL is unverified: recent windows contain missing or inter-chunk "
            "proxy timing; ITL SLO health is unknown and scale-down requires measured ITL."
        )
    zero_replica_status = summary.get("zero_replica_status")
    if zero_replica_status:
        click.echo(f"⚠️ Zero serving replicas. {zero_replica_status}")
    return bool(zero_replica_status or summary.get("itl_quality_unverified")) or any(checks)
