"""Reconcile workflow: load plan/telemetry, decide actions and write artifacts."""

import json
import logging
from hashlib import sha256

from autopilot.loader import load_deployment_plan_document, load_slo, load_telemetry
from autopilot.models import ReconcileResult
from autopilot.models.slo import (
    DEFAULT_P95_ITL_MS,
    DEFAULT_P95_TTFT_MS,
    SloConstraints,
)
from autopilot.reconciler.analyzer import analyze_telemetry
from autopilot.reconciler.decision_engine import (
    FORECAST_DAMPING_FACTOR,
    SCALE_DOWN_DAMPING_FACTOR,
    decide_actions,
    dedupe_same_window,
    is_error_rate_elevated,
    resolve_damping_factor,
    resolve_forecast_horizon_windows,
    resolve_forecast_period_windows,
    resolve_headroom_threshold,
)
from autopilot.reconciler.safeguards import SafeguardEngine
from autopilot.reconciler.state import (
    WINDOW_SECONDS,
    load_state,
    save_last_action_window,
    window_index,
)
from autopilot.reporter.metrics_exporter import generate_metrics
from autopilot.reporter.reconcile_reporter import generate_reconcile_report
from autopilot.workflows.common import (
    _atomic_write_text,
    _parse_plan_assumed_constraints,
    _parse_plan_slo_snapshot,
    _prepare_output_dir,
)

logger = logging.getLogger(__name__)


def reconcile_workflow(
    plan_path: str,
    telemetry_path: str,
    output_dir: str,
    slo_path: str | None = None,
    window_seconds: int = WINDOW_SECONDS,
    cooldown_windows: int = 3,
    cost_mode: str = "balanced",
    headroom_threshold: float | None = None,
    forecast_period_windows: int | None = None,
    forecast_horizon_windows: int | None = None,
    scale_down_damping_factor: float | None = None,
    forecast_damping_factor: float | None = None,
) -> ReconcileResult:
    """Run the full reconcile workflow.

    Args:
        slo_path: explicitly specify the SLO file; by default, try reading the
            SLO snapshot from the plan first, then fall back to built-in
            conservative defaults.
        window_seconds: observation window width (seconds) used by the
            telemetry timestamps (default 300s; pass the matching width when
            the telemetry is emitted on a shorter cadence).
        cooldown_windows: number of windows after an action during which further
            actions are suppressed (default 3).
        cost_mode: policy cost profile (``balanced`` or ``cost_saver``).
        headroom_threshold: optional explicit GPU-utilization threshold
            (0.65-0.85) overriding the profile's default for headroom scaling.
        forecast_period_windows: opt-in seasonal feed-forward period in
            windows (>= 2); omitted/None disables forecast sizing.
        forecast_horizon_windows: optional forecast lookahead in windows
            (>= 1); point this at ceil(cold_start / window_seconds), omitted
            keeps the one-window lookahead.
        scale_down_damping_factor: fraction in [0, 1] limiting scale-down
            steps to max(1, ceil(gap * factor)); 1 disables damping, 0 caps
            each scale-down at one replica (default 0.5).
        forecast_damping_factor: fraction in [0, 1] limiting forecast
            scale-up steps the same way (default 0.5); safety-driven reactive
            scale-ups are never damped.
    """
    if window_seconds <= 0:
        raise ValueError(f"window_seconds must be positive, got {window_seconds}")
    if cooldown_windows < 0:
        raise ValueError(
            f"cooldown_windows must be non-negative, got {cooldown_windows}"
        )
    # Fail fast on invalid cost controls before reading plan/telemetry/state files.
    resolve_headroom_threshold(cost_mode, headroom_threshold)
    forecast_period_windows = resolve_forecast_period_windows(forecast_period_windows)
    forecast_horizon_windows = resolve_forecast_horizon_windows(
        forecast_horizon_windows
    )
    resolved_scale_down_damping = resolve_damping_factor(
        scale_down_damping_factor,
        name="scale_down_damping_factor",
        default=SCALE_DOWN_DAMPING_FACTOR,
    )
    resolved_forecast_damping = resolve_damping_factor(
        forecast_damping_factor,
        name="forecast_damping_factor",
        default=FORECAST_DAMPING_FACTOR,
    )
    # 1. Load inputs
    current_plan, plan_data, plan_bytes = load_deployment_plan_document(plan_path)
    telemetry = load_telemetry(telemetry_path)
    telemetry, duplicate_windows = dedupe_same_window(telemetry, window_seconds)

    constraints, slo_source, threshold_sources = _resolve_slo_constraints(
        plan_data, slo_path
    )
    # 2. Analyze telemetry
    analysis = analyze_telemetry(telemetry, window_seconds)
    analysis["control_cadence"] = {
        "window_seconds": window_seconds,
        "cooldown_windows": cooldown_windows,
        "cost_mode": cost_mode,
        "headroom_threshold": headroom_threshold,
        "forecast_period_windows": forecast_period_windows,
        "forecast_horizon_windows": forecast_horizon_windows,
        "scale_down_damping_factor": resolved_scale_down_damping,
        "forecast_damping_factor": resolved_forecast_damping,
    }
    # Record the threshold source: with neither an explicit --slo nor a plan
    # snapshot, the built-in defaults (800/45ms) are used silently. If the real
    # deployment SLO is looser (e.g. 2000ms), normal windows would be misjudged
    # as violations with wrong scaling advice. The output layer therefore
    # explicitly declares "thresholds from built-in defaults" for human review.
    analysis["slo_source"] = slo_source
    # The actually effective thresholds must be written into the artifact
    # together with their source: decision_log.md contains judgments like
    # "TTFT SLO violated for 3 consecutive windows", but without the thresholds
    # there is no way to review them - the same telemetry yields opposite
    # conclusions under a snapshot of 800ms versus an explicit --slo of 2000ms.
    analysis["slo_thresholds"] = {
        "p95_ttft_ms": constraints.p95_ttft_ms
        if constraints
        else DEFAULT_P95_TTFT_MS,
        "p95_itl_ms": constraints.p95_itl_ms if constraints else DEFAULT_P95_ITL_MS,
    }
    # Per-field sources: an explicit --slo only overrides the fields it writes;
    # the rest inherit the snapshot/built-in defaults. Writing only the overall
    # source "explicit --slo file" disguises inherited assumed values as
    # user-declared ones, leaving operators unable to judge whether a given
    # threshold should actually be followed.
    if threshold_sources:
        analysis["slo_threshold_sources"] = threshold_sources
    # Disclose duplicate rows in the same window honestly when merged: the
    # observations counted in "consecutive windows" become fewer, and operators
    # need the actual number of evidence windows, not the raw row count.
    if duplicate_windows:
        analysis["duplicate_windows_merged"] = duplicate_windows

    output = _prepare_output_dir(output_dir)
    safeguard, current_window, last_action_window = _load_cross_cycle_safeguard(
        output, window_seconds, telemetry, analysis, cooldown_windows
    )
    # 4. Decide
    actions = decide_actions(
        plan=current_plan,
        telemetry=telemetry,
        analysis=analysis,
        constraints=constraints,
        safeguard=safeguard,
        window_seconds=window_seconds,
        cost_mode=cost_mode,
        headroom_threshold=headroom_threshold,
        forecast_period_windows=forecast_period_windows,
        forecast_horizon_windows=forecast_horizon_windows,
        scale_down_damping_factor=resolved_scale_down_damping,
        forecast_damping_factor=resolved_forecast_damping,
    )
    _record_blocked_and_error_flags(analysis, actions, safeguard)
    logger.info(
        "Reconcile complete: windows=%d, last action window=%s, current window=%d, actions=%d",
        len(telemetry),
        last_action_window,
        current_window,
        len(actions),
    )
    result = ReconcileResult(
        actions=actions,
        analysis_summary=analysis,
        current_plan=current_plan.model_dump(),
    )

    _write_reconcile_artifacts(
        output, result, actions, analysis, current_plan, telemetry, current_window,
        window_seconds, sha256(plan_bytes).hexdigest(),
    )
    return result


def _resolve_slo_constraints(plan_data: dict, slo_path: str | None):
    # SLO thresholds: explicit file > plan snapshot > built-in defaults,
    # merged **field by field**. An earlier implementation replaced wholesale
    # whenever --slo was given: a file writing only ``p95_ttft_ms`` would
    # silently revert the other thresholds to built-in defaults (e.g. ITL
    # 45ms), even though the plan snapshot carried 35ms. So the same telemetry
    # could, due to a partial override that only changed TTFT, judge a real ITL
    # violation as "acceptable", with artifacts writing only "source: explicit
    # --slo file", leaving no way to see that ITL was an assumed value.
    snapshot = _parse_plan_slo_snapshot(plan_data)
    # Which thresholds in the snapshot were "not written in slo.yaml, took the
    # built-in default": they were merely carried over verbatim by the
    # snapshot, not user-declared targets. Old plan artifacts lack this key ->
    # empty set, falling back to the old interpretation of "snapshot is
    # declaration". When the snapshot is missing/corrupted, the fallback is the
    # built-in default and there are no "defaults carried over from the
    # snapshot"; attributing the leftover slo_assumed_constraints to the
    # snapshot would then emit a false "inherited from plan snapshot" provenance.
    assumed_in_snapshot = (
        _parse_plan_assumed_constraints(plan_data) if snapshot is not None else set()
    )
    inherited_from = "snapshot" if snapshot is not None else "default"
    constraints: SloConstraints | None = snapshot.constraints if snapshot else None
    slo_source = "default"
    threshold_sources: dict[str, str] = {}
    if slo_path:
        explicit = load_slo(slo_path).constraints
        overrides = {
            name: getattr(explicit, name) for name in explicit.model_fields_set
        }
        base = constraints if constraints is not None else SloConstraints()
        constraints = base.model_copy(update=overrides)
        slo_source = "explicit"
        threshold_sources = {
            name: (
                "explicit"
                if name in overrides
                else ("snapshot_assumed" if name in assumed_in_snapshot else inherited_from)
            )
            for name in type(constraints).model_fields
        }
    elif constraints is not None:
        slo_source = "snapshot"
        threshold_sources = {
            name: ("snapshot_assumed" if name in assumed_in_snapshot else "snapshot")
            for name in type(constraints).model_fields
        }
    # With neither --slo nor a snapshot, constraints stay None: no
    # user-declared SLO exists, and defaults such as
    # minimum_capacity_headroom / maximum_gpu_count must not be introduced out
    # of thin air into the decision (it would turn "no GPU budget" into "a
    # budget of 16 GPUs").

    return constraints, slo_source, threshold_sources


def _load_cross_cycle_safeguard(
    output, window_seconds: int, telemetry, analysis: dict, cooldown_windows: int
) -> tuple[SafeguardEngine, int, int | None]:
    # 3. Cross-cycle state: backfill the last action window to implement cooldown
    state = load_state(output, window_seconds)
    last_action_window = state.last_action_window
    current_window = (
        window_index(telemetry[-1].timestamp, window_seconds) if telemetry else 0
    )
    # When the state file exists but its window cannot be read (truncated /
    # non-UTF-8 / field type changed): what is lost is the anti-oscillation
    # history, this cycle's cooldown is inactive, and the last scaling may be
    # immediately repeated. Same interpretation as future_window - a WARNING in
    # the log alone would make the artifact look like "no action was ever taken".
    if state.ignored_reason is not None:
        logger.warning(
            "Cross-cycle state file unusable (%s); treating this run as having no history", state.ignored_reason
        )
        analysis["state_ignored_reason"] = state.ignored_reason
        analysis["current_window"] = current_window
    # The state file may be edited externally (the load side already tolerates
    # corruption): a window number cannot exceed the current window (window
    # indices increase monotonically over time). A "future window" indicates
    # the state has been tampered with/corrupted; accepting it as-is makes
    # (current - last) always negative, so cooldown never ends, and the
    # "retry in a later cycle" hint becomes a false promise. Treat it as no
    # history with a warning, consistent with the docstring's graceful
    # degradation promise.
    if (
        telemetry
        and last_action_window is not None
        and last_action_window > current_window
    ):
        logger.warning(
            "State file's last_action_window=%d is greater than the current window=%d; treating as corrupted data and ignoring",
            last_action_window,
            current_window,
        )
        # Ignoring history gives up anti-oscillation protection: this run may
        # repeat the last action. A single WARNING in the log (hidden by
        # default) would make the artifact look like "no action was ever
        # taken"; the discard reason and both window numbers must go into the
        # artifact so operators can judge whether execution is truly safe.
        analysis["state_ignored_reason"] = "future_window"
        analysis["state_last_action_window"] = last_action_window
        analysis["current_window"] = current_window
        last_action_window = None
    safeguard = SafeguardEngine(
        cooldown_windows=cooldown_windows,
        last_action_window=last_action_window,
        current_window=current_window,
    )

    return safeguard, current_window, last_action_window


def _record_blocked_and_error_flags(analysis: dict, actions, safeguard) -> None:
    # A trigger signal was present but suppressed by cooldown: this differs
    # from "all is well" and must be distinguished in the output, otherwise a
    # second reconcile of the same SLO-violating telemetry would be misreported
    # as a healthy deployment.
    if not actions and safeguard.blocked_by_cooldown:
        analysis["cooldown_blocked"] = True
        # Also write the suppressed recommended action into the summary for
        # report disclosure: saying only "a signal was suppressed" without what
        # was suppressed (scale-out or reduce concurrency, and by how much)
        # leaves operators unable to judge whether to apply the same change
        # manually ahead of time.
        blocked = safeguard.blocked_action
        if blocked is not None:
            analysis["cooldown_blocked_action"] = {
                "action": blocked.action,
                "field": blocked.field,
                "from_value": blocked.from_value,
                "to_value": blocked.to_value,
                # The trigger reason must be kept together: the suppressed
                # action is the only record of "why this should change"; with
                # only the field name and numbers, the artifact retains just "a
                # signal triggered a change" - which could be OOM, KV
                # criticality, a TTFT/ITL violation, or just a scale-down. OOM
                # is exactly the signal without pending_* disclosure (once
                # suppressed, the summary keeps only one line "OOM events: N"),
                # leaving readers unable to judge whether to apply the same
                # change manually right away.
                "reason": blocked.reason,
                "origin": analysis.get("cooldown_blocked_origin", ""),
            }
    # Elevated error rate (even if latency/SLO look fine): healthy latency does
    # not mean a healthy service; reporting "within acceptable range" while 37%
    # of requests fail misleads operators. No config action is produced
    # automatically, only a flag so the output layer honestly prompts for manual
    # investigation (high error rates usually stem from application-layer or
    # upstream failures).
    # Note: the flag is independent of whether actions are produced - a
    # "reduce concurrency" suggestion in the same cycle does not fix request
    # failures; an earlier ``not actions`` precondition made the error-rate
    # signal vanish entirely whenever an action was produced.
    if is_error_rate_elevated(analysis):
        analysis["error_rate_elevated"] = True


def _write_reconcile_artifacts(
    output, result, actions, analysis: dict, current_plan, telemetry, current_window,
    window_seconds, plan_revision: str,
) -> None:
    # 5. Output. Bind actions to the exact YAML used for the decision.
    actions_data = [dict(a.model_dump(), plan_revision=plan_revision) for a in actions]
    _atomic_write_text(
        output / "actions.json",
        json.dumps(actions_data, indent=2, ensure_ascii=False),
    )

    report = generate_reconcile_report(result)
    _atomic_write_text(output / "decision_log.md", report)

    # Prometheus text-format metrics: translate this cycle's analysis summary
    # and actions for the monitoring stack to scrape (file_sd / textfile
    # collector), so each reconcile does not require a human to read Markdown.
    _atomic_write_text(
        output / "metrics.txt",
        generate_metrics(actions, analysis, current_plan.model_dump()),
    )

    # If actions were produced, record the window index for the next cycle's cooldown
    if actions and telemetry:
        save_last_action_window(
            output, current_window, telemetry[-1].timestamp, window_seconds
        )

