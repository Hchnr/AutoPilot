"""Decision engine entry point.

The decision pipeline is a priority-ordered sequence of independent phases:
memory pressure -> latency SLO -> KV optimization -> seasonal forecast ->
low-utilization scale-down -> predictive/headroom scale-up -> advisories ->
guarded candidate selection. Each phase lives in its own module and shares a
plain ``DecisionContext``.
"""

import logging

from autopilot.models import DeploymentPlan, ReconcileAction
from autopilot.models.slo import SloConstraints
from autopilot.models.telemetry import TelemetryRecord
from autopilot.reconciler.decision import actions
from autopilot.reconciler.decision.advisory import record_advisories
from autopilot.reconciler.decision.context import DecisionContext
from autopilot.reconciler.decision.context_builder import build_context
from autopilot.reconciler.decision.forecast import (
    generate_forecast_candidate,
    generate_scale_from_zero_candidate,
)
from autopilot.reconciler.decision.latency import generate_latency_candidates
from autopilot.reconciler.decision.low_util import generate_scale_down_candidate
from autopilot.reconciler.decision.memory import (
    generate_kv_critical_candidate,
    generate_kv_high_candidate,
    generate_oom_candidates,
)
from autopilot.reconciler.decision.predictive import generate_predictive_candidates
from autopilot.reconciler.safeguards import SafeguardEngine
from autopilot.reconciler.state import WINDOW_SECONDS

logger = logging.getLogger(__name__)


def decide_actions(
    plan: DeploymentPlan,
    telemetry: list[TelemetryRecord],
    analysis: dict,
    constraints: SloConstraints | None = None,
    safeguard: SafeguardEngine | None = None,
    window_seconds: int = WINDOW_SECONDS,
    cost_mode: str = "balanced",
    headroom_threshold: float | None = None,
    forecast_period_windows: int | None = None,
    forecast_horizon_windows: int | None = None,
    scale_down_damping_factor: float | None = None,
    forecast_damping_factor: float | None = None,
) -> list[ReconcileAction]:
    """Decide actions from the telemetry analysis results.

    Decision logic:
    1. Collect all trigger signals
    2. Sort by explicit priority (OOM > KV critical > SLO violation > KV high > GPU low utilization)
    3. Take the highest-priority action that passes the guards

    Only one action is emitted per cycle.

    Args:
        constraints: SLO constraints used to derive TTFT/ITL thresholds; built-in
            conservative defaults are used when absent.
        safeguard: Anti-flapping guard; a new one is created when absent (no
            cross-cycle state).

    When risk signals exist but no automatable means is available (KV dtype
    already at lowest footprint, replica count already 1), the
    ``kv_high_unactionable`` / ``low_util_unactionable`` flags are written into
    ``analysis`` so the output layer can report honestly instead of falsely
    claiming deployment health.
    """
    if not telemetry or analysis.get("status") == "no_data":
        return []

    ctx = build_context(
        plan=plan,
        telemetry=telemetry,
        analysis=analysis,
        constraints=constraints,
        safeguard=safeguard,
        window_seconds=window_seconds,
        cost_mode=cost_mode,
        headroom_threshold=headroom_threshold,
        forecast_period_windows=forecast_period_windows,
        forecast_horizon_windows=forecast_horizon_windows,
        scale_down_damping_factor=scale_down_damping_factor,
        forecast_damping_factor=forecast_damping_factor,
    )

    logger.debug(
        "signals: oom=%d kv=%.2f ttft_viol=%d itl_viol=%d gpu_low=%d",
        ctx.total_oom,
        ctx.avg_kv,
        ctx.ttft_violations,
        ctx.itl_violations,
        ctx.consecutive_low,
    )

    if plan.replicas == 0:
        # Latency and utilization from previously serving replicas cannot
        # guide reconfigurations while the plan is scaled to zero.
        generate_forecast_candidate(ctx)
        generate_scale_from_zero_candidate(ctx)
        return _select_action(ctx) if ctx.buffer.candidates else []

    generate_oom_candidates(ctx)
    generate_kv_critical_candidate(ctx)
    generate_latency_candidates(ctx)
    generate_kv_high_candidate(ctx)
    generate_forecast_candidate(ctx)
    generate_scale_down_candidate(ctx)
    generate_predictive_candidates(ctx)
    record_advisories(ctx)

    return _select_action(ctx)


def _select_action(ctx: DecisionContext) -> list[ReconcileAction]:
    telemetry = ctx.telemetry
    analysis = ctx.analysis
    safeguard = ctx.safeguard
    ttft_slo = ctx.ttft_slo
    itl_slo = ctx.itl_slo
    ttft_violations = ctx.ttft_violations
    itl_violations = ctx.itl_violations
    consecutive_low = ctx.consecutive_low
    candidates = ctx.buffer.candidates
    origins = ctx.buffer.origins
    scale_down_candidate = ctx.buffer.scale_down_candidate
    scale_down_shortfall = ctx.buffer.scale_down_shortfall
    _record_latency_breach = actions._record_latency_breach
    # --- Take the highest-priority action allowed by the guards ---
    for index, action in enumerate(candidates):
        if safeguard.is_allowed(action):
            if action is scale_down_candidate and scale_down_shortfall is not None:
                analysis["scale_down_capacity_shortfall"] = scale_down_shortfall
            logger.info(
                "decided to execute action: %s %s %s -> %s (risk=%s)",
                action.action,
                action.field,
                action.from_value,
                action.to_value,
                action.risk_level,
            )
            _record_latency_breach(
                analysis,
                action,
                origin=origins[index] if index < len(origins) else "",
                ttft_violations=ttft_violations,
                itl_violations=itl_violations,
                latest=telemetry[-1],
                ttft_slo=ttft_slo,
                itl_slo=itl_slo,
            )
            return [action]

    # Reaching here means no action this cycle (including guard suppression).
    # If a signal has appeared but the consecutive window count hasn't reached
    # the confirmation threshold, it must be honestly flagged as "confirming":
    # reporting 2 consecutive violation windows as "the deployment is within
    # acceptable range" passes unconfirmed risk off as health. Cycles where the
    # threshold was reached but the action was suppressed by cooldown / the
    # error-rate gate are written too -- otherwise the streak count only exists
    # inside the discarded action.reason and readers can't see how long the
    # violation has lasted (asymmetric with the 1-2 window disclosure).
    if ctx.plan.replicas > 0:
        if ttft_violations > 0:
            analysis["pending_ttft_violations"] = ttft_violations
        if itl_violations > 0:
            analysis["pending_itl_violations"] = itl_violations
        if consecutive_low > 0:
            analysis["pending_low_util_windows"] = consecutive_low
    if safeguard.blocked_by_cooldown and safeguard.blocked_action is not None:
        for index, candidate in enumerate(candidates):
            if candidate is safeguard.blocked_action and index < len(origins):
                analysis["cooldown_blocked_origin"] = origins[index]
                break

    return []


