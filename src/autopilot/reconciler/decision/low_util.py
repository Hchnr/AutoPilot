"""Low-utilization scale-down with damping and capacity guards."""

import math

from autopilot.formatting import format_percent as _format_percent
from autopilot.models import ReconcileAction
from autopilot.reconciler.decision.constants import (
    CONSECUTIVE_WINDOWS_SCALE_DOWN,
    GPU_UTIL_LOW_THRESHOLD,
    GPU_UTIL_QUIET_THRESHOLD,
    KV_CACHE_HIGH_THRESHOLD,
)
from autopilot.reconciler.decision.context import DecisionContext
from autopilot.reconciler.decision.signals import _above_ratio_threshold


def generate_scale_down_candidate(ctx: DecisionContext) -> None:
    plan = ctx.plan
    analysis = ctx.analysis
    constraints = ctx.constraints
    consecutive_low = ctx.consecutive_low
    reclaim_quiet = consecutive_low < CONSECUTIVE_WINDOWS_SCALE_DOWN
    windows = ctx.consecutive_quiet if reclaim_quiet else consecutive_low
    if windows < CONSECUTIVE_WINDOWS_SCALE_DOWN:
        return

    if any(
        r.itl_quality != "measured"
        for r in ctx.telemetry[-CONSECUTIVE_WINDOWS_SCALE_DOWN:]
    ):
        analysis["scale_down_blocked_unverified_itl"] = True
        return

    # A scale-up or latency fallback and a cost-saving action can conflict.
    if any(origin in ("ttft", "itl") for origin in ctx.buffer.origins) or any(
        action.action == "scale_replicas"
        and isinstance(action.from_value, int)
        and isinstance(action.to_value, int)
        and action.to_value > action.from_value
        for action in ctx.buffer.candidates
    ):
        analysis["low_util_deferred_for_scaling"] = True
        return

    minimum_replicas = (
        constraints.minimum_replicas
        if constraints is not None and constraints.minimum_replicas is not None
        else 1
    )
    if plan.replicas <= minimum_replicas:
        if plan.replicas == minimum_replicas:
            analysis["low_util_unactionable"] = True
            analysis["low_util_floor_replicas"] = minimum_replicas
        return

    if ctx.forecast.direction_rising:
        analysis["low_util_deferred_for_forecast"] = {
            "predicted_rps": ctx.forecast.predicted_rps,
            "latest_rps": ctx.forecast.latest_rps,
            "windows": consecutive_low,
        }
        return

    latest_util = max(0.0, ctx.gpu_utils[-1])
    proportional_target = math.ceil(
        plan.replicas * latest_util / GPU_UTIL_LOW_THRESHOLD
    )
    raw_target = max(minimum_replicas, min(plan.replicas - 1, proportional_target))
    damped_step = max(
        1, math.ceil((plan.replicas - raw_target) * ctx.scale_down_damping_factor)
    )
    damped_target = max(raw_target, plan.replicas - damped_step)

    # Under the same load, KV per remaining replica increases in proportion
    # to the ratio of current to target replicas. Use the higher of the last
    # sample and the mean so a brief dip does not hide persistent pressure.
    latest_kv = ctx.kv_utils[-1]
    kv_load = max(latest_kv, ctx.avg_kv) * plan.replicas
    requested_kv = kv_load / damped_target if damped_target > 0 else None
    target = damped_target
    if requested_kv is None:
        # At zero there is no per-replica projection. Preserve the guard
        # against shutting down a deployment with current KV pressure.
        if _above_ratio_threshold(kv_load / plan.replicas, KV_CACHE_HIGH_THRESHOLD):
            target = plan.replicas
    elif _above_ratio_threshold(requested_kv, KV_CACHE_HIGH_THRESHOLD):
        # Check the floor against the usual ratio tolerance before rounding up.
        # This allows exact fits at the watermark despite floating-point drift.
        target = max(damped_target, math.floor(kv_load / KV_CACHE_HIGH_THRESHOLD))
        if _above_ratio_threshold(kv_load / target, KV_CACHE_HIGH_THRESHOLD):
            target += 1

    if target >= plan.replicas:
        analysis["low_util_blocked_by_kv"] = {
            "avg_kv": ctx.avg_kv,
            "latest_kv": latest_kv,
            "projected_kv": requested_kv,
            "replicas": plan.replicas,
            "target_replicas": damped_target,
            "windows": windows,
        }
        if damped_target == 0:
            analysis["low_util_scale_to_zero_blocked_by_kv"] = True
        return

    if reclaim_quiet:
        reason = (
            f"GPU utilization below {_format_percent(GPU_UTIL_QUIET_THRESHOLD)} with "
            f"empty queue for {windows} consecutive windows, reclaiming idle capacity"
        )
    else:
        reason = (
            f"GPU utilization below {_format_percent(GPU_UTIL_LOW_THRESHOLD)} for "
            f"{windows} consecutive windows, scaling down"
        )

    if damped_target != raw_target:
        analysis["scale_down_damped"] = {
            "requested_target_replicas": raw_target,
            "target_replicas": damped_target,
            "damping_factor": ctx.scale_down_damping_factor,
            "replicas": plan.replicas,
        }
        reason += f" (damped step toward {raw_target} replicas)"
    if requested_kv is not None and target > damped_target:
        reason += (
            f"; retained {target} replicas because {damped_target} would put "
            f"{_format_percent(requested_kv)} of the KV budget on a replica"
        )
    if target == 0:
        reason += (
            "; this scales to 0 replicas — serving stops entirely and "
            "resuming requires a full model-load cold start"
        )
    action = ReconcileAction(
        action="scale_replicas",
        field="replicas",
        from_value=plan.replicas,
        to_value=target,
        reason=reason,
        confidence=0.70,
    )
    ctx.buffer.candidates.append(action)
    ctx.buffer.tag("low_util")
    ctx.buffer.scale_down_candidate = action

    # Older plans may lack the headroom field and default to zero. A plan
    # carrying a planned request rate can legitimately have zero headroom.
    has_headroom_estimate = plan.estimated_capacity_headroom > 0 or (
        plan.planned_avg_rps is not None or plan.planned_peak_rps is not None
    )
    if constraints is not None and has_headroom_estimate and target > 0:
        projected_headroom = 1.0 - (
            1.0 - plan.estimated_capacity_headroom
        ) * plan.replicas / target
        minimum_headroom = constraints.minimum_capacity_headroom
        if projected_headroom < minimum_headroom - 1e-9:
            ctx.buffer.scale_down_shortfall = {
                "replicas": plan.replicas,
                "target_replicas": target,
                "planned_headroom": plan.estimated_capacity_headroom,
                "projected_headroom": projected_headroom,
                "minimum_headroom": minimum_headroom,
            }
