"""Low-utilization scale-down branch with damping and cooling guards."""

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
    kv_utils = ctx.kv_utils
    avg_kv = ctx.avg_kv
    gpu_utils = ctx.gpu_utils
    consecutive_low = ctx.consecutive_low
    consecutive_quiet = ctx.consecutive_quiet
    forecast_direction_rising = ctx.forecast.direction_rising
    forecast_predicted_rps = ctx.forecast.predicted_rps
    forecast_latest_rps = ctx.forecast.latest_rps
    resolved_scale_down_damping = ctx.scale_down_damping_factor
    candidates = ctx.buffer.candidates
    origins = ctx.buffer.origins
    _tag = ctx.buffer.tag
    scale_down_candidate = None
    scale_down_shortfall = None
    # 5. GPU low utilization (cost saving, most conservative)
    reclaim_quiet = (
        consecutive_low < CONSECUTIVE_WINDOWS_SCALE_DOWN
        and consecutive_quiet >= CONSECUTIVE_WINDOWS_SCALE_DOWN
    )
    if consecutive_low >= CONSECUTIVE_WINDOWS_SCALE_DOWN or reclaim_quiet:
        # Scale-down floor: the SLO's minimum_replicas (default 1). Declaring
        # 0 enables scale-to-zero (KServe-style): the last replica may be
        # dropped entirely, with the cold start disclosed in the reason.
        minimum_replicas = (
            constraints.minimum_replicas
            if constraints is not None and constraints.minimum_replicas is not None
            else 1
        )
        # Scaling down compresses the same concurrency onto fewer replicas;
        # per-replica KV usage grows roughly by replicas/(replicas-1)
        # (2->1 is a doubling). Scaling down while KV is already high turns
        # "OOM imminent" into "OOM immediate" -- `_relieves_kv_pressure`
        # already states "scale-down raises per-GPU usage and does not count as
        # relief"; we cannot judge that and still scale down.
        # Observed: replicas 2, GPU 15% for 6 windows, KV 92% (dtype already
        # fp8) -- the report gave both scale_replicas 2->1 (risk=low) and
        # "KV 92%, manually evaluate scaling up or changing pool".
        latency_action = any(origin in ("ttft", "itl") for origin in origins)
        scaling_up = latency_action or any(
            action.action == "scale_replicas"
            and isinstance(action.from_value, int)
            and isinstance(action.to_value, int)
            and action.to_value > action.from_value
            for action in candidates
        )
        kv_has_headroom = not _above_ratio_threshold(
            kv_utils[-1], KV_CACHE_HIGH_THRESHOLD
        ) and not _above_ratio_threshold(avg_kv, KV_CACHE_HIGH_THRESHOLD)
        if (
            plan.replicas > minimum_replicas
            and kv_has_headroom
            and not scaling_up
            and not forecast_direction_rising
        ):
            latest_util = max(0.0, gpu_utils[-1])
            util_ratio = (
                latest_util / GPU_UTIL_LOW_THRESHOLD
                if GPU_UTIL_LOW_THRESHOLD > 0
                else 1.0
            )
            proportional_target = math.ceil(plan.replicas * util_ratio)
            raw_target_replicas = max(
                minimum_replicas,
                min(plan.replicas - 1, proportional_target),
            )
            requested_step = plan.replicas - raw_target_replicas
            damped_step = max(
                1, math.ceil(requested_step * resolved_scale_down_damping)
            )
            target_replicas = max(
                raw_target_replicas, plan.replicas - damped_step
            )
            if target_replicas != raw_target_replicas:
                analysis["scale_down_damped"] = {
                    "requested_target_replicas": raw_target_replicas,
                    "target_replicas": target_replicas,
                    "damping_factor": resolved_scale_down_damping,
                    "replicas": plan.replicas,
                }
            scale_to_zero = target_replicas == 0
            if reclaim_quiet:
                reason = (
                    f"GPU utilization below {_format_percent(GPU_UTIL_QUIET_THRESHOLD)} with "
                    f"empty queue for {consecutive_quiet} consecutive windows, "
                    "reclaiming idle capacity"
                )
            else:
                reason = (
                    f"GPU utilization below {_format_percent(GPU_UTIL_LOW_THRESHOLD)} for "
                    f"{consecutive_low} consecutive windows, scaling down"
                )
            if target_replicas != raw_target_replicas:
                reason += (
                    f" (damped step toward {raw_target_replicas} replicas)"
                )
            if scale_to_zero:
                # Dropping the last replica stops serving entirely: traffic
                # arriving before a cold start fails or queues externally.
                # The plan's capacity/headroom estimates describe serving
                # replicas, so the headroom projection below (which divides
                # by replicas-1) is meaningless at 0 and is skipped; the
                # reason itself must carry the serving-interruption warning.
                reason += (
                    "; this scales to 0 replicas — serving stops entirely and "
                    "resuming requires a full model-load cold start"
                )
            scale_down_candidate = ReconcileAction(
                action="scale_replicas",
                field="replicas",
                from_value=plan.replicas,
                to_value=target_replicas,
                reason=reason,
                confidence=0.70,
            )
            candidates.append(scale_down_candidate)
            # Scale-down also cuts supply: the same planned load compressed onto
            # replicas-1 replicas collapses headroom as
            # headroom' = 1 - (1 - headroom) * replicas/(replicas-1).
            # The plan exists because headroom >= minimum_capacity_headroom;
            # after scaling to 1 replica that constraint no longer holds for the
            # same traffic (0.21 -> -0.58, i.e. 1.58x overload at planned peak),
            # yet the artifact only shows "risk=low / GPU low, scale down to
            # save money". Don't block this action (saving money is right when
            # load is genuinely low), but the projection must be written out.
            # An old plan's estimated_capacity_headroom default of 0 may just be
            # a missing field; but newly generated plans always write
            # planned_avg/peak_rps, where headroom=0 is a legitimate measured
            # value (e.g. minimum_capacity_headroom=0 with capacity exactly
            # breaking even); the post-scale-down projection is then negative
            # and disclosure must not be skipped because "0 is not > 0".
            has_headroom_estimate = plan.estimated_capacity_headroom > 0 or (
                plan.planned_avg_rps is not None or plan.planned_peak_rps is not None
            )
            # Scale-to-zero has no meaningful headroom projection (serving
            # stops; the formula divides by replicas-1): the action reason
            # carries the serving-interruption disclosure instead.
            if (
                constraints is not None
                and has_headroom_estimate
                and not scale_to_zero
            ):
                projected_headroom = 1.0 - (
                    1.0 - plan.estimated_capacity_headroom
                ) * plan.replicas / (plan.replicas - 1)
                minimum_headroom = constraints.minimum_capacity_headroom
                if projected_headroom < minimum_headroom - 1e-9:
                    scale_down_shortfall = {
                        "replicas": plan.replicas,
                        "target_replicas": target_replicas,
                        "planned_headroom": plan.estimated_capacity_headroom,
                        "projected_headroom": projected_headroom,
                        "minimum_headroom": minimum_headroom,
                    }
        elif (
            plan.replicas > minimum_replicas
            and not scaling_up
            and forecast_direction_rising
        ):
            # The seasonal forecast expects load to rise next window; scaling
            # down now would only have to be undone after paying another cold
            # start (the main source of periodic-trace churn). Defer the
            # reclaim and disclose why it was skipped.
            analysis["low_util_deferred_for_forecast"] = {
                "predicted_rps": forecast_predicted_rps,
                "latest_rps": forecast_latest_rps,
                "windows": consecutive_low,
            }
        elif plan.replicas > minimum_replicas and not scaling_up:
            # The cost signal holds, but scale-down would push KV usage into the
            # danger zone: explicitly record the suppression reason and the
            # projected usage (2->1, 92% -> 184%) so the output layer can
            # explain "why no savings this time". The blocking condition takes
            # whichever of latest/avg crosses the line, and the projection must
            # be based on the higher of the two: observed case -- of 10 windows
            # the first 9 had KV at 99% and the latest dropped to 40% (mean
            # 93%); the block still fired due to the mean crossing, yet the old
            # code projected the latest 40% into 80% -- the report said "KV
            # pressure prevented scale-down" while giving a safe-looking 80%,
            # leaving readers unable to understand why it was blocked (the real
            # mean-based projection is 186%).
            blocking_kv = max(kv_utils[-1], avg_kv)
            # At a single replica the per-replica amplification formula
            # divides by zero; with minimum_replicas=0 the only remaining
            # step is scale-to-zero, which stops serving entirely — that is
            # not a relief for KV pressure, it is an outage, so the KV block
            # stands and the projection is reported as unavailable.
            projected_kv: float | None = (
                blocking_kv * plan.replicas / (plan.replicas - 1)
                if plan.replicas > 1
                else None
            )
            analysis["low_util_blocked_by_kv"] = {
                "avg_kv": avg_kv,
                "latest_kv": kv_utils[-1],
                "projected_kv": projected_kv,
                "replicas": plan.replicas,
                "windows": consecutive_low,
            }
            if plan.replicas == 1:
                analysis["low_util_scale_to_zero_blocked_by_kv"] = True
        elif plan.replicas == minimum_replicas and not scaling_up:
            # Replica count is already at the declared floor (default 1;
            # a plan may also legitimately sit at minimum_replicas > 1),
            # cannot scale down further: another
            # "signal present but not actionable" case; flag it explicitly so
            # the output layer reports honestly and suggests manual evaluation,
            # rather than misreporting deployment health. The floor is carried
            # along so the report can distinguish "single replica, no
            # scale-to-zero declared" from "explicitly declared minimum 0/2/…".
            # But if this cycle already wants to **add** replicas due to latency
            # violations, adding "GPU persistently low, consider a smaller pool
            # to save money" would be contradictory advice in the same report:
            # observed with replicas 1, GPU 15% throughout and consecutive TTFT
            # violations, the CLI printed both "scale_replicas 1 -> 2" and "GPU
            # utilization persistently low... manually evaluate a smaller GPU
            # pool", and the decision_log's Unresolved Signals still declared
            # not healthy -- operators cannot execute both.
            analysis["low_util_unactionable"] = True
            analysis["low_util_floor_replicas"] = minimum_replicas
        elif scaling_up:
            # This cycle has a scale-up-direction signal (including
            # latency-triggered pool change / TP fallback), so the scale-down
            # candidate was actively suppressed rather than blocked by cooldown.
            # If no action is ultimately taken due to cooldown,
            # pending_low_util_windows still discloses the low load; the output
            # layer must then explain why "scale-down was not proposed at the
            # same time" and must not claim "all candidates (including
            # scale-down) were suppressed by cooldown" -- the actually running
            # candidate list contains no scale-down.
            analysis["low_util_deferred_for_scaling"] = True

    _tag("low_util")
    ctx.buffer.scale_down_candidate = scale_down_candidate
    ctx.buffer.scale_down_shortfall = scale_down_shortfall
