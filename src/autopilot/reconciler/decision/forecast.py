"""Opt-in seasonal feed-forward sizing branch."""

import math

from autopilot.analyzer.capacity import (
    CapacityObservation,
    estimate_per_replica_capacity,
    target_replicas_for_rate,
)
from autopilot.analyzer.seasonality import forecast_next_rps_from_rates
from autopilot.models import ReconcileAction
from autopilot.reconciler.decision.constants import (
    FORECAST_HEADROOM_FRACTION,
    FORECAST_MIN_BASELINE_RATIO,
    FORECAST_MIN_RISE_RATIO,
    FORECAST_SAFETY_FACTOR,
    FORECAST_SIZING_CONFIDENCE,
    MAX_PROPORTIONAL_SCALE_FACTOR,
)
from autopilot.reconciler.decision.context import DecisionContext
from autopilot.reconciler.decision.signals import (
    _exceeds_latency_slo,
    _scale_up_gpu_limit,
    resolve_forecast_horizon_windows,
)


def generate_forecast_candidate(ctx: DecisionContext) -> None:
    plan = ctx.plan
    telemetry = ctx.telemetry
    analysis = ctx.analysis
    constraints = ctx.constraints
    window_seconds = ctx.window_seconds
    ttft_slo = ctx.ttft_slo
    latest_ttft = telemetry[-1].p95_ttft_ms
    itl_violations = ctx.itl_violations
    candidates = ctx.buffer.candidates
    forecast_period_windows = ctx.forecast_period_windows
    forecast_horizon_windows = ctx.forecast_horizon_windows
    resolved_forecast_damping = ctx.forecast_damping_factor
    _tag = ctx.buffer.tag
    # Opt-in feed-forward sizing: combine a seasonal forecast of the next
    # window with a per-replica capacity estimate from stable windows. This is
    # deliberately conservative and off by default: it only proposes a scale-up
    # when the repeating profile is statistically significant, capacity is
    # known, latency is currently within SLO, the next window is actually rising
    # above the latest observation (anti-oscillation guard), and no earlier
    # branch already emitted a scale-up. It is evaluated before low-utilization
    # scale-down so the two branches cannot fight over the same replica.
    # Every attempt (including fallback/blocked/suppressed) is disclosed in
    # analysis["forecast_sizing"].
    forecast_rising = False
    forecast_direction_rising = False
    forecast_predicted_rps: float | None = None
    forecast_latest_rps: float | None = None
    if forecast_period_windows is not None:
        resolved_horizon = resolve_forecast_horizon_windows(
            forecast_horizon_windows
        )
        if resolved_horizon is not None:
            horizon_source = "explicit"
            inferred_horizon: int | None = resolved_horizon
        elif plan.startup_delay_seconds is not None and window_seconds > 0:
            # Cold-start-aware lookahead: cover the observed startup delay;
            # when it spans multiple windows add one action-window alignment
            # buffer so the pre-scale is ready before the ramp, not mid-ramp.
            # Clamped to the seasonal period below.
            horizon_source = "startup_delay"
            cold_start_windows = math.ceil(
                plan.startup_delay_seconds / float(window_seconds)
            )
            inferred_horizon = (
                cold_start_windows + 1 if cold_start_windows > 1 else 1
            )
        else:
            horizon_source = "default"
            inferred_horizon = None
        horizon_windows = (
            1
            if inferred_horizon is None
            else min(max(1, inferred_horizon), forecast_period_windows)
        )
        rates = [r.request_rate for r in telemetry]
        forecasts = [
            forecast_next_rps_from_rates(
                rates,
                period_windows=forecast_period_windows,
                window_seconds=float(window_seconds),
                horizon_windows=lookahead,
            )
            for lookahead in range(1, horizon_windows + 1)
        ]
        # Size for the peak expected during the cold-start window, not only
        # the load at the exact horizon slot, so one pre-scale reaches the
        # right replica count instead of stepping up reactively mid-ramp.
        forecast = max(forecasts, key=lambda candidate: candidate.predicted_rps)
        observed_replica_windows = sum(
            1 for r in telemetry if r.replicas is not None
        )
        observations: list[CapacityObservation] = []
        zero_windows = 0
        unverified_itl_windows = 0
        for record in telemetry:
            replicas = plan.replicas if record.replicas is None else record.replicas
            if replicas == 0:
                zero_windows += 1
                continue
            if record.itl_quality != "measured":
                unverified_itl_windows += 1
                continue
            observations.append(
                CapacityObservation(
                    replicas=replicas,
                    request_rate=record.request_rate,
                    p95_ttft_ms=record.p95_ttft_ms,
                    queue_depth=record.queue_depth,
                    gpu_utilization=(
                        record.gpu_utilization if record.gpu_utilization > 0 else None
                    ),
                )
            )
        capacity = estimate_per_replica_capacity(observations, ttft_slo_ms=ttft_slo)
        max_replicas = max(1, int(plan.replicas * MAX_PROPORTIONAL_SCALE_FACTOR))
        gpu_limit = _scale_up_gpu_limit(plan, constraints)
        if gpu_limit is not None:
            max_replicas = min(max_replicas, gpu_limit.replicas)
        desired = target_replicas_for_rate(
            forecast.predicted_rps,
            capacity,
            safety_factor=FORECAST_SAFETY_FACTOR,
            min_replicas=plan.replicas,
            headroom_fraction=FORECAST_HEADROOM_FRACTION,
        )
        latest_request_rate = telemetry[-1].request_rate
        forecast_direction_rising = (
            not forecast.used_fallback
            and forecast.predicted_rps > 0
            and forecast.predicted_rps
            >= latest_request_rate * FORECAST_MIN_RISE_RATIO
        )
        forecast_rising = (
            forecast_direction_rising
            and forecast.predicted_rps
            >= forecast.baseline_rps * FORECAST_MIN_BASELINE_RATIO
        )
        forecast_predicted_rps = round(forecast.predicted_rps, 3)
        forecast_latest_rps = round(latest_request_rate, 3)
        forecast_info: dict[str, object] = {
            "period_windows": forecast_period_windows,
            "horizon_windows": horizon_windows,
            "horizon_source": horizon_source,
            "has_seasonality": forecast.has_seasonality,
            "strength": round(forecast.strength, 4),
            "cycles_observed": forecast.cycles_observed,
            "predicted_rps": round(forecast.predicted_rps, 3),
            "baseline_rps": round(forecast.baseline_rps, 3),
            "latest_rps": round(latest_request_rate, 3),
            "rising": forecast_rising,
            "direction_rising": forecast_direction_rising,
            "used_fallback": forecast.used_fallback,
            "capacity_per_replica_rps": (
                round(capacity.per_replica_rps, 3)
                if capacity.per_replica_rps is not None
                else None
            ),
            "capacity_confidence": capacity.confidence,
            "capacity_reason": capacity.reason,
            "desired_replicas": desired,
            "max_replicas": max_replicas,
            "assumed_replicas": plan.replicas,
            "replica_history_windows": observed_replica_windows,
            "telemetry_windows": len(telemetry),
            "zero_replica_windows": zero_windows,
            **({"unverified_itl_windows": unverified_itl_windows} if unverified_itl_windows else {}),
            "capacity_used_utilization": capacity.used_utilization,
        }
        if (
            plan.replicas > 0
            and desired is not None
            and desired > plan.replicas
            and not forecast.used_fallback
            and not forecast_rising
        ):
            forecast_info["suppressed_reason"] = (
                "predicted load is not a meaningful rise over the latest "
                "window and seasonal baseline (anti-oscillation guard)"
            )
        if (
            plan.replicas > 0
            and desired is not None
            and desired > plan.replicas
            and not forecast.used_fallback
            and forecast_rising
        ):
            raw_target = min(desired, max_replicas)
            requested_step = raw_target - plan.replicas
            damped_step = max(
                1, math.ceil(requested_step * resolved_forecast_damping)
            )
            target = min(raw_target, plan.replicas + damped_step)
            forecast_info["target_replicas"] = target
            forecast_info["raw_target_replicas"] = raw_target
            forecast_info["damping_factor"] = resolved_forecast_damping
            if target <= plan.replicas:
                forecast_info["blocked_reason"] = (
                    "GPU pool/budget cap reached before forecast target"
                )
                analysis["forecast_scale_up_blocked"] = {
                    "trigger": "seasonal_forecast",
                    "predicted_rps": forecast.predicted_rps,
                    "capacity_per_replica_rps": capacity.per_replica_rps,
                    "desired_replicas": desired,
                    "max_replicas": max_replicas,
                }
            elif (
                not _exceeds_latency_slo(latest_ttft, ttft_slo)
                and itl_violations == 0
                and not analysis.get("load_beyond_plan")
                and not any(
                    candidate.action == "scale_replicas" for candidate in candidates
                )
            ):
                candidates.append(
                    ReconcileAction(
                        action="scale_replicas",
                        field="replicas",
                        from_value=plan.replicas,
                        to_value=target,
                        reason=(
                            "Forecast sizing: seasonal profile predicts "
                            f"{forecast.predicted_rps:.1f} rps "
                            f"{'within the forecast horizon' if horizon_windows > 1 else 'next window'} "
                            f"(baseline {forecast.baseline_rps:.1f}, strength "
                            f"{forecast.strength:.2f}, {forecast.cycles_observed} cycles) "
                            f"with {capacity.per_replica_rps:.1f} rps/replica "
                            f"capacity ({capacity.confidence} confidence); "
                            f"target {target} replica(s)"
                            + (
                                f" (damped from {raw_target})"
                                if target != raw_target
                                else ""
                            )
                        ),
                        confidence=FORECAST_SIZING_CONFIDENCE,
                    )
                )
        analysis["forecast_sizing"] = forecast_info

    _tag("forecast")
    ctx.forecast.rising = forecast_rising
    ctx.forecast.direction_rising = forecast_direction_rising
    ctx.forecast.predicted_rps = forecast_predicted_rps
    ctx.forecast.latest_rps = forecast_latest_rps


def generate_scale_from_zero_candidate(ctx: DecisionContext) -> None:
    """Bootstrap one serving replica from current demand or a seasonal rise."""
    latest = ctx.telemetry[-1]
    forecast = ctx.analysis.get("forecast_sizing")
    capacity_note = (
        " Seasonal capacity estimates require more stable windows with serving replicas."
        if isinstance(forecast, dict) and forecast.get("capacity_per_replica_rps") is None
        else ""
    )
    if latest.request_rate > 0 or latest.queue_depth > 0:
        reason = "current request rate or queue backlog indicates demand"
    elif ctx.forecast.rising and ctx.forecast.predicted_rps is not None:
        reason = (
            f"the seasonal forecast predicts {ctx.forecast.predicted_rps:.3g} rps"
        )
    else:
        ctx.analysis["zero_replica_status"] = (
            "Serving is paused while waiting for demand." + capacity_note
        )
        return

    limit = _scale_up_gpu_limit(ctx.plan, ctx.constraints)
    if limit is not None and limit.replicas == 0:
        ctx.analysis["zero_replica_status"] = (
            f"Demand is indicated, but one replica needs {limit.gpus_per_replica} GPUs "
            f"and the {limit.name} allows {limit.gpu_count}." + capacity_note
        )
        return

    ctx.buffer.candidates.append(
        ReconcileAction(
            action="scale_replicas",
            field="replicas",
            from_value=0,
            to_value=1,
            reason=(
                f"Restore the first replica because {reason}. "
                "Serving resumes after the model cold start." + capacity_note
            ),
            confidence=FORECAST_SIZING_CONFIDENCE,
        )
    )
    ctx.buffer.tag("scale_from_zero")
