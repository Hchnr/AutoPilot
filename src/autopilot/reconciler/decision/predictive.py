"""Predictive and headroom-protection scale-up branches."""

from autopilot.formatting import format_percent as _format_percent
from autopilot.models import ReconcileAction
from autopilot.reconciler.decision.constants import (
    HEADROOM_SCALE_UP_CONFIDENCE,
    HEADROOM_WINDOWS,
    PREDICTIVE_SCALE_UP_TRIGGER_RATIO,
    SEVERE_TTFT_FAST_PATH_RATIO,
)
from autopilot.reconciler.decision.context import DecisionContext
from autopilot.reconciler.decision.signals import (
    _above_ratio_threshold,
    _exceeds_latency_slo,
    _predictive_scale_up_allowed,
    _proportional_scale_up_target,
    _recent_jump,
    _scale_up_gpu_limit,
)


def generate_predictive_candidates(ctx: DecisionContext) -> None:
    plan = ctx.plan
    telemetry = ctx.telemetry
    analysis = ctx.analysis
    constraints = ctx.constraints
    ttft_slo = ctx.ttft_slo
    itl_violations = ctx.itl_violations
    ttft_violations = ctx.ttft_violations
    gpu_utils = ctx.gpu_utils
    queue_trend = ctx.queue_trend
    headroom_threshold = ctx.headroom_threshold
    candidates = ctx.buffer.candidates
    _tag = ctx.buffer.tag
    # Predictive scale-up: the reactive branches wait for 3 consecutive
    # TTFT/ITL violation windows before acting, so during a ramp-up (latency
    # approaching but not violating SLO, queue deepening) 2-3 reconcile cycles
    # idle by. Competitors like Dynamo Planner / llm-d have built-in predictive
    # scaling; AutoPilot previously had only reactive -- this adds a minimal
    # forward look: when TTFT enters the 80%-100% SLO budget band and the queue
    # keeps growing, emit a low-confidence scale-up suggestion, moving the
    # action ahead of the violation.
    latest_ttft = telemetry[-1].p95_ttft_ms
    latest_ttft_ratio = latest_ttft / ttft_slo if ttft_slo > 0 else 1.0
    ttft_approaching = _above_ratio_threshold(
        latest_ttft, PREDICTIVE_SCALE_UP_TRIGGER_RATIO * ttft_slo
    ) and not _exceeds_latency_slo(latest_ttft, ttft_slo)
    # A single mild breach (below the severe fast-path ratio) with GPU not
    # saturated is often just noise on a fast ramp; waiting two more windows
    # for the 3-window confirmation can leave one replica serving the peak.
    # Let the predictor act on it when load evidence corroborates the rise;
    # mild here means the trailing streak is exactly 1 and the ratio stayed
    # below the severe threshold (a severe breach already takes the fast path).
    mild_breach = (
        ttft_violations == 1
        and latest_ttft_ratio < SEVERE_TTFT_FAST_PATH_RATIO
    )
    ttft_recent_rising = _recent_jump(
        [r.p95_ttft_ms for r in telemetry], ratio=1.25
    )
    queue_recent_rising = _recent_jump(
        [float(r.queue_depth) for r in telemetry], ratio=1.15
    )
    request_rate_recent_rising = _recent_jump(
        [r.request_rate for r in telemetry], ratio=1.25
    )
    # The half-vs-half trend needs several windows and dilutes a sudden step;
    # also accept a recent TTFT jump corroborated by queue growth or a request
    # rate jump, so the predictor fires on the first window that enters the
    # 80-100% band during a ramp. Request rate is needed because a fast
    # ramp can raise p95 TTFT to the SLO edge before any queue backlog is
    # exported (observed on the local-m4 trace: TTFT 97% of budget, request
    # rate 1.8x baseline, queue still 0 -- waiting for queue growth delayed
    # the first scale-up by a full window and the next window was already a
    # severe violation).
    predictive_evidence = queue_trend == "increasing" or (
        ttft_recent_rising
        and (queue_recent_rising or request_rate_recent_rising)
    )
    if queue_trend == "increasing":
        predictive_basis = "increasing queue depth"
    elif queue_recent_rising:
        predictive_basis = "rising queue depth"
    else:
        predictive_basis = "rising request rate"
    if (
        (ttft_violations == 0 or mild_breach)
        and itl_violations == 0
        and (ttft_approaching or mild_breach)
        and predictive_evidence
        and not analysis.get("load_beyond_plan")
        and len(telemetry) >= 2
    ):
        limit = _scale_up_gpu_limit(plan, constraints)
        if limit is None or limit.replicas > plan.replicas:
            desired = _proportional_scale_up_target(plan, latest_ttft_ratio)
            predictive_target = desired if limit is None else min(desired, limit.replicas)
            cap_note = (
                f"; {limit.name} of {limit.gpu_count} GPUs caps the target at "
                f"{predictive_target} replicas (requested {desired})"
                if limit is not None and predictive_target < desired
                else ""
            )
            candidates.append(
                ReconcileAction(
                    action="scale_replicas",
                    field="replicas",
                    from_value=plan.replicas,
                    to_value=predictive_target,
                    reason=(
                        f"Predictive: TTFT p95 {_format_percent(latest_ttft / ttft_slo)} of "
                        f"the {ttft_slo:.0f}ms budget with {predictive_basis} — "
                        + (
                            "scaling up before the mild breach worsens"
                            if mild_breach
                            else "scaling up before the SLO is breached"
                        )
                        + cap_note
                    ),
                    confidence=0.65,
                )
            )
        else:
            # With no spare GPUs in the pool (or the budget disallowing it),
            # the forward-looking hint can only stop at disclosure: forcing
            # scale_replicas would produce an unexecutable suggestion;
            # change_tp / change_gpu_pool are high-risk reconfigurations that
            # should not be triggered by a low-confidence predictive signal.
            analysis["predictive_scale_up_blocked"] = {
                "latest_ttft_ms": latest_ttft,
                "ttft_slo_ms": ttft_slo,
                "queue_trend": queue_trend,
                "request_rate_rising": request_rate_recent_rising,
                "replicas": plan.replicas,
                "gpus_per_replica": limit.gpus_per_replica,
                "next_total_gpus": (plan.replicas + 1) * limit.gpus_per_replica,
            }
    # Sustained high GPU utilization with no active violation: HPA-style
    # headroom protection. A slow ramp can sit at 70-85% GPU with p95 TTFT
    # still under SLO for many windows; without this, the controller only
    # reacts after TTFT crosses the 80% band or violates, leaving avoidable
    # queuing latency on the table.
    if (
        not any(a.action == "scale_replicas" for a in candidates)
        and len(telemetry) >= HEADROOM_WINDOWS
        and _above_ratio_threshold(
            sum(gpu_utils[-HEADROOM_WINDOWS:]) / HEADROOM_WINDOWS,
            headroom_threshold,
        )
        # When already beyond the first replica, require the newest window
        # itself above threshold before chaining another headroom step;
        # otherwise a stale 3-window average (old capacity still visible in
        # telemetry while a scale-up is starting) over-scales and wastes cost.
        # The first replica still uses the average so a slow ramp's first
        # scale-up is not postponed by a single noisy dip.
        and (
            plan.replicas == 1
            or _above_ratio_threshold(gpu_utils[-1], headroom_threshold)
        )
        and not _exceeds_latency_slo(latest_ttft, ttft_slo)
        and itl_violations == 0
        and not analysis.get("load_beyond_plan")
    ):
        if _predictive_scale_up_allowed(plan, constraints):
            candidates.append(
                ReconcileAction(
                    action="scale_replicas",
                    field="replicas",
                    from_value=plan.replicas,
                    to_value=plan.replicas + 1,
                    reason=(
                        f"GPU utilization averaging above {_format_percent(headroom_threshold)} "
                        f"over {HEADROOM_WINDOWS} windows "
                        f"(latest {_format_percent(gpu_utils[-1])}) with "
                        + (
                            "TTFT below SLO — scaling up early to protect headroom"
                            if any(r.itl_quality != "measured" for r in telemetry[-HEADROOM_WINDOWS:])
                            else "latency below SLO — scaling up early to protect headroom"
                        )
                    ),
                    confidence=HEADROOM_SCALE_UP_CONFIDENCE,
                )
            )
        else:
            # Mirror the predictive branch's disclosure: a sustained high-GPU
            # signal with no spare GPU is still an advisory, not a silent no-op.
            gpus_per_replica = max(
                plan.tensor_parallel * plan.pipeline_parallel, 1
            )
            analysis["predictive_scale_up_blocked"] = {
                "trigger": "headroom",
                "latest_ttft_ms": latest_ttft,
                "ttft_slo_ms": ttft_slo,
                "queue_trend": queue_trend,
                "request_rate_rising": request_rate_recent_rising,
                "gpu_utilization": gpu_utils[-1],
                "replicas": plan.replicas,
                "gpus_per_replica": gpus_per_replica,
                "next_total_gpus": (plan.replicas + 1) * gpus_per_replica,
            }
    _tag("predictive")

