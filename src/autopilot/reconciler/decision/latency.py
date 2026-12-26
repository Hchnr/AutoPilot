"""Latency SLO decision branches (TTFT and ITL violations)."""

from autopilot.models import ReconcileAction
from autopilot.planner.candidate_generator import MIN_MAX_NUM_SEQS
from autopilot.reconciler.decision import actions
from autopilot.reconciler.decision.constants import (
    CONSECUTIVE_WINDOWS_SCALE_UP,
    FAST_PATH_SCALE_UP_CONFIDENCE,
    GPU_UTIL_HIGH_THRESHOLD,
    SEVERE_TTFT_FAST_PATH_RATIO,
)
from autopilot.reconciler.decision.context import DecisionContext
from autopilot.reconciler.decision.signals import (
    _above_ratio_threshold,
    _proportional_scale_up_target,
    _queue_backlog_ratio,
)


def generate_latency_candidates(ctx: DecisionContext) -> None:
    plan = ctx.plan
    telemetry = ctx.telemetry
    constraints = ctx.constraints
    ttft_slo = ctx.ttft_slo
    itl_slo = ctx.itl_slo
    ttft_violations = ctx.ttft_violations
    itl_violations = ctx.itl_violations
    gpu_utils = ctx.gpu_utils
    avg_kv = ctx.avg_kv
    queue_trend = ctx.queue_trend
    candidates = ctx.buffer.candidates
    _tag = ctx.buffer.tag
    _append_scale_up = actions._append_scale_up
    _can_adjust_batch = actions._can_adjust_batch
    # 3. SLO violations (user-perceivable impact)
    queue_growing = queue_trend == "increasing"
    latest_ttft = telemetry[-1].p95_ttft_ms
    ttft_ratio = latest_ttft / ttft_slo if ttft_slo > 0 else 1.0
    severe_fast_path = (
        0 < ttft_violations < CONSECUTIVE_WINDOWS_SCALE_UP
        and _above_ratio_threshold(ttft_ratio, SEVERE_TTFT_FAST_PATH_RATIO)
        and _above_ratio_threshold(gpu_utils[-1], GPU_UTIL_HIGH_THRESHOLD)
    )
    if ttft_violations >= CONSECUTIVE_WINDOWS_SCALE_UP or severe_fast_path:
        # A continuously growing queue means the backlog comes from rising
        # arrival rate; scaling up relieves it more genuinely than lowering
        # concurrency
        if _can_adjust_batch(plan) and not queue_growing:
            candidates.append(
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value=plan.max_num_seqs,
                    to_value=max(plan.max_num_seqs - 32, MIN_MAX_NUM_SEQS),
                    reason=(
                        f"TTFT SLO violated for {ttft_violations} consecutive windows, "
                        "reducing concurrency to lower queuing delay"
                    ),
                    confidence=0.85,
                )
            )
        else:
            # On the severe fast path, latency ratio alone can understate the
            # needed capacity because p95 TTFT lags a surging backlog (KEDA's
            # queue scaler reacts to the backlog directly). Use queue growth
            # over its recent baseline as a second pressure signal, capped at
            # 2x so a single noisy queue sample cannot force the 4x ceiling.
            queue_ratio = (
                min(2.0, _queue_backlog_ratio(telemetry))
                if severe_fast_path and queue_growing
                else 1.0
            )
            pressure_ratio = max(ttft_ratio, queue_ratio)
            target_replicas = _proportional_scale_up_target(plan, pressure_ratio)
            pressure_note = (
                f"TTFT p95 {ttft_ratio:.1f}x SLO, queue {queue_ratio:.1f}x baseline"
                if pressure_ratio > ttft_ratio
                else f"TTFT p95 {ttft_ratio:.1f}x SLO"
            )
            step_note = (
                f" (proportional step: {pressure_note} -> "
                f"{target_replicas} replicas)"
                if target_replicas > plan.replicas + 1
                else ""
            )
            fast_path_note = (
                f" (fast-path: p95 {ttft_ratio:.2f}x SLO with saturated GPU; "
                "bypassing 3-window confirmation)"
                if severe_fast_path
                else ""
            )
            _append_scale_up(
                candidates,
                plan,
                constraints,
                reason=(
                    f"TTFT SLO violated for {ttft_violations} consecutive windows"
                    + fast_path_note
                    + (
                        " with growing queue depth, scaling up to handle load"
                        if queue_growing
                        else ", scaling up to handle load"
                    )
                    + step_note
                ),
                confidence=(
                    FAST_PATH_SCALE_UP_CONFIDENCE if severe_fast_path else 0.87
                ),
                kv_utilization=avg_kv,
                target_replicas=target_replicas,
            )
        _tag("ttft")
    elif itl_violations >= CONSECUTIVE_WINDOWS_SCALE_UP:
        # GPU near saturation -> compute bottleneck, scale up; otherwise the
        # per-replica batch is too large and slows per-token latency, so
        # lowering max_num_seqs is more direct (matches the documented trigger
        # matrix). The criterion only looks at **the windows violating ITL**:
        # using the all-time max would permanently count a long-past spike
        # (warmup burst before a scale-up, historical load test) as "compute
        # saturated right now", so the "lower batch" branch could never be
        # reached, and adding replicas would be used to treat a per-token
        # latency caused by intra-batch queuing -- observed: of 8 windows only
        # the 5th had GPU at 95%, the rest and all last 3 violating windows at
        # 45%; the all-time-max view yields scale_replicas (replicas 1->2,
        # doubling cost), while judging by violating windows should lower
        # max_num_seqs.
        gpu_saturated = _above_ratio_threshold(
            max(gpu_utils[-itl_violations:]), GPU_UTIL_HIGH_THRESHOLD
        )
        if not gpu_saturated and _can_adjust_batch(plan):
            candidates.append(
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value=plan.max_num_seqs,
                    to_value=max(plan.max_num_seqs - 32, MIN_MAX_NUM_SEQS),
                    reason=(
                        f"ITL SLO violated for {itl_violations} consecutive windows "
                        "at moderate GPU utilization, reducing batch to lower per-token latency"
                    ),
                    confidence=0.80,
                )
            )
        else:
            latest_itl = telemetry[-1].p95_itl_ms
            itl_ratio = latest_itl / itl_slo if itl_slo > 0 else 1.0
            target_replicas = _proportional_scale_up_target(plan, itl_ratio)
            step_note = (
                f" (proportional step: ITL p95 {itl_ratio:.1f}x SLO -> "
                f"{target_replicas} replicas)"
                if target_replicas > plan.replicas + 1
                else ""
            )
            _append_scale_up(
                candidates,
                plan,
                constraints,
                reason=f"ITL SLO violated for {itl_violations} consecutive windows"
                + step_note,
                confidence=0.82,
                kv_utilization=avg_kv,
                target_replicas=target_replicas,
            )
        _tag("itl")

