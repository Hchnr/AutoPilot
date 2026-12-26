"""Action builders and action-effect helpers for the decision engine."""

from autopilot.estimator.memory import KV_DTYPE_BYTES
from autopilot.formatting import format_percent as _format_percent
from autopilot.models import DeploymentPlan, ReconcileAction
from autopilot.models.slo import SloConstraints
from autopilot.models.telemetry import TelemetryRecord
from autopilot.planner.candidate_generator import (
    combined_quality_retention,
    quality_retention_meets,
)
from autopilot.reconciler.decision.constants import (
    _FP8_KV_BYTES,
    CONSECUTIVE_WINDOWS_SCALE_UP,
)
from autopilot.reconciler.decision.signals import _above_ratio_threshold


def _can_adjust_batch(plan: DeploymentPlan) -> bool:
    """Whether there is still room to adjust batch parameters."""
    return plan.max_num_seqs > 32


def _addresses_latency(action: ReconcileAction) -> bool:
    """Whether the suggestion itself mitigates the "queuing delay" signal.

    Judged only by the suggestion's direction of effect on concurrency/
    capacity, not by which branch produced it: lowering the batch and adding
    replicas both reduce per-replica queuing and can directly be treated as the
    remedy for a latency violation; switching KV dtype, changing pool, raising
    TP/PP and scaling down do not shorten this cycle's queuing delay
    (scale-down lengthens it further).
    """
    if action.action == "adjust_max_num_seqs":
        return int(action.to_value) < int(action.from_value)
    if action.action == "scale_replicas":
        return int(action.to_value) > int(action.from_value)
    return False


def _record_latency_breach(
    analysis: dict,
    action: ReconcileAction,
    *,
    origin: str,
    ttft_violations: int,
    itl_violations: int,
    latest: TelemetryRecord,
    ttft_slo: float,
    itl_slo: float,
) -> None:
    """Record the fact that "a latency violation was confirmed, but this cycle's
    action was not chosen for it".

    The latency violation streak is only written into the candidate action's
    reason. When this cycle's action comes from another signal (after OOM hits
    the floor only a KV dtype switch / pool change remains; KV critical can
    only lower the batch; sustained low GPU requires scale-down), only that one
    action is emitted and the ``pending_*`` flags are not set (they are only
    written when there is no action), so "TTFT 1600ms for 6 consecutive windows
    (limit 800ms)" leaves no trace in the CLI or decision_log.md -- readers
    would take "switch dtype" / "lower batch" as the remedy for the latency
    problem.

    Note ``mitigating`` only means "this action incidentally lowers queuing",
    not "it is sufficient": lowering the batch 64->48 is a level chosen by the
    KV level, unrelated to the 1600ms->800ms target, so a re-test
    after execution is still required and the output layer's wording must
    distinguish the two tiers.

    Exemptions are per **metric**, not per "latency branch" as a whole: TTFT
    and ITL are mutually exclusive in the elif chain; with "TTFT 1600ms + ITL
    80ms both over the line for 6 consecutive windows" the action's tier was
    chosen for TTFT only and ITL's streak is in no reason -- an exempt-the-
    whole-block approach would make the 1.8x ITL breach disappear too.
    """
    mitigating = _addresses_latency(action)
    breaches = (
        ("unaddressed_ttft_violations", "ttft", ttft_violations, latest.p95_ttft_ms, ttft_slo),
        ("unaddressed_itl_violations", "itl", itl_violations, latest.p95_itl_ms, itl_slo),
    )
    for key, owner, violations, latest_ms, threshold_ms in breaches:
        if origin == owner:
            # Only exempt the metric whose tier this action was chosen for.
            continue
        if violations < CONSECUTIVE_WINDOWS_SCALE_UP:
            continue
        analysis[key] = {
            "windows": violations,
            "latest_ms": latest_ms,
            "threshold_ms": threshold_ms,
            "action": action.action,
            "mitigating": mitigating,
        }


def _relieves_kv_pressure(action: ReconcileAction) -> bool:
    """Whether the suggestion genuinely reduces KV / memory pressure.

    Used to decide whether "KV high but no automated relief" holds: lowering
    the batch, adding replicas (each replica carries less concurrency),
    switching to a lower-footprint KV dtype, and moving to a larger-memory pool
    all reduce pressure; scale-down and halving TP raise per-GPU usage and do
    not count as relief.
    """
    if action.action in ("adjust_max_num_seqs", "scale_replicas"):
        from_value = int(action.from_value)
        to_value = int(action.to_value)
        if action.action == "adjust_max_num_seqs":
            return to_value < from_value
        return to_value > from_value
    return action.action in ("change_kv_cache_dtype", "change_gpu_pool")


def _memory_relief_action(
    plan: DeploymentPlan,
    reason: str,
    constraints: SloConstraints | None = None,
) -> ReconcileAction:
    """Memory-relief suggestion when concurrency is already at the floor
    (fallback when lowering concurrency is not viable).

    OOM / KV critical should be relieved by lowering max_num_seqs, but
    concurrency is already at the floor and cannot go lower. Emitting nothing
    would make the report mispresent "OOM happening now" as "deployment
    healthy". Try cheaper relief means in turn:
    - effective KV dtype's per-element footprint exceeds fp8's -> switch to fp8
      (medium risk, brief restart)
    - otherwise escalate to a GPU pool change suggestion (high risk, target
      pool must be chosen manually)

    Switching to fp8 is also bound by ``minimum_quality_retention`` (same check
    as the KV-high optimization branch and plan-side candidate filtering):
    when the user-declared quality constraint is stricter than fp8's retention,
    skip the dtype switch and fall through to the pool-change fallback -- a
    different tier of relief, not accepting on the user's behalf a quality loss
    they explicitly rejected, keeping the fallback chain intact.
    """
    effective_kv = _effective_kv_dtype(plan)
    current_kv_bytes = KV_DTYPE_BYTES.get(effective_kv, 2.0)
    min_quality = (
        constraints.minimum_quality_retention if constraints is not None else None
    )
    fp8_target_retention = combined_quality_retention(plan.precision, "fp8")
    quality_allows_fp8 = min_quality is None or quality_retention_meets(
        plan.precision, "fp8", min_quality
    )
    if current_kv_bytes > _FP8_KV_BYTES and quality_allows_fp8:
        return ReconcileAction(
            action="change_kv_cache_dtype",
            field="kv_cache_dtype",
            from_value=plan.kv_cache_dtype,
            to_value="fp8",
            reason=(
                f"{reason}; max_num_seqs already at floor, "
                "switching to fp8 KV cache to relieve memory pressure"
            ),
            confidence=0.75,
        )
    if current_kv_bytes > _FP8_KV_BYTES:
        dtype_reason = (
            f"{reason}; max_num_seqs already at floor, and switching to fp8 KV "
            f"cache is blocked by the declared minimum_quality_retention "
            f"({min_quality} > {fp8_target_retention}), so a "
            "larger-memory GPU pool is suggested instead"
        )
    else:
        # The wording must reference the **effective** KV dtype: the reason we
        # got here is "per-element footprint no higher than fp8", which could be
        # fp8, int8 (1B) or int4 (0.5B). Hardcoding "already fp8" previously
        # misstated the current dtype on int4/int8 deployments, misleading the
        # operator's judgment of the deployment's real state.
        dtype_reason = (
            f"{reason}; max_num_seqs already at floor and KV cache dtype "
            f"({effective_kv}) already at its lowest-overhead option, "
            "suggesting a larger-memory GPU pool instead"
        )
    return ReconcileAction(
        action="change_gpu_pool",
        field="gpu_pool",
        from_value=plan.gpu_pool,
        to_value="",
        reason=dtype_reason,
        confidence=0.60,
    )


def _tp_halving_overflows_memory(
    plan: DeploymentPlan, kv_utilization: float | None = None
) -> tuple[bool, str]:
    """Whether per-GPU memory cannot fit after halving TP, and the basis for
    that judgment.

    Both weights and KV are sharded by 1/tp; halving TP roughly doubles each
    GPU's usage. If (1 - memory_headroom) is already used, after halving it is
    about 2x -- past 100% an OOM is inevitable, and OOM is exactly the symptom
    that triggers scale-up; giving such a suggestion amplifies the problem in
    place.

    Take the more conservative of two criteria:
    - the plan snapshot's estimated_memory_headroom is an estimate **at planning time**;
    - the observed KV utilization is the real usage under **the current
      traffic** -- the traffic triggering the scale-up was never included in the
      plan estimate; the snapshot alone underestimates memory pressure.
      Doubling more than half of the KV utilization overflows.

    Old plan files lack estimated_peak_memory_per_gpu_gb /
    estimated_memory_headroom (deserialized as 0); judgment is impossible, so
    treat "unknown as non-blocking" and still suggest change_tp.
    Note only peak <= 0 can mean "unknown": new artifacts'
    estimated_memory_headroom is ``max(0, ...)`` and 0 legitimately means
    "100% used"; treating 0 as unknown would allow the inevitably-OOM TP halving.
    """
    if kv_utilization is not None and _above_ratio_threshold(kv_utilization, 0.5):
        return True, (
            "observed KV cache utilization "
            f"{_format_percent(kv_utilization, reference=0.5)}"
        )
    if plan.estimated_peak_memory_per_gpu_gb <= 0:
        return False, ""
    used_ratio = 1.0 - plan.estimated_memory_headroom
    if _above_ratio_threshold(used_ratio, 0.5):
        return True, (
            f"per-GPU memory already {_format_percent(used_ratio, reference=0.5)} "
            "used (plan estimate)"
        )
    return False, ""


def _append_scale_up(
    candidates: list[ReconcileAction],
    plan: DeploymentPlan,
    constraints: SloConstraints | None,
    reason: str,
    confidence: float,
    kv_utilization: float | None = None,
    target_replicas: int | None = None,
) -> None:
    """Append a scale-up candidate, respecting hard GPU-count constraints.

    - Still within the GPU cap -> scale_replicas +1
    - Cap reached -> suggest switching to a smaller-TP / higher-compute GPU pool
      (high risk, manual confirmation required)
    """
    gpus_per_replica = max(plan.tensor_parallel * plan.pipeline_parallel, 1)
    next_total = (plan.replicas + 1) * gpus_per_replica
    # There are two cap conventions: the SLO's maximum_gpu_count is the
    # **budget**, the pool capacity recorded in the plan (gpu_pool_capacity) is
    # the cluster's **physical** limit; take the smaller. Budget alone would
    # suggest configs with no GPUs left in the pool: with an 8-GPU pool and a
    # budget of 16, 2 replicas x TP4 (8 GPUs already used) would still be
    # advised to scale to 3 replicas = 12 GPUs -- a suggestion unexecutable on
    # this cluster.
    limits: list[tuple[str, int]] = []
    if constraints is not None:
        limits.append(("GPU budget", constraints.maximum_gpu_count))
    if plan.gpu_pool_capacity is not None:
        limits.append(("pool capacity", plan.gpu_pool_capacity))
    limit = min(limits, key=lambda item: item[1]) if limits else None

    if limit is None or next_total <= limit[1]:
        desired = (
            target_replicas if target_replicas is not None else plan.replicas + 1
        )
        desired = max(plan.replicas + 1, desired)
        if limit is not None:
            max_affordable = limit[1] // gpus_per_replica
            desired = min(desired, max(plan.replicas + 1, max_affordable))
        candidates.append(
            ReconcileAction(
                action="scale_replicas",
                field="replicas",
                from_value=plan.replicas,
                to_value=desired,
                reason=reason,
                confidence=confidence,
            )
        )
        return

    # GPU cap reached: scale-up not viable, escalate to a high-risk
    # reconfiguration suggestion
    # With TP already minimal (1), TP cannot go lower; suggest a
    # higher-compute / larger-memory GPU pool instead
    limit_name, max_gpus = limit
    usage = plan.replicas * gpus_per_replica
    # "Cap reached" covers two very different situations, previously both
    # written as "scaled to X (N/M GPUs used)":
    # - N == M: the cap is genuinely fully used; scale-up is not viable;
    # - N > M: the deployment itself **already exceeds** the cap (budget
    #   lowered, or the actual deployment disagrees with the plan).
    # The latter's "8/4 GPUs used" reads like "8 of 8 used"; readers cannot see
    # this is a compliance issue needing immediate attention, and the "scaled
    # to cap" wording implies the scale-up already happened.
    if usage > max_gpus:
        budget_note = (
            f"the deployment already uses {usage} GPUs, above the {limit_name} "
            f"of {max_gpus}"
        )
    else:
        budget_note = f"scaled to {limit_name} ({usage}/{max_gpus} GPUs used)"
    can_halve = plan.tensor_parallel > 1 and plan.tensor_parallel % 2 == 0
    overflows, memory_note = (
        _tp_halving_overflows_memory(plan, kv_utilization) if can_halve else (False, "")
    )
    if can_halve and not overflows:
        action = ReconcileAction(
            action="change_tp",
            field="tensor_parallel",
            from_value=plan.tensor_parallel,
            to_value=plan.tensor_parallel // 2,
            reason=f"{reason}; {budget_note}, suggesting smaller TP instead",
            confidence=min(confidence, 0.7),
        )
    elif can_halve:
        # Memory cannot fit the halved config: halving TP doubles per-GPU
        # weights+KV; if current usage is already over 50% (plan estimate or
        # observed KV utilization, either one), an OOM is inevitable after
        # halving -- and OOM is exactly the symptom triggering scale-up. Don't
        # give that suggestion; suggest a larger-memory pool instead (high risk,
        # manual confirmation required).
        action = ReconcileAction(
            action="change_gpu_pool",
            field="gpu_pool",
            from_value=plan.gpu_pool,
            to_value="",
            reason=(
                f"{reason}; {budget_note}, halving TP={plan.tensor_parallel} would "
                f"roughly double per-GPU memory ({memory_note}) "
                "and would not fit, suggesting a larger-memory GPU pool instead"
                # A pool change swaps GPU types, not GPU count: when over
                # budget this step still cannot bring the deployment back within
                # budget, so "the budget itself must be raised" must be stated
                # too, or readers will think the pool change solved it.
                + (
                    f"; the pool change keeps the same {usage} GPUs, so "
                    f"{limit_name} must be raised (or capacity freed)"
                    if usage > max_gpus
                    else ""
                )
            ),
            confidence=min(confidence, 0.6),
        )
    elif plan.tensor_parallel > 1:
        # With odd TP, tp//2 does not divide tp evenly, hence cannot be
        # guaranteed to divide the KV head count: for a GQA model with
        # kv_heads=5 the only legal TPs are 1/5, and 5//2=2 yields an illegal
        # config whose KV heads cannot be split evenly. This layer has no model
        # head count, so instead of inventing a halved value, suggest a pool
        # change for the operator to pick per pool specs (consistent with the
        # "be conservative under high uncertainty" principle).
        action = ReconcileAction(
            action="change_gpu_pool",
            field="gpu_pool",
            from_value=plan.gpu_pool,
            to_value="",
            reason=(
                f"{reason}; {budget_note}, TP={plan.tensor_parallel} is odd so it "
                "cannot be halved without breaking KV-head divisibility, "
                "suggesting a higher-compute GPU pool instead"
            ),
            confidence=min(confidence, 0.6),
        )
    else:
        action = ReconcileAction(
            action="change_gpu_pool",
            field="gpu_pool",
            from_value=plan.gpu_pool,
            to_value="",
            reason=(
                f"{reason}; {budget_note}, TP already minimal, "
                "suggesting a higher-compute GPU pool instead"
            ),
            confidence=min(confidence, 0.65),
        )
    candidates.append(action)


def _effective_kv_dtype(plan: DeploymentPlan) -> str:
    """Resolve ``auto`` to the actually effective KV dtype (auto follows the
    model weight precision)."""
    return plan.precision if plan.kv_cache_dtype == "auto" else plan.kv_cache_dtype

