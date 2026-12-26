"""Memory-pressure decision branches (OOM, KV critical, KV high)."""

from autopilot.estimator.memory import KV_DTYPE_BYTES
from autopilot.formatting import format_percent as _format_percent
from autopilot.models import ReconcileAction
from autopilot.planner.candidate_generator import (
    MIN_MAX_NUM_SEQS,
    combined_quality_retention,
    quality_retention_meets,
)
from autopilot.reconciler.decision import actions
from autopilot.reconciler.decision.constants import (
    _FP8_KV_BYTES,
    KV_CACHE_CRITICAL_THRESHOLD,
    KV_CACHE_HIGH_THRESHOLD,
)
from autopilot.reconciler.decision.context import DecisionContext
from autopilot.reconciler.decision.signals import _above_ratio_threshold

_effective_kv_dtype = actions._effective_kv_dtype


def generate_oom_candidates(ctx: DecisionContext) -> None:
    plan = ctx.plan
    constraints = ctx.constraints
    oom_recent = ctx.oom_recent
    oom_recent_phrase = ctx.oom_recent_phrase
    candidates = ctx.buffer.candidates
    _tag = ctx.buffer.tag
    _memory_relief_action = actions._memory_relief_action
    #    windows count: cumulative totals would let a single OOM from 17 windows
    #    ago -- steady ever after -- keep triggering a pool change (requires
    #    restart).
    if oom_recent > 0:
        # The floor must match the planner's (MIN_MAX_NUM_SEQS): the planner
        # never produces a smaller max_num_seqs; if this dropped to 9, the next
        # plan would bounce back to >=16, oscillating OOM->9->16->OOM; already
        # at the floor, it should likewise escalate to lowering KV precision /
        # changing pool instead of pushing concurrency further down.
        reduced = max(int(plan.max_num_seqs * 0.6), MIN_MAX_NUM_SEQS)
        # Only emit an action when max_num_seqs can actually be lowered;
        # otherwise it would produce a no-op or even an action that raises
        # concurrency, worsening the OOM
        if reduced < plan.max_num_seqs:
            candidates.append(
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value=plan.max_num_seqs,
                    to_value=reduced,
                    reason=(
                        f"OOM detected ({oom_recent_phrase}), "
                        "aggressively reducing max_num_seqs"
                    ),
                    confidence=0.95,
                )
            )
        else:
            # Concurrency already at the floor: cannot lower it, and silently
            # doing nothing is not an option either -- otherwise the report
            # would misreport "OOM happening now" as "deployment healthy". Try
            # cheaper memory-relief means in turn, escalating to a high-risk
            # pool-change suggestion (manual confirmation) when none is viable.
            candidates.append(
                _memory_relief_action(
                    plan,
                    reason=f"OOM detected ({oom_recent_phrase})",
                    constraints=constraints,
                )
            )

    _tag("oom")


def generate_kv_critical_candidate(ctx: DecisionContext) -> None:
    plan = ctx.plan
    constraints = ctx.constraints
    current_kv = ctx.current_kv
    candidates = ctx.buffer.candidates
    _tag = ctx.buffer.tag
    _memory_relief_action = actions._memory_relief_action
    critical_reason = (
        "KV cache utilization critical ("
        f"{_format_percent(current_kv, reference=KV_CACHE_CRITICAL_THRESHOLD)} "
        "in the latest window)"
    )
    if _above_ratio_threshold(current_kv, KV_CACHE_CRITICAL_THRESHOLD):
        reduced = max(int(plan.max_num_seqs * 0.75), MIN_MAX_NUM_SEQS)
        # Only emit an action when max_num_seqs can actually be lowered, to
        # avoid a no-op monopolizing the cooldown window; when concurrency
        # cannot be lowered, fall back to memory relief / pool change as above.
        if reduced < plan.max_num_seqs:
            candidates.append(
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value=plan.max_num_seqs,
                    to_value=reduced,
                    reason=f"{critical_reason}, reducing max_num_seqs to prevent OOM",
                    confidence=0.90,
                )
            )
        else:
            candidates.append(
                _memory_relief_action(plan, reason=critical_reason, constraints=constraints)
            )

    _tag("kv_critical")

def generate_kv_high_candidate(ctx: DecisionContext) -> None:
    plan = ctx.plan
    analysis = ctx.analysis
    constraints = ctx.constraints
    avg_kv = ctx.avg_kv
    candidates = ctx.buffer.candidates
    _tag = ctx.buffer.tag
    # 4. KV cache high (optimization, switch to FP8)
    # Only switch when the existing KV dtype's per-element footprint exceeds fp8's:
    # - auto follows the weight precision; with fp8 weights auto == fp8 (no-op)
    # - int8 and fp8 are both 1 byte (no-op)
    # - int4 is only 0.5 bytes; switching to fp8 doubles the footprint (harmful)
    current_kv_bytes = KV_DTYPE_BYTES.get(_effective_kv_dtype(plan), 2.0)
    if _above_ratio_threshold(avg_kv, KV_CACHE_HIGH_THRESHOLD):
        if current_kv_bytes > _FP8_KV_BYTES:
            # Quality-constraint consistency: plan-side candidate generation
            # filters fp8 KV candidates by minimum_quality_retention (combined
            # retention of weight precision x effective KV dtype); with a
            # user-declared 0.999 the planner never recommends fp8 plans. If
            # reconcile ignored the same constraint and switched dtype to fp8
            # when KV is high, it would accept on the user's behalf a quality
            # loss they explicitly rejected (weight loss under fp8/int8 weights
            # counts too -- not just the KV factor). Reuse the planner's
            # combined-retention check here; when blocked by the constraint,
            # disclose explicitly rather than skipping silently.
            fp8_retention = combined_quality_retention(plan.precision, "fp8")
            min_quality = (
                constraints.minimum_quality_retention
                if constraints is not None
                else None
            )
            if min_quality is not None and not quality_retention_meets(
                plan.precision, "fp8", min_quality
            ):
                analysis["kv_dtype_quality_blocked"] = {
                    "minimum_quality_retention": min_quality,
                    "fp8_quality_retention": fp8_retention,
                }
            else:
                candidates.append(
                    ReconcileAction(
                        action="change_kv_cache_dtype",
                        field="kv_cache_dtype",
                        from_value=plan.kv_cache_dtype,
                        to_value="fp8",
                        reason=f"KV cache utilization high ({_format_percent(avg_kv, reference=KV_CACHE_HIGH_THRESHOLD)}), switching to fp8 KV cache to save memory",
                        confidence=0.75,
                    )
                )
        else:
            # The effective KV dtype is already at the lowest footprint (see
            # check above); dtype cannot be lowered further this cycle. The
            # "no automated relief" conclusion must wait until the candidate
            # list is formed (see the unified flag below), because lowering the
            # batch / scaling up / changing pool are also relief means.
            pass

    _tag("kv_high")
