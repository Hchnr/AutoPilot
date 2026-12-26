"""Trailing advisory disclosures written after candidate generation."""

from autopilot.reconciler.decision import actions
from autopilot.reconciler.decision.constants import KV_CACHE_HIGH_THRESHOLD
from autopilot.reconciler.decision.context import DecisionContext
from autopilot.reconciler.decision.signals import (
    _above_ratio_threshold,
    _trailing_streak,
)


def record_advisories(ctx: DecisionContext) -> None:
    plan = ctx.plan
    analysis = ctx.analysis
    constraints = ctx.constraints
    avg_kv = ctx.avg_kv
    current_kv = ctx.current_kv
    kv_utils = ctx.kv_utils
    windows = ctx.windows
    candidates = ctx.buffer.candidates
    _relieves_kv_pressure = actions._relieves_kv_pressure
    # "KV high but no automated relief" must be judged only after the candidate
    # list is formed: as long as this cycle contains any genuine memory-saving
    # suggestion (lower batch / switch to a lower-footprint dtype / scale up /
    # move to a larger-memory pool), "no automated means can reduce memory
    # pressure" would be a lie. Previously this flag was set unconditionally
    # during candidate generation; decision_log.md would recommend
    # max_num_seqs 128 -> 96 (lowering KV usage) while claiming in Unresolved
    # Signals that no automated relief was available and suggesting manual
    # scale-up.
    if (
        _above_ratio_threshold(avg_kv, KV_CACHE_HIGH_THRESHOLD)
        and not any(_relieves_kv_pressure(a) for a in candidates)
        # When the dtype switch was blocked by the quality constraint, "the
        # effective dtype is already at lowest footprint" is false: observed
        # with bf16 weights + minimum_quality_retention 0.999 the terminal
        # printed two lines in a row -- first "the effective KV dtype is
        # already at its lowest-overhead option, no automated relief: manually
        # evaluate scaling up or moving to a larger-memory pool", immediately
        # followed by "the fp8 switch is blocked by the quality constraint".
        # The real cause is that constraint (relaxing it would halve KV), not
        # that no cheaper dtype exists; the first sentence would push operators
        # toward buying GPUs. The quality block already has a dedicated
        # disclosure key, so do not set this flag again.
        and "kv_dtype_quality_blocked" not in analysis
    ):
        # Risk signals exist but there is genuinely no automated relief: must
        # not be silently swallowed, otherwise the output layer would misreport
        # "KV already at 92%" as deployment health.
        analysis["kv_high_unactionable"] = True

    # This deployment's footprint and remaining headroom in the pool. Every
    # "please scale out manually" suggestion in the output layer first needs to
    # know how many GPUs remain: observed with a 4-GPU pool and plan
    # replicas=1 x TP4 (exactly full), the report printed
    # `GPU Pool Capacity: 4 GPUs` alongside "consider scaling out", while one
    # more replica needs 4 GPUs -- none left. Here we only add the facts; the
    # judgment is left to the output layer.
    if plan.gpu_pool_capacity is not None:
        used_gpus = plan.replicas * plan.tensor_parallel * plan.pipeline_parallel
        analysis["gpu_footprint"] = {
            "used": used_gpus,
            "capacity": plan.gpu_pool_capacity,
            "spare": max(plan.gpu_pool_capacity - used_gpus, 0),
            "gpus_per_replica": plan.tensor_parallel * plan.pipeline_parallel,
        }

    # The latest window just crossed the high watermark but the all-time mean
    # hasn't: "sustained high -> switch to fp8" looks at long-term occupancy,
    # so dtype should not be changed on this basis now; but that is not health.
    # Observed: 9 windows of KV 50%->92% (mean 70%) with latency and GPU normal
    # -- the report printed "KV max=92%" alongside "No action needed / the
    # deployment is within acceptable range", describing a window climbing
    # toward critical as an acceptable state. Here we only add disclosure, no
    # new actions.
    if (
        _above_ratio_threshold(current_kv, KV_CACHE_HIGH_THRESHOLD)
        and not _above_ratio_threshold(avg_kv, KV_CACHE_HIGH_THRESHOLD)
        and not any(_relieves_kv_pressure(a) for a in candidates)
    ):
        analysis["kv_high_rising"] = {
            "latest_kv": current_kv,
            "avg_kv": avg_kv,
            "windows": len(kv_utils),
            # Number of consecutively over-line windows: 1 window differs in
            # urgency from "already 3 consecutive windows over the line"; the
            # report must distinguish them, not just give an "over the line"
            # boolean.
            "windows_above_high": _trailing_streak(
                windows,
                kv_utils,
                lambda v: _above_ratio_threshold(v, KV_CACHE_HIGH_THRESHOLD),
            ),
        }

    # The plan's own GPU footprint may already be out of bounds: when
    # replicas x TP x PP exceeds the pool capacity or SLO budget, every
    # subsequent "can we scale further" judgment rests on a false baseline, and
    # healthy-metric cycles would still output "the deployment is within
    # acceptable range". Observed: 3 replicas x TP4 = 12 GPUs, pool capacity 8,
    # SLO budget 8, all metrics normal -- the same artifact said Replicas: 3
    # and GPU Pool Capacity: 8 GPUs with the conclusion "acceptable": two
    # contradictory statements, neither hinting the plan needs fixing.
    gpus_per_replica = max(plan.tensor_parallel * plan.pipeline_parallel, 1)
    footprint = plan.replicas * gpus_per_replica
    plan_limits: list[tuple[str, int]] = []
    if constraints is not None and constraints.maximum_gpu_count is not None:
        plan_limits.append(("GPU budget", constraints.maximum_gpu_count))
    if plan.gpu_pool_capacity is not None:
        plan_limits.append(("pool capacity", plan.gpu_pool_capacity))
    if plan_limits:
        limit_name, limit_value = min(plan_limits, key=lambda item: item[1])
        if footprint > limit_value:
            analysis["plan_over_capacity"] = {
                "replicas": plan.replicas,
                "gpus_per_replica": gpus_per_replica,
                "footprint": footprint,
                "limit_name": limit_name,
                "limit_value": limit_value,
            }

