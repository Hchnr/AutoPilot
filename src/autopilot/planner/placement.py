"""Multi-pool placement advisory (competitive gap 5, SkyPilot-style).

Single-pool capacity is silently capped in the candidate generator: when
needed replicas exceed ``pool.count // tp``, the plan is clamped down and the
shortfall is invisible — the deployment runs, just under-provisioned.
When other pools of the SAME gpu type exist, the honest extension is to say
where the overflow should go, not to hide it.

Rules (deterministic, no profile access):
- Trigger only when the recommended plan is AT the pool's replica capacity
  (needed >= capacity); a pool with slack needs no split.
- Overflow goes to same-gpu-type pools, cheapest first — mixing GPU types
  inside one serving tier changes the per-replica capacity model, which
  AutoPilot does not do.
- Fully absorbable overflow -> placements; partially absorbable ->
  placements plus an explicit ``shortfall`` count. A shortfall is
  disclosed, never silently dropped.
- Caveat: AutoPilot does not model cross-pool request routing or KV
  locality loss; split placement typically costs a few percent of
  throughput. The operator fronts the pools with a sharded router.
"""

from __future__ import annotations

from autopilot.models.cluster import ClusterSpec, GpuPool
from autopilot.models.plan import DeploymentPlan
from autopilot.models.traffic import WorkloadSummary
from autopilot.planner.candidate_generator import _estimate_replicas

CAVEAT = (
    "Cross-pool request routing and KV locality loss are not modeled; "
    "front the pools with a sharded router (e.g. SGLang router / anycast LB)."
)


def _pool_by_id(cluster: ClusterSpec, pool_id: str) -> GpuPool | None:
    for pool in cluster.gpu_pools:
        if pool.id == pool_id:
            return pool
    return None


def assess_multi_pool_placement(
    workload: WorkloadSummary,
    cluster: ClusterSpec,
    recommended: DeploymentPlan,
    minimum_capacity_headroom: float,
) -> dict | None:
    """When the pool is at capacity and other pools of the same GPU type exist, suggest where to place the overflow replicas."""
    pool = _pool_by_id(cluster, recommended.gpu_pool)
    if pool is None:
        return None

    gpus_per_replica = recommended.tensor_parallel * recommended.pipeline_parallel
    capacity = pool.count // gpus_per_replica
    # Pool not at capacity: the recommended plan itself fits, no split needed.
    if recommended.replicas < capacity:
        return None

    needed = _estimate_replicas(
        workload, recommended.max_num_seqs, minimum_capacity_headroom
    )
    overflow = needed - capacity
    if overflow <= 0:
        return None

    others = [
        p
        for p in cluster.gpu_pools
        if p.gpu_type == pool.gpu_type and p.id != pool.id
    ]
    if not others:
        return None

    overflow = needed - capacity
    placements = [{"pool_id": pool.id, "replicas": capacity}]
    for candidate in sorted(others, key=lambda p: p.hourly_cost_per_gpu):
        if overflow <= 0:
            break
        absorb = min(overflow, candidate.count // gpus_per_replica)
        if absorb <= 0:
            continue
        placements.append({"pool_id": candidate.id, "replicas": absorb})
        overflow -= absorb

    placement = {
        "total_replicas": recommended.replicas,
        "placements": placements,
        "caveat": CAVEAT,
    }
    if overflow > 0:
        placement["shortfall"] = overflow
    return placement
