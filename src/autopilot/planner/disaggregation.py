"""Prefill/decode disaggregation advisory.

Competitors (Dynamo Planner, llm-d) treat prefill/decode disaggregation as a
core capability: prefill is compute-bound, decode is memory-bandwidth-bound,
and collocating both phases on the same replicas couples their SLOs. AutoPilot
plans a single collocated topology today; a full two-pool P/D plan needs KV
transfer modeling that the memory estimator does not have yet. What we CAN do
honestly is detect the workload shapes where disaggregation typically wins
and disclose which two pools should host which phase — as an advisory, with
the unmodeled overhead stated, never as the recommended plan itself.

Rules (deterministic, no profile access):
- Need >= 2 distinct GPU pools and a workload dominated by one phase:
  prefill-heavy (input/output token ratio > 3, same threshold as the analyzer)
  or decode-dominated (output/input >= 4).
- Prefill pool = highest memory per GPU (prefill bursts eat activation memory);
  decode pool = cheapest per GPU hour (decode scales with KV footprint, cost
  dominates steady-state).
- Both pools must differ from each other; if they collapse to one pool the
  advisory is None (a "disaggregated" plan on one pool is not disaggregation).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from autopilot.models.cluster import ClusterSpec, GpuPool
from autopilot.models.traffic import WorkloadSummary

# Same basis as the analyzer's prefill-heavy rule: input/output > 3 means prefill-dominated.
DECODE_DOMINATED_IO_RATIO = 4.0

# A spot pool priced within this factor of the cheapest on-demand option is
# not worth the reclamation risk for a long-running phase (decode or the
# dedicated prefill pool in a decode-dominated workload): one reclamation
# interrupts every in-flight request and the KV state living on that pool.
# Above the band the spot discount is real money, so the cheapest pool wins
# and the spot risk is disclosed instead of silently avoided.
SPOT_PREFERENCE_BAND = 1.10


def _cheapest_stable_pool(pools: list[GpuPool]) -> GpuPool:
    """Cheapest pool, preferring on-demand within the spot preference band.

    Spot pools are only chosen when they undercut every on-demand pool by
    more than 10% — i.e. the discount is too large to leave on the table.
    Ties are not broken by id: identical pools collapse to one pick, which
    triggers the "single pool is not disaggregation" guard in the caller.
    """
    on_demand = [p for p in pools if p.pricing_model == "on_demand"]
    if not on_demand:
        return min(pools, key=lambda p: p.hourly_cost_per_gpu)
    floor = min(p.hourly_cost_per_gpu for p in on_demand)
    spot = [p for p in pools if p.pricing_model == "spot"]
    if spot:
        cheapest_spot = min(spot, key=lambda p: p.hourly_cost_per_gpu)
        # Spot only wins when it undercuts the on-demand floor by more than
        # the band (floor / 1.10 ≈ more than 10% cheaper); a marginal
        # discount is not worth reclamation risk for a long-running phase.
        if cheapest_spot.hourly_cost_per_gpu < floor / SPOT_PREFERENCE_BAND:
            return cheapest_spot
    stable = [p for p in on_demand if p.hourly_cost_per_gpu <= floor * SPOT_PREFERENCE_BAND]
    return min(stable, key=lambda p: p.hourly_cost_per_gpu)


def _largest_stable_memory_pool(pools: list[GpuPool]) -> GpuPool:
    """Largest per-GPU memory, preferring on-demand when tied.

    The decode phase is long-running: its KV state lives on the pool and a
    spot reclamation would drop every in-flight request. When a spot pool
    ties on memory with an on-demand pool, take the on-demand one; a memory
    advantage large enough to be the unique maximum still wins (KV capacity
    is the binding constraint there).
    """
    floor = max(p.memory_gb for p in pools)
    tied = [p for p in pools if p.memory_gb >= floor - 1e-9]
    stable = [p for p in tied if p.pricing_model == "on_demand"] or tied
    return max(stable, key=lambda p: p.memory_gb)


class DisaggregationAdvisory(BaseModel):
    """Two-pool P/D disaggregation advisory (advisory only; does not change the recommended plan itself)."""

    trigger: str = Field(description="prefill_dominated or decode_dominated")
    prefill_pool_id: str
    decode_pool_id: str
    rationale: str
    # KV transfer / cross-pool communication overhead is not modeled: this
    # advisory is a topology-level judgment, not an executable deployment
    # plan, and that must be stated in the report.
    caveat: str = (
        "KV cache transfer and cross-pool communication overhead are not "
        "modeled; treat this as a topology-level hint, not an executable "
        "deployment plan."
    )


def assess_disaggregation(
    workload: WorkloadSummary,
    cluster: ClusterSpec,
) -> DisaggregationAdvisory | None:
    """Judge whether the workload/cluster is worth P/D disaggregation and, if so, suggest a two-pool assignment."""
    pools = cluster.gpu_pools
    if len(pools) < 2:
        return None

    io_ratio = workload.input_tokens_p50 / workload.output_tokens_p50
    if workload.is_prefill_heavy:
        trigger = "prefill_dominated"
        # Do not tie-break by id: when two pools are identical, max/min would
        # pick the same pool, which exactly triggers the "single pool is not
        # disaggregation" guard below, rather than pretending an id-based split.
        prefill_pool = max(pools, key=lambda p: p.memory_gb)
        decode_pool = _cheapest_stable_pool(pools)
        rationale = (
            f"Input/output token ratio is {io_ratio:.1f} (> 3, prefill-heavy): "
            "prefill is compute-bound and competes with decode for the same "
            "batch budget. Running prefill on the higher-memory pool and "
            "decode on a separate cheaper pool decouples TTFT from ITL."
        )
    elif io_ratio <= 1 / DECODE_DOMINATED_IO_RATIO:
        trigger = "decode_dominated"
        # Prefill churns and is interrupt-tolerant, so the raw cheapest pool
        # (spot included) is fine for it; decode keeps the stable-memory rule.
        prefill_pool = min(pools, key=lambda p: p.hourly_cost_per_gpu)
        decode_pool = _largest_stable_memory_pool(pools)
        rationale = (
            f"Input/output token ratio is {io_ratio:.2f} (<= "
            f"{1 / DECODE_DOMINATED_IO_RATIO:.2f}, decode-dominated): long "
            "decodes grow the KV footprint and interleave poorly with new "
            "prefills. A dedicated decode pool with more memory per GPU keeps "
            "ITL stable while prefill churns on the cheaper pool."
        )
    else:
        return None

    if prefill_pool.id == decode_pool.id:
        # When both pools collapse to one (all pools identical), no advisory:
        # "disaggregation" on a single pool is not disaggregation.
        return None

    return DisaggregationAdvisory(
        trigger=trigger,
        prefill_pool_id=prefill_pool.id,
        decode_pool_id=decode_pool.id,
        rationale=rationale,
    )
