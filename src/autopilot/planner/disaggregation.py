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

from autopilot.models.cluster import ClusterSpec
from autopilot.models.traffic import WorkloadSummary

# 与 analyzer 的 prefill-heavy 判据同源：input/output > 3 视为 prefill 主导。
DECODE_DOMINATED_IO_RATIO = 4.0


class DisaggregationAdvisory(BaseModel):
    """Two-pool P/D 分离建议（advisory，不改变推荐方案本身）."""

    trigger: str = Field(description="prefill_dominated 或 decode_dominated")
    prefill_pool_id: str
    decode_pool_id: str
    rationale: str
    # KV transfer / 跨池通信开销未被建模：这条建议是拓扑层面的判断，
    # 不是可执行的部署方案，必须把这一点写在报告里。
    caveat: str = (
        "KV cache transfer and cross-pool communication overhead are not "
        "modeled; treat this as a topology-level hint, not an executable "
        "deployment plan."
    )


def assess_disaggregation(
    workload: WorkloadSummary,
    cluster: ClusterSpec,
) -> DisaggregationAdvisory | None:
    """判断该负载/集群是否值得 P/D 分离，值得则给出两池分配建议."""
    pools = cluster.gpu_pools
    if len(pools) < 2:
        return None

    io_ratio = workload.input_tokens_p50 / workload.output_tokens_p50
    if workload.is_prefill_heavy:
        trigger = "prefill_dominated"
        # 不按 id 平局：两个池规格完全一致时，max/min 会选中同一个池，
        # 恰好触发下方的「单池不是分离」守卫，而不是靠 id 假装能拆分。
        prefill_pool = max(pools, key=lambda p: p.memory_gb)
        decode_pool = min(pools, key=lambda p: p.hourly_cost_per_gpu)
        rationale = (
            f"Input/output token ratio is {io_ratio:.1f} (> 3, prefill-heavy): "
            "prefill is compute-bound and competes with decode for the same "
            "batch budget. Running prefill on the higher-memory pool and "
            "decode on a separate cheaper pool decouples TTFT from ITL."
        )
    elif io_ratio <= 1 / DECODE_DOMINATED_IO_RATIO:
        trigger = "decode_dominated"
        prefill_pool = min(pools, key=lambda p: p.hourly_cost_per_gpu)
        decode_pool = max(pools, key=lambda p: p.memory_gb)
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
        # 两池判据收敛到同一个池（所有池规格一致）时不产出建议：
        # 单池上的「分离」不是分离。
        return None

    return DisaggregationAdvisory(
        trigger=trigger,
        prefill_pool_id=prefill_pool.id,
        decode_pool_id=decode_pool.id,
        rationale=rationale,
    )
