"""Review a declared MoE placement against per-rank memory observations.

This is an advisory budget check, not a model-serving planner. No dense-model
weight, KV, throughput or expert-routing formula is applied here.
"""

from datetime import datetime
from typing import Literal

from pydantic import ConfigDict, Field, field_validator

from autopilot.models.base import StrictInputModel


class _Input(StrictInputModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ExpertLayer(_Input):
    layer: int = Field(ge=0, le=10000)
    expert_count: int = Field(ge=1, le=10000)
    experts_per_token: int = Field(ge=1, le=10000)


class ExpertPlacement(_Input):
    layer: int = Field(ge=0, le=10000)
    expert: int = Field(ge=0, le=9999)


Component = Literal["weights_gib", "kv_cache_gib", "runtime_workspace_gib", "other_gib"]
Source = Literal["measured", "estimated", "assumed", "mixed", "unknown"]


class MemoryEvidence(_Input):
    source: Source = "unknown"
    component_sources: dict[Component, Source] = Field(default_factory=dict)
    evidence: str | None = Field(default=None, min_length=1)
    measured_at: datetime | None = None
    samples: int | None = Field(default=None, ge=1, le=1000000000)
    tested_context_tokens: int | None = Field(default=None, ge=1, le=1000000000)
    tested_concurrency: int | None = Field(default=None, ge=1, le=1000000000)
    # Components must be disjoint; measured values should be per-component
    # maxima for this rank and configuration over the declared test workload.
    weights_gib: float | None = Field(default=None, gt=0, le=1e9)
    kv_cache_gib: float | None = Field(default=None, ge=0, le=1e9)
    runtime_workspace_gib: float | None = Field(default=None, ge=0, le=1e9)
    other_gib: float | None = Field(default=None, ge=0, le=1e9)
    disjoint_components: bool | None = None

    @field_validator("measured_at")
    @classmethod
    def timezone_required(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("measured_at must include a timezone")
        return value


class Rank(_Input):
    rank: int = Field(ge=0, le=255)
    node: str | None = Field(default=None, min_length=1)
    gpu: str | None = Field(default=None, min_length=1)
    gpu_type: str | None = Field(default=None, min_length=1)
    gpu_memory_gib: float | None = Field(default=None, gt=0, le=1e9)
    reserve_gib: float | None = Field(default=None, ge=0, le=1e9)
    experts: list[ExpertPlacement] = Field(default_factory=list, max_length=10000)
    memory: MemoryEvidence = Field(default_factory=MemoryEvidence)


class MoEScenario(_Input):
    model: str | None = Field(default=None, min_length=1)
    model_revision: str | None = Field(default=None, min_length=1)
    backend: str | None = Field(default=None, min_length=1)
    backend_version: str | None = Field(default=None, min_length=1)
    precision: str | None = Field(default=None, min_length=1)
    kv_dtype: str | None = Field(default=None, min_length=1)
    tensor_parallel: int | None = Field(default=None, ge=1, le=256)
    pipeline_parallel: int | None = Field(default=None, ge=1, le=256)
    expert_parallel: int | None = Field(default=None, ge=1, le=256)
    rank_count: int | None = Field(default=None, ge=1, le=256)
    context_tokens: int | None = Field(default=None, ge=1, le=1000000000)
    concurrency: int | None = Field(default=None, ge=1, le=1000000000)
    placement_mode: Literal["whole_experts_per_rank"] | None = None
    expert_layers: list[ExpertLayer] = Field(default_factory=list, max_length=1024)
    ranks: list[Rank] = Field(default_factory=list, max_length=256)


def evaluate_moe_memory(scenario: MoEScenario) -> dict:
    """Validate declared coverage and compare sampled component maxima to budget."""
    missing: list[str] = []
    for field in (
        "model", "model_revision", "backend", "backend_version", "precision", "kv_dtype",
        "tensor_parallel", "pipeline_parallel", "expert_parallel", "rank_count",
        "context_tokens", "concurrency", "placement_mode",
    ):
        if getattr(scenario, field) is None:
            missing.append(field)
    layers = {layer.layer: layer for layer in scenario.expert_layers}
    if sum(layer.expert_count for layer in scenario.expert_layers) > 10000:
        raise ValueError("total experts across layers exceeds 10000")
    if len(layers) != len(scenario.expert_layers):
        raise ValueError("expert_layers contains duplicate layer IDs")
    if not layers:
        missing.append("expert_layers")
    for layer in layers.values():
        if layer.experts_per_token > layer.expert_count:
            raise ValueError(f"layer {layer.layer}: experts_per_token exceeds expert_count")
    ranks = {rank.rank: rank for rank in scenario.ranks}
    if len(ranks) != len(scenario.ranks):
        raise ValueError("duplicate rank IDs")
    if scenario.rank_count is not None:
        for field in ("tensor_parallel", "pipeline_parallel", "expert_parallel"):
            value = getattr(scenario, field)
            if value is not None and value > scenario.rank_count:
                raise ValueError(f"{field} exceeds rank_count")
        if any(i >= scenario.rank_count for i in ranks):
            raise ValueError("rank ID exceeds rank_count")
        for i in range(scenario.rank_count):
            if i not in ranks:
                missing.append(f"ranks[{i}]")
    if not ranks:
        missing.append("ranks")
    owners: dict[tuple[int, int], list[int]] = {}
    results = []
    devices: dict[tuple[str, str], int] = {}
    for rank in scenario.ranks:
        for field in ("node", "gpu", "gpu_type", "gpu_memory_gib", "reserve_gib"):
            if getattr(rank, field) is None:
                missing.append(f"ranks[{rank.rank}].{field}")
        if rank.node is not None and rank.gpu is not None:
            device = (rank.node, rank.gpu)
            if device in devices:
                missing.append(f"ranks[{rank.rank}].gpu shared with rank {devices[device]}")
            devices[device] = rank.rank
        seen = set()
        for placement in rank.experts:
            key = (placement.layer, placement.expert)
            if key in seen:
                raise ValueError(f"rank {rank.rank}: duplicate expert {key}")
            seen.add(key)
            definition = layers.get(placement.layer)
            if definition is None or placement.expert >= definition.expert_count:
                raise ValueError(f"rank {rank.rank}: unknown expert {key}")
            owners.setdefault(key, []).append(rank.rank)
        mem = rank.memory
        prefix = f"ranks[{rank.rank}].memory"
        for field in ("evidence", "measured_at", "samples", "tested_context_tokens", "tested_concurrency",
                      "weights_gib", "kv_cache_gib", "runtime_workspace_gib", "other_gib"):
            if getattr(mem, field) is None:
                missing.append(f"{prefix}.{field}")
        if mem.source != "measured":
            missing.append(f"{prefix}.source=measured")
        for component in ("weights_gib", "kv_cache_gib", "runtime_workspace_gib", "other_gib"):
            if mem.component_sources.get(component) != "measured":
                missing.append(f"{prefix}.component_sources.{component}=measured")
        if mem.disjoint_components is not True:
            missing.append(f"{prefix}.disjoint_components=true")
        if mem.tested_context_tokens is not None and scenario.context_tokens is not None and mem.tested_context_tokens < scenario.context_tokens:
            missing.append(f"{prefix}.tested_context_tokens below requested context")
        if mem.tested_concurrency is not None and scenario.concurrency is not None and mem.tested_concurrency < scenario.concurrency:
            missing.append(f"{prefix}.tested_concurrency below requested concurrency")
        parts = (mem.weights_gib, mem.kv_cache_gib, mem.runtime_workspace_gib, mem.other_gib)
        total = sum(x for x in parts if x is not None) if all(x is not None for x in parts) else None
        budget = (rank.gpu_memory_gib - rank.reserve_gib if rank.gpu_memory_gib is not None
                  and rank.reserve_gib is not None else None)
        results.append({
            "rank": rank.rank, "node": rank.node, "gpu": rank.gpu, "gpu_type": rank.gpu_type,
            "memory_source": mem.source, "memory_evidence": mem.model_dump(mode="json"),
            "component_sum_gib": total, "usable_budget_gib": budget,
            "remaining_gib": budget - total if budget is not None and total is not None else None,
            "sum_within_declared_budget": total <= budget if budget is not None and total is not None else None,
        })
    unplaced = []
    replicated = []
    for layer in scenario.expert_layers:
        for expert in range(layer.expert_count):
            rank_ids = owners.get((layer.layer, expert), [])
            if not rank_ids:
                unplaced.append({"layer": layer.layer, "expert": expert})
            elif len(rank_ids) > 1:
                replicated.append({"layer": layer.layer, "expert": expert, "ranks": rank_ids})
    if unplaced:
        missing.append("expert_placement_incomplete")
    over_budget = [r["rank"] for r in results if r["sum_within_declared_budget"] is False]
    status = "unknown" if missing else ("over_declared_budget" if over_budget else "within_declared_budget")
    return {
        "kind": "moe_memory_what_if", "status": status, "advisory_only": True,
        "declared_scenario": scenario.model_dump(mode="json"),
        "missing_or_insufficient": missing, "unplaced_experts": unplaced,
        "replicated_experts": replicated, "per_rank": results, "over_budget_ranks": over_budget,
        "limitations": [
            "This checks declared component sums against per-rank budgets; it is not a runnable deployment plan or a guarantee of feasibility.",
            "Evidence, expert placement, rank-to-GPU mapping, backend version and tested workload are user declarations and are not independently verified.",
            "A measured maximum is limited to sampled workloads and may underestimate unobserved peak memory; reserve is user supplied.",
            "Whole-expert placement only; partial expert sharding, CPU offload, dynamic expert loading and shared-GPU contention are not modeled.",
            "Inter-node networking, routing balance, capacity, throughput, latency and runtime compatibility are not evaluated.",
        ],
    }
