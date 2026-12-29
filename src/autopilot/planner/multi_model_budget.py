"""Compare per-model plans against shared pool budgets as an advisory."""

from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from autopilot.loader import load_deployment_plan_document
from autopilot.models.base import StrictInputModel

Source = Literal["measured", "assumed", "mixed", "unknown"]


class SharedResources(StrictInputModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    cpu_cores: float | None = Field(default=None, ge=0, le=1e12)
    host_memory_gib: float | None = Field(default=None, ge=0, le=1e12)
    network_gbps: float | None = Field(default=None, ge=0, le=1e12)


class PoolBudget(StrictInputModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str = Field(min_length=1)
    gpu_type: str | None = Field(default=None, min_length=1)
    gpu_capacity: int | None = Field(default=None, ge=0, le=1000000000)
    hourly_cost_per_gpu: float | None = Field(default=None, ge=0, le=1e12)
    shared_resources: SharedResources = Field(default_factory=SharedResources)
    source: Source = "unknown"
    version: str | None = None


class ServiceBudget(StrictInputModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(min_length=1)
    plan: str = Field(min_length=1)
    target_replicas: int = Field(ge=0, le=1000000000)
    resources_per_replica: SharedResources = Field(default_factory=SharedResources)
    source: Source = "unknown"
    version: str | None = None


class MultiModelScenario(StrictInputModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    pools: list[PoolBudget] = Field(default_factory=list)
    services: list[ServiceBudget] = Field(min_length=1)
    currency: str | None = None

    @model_validator(mode="after")
    def unique_ids(self):
        ids = [pool.id for pool in self.pools]
        names = [service.name for service in self.services]
        if len(set(ids)) != len(ids):
            raise ValueError("pool IDs must be unique")
        if len(set(names)) != len(names):
            raise ValueError("service names must be unique")
        return self


def _budget(capacity: float | int | None, known: float | int, unknown: list[str]) -> dict:
    if capacity is not None and known > capacity:
        status = "exceeded"
    elif capacity is None or unknown:
        status = "unknown"
    else:
        status = "within_budget"
    return {
        "capacity": capacity,
        "known_demand": known,
        "unknown_services": unknown,
        "status": status,
    }


def estimate_multi_model_budget(scenario: MultiModelScenario, base_dir: Path) -> dict:
    """Assume dedicated integer GPUs for each model replica, then sum budgets."""
    pools = {pool.id: pool for pool in scenario.pools}
    grouped: dict[str, list[dict]] = {pool.id: [] for pool in scenario.pools}
    for service in scenario.services:
        plan_path = base_dir / service.plan
        plan, plan_document, plan_bytes = load_deployment_plan_document(plan_path)
        gpu_demand = service.target_replicas * plan.tensor_parallel * plan.pipeline_parallel
        if gpu_demand > 1_000_000_000_000:
            raise ValueError(f"GPU demand is too large for service {service.name!r}")
        grouped.setdefault(plan.gpu_pool, []).append({
            "name": service.name,
            "plan": service.plan,
            "plan_revision_sha256": sha256(plan_bytes).hexdigest(),
            "model": plan.profile_provenance.planned_model if plan.profile_provenance else None,
            "gpu_type": plan.gpu_type,
            "backend": plan.backend,
            "precision": plan.precision,
            "tp": plan.tensor_parallel,
            "pp": plan.pipeline_parallel,
            "target_replicas": service.target_replicas,
            "gpus_per_replica": plan.tensor_parallel * plan.pipeline_parallel,
            "gpu_demand": gpu_demand,
            "estimated_memory_per_gpu_gib": (
                plan.estimated_peak_memory_per_gpu_gb
                if "estimated_peak_memory_per_gpu_gb" in plan_document else None
            ),
            "memory_estimate_is_measured": False,
            "resources_per_replica": service.resources_per_replica.model_dump(),
            "source": service.source,
            "version": service.version,
        })

    pool_results: list[dict[str, Any]] = []
    for pool_id, services in grouped.items():
        pool = pools.get(pool_id)
        gpu_demand = sum(s["gpu_demand"] for s in services)
        resources = {}
        for field in ("cpu_cores", "host_memory_gib", "network_gbps"):
            missing = [
                s["name"] for s in services
                if s["target_replicas"] and s["resources_per_replica"][field] is None
            ]
            known = sum(
                s["target_replicas"] * s["resources_per_replica"][field]
                for s in services if s["resources_per_replica"][field] is not None
            )
            capacity = getattr(pool.shared_resources, field) if pool else None
            resources[field] = _budget(capacity, known, missing)
        price = pool.hourly_cost_per_gpu if pool else None
        expected_gpu = pool.gpu_type if pool else None
        active_types = sorted({s["gpu_type"] for s in services if s["target_replicas"]})
        if expected_gpu is None:
            compatibility = "unknown"
        elif any(gpu_type != expected_gpu for gpu_type in active_types):
            compatibility = "mismatch"
        else:
            compatibility = "matched"
        gpu = _budget(pool.gpu_capacity if pool else None, gpu_demand, [])
        if gpu["status"] == "exceeded" or any(
            resource["status"] == "exceeded" for resource in resources.values()
        ):
            status = "exceeded"
        elif compatibility == "mismatch":
            status = "incompatible"
        elif compatibility == "unknown" or gpu["status"] == "unknown" or any(
            resource["status"] == "unknown" for resource in resources.values()
        ):
            status = "unknown"
        else:
            status = "within_budget"
        pool_results.append({
            "id": pool_id,
            "declared": pool is not None,
            "source": pool.source if pool else "unknown",
            "version": pool.version if pool else None,
            "status": status,
            "gpu_type": expected_gpu,
            "active_plan_gpu_types": active_types,
            "gpu_type_compatibility": compatibility,
            "gpu": gpu,
            "shared_resources": resources,
            "gpu_hourly_cost": gpu_demand * price if price is not None else (0.0 if gpu_demand == 0 else None),
            "hourly_cost_per_gpu": price,
            "services": services,
        })

    known_cost = sum(pool["gpu_hourly_cost"] for pool in pool_results if pool["gpu_hourly_cost"] is not None)
    missing_cost = [pool["id"] for pool in pool_results if pool["gpu_hourly_cost"] is None]
    return {
        "kind": "advisory",
        "currency": scenario.currency,
        "pools": pool_results,
        "gpu_hourly_cost": {
            "known_cost": known_cost,
            "unknown_pools": missing_cost,
            "total": known_cost if not missing_cost else None,
        },
        "assumptions": [
            "Each model replica uses dedicated integer GPUs equal to TP multiplied by PP.",
            "GPU quotas are pool-level totals and do not prove node, topology, or scheduling feasibility.",
            "GPU types are compared as declared strings; aliases are not resolved.",
            "Per-GPU memory estimates are copied from the plan and may be stale after changes; models are not assumed to share GPU memory.",
            "CPU, host memory and network demand are summed from user-declared per-replica values.",
            "Cost includes only declared GPU prices and excludes CPU, host memory, network, and storage.",
            "Sources and versions are user declarations; plans and resource values are not checked against a live cluster.",
        ],
    }
