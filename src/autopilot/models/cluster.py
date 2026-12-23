"""GPU cluster resource definitions."""

import re
from typing import Literal

from pydantic import ConfigDict, Field, field_validator

from autopilot.models.base import StrictInputModel

# Interconnect topology: determines the communication penalty factor (the
# scorer looks up profile.communication_penalty by this value). The enum is
# restricted to avoid typos silently falling back to the conservative 1.2,
# which would distort latency estimates and rationale.
Topology = Literal["nvlink", "pcie"]

# Memory declared in the model name, e.g. "H800-80GB" → 80, "L40S-48GB" → 48.
_MEMORY_IN_TYPE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*GB", re.IGNORECASE)


def declared_memory_gb(gpu_type: str) -> float | None:
    """Parse the memory (GB) explicitly written in the gpu_type name; return
    None if the name does not mention it.

    ``gpu_type`` is a free-form string, and the memory capacity is separately
    provided by ``memory_gb``. When the two disagree, estimation uses "two
    different cards": feasibility and max_num_seqs are computed from
    ``memory_gb``, while throughput/latency profiles are looked up by
    ``gpu_type``. This only parses the capacity written in the model name and
    does not guess unknown formats.
    """
    m = _MEMORY_IN_TYPE_RE.search(gpu_type)
    return float(m.group(1)) if m else None


class GpuPool(StrictInputModel):
    """A single GPU resource pool.

    Unknown fields are forbidden: a field-name typo (e.g. ``memory_g``) would
    be silently ignored and fall back to the default, making memory
    feasibility checks wrong without any error.

    Non-finite numbers are forbidden: ``memory_gb: .inf`` would make
    ``total <= gpu_memory × 0.95`` always true, so every configuration is
    judged "fits", silently bypassing the memory feasibility prune.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str
    gpu_type: str  # e.g. "H800-80GB"
    count: int = Field(ge=1)
    memory_gb: float = Field(gt=0)
    topology: Topology  # "nvlink" | "pcie"
    hourly_cost_per_gpu: float = Field(ge=0)
    # Pricing tier: spot/preemptible pools are cheaper but reclaimable. The
    # field is optional so existing cluster.yaml files keep loading; the
    # planner/report layer uses it to disclose reclamation risk (spot pool
    # selected with no on-demand fallback) and the disaggregation advisory
    # prefers on-demand capacity for the long-running decode phase.
    pricing_model: Literal["on_demand", "spot"] = "on_demand"

    @property
    def memory_gb_in_type(self) -> float | None:
        """Memory (GB) written in the model name; None if the name omits it."""
        return declared_memory_gb(self.gpu_type)

    @property
    def memory_gb_conflicts_with_type(self) -> bool:
        """Whether ``memory_gb`` contradicts the memory written in the model name.

        Memory feasibility (``estimated <= gpu_memory_gb * 0.95``), the
        binary-search upper bound for ``max_num_seqs``, and the memory
        headroom are all computed from ``memory_gb``, while throughput /
        latency profiles are looked up by ``gpu_type``: copying a config
        block from another pool and changing only one field (e.g. changing
        ``gpu_type`` to L40S-48GB while keeping H800's ``memory_gb: 80``)
        yields a "fits" verdict that corresponds to a different card,
        and the deployment OOMs immediately — with nothing in the
        artifacts mentioning it. When the model name carries no capacity
        (in-house cards, codenames), no judgment is possible and it is
        treated as non-conflicting.
        """
        declared = self.memory_gb_in_type
        return declared is not None and abs(declared - self.memory_gb) > 0.5


class ClusterSpec(StrictInputModel):
    """Cluster configuration, containing multiple GPU pools.

    Unknown fields are forbidden: a top-level key typo (e.g. writing
    ``gpu_pools`` as ``gpu_pool``) would be silently ignored and fall back
    to an empty pool list, producing an error unrelated to the real
    cause; this keeps it consistent with the other config models
    (GpuPool/BackendSpec/RuntimeProfile/SloConfig).
    """

    model_config = ConfigDict(extra="forbid")

    gpu_pools: list[GpuPool]

    @field_validator("gpu_pools")
    @classmethod
    def validate_non_empty(cls, v: list[GpuPool]) -> list[GpuPool]:
        """At least one GPU pool is required.

        An empty list passes loading, but the candidate space is directly
        empty and Plan only reports "no feasible deployment plan can be
        generated" — the reader would go check SLO/memory constraints,
        while the real cause is that cluster.yaml declares no pools at
        all. Same convention as "profiles must not be empty": structural
        absence is rejected at the model boundary.
        """
        if not v:
            raise ValueError("gpu_pools must not be empty: at least one GPU pool is required")
        return v

    @field_validator("gpu_pools")
    @classmethod
    def validate_unique_pool_ids(cls, v: list[GpuPool]) -> list[GpuPool]:
        """Pool ids must be unique.

        Downstream looks up pools by id (scorer/candidate_generator use
        next(...)); with duplicate ids only the first is silently taken,
        making the other pool completely ineffective without an error.
        """
        ids = [p.id for p in v]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"gpu_pools ids must be unique, duplicates: {dupes}")
        return v
