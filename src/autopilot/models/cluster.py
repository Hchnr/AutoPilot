"""GPU 集群资源定义."""

from pydantic import BaseModel, Field, field_validator


class GpuPool(BaseModel):
    """单个 GPU 资源池."""

    id: str
    gpu_type: str  # e.g. "H800-80GB"
    count: int = Field(ge=1)
    memory_gb: float = Field(gt=0)
    topology: str  # "nvlink" | "pcie"
    hourly_cost_per_gpu: float = Field(ge=0)


class ClusterSpec(BaseModel):
    """集群配置，包含多个 GPU Pool."""

    gpu_pools: list[GpuPool]

    @field_validator("gpu_pools")
    @classmethod
    def validate_unique_pool_ids(cls, v: list[GpuPool]) -> list[GpuPool]:
        """池 id 必须唯一.

        下游按 id 反查池（scorer/candidate_generator 用 next(...)），重复 id 时
        会静默只取第一个，导致另一个池完全失效且不报错。
        """
        ids = [p.id for p in v]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"gpu_pools 的 id 必须唯一，重复: {dupes}")
        return v
