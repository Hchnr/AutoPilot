"""GPU 集群资源定义."""

from pydantic import BaseModel, Field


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
