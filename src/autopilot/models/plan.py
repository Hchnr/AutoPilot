"""部署方案数据结构."""

from pydantic import BaseModel, Field


class DeploymentPlan(BaseModel):
    """部署方案."""

    gpu_pool: str
    gpu_type: str
    backend: str

    replicas: int = Field(ge=1)
    tensor_parallel: int = Field(ge=1)
    pipeline_parallel: int = Field(ge=1)

    precision: str
    kv_cache_dtype: str

    max_num_seqs: int = Field(ge=1)
    max_num_batched_tokens: int = Field(ge=1)

    enable_prefix_cache: bool
    enable_chunked_prefill: bool
    prefill_chunk_size: int = Field(default=2048, ge=1)

    # 估算指标
    estimated_hourly_cost: float = 0.0
    estimated_peak_memory_per_gpu_gb: float = 0.0
    estimated_capacity_headroom: float = 0.0
    # 显存余量 = (gpu_memory - peak_memory) / gpu_memory，越高越安全
    estimated_memory_headroom: float = 0.0
    estimated_p95_ttft_ms: float = 0.0
    estimated_p95_itl_ms: float = 0.0

    # 评分
    score: float = 0.0
    confidence: float = 1.0

    # 决策理由
    rationale: dict[str, str] = {}


class PlanResult(BaseModel):
    """Plan 命令的完整输出."""

    recommended: DeploymentPlan
    alternatives: list[DeploymentPlan]
    workload_summary: dict = {}
    memory_details: dict = {}
