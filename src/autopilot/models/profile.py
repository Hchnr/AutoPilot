"""历史运行画像."""

from pydantic import BaseModel, Field


class RuntimeProfile(BaseModel):
    """单个配置组合的运行画像."""

    gpu_type: str
    backend: str
    precision: str
    tp: int = Field(ge=1)

    # 吞吐（必须为正，否则下游延迟/容量估算会除零或产生负值）
    maximum_prefill_tokens_per_second: float = Field(gt=0)
    maximum_decode_tokens_per_second: float = Field(gt=0)

    # 延迟基线
    base_ttft_ms: float = Field(gt=0)
    base_itl_ms: float = Field(gt=0)

    # 资源
    runtime_memory_overhead_gb: float = Field(default=7.0, ge=0)

    # 通信惩罚
    communication_penalty: dict[str, float] = {"nvlink": 1.0, "pcie": 1.35}


class ProfilesConfig(BaseModel):
    """所有运行画像."""

    profiles: list[RuntimeProfile]
