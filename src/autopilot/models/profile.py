"""历史运行画像."""

from pydantic import BaseModel, Field, field_validator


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

    @field_validator("profiles")
    @classmethod
    def validate_unique_profile_keys(
        cls, v: list[RuntimeProfile]
    ) -> list[RuntimeProfile]:
        """profile 匹配键 (gpu_type, backend, precision, tp) 必须唯一.

        查询引擎按顺序精确匹配并返回首个命中项，重复键会让后面的 profile
        被静默忽略（不报错也不告警），与实际写入的配置语义不符。
        """
        keys = [(p.gpu_type, p.backend, p.precision, p.tp) for p in v]
        dupes = sorted({k for k in keys if keys.count(k) > 1})
        if dupes:
            raise ValueError(f"profiles 的匹配键必须唯一，重复: {dupes}")
        return v
