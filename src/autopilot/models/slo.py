"""SLO 约束定义."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SloConstraints(BaseModel):
    """延迟和资源约束.

    禁止非有限数值：YAML/JSON 均允许 ``.inf``/``Infinity`` 字面量，而
    ``gt``/``ge`` 边界拦不住 ``+Inf``（``inf > 0`` 成立）。``p95_ttft_ms: .inf``
    会让 TTFT 硬约束恒为真（任何方案都「满足」SLO），静默关闭该约束。
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    p95_ttft_ms: float = Field(default=1000.0, gt=0)
    p95_itl_ms: float = Field(default=50.0, gt=0)
    # 保留字段：当前评分器未将端到端延迟作为硬约束/评分项，仅随配置透传
    p99_e2e_ms: float = Field(default=10000.0, gt=0)

    minimum_quality_retention: float = Field(default=0.99, ge=0, le=1)
    minimum_capacity_headroom: float = Field(default=0.20, ge=0, le=1)
    maximum_gpu_count: int = Field(default=16, ge=1)


class SloObjective(BaseModel):
    """优化目标.

    primary 决定评分权重向量；secondary 不参与加权，
    仅在两方案综合分相同时作为次要排序偏好（打破平局）。

    禁止未知字段：拼写错误（如 ``primry``）否则会被静默忽略并回退到默认的
    ``minimize_hourly_cost``，悄悄反转用户的优化目标。
    """

    model_config = ConfigDict(extra="forbid")

    primary: Literal["minimize_hourly_cost", "maximize_goodput"] = (
        "minimize_hourly_cost"
    )
    secondary: Literal["minimize_hourly_cost", "maximize_goodput"] = (
        "maximize_goodput"
    )


class SloConfig(BaseModel):
    """完整 SLO 配置."""

    model_config = ConfigDict(extra="forbid")

    objective: SloObjective
    constraints: SloConstraints
