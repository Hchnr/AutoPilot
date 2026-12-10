"""SLO 约束定义."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SloConstraints(BaseModel):
    """延迟和资源约束."""

    model_config = ConfigDict(extra="forbid")

    p95_ttft_ms: float = Field(default=1000.0, gt=0)
    p95_itl_ms: float = Field(default=50.0, gt=0)
    # 保留字段：当前评分器未将端到端延迟作为硬约束/评分项，仅随配置透传
    p99_e2e_ms: float = Field(default=10000.0, gt=0)

    minimum_quality_retention: float = Field(default=0.99, ge=0, le=1)
    minimum_capacity_headroom: float = Field(default=0.20, ge=0, le=1)
    maximum_gpu_count: int = Field(default=16, ge=1)


class SloObjective(BaseModel):
    """优化目标.

    primary 决定主权重；secondary 作为同分/近分时的次要偏好，
    以较小比例混入权重向量（primary 主导）。
    """

    primary: Literal["minimize_hourly_cost", "maximize_goodput"] = (
        "minimize_hourly_cost"
    )
    secondary: Literal["minimize_hourly_cost", "maximize_goodput"] = (
        "maximize_goodput"
    )


class SloConfig(BaseModel):
    """完整 SLO 配置."""

    objective: SloObjective
    constraints: SloConstraints
