"""SLO 约束定义."""

from typing import Literal

from pydantic import ConfigDict, Field, field_validator

from autopilot.models.base import StrictInputModel

#: 内置默认 SLO 阈值。**唯一来源**：``SloConstraints`` 的字段默认值、reconcile 在既无
#: ``--slo`` 又无 plan 快照时的回退值、以及终端/报告里展示的「内置默认阈值」都读这里。
#: 此前这三处各自硬编码 800/45 与 1000/50：一份只写 ``objective`` 的 slo.yaml 会
#: 静默拿到 1000/50，而完全没有 SLO 时 reconcile 用的是 800/45，两者的「默认」不同。
DEFAULT_P95_TTFT_MS = 800.0
DEFAULT_P95_ITL_MS = 45.0


class SloConstraints(StrictInputModel):
    """延迟和资源约束.

    禁止非有限数值：YAML/JSON 均允许 ``.inf``/``Infinity`` 字面量，而
    ``gt``/``ge`` 边界拦不住 ``+Inf``（``inf > 0`` 成立）。``p95_ttft_ms: .inf``
    会让 TTFT 硬约束恒为真（任何方案都「满足」SLO），静默关闭该约束。
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    p95_ttft_ms: float = Field(default=DEFAULT_P95_TTFT_MS, gt=0)
    p95_itl_ms: float = Field(default=DEFAULT_P95_ITL_MS, gt=0)
    # 不做硬约束/评分项（评分器只淘汰 P95 TTFT / P95 ITL 不达标的候选），但显式
    # 声明后会在决策报告与 plan 终端摘要里与推算的 P99 端到端逐条对照并在超出时告警：
    # 三个内置场景的推算值（8.2s / 64s / 48s）都超出各自声明的预算，只写「透传」
    # 会让读者以为这条 SLO 被检查过。
    p99_e2e_ms: float = Field(default=10000.0, gt=0)

    minimum_quality_retention: float = Field(default=0.99, ge=0, le=1)
    minimum_capacity_headroom: float = Field(default=0.20, ge=0)
    maximum_gpu_count: int = Field(default=16, ge=1)

    @field_validator("minimum_capacity_headroom")
    @classmethod
    def validate_capacity_headroom(cls, value: float) -> float:
        """拒绝 1.0：容量余量 = 1 − 利用率，取 1.0 等于要求目标利用率为 0.

        这个取值永远不可满足：只要有流量，``(capacity - demand) / capacity``
        就严格小于 1。放行它会让每个候选组合都在评分阶段被判「容量余量低于
        下限」，最终只报「无法生成任何可行部署方案」——用户会去加卡/换池，
        而真正要改的是 SLO 里这个预留比例。
        """
        if value >= 1.0:
            raise ValueError(
                "不能取 1.0（100% 余量）：容量余量 = 1 - 利用率，取 1.0 等于要求"
                "目标利用率为 0，任何有流量的 trace 都无解，请改成 0.2~0.5 "
                "这类可达的预留比例"
            )
        return value


class SloObjective(StrictInputModel):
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


class SloConfig(StrictInputModel):
    """完整 SLO 配置."""

    model_config = ConfigDict(extra="forbid")

    objective: SloObjective
    constraints: SloConstraints


def assumed_constraint_fields(slo: SloConfig) -> list[str]:
    """列出 slo.yaml 未显式声明、因而取内置默认值的约束字段名（按定义顺序）.

    字段默认值让「没写」与「写成默认值」在内存里长得完全一样：``model_dump()`` 之后
    两者输出同一个数字。需要把这个区别带到下游（plan 产物 → reconcile 判定）的地方，
    都必须用这里返回的字段名，而不是比对数值。
    """
    declared = slo.constraints.model_fields_set
    return [name for name in type(slo.constraints).model_fields if name not in declared]
