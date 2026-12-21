"""历史运行画像."""

from typing import get_args

from pydantic import ConfigDict, Field, field_validator

from autopilot.models.backend import VALID_PRECISIONS
from autopilot.models.base import StrictInputModel
from autopilot.models.cluster import Topology

# 通信惩罚的合法拓扑键（单一来源：复用 cluster 的 Topology 枚举）。
VALID_TOPOLOGIES = frozenset(get_args(Topology))

# 拓扑 → 通信惩罚的默认取值（单一来源）。scorer 与 profile_lookup 的
# 「无匹配 profile」兜底都引用它，避免同一概念在不同层出现 1.35/1.5/1.2 三套数字。
DEFAULT_COMMUNICATION_PENALTY: dict[str, float] = {"nvlink": 1.0, "pcie": 1.35}


class RuntimeProfile(StrictInputModel):
    """单个配置组合的运行画像.

    禁止未知字段：字段名拼写偏差（如 ``runtime_memory_overhead``）会被静默
    忽略并回退到默认值，导致显存可行性估算错误却不报错。

    禁止非有限数值：``maximum_decode_tokens_per_second: .inf`` 会让容量余量
    算成 ``(inf - demand) / inf = nan``，而 ``nan < 阈值`` 恒为假，候选会带着
    nan 余量与 nan 综合分悄悄通过硬约束。
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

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
    communication_penalty: dict[str, float] = dict(DEFAULT_COMMUNICATION_PENALTY)

    @field_validator("precision")
    @classmethod
    def validate_precision(cls, v: str) -> str:
        """精度必须为已知取值.

        ProfileLookup 按 precision 精确匹配，拼写偏差（如 ``FP8``、``fp8 ``）
        会让精确匹配失败并静默降级为插值/跨 GPU/保守默认，置信度从 1.0 掉到
        0.3 且吞吐被严重低估，故在加载边界拒绝。
        """
        if v not in VALID_PRECISIONS:
            raise ValueError(f"不支持的精度: {v}, 可选: {VALID_PRECISIONS}")
        return v

    @field_validator("communication_penalty")
    @classmethod
    def validate_communication_penalty(cls, v: dict[str, float]) -> dict[str, float]:
        """通信惩罚的键必须覆盖全部已知拓扑，取值必须为正.

        scorer 按 pool.topology 直接查此字典（不设兜底）：漏写某个拓扑
        （如 ``pcie``）或键拼写偏差（如 ``pci-e``）都会让该拓扑回退到别处的
        硬编码常数，使延迟估算与 rationale 失真。惩罚因子 <= 0 会算出非正的
        TTFT/ITL，物理上无意义，故在加载边界统一拒绝。
        """
        missing = sorted(VALID_TOPOLOGIES - set(v))
        if missing:
            raise ValueError(
                f"communication_penalty 缺少拓扑键: {missing}, "
                f"需覆盖: {sorted(VALID_TOPOLOGIES)}"
            )
        unknown = sorted(k for k in v if k not in VALID_TOPOLOGIES)
        if unknown:
            raise ValueError(
                f"communication_penalty 含未知拓扑键: {unknown}, "
                f"可选: {sorted(VALID_TOPOLOGIES)}"
            )
        for key, factor in v.items():
            if factor <= 0:
                raise ValueError(
                    f"communication_penalty[{key}] 必须为正，实际: {factor}"
                )
        return v


class ProfilesConfig(StrictInputModel):
    """所有运行画像.

    禁止未知字段：顶层键拼写偏差（如把 ``profiles`` 写成 ``profile``）会被
    静默忽略并回退为空列表，使所有查询降级为保守默认（置信度 0.3）；
    与其余配置模型保持一致，在加载边界直接拒绝。
    """

    model_config = ConfigDict(extra="forbid")

    profiles: list[RuntimeProfile]

    @field_validator("profiles")
    @classmethod
    def validate_non_empty(cls, v: list[RuntimeProfile]) -> list[RuntimeProfile]:
        """画像列表不能为空.

        空列表不会报错却让每一次查询都降级到保守默认画像（置信度 0.3），
        最终表现为「无法生成任何可行部署方案」——用户会去换池/加卡，而真正
        该做的是补校准数据。在加载边界直接拒绝，把根因说清楚。
        """
        if not v:
            raise ValueError("profiles 不能为空：至少需要一条校准画像")
        return v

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
