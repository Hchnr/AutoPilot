"""GPU 集群资源定义."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# 互联拓扑：决定通信惩罚因子（scorer 按此查 profile.communication_penalty）。
# 限定枚举以避免拼写偏差静默回退到 1.2 的保守值，导致延迟估算与 rationale 失真。
Topology = Literal["nvlink", "pcie"]


class GpuPool(BaseModel):
    """单个 GPU 资源池.

    禁止未知字段：字段名拼写偏差（如 ``memory_g``）会被静默忽略并回退到
    默认值，导致显存可行性判断错误却不报错。

    禁止非有限数值：``memory_gb: .inf`` 会让 ``total <= gpu_memory × 0.95``
    恒成立，任何配置都被判为「装得下」，静默绕过显存可行性剪枝。
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str
    gpu_type: str  # e.g. "H800-80GB"
    count: int = Field(ge=1)
    memory_gb: float = Field(gt=0)
    topology: Topology  # "nvlink" | "pcie"
    hourly_cost_per_gpu: float = Field(ge=0)


class ClusterSpec(BaseModel):
    """集群配置，包含多个 GPU Pool.

    禁止未知字段：顶层键拼写偏差（如把 ``gpu_pools`` 写成 ``gpu_pool``）会被
    静默忽略并回退为空池列表，报出与原因无关的错误；与其余配置模型
    （GpuPool/BackendSpec/RuntimeProfile/SloConfig）保持一致。
    """

    model_config = ConfigDict(extra="forbid")

    gpu_pools: list[GpuPool]

    @field_validator("gpu_pools")
    @classmethod
    def validate_non_empty(cls, v: list[GpuPool]) -> list[GpuPool]:
        """至少需要一个 GPU 池.

        空列表能通过加载，但候选空间直接为空，Plan 只会报出
        「无法生成任何可行部署方案」——读者会去翻 SLO/显存约束，而真实原因是
        cluster.yaml 里一个池都没声明。与 ``profiles 不能为空`` 保持同一口径：
        结构性缺失在模型边界就拒绝。
        """
        if not v:
            raise ValueError("gpu_pools 不能为空：至少需要一个 GPU 资源池")
        return v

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
