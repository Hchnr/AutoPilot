"""推理后端能力定义."""

from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

# 权重精度与 KV cache dtype 的合法取值（单一来源，供模型/后端/部署方案共用）。
# 未知取值（如拼写错误 "f8"、"int-4"）会让显存估算静默回退到 2 字节、质量惩罚
# 与 KV 切换判断失真，因此统一在加载边界拒绝，避免各处重复定义导致漂移。
VALID_PRECISIONS = {"bf16", "fp16", "fp8", "int8", "int4"}
# auto 表示跟随权重精度，故比 precision 多一个取值
VALID_KV_CACHE_DTYPES = {"auto", "bf16", "fp16", "fp8", "int8", "int4"}


class BackendSpec(BaseModel):
    """单个推理后端的能力声明.

    禁止未知字段：字段名拼写偏差（如 ``tp_value``）会被静默忽略并回退到
    默认值（如 ``supported_kv_cache_dtypes`` 回退 ``["auto"]``），
    导致候选搜索空间被悄悄收窄却不报错。
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str = ">=0.1.0"
    supported_precisions: list[str]
    supported_kv_cache_dtypes: list[str] = ["auto"]
    tp_values: list[int]
    pp_values: list[int]
    features: dict[str, bool] = {}
    # 保留字段：仅作文档化声明，当前代码不解析（例如 "tp * pp <= gpu_count"
    # 实际由候选生成器硬编码实现）
    constraints: list[str] = []
    # 保留字段：仅作文档化声明，当前代码不注入后端默认参数
    default_args: dict[str, Any] = {}

    @field_validator("tp_values", "pp_values")
    @classmethod
    def validate_positive_parallelism(cls, v: list[int]) -> list[int]:
        """TP/PP 必须为正整数：候选生成器会据此做整除/取模，0 会导致除零."""
        if not v:
            raise ValueError("TP/PP 取值列表不能为空")
        for x in v:
            if x < 1:
                raise ValueError(f"TP/PP 取值必须 >= 1，实际: {x}")
        return v

    @field_validator("supported_precisions")
    @classmethod
    def validate_non_empty_precisions(cls, v: list[str]) -> list[str]:
        """精度必须为已知取值.

        候选生成器取「模型精度 ∩ 后端精度」：后端精度拼写偏差（如 ``FP8``）
        会让交集为空，从而静默丢弃所有对应候选（甚至完全无方案），
        故在加载边界拒绝未知取值。
        """
        if not v:
            raise ValueError("supported_precisions 不能为空")
        for p in v:
            if p not in VALID_PRECISIONS:
                raise ValueError(
                    f"不支持的精度: {p}, 可选: {VALID_PRECISIONS}"
                )
        return v

    @field_validator("supported_kv_cache_dtypes")
    @classmethod
    def validate_kv_cache_dtypes(cls, v: list[str]) -> list[str]:
        """KV dtype 必须为已知取值，否则显存估算与质量惩罚会静默失效."""
        if not v:
            raise ValueError("supported_kv_cache_dtypes 不能为空")
        for d in v:
            if d not in VALID_KV_CACHE_DTYPES:
                raise ValueError(
                    f"不支持的 KV cache dtype: {d}, 可选: {VALID_KV_CACHE_DTYPES}"
                )
        return v


class BackendsConfig(BaseModel):
    """所有后端配置."""

    backends: dict[str, BackendSpec]

    @classmethod
    def from_dict(cls, data: dict) -> "BackendsConfig":
        """从 YAML dict 构建，自动为每个 backend 注入 name 字段.

        结构非法（``backends`` 非映射，或某个后端配置非映射，如 ``vllm:`` 留空）
        时抛出清晰的 ``ValueError``：此前会以裸 ``AttributeError``/``TypeError``
        崩溃，而 CLI 只捕获 ``ValueError``，导致真实使用时打印 traceback 而非
        友好错误。
        """
        raw = data.get("backends", {})
        if not isinstance(raw, dict):
            raise ValueError(
                f"backends 应为「名称 -> 后端配置」的映射(dict)，"
                f"实际 {type(raw).__name__}"
            )
        backends = {}
        for name, spec in raw.items():
            if not isinstance(spec, dict):
                raise ValueError(
                    f"backend {name!r} 的配置应为映射(dict)，"
                    f"实际 {type(spec).__name__}"
                )
            backends[name] = BackendSpec(**{**spec, "name": name})
        return cls(backends=backends)
