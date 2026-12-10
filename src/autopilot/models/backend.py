"""推理后端能力定义."""

from typing import Any

from pydantic import BaseModel, field_validator


class BackendSpec(BaseModel):
    """单个推理后端的能力声明."""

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
        if not v:
            raise ValueError("supported_precisions 不能为空")
        return v


class BackendsConfig(BaseModel):
    """所有后端配置."""

    backends: dict[str, BackendSpec]

    @classmethod
    def from_dict(cls, data: dict) -> "BackendsConfig":
        """从 YAML dict 构建，自动为每个 backend 注入 name 字段."""
        backends = {}
        for name, spec in data.get("backends", {}).items():
            spec["name"] = name
            backends[name] = BackendSpec(**spec)
        return cls(backends=backends)
