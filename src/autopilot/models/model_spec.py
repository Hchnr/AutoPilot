"""模型 Spec 数据结构."""

import math
import re

from pydantic import ConfigDict, Field, field_validator, model_validator

from autopilot.models.backend import VALID_PRECISIONS
from autopilot.models.base import StrictInputModel

# 参数量字符串：可选小数 + 可选 B 后缀（大小写不敏感），如 "32B"、"0.5B"、"32"
_PARAM_COUNT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[Bb]?\s*$")

# 当前只对 decoder-only 建模：KV cache 按「2 × num_layers × num_kv_heads × head_dim」
# 估算、权重按 param_count 估算。接受 MoE / encoder-decoder 等其他取值会让产物
# 看起来正常，实际却完全按 decoder-only 计算，因此加载期直接拒绝。
SUPPORTED_ARCHITECTURES = ("decoder_only",)


def _parse_param_count_billion(value: str) -> float:
    """解析参数量字符串为「十亿」单位浮点数.

    接受 "32B" / "0.5b" / "32"（无后缀按十亿解释）。非法格式抛出 ValueError。
    """
    m = _PARAM_COUNT_RE.match(value)
    if m is None:
        raise ValueError(
            f"无法解析参数量: {value!r}（应形如 '32B'、'0.5B' 或 '32'）"
        )
    billion = float(m.group(1))
    if not math.isfinite(billion) or not math.isfinite(billion * 1e9):
        raise ValueError(
            f"参数量过大，无法换算为整数参数量: {value!r}"
            "（param_count 交由 int() 时会 OverflowError，应加载期拒绝）"
        )
    if billion <= 0:
        raise ValueError(
            f"参数量必须为正数: {value!r}（0 参数模型物理不存在，"
            "按 0 估算会让所有候选显存虚宽、置信度虚高）"
        )
    if int(billion * 1e9) < 1:
        raise ValueError(
            f"参数量过小，换算为整数参数量不足 1: {value!r}（param_count 取整为 0，"
            "同样会让所有候选显存虚宽、置信度虚高）"
        )
    return billion


class ModelSpec(StrictInputModel):
    """模型架构和属性定义.

    禁止未知字段：字段名拼写偏差（如 ``num_layer``）会被静默忽略并回退到
    默认值，导致架构参数错误却不报错。
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    architecture: str = "decoder_only"

    parameter_count: str  # e.g. "32B"
    num_layers: int = Field(gt=0)
    hidden_size: int = Field(gt=0)
    num_attention_heads: int = Field(gt=0)
    num_kv_heads: int = Field(gt=0)

    supported_precisions: list[str]  # e.g. ["bf16", "fp8"]
    max_model_len: int = Field(gt=0)

    @property
    def head_dim(self) -> int:
        """head_dim = hidden_size / num_attention_heads."""
        return self.hidden_size // self.num_attention_heads

    @property
    def param_count_billion(self) -> float:
        """解析参数量为浮点数（单位: 十亿）."""
        return _parse_param_count_billion(self.parameter_count)

    @property
    def param_count(self) -> int:
        """总参数量."""
        return int(self.param_count_billion * 1e9)

    @field_validator("parameter_count")
    @classmethod
    def validate_parameter_count(cls, v: str) -> str:
        """加载期即校验参数量格式，避免错误推迟到候选生成阶段才暴露."""
        _parse_param_count_billion(v)
        return v

    @field_validator("architecture")
    @classmethod
    def validate_architecture(cls, v: str) -> str:
        """只接受已建模的架构，避免其他架构被静默按 decoder-only 规划."""
        if v not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"不支持的架构: {v}, 可选: {list(SUPPORTED_ARCHITECTURES)}"
                "（KV cache 与权重估算均按 decoder-only 建模）"
            )
        return v

    @field_validator("supported_precisions")
    @classmethod
    def validate_precisions(cls, v: list[str]) -> list[str]:
        """精度取值必须已知且列表非空.

        空列表能通过逐项校验，但「模型精度 ∩ 后端精度」恒为空，plan 只会报
        「无法生成任何可行部署方案」——读者会去排查显存/SLO，真实原因是
        model.yaml 没有声明任何可用精度。与 backend/cluster/profiles 的非空
        校验保持同一口径，在加载边界说清根因。
        """
        if not v:
            raise ValueError(
                "supported_precisions 不能为空：至少需要声明一种模型支持的精度"
            )
        for p in v:
            if p not in VALID_PRECISIONS:
                raise ValueError(f"不支持的精度: {p}, 可选: {VALID_PRECISIONS}")
        dupes = sorted({p for p in v if v.count(p) > 1})
        if dupes:
            raise ValueError(
                f"supported_precisions 不能重复，重复: {dupes}"
                "（重复项会生成完全相同的候选，挤占备选方案名额）"
            )
        return v

    @model_validator(mode="after")
    def validate_head_divisibility(self) -> "ModelSpec":
        """保证 attention head 与 KV head 的整除关系，避免 head_dim 静默截断."""
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size({self.hidden_size}) 必须能被 "
                f"num_attention_heads({self.num_attention_heads}) 整除"
            )
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads({self.num_attention_heads}) 必须能被 "
                f"num_kv_heads({self.num_kv_heads}) 整除"
            )
        return self
