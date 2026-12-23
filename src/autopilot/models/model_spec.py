"""Model spec data structures."""

import math
import re

from pydantic import ConfigDict, Field, field_validator, model_validator

from autopilot.models.backend import VALID_PRECISIONS
from autopilot.models.base import StrictInputModel

# Parameter-count string: optional decimal + optional B suffix
# (case-insensitive), e.g. "32B", "0.5B", "32"
_PARAM_COUNT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[Bb]?\s*$")

# Currently only decoder-only is modeled: KV cache is estimated as
# "2 × num_layers × num_kv_heads × head_dim" and weights by param_count.
# Accepting MoE / encoder-decoder and other values would make the output
# look correct while actually computing everything as decoder-only,
# so they are rejected at load time.
SUPPORTED_ARCHITECTURES = ("decoder_only",)


def _parse_param_count_billion(value: str) -> float:
    """Parse a parameter-count string into a float in billions.

    Accepts "32B" / "0.5b" / "32" (no suffix is interpreted as billions).
    Raises ValueError for invalid formats.
    """
    m = _PARAM_COUNT_RE.match(value)
    if m is None:
        raise ValueError(
            f"cannot parse parameter count: {value!r} (expected forms like '32B', '0.5B', or '32')"
        )
    billion = float(m.group(1))
    if not math.isfinite(billion) or not math.isfinite(billion * 1e9):
        raise ValueError(
            f"parameter count is too large to convert to an integer count: {value!r}"
            " (int() on param_count raises OverflowError, so it is rejected at load time)"
        )
    if billion <= 0:
        raise ValueError(
            f"parameter count must be positive: {value!r} (a 0-parameter model does not"
            " physically exist; estimating with 0 inflates memory headroom and confidence)"
        )
    if int(billion * 1e9) < 1:
        raise ValueError(
            f"parameter count is too small, fewer than 1 after conversion: {value!r}"
            " (param_count truncates to 0, which likewise inflates memory headroom and confidence)"
        )
    return billion


class ModelSpec(StrictInputModel):
    """Model architecture and attribute definitions.

    Unknown fields are forbidden: a field-name typo (e.g. ``num_layer``)
    would be silently ignored and fall back to the default, making the
    architecture parameters wrong without any error.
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
        """Parsed parameter count as a float (unit: billions)."""
        return _parse_param_count_billion(self.parameter_count)

    @property
    def param_count(self) -> int:
        """Total parameter count."""
        return int(self.param_count_billion * 1e9)

    @field_validator("parameter_count")
    @classmethod
    def validate_parameter_count(cls, v: str) -> str:
        """Validate the parameter count format at load time so the error is
        not deferred to candidate generation."""
        _parse_param_count_billion(v)
        return v

    @field_validator("architecture")
    @classmethod
    def validate_architecture(cls, v: str) -> str:
        """Only accept modeled architectures, avoiding other architectures
        being silently planned as decoder-only."""
        if v not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"unsupported architecture: {v}, allowed: {list(SUPPORTED_ARCHITECTURES)}"
                " (both KV cache and weight estimation are modeled as decoder-only)"
            )
        return v

    @field_validator("supported_precisions")
    @classmethod
    def validate_precisions(cls, v: list[str]) -> list[str]:
        """Precision values must be known and the list non-empty.

        An empty list passes per-item validation, but
        "model precision ∩ backend precision" is always empty, so plan
        only reports "no feasible deployment plan can be generated" —
        the reader would go check memory/SLO, while the real cause is
        model.yaml declaring no usable precision. Same convention as the
        non-empty checks in backend/cluster/profiles: state the root cause
        at the load boundary.
        """
        if not v:
            raise ValueError(
                "supported_precisions must not be empty: at least one model-supported precision is required"
            )
        for p in v:
            if p not in VALID_PRECISIONS:
                raise ValueError(f"unsupported precision: {p}, allowed: {VALID_PRECISIONS}")
        dupes = sorted({p for p in v if v.count(p) > 1})
        if dupes:
            raise ValueError(
                f"supported_precisions must not contain duplicates, duplicates: {dupes}"
                " (duplicates generate identical candidates, crowding out the plan slots)"
            )
        return v

    @model_validator(mode="after")
    def validate_head_divisibility(self) -> "ModelSpec":
        """Ensure attention heads divide KV heads correctly, avoiding silent
        truncation of head_dim."""
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size({self.hidden_size}) must be divisible by "
                f"num_attention_heads({self.num_attention_heads})"
            )
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads({self.num_attention_heads}) must be divisible by "
                f"num_kv_heads({self.num_kv_heads})"
            )
        return self
