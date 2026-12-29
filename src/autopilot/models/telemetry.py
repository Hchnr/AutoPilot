"""Production telemetry data."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from autopilot.models.base import StrictInputModel


class TelemetryRecord(StrictInputModel):
    """Telemetry for a single time window.

    Numeric fields carry physical bounds: utilization/error rates must fall
    in [0,1], and counts/rates must be non-negative. Out-of-range values
    pollute downstream threshold decisions (e.g. kv_cache_utilization=2.0
    would always pass the 0.95 threshold), so they are rejected at the load
    boundary.

    Unknown fields are forbidden: a field-name typo (e.g. ``omm_count``)
    would be silently ignored and fall back to the default 0, quietly
    discarding a real OOM signal and making the decision engine miss the
    highest-priority emergency action.

    Non-finite numbers (±Inf/NaN) are forbidden: JSON accepts the
    ``Infinity`` literal, and ``ge``/``le`` bounds cannot catch ``+Inf``
    (``inf >= 0`` holds). A single ``p95_itl_ms=Infinity`` would make the
    analysis summary output ``avg=inf`` and misread a rising trend as
    ``decreasing`` (when the leading segment is finite and the last is inf,
    the ``second/first`` ratio is distorted), polluting downstream decisions.

    ``timestamp`` must be parseable ISO 8601: both the window index
    (``reconciler.state.window_index``) and the "consecutive windows"
    determination convert from it. Previously this field was a bare ``str``,
    so malformed values only surfaced when sorting after loading, with error
    messages lacking line numbers (impossible to locate among thousands of
    telemetry lines); after validating at the model boundary, errors flow
    uniformly through ``_validate_model`` with file and line numbers
    attached.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    timestamp: str  # ISO format
    request_rate: float = Field(ge=0)
    queue_depth: int = Field(default=0, ge=0)
    #: Observed replica count while this window was collected, when the
    #: telemetry source can report it. Used by the capacity model to compute
    #: per-replica throughput for historical windows instead of assuming the
    #: current plan replica count for every past window. Optional so existing
    #: telemetry files remain valid; callers fall back to the plan replica
    #: count when omitted. Zero records a window without serving replicas.
    replicas: int | None = Field(default=None, ge=0)

    p95_ttft_ms: float = Field(ge=0)
    p95_itl_ms: float = Field(ge=0)
    # Older inputs are assumed to provide measured ITL. New producers must
    # mark chunk gaps and missing token timings explicitly.
    itl_quality: Literal["measured", "chunk_proxy", "missing"] = "measured"

    gpu_utilization: float = Field(ge=0, le=1)
    kv_cache_utilization: float = Field(ge=0, le=1)

    oom_count: int = Field(default=0, ge=0)
    error_rate: float = Field(default=0.0, ge=0, le=1)

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v: str) -> str:
        """The timestamp must be parseable (tolerating a trailing ``Z`` and
        no timezone)."""
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError as e:
            raise ValueError(f"timestamp is not a valid ISO 8601 time: {v!r}") from e
        return v


class ReconcileAction(BaseModel):
    """Operation recommended by reconcile."""

    action: str  # scale_replicas, adjust_max_num_seqs, etc.
    field: str = ""  # Name of the modified field
    from_value: int | float | bool | str = ""
    to_value: int | float | bool | str = ""
    reason: str
    confidence: float
    risk_level: str = "low"  # low | medium | high
    requires_restart: bool = False


class ReconcileResult(BaseModel):
    """Full output of the reconcile command."""

    actions: list[ReconcileAction]
    analysis_summary: dict = {}
    current_plan: dict = {}
