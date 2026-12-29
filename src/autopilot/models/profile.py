"""Historical runtime profiles."""

from datetime import datetime
from typing import Annotated, Literal, get_args

from pydantic import ConfigDict, Field, PositiveInt, StringConstraints, field_validator

from autopilot.models.backend import VALID_PRECISIONS
from autopilot.models.base import StrictInputModel
from autopilot.models.cluster import Topology

# Valid topology keys for communication penalties (single source of truth:
# reuses the cluster Topology enum).
VALID_TOPOLOGIES = frozenset(get_args(Topology))

# Default topology → communication penalty values (single source of truth).
# The "no matching profile" fallbacks in scorer and profile_lookup both
# reference it, avoiding the same concept having three different numbers
# (1.35/1.5/1.2) across layers.
DEFAULT_COMMUNICATION_PENALTY: dict[str, float] = {"nvlink": 1.0, "pcie": 1.35}

ProfileSource = Literal["exact", "interpolated", "scaled", "default"]
_CalibrationName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class BackendCalibration(StrictInputModel):
    """Version and pipeline widths documented for measurements on a backend."""

    model_config = ConfigDict(extra="forbid")

    version: _CalibrationName | None = None
    pipeline_parallel_values: list[PositiveInt] | None = Field(default=None, min_length=1)


class ProfileCalibration(StrictInputModel):
    """Optional scope documented for the profile file as a whole."""

    model_config = ConfigDict(extra="forbid")

    model_name: _CalibrationName | None = None
    backends: dict[_CalibrationName, BackendCalibration] = Field(default_factory=dict)


class ProfileMeasurement(StrictInputModel):
    """Metadata supplied by the author for an individual profile measurement."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["measured", "estimated"]
    measured_at: datetime | None = None
    sample_count: int | None = Field(default=None, ge=1)
    concurrency: int | None = Field(default=None, ge=1)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    pipeline_parallel: int | None = Field(default=None, ge=1)
    kv_cache_dtype: _CalibrationName | None = None
    dataset_id: _CalibrationName | None = None

    @field_validator("measured_at")
    @classmethod
    def require_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and (value.tzinfo is None or value.utcoffset() is None):
            raise ValueError("measured_at must include a timezone")
        return value


class ProfileProvenance(StrictInputModel):
    """The profile lookup source and declared scope used at plan time."""

    model_config = ConfigDict(extra="forbid")

    source: ProfileSource
    planned_model: str
    backend_version_requirement: str | None = None
    calibration_model: str | None = None
    calibration_backend: BackendCalibration | None = None


class RuntimeProfile(StrictInputModel):
    """Runtime profile for a single configuration combination.

    Unknown fields are forbidden: a field-name typo (e.g.
    ``runtime_memory_overhead``) would be silently ignored and fall back to
    the default, making memory feasibility estimation wrong without any
    error.

    Non-finite numbers are forbidden: ``maximum_decode_tokens_per_second:
    .inf`` would compute the capacity headroom as
    ``(inf - demand) / inf = nan``, and since ``nan < threshold`` is always
    false, candidates would quietly pass hard constraints carrying nan
    headroom and nan total scores.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    gpu_type: str
    backend: str
    precision: str
    tp: int = Field(ge=1)
    measurement: ProfileMeasurement | None = None

    # Throughput (must be positive, otherwise downstream latency/capacity
    # estimation would divide by zero or produce negative values)
    maximum_prefill_tokens_per_second: float = Field(gt=0)
    maximum_decode_tokens_per_second: float = Field(gt=0)

    # Latency baselines
    base_ttft_ms: float = Field(gt=0)
    base_itl_ms: float = Field(gt=0)

    # Resources
    runtime_memory_overhead_gb: float = Field(default=7.0, ge=0)

    # Communication penalties
    communication_penalty: dict[str, float] = dict(DEFAULT_COMMUNICATION_PENALTY)

    @field_validator("precision")
    @classmethod
    def validate_precision(cls, v: str) -> str:
        """Precision must be a known value.

        ProfileLookup matches exactly by precision; a typo (e.g. ``FP8``,
        ``fp8 ``) makes the exact match fail and silently degrade to
        interpolation/cross-GPU/conservative defaults, with confidence
        dropping from 1.0 to 0.3 and throughput badly underestimated,
        hence rejection at the load boundary.
        """
        if v not in VALID_PRECISIONS:
            raise ValueError(f"unsupported precision: {v}, allowed: {VALID_PRECISIONS}")
        return v

    @field_validator("communication_penalty")
    @classmethod
    def validate_communication_penalty(cls, v: dict[str, float]) -> dict[str, float]:
        """Communication penalty keys must cover all known topologies and
        values must be positive.

        The scorer looks up this dict directly by pool.topology (no
        fallback): omitting a topology (e.g. ``pcie``) or a key typo
        (e.g. ``pci-e``) would make that topology fall back to a hardcoded
        constant elsewhere, distorting latency estimation and rationale.
        A penalty factor <= 0 yields non-positive TTFT/ITL, which is
        physically meaningless, so it is uniformly rejected at the load
        boundary.
        """
        missing = sorted(VALID_TOPOLOGIES - set(v))
        if missing:
            raise ValueError(
                f"communication_penalty is missing topology keys: {missing}, "
                f"must cover: {sorted(VALID_TOPOLOGIES)}"
            )
        unknown = sorted(k for k in v if k not in VALID_TOPOLOGIES)
        if unknown:
            raise ValueError(
                f"communication_penalty contains unknown topology keys: {unknown}, "
                f"allowed: {sorted(VALID_TOPOLOGIES)}"
            )
        for key, factor in v.items():
            if factor <= 0:
                raise ValueError(
                    f"communication_penalty[{key}] must be positive, got: {factor}"
                )
        return v


class ProfilesConfig(StrictInputModel):
    """All runtime profiles.

    Unknown fields are forbidden: a top-level key typo (e.g. writing
    ``profiles`` as ``profile``) would be silently ignored and fall back to
    an empty list, degrading every lookup to conservative defaults
    (confidence 0.3); consistent with the other config models, rejected
    directly at the load boundary.
    """

    model_config = ConfigDict(extra="forbid")

    profiles: list[RuntimeProfile]
    calibration: ProfileCalibration | None = None

    @field_validator("profiles")
    @classmethod
    def validate_non_empty(cls, v: list[RuntimeProfile]) -> list[RuntimeProfile]:
        """The profile list must not be empty.

        An empty list does not raise, but it degrades every lookup to the
        conservative default profile (confidence 0.3), eventually showing
        up as "no feasible deployment plan can be generated" — the user
        would switch pools or add cards, while what they really need is
        more calibration data. Rejected at the load boundary, with the
        root cause clearly stated.
        """
        if not v:
            raise ValueError("profiles must not be empty: at least one calibration profile is required")
        return v

    @field_validator("profiles")
    @classmethod
    def validate_unique_profile_keys(
        cls, v: list[RuntimeProfile]
    ) -> list[RuntimeProfile]:
        """Profile match keys (gpu_type, backend, precision, tp) must be unique.

        The query engine matches exactly in order and returns the first
        hit; duplicate keys silently ignore later profiles (no error, no
        warning), contradicting the semantics of what was actually
        configured.
        """
        keys = [(p.gpu_type, p.backend, p.precision, p.tp) for p in v]
        dupes = sorted({k for k in keys if keys.count(k) > 1})
        if dupes:
            raise ValueError(f"profiles match keys must be unique, duplicates: {dupes}")
        return v
