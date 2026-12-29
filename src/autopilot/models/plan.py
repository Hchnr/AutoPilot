"""Deployment plan data structures."""

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from autopilot.models.backend import VALID_KV_CACHE_DTYPES, VALID_PRECISIONS
from autopilot.models.base import StrictInputModel
from autopilot.models.profile import ProfileProvenance


class DeploymentPlan(StrictInputModel):
    """Deployment plan.

    Unknown fields are forbidden: reconcile reads an externally provided
    deployment_plan.yaml. A field-name typo (e.g. writing ``prefill_chunk``
    for ``prefill_chunk_size``) would previously be silently ignored and fall
    back to the field's default, making the operator believe the config was
    changed while the default parameter was actually used. ``slo_snapshot``
    is an extra key in the plan file, explicitly stripped by
    ``load_deployment_plan`` before construction; it is not a field of this
    model.
    """

    # Non-finite numbers are forbidden: reconcile consumes these estimated
    # values directly. ``.nan`` would make comparisons like
    # "estimated_capacity_headroom > 0" always false, silently skipping
    # scale-down capacity projections; ``.inf`` would pollute report numbers
    # and the cost window. Same convention as the other external-input models.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    gpu_pool: str
    gpu_type: str
    backend: str

    # ge=0 (not ge=1): the reconciler may propose scale-to-zero when the SLO
    # declares minimum_replicas: 0, and apply must be able to write that
    # result back into the plan file. The planner itself never emits 0
    # (a plan without serving replicas is not a deployment), so real plan
    # artifacts produced by `autopilot plan` still carry >= 1.
    replicas: int = Field(ge=0)
    tensor_parallel: int = Field(ge=1)
    pipeline_parallel: int = Field(ge=1)

    precision: str
    kv_cache_dtype: str

    max_num_seqs: int = Field(ge=1)
    max_num_batched_tokens: int = Field(ge=1)

    enable_prefix_cache: bool
    enable_chunked_prefill: bool
    prefill_chunk_size: int = Field(default=2048, ge=1)

    # Estimated metrics.
    # Value ranges follow the same convention as TelemetryRecord: physically
    # impossible values like negative cost/latency/memory usage would make the
    # plan report emit "$-500.00" or "monthly cost $-360000", and trigger the
    # "cost unknown (unit price is 0)" branch with an explanation that
    # contradicts the negative cost; estimated_memory_headroom > 1 would make
    # reconcile's memory usage estimate `1 - headroom` negative, failing to
    # detect that halving TP would OOM even when peak memory already exceeds
    # single-card capacity. confidence/score are a [0,1] probability and a
    # weighted score; out-of-range values push the Confidence tier and the
    # terminal confidence description into self-contradictory territory.
    estimated_hourly_cost: float = Field(default=0.0, ge=0)
    estimated_peak_memory_per_gpu_gb: float = Field(default=0.0, ge=0)
    # Number of GPUs available in the GPU pool when the plan was generated
    # (cluster snapshot). `maximum_gpu_count` is the SLO **budget** ceiling,
    # while this is the cluster's **physical** ceiling; reconcile takes the
    # smaller of the two when scaling up: looking only at the budget would
    # recommend a configuration with no cards in the pool at all (pool has 8
    # cards, budget 16, yet recommends 3 replicas × TP4). Old plan files lack
    # this field and deserialize as None, in which case scale-up still only
    # considers the budget.
    gpu_pool_capacity: int | None = Field(default=None, ge=1)
    estimated_capacity_headroom: float = Field(default=0.0, ge=0, le=1)
    # Memory headroom = (gpu_memory - peak_memory) / gpu_memory; higher is safer
    estimated_memory_headroom: float = Field(default=0.0, ge=0, le=1)
    # The **per-sequence context length** assumed when estimating KV cache /
    # peak memory. KV is reserved for the P99 of per-request token totals,
    # rounded up and capped at max_model_len, while the model itself
    # can accept requests up to max_model_len. If the output only gives
    # "bytes per token" and "peak memory X GB", the reader cannot tell what
    # context length that peak corresponds to, and thus cannot see that
    # "long requests eat into the headroom" — `estimated_peak_memory_per_gpu_gb`
    # is an upper bound under typical load, not a maximum. Old plan files lack
    # this field and deserialize as None.
    kv_sizing_context_tokens: int | None = Field(default=None, ge=1)
    estimated_p95_ttft_ms: float = Field(default=0.0, ge=0)
    estimated_p95_itl_ms: float = Field(default=0.0, ge=0)

    # Load assumptions at planning time (from traffic.jsonl analysis).
    # Capacity, latency, and replica count were all computed from these rates;
    # reconcile must be able to compare observed traffic with them, otherwise
    # "a plan sized for 0.14 RPS violating SLO at 17 RPS" would be read as
    # "just a few replicas short". Old plan files lack these two fields;
    # deserialized as None means "planning rate unknown", in which case no
    # comparison is performed.
    planned_avg_rps: float | None = Field(default=None, ge=0)
    planned_peak_rps: float | None = Field(default=None, ge=0)
    # Optional input-only cold-start hint (seconds). It lets reconcile infer
    # the forecast lookahead automatically (ceil(delay/window) + 1), while
    # exclude=True keeps it out of serialized planner outputs/golden snapshots.
    startup_delay_seconds: float | None = Field(
        default=None, ge=0, exclude=True
    )

    # Score
    score: float = Field(default=0.0, ge=0, le=1)
    confidence: float = Field(default=1.0, ge=0, le=1)
    profile_provenance: ProfileProvenance | None = None

    # Rationale for the decision
    rationale: dict[str, str] = {}

    # P/D disaggregation suggestion (advisory): produced only when the load is
    # single-phase dominated and the cluster has >= 2 pools. The suggestion
    # does not change the recommended plan itself; old plan files lack this
    # field and deserialize as None.
    disaggregation_advisory: dict | None = Field(default=None)

    # Multi-pool placement suggestion (advisory): overflow placement given when
    # a pool is saturated and other pools of the same type exist.
    multi_pool_placement: dict | None = Field(default=None)

    @field_validator("precision")
    @classmethod
    def validate_precision(cls, v: str) -> str:
        """Precision must be a known value: a typo would silently fall back to
        2-byte memory estimation."""
        if v not in VALID_PRECISIONS:
            raise ValueError(f"unsupported precision: {v}, allowed: {VALID_PRECISIONS}")
        return v

    @field_validator("kv_cache_dtype")
    @classmethod
    def validate_kv_cache_dtype(cls, v: str) -> str:
        """KV dtype must be a known value.

        reconcile reads an externally provided plan; a typo (e.g. writing
        int-4 for int4) would be treated as 2 bytes by the decision engine,
        wrongly recommending a switch to fp8 which actually doubles KV usage.
        """
        if v not in VALID_KV_CACHE_DTYPES:
            raise ValueError(
                f"unsupported KV cache dtype: {v}, allowed: {VALID_KV_CACHE_DTYPES}"
            )
        return v

    @model_validator(mode="after")
    def validate_batch_budget(self) -> "DeploymentPlan":
        """The per-batch token budget must fit a full batch of sequences.

        `max_num_batched_tokens` is the total token budget for one forward
        pass, and `max_num_seqs` is how many sequences may run in parallel in
        the same step; when the budget is smaller than the sequence count,
        vLLM/SGLang refuse to start (chunked prefill explicitly requires
        max_num_batched_tokens >= max_num_seqs). Previously this combination
        could be silently read in, and reconcile would even say "the current
        deployment is within acceptable range", while decision_log did not
        even print max_num_batched_tokens — the operator could not tell the
        plan would never start at all.
        """
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError(
                f"max_num_batched_tokens ({self.max_num_batched_tokens}) is less than "
                f"max_num_seqs ({self.max_num_seqs}): the per-batch token budget cannot fit"
                " a full batch of sequences; vLLM/SGLang would refuse to start this"
                " configuration. Increase max_num_batched_tokens or decrease max_num_seqs."
            )
        return self


class PlanResult(BaseModel):
    """Full output of the plan command."""

    recommended: DeploymentPlan
    alternatives: list[DeploymentPlan]
    workload_summary: dict = {}
    memory_details: dict = {}
    # P/D disaggregation suggestion: written only to decision_report and
    # deployment_plan.yaml (advisory).
    disaggregation_advisory: dict | None = None
    # Multi-pool placement suggestion: same as above, advisory only.
    multi_pool_placement: dict | None = None
