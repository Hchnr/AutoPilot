"""Candidate plan generator - exhaustively searches the space and prunes it."""

import logging
import math

from autopilot.estimator.gpu_arch import supports_fp8
from autopilot.estimator.memory import DEFAULT_RUNTIME_OVERHEAD_GB, MemoryEstimator
from autopilot.estimator.profile_lookup import ProfileLookup, ProfileLookupResult
from autopilot.models import (
    BackendsConfig,
    ClusterSpec,
    DeploymentPlan,
    ModelSpec,
    SloConfig,
    WorkloadSummary,
)
from autopilot.planner.diagnostics import CandidateDiagnostics

logger = logging.getLogger(__name__)

# Prefix Cache enablement thresholds (single source of truth, shared by
# decisions and report rationales)
PREFIX_CACHE_MIN_COVERAGE = 0.3
PREFIX_CACHE_MIN_REUSE = 0.3

# max_num_seqs floor (single source of truth): below this a single replica's
# throughput is too low; switching TP/PP or adding GPUs is a better option.
MIN_MAX_NUM_SEQS = 16

# Impact of weight precision on quality retention (single source of truth;
# bf16/fp16 are treated as lossless).
# Previously only fp8 incurred a penalty, which made int8/int4 look lossless
# and turned the quality constraint into a no-op.
PRECISION_QUALITY_RETENTION: dict[str, float] = {
    "bf16": 1.0,
    "fp16": 1.0,
    "fp8": 0.995,
    "int8": 0.99,
    "int4": 0.96,
}

# Additional quality loss introduced by the KV cache dtype
# (``auto`` follows the weight precision and is not listed here)
KV_DTYPE_QUALITY_RETENTION: dict[str, float] = {
    "fp8": 0.998,
    "int8": 0.998,
    "int4": 0.995,
}


def combined_quality_retention(precision: str, kv_dtype: str) -> float:
    """Combined quality retention of weight precision and the effective KV dtype (same judgment as planner/reconcile).

    ``auto`` follows the weight precision, so fp8 weights + ``auto`` and an
    explicit ``fp8`` KV are the same physical configuration and must be judged
    by the same retention factor. Keeping this in one place avoids divergent
    calculations between the planner's candidate filtering and reconcile's
    fp8-switch gate.
    """
    effective_kv_dtype = precision if kv_dtype == "auto" else kv_dtype
    return PRECISION_QUALITY_RETENTION.get(
        precision, 1.0
    ) * KV_DTYPE_QUALITY_RETENTION.get(effective_kv_dtype, 1.0)


def quality_retention_meets(
    precision: str, kv_dtype: str, minimum_required: float
) -> bool:
    """Whether the combined quality retention meets the minimum requirement (float noise when exactly equal to the threshold is treated as meeting it).

    Example: int4 weights + int4 KV have a theoretical retention of
    0.96 x 0.995 = 0.9552; the float product is 0.9551999999999999, and a
    strict ``<`` would wrongly treat exactly-equal, legitimate
    candidates/switches as constraint violations.
    """
    retention = combined_quality_retention(precision, kv_dtype)
    if retention >= minimum_required:
        return True
    return math.isclose(
        retention, minimum_required, rel_tol=1e-12, abs_tol=1e-15
    )


def exceeds_prefix_cache_threshold(value: float, threshold: float) -> bool:
    """Whether a Prefix Cache metric strictly exceeds the threshold (float noise when exactly equal to the threshold is treated as not exceeding it).

    The reuse rate is computed as ``1 - unique/with``: a reuse rate that is
    mathematically exactly 30% (e.g. 7/10) yields 0.30000000000000004, and a
    strict ``>`` would wrongly treat it as meeting the bar; whereas a coverage
    of exactly 30% (3/10) yields 0.29999999999999999 and is correctly treated
    as not meeting it. Under the same threshold, the two metrics would give
    opposite conclusions, which violates the semantics of "must be > 30%".
    """
    if value <= threshold:
        return False
    return not math.isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-15)


def _resolve_profile(
    profile_lookup: ProfileLookup | None,
    gpu_type: str,
    backend: str,
    precision: str,
    tp: int,
) -> ProfileLookupResult | None:
    """A single lookup yields both the runtime overhead and the throughput capability (avoids duplicate lookups/warnings for the same parameters)."""
    if profile_lookup is None:
        return None
    return profile_lookup.lookup(
        gpu_type=gpu_type, backend=backend, precision=precision, tp=tp
    )


def _warn_unknown_arch_once(
    gpu_type: str, warned: set[tuple[str, str]], aspect: str
) -> None:
    """Each unverified aspect of an unknown model is warned about only once: never guess the architecture for the user, and never silently allow fp8."""
    key = (gpu_type, aspect)
    if key in warned:
        return
    warned.add(key)
    logger.warning(
        "Unable to determine the GPU architecture of %s (model not catalogued), "
        "so %s support was not verified; please confirm yourself, or change "
        "gpu_type to a known model",
        gpu_type,
        aspect,
    )


def _resolve_runtime_overhead(profile_result: ProfileLookupResult | None) -> float:
    """Resolve the runtime overhead from a profile lookup result; fall back to the default when no profile is available."""
    if profile_result is None:
        return DEFAULT_RUNTIME_OVERHEAD_GB
    return profile_result.profile.runtime_memory_overhead_gb


def _max_num_seqs_tier_cap(gpu_memory_gb: float) -> int:
    """Concurrency cap allowed by each per-GPU memory tier (>=80GB / >=48GB / smaller cards)."""
    if gpu_memory_gb >= 80:
        return 256
    if gpu_memory_gb >= 48:
        return 128
    return 64


def _decide_max_num_seqs(workload: WorkloadSummary, gpu_memory_gb: float) -> int:
    """Decide max_num_seqs from the workload concurrency estimate and GPU memory."""
    # Base value: concurrency estimate * 1.5 headroom; raised to
    # MIN_MAX_NUM_SEQS when below the floor
    base = max(int(workload.estimated_concurrency * 1.5), MIN_MAX_NUM_SEQS)
    # Larger memory allows more concurrency
    return min(base, _max_num_seqs_tier_cap(gpu_memory_gb))


def _fit_max_num_seqs(
    *,
    decided: int,
    memory_estimator: MemoryEstimator,
    precision: str,
    kv_dtype: str,
    tp: int,
    pp: int,
    context_length: int,
    gpu_memory_gb: float,
    runtime_overhead_gb: float,
) -> tuple[int, float] | None:
    """Converge the concurrency cap to the largest value that actually fits in memory.

    `_decide_max_num_seqs` only makes a coarse memory-capacity split
    (>=80/48/<48GB); the actual KV footprint also depends on
    `max_num_seqs x context length`. With high concurrency + long contexts its
    estimate does not fit, and the old implementation pruned the entire
    (pool, backend, precision, tp, pp, kv) combination, producing the false
    negative of "lowering max_num_seqs would work, yet no feasible plan exists".

    Memory usage is monotonically non-decreasing in `max_num_seqs`, so first
    try the decided value (the common case hits in one probe, behavior
    unchanged); if it does not fit, bisect over [MIN_MAX_NUM_SEQS, decided);
    only if even the floor does not fit is the combination deemed infeasible.

    Returns:
        (max_num_seqs, estimated memory GB); None when even the floor is infeasible.
    """

    def check(seqs: int) -> tuple[bool, float]:
        return memory_estimator.is_feasible(
            precision=precision,
            kv_dtype=kv_dtype,
            tp=tp,
            pp=pp,
            max_num_seqs=seqs,
            context_length=context_length,
            gpu_memory_gb=gpu_memory_gb,
            runtime_overhead_gb=runtime_overhead_gb,
        )

    feasible, estimated = check(decided)
    if feasible:
        return decided, estimated

    feasible, estimated = check(MIN_MAX_NUM_SEQS)
    if not feasible:
        return None
    best: tuple[int, float] = (MIN_MAX_NUM_SEQS, estimated)

    low, high = MIN_MAX_NUM_SEQS + 1, decided - 1
    while low <= high:
        mid = (low + high) // 2
        feasible, estimated = check(mid)
        if feasible:
            best = (mid, estimated)
            low = mid + 1
        else:
            high = mid - 1

    logger.info(
        "Memory-constrained: max_num_seqs %d -> %d (tp=%d pp=%d kv_dtype=%s)",
        decided,
        best[0],
        tp,
        pp,
        kv_dtype,
    )
    return best


def _decide_batch_tokens(workload: WorkloadSummary, max_num_seqs: int) -> int:
    """Decide max_num_batched_tokens."""
    # Reasonable upper bound: input P90 * max_num_seqs
    prefill_budget = int(workload.input_tokens_p90 * max_num_seqs * 0.5)
    return max(min(prefill_budget, 16384), 2048)


def _decide_prefix_cache(workload: WorkloadSummary) -> bool:
    """Decide whether to enable prefix cache based on the prefix reuse rate.

    Requires both:
    - enough requests carry a prefix (>30% of requests)
    - the prefix itself has a decent reuse rate (>0.3)
    """
    prefix_coverage = workload.requests_with_prefix / max(workload.total_requests, 1)
    return exceeds_prefix_cache_threshold(
        prefix_coverage, PREFIX_CACHE_MIN_COVERAGE
    ) and exceeds_prefix_cache_threshold(
        workload.prefix_reuse_rate, PREFIX_CACHE_MIN_REUSE
    )


def _decide_chunked_prefill(workload: WorkloadSummary) -> bool:
    """Decide whether to enable chunked prefill based on input length."""
    return workload.input_tokens_p90 > 2048


def _decide_prefill_chunk_size(workload: WorkloadSummary) -> int:
    """Decide the prefill chunk size.

    Prefill-heavy scenarios use smaller chunks to reduce the blocking of very
    long inputs on time-to-first-token (TTFT); decode-heavy scenarios use
    larger chunks to improve throughput.
    """
    p50 = workload.input_tokens_p50
    if workload.is_prefill_heavy:
        if p50 > 4096:
            return 2048
        return 1024
    if p50 > 4096:
        return 4096
    elif p50 > 2048:
        return 2048
    else:
        return 1024


def generate_candidates(
    model: ModelSpec,
    cluster: ClusterSpec,
    backends: BackendsConfig,
    workload: WorkloadSummary,
    memory_estimator: MemoryEstimator,
    slo: SloConfig,
    profile_lookup: ProfileLookup | None = None,
    diagnostics: CandidateDiagnostics | None = None,
) -> list[DeploymentPlan]:
    """Generate all feasible candidate plans.

    Search space: gpu_pool x backend x precision x tp x pp x kv_cache_dtype
    Pruning: infeasible memory, insufficient GPU count, TP not dividing
    kv_heads, SLO hard constraints

    ``diagnostics`` records how often each pruning reason is hit, so that the
    bottleneck distribution can be reported when no feasible plan exists.
    """
    candidates = []
    constraints = slo.constraints
    warned_unknown_arch: set[tuple[str, str]] = set()

    for pool in cluster.gpu_pools:
        for backend_name, backend in backends.backends.items():
            # Intersecting precisions
            common_precisions = [
                p
                for p in model.supported_precisions
                if p in backend.supported_precisions
            ]

            for precision in common_precisions:
                # fp8 requires gpu_arch >= sm_89 (this exact rule is in
                # backends.yaml, but constraints are free text and never
                # parsed): on A100 (sm_80) fp8 weights or fp8 KV can still be
                # selected, yet vLLM has no fp8 kernel on sm_80, so the plan
                # fails at engine init. When the model is unknown, don't
                # guess - warn once and keep generating.
                fp8_supported = supports_fp8(pool.gpu_type)
                if precision == "fp8" and fp8_supported is False:
                    if diagnostics is not None:
                        diagnostics.considered += 1
                        diagnostics.skipped_fp8_unsupported += 1
                    continue
                if fp8_supported is None and precision == "fp8":
                    _warn_unknown_arch_once(
                        pool.gpu_type, warned_unknown_arch, "fp8 weight precision"
                    )
                for tp in backend.tp_values:
                    # TP must divide num_kv_heads
                    if model.num_kv_heads % tp != 0:
                        if diagnostics is not None:
                            diagnostics.considered += 1
                            diagnostics.skipped_tp_indivisible += 1
                        continue

                    # Runtime overhead depends only on pool/backend/precision/tp;
                    # resolve it once outside the loop
                    profile_result = _resolve_profile(
                        profile_lookup, pool.gpu_type, backend_name, precision, tp
                    )
                    runtime_overhead = _resolve_runtime_overhead(profile_result)

                    for pp in backend.pp_values:
                        # Layer count must divide PP
                        if model.num_layers % pp != 0:
                            if diagnostics is not None:
                                diagnostics.considered += 1
                                diagnostics.skipped_layers_indivisible += 1
                            continue

                        # GPU count constraint: tp * pp must not exceed the pool count
                        gpus_per_replica = tp * pp
                        if gpus_per_replica > pool.count:
                            if diagnostics is not None:
                                diagnostics.considered += 1
                                diagnostics.skipped_pool_capacity += 1
                            continue

                        for kv_dtype in backend.supported_kv_cache_dtypes:
                            if diagnostics is not None:
                                diagnostics.considered += 1
                            # fp8 KV cache likewise requires sm_89: enabling
                            # fp8 KV on A100 gets the startup rejected outright
                            if kv_dtype == "fp8":
                                if fp8_supported is False:
                                    if diagnostics is not None:
                                        diagnostics.skipped_fp8_unsupported += 1
                                    continue
                                if fp8_supported is None:
                                    _warn_unknown_arch_once(
                                        pool.gpu_type,
                                        warned_unknown_arch,
                                        "fp8 KV cache",
                                    )
                            # Quality constraint: multiply the losses of the
                            # weight precision and the effective KV dtype.
                            # auto follows the weight precision, so fp8 weights
                            # + auto and an explicit fp8 KV are the same
                            # physical configuration and must be judged by the
                            # same retention factor; otherwise explicit fp8 is
                            # pruned for 0.995x0.998 while auto passes at 0.995.
                            if not quality_retention_meets(
                                precision,
                                kv_dtype,
                                constraints.minimum_quality_retention,
                            ):
                                if diagnostics is not None:
                                    diagnostics.skipped_quality += 1
                                continue

                            # Decide the context length (P99 input + output)
                            context_len = int(
                                min(
                                    workload.input_tokens_p99
                                    + workload.output_tokens_p99,
                                    model.max_model_len,
                                )
                            )

                            # When all traffic tokens are zero (or 99%+ of
                            # request tokens are 0 so the P99 degenerates to 0),
                            # the context length is 0: the KV cache, peak
                            # memory, and concurrency cap all lose meaning
                            # (0 tokens would "fit" infinite concurrency), and
                            # the ge=1 validation of kv_sizing_context_tokens
                            # would crash with a bare pydantic error that hides
                            # the traffic root cause. Reject at the computation
                            # site instead.
                            if context_len < 1:
                                raise ValueError(
                                    "The traffic's P99 context length is 0 "
                                    "(input_tokens/output_tokens are all zero or "
                                    "nearly all zero); cannot estimate the KV cache "
                                    "or concurrency cap; please check whether the "
                                    "token fields in traffic.jsonl are real"
                                )

                            # Converge the concurrency cap to memory: lower
                            # max_num_seqs instead of discarding the whole
                            # combination (otherwise it would be misreported
                            # as "no feasible plan")
                            fitted = _fit_max_num_seqs(
                                decided=_decide_max_num_seqs(
                                    workload, pool.memory_gb
                                ),
                                memory_estimator=memory_estimator,
                                precision=precision,
                                kv_dtype=kv_dtype,
                                tp=tp,
                                pp=pp,
                                context_length=context_len,
                                gpu_memory_gb=pool.memory_gb,
                                runtime_overhead_gb=runtime_overhead,
                            )
                            if fitted is None:
                                if diagnostics is not None:
                                    diagnostics.skipped_memory += 1
                                continue

                            # Decide batch parameters
                            max_num_seqs, estimated_mem = fitted
                            max_batched_tokens = _decide_batch_tokens(
                                workload, max_num_seqs
                            )

                            # Available replica count (gpus_per_replica <=
                            # pool.count is guarded above, so this is at least 1)
                            max_replicas = pool.count // gpus_per_replica

                            # Estimate the replicas needed for the throughput demand
                            # Simplification: ensure enough headroom
                            needed_replicas = max(
                                _estimate_replicas(
                                    workload,
                                    max_num_seqs,
                                    constraints.minimum_capacity_headroom,
                                ),
                                _required_replicas_by_capacity(
                                    profile_result,
                                    workload,
                                    constraints.minimum_capacity_headroom,
                                ),
                            )
                            replicas = min(max(needed_replicas, 1), max_replicas)

                            # Total GPU count constraint
                            total_gpus = replicas * gpus_per_replica
                            if total_gpus > constraints.maximum_gpu_count:
                                # Shrink replicas
                                replicas = (
                                    constraints.maximum_gpu_count // gpus_per_replica
                                )
                                if replicas < 1:
                                    if diagnostics is not None:
                                        diagnostics.skipped_budget += 1
                                    continue
                                total_gpus = replicas * gpus_per_replica

                            # Cache decisions
                            enable_prefix_cache = _decide_prefix_cache(
                                workload
                            ) and backend.features.get("prefix_cache", False)
                            enable_chunked = _decide_chunked_prefill(
                                workload
                            ) and backend.features.get("chunked_prefill", False)
                            chunk_size = _decide_prefill_chunk_size(workload)
                            # With chunked prefill disabled, one forward pass
                            # must fit the entire prompt: the per-batch token
                            # budget is the servable context limit, and vLLM
                            # rejects startup outright under the combination
                            # "chunked prefill off and budget < max_model_len".
                            # In practice scenario_2 (long generation, short
                            # input) picked a recommendation of exactly
                            # 6104 vs 32768 with chunked prefill off - the tool
                            # would recommend a configuration it cannot itself
                            # start and leave the reader to fix it. The
                            # generator therefore guarantees self-consistency:
                            # if the budget cannot fit the model window, turn
                            # chunked prefill on (chunk squeezed within the
                            # budget); "off" is reserved only for models whose
                            # budget suffices.
                            if (
                                not enable_chunked
                                and backend.features.get("chunked_prefill", False)
                                and max_batched_tokens < model.max_model_len
                            ):
                                enable_chunked = True
                                chunk_size = min(chunk_size, max_batched_tokens)

                            # When the backend does not declare the
                            # chunked_prefill capability, the step above cannot
                            # help; instead the budget must cover the whole
                            # window: with chunking off, one forward pass must
                            # fit the entire prompt, and vLLM rejects startup
                            # when "budget < max_model_len", so the budget is a
                            # **lower bound** sized by the window, not a cap.
                            # The budget does not participate in latency or
                            # throughput estimation (see scorer); raising it to
                            # the window length merely turns "a config that
                            # cannot start" into "one that can", without
                            # changing the score or capacity conclusions.
                            if (
                                not enable_chunked
                                and max_batched_tokens < model.max_model_len
                            ):
                                max_batched_tokens = max(
                                    model.max_model_len, max_num_seqs
                                )

                            # Cost
                            hourly_cost = total_gpus * pool.hourly_cost_per_gpu

                            candidate = DeploymentPlan(
                                gpu_pool=pool.id,
                                gpu_type=pool.gpu_type,
                                backend=backend_name,
                                replicas=replicas,
                                tensor_parallel=tp,
                                pipeline_parallel=pp,
                                precision=precision,
                                kv_cache_dtype=kv_dtype,
                                max_num_seqs=max_num_seqs,
                                max_num_batched_tokens=max_batched_tokens,
                                enable_prefix_cache=enable_prefix_cache,
                                enable_chunked_prefill=enable_chunked,
                                prefill_chunk_size=chunk_size,
                                estimated_hourly_cost=hourly_cost,
                                estimated_peak_memory_per_gpu_gb=estimated_mem,
                                gpu_pool_capacity=pool.count,
                                # The peak memory is computed at this context
                                # length: record it in the plan so the artifact
                                # can state what request length "peak memory"
                                # corresponds to (instead of leaving readers to
                                # assume it covers the worst case of
                                # max_model_len).
                                kv_sizing_context_tokens=context_len,
                                # Record the planned rates in the plan: reconcile
                                # needs to judge whether the observed traffic is
                                # still within the plan's applicability.
                                planned_avg_rps=workload.avg_rps,
                                planned_peak_rps=workload.peak_rps,
                            )
                            candidates.append(candidate)

    if diagnostics is not None:
        diagnostics.generated = len(candidates)
    return candidates


def _required_replicas_by_capacity(
    profile_result: ProfileLookupResult | None,
    workload: WorkloadSummary,
    min_headroom: float,
) -> int:
    """Derive the minimum replicas needed to satisfy the capacity headroom from throughput capability (returns 1 when there is no basis, i.e. no requirement).

    ``_estimate_replicas`` only estimates by concurrency, which differs from
    the **throughput** basis the scoring stage uses for capacity headroom:
    for a workload with long inputs but low concurrency and short outputs
    (e.g. 6 rps, input P90 4k, output 25 tokens), concurrency requires only
    1 replica, yet one replica's prefill throughput cannot reach
    ``minimum_capacity_headroom``, so the combination is eliminated outright
    at scoring; clearly the pool still has spare GPUs that could be added as
    replicas, and the result is either "cannot generate any feasible
    deployment plan" or a worse-scoring combination being chosen instead.
    Observed with 8xH800-80GB + the trace above: before the fix the
    recommendation was TP=8/1 replica (score 0.661, confidence 0.70); after
    the fix it is TP=4/2 replicas (score 0.732, confidence 1.00, estimated
    TTFT 269ms vs 338ms) at the same total price.

    Only enabled with measured data or data interpolated/scaled from
    measurements: ``source == "default"`` is a conservative guess (prefill at
    only 5000 tok/s); scaling up replicas by a guessed value would inflate the
    cost of GPUs without a profile. That case is left to the scoring stage,
    which judges capacity headroom with the same guessed profile.
    """
    if profile_result is None or profile_result.source == "default":
        return 1
    profile = profile_result.profile
    decode_capacity = profile.maximum_decode_tokens_per_second
    prefill_capacity = profile.maximum_prefill_tokens_per_second
    # The throughput fields have gt=0 validation on RuntimeProfile, so both are always positive
    decode_ratio = workload.peak_rps * workload.output_tokens_p50 / decode_capacity
    prefill_ratio = workload.peak_rps * workload.input_tokens_p90 / prefill_capacity
    needed_value = max(decode_ratio, prefill_ratio) / (1.0 - min_headroom)
    # Chained float division can drift slightly upward at integer boundaries
    # (2.1 / 0.7 = 3.0000000000000004); a plain ceil would spuriously add one
    # replica (cost +33%). Snap to the integer within tolerance before rounding.
    if math.isclose(
        needed_value, round(needed_value), rel_tol=1e-12, abs_tol=1e-9
    ):
        needed_value = float(round(needed_value))
    needed = math.ceil(needed_value)
    return max(needed, 1)


def _estimate_replicas(
    workload: WorkloadSummary, max_num_seqs: int, headroom: float
) -> int:
    """Estimate the number of replicas needed (based on concurrency)."""
    # Each replica handles max_num_seqs concurrent requests
    needed_capacity = workload.estimated_concurrency * (1 + headroom)
    # Account for bursts
    needed_capacity *= workload.burst_ratio
    needed_value = needed_capacity / max_num_seqs
    # When the demand is an exact integer multiple of a single replica's
    # concurrency (e.g. 20x1.2x1.25 = 30 = max_num_seqs), int(x)+1 would
    # spuriously add one replica (doubling cost); snap to an integer and round up.
    if math.isclose(needed_value, round(needed_value), rel_tol=1e-12, abs_tol=1e-9):
        needed_value = float(round(needed_value))
    replicas = math.ceil(needed_value)
    return max(replicas, 1)
