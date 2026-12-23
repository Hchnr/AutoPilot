"""Plan scoring and ranking."""

import logging
import math

from autopilot.estimator.profile_lookup import ProfileLookup
from autopilot.formatting import format_number, format_percent
from autopilot.models import (
    ClusterSpec,
    DeploymentPlan,
    SloConfig,
    WorkloadSummary,
)
from autopilot.planner.candidate_generator import (
    MIN_MAX_NUM_SEQS,
    PREFIX_CACHE_MIN_COVERAGE,
    PREFIX_CACHE_MIN_REUSE,
    _decide_max_num_seqs,
    _max_num_seqs_tier_cap,
    exceeds_prefix_cache_threshold,
)
from autopilot.planner.diagnostics import CandidateDiagnostics

logger = logging.getLogger(__name__)

# Weight vector per optimization objective (cost, headroom, latency, confidence)
OBJECTIVE_WEIGHTS: dict[str, tuple[float, float, float, float]] = {
    "minimize_hourly_cost": (0.5, 0.2, 0.2, 0.1),
    "maximize_goodput": (0.2, 0.3, 0.4, 0.1),
}


def _weights_for(slo: SloConfig) -> tuple[float, float, float, float]:
    """Weight vector corresponding to the primary objective."""
    return OBJECTIVE_WEIGHTS[slo.objective.primary]


def _resolve_profile(
    plan: DeploymentPlan, profile_lookup: ProfileLookup, cluster: ClusterSpec
):
    """Resolve the GPU pool and profile once for reuse by latency and headroom estimation."""
    gpu_pool = next((p for p in cluster.gpu_pools if p.id == plan.gpu_pool), None)
    if gpu_pool is None:
        return None, None
    result = profile_lookup.lookup(
        gpu_type=gpu_pool.gpu_type,
        backend=plan.backend,
        precision=plan.precision,
        tp=plan.tensor_parallel,
    )
    return gpu_pool, result


def _within_limit(value: float, limit: float) -> bool:
    """Whether the estimate does not exceed the SLO limit (float noise when exactly equal to the limit is treated as compliant).

    Latency is the product of several float factors: e.g. ITL = 24ms x 1.35 =
    32.400000000000006, mathematically exactly the 32.4ms SLO, yet a strict
    ``>`` would eliminate the only candidate.
    """
    if value <= limit:
        return True
    return math.isclose(value, limit, rel_tol=1e-12, abs_tol=1e-9)


def _at_least(value: float, threshold: float) -> bool:
    """Whether the estimate reaches the floor (float noise when exactly equal to the floor is treated as compliant)."""
    if value >= threshold:
        return True
    return math.isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-9)


def _estimate_latency(
    plan: DeploymentPlan,
    workload: WorkloadSummary,
    gpu_pool,
    profile_result,
) -> tuple[float, float, float]:
    """Estimate latency (p95_ttft_ms, p95_itl_ms, confidence).

    Self-consistent with the throughput fields in the profile:
    - prefill time = input_p90 / max prefill throughput
    - TTFT = base_ttft_ms (fixed overhead: queueing + first token) + prefill time

    `max_num_seqs` is the per-replica batch limit (the generation stage uses it
    as per-replica capacity when sizing replica counts), so concurrency must
    distinguish "in-batch concurrency" from "queueing rounds":
    - in-batch concurrency = min(per-replica concurrency, max_num_seqs); the
      load factor is computed from it - the batch never grows past
      max_num_seqs, it saturates at the limit;
    - requests beyond the limit are not processed concurrently; they wait for
      the next scheduling round, i.e. queueing rounds
      = ceil(per-replica concurrency / max_num_seqs), which only inflates TTFT
      (ITL reflects per-step in-batch time).
    Otherwise the estimate would claim a plan with "per-replica concurrency 45
    > batch limit 20" still has TTFT within the SLO.

    Concurrency itself uses `workload.peak_concurrency` (peak basis, falling
    back to average concurrency): the SLO covers requests at peak times, and
    capacity headroom is already estimated from peak_rps; if latency were
    estimated from average concurrency, bursty traffic (e.g. burst_ratio 7.9)
    would underestimate TTFT by nearly an order of magnitude.
    """
    if gpu_pool is None or profile_result is None:
        return 999999.0, 999999.0, 0.0

    profile = profile_result.profile
    confidence = profile_result.confidence

    # Communication penalty (RuntimeProfile validation guarantees coverage of
    # every Topology enum key, no fallback constant needed)
    topology = gpu_pool.topology
    comm_penalty = profile.communication_penalty[topology]

    # Split per-replica concurrency into "in-batch" and "queueing rounds"; see
    # docstring.
    # Concurrency is taken at **peak** load: the SLO is a promise to every
    # request, including those at peak times; estimated_concurrency is the
    # concurrency at the average rate, differing from the peak by burst_ratio.
    # Using average concurrency systematically underestimates TTFT under
    # bursts, letting plans that "would inevitably exceed the SLO at peak" be
    # recommended as "within SLO" - while capacity headroom in the same report
    # is already computed from peak_rps.
    peak_concurrency = max(workload.peak_concurrency, workload.estimated_concurrency)
    concurrency_per_replica = peak_concurrency / max(plan.replicas, 1)
    batch_limit = max(plan.max_num_seqs, 1)
    in_batch_concurrency = min(concurrency_per_replica, batch_limit)
    load_factor = 1.0 + 0.1 * max(0, in_batch_concurrency - 10)
    raw_waves = concurrency_per_replica / batch_limit
    # When concurrency is an exact integer multiple of the batch limit, float
    # division can drift slightly upward (e.g. 16.000000000000004 / 16); a
    # plain ceil would turn 1 round into 2, doubling TTFT and wrongly exceeding
    # the SLO.
    if math.isclose(raw_waves, round(raw_waves), rel_tol=1e-12, abs_tol=1e-9):
        raw_waves = float(round(raw_waves))
    queue_waves = max(1, math.ceil(raw_waves))

    # prefill time derived from profile throughput (throughput already includes TP efficiency)
    prefill_tps = profile.maximum_prefill_tokens_per_second
    prefill_time_ms = (
        workload.input_tokens_p90 / prefill_tps * 1000.0 if prefill_tps > 0 else 0.0
    )

    estimated_ttft = (
        (profile.base_ttft_ms + prefill_time_ms) * comm_penalty * load_factor * queue_waves
    )

    # ITL estimate: base_itl * comm_penalty * load_factor
    estimated_itl = profile.base_itl_ms * comm_penalty * load_factor

    return estimated_ttft, estimated_itl, confidence


def _fit_replicas_to_latency(
    plan: DeploymentPlan,
    workload: WorkloadSummary,
    gpu_pool,
    profile_result,
    constraints,
) -> tuple[DeploymentPlan, float, float, float] | None:
    """Add replicas up to the pool/budget limits and return the smallest plan that satisfies the latency SLO.

    The replica count is back-derived at generation time from
    ``minimum_capacity_headroom`` (throughput basis); latency is merely a
    post-hoc filter at scoring. So when the SLO is actually TTFT-bound, the
    tool would no longer add one replica to buy latency and instead eliminate
    the whole combination:

    - the pool still has GPUs, one more replica would satisfy the SLO, yet it
      reports "cannot generate any feasible deployment plan";
    - more absurdly, relaxing ``minimum_capacity_headroom`` (0.20 -> 0.0,
      allowed by config) flips it from "a plan exists" to "no solution" - the
      smaller the headroom target, the fewer replicas are back-derived and the
      worse the latency. Observed with scenario_1 traffic scaled 20x on an
      8-GPU pool: at 0.20 it recommended TP=1/8 replicas (TTFT 770ms); at 0.0
      replicas dropped to 7 and TTFT 864ms exceeded the 800ms SLO, the tool
      declared no solution for the whole pool - while 8 replicas in the same
      config were available in the pool.

    Adding replicas improves TTFT (lower per-replica concurrency, fewer
    queueing rounds) and ITL (in-batch load factor) together, so both latency
    constraints are checked here. When the pool's available GPUs or
    ``maximum_gpu_count`` is exceeded, stop adding and return ``None``: this
    combination genuinely cannot satisfy the SLO.
    """
    gpus_per_replica = plan.tensor_parallel * plan.pipeline_parallel
    max_by_pool = (
        gpu_pool.count // gpus_per_replica if gpu_pool is not None else plan.replicas
    )
    max_by_budget = constraints.maximum_gpu_count // gpus_per_replica
    limit = min(max_by_pool, max_by_budget)
    for replicas in range(plan.replicas + 1, limit + 1):
        trial = plan.model_copy(update={"replicas": replicas})
        ttft, itl, confidence = _estimate_latency(
            trial, workload, gpu_pool, profile_result
        )
        if _within_limit(
            ttft, constraints.p95_ttft_ms
        ) and _within_limit(itl, constraints.p95_itl_ms):
            return trial, ttft, itl, confidence
    return None


def _compute_cost(plan: DeploymentPlan, cluster: ClusterSpec) -> float:
    """Compute the hourly cost."""
    gpu_pool = next((p for p in cluster.gpu_pools if p.id == plan.gpu_pool), None)
    if gpu_pool is None:
        return float("inf")

    total_gpus = plan.replicas * plan.tensor_parallel * plan.pipeline_parallel
    return total_gpus * gpu_pool.hourly_cost_per_gpu


def _compute_capacity_headroom(
    plan: DeploymentPlan,
    workload: WorkloadSummary,
    gpu_pool,
    profile_result,
) -> float:
    """Compute the capacity headroom (counting both the prefill and decode bottlenecks).

    Demand side:
    - decode load = peak_rps x output_tokens_p50
    - prefill load = peak_rps x input_tokens_p90
    Supply side:
    - decode capacity = maximum_decode_tokens_per_second x replicas
    - prefill capacity = maximum_prefill_tokens_per_second x replicas

    The tighter of the two headrooms is the overall capacity headroom.
    """
    if gpu_pool is None or profile_result is None:
        return 0.0

    profile = profile_result.profile
    replicas = max(plan.replicas, 1)

    decode_capacity = profile.maximum_decode_tokens_per_second * replicas
    prefill_capacity = profile.maximum_prefill_tokens_per_second * replicas
    # The throughput fields have gt=0 validation on RuntimeProfile, so both are always positive

    decode_demand = workload.peak_rps * workload.output_tokens_p50
    prefill_demand = workload.peak_rps * workload.input_tokens_p90

    decode_headroom = (decode_capacity - decode_demand) / decode_capacity
    prefill_headroom = (prefill_capacity - prefill_demand) / prefill_capacity
    return float(min(decode_headroom, prefill_headroom))


def score_and_rank(
    candidates: list[DeploymentPlan],
    workload: WorkloadSummary,
    slo: SloConfig,
    profile_lookup: ProfileLookup,
    cluster: ClusterSpec,
    diagnostics: CandidateDiagnostics | None = None,
) -> list[DeploymentPlan]:
    """Score and rank the candidate plans.

    Scoring dimensions:
    1. SLO compliance (hard constraint; violations are eliminated)
    2. Cost efficiency
    3. Throughput headroom
    4. Confidence

    Ranking: composite score descending -> memory headroom descending (with
    equal scores, the safer plan first)
    -> the secondary objective breaks any remaining tie. Behaviorally
    equivalent candidates are deduplicated.

    ``diagnostics`` records the elimination counts of each hard constraint, so
    the bottleneck distribution can be reported on "no feasible plan".
    """
    scored: list[DeploymentPlan] = []
    constraints = slo.constraints

    for plan in candidates:
        gpu_pool, profile_result = _resolve_profile(plan, profile_lookup, cluster)

        # Estimate latency
        est_ttft, est_itl, confidence = _estimate_latency(
            plan, workload, gpu_pool, profile_result
        )

        # When latency exceeds the SLO, first try "adding replicas" (if the
        # pool/budget has slack) instead of eliminating outright: the replica
        # count was back-derived from the capacity headroom target, and latency
        # is only a post-hoc filter; see _fit_replicas_to_latency.
        upscaled_from: int | None = None
        if not _within_limit(
            est_ttft, constraints.p95_ttft_ms
        ) or not _within_limit(est_itl, constraints.p95_itl_ms):
            base_replicas = plan.replicas
            fitted = _fit_replicas_to_latency(
                plan, workload, gpu_pool, profile_result, constraints
            )
            if fitted is not None:
                plan, est_ttft, est_itl, confidence = fitted
                upscaled_from = base_replicas

        plan.estimated_p95_ttft_ms = est_ttft
        plan.estimated_p95_itl_ms = est_itl
        plan.confidence = confidence

        # Hard constraint: SLO (must hold regardless of confidence; low
        # confidence only lowers the score, never waives the check)
        if not _within_limit(est_ttft, constraints.p95_ttft_ms):
            if diagnostics is not None:
                diagnostics.rejected_ttft += 1
            logger.debug(
                "Plan eliminated (TTFT over SLO): pool=%s tp=%d ttft=%.0f>%.0f",
                plan.gpu_pool,
                plan.tensor_parallel,
                est_ttft,
                constraints.p95_ttft_ms,
            )
            continue
        if not _within_limit(est_itl, constraints.p95_itl_ms):
            if diagnostics is not None:
                diagnostics.rejected_itl += 1
            logger.debug(
                "Plan eliminated (ITL over SLO): pool=%s tp=%d itl=%.0f>%.0f",
                plan.gpu_pool,
                plan.tensor_parallel,
                est_itl,
                constraints.p95_itl_ms,
            )
            continue

        # Cost
        hourly_cost = _compute_cost(plan, cluster)
        plan.estimated_hourly_cost = hourly_cost

        # Capacity headroom
        headroom = _compute_capacity_headroom(
            plan, workload, gpu_pool, profile_result
        )
        plan.estimated_capacity_headroom = headroom

        # Memory headroom (higher is safer; used to break ties at equal/near-equal scores)
        gpu_memory_gb = gpu_pool.memory_gb if gpu_pool is not None else 0.0
        if gpu_memory_gb > 0:
            plan.estimated_memory_headroom = max(
                0.0,
                (gpu_memory_gb - plan.estimated_peak_memory_per_gpu_gb) / gpu_memory_gb,
            )
        else:
            plan.estimated_memory_headroom = 0.0

        # Capacity headroom hard constraint
        if not _at_least(headroom, constraints.minimum_capacity_headroom):
            if diagnostics is not None:
                diagnostics.rejected_capacity += 1
            logger.debug(
                "Plan eliminated (insufficient capacity headroom): pool=%s tp=%d headroom=%.2f<%.2f",
                plan.gpu_pool,
                plan.tensor_parallel,
                headroom,
                constraints.minimum_capacity_headroom,
            )
            continue

        # Composite score (higher is better)
        # Normalized cost: 1 / (1 + cost)
        cost_score = 1.0 / (1.0 + hourly_cost / 100.0)
        # Headroom score
        headroom_score = min(headroom, 1.0)
        # Latency margins
        ttft_margin = max(0, 1.0 - est_ttft / constraints.p95_ttft_ms)
        itl_margin = max(0, 1.0 - est_itl / constraints.p95_itl_ms)
        latency_score = (ttft_margin + itl_margin) / 2.0

        # Weights are determined only by the primary objective; secondary does
        # not participate in weights, only in tie-breaking during sorting
        w_cost, w_head, w_lat, w_conf = _weights_for(slo)

        if workload.is_latency_sensitive:
            # Latency-sensitive workload: shift 0.05 from cost weight to latency
            shift = min(0.05, w_cost)
            w_cost -= shift
            w_lat += shift

        score = (
            cost_score * w_cost
            + headroom_score * w_head
            + latency_score * w_lat
            + confidence * w_conf
        )

        plan.score = score

        # Generate rationale
        plan.rationale = _generate_rationale(plan, workload, cluster)
        if upscaled_from is not None:
            # The replica count was pushed up by the latency SLO; the artifact
            # must say so, otherwise readers assume it was derived from
            # capacity/concurrency and cannot explain why it changed after a
            # pool switch or SLO adjustment.
            plan.rationale["replicas"] = (
                f"Replica count raised from {upscaled_from} (derived from capacity "
                f"headroom) to {plan.replicas}, "
                f"to bring P95 TTFT down to {format_number(est_ttft)}ms and "
                f"ITL down to {format_number(est_itl)}ms "
                f"(SLO limits {format_number(constraints.p95_ttft_ms)}ms / "
                f"{format_number(constraints.p95_itl_ms)}ms)"
            )

        scored.append(plan)

    # Ranking: composite score descending -> memory headroom descending (with
    # equal scores, the safer plan first)
    # -> secondary objective breaks any remaining tie.
    minimize_cost_secondary = slo.objective.secondary == "minimize_hourly_cost"

    def _sort_key(p: DeploymentPlan) -> tuple[float, float, float]:
        if minimize_cost_secondary:
            secondary = -p.estimated_hourly_cost
        else:  # maximize_goodput: larger headroom first
            secondary = p.estimated_capacity_headroom
        return (p.score, p.estimated_memory_headroom, secondary)

    scored.sort(key=_sort_key, reverse=True)

    # Dedup: candidates differing only in kv_cache_dtype but behaviorally
    # equivalent (e.g. auto == fp8 under fp8 weights)
    passed = len(scored)
    scored = _dedup_equivalent(scored)

    # Append "why a larger TP was not chosen": this requires comparing across
    # all candidates (including larger TPs); the recommended plan is unknown
    # before sorting, so it is back-filled into the recommended plan's tp
    # rationale after sorting.
    if scored:
        larger_tp_note = _explain_larger_tp(scored[0], scored)
        if larger_tp_note:
            scored[0].rationale["tp"] = (
                scored[0].rationale["tp"] + "; " + larger_tp_note
            )

    logger.info(
        "Scoring complete: %d/%d candidates passed hard constraints (%d after dedup), best score %.4f",
        passed,
        len(candidates),
        len(scored),
        scored[0].score if scored else 0.0,
    )
    return scored


def _effective_kv_dtype(plan: DeploymentPlan) -> str:
    """Resolve ``auto`` to the effective KV dtype (auto follows the model weight precision)."""
    return plan.precision if plan.kv_cache_dtype == "auto" else plan.kv_cache_dtype


def _explain_larger_tp(
    recommended: DeploymentPlan, scored: list[DeploymentPlan]
) -> str:
    """Explain why a larger TP was not chosen (an explainability requirement from the task spec/docs).

    Only compares larger-TP plans in the same GPU pool with the same
    backend/precision; if no larger-TP candidate exists, return an empty
    string (nothing to explain). Also return an empty string when the
    recommended TP is already the largest for that combination.

    Prefer a comparison with the same replica count: then the difference in
    total GPUs (replicas x TP x PP) comes only from TP, so the cost multiple
    and latency improvement can genuinely be attributed to "the larger TP". If
    only larger-TP plans with different replica counts exist, cost and latency
    differences are confounded by the replica count and must be stated - the
    old implementation wrote indiscriminately "its cost is about 0.6x the
    recommendation... poor value for money", while the actual comparison was
    TP=2/7 replicas (21.0/h) vs TP=4/2 replicas (12.0/h): the entire cost
    difference came from the replica count, yet the cheaper plan was labeled
    "poor value for money", leaving readers unable to judge whether a larger TP
    itself is worth it.
    """
    alternatives = [
        p
        for p in scored
        if p is not recommended
        and p.gpu_pool == recommended.gpu_pool
        and p.backend == recommended.backend
        and p.precision == recommended.precision
        and p.tensor_parallel > recommended.tensor_parallel
    ]
    if not alternatives:
        return ""

    same_replicas = [p for p in alternatives if p.replicas == recommended.replicas]
    best = same_replicas[0] if same_replicas else alternatives[0]
    # Round first, then decide direction: with a 0.4ms difference the old
    # implementation wrote "improves by about 0ms only" (the improvement was
    # rounded to 0); with a -13.5ms difference it wrote "no improvement
    # observed" - the latter makes readers think the two are equal when the
    # larger TP's P95 TTFT is actually worse. The direction must match the two
    # estimates in the artifact.
    ttft_delta_ms = round(
        recommended.estimated_p95_ttft_ms - best.estimated_p95_ttft_ms
    )
    if ttft_delta_ms > 0:
        latency_note = f"P95 TTFT improves by only about {ttft_delta_ms}ms"
    elif ttft_delta_ms == 0:
        latency_note = "P95 TTFT shows no improvement"
    else:
        latency_note = (
            f"P95 TTFT is actually worse by about {-ttft_delta_ms}ms "
            f"({format_number(recommended.estimated_p95_ttft_ms)}ms → "
            f"{format_number(best.estimated_p95_ttft_ms)}ms)"
        )

    if same_replicas:
        cost_note = ""
        # The default verdict must match the actual comparison basis: with no
        # cost basis (free pool) or when the larger TP is not costlier, what
        # loses is the composite score, not value for money.
        verdict = "lower composite score"
        # At zero cost (e.g. a free pool) the ratio is meaningless; fall back to
        # stating only that latency did not benefit
        if recommended.estimated_hourly_cost > 0:
            ratio = best.estimated_hourly_cost / recommended.estimated_hourly_cost
            # At a 4% difference ``:.1f`` would print "1.0x, poor value for
            # money"; float noise at equal cost must not trigger the value
            # verdict either. The multiplier shown must match the actual ratio.
            costlier = ratio > 1.0 and not math.isclose(
                ratio, 1.0, rel_tol=1e-12, abs_tol=1e-15
            )
            ratio_text = f"{ratio:.1f}"
            if costlier and float(ratio_text) <= 1.0:
                ratio_text = format_number(ratio, reference=1.0)
            cost_note = f"its cost is about {ratio_text}x the recommendation, "
            if costlier:
                verdict = "poor value for money"
        return (
            f"A larger TP was not chosen (e.g. TP={best.tensor_parallel}): {cost_note}"
            f"{latency_note}, {verdict}"
        )

    return (
        f"A larger TP was not chosen (e.g. TP={best.tensor_parallel}, {best.replicas} replicas "
        f"vs recommended {recommended.replicas}): hourly cost "
        f"{best.estimated_hourly_cost:.1f} vs {recommended.estimated_hourly_cost:.1f}, "
        f"a difference that includes the replica-count effect and does not reflect the TP's own "
        f"cost; {latency_note}, capacity headroom "
        f"{format_percent(best.estimated_capacity_headroom)} vs "
        f"{format_percent(recommended.estimated_capacity_headroom)}, lower composite score"
    )


def _config_key(plan: DeploymentPlan) -> tuple:
    """Behavioral-equivalence key: the field combination that determines actual deployed resources/performance."""
    return (
        plan.gpu_pool,
        plan.backend,
        plan.precision,
        _effective_kv_dtype(plan),
        plan.replicas,
        plan.tensor_parallel,
        plan.pipeline_parallel,
        plan.max_num_seqs,
        plan.enable_prefix_cache,
        plan.enable_chunked_prefill,
    )


def _dedup_equivalent(plans: list[DeploymentPlan]) -> list[DeploymentPlan]:
    """Remove behaviorally equivalent duplicate candidates, keeping the highest-ranked one (list already sorted by score descending)."""
    seen: set[tuple] = set()
    unique: list[DeploymentPlan] = []
    for plan in plans:
        key = _config_key(plan)
        if key in seen:
            continue
        seen.add(key)
        unique.append(plan)
    return unique


def _max_num_seqs_reason(plan: DeploymentPlan, workload: WorkloadSummary, gpu_pool):
    """When memory convergence was not triggered, state which of "concurrency x 1.5 / floor / tier cap" actually took effect.

    The old copy always said "batch headroom of concurrency X x 1.5, capped by
    the Y GB per-GPU memory tier cap", but at low concurrency X x 1.5 is only a
    handful and N actually comes from the ``MIN_MAX_NUM_SEQS`` floor; the 80GB
    tier cap of 256 is nowhere near touched. Writing both constraints into the
    rationale when neither took effect leaves operations unable to tell
    whether the batch is driven by traffic, the floor, or memory (and why the
    batch jumps when the same workload moves pools).

    The copy names only the **constraint that actually took effect** and does
    not restate the multiplication: ``int(concurrency x 1.5)`` is floor
    division, and concurrency itself is a float estimate, so hardcoding
    "X x 1.5 = N" would disagree with a reader's mental math of 7.05 at edges
    like 4.7 x 1.5 = 6.
    """
    concurrency = workload.estimated_concurrency
    if gpu_pool is None:
        return f"Batch taken as the headroom of \"concurrency x 1.5\": {plan.max_num_seqs}"
    tier_cap = _max_num_seqs_tier_cap(gpu_pool.memory_gb)
    if int(concurrency * 1.5) < MIN_MAX_NUM_SEQS:
        return (
            f"Estimated concurrency too low ({concurrency:.1f}); the batch derived from "
            f"\"concurrency x 1.5\" falls below the floor {MIN_MAX_NUM_SEQS} "
            f"(a smaller concurrency cap drags down single-replica throughput; switching TP/PP or "
            f"adding GPUs is better), "
            f"so the floor {plan.max_num_seqs} is used"
        )
    if int(concurrency * 1.5) > tier_cap:
        return (
            f"The batch derived from \"concurrency x 1.5\" exceeds the {gpu_pool.memory_gb:.0f}GB "
            f"per-GPU memory tier cap {tier_cap}; using the tier cap {plan.max_num_seqs}"
        )
    return (
        f"Estimated concurrency {concurrency:.1f}; batch taken as the headroom of "
        f"\"concurrency x 1.5\": {plan.max_num_seqs}, "
        f"below the {gpu_pool.memory_gb:.0f}GB per-GPU memory tier cap {tier_cap}"
    )


def _generate_rationale(
    plan: DeploymentPlan, workload: WorkloadSummary, cluster: ClusterSpec
) -> dict[str, str]:
    """Generate the decision rationale for the plan."""
    rationale = {}

    gpu_pool = next((p for p in cluster.gpu_pools if p.id == plan.gpu_pool), None)

    # TP choice
    if plan.tensor_parallel == 1:
        # TP=1 does no sharding at all; the old copy "sharded across 1 GPU,
        # reducing per-GPU memory pressure" was self-contradictory: per-GPU
        # memory pressure is exactly what no sharding relieves (all weights
        # land on the single GPU).
        rationale["tp"] = (
            "TP=1: the model weights and KV cache fit in a single GPU's memory, "
            "no cross-GPU sharding needed (saves TP communication overhead)"
        )
    else:
        rationale["tp"] = (
            f"TP={plan.tensor_parallel}: the model is sharded across "
            f"{plan.tensor_parallel} GPUs, "
            f"reducing per-GPU memory pressure"
        )
        if plan.tensor_parallel > 2 and gpu_pool and gpu_pool.topology == "nvlink":
            rationale["tp"] += "; NVLink interconnect supports efficient communication at large TP"

    # max_num_seqs choice: when memory-constrained it converges from the
    # "concurrency x 1.5" original value. The convergence only appears in an
    # INFO log at generation time; if the artifact (yaml/json/report) does not
    # state it, operations sees a batch far below the concurrency-derived value
    # and cannot tell whether it was "derived from traffic" or "squeezed down
    # by memory", nor why the batch jumps when the same workload moves pools.
    decided_max_num_seqs = (
        _decide_max_num_seqs(workload, gpu_pool.memory_gb) if gpu_pool else None
    )
    if decided_max_num_seqs is not None and plan.max_num_seqs < decided_max_num_seqs:
        rationale["max_num_seqs"] = (
            f"Memory-constrained: converged from the original {decided_max_num_seqs} to "
            f"{plan.max_num_seqs} "
            f"(TP={plan.tensor_parallel} PP={plan.pipeline_parallel} "
            f"KV dtype={_effective_kv_dtype(plan)}) to avoid exceeding per-GPU memory"
        )
    else:
        rationale["max_num_seqs"] = _max_num_seqs_reason(plan, workload, gpu_pool)

    # PP choice
    if plan.pipeline_parallel > 1:
        # The profile has no pp dimension; latency/throughput for PP>1 still
        # come from the TP profile and the bubble is not modeled: if the
        # rationale only said "further reduces per-GPU memory", readers would
        # assume the estimate also covers pipeline behavior.
        rationale["pp"] = (
            f"PP={plan.pipeline_parallel}: many model layers ({plan.pipeline_parallel}-way pipeline), "
            f"further reducing per-GPU memory; the profile has no PP dimension, so latency/throughput "
            f"are estimated from the TP={plan.tensor_parallel} profile and the pipeline bubble is not modeled"
        )
    else:
        rationale["pp"] = "PP=1: the model fits on a single GPU after TP sharding; no pipeline needed"

    # Precision
    rationale["precision"] = _precision_rationale(plan.precision)

    # Prefix cache
    if plan.enable_prefix_cache:
        rationale["prefix_cache"] = (
            f"Prefix Cache enabled: traffic prefix coverage {format_percent(_prefix_coverage(workload))}, "
            f"reuse rate {format_percent(workload.prefix_reuse_rate)}, significantly reduces repeated prefill compute"
        )
    else:
        rationale["prefix_cache"] = (
            "Prefix Cache disabled: "
            + _disabled_prefix_cache_reason(workload)
            + "; limited benefit and extra memory overhead"
        )

    return rationale


def _prefix_coverage(workload: WorkloadSummary) -> float:
    """Share of requests carrying a prefix."""
    return workload.requests_with_prefix / max(workload.total_requests, 1)


def _precision_rationale(precision: str) -> str:
    """State the rationale per the actual precision, avoiding misdescribing int8/int4/fp16 as "BF16 full precision"."""
    if precision == "fp8":
        return "FP8 quantization: halves memory with a negligible quality loss (~0.5%)"
    if precision == "bf16":
        return "BF16 full precision: guarantees the highest inference quality"
    if precision == "fp16":
        return "FP16 precision: same memory footprint as BF16, slightly smaller numeric range"
    return f"{precision.upper()} quantization: further memory compression; watch the quality retention"


def _disabled_prefix_cache_reason(workload: WorkloadSummary) -> str:
    """Explain the actual bottleneck behind disabling Prefix Cache.

    Attribute first to the workload-side metric that missed the bar
    (coverage/reuse); if both metrics pass yet it is still disabled, the
    backend capability is insufficient (it does not declare prefix_cache
    support), and in that case outputting "reuse rate only X%" would contradict
    the actual numbers.
    """
    coverage = _prefix_coverage(workload)
    low_coverage = not exceeds_prefix_cache_threshold(
        coverage, PREFIX_CACHE_MIN_COVERAGE
    )
    low_reuse = not exceeds_prefix_cache_threshold(
        workload.prefix_reuse_rate, PREFIX_CACHE_MIN_REUSE
    )
    if not low_coverage and not low_reuse:
        return "the current backend does not declare Prefix Cache support"
    if low_coverage and low_reuse:
        return (
            f"traffic prefix coverage only {_format_prefix_metric(coverage, PREFIX_CACHE_MIN_COVERAGE)}"
            f" (needs >{format_percent(PREFIX_CACHE_MIN_COVERAGE)}), "
            f"reuse rate only {_format_prefix_metric(workload.prefix_reuse_rate, PREFIX_CACHE_MIN_REUSE)}"
            f" (needs >{format_percent(PREFIX_CACHE_MIN_REUSE)})"
        )
    if low_coverage:
        return (
            f"traffic prefix coverage only {_format_prefix_metric(coverage, PREFIX_CACHE_MIN_COVERAGE)}"
            f" (needs >{format_percent(PREFIX_CACHE_MIN_COVERAGE)})"
        )
    return (
        f"traffic prefix reuse rate only {_format_prefix_metric(workload.prefix_reuse_rate, PREFIX_CACHE_MIN_REUSE)}"
        f" (needs >{format_percent(PREFIX_CACHE_MIN_REUSE)})"
    )


def _format_prefix_metric(value: float, threshold: float) -> str:
    """When the value rounds near the threshold, display it at the threshold to avoid "only 30.000000000000004% (needs >30%)"."""
    if math.isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-15):
        value = threshold
    return format_percent(value, reference=threshold)
