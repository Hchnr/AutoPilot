"""Plan report generator."""

import math

from autopilot.analyzer.workload import (
    ASSUMED_DECODE_MS_PER_TOKEN,
    ASSUMED_PREFILL_MS_PER_TOKEN,
)
from autopilot.formatting import format_number, format_percent, format_rate
from autopilot.models import (
    BackendsConfig,
    DeploymentPlan,
    ModelSpec,
    PlanResult,
    SloConfig,
    WorkloadSummary,
)
from autopilot.models.cluster import ClusterSpec, declared_memory_gb
from autopilot.models.slo import assumed_constraint_fields


def _format_formula_operand(value: float) -> str:
    """Keep 15 significant digits for end-to-end formula operands so readers can reproduce the displayed result.

    The default ``:g`` keeps only 6 significant digits: 158.3884 + 16.30384 × 799
    would print as "158.388 + 16.3038 × 799", making the reader's recomputation
    differ from the displayed result by 0.04ms; if token counts go through the
    two-decimal ``format_number``, 799.333 becomes 799.33, amplifying the error
    when multiplied by ITL. ``.15g`` keeps enough precision, still drops the
    decimal point on integers, and cleans up float noise.
    """
    return f"{value:.15g}"


def _exceeds_p99_budget(value: float, budget: float) -> bool:
    """Whether the estimated P99 end-to-end latency clearly exceeds the declared budget (float noise at the threshold counts as compliant).

    e2e = P95 TTFT + P95 ITL × (P99 output - 1) is computed from floats
    multiplied/added after profile interpolation/upscaling, and may carry
    ~1e-12 noise when it lands exactly on the budget (e.g. 12285.000000000002
    against a budget of 12285). A strict ``>`` would emit the self-contradictory
    warning "12285ms > p99_e2e_ms = 12285.0ms"; it shares the same tolerance as
    the planner's ``_within_limit`` / the reconcile latency gate.
    """
    if value <= budget:
        return False
    return not math.isclose(value, budget, rel_tol=1e-12, abs_tol=1e-9)


def scale_out_allowance(plan: DeploymentPlan, slo: SloConfig) -> tuple[int, str]:
    """Compute how many more replicas this plan can still add ("allowance") and who determines it.

    The "add replicas" advice is not always executable: the recommended plan
    itself may already have consumed the allowance. In that case the two lines
    at the top of the report — `Total GPUs: 8` and `GPU Pool Capacity: 8 GPUs` —
    directly contradict "add replicas": no cards remain in the pool, so adding
    replicas requires expanding the pool or raising `maximum_gpu_count` first.
    Returns (GPUs that can still be added, name of the limiting constraint),
    shared by the report and the CLI to keep the wording consistent.
    """
    used = plan.replicas * plan.tensor_parallel * plan.pipeline_parallel
    allowance = slo.constraints.maximum_gpu_count
    limit_name = "maximum_gpu_count"
    if plan.gpu_pool_capacity is not None and plan.gpu_pool_capacity < allowance:
        allowance = plan.gpu_pool_capacity
        limit_name = "the GPU pool's capacity"
    return max(allowance - used, 0), limit_name


def confidence_level(confidence: float) -> str:
    """Map plan confidence onto the four tiers consistent with ProfileLookup origins.

    ``exact`` (exact match / 1.0), ``interpolated`` (same-GPU interpolation or
    extrapolation / 0.7), ``scaled`` (cross-GPU scaling / 0.5), ``default``
    (conservative default / 0.3).

    The report wording and the CLI summary share these thresholds in one place:
    if each side wrote its own 0.8/0.6/0.4, changing a threshold would
    inevitably miss one copy and the terminal and report would assign
    different tiers to the same plan.
    """
    if confidence >= 0.8:
        return "exact"
    if confidence >= 0.6:
        return "interpolated"
    if confidence >= 0.4:
        return "scaled"
    return "default"


#: Constraint field → (display name in report, unit); order matches the report's Resource Constraints section
_CONSTRAINT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("p95_ttft_ms", "P95 TTFT", "ms"),
    ("p95_itl_ms", "P95 ITL", "ms"),
    ("p99_e2e_ms", "P99 end-to-end", "ms"),
    ("minimum_quality_retention", "min quality retention", ""),
    ("minimum_capacity_headroom", "min capacity headroom", "ratio"),
    ("maximum_gpu_count", "max GPU count", ""),
)


def assumed_constraints(slo: SloConfig) -> list[str]:
    """List constraints not explicitly declared in slo.yaml and therefore using built-in defaults (with the effective values).

    The field defaults of ``SloConstraints`` make "not written" and "written as
    the default" look identical in artifacts: a report that always says
    ``SLO: P95 TTFT ≤ 800ms`` lets readers assume that is their declared target
    when it is actually a built-in default. If the real SLO is looser, the plan
    is over-provisioned (buying more GPUs); if stricter, the plan itself misses
    the SLO while the report still claims compliance — in both cases readers
    need to know "this number is not what you asked for".
    """
    # The "not written" determination lives in one place, models/slo.py: the
    # reconcile side reads the same function for "which snapshot thresholds are
    # actually built-in defaults", preventing the two sides from drifting.
    assumed_fields = set(assumed_constraint_fields(slo))
    assumed: list[str] = []
    for name, label, unit in _CONSTRAINT_FIELDS:
        if name not in assumed_fields:
            continue
        value = getattr(slo.constraints, name)
        if unit == "ms":
            shown = f"{value:g}ms"
        elif unit == "ratio":
            shown = format_percent(value)
        else:
            shown = f"{value:g}"
        assumed.append(f"{label} {shown}")
    return assumed


def generate_plan_report(
    result: PlanResult,
    workload: WorkloadSummary,
    slo: SloConfig,
    model: ModelSpec,
    backends: BackendsConfig,
    cluster: ClusterSpec | None = None,
) -> str:
    """Generate decision_report.md."""
    plan = result.recommended
    lines = []

    lines.append("# Deployment Decision Report\n")

    # Workload Summary
    lines.append("## Workload Summary\n")
    lines.append(f"- Total requests: {workload.total_requests}")
    lines.append(
        f"- Input tokens: P50={format_number(workload.input_tokens_p50)}, "
        f"P90={format_number(workload.input_tokens_p90)}, "
        f"P99={format_number(workload.input_tokens_p99)}"
    )
    lines.append(
        f"- Output tokens: P50={format_number(workload.output_tokens_p50)}, "
        f"P90={format_number(workload.output_tokens_p90)}, "
        f"P99={format_number(workload.output_tokens_p99)}"
    )
    lines.append(
        f"- Average RPS: {format_rate(workload.avg_rps)}, "
        f"Peak RPS: {format_rate(workload.peak_rps)}"
    )
    if workload.rps_span_unknown:
        # When the observation span is under 1 second (all records share one
        # timestamp, or there is a single record), RPS is an assumed "record
        # count / 1 second" value, not a measurement: writing "Average RPS: N"
        # directly would make operators treat it as measured throughput and buy
        # hardware accordingly; a millisecond-scale span converted as measured
        # would turn 2 requests into 2000 rps and make the plan infeasible when
        # the only real issue is that the trace is too short.
        lines.append(
            "- ⚠️ **RPS basis is assumed, not measured**: the trace's observation span "
            "is shorter than 1 second (records may even share one timestamp), so no "
            "request rate can be derived from it. The RPS/concurrency figures above "
            "assume the whole trace arrived within 1 second (hence requests-in-trace == "
            "RPS). If the real trace spans longer, the load — and therefore the "
            "capacity, GPU count and cost below — is overstated; re-export the trace "
            "with real per-request timestamps covering at least a few minutes before "
            "acting on this plan."
        )
    # The candidate generator caps the KV cache context at min(P99 input + P99
    # output, max_model_len), silently dropping anything beyond the context
    # window: those requests cannot complete a full pass in the backend (they
    # are truncated or rejected), so the plan's latency/throughput only hold for
    # the traffic that fits — this must be stated.
    p99_context = workload.input_tokens_p99 + workload.output_tokens_p99
    if p99_context > model.max_model_len:
        lines.append(
            "- ⚠️ **Part of the trace exceeds the model context window**: P99 input + "
            f"P99 output = {format_number(p99_context)} tokens > max_model_len = "
            f"{model.max_model_len}. Requests longer than the window cannot be served in "
            "one pass (the backend truncates or rejects them), so the latency, throughput "
            "and KV-cache sizing below only describe the requests that fit — the KV "
            "estimate assumes the context is capped at max_model_len. Measure the share of "
            "oversized requests (or raise max_model_len) before acting on this plan"
        )
    lines.append(f"- Burst ratio: {workload.burst_ratio:.2f}")
    lines.append(f"- Prefix reuse rate: {workload.prefix_reuse_rate:.2%}")
    lines.append(
        f"- Prefix coverage: {workload.requests_with_prefix / max(workload.total_requests, 1):.2%}"
    )
    lines.append(
        f"- Estimated concurrency: {workload.estimated_concurrency:.1f} "
        f"(Little's law with an assumed {ASSUMED_DECODE_MS_PER_TOKEN:g}ms decode + "
        f"{ASSUMED_PREFILL_MS_PER_TOKEN:g}ms prefill per token — an assumption, not a "
        "measurement; see Unverified Assumptions)"
    )
    # Latency/SLO are estimated from peak concurrency while the line above is
    # average concurrency. Both numbers must be shown, or readers will assume
    # "Estimated concurrency 8.3" is the denominator of the SLO checks (it can
    # differ by 7.9x under burst).
    if workload.peak_concurrency > workload.estimated_concurrency:
        lines.append(
            f"- Peak concurrency: {workload.peak_concurrency:.1f} at peak RPS "
            f"(same assumption; the latency/SLO estimates below and this plan's TTFT/ITL "
            f"checks are sized on this, not on the average-load figure above)"
        )
    lines.append(
        f"- Workload type: {'prefill-heavy' if workload.is_prefill_heavy else 'decode-heavy'}"
    )
    lines.append(
        f"- Latency sensitivity: {'high' if workload.is_latency_sensitive else 'throughput-oriented'}"
    )
    if workload.has_time_pattern:
        lines.append(
            f"- Time pattern: yes (peak={format_rate(workload.peak_window_rps)} RPS, "
            f"valley={format_rate(workload.valley_window_rps)} RPS)"
        )
    else:
        lines.append("- Time pattern: no significant pattern")
    lines.append("")

    # Resource Constraints
    lines.append("## Resource Constraints\n")
    lines.append(
        f"- Model: {model.name} ({model.parameter_count} params, {model.num_layers} layers)"
    )
    lines.append(f"- Max model length: {model.max_model_len}")
    lines.append(
        f"- SLO: P95 TTFT ≤ {slo.constraints.p95_ttft_ms}ms, P95 ITL ≤ {slo.constraints.p95_itl_ms}ms"
    )
    lines.append(f"- Max GPU count: {slo.constraints.maximum_gpu_count}")
    lines.append(
        f"- Min quality retention: {slo.constraints.minimum_quality_retention}"
    )
    lines.append(
        f"- Min capacity headroom: {format_percent(slo.constraints.minimum_capacity_headroom)}"
    )
    # "Not written" and "written as the default" must be distinguishable: the
    # line below is the only place explaining which of the numbers above
    # actually come from built-in defaults rather than the user's declared
    # targets.
    assumed = assumed_constraints(slo)
    if assumed:
        lines.append(
            "- ⚠️ **Assumed from built-in defaults** (not declared in slo.yaml): "
            + ", ".join(assumed)
            + " — candidates were filtered against these values"
        )
    lines.append("")

    # Recommended Configuration
    lines.append("## Recommended Configuration\n")
    lines.append(f"- GPU Pool: {plan.gpu_pool} ({plan.gpu_type})")
    # Spot reclamation risk: competitors (KServe, llm-d) treat spot/preemptible
    # capacity as a tier that needs an on-demand fallback; if the recommended
    # plan runs on a spot pool the report must say so — silently planning
    # production traffic on reclaimable GPUs is exactly the kind of unstated
    # assumption this report exists to surface.
    if cluster is not None:
        selected = next(
            (p for p in cluster.gpu_pools if p.id == plan.gpu_pool), None
        )
        if selected is not None and selected.pricing_model == "spot":
            on_demand_ids = [
                p.id
                for p in cluster.gpu_pools
                if p.id != plan.gpu_pool and p.pricing_model == "on_demand"
            ]
            fallback = (
                f"on-demand fallback pool(s) available in the cluster: {', '.join(on_demand_ids)}"
                if on_demand_ids
                else "no on-demand pool exists in the cluster — GPU reclamation "
                "would interrupt serving with nowhere to fail over"
            )
            lines.append(
                f"- ⚠️ **Spot pricing**: pool `{plan.gpu_pool}` is declared "
                "`pricing_model: spot` — instances can be reclaimed at any "
                f"time ({fallback}). Cost figures below assume the spot rate"
            )
    # Pool capacity is the physical ceiling for reconcile scale-out (the min of
    # it and the SLO GPU budget) and must be visible.
    if plan.gpu_pool_capacity is not None:
        lines.append(f"- GPU Pool Capacity: {plan.gpu_pool_capacity} GPUs")
    lines.append(f"- Backend: {plan.backend}")
    lines.append(f"- Replicas: {plan.replicas}")
    lines.append(f"- Tensor Parallel: {plan.tensor_parallel}")
    lines.append(f"- Pipeline Parallel: {plan.pipeline_parallel}")
    lines.append(f"- Precision: {plan.precision}")
    lines.append(f"- KV Cache Dtype: {plan.kv_cache_dtype}")
    lines.append(f"- Max Num Seqs: {plan.max_num_seqs}")
    lines.append(f"- Max Batched Tokens: {plan.max_num_batched_tokens}")
    lines.append(
        f"- Prefix Cache: {'enabled' if plan.enable_prefix_cache else 'disabled'}"
    )
    lines.append(
        f"- Chunked Prefill: {'enabled' if plan.enable_chunked_prefill else 'disabled'}"
    )
    if plan.enable_chunked_prefill:
        lines.append(f"- Prefill Chunk Size: {plan.prefill_chunk_size}")
    lines.append("")

    # Scoring Breakdown
    lines.append("## Scoring Breakdown\n")
    lines.append(f"- Overall score: {plan.score:.4f}")
    lines.append(f"- Optimization objective: {slo.objective.primary}")
    lines.append(f"- Confidence: {plan.confidence:.2f}")
    lines.append("")

    # Memory Estimation
    lines.append("## Memory Estimation\n")
    lines.append(
        f"- Estimated peak memory per GPU: {plan.estimated_peak_memory_per_gpu_gb:.1f} GB"
    )
    if result.memory_details:
        lines.append(
            f"- Model weight per GPU: {result.memory_details.get('model_weight_per_gpu_gb', 0):.1f} GB"
        )
        lines.append(
            f"- KV cache per token: {result.memory_details.get('kv_cache_per_token_bytes', 0):.0f} bytes"
        )
    # KV/peak memory sizing basis: reserved on the trace's P99 context, while
    # the model can accept requests up to max_model_len. Without stating this
    # number, "peak memory 56.5GB, headroom 29%" would be taken as a worst-case
    # bound, though a few long-context requests can exhaust the headroom (see
    # the explicit warning below).
    if plan.kv_sizing_context_tokens is not None:
        lines.append(
            f"- KV cache sizing context: {plan.kv_sizing_context_tokens} tokens per "
            "sequence (P99 input+output of the trace, capped at "
            f"max_model_len={model.max_model_len})"
        )
        if plan.kv_sizing_context_tokens < model.max_model_len:
            kv_ratio = model.max_model_len / plan.kv_sizing_context_tokens
            lines.append(
                f"- ⚠️ **Memory headroom is not a worst-case bound**: it is sized for "
                f"{plan.kv_sizing_context_tokens}-token sequences, while the model accepts "
                f"up to {model.max_model_len} tokens. A request near max_model_len holds "
                f"~{format_number(kv_ratio, reference=1.0)}× the KV of the assumed sequence, so a handful of "
                "concurrent long-context requests can exhaust the headroom above and OOM. "
                "Sizing the KV pool for the long-context share (or capping the served "
                "context) is a capacity decision this planner does not make"
            )
    lines.append("")

    # Capacity & Headroom
    lines.append("## Capacity & Headroom\n")
    lines.append(
        f"- Estimated capacity headroom: {plan.estimated_capacity_headroom:.2%}"
    )
    lines.append(
        f"- Required minimum: {format_percent(slo.constraints.minimum_capacity_headroom)}"
    )
    lines.append(f"- Estimated memory headroom: {plan.estimated_memory_headroom:.2%}")
    # When the memory in the GPU model name contradicts memory_gb, the peak
    # memory/headroom above are computed from memory_gb while throughput /
    # latency come from the gpu_type profile: the two figures describe
    # different cards.
    gpu_memory_gb = result.memory_details.get("gpu_memory_gb")
    declared_gb = declared_memory_gb(plan.gpu_type)
    if (
        gpu_memory_gb is not None
        and declared_gb is not None
        and abs(declared_gb - gpu_memory_gb) > 0.5
    ):
        lines.append(
            f"- ⚠️ **`memory_gb` disagrees with the GPU model name**: cluster.yaml "
            f"declares `memory_gb: {gpu_memory_gb:g}` for `gpu_type: {plan.gpu_type}`, "
            f"whose name says {declared_gb:g} GB. Feasibility, `max_num_seqs` and the "
            f"memory headroom above are computed against {gpu_memory_gb:g} GB, while "
            f"throughput / latency come from the profile keyed by `{plan.gpu_type}`. "
            "If these are not the same card, the 'fits' verdict above is about a "
            "different GPU — fix `memory_gb` (or the model name) and re-run"
        )
    lines.append("")

    # Cost Estimation
    lines.append("## Cost Estimation\n")
    total_gpus = plan.replicas * plan.tensor_parallel * plan.pipeline_parallel
    lines.append(f"- Total GPUs: {total_gpus}")
    lines.append(f"- Estimated hourly cost: ${plan.estimated_hourly_cost:.2f}")
    lines.append(f"- Estimated monthly cost: ${plan.estimated_hourly_cost * 720:.0f}")
    # When the per-GPU price is 0 (on-prem / not yet quoted), all three cost
    # lines are 0: it reads as "free" when the truth is "no price". The same 0
    # also makes minimize_hourly_cost assign an identical constant to every
    # candidate, degrading the ranking to latency / throughput / quality only —
    # if this is not called out, the "cheapest" claim in the report corroborates
    # the cost column below it, the most easily believed wrong conclusion.
    if plan.estimated_hourly_cost <= 0:
        lines.append(
            "- ⚠️ **Cost is unknown, not free**: the GPU pool's "
            "`hourly_cost_per_gpu` is 0 (or every pool in the cluster is), so the "
            "hourly/monthly figures above are a missing price rather than a measured "
            "cost. `minimize_hourly_cost` then scores every candidate identically and "
            "the ranking is decided by latency / throughput / quality alone — with all "
            "prices at 0 the built-in scenarios even recommend a different plan. Fill "
            "in real per-GPU prices and re-run before using these numbers to buy anything"
        )
    lines.append("")

    # Decision Rationale
    lines.append("## Decision Rationale\n")
    for key, reason in plan.rationale.items():
        lines.append(f"- Why this {key}: {reason}")
    lines.append("")

    # Estimated Latency
    lines.append("## Estimated Latency\n")
    lines.append(
        f"- P95 TTFT: {format_number(plan.estimated_p95_ttft_ms)}ms "
        f"(SLO: {slo.constraints.p95_ttft_ms}ms)"
    )
    lines.append(
        f"- P95 ITL: {format_number(plan.estimated_p95_itl_ms)}ms "
        f"(SLO: {slo.constraints.p95_itl_ms}ms)"
    )
    # End-to-end latency = first-token wait plus the sum of intervals of the
    # remaining tokens. p99_e2e_ms declared in the SLO never participates in
    # candidate filtering, and the previous report never mentioned it, so
    # operators would believe "all three SLOs are checked". Measured on
    # scenario_3 (P99 output 2977 tokens): TTFT 277ms + ITL 16ms × 2976 ≈ 47.9s,
    # far above the declared 30s, with no mention in the report. Here we derive
    # a comparable estimate from the P99 output length and warn clearly when it
    # exceeds the declared budget, instead of pretending it is "indirectly
    # covered by TTFT/ITL".
    e2e_p99_ms = plan.estimated_p95_ttft_ms + plan.estimated_p95_itl_ms * max(
        workload.output_tokens_p99 - 1.0, 0.0
    )
    lines.append(
        f"- Estimated P99 end-to-end latency: {format_number(e2e_p99_ms)}ms "
        f"(P95 TTFT + P95 ITL × (P99 output tokens - 1) = "
        f"{_format_formula_operand(plan.estimated_p95_ttft_ms)} + "
        f"{_format_formula_operand(plan.estimated_p95_itl_ms)} × "
        f"{_format_formula_operand(max(workload.output_tokens_p99 - 1.0, 0.0))})"
    )
    # Both operands and result use the format that keeps necessary decimals
    # rather than :.0f: rounding the result would print 8237.12 as 8237ms,
    # self-contradicting the next line's breach warning of
    # 8237.12ms > 8000ms; rounding the operands (e.g. ITL 16.3038 → 16) makes a
    # reader recomputing "158 + 16 × 3942" get 63230 instead of 64429 — the
    # whole point of the formula is that it is checkable, so the operands must
    # reproduce the result.
    # Only warn when the user explicitly wrote p99_e2e_ms: the default value
    # (10000ms) is nobody's budget, and using it to reject a plan would just
    # produce an unactionable warning.
    declared_e2e = "p99_e2e_ms" in slo.constraints.model_fields_set
    if declared_e2e and _exceeds_p99_budget(
        e2e_p99_ms, slo.constraints.p99_e2e_ms
    ):
        # "Add replicas" is only executable while the allowance is not
        # exhausted: how many cards remain in the pool is the difference
        # between this plan's replicas × TP × PP and the allowance. Writing
        # "add replicas" even when exhausted would collide with the same
        # report's `Total GPUs: 8` / `GPU Pool Capacity: 8 GPUs`.
        spare, limit_name = scale_out_allowance(plan, slo)
        if spare >= plan.tensor_parallel * plan.pipeline_parallel:
            remedy = "Either add replicas / a faster pool to cut per-token latency, or "
        else:
            remedy = (
                "A replica needs "
                f"{plan.tensor_parallel * plan.pipeline_parallel} more GPUs and only "
                f"{spare} remain under {limit_name}, so adding replicas requires raising "
                "that limit first; what can be done today is a pool with faster "
                "per-token latency, or "
            )
        lines.append(
            "- ⚠️ **Estimated end-to-end latency exceeds the declared P99 budget**: "
            f"{format_number(e2e_p99_ms, reference=slo.constraints.p99_e2e_ms)}ms > p99_e2e_ms = {slo.constraints.p99_e2e_ms}ms. "
            "AutoPilot only enforces P95 TTFT and P95 ITL when choosing a plan, so this "
            "plan passes every checked constraint while still missing the end-to-end "
            f"budget. {remedy}"
            "raise p99_e2e_ms if the budget was never meant to bind"
        )
    # Profile keys are (gpu_type, backend, precision, tp) with no pp dimension:
    # a PP>1 plan gets a "single-card single-stage" profile whose TTFT/ITL/
    # throughput exclude pipeline bubbles (docs/key-considerations.md records a
    # loss of about (PP-1)/PP). Without declaring this, readers would treat the
    # 55.5% capacity headroom and the 433ms TTFT as measured extrapolations of
    # the PP=2 topology, when they are just a direct reuse of a single-stage
    # profile.
    if plan.pipeline_parallel > 1:
        lines.append(
            "- ⚠️ **PP="
            f"{plan.pipeline_parallel} was never measured**: profiles are keyed by "
            f"(GPU, backend, precision, TP={plan.tensor_parallel}) and carry no pipeline "
            "dimension, so the TTFT/ITL above and the capacity headroom come from a "
            "single-stage profile of the same GPU. Pipeline bubbles (≈"
            f"{format_percent((plan.pipeline_parallel - 1) / plan.pipeline_parallel)} efficiency loss "
            "in the worst case, far less with many micro-batches in flight) are not "
            "modeled, so the capacity headroom is an upper bound; measure per-token "
            "latency and throughput on the target deployment before sizing replicas "
            "from it"
        )
    lines.append("")

    # Alternatives
    lines.append("## Alternatives\n")
    if not result.alternatives:
        # With only one feasible plan the old report still rendered the table
        # header, leaving readers staring at an empty table with only a header,
        # unable to distinguish "all other candidates were eliminated by hard
        # constraints" from "report generation failed / data missing".
        lines.append(
            "No other feasible plan exists besides the recommended one: all other "
            "candidates were eliminated by SLO, memory, quality-retention or GPU-budget "
            "constraints, or deduplicated for being behaviorally equivalent to the "
            "recommended plan."
        )
        lines.append("")
    else:
        lines.append(
            "| # | GPU Pool | Backend | TP | PP | Precision | KV Dtype | Replicas | Cost/hr | Score | Trade-off |"
        )
        lines.append(
            "|---|----------|---------|----|----|-----------|----------|----------|---------|-------|-----------|"
        )
        for i, alt in enumerate(result.alternatives, 1):
            tradeoff = _describe_tradeoff(plan, alt)
            # `auto` is behaviorally equivalent to the KV dtype matching the
            # weight precision (see the PRECISION_BYTES resolution chain in
            # estimator.memory); showing the bare `auto` in the report would
            # prevent operators from reading the actual memory footprint off the
            # alternatives table, so annotate it as `auto(→actual dtype)`.
            kv_display = alt.kv_cache_dtype
            if kv_display == "auto":
                kv_display = f"auto(→{alt.precision})"
            lines.append(
                f"| {i} | {alt.gpu_pool} | {alt.backend} | {alt.tensor_parallel} | "
                f"{alt.pipeline_parallel} | {alt.precision} | {kv_display} | "
                f"{alt.replicas} | "
                f"${alt.estimated_hourly_cost:.1f} | {alt.score:.3f} | {tradeoff} |"
            )
        lines.append("")

    # Confidence Assessment
    lines.append("## Confidence Assessment\n")
    level = confidence_level(plan.confidence)
    if level == "exact":
        # "exact" only means the (gpu, backend, precision, TP) cell has a
        # measured profile; for PP>1 that profile describes a single-stage
        # deployment, and writing "for this configuration" would suggest the
        # PP=2 topology is also calibrated (measured: a PP=2 plan labeled High
        # confidence 1.00).
        suffix = (
            f", but it describes the TP={plan.tensor_parallel} single-stage topology: "
            f"PP={plan.pipeline_parallel} pipeline behaviour is not separately calibrated "
            "(see Estimated Latency)"
            if plan.pipeline_parallel > 1
            else ""
        )
        lines.append(
            f"- **High confidence** ({plan.confidence:.2f}): Profile data available for "
            f"this configuration{suffix}"
        )
    elif level == "interpolated":
        lines.append(
            f"- **Medium confidence** ({plan.confidence:.2f}): Profile interpolated "
            "or extrapolated from this GPU's measured profiles"
        )
    elif level == "scaled":
        # 0.5 comes from cross-GPU-type scaling (ProfileLookup's scaled tier):
        # the numbers are another GPU's measurements times a conservative
        # penalty. Previously both tiers were labeled "interpolated from similar
        # configurations", making readers think the data came from interpolating
        # the same GPU's measurements.
        lines.append(
            f"- **Medium confidence** ({plan.confidence:.2f}): Profile scaled from a "
            "different GPU type's measurements (0.8x penalty applied), "
            "validate on the target GPU before rollout"
        )
    else:
        lines.append(
            f"- **Low confidence** ({plan.confidence:.2f}): Limited profile data, using conservative estimates"
        )
    lines.append("")

    # Unverified Assumptions
    lines.append("## Unverified Assumptions\n")
    lines.append(
        "- Activation memory is assumed negligible relative to model weights and KV cache"
    )
    lines.append("- CUDA graph memory is included in runtime overhead estimate")
    # KV and peak memory are reserved on the trace's P99 context, not on
    # max_model_len: without declaring this, "peak memory + memory headroom"
    # would be taken as a worst-case bound.
    lines.append(
        "- KV cache is sized on the trace's P99 context (see Memory Estimation), not on "
        "max_model_len: longer requests need proportionally more KV, so the peak-memory "
        "figure and the memory headroom above are bounds for the observed workload, not "
        "worst-case guarantees"
    )
    lines.append(
        "- Communication penalty factors are based on historical profiles, not measured for this specific deployment"
    )
    # Concurrency and max_num_seqs are both derived from a "per-token serving
    # time" that has no measured basis; without declaring this, readers would
    # take max_num_seqs as a conclusion computed from measured concurrency.
    lines.append(
        f"- Per-token serving time is assumed to be {ASSUMED_DECODE_MS_PER_TOKEN:g}ms/token "
        f"for decode plus {ASSUMED_PREFILL_MS_PER_TOKEN:g}ms/token for prefill, not measured "
        "on this GPU. It drives both the estimated concurrency above and the batch size "
        "derived from it (max num seqs ≈ concurrency × 1.5): if real per-token latency is "
        "higher, the true concurrency and the batch size needed to serve it are larger than "
        "reported, and throughput/SLO estimates below are optimistic"
    )
    # p99_e2e_ms is only derived for comparison in the report and never
    # participates in candidate filtering: without this line, readers would
    # believe "all three SLOs were enforced as hard constraints" for a field
    # declared in the SLO.
    lines.append(
        "- End-to-end latency is derived, not measured: the figure above multiplies "
        f"P95 ITL by the trace's P99 output length ({format_number(workload.output_tokens_p99)} "
        "tokens) and adds P95 TTFT. p99_e2e_ms in slo.yaml is never used to reject "
        "candidates, so a plan can pass every checked constraint and still miss it"
    )
    # The version in backends.yaml is only a user declaration; AutoPilot never
    # inspects the deployed backend version: nothing in the artifacts records
    # the check, and operators would believe ">=0.6.0" was verified. Disclose
    # "declared but not verified" for each backend the plan actually uses.
    declared_versions = []
    used_backends = dict.fromkeys(
        [plan.backend, *(a.backend for a in result.alternatives)]
    )
    for backend_name in used_backends:
        spec = backends.backends.get(backend_name)
        if spec is not None and spec.version:
            declared_versions.append(f"{backend_name} {spec.version}")
    if declared_versions:
        lines.append(
            "- Backend version floors are declared, not verified: "
            + ", ".join(declared_versions)
            + " come from backends.yaml and AutoPilot never inspects the deployed "
            "backend, so a binary older than the declared floor will silently serve "
            "this plan with fewer features (e.g. prefix cache / chunked prefill) than "
            "the estimates assume"
        )
    if level != "exact":
        lines.append(
            "- Latency estimates are based on interpolated, cross-GPU scaled, or "
            "default profiles and may differ from actual performance"
        )
    # Constraint defaults directly determine candidate elimination and GPU
    # count: if the real SLO is looser the plan is over-provisioned, and if it
    # is stricter the recommended plan itself misses the SLO. Spell out the
    # consequences so readers know whether to re-run.
    if assumed:
        lines.append(
            "- Constraints missing from slo.yaml fall back to built-in defaults ("
            + ", ".join(assumed)
            + "). If your real SLO is looser, this plan is over-provisioned (more GPUs "
            "and cost than needed); if tighter, the recommended plan can violate it "
            "while every checked constraint here is reported as met — declare them and "
            "re-run plan"
        )
    lines.append("")

    # Pre-deployment Verification
    lines.append("## Pre-deployment Verification Recommendations\n")
    lines.append(
        "1. Run a short stress test with representative traffic to verify TTFT and ITL"
    )
    lines.append("2. Monitor GPU memory usage during peak load to confirm headroom")
    lines.append(
        "3. Validate KV cache utilization stays below 90% under peak concurrency"
    )
    if plan.precision == "fp8":
        lines.append(
            "4. Run quality evaluation to confirm fp8 quality meets retention threshold"
        )
    if plan.enable_prefix_cache:
        lines.append(
            f"{'5' if plan.precision == 'fp8' else '4'}. Verify prefix cache hit rate with production traffic"
        )
    lines.append("")

    # P/D disaggregation advisory: when the load is dominated by one phase and
    # the cluster has >= 2 pools, hint at a two-pool split. The advisory does
    # not change the recommended plan itself, and the report must state that
    # KV-transfer overhead is not modeled, otherwise readers will treat the
    # advisory as an executable plan.
    advisory = result.disaggregation_advisory
    if advisory:
        lines.append("## P/D Disaggregation Advisory\n")
        lines.append(
            f"- Trigger: {advisory['trigger']} workload\n"
            f"- Suggested prefill pool: `{advisory['prefill_pool_id']}`\n"
            f"- Suggested decode pool: `{advisory['decode_pool_id']}`\n"
            f"- Rationale: {advisory['rationale']}\n"
            f"- ⚠️ {advisory['caveat']}\n"
        )
        lines.append("")

    # Multi-pool placement advisory: when a pool is full and other pools share
    # the same GPU type, suggest where to place overflow replicas. The advisory
    # does not change the recommended plan itself and must disclose that routing
    # overhead is not modeled.
    placement = result.multi_pool_placement
    if placement:
        lines.append("## Multi-Pool Placement Advisory\n")
        for entry in placement["placements"]:
            lines.append(
                f"- `{entry['pool_id']}`: {entry['replicas']} replica(s)"
            )
        if "shortfall" in placement:
            lines.append(
                f"- ⚠️ Still short {placement['shortfall']} replica(s) — no same-GPU-type "
                "pool can absorb the overflow; the plan remains "
                "under-provisioned against needed capacity."
            )
        lines.append(f"- ⚠️ {placement['caveat']}")
        lines.append("")

    return "\n".join(lines)


def _describe_tradeoff(recommended: DeploymentPlan, alternative: DeploymentPlan) -> str:
    """Describe the alternative's trade-offs relative to the recommended plan.

    Latency must consider both TTFT and ITL: when the alternative has a larger
    batch limit the typical pattern is "lower TTFT (fewer queueing waves) but
    higher ITL (larger batches)". Treating TTFT alone as "lower latency" would
    both claim lower latency and, in the recommended plan's context, avoid the
    fact that it is slower per token. Summaries remain fine when both metrics
    move the same direction; mixed directions must be spelled out separately.
    """
    parts = []
    if alternative.estimated_hourly_cost > recommended.estimated_hourly_cost:
        parts.append("higher cost")
    elif alternative.estimated_hourly_cost < recommended.estimated_hourly_cost:
        parts.append("lower cost")

    ttft_lower = alternative.estimated_p95_ttft_ms < recommended.estimated_p95_ttft_ms
    ttft_higher = alternative.estimated_p95_ttft_ms > recommended.estimated_p95_ttft_ms
    itl_lower = alternative.estimated_p95_itl_ms < recommended.estimated_p95_itl_ms
    itl_higher = alternative.estimated_p95_itl_ms > recommended.estimated_p95_itl_ms
    if ttft_lower and itl_lower:
        parts.append("lower latency")
    elif ttft_higher and itl_higher:
        parts.append("higher latency")
    elif ttft_lower or ttft_higher or itl_lower or itl_higher:
        # Mixed directions or one-sided difference: write per metric instead of
        # glossing over with "latency"
        if ttft_lower:
            parts.append("lower TTFT")
        elif ttft_higher:
            parts.append("higher TTFT")
        if itl_lower:
            parts.append("lower ITL")
        elif itl_higher:
            parts.append("higher ITL")

    if (
        alternative.estimated_capacity_headroom
        > recommended.estimated_capacity_headroom
    ):
        parts.append("more headroom")
    elif (
        alternative.estimated_capacity_headroom
        < recommended.estimated_capacity_headroom
    ):
        parts.append("less headroom")

    return ", ".join(parts) if parts else "similar profile"
