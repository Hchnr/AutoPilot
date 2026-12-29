"""Shared helpers and small formatters for the plan report."""

import math

from autopilot.formatting import format_percent
from autopilot.models import (
    DeploymentPlan,
    SloConfig,
)
from autopilot.models.profile import ProfileProvenance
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


def context_window_warning(
    oversized: int | None, total: int, window: int | None
) -> str | None:
    """Report observed oversized requests when the trace was checked."""
    if not oversized or not total or window is None:
        return None
    share = format_percent(oversized / total, reference=0)
    return (
        f"{oversized}/{total} requests ({share}) exceed the model context window "
        f"(max_model_len={window}), based on total tokens per request. The backend "
        "may truncate or reject these requests. Check serving behavior before rollout."
    )


def profile_calibration_note(provenance: ProfileProvenance, pipeline_parallel: int) -> str:
    """Disclose measured scope separately from the numeric profile match."""
    if provenance.source == "default":
        return "The conservative default estimate has no matched calibration."
    backend = provenance.calibration_backend
    model = provenance.calibration_model or "undeclared"
    version = backend.version if backend and backend.version else "undeclared"
    widths = backend.pipeline_parallel_values if backend else None
    pp = ", ".join(map(str, sorted(set(widths)))) if widths else "undeclared"
    parts = [
        f"The profile file declares calibration for model {model}, backend version {version}, "
        f"and PP values {pp} (undeclared fields have unknown coverage)."
    ]
    if provenance.backend_version_requirement is not None:
        parts.append(
            f"The plan requests backend version {provenance.backend_version_requirement}."
        )
    if provenance.calibration_model and provenance.calibration_model != provenance.planned_model:
        parts.append(f"The planned model {provenance.planned_model} differs from calibration.")
    if widths and pipeline_parallel not in widths:
        parts.append(f"The planned PP={pipeline_parallel} is outside the declared scope.")
    return " ".join(parts)


def pipeline_estimate_warning(pipeline_parallel: int) -> str:
    """Explain why the model cannot confirm the performance of a PP topology."""
    bubbles = format_percent((pipeline_parallel - 1) / pipeline_parallel)
    return (
        f"PP={pipeline_parallel} has no separate calibration lookup. Profile keys cover "
        "GPU, backend, precision and TP. The estimates do not model pipeline bubbles, "
        f"which can cause about {bubbles} efficiency loss with a single microbatch in flight. "
        "Measure latency and throughput on the target topology before sizing replicas."
    )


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
