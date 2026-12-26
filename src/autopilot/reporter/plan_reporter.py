"""Plan report generator.

Section rendering lives in :mod:`autopilot.reporter.plan_report_sections`; the
public helper functions are re-exported here for existing importers.
"""

from autopilot.models import (
    BackendsConfig,
    ModelSpec,
    PlanResult,
    SloConfig,
    WorkloadSummary,
)
from autopilot.models.cluster import ClusterSpec
from autopilot.reporter.plan_report_helpers import (  # noqa: F401
    _CONSTRAINT_FIELDS,
    _describe_tradeoff,
    _exceeds_p99_budget,
    _format_formula_operand,
    assumed_constraints,
    confidence_level,
    scale_out_allowance,
)
from autopilot.reporter.plan_report_sections import (
    _render_alternatives,
    _render_capacity_headroom,
    _render_confidence,
    _render_cost_estimation,
    _render_decision_rationale,
    _render_disaggregation_advisory,
    _render_estimated_latency,
    _render_memory_estimation,
    _render_multi_pool_advisory,
    _render_predeployment,
    _render_recommended_configuration,
    _render_resource_constraints,
    _render_scoring_breakdown,
    _render_unverified_assumptions,
    _render_workload_summary,
)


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
    assumed = assumed_constraints(slo)
    level = confidence_level(plan.confidence)
    lines: list[str] = []
    lines.append("# Deployment Decision Report\n")
    args = (lines, result, workload, slo, model, backends, cluster, plan, assumed, level)
    for render in (
        _render_workload_summary,
        _render_resource_constraints,
        _render_recommended_configuration,
        _render_scoring_breakdown,
        _render_memory_estimation,
        _render_capacity_headroom,
        _render_cost_estimation,
        _render_decision_rationale,
        _render_estimated_latency,
        _render_alternatives,
        _render_confidence,
        _render_unverified_assumptions,
        _render_predeployment,
        _render_disaggregation_advisory,
        _render_multi_pool_advisory,
    ):
        render(*args)
    return "\n".join(lines)
