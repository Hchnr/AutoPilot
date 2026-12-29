"""Plan workflow: load inputs, generate candidates, score and write artifacts."""

import json
import logging
from hashlib import sha256

import yaml

from autopilot.analyzer.workload import analyze_workload
from autopilot.estimator.memory import (
    MEMORY_FIT_FRACTION,
    MEMORY_MARGIN_FRACTION,
    MemoryEstimator,
)
from autopilot.estimator.profile_lookup import ProfileLookup
from autopilot.loader import (
    load_backends,
    load_cluster,
    load_model_spec,
    load_profiles,
    load_slo,
    load_traffic,
)
from autopilot.models import PlanResult
from autopilot.models.profile import ProfileProvenance
from autopilot.models.slo import assumed_constraint_fields
from autopilot.planner.candidate_generator import generate_candidates
from autopilot.planner.diagnostics import CandidateDiagnostics
from autopilot.planner.disaggregation import assess_disaggregation
from autopilot.planner.placement import assess_multi_pool_placement
from autopilot.planner.scorer import score_and_rank
from autopilot.reporter.plan_reporter import generate_plan_report
from autopilot.workflows.common import _atomic_write_text, _prepare_output_dir

logger = logging.getLogger(__name__)


def plan_workflow(
    model_path: str,
    cluster_path: str,
    backends_path: str,
    traffic_path: str,
    profiles_path: str,
    slo_path: str,
    output_dir: str | None = None,
    write_output: bool = True,
    memory_scenario_max_seqs: int | None = None,
) -> PlanResult:
    """Run the full plan workflow.

    Args:
        write_output: when False, only compute and return the result without
            writing artifacts (dry-run).
        output_dir: directory for artifacts; required when ``write_output=True``.
    """

    # 1. Load inputs
    model = load_model_spec(model_path)
    cluster = load_cluster(cluster_path)
    backends = load_backends(backends_path)
    traffic = load_traffic(traffic_path)
    profiles = load_profiles(profiles_path)
    slo = load_slo(slo_path)

    # 2. Workload analysis
    workload = analyze_workload(traffic, context_window_tokens=model.max_model_len)

    # 3. Initialize estimators
    memory_estimator = MemoryEstimator(model=model)
    profile_lookup = ProfileLookup(profiles=profiles)

    logger.info("Starting plan: model=%s, GPU pools=%d, backends=%d",
                model.name, len(cluster.gpu_pools), len(backends.backends))

    # 4. Generate candidate plans
    diagnostics = CandidateDiagnostics()
    candidates = generate_candidates(
        model=model,
        cluster=cluster,
        backends=backends,
        workload=workload,
        memory_estimator=memory_estimator,
        slo=slo,
        profile_lookup=profile_lookup,
        diagnostics=diagnostics,
    )
    logger.info("Generated candidates: %d", len(candidates))

    # 5. Score and rank
    ranked = score_and_rank(
        candidates=candidates,
        workload=workload,
        slo=slo,
        profile_lookup=profile_lookup,
        cluster=cluster,
        diagnostics=diagnostics,
    )

    result = _build_plan_result(
        ranked=ranked,
        diagnostics=diagnostics,
        workload=workload,
        profile_lookup=profile_lookup,
        memory_estimator=memory_estimator,
        cluster=cluster,
        slo=slo,
    )
    for plan in (result.recommended, *result.alternatives):
        source = profile_lookup.lookup(
            plan.gpu_type, plan.backend, plan.precision, plan.tensor_parallel
        ).source
        calibration = profiles.calibration if source != "default" else None
        plan.profile_provenance = ProfileProvenance(
            source=source,
            planned_model=model.name,
            backend_version_requirement=backends.backends[plan.backend].version,
            calibration_model=calibration.model_name if calibration else None,
            calibration_backend=calibration.backends.get(plan.backend) if calibration else None,
        )

    # The stress scenario is informational and does not change candidate ranking.
    recommended = result.recommended
    if memory_scenario_max_seqs is not None and (
        isinstance(memory_scenario_max_seqs, bool)
        or not isinstance(memory_scenario_max_seqs, int)
        or not 1 <= memory_scenario_max_seqs <= recommended.max_num_seqs
    ):
        raise ValueError(
            "memory_scenario_max_seqs must be an integer between 1 and the "
            f"recommended plan's max_num_seqs ({recommended.max_num_seqs})"
        )
    selected_profile = profile_lookup.lookup(
        recommended.gpu_type, recommended.backend, recommended.precision,
        recommended.tensor_parallel,
    )
    overhead = selected_profile.profile.runtime_memory_overhead_gb
    gpu_memory = result.memory_details["gpu_memory_gb"]
    max_seqs = memory_scenario_max_seqs or recommended.max_num_seqs
    stress_memory = memory_estimator.total_memory_per_gpu(
        precision=recommended.precision,
        kv_dtype=recommended.kv_cache_dtype,
        tp=recommended.tensor_parallel,
        pp=recommended.pipeline_parallel,
        max_num_seqs=max_seqs,
        context_length=model.max_model_len,
        runtime_overhead_gb=overhead,
    )
    result.memory_details["memory_scenarios"] = {
        "kind": "modeled_estimate",
        "unit": "GiB_per_gpu",
        "gpu_type": recommended.gpu_type,
        "gpu_memory_gib": gpu_memory,
        "runtime_overhead_gib": overhead,
        "runtime_overhead_profile_source": selected_profile.source,
        "memory_margin_fraction": MEMORY_MARGIN_FRACTION,
        "fit_limit_fraction": MEMORY_FIT_FRACTION,
        "typical_p99": {
            "context_tokens_per_sequence": recommended.kv_sizing_context_tokens,
            "concurrent_sequences": recommended.max_num_seqs,
            "estimated_memory_gib": recommended.estimated_peak_memory_per_gpu_gb,
            "estimated_fits": (
                recommended.estimated_peak_memory_per_gpu_gb
                <= gpu_memory * MEMORY_FIT_FRACTION
            ),
        },
        "max_context": {
            "context_tokens_per_sequence": model.max_model_len,
            "concurrent_sequences": max_seqs,
            "estimated_memory_gib": stress_memory,
            "estimated_fits": stress_memory <= gpu_memory * MEMORY_FIT_FRACTION,
        },
        "assumptions": (
            "Modeled per-GPU weight, KV cache and declared runtime overhead, plus "
            "a fixed safety margin. It is not a measured peak or a guaranteed "
            "upper bound. Fragmentation, uneven pipeline stages, backend allocation, "
            "CPU offload and shared/unified memory are not modeled."
        ),
        "plan_revision_sha256": None,
    }

    # 7. Output
    if not write_output:
        logger.info("dry-run: skipping artifact write, returning computed result only")
        return result

    _write_plan_artifacts(
        output_dir=output_dir,
        result=result,
        recommended=result.recommended,
        alternatives=result.alternatives,
        workload=workload,
        slo=slo,
        model=model,
        backends=backends,
        cluster=cluster,
    )
    return result


def _build_plan_result(
    *,
    ranked,
    diagnostics,
    workload,
    profile_lookup,
    memory_estimator,
    cluster,
    slo,
) -> PlanResult:
    # 6. Build result
    if not ranked:
        # Reporting only "please check the constraints" cannot guide action:
        # out of memory means change pool/precision, too few GPUs per pool means
        # add cards, SLO violations mean relax thresholds or add replicas - the
        # three actions are entirely different.
        detail = diagnostics.describe()
        message = "Cannot generate any feasible deployment plan"
        if detail:
            message += f": {detail}"
        if diagnostics.considered == 0:
            # Not a single combination was enumerated: empty pools / empty
            # backends / no precision intersection / TP and PP fully
            # incompatible. Previously it only reported "cannot generate any
            # feasible deployment plan", so users would go relax the SLO or add
            # memory, while the real cause was a structural gap in the input.
            message += (
                "; the candidate space is empty: no combination of GPU pools x backends x precisions "
                "x TP x PP can be enumerated; "
                "check whether the model and backends have intersecting supported_precisions, "
                "and whether the backends' tp_values/pp_values are compatible with the "
                "model's num_kv_heads/num_layers"
            )
        if workload.rps_span_unknown:
            # When the observation span is under 1 second (including all
            # records sharing the same timestamp), the rate is an assumed
            # "record count / 1 second": 50 same-timestamp requests would be
            # read as 50 req/s, making almost every combination "TTFT over SLO"
            # and unsolvable. At that point advising "add profiles / change
            # pool / add cards" builds on a wrong premise; what is really needed
            # is a traffic file with a sufficient span. The report path already
            # declares this assumption (see plan_reporter), but when there is no
            # solution there is no report to read, so it must go into this error.
            message += (
                "; note that this traffic's observation span is under 1 second (including "
                "all records sharing the same timestamp); "
                f"the request rate can only be assumed as \"record count / 1 second\" = {workload.avg_rps:.0f} req/s, "
                "not a measured value: capacity demand and SLO conclusions may both be "
                "substantially overestimated; "
                "re-run with traffic of a sufficient span before deciding whether to add cards, "
                "add profiles, or relax the SLO"
            )
        if profile_lookup is not None and profile_lookup.default_hits:
            # When conclusions rest on conservative default profiles, add
            # calibration data before discussing pool/card changes: default
            # profile throughput is only a fraction of measured values, and
            # scaling on it systematically buys too many GPUs.
            message += (
                f"; among them {profile_lookup.default_hits} combinations have no available calibrated "
                "profile (runtime_profiles did not match the gpu_type/backend/precision/tp "
                "combination), "
                "estimates fell back to conservative defaults; add profiles first before deciding "
                "whether to change pools or add cards"
            )
        raise RuntimeError(message)

    # When profile coverage is insufficient, nearly every candidate combination
    # is downgraded once; emitting a WARNING for each would flood the first-run
    # log with a dozen lines of the same thing; aggregate into one summary and
    # keep details at DEBUG (visible with --verbose).
    degradation = profile_lookup.degradation_warning()
    if degradation:
        logger.warning("%s", degradation)

    recommended = ranked[0]
    alternatives = ranked[1:4]  # top 2-3 alternatives

    # P/D disaggregation advisory: when the workload is single-phase dominated
    # and the cluster has >= 2 pools, produce a two-pool assignment advisory.
    # The advisory does not change the recommended plan itself; it only goes
    # into the report and plan artifacts (KV transfer overhead is not modeled,
    # so it cannot be an executable plan - see disaggregation.caveat).
    advisory = assess_disaggregation(workload, cluster)

    # Multi-pool placement advisory: when the recommended pool is full and other
    # pools of the same GPU type exist, suggest overflow replica placement.
    # Also an advisory: it does not change the recommended plan, only goes into
    # the report and plan artifacts.
    placement = assess_multi_pool_placement(
        workload, cluster, recommended, slo.constraints.minimum_capacity_headroom
    )

    result = PlanResult(
        recommended=recommended,
        alternatives=alternatives,
        workload_summary=workload.model_dump(),
        disaggregation_advisory=(
            advisory.model_dump() if advisory is not None else None
        ),
        multi_pool_placement=placement,
        memory_details={
            "model_weight_per_gpu_gb": memory_estimator.model_weight_memory(
                precision=recommended.precision,
                tp=recommended.tensor_parallel,
                pp=recommended.pipeline_parallel,
            ),
            "kv_cache_per_token_bytes": memory_estimator.kv_cache_per_token(
                kv_dtype=recommended.kv_cache_dtype,
                tp=recommended.tensor_parallel,
                pp=recommended.pipeline_parallel,
                precision=recommended.precision,
            ),
            # The report must be able to compare "the memory in the model name"
            # with "the memory actually used for estimation": when they differ,
            # the peak memory and headroom above correspond to a different card
            # (see the warning in plan_reporter).
            "gpu_memory_gb": next(
                pool.memory_gb
                for pool in cluster.gpu_pools
                if pool.id == recommended.gpu_pool
            ),
        },
    )
    return result


def _write_plan_artifacts(
    *,
    output_dir: str | None,
    result,
    recommended,
    alternatives,
    workload,
    slo,
    model,
    backends,
    cluster,
) -> None:
    if output_dir is None:
        # dry-run does not write artifacts, so output_dir may be omitted; but
        # once artifacts must be written a target directory is required,
        # otherwise mkdir raises TypeError (None is not a path).
        raise ValueError(
            "output_dir is required in non-dry-run mode (nowhere to write artifacts)"
        )
    output = _prepare_output_dir(output_dir)

    # deployment_plan.yaml (with an SLO snapshot for reconcile to source from)
    plan_data = recommended.model_dump()
    # When advisories are absent, never persist None as null fields (artifact noise).
    plan_data.pop("disaggregation_advisory", None)
    plan_data.pop("multi_pool_placement", None)
    plan_data["slo_snapshot"] = slo.model_dump()
    # An undeclared minimum_replicas (None) means "historical floor of 1" and
    # is not disclosed as an assumed constraint (models/slo.py filters it);
    # persisting it as a null snapshot key would be artifact noise with the
    # same ambiguity the disclosure exists to avoid, so drop it when unset.
    if slo.constraints.minimum_replicas is None:
        plan_data["slo_snapshot"]["constraints"].pop("minimum_replicas", None)
    # The snapshot must carry "which constraints are actually built-in
    # defaults": SloConstraints' defaults make unwritten thresholds identical in
    # the snapshot to explicitly written defaults, so downstream reconcile can
    # only describe 45ms as "from the plan snapshot". Upstream plan already
    # warned "slo.yaml does not declare P95 ITL", but the information was lost
    # at the handoff, and reconcile treated it as a user-declared target when
    # judging violations. When everything is declared, omit this key and the
    # artifact matches the old version.
    assumed = assumed_constraint_fields(slo)
    if assumed:
        plan_data["slo_assumed_constraints"] = assumed
    if result.disaggregation_advisory is not None:
        plan_data["disaggregation_advisory"] = result.disaggregation_advisory
    if result.multi_pool_placement is not None:
        plan_data["multi_pool_placement"] = result.multi_pool_placement
    plan_text = yaml.dump(plan_data, default_flow_style=False, allow_unicode=True)
    _atomic_write_text(output / "deployment_plan.yaml", plan_text)

    # Bind the scenario to the exact plan bytes. A later apply may change the
    # plan, so consumers can detect that the original estimate is stale.
    scenarios = result.memory_details["memory_scenarios"]
    try:
        plan_bytes = (output / "deployment_plan.yaml").read_bytes()
        if plan_bytes.decode("utf-8").replace("\r\n", "\n") != plan_text:
            raise ValueError("deployment plan changed while writing memory scenarios")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Cannot read written deployment plan: {exc}") from exc
    scenarios["plan_revision_sha256"] = sha256(plan_bytes).hexdigest()
    _atomic_write_text(
        output / "memory_scenarios.json",
        json.dumps(scenarios, indent=2, ensure_ascii=False) + "\n",
    )

    # alternatives.json
    # When advisory fields are absent, never persist null (artifact noise).
    alt_data = []
    for a in alternatives:
        d = a.model_dump()
        d.pop("disaggregation_advisory", None)
        d.pop("multi_pool_placement", None)
        alt_data.append(d)
    _atomic_write_text(
        output / "alternatives.json",
        json.dumps(alt_data, indent=2, ensure_ascii=False),
    )

    # decision_report.md
    report = generate_plan_report(result, workload, slo, model, backends, cluster)
    _atomic_write_text(output / "decision_report.md", report)
