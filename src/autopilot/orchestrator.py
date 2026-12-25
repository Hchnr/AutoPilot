"""Workflow orchestrator - chains the full plan and reconcile flows."""

import json
import logging
import os
from pathlib import Path

import yaml

from autopilot.analyzer.workload import analyze_workload
from autopilot.estimator.memory import MemoryEstimator
from autopilot.estimator.profile_lookup import ProfileLookup
from autopilot.loader import (
    load_backends,
    load_cluster,
    load_deployment_plan,
    load_model_spec,
    load_profiles,
    load_slo,
    load_telemetry,
    load_traffic,
)
from autopilot.models import PlanResult, ReconcileResult
from autopilot.models.slo import (
    DEFAULT_P95_ITL_MS,
    DEFAULT_P95_TTFT_MS,
    SloConstraints,
    assumed_constraint_fields,
)
from autopilot.planner.candidate_generator import generate_candidates
from autopilot.planner.diagnostics import CandidateDiagnostics
from autopilot.planner.disaggregation import assess_disaggregation
from autopilot.planner.placement import assess_multi_pool_placement
from autopilot.planner.scorer import score_and_rank
from autopilot.reconciler.analyzer import analyze_telemetry
from autopilot.reconciler.decision_engine import (
    FORECAST_DAMPING_FACTOR,
    SCALE_DOWN_DAMPING_FACTOR,
    decide_actions,
    dedupe_same_window,
    is_error_rate_elevated,
    resolve_damping_factor,
    resolve_forecast_horizon_windows,
    resolve_forecast_period_windows,
    resolve_headroom_threshold,
)
from autopilot.reconciler.safeguards import SafeguardEngine
from autopilot.reconciler.state import (
    WINDOW_SECONDS,
    load_state,
    save_last_action_window,
    window_index,
)
from autopilot.reporter.metrics_exporter import generate_metrics
from autopilot.reporter.plan_reporter import generate_plan_report
from autopilot.reporter.reconcile_reporter import generate_reconcile_report

logger = logging.getLogger(__name__)


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write text: write a temp file first, then replace, avoiding a half-written file.

    On write failure (e.g. read-only directory, full disk) it converts to
    ``ValueError`` so the CLI can surface a clear error instead of a bare
    ``OSError``/``PermissionError`` traceback.

    The temp file name includes the process id: if multiple reconcile/plan
    processes write to the same directory, a shared fixed ``.tmp`` path lets
    the first finished ``replace`` move the other process's temp file, which
    then fails with ENOENT; a unique name removes this race at the root.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            # Cleanup can also raise NotADirectoryError when the parent path is
            # not a directory; cleanup failure must not mask the original write
            # OSError, otherwise the ValueError contract breaks.
            pass
        raise ValueError(f"Failed to write file: {path}: {e}") from e


def _prepare_output_dir(output_dir: str | Path) -> Path:
    """Prepare the output directory and return the Path.

    - output points to an existing file -> mkdir would raise FileExistsError
      and crash with a traceback; here we fail early with a clear ValueError
      (which the CLI converts to a friendly error).
    - Directory not writable (read-only mount / insufficient permissions) ->
      mkdir/write raises OSError, also converted to ValueError to avoid leaking
      a PermissionError traceback.
    """
    output = Path(output_dir)
    if output.exists() and not output.is_dir():
        raise ValueError(f"Output path already exists and is not a directory: {output}")
    try:
        output.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise ValueError(f"Cannot create output directory: {output}: {e}") from e
    return output


def plan_workflow(
    model_path: str,
    cluster_path: str,
    backends_path: str,
    traffic_path: str,
    profiles_path: str,
    slo_path: str,
    output_dir: str | None = None,
    write_output: bool = True,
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
    workload = analyze_workload(traffic)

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

    # 7. Output
    if not write_output:
        logger.info("dry-run: skipping artifact write, returning computed result only")
        return result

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
    _atomic_write_text(
        output / "deployment_plan.yaml",
        yaml.dump(plan_data, default_flow_style=False, allow_unicode=True),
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

    return result


def reconcile_workflow(
    plan_path: str,
    telemetry_path: str,
    output_dir: str,
    slo_path: str | None = None,
    window_seconds: int = WINDOW_SECONDS,
    cooldown_windows: int = 3,
    cost_mode: str = "balanced",
    headroom_threshold: float | None = None,
    forecast_period_windows: int | None = None,
    forecast_horizon_windows: int | None = None,
    scale_down_damping_factor: float | None = None,
    forecast_damping_factor: float | None = None,
) -> ReconcileResult:
    """Run the full reconcile workflow.

    Args:
        slo_path: explicitly specify the SLO file; by default, try reading the
            SLO snapshot from the plan first, then fall back to built-in
            conservative defaults.
        window_seconds: observation window width (seconds) used by the
            telemetry timestamps (default 300s; pass the matching width when
            the telemetry is emitted on a shorter cadence).
        cooldown_windows: number of windows after an action during which further
            actions are suppressed (default 3).
        cost_mode: policy cost profile (``balanced`` or ``cost_saver``).
        headroom_threshold: optional explicit GPU-utilization threshold
            (0.65-0.85) overriding the profile's default for headroom scaling.
        forecast_period_windows: opt-in seasonal feed-forward period in
            windows (>= 2); omitted/None disables forecast sizing.
        forecast_horizon_windows: optional forecast lookahead in windows
            (>= 1); point this at ceil(cold_start / window_seconds), omitted
            keeps the one-window lookahead.
        scale_down_damping_factor: fraction in [0, 1] limiting scale-down
            steps to max(1, ceil(gap * factor)); 1 disables damping, 0 caps
            each scale-down at one replica (default 0.5).
        forecast_damping_factor: fraction in [0, 1] limiting forecast
            scale-up steps the same way (default 0.5); safety-driven reactive
            scale-ups are never damped.
    """
    if window_seconds <= 0:
        raise ValueError(f"window_seconds must be positive, got {window_seconds}")
    if cooldown_windows < 0:
        raise ValueError(
            f"cooldown_windows must be non-negative, got {cooldown_windows}"
        )
    # Fail fast on invalid cost controls before reading plan/telemetry/state files.
    resolve_headroom_threshold(cost_mode, headroom_threshold)
    forecast_period_windows = resolve_forecast_period_windows(forecast_period_windows)
    forecast_horizon_windows = resolve_forecast_horizon_windows(
        forecast_horizon_windows
    )
    resolved_scale_down_damping = resolve_damping_factor(
        scale_down_damping_factor,
        name="scale_down_damping_factor",
        default=SCALE_DOWN_DAMPING_FACTOR,
    )
    resolved_forecast_damping = resolve_damping_factor(
        forecast_damping_factor,
        name="forecast_damping_factor",
        default=FORECAST_DAMPING_FACTOR,
    )
    # 1. Load inputs
    current_plan = load_deployment_plan(plan_path)
    telemetry = load_telemetry(telemetry_path)
    telemetry, duplicate_windows = dedupe_same_window(telemetry, window_seconds)

    # SLO thresholds: explicit file > plan snapshot > built-in defaults,
    # merged **field by field**. An earlier implementation replaced wholesale
    # whenever --slo was given: a file writing only ``p95_ttft_ms`` would
    # silently revert the other thresholds to built-in defaults (e.g. ITL
    # 45ms), even though the plan snapshot carried 35ms. So the same telemetry
    # could, due to a partial override that only changed TTFT, judge a real ITL
    # violation as "acceptable", with artifacts writing only "source: explicit
    # --slo file", leaving no way to see that ITL was an assumed value.
    snapshot = _load_plan_slo_snapshot(plan_path)
    # Which thresholds in the snapshot were "not written in slo.yaml, took the
    # built-in default": they were merely carried over verbatim by the
    # snapshot, not user-declared targets. Old plan artifacts lack this key ->
    # empty set, falling back to the old interpretation of "snapshot is
    # declaration". When the snapshot is missing/corrupted, the fallback is the
    # built-in default and there are no "defaults carried over from the
    # snapshot"; attributing the leftover slo_assumed_constraints to the
    # snapshot would then emit a false "inherited from plan snapshot" provenance.
    assumed_in_snapshot = (
        _load_plan_assumed_constraints(plan_path) if snapshot is not None else set()
    )
    inherited_from = "snapshot" if snapshot is not None else "default"
    constraints: SloConstraints | None = snapshot.constraints if snapshot else None
    slo_source = "default"
    threshold_sources: dict[str, str] = {}
    if slo_path:
        explicit = load_slo(slo_path).constraints
        overrides = {
            name: getattr(explicit, name) for name in explicit.model_fields_set
        }
        base = constraints if constraints is not None else SloConstraints()
        constraints = base.model_copy(update=overrides)
        slo_source = "explicit"
        threshold_sources = {
            name: (
                "explicit"
                if name in overrides
                else ("snapshot_assumed" if name in assumed_in_snapshot else inherited_from)
            )
            for name in type(constraints).model_fields
        }
    elif constraints is not None:
        slo_source = "snapshot"
        threshold_sources = {
            name: ("snapshot_assumed" if name in assumed_in_snapshot else "snapshot")
            for name in type(constraints).model_fields
        }
    # With neither --slo nor a snapshot, constraints stay None: no
    # user-declared SLO exists, and defaults such as
    # minimum_capacity_headroom / maximum_gpu_count must not be introduced out
    # of thin air into the decision (it would turn "no GPU budget" into "a
    # budget of 16 GPUs").

    # 2. Analyze telemetry
    analysis = analyze_telemetry(telemetry, window_seconds)
    analysis["control_cadence"] = {
        "window_seconds": window_seconds,
        "cooldown_windows": cooldown_windows,
        "cost_mode": cost_mode,
        "headroom_threshold": headroom_threshold,
        "forecast_period_windows": forecast_period_windows,
        "forecast_horizon_windows": forecast_horizon_windows,
        "scale_down_damping_factor": resolved_scale_down_damping,
        "forecast_damping_factor": resolved_forecast_damping,
    }
    # Record the threshold source: with neither an explicit --slo nor a plan
    # snapshot, the built-in defaults (800/45ms) are used silently. If the real
    # deployment SLO is looser (e.g. 2000ms), normal windows would be misjudged
    # as violations with wrong scaling advice. The output layer therefore
    # explicitly declares "thresholds from built-in defaults" for human review.
    analysis["slo_source"] = slo_source
    # The actually effective thresholds must be written into the artifact
    # together with their source: decision_log.md contains judgments like
    # "TTFT SLO violated for 3 consecutive windows", but without the thresholds
    # there is no way to review them - the same telemetry yields opposite
    # conclusions under a snapshot of 800ms versus an explicit --slo of 2000ms.
    analysis["slo_thresholds"] = {
        "p95_ttft_ms": constraints.p95_ttft_ms
        if constraints
        else DEFAULT_P95_TTFT_MS,
        "p95_itl_ms": constraints.p95_itl_ms if constraints else DEFAULT_P95_ITL_MS,
    }
    # Per-field sources: an explicit --slo only overrides the fields it writes;
    # the rest inherit the snapshot/built-in defaults. Writing only the overall
    # source "explicit --slo file" disguises inherited assumed values as
    # user-declared ones, leaving operators unable to judge whether a given
    # threshold should actually be followed.
    if threshold_sources:
        analysis["slo_threshold_sources"] = threshold_sources
    # Disclose duplicate rows in the same window honestly when merged: the
    # observations counted in "consecutive windows" become fewer, and operators
    # need the actual number of evidence windows, not the raw row count.
    if duplicate_windows:
        analysis["duplicate_windows_merged"] = duplicate_windows

    # 3. Cross-cycle state: backfill the last action window to implement cooldown
    output = _prepare_output_dir(output_dir)

    state = load_state(output, window_seconds)
    last_action_window = state.last_action_window
    current_window = (
        window_index(telemetry[-1].timestamp, window_seconds) if telemetry else 0
    )
    # When the state file exists but its window cannot be read (truncated /
    # non-UTF-8 / field type changed): what is lost is the anti-oscillation
    # history, this cycle's cooldown is inactive, and the last scaling may be
    # immediately repeated. Same interpretation as future_window - a WARNING in
    # the log alone would make the artifact look like "no action was ever taken".
    if state.ignored_reason is not None:
        logger.warning(
            "Cross-cycle state file unusable (%s); treating this run as having no history", state.ignored_reason
        )
        analysis["state_ignored_reason"] = state.ignored_reason
        analysis["current_window"] = current_window
    # The state file may be edited externally (the load side already tolerates
    # corruption): a window number cannot exceed the current window (window
    # indices increase monotonically over time). A "future window" indicates
    # the state has been tampered with/corrupted; accepting it as-is makes
    # (current - last) always negative, so cooldown never ends, and the
    # "retry in a later cycle" hint becomes a false promise. Treat it as no
    # history with a warning, consistent with the docstring's graceful
    # degradation promise.
    if (
        telemetry
        and last_action_window is not None
        and last_action_window > current_window
    ):
        logger.warning(
            "State file's last_action_window=%d is greater than the current window=%d; treating as corrupted data and ignoring",
            last_action_window,
            current_window,
        )
        # Ignoring history gives up anti-oscillation protection: this run may
        # repeat the last action. A single WARNING in the log (hidden by
        # default) would make the artifact look like "no action was ever
        # taken"; the discard reason and both window numbers must go into the
        # artifact so operators can judge whether execution is truly safe.
        analysis["state_ignored_reason"] = "future_window"
        analysis["state_last_action_window"] = last_action_window
        analysis["current_window"] = current_window
        last_action_window = None
    safeguard = SafeguardEngine(
        cooldown_windows=cooldown_windows,
        last_action_window=last_action_window,
        current_window=current_window,
    )

    # 4. Decide
    actions = decide_actions(
        plan=current_plan,
        telemetry=telemetry,
        analysis=analysis,
        constraints=constraints,
        safeguard=safeguard,
        window_seconds=window_seconds,
        cost_mode=cost_mode,
        headroom_threshold=headroom_threshold,
        forecast_period_windows=forecast_period_windows,
        forecast_horizon_windows=forecast_horizon_windows,
        scale_down_damping_factor=resolved_scale_down_damping,
        forecast_damping_factor=resolved_forecast_damping,
    )
    # A trigger signal was present but suppressed by cooldown: this differs
    # from "all is well" and must be distinguished in the output, otherwise a
    # second reconcile of the same SLO-violating telemetry would be misreported
    # as a healthy deployment.
    if not actions and safeguard.blocked_by_cooldown:
        analysis["cooldown_blocked"] = True
        # Also write the suppressed recommended action into the summary for
        # report disclosure: saying only "a signal was suppressed" without what
        # was suppressed (scale-out or reduce concurrency, and by how much)
        # leaves operators unable to judge whether to apply the same change
        # manually ahead of time.
        blocked = safeguard.blocked_action
        if blocked is not None:
            analysis["cooldown_blocked_action"] = {
                "action": blocked.action,
                "field": blocked.field,
                "from_value": blocked.from_value,
                "to_value": blocked.to_value,
                # The trigger reason must be kept together: the suppressed
                # action is the only record of "why this should change"; with
                # only the field name and numbers, the artifact retains just "a
                # signal triggered a change" - which could be OOM, KV
                # criticality, a TTFT/ITL violation, or just a scale-down. OOM
                # is exactly the signal without pending_* disclosure (once
                # suppressed, the summary keeps only one line "OOM events: N"),
                # leaving readers unable to judge whether to apply the same
                # change manually right away.
                "reason": blocked.reason,
                "origin": analysis.get("cooldown_blocked_origin", ""),
            }
    # Elevated error rate (even if latency/SLO look fine): healthy latency does
    # not mean a healthy service; reporting "within acceptable range" while 37%
    # of requests fail misleads operators. No config action is produced
    # automatically, only a flag so the output layer honestly prompts for manual
    # investigation (high error rates usually stem from application-layer or
    # upstream failures).
    # Note: the flag is independent of whether actions are produced - a
    # "reduce concurrency" suggestion in the same cycle does not fix request
    # failures; an earlier ``not actions`` precondition made the error-rate
    # signal vanish entirely whenever an action was produced.
    if is_error_rate_elevated(analysis):
        analysis["error_rate_elevated"] = True
    logger.info(
        "Reconcile complete: windows=%d, last action window=%s, current window=%d, actions=%d",
        len(telemetry),
        last_action_window,
        current_window,
        len(actions),
    )

    result = ReconcileResult(
        actions=actions,
        analysis_summary=analysis,
        current_plan=current_plan.model_dump(),
    )

    # 5. Output
    actions_data = [a.model_dump() for a in actions]
    _atomic_write_text(
        output / "actions.json",
        json.dumps(actions_data, indent=2, ensure_ascii=False),
    )

    report = generate_reconcile_report(result)
    _atomic_write_text(output / "decision_log.md", report)

    # Prometheus text-format metrics: translate this cycle's analysis summary
    # and actions for the monitoring stack to scrape (file_sd / textfile
    # collector), so each reconcile does not require a human to read Markdown.
    _atomic_write_text(
        output / "metrics.txt",
        generate_metrics(actions, analysis, current_plan.model_dump()),
    )

    # If actions were produced, record the window index for the next cycle's cooldown
    if actions and telemetry:
        save_last_action_window(
            output, current_window, telemetry[-1].timestamp, window_seconds
        )

    return result


def _load_plan_slo_snapshot(plan_path: str):
    """Read slo_snapshot from deployment_plan.yaml (if present)."""
    from autopilot.models import SloConfig

    with open(plan_path, encoding="utf-8-sig") as f:
        data = yaml.safe_load(f) or {}
    snapshot = data.get("slo_snapshot")
    if not snapshot:
        return None
    try:
        return SloConfig(**snapshot)
    except Exception as e:
        logger.warning(
            "Failed to parse slo_snapshot in plan; falling back to built-in default thresholds: %s", e
        )
        return None


def _load_plan_assumed_constraints(plan_path: str) -> set[str]:
    """Read slo_assumed_constraints from deployment_plan.yaml (if present).

    This key records the names of constraint fields that were "not written in
    slo.yaml and actually took the built-in default" during the plan phase. Its
    absence is treated as there being no such fields (old artifacts: every
    threshold in the snapshot is taken as user-declared).
    """
    with open(plan_path, encoding="utf-8-sig") as f:
        data = yaml.safe_load(f) or {}
    assumed = data.get("slo_assumed_constraints")
    if not isinstance(assumed, list):
        return set()
    return {str(name) for name in assumed}
