"""AutoPilot CLI - automated optimization system for LLM GPU inference deployments."""

import hashlib
import json
import logging
import time
from pathlib import Path

import click

from autopilot import __version__
from autopilot.formatting import format_number, format_percent
from autopilot.loader import load_cluster, load_model_spec, load_slo
from autopilot.models.slo import DEFAULT_P95_ITL_MS, DEFAULT_P95_TTFT_MS
from autopilot.orchestrator import plan_workflow, reconcile_workflow
from autopilot.reconciler import executor as _executor
from autopilot.reporter.console import (  # noqa: F401
    _ASSERTED_THRESHOLD_ORIGINS,
    _CONFIDENCE_NOTES,
    _SLO_SOURCE_TEXT,
    _STATE_IGNORED_TEXT,
    _THRESHOLD_ASSUMED_TEXT,
    _THRESHOLD_LABELS,
    _THRESHOLD_ORIGIN_TEXT,
    _confidence_note,
    _echo_unresolved_signals,
    _has_unresolved_non_error_signal,
    _inherited_threshold_note,
)
from autopilot.reporter.plan_report_helpers import (
    context_window_warning,
    pipeline_estimate_warning,
    profile_calibration_note,
)
from autopilot.reporter.plan_reporter import (
    assumed_constraints,
    scale_out_allowance,
)
from autopilot.telemetry.prometheus import (
    PrometheusError,
    collect,
    load_config,
)
from autopilot.workflows.common import _atomic_write_text


@click.group()
@click.version_option(version=__version__, prog_name="autopilot")
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Increase log verbosity (-v: INFO, -vv: DEBUG)",
)
def main(verbose: int):
    """AutoPilot: automated optimization system for LLM GPU inference deployments."""
    level = logging.WARNING
    if verbose == 1:
        level = logging.INFO
    elif verbose >= 2:
        level = logging.DEBUG
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


@main.command("collect-llmd-routing")
@click.option("--inventory", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", type=click.Path(dir_okay=False), help="Write JSONL snapshots to a file")
def collect_llmd_routing_command(inventory, output):
    """Collect read-only vLLM endpoint gauges from an explicit llm-d inventory."""
    from autopilot.analysis.llmd import collect_llmd, load_inventory

    try:
        if output and Path(output).resolve() == Path(inventory).resolve():
            raise ValueError("output must differ from the inventory")
        records = collect_llmd(load_inventory(inventory))
        text = "".join(record.model_dump_json() + "\n" for record in records)
        if output:
            Path(output).write_text(text, encoding="utf-8")
        else:
            click.echo(text, nl=False)
    except (OSError, UnicodeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@main.command("analyze-routing")
@click.option("--snapshot", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--as-of", default=None, help="ISO 8601 evaluation time with timezone (default: now UTC)")
@click.option("--max-age-seconds", type=float, default=300.0, show_default=True)
@click.option("--imbalance-ratio", type=float, default=0.5, show_default=True)
@click.option("--minimum-load", type=click.IntRange(min=1), default=10, show_default=True)
@click.option("--output", type=click.Path(dir_okay=False), help="Write JSON to a file")
def analyze_routing_command(snapshot, as_of, max_age_seconds, imbalance_ratio, minimum_load, output):
    """Analyze endpoint snapshots and report routing observations as JSON."""
    from datetime import UTC, datetime

    from autopilot.analysis.routing import analyze_routing, load_snapshots

    try:
        if output and Path(output).resolve() == Path(snapshot).resolve():
            raise ValueError("output must be different from the input snapshot")
        instant = datetime.fromisoformat(as_of.replace("Z", "+00:00")) if as_of else datetime.now(UTC)
        result = analyze_routing(
            load_snapshots(snapshot), as_of=instant,
            max_age_seconds=max_age_seconds, imbalance_ratio=imbalance_ratio,
            minimum_load=minimum_load,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if output:
        try:
            Path(output).write_text(text, encoding="utf-8")
        except OSError as exc:
            raise click.ClickException(str(exc)) from exc
    else:
        click.echo(text, nl=False)


@main.command("profile-validate")
@click.option("--profiles", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--cases",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="JSONL manifest of plan and verification-metrics paths.",
)
def profile_validate(profiles, cases):
    """Compare saved plan estimates against recorded verification results."""
    import json

    from autopilot.estimator.validation import validation_report
    from autopilot.loader import load_profiles

    try:
        report = validation_report(load_profiles(profiles), cases)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(report, indent=2, ensure_ascii=False))
@main.command("moe-memory-what-if")
@click.option("--scenario", required=True, type=click.Path(exists=True, dir_okay=False))
def moe_memory_what_if(scenario):
    """Review declared MoE placement and per-device memory evidence."""
    from autopilot.loader import load_yaml
    from autopilot.planner.moe_memory import MoEScenario, evaluate_moe_memory

    try:
        report = evaluate_moe_memory(MoEScenario.model_validate(load_yaml(scenario)))
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


@main.command("pd-what-if")
@click.option("--scenario", required=True, type=click.Path(exists=True, dir_okay=False))
def pd_what_if(scenario):
    """Estimate disaggregated serving capacity, mean latency and cost."""
    import json

    from autopilot.loader import load_yaml
    from autopilot.planner.pd_what_if import PDScenario, estimate_pd_scenario

    try:
        report = estimate_pd_scenario(PDScenario.model_validate(load_yaml(scenario)))
        click.echo(json.dumps(report, indent=2, allow_nan=False))
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


@main.command("profile-candidate")
@click.option("--plan", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--metrics", required=True, type=click.Path(exists=True, dir_okay=False))
def profile_candidate(plan, metrics):
    """Extract review-only profile evidence and missing calibration fields."""
    from autopilot.estimator.profile_candidate import candidate_report

    try:
        report = candidate_report(plan, metrics)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


@main.command("profile-coverage")
@click.option("--profiles", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--max-age-days",
    type=click.IntRange(min=1),
    default=90,
    show_default=True,
    help="Age after which measured profile data is reported as stale.",
)
def profile_coverage(profiles, max_age_days):
    """Report the declared measurement coverage in a profile file as JSON."""
    import json
    from datetime import UTC, datetime

    from autopilot.estimator.coverage import profile_coverage_report
    from autopilot.loader import load_profiles

    try:
        config = load_profiles(profiles)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    report = profile_coverage_report(config, datetime.now(UTC), max_age_days)
    click.echo(json.dumps(report, indent=2, ensure_ascii=False))


@main.command()
@click.option(
    "--model", required=True, type=click.Path(exists=True), help="Model spec YAML"
)
@click.option(
    "--cluster", required=True, type=click.Path(exists=True), help="Cluster config YAML"
)
@click.option(
    "--backends", required=True, type=click.Path(exists=True), help="Inference backend config YAML"
)
@click.option(
    "--traffic", required=True, type=click.Path(exists=True), help="Traffic data JSONL"
)
@click.option(
    "--profiles", required=True, type=click.Path(exists=True), help="Runtime profiles YAML"
)
@click.option(
    "--slo", required=True, type=click.Path(exists=True), help="SLO constraints YAML"
)
@click.option(
    "--output",
    required=False,
    default=None,
    type=click.Path(),
    help="Output directory (can be omitted with --dry-run, since no files are written)",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Compute and print the recommended plan only, without writing any output files",
)
@click.option(
    "--memory-scenario-max-seqs",
    type=click.IntRange(min=1),
    default=None,
    help="Concurrent full-context sequences to model (at most the recommended max_num_seqs).",
)
def plan(model, cluster, backends, traffic, profiles, slo, output, dry_run, memory_scenario_max_seqs):
    """Generate the optimal inference deployment plan."""
    # dry-run writes nothing to disk yet still requires --output: to merely peek
    # at the recommendation you would have to invent an output directory,
    # contradicting the "writes no files" claim and suggesting the path will be
    # created.
    if not dry_run and output is None:
        raise click.UsageError(
            "Missing --output: plan writes deployment_plan.yaml and other artifacts "
            "into that directory; use --dry-run to just view the recommended plan"
        )
    try:
        result = plan_workflow(
            model_path=model,
            cluster_path=cluster,
            backends_path=backends,
            traffic_path=traffic,
            profiles_path=profiles,
            slo_path=slo,
            output_dir=output,
            write_output=not dry_run,
            memory_scenario_max_seqs=memory_scenario_max_seqs,
        )
    except (RuntimeError, ValueError) as e:
        # Clear error for infeasible/invalid input instead of a traceback
        raise click.ClickException(str(e)) from e
    rec = result.recommended
    click.echo(
        f"Recommended plan: {rec.gpu_pool}/{rec.backend} TP={rec.tensor_parallel} "
        f"PP={rec.pipeline_parallel} precision={rec.precision} "
        f"replicas={rec.replicas} (score={rec.score:.3f})"
    )
    # Confidence previously lived only in decision_report.md: the terminal
    # summary showed just the score, making an exact match (1.0) look as
    # authoritative as a conservative default (0.3), while the latter means
    # latency/capacity estimates may be off by multiples.
    click.echo(f"Recommended plan confidence: {rec.confidence:.2f} ({_confidence_note(rec.confidence)})")
    if rec.profile_provenance is not None:
        click.echo(profile_calibration_note(rec.profile_provenance, rec.pipeline_parallel))
    if rec.pipeline_parallel > 1:
        click.echo(f"⚠️ {pipeline_estimate_warning(rec.pipeline_parallel)}")
    memory_scenarios = result.memory_details["memory_scenarios"]
    stress = memory_scenarios["max_context"]
    click.echo(
        f"Full-context memory estimate: {stress['estimated_memory_gib']:.2f} GiB per GPU "
        f"for {stress['concurrent_sequences']} sequences at "
        f"{stress['context_tokens_per_sequence']} tokens; "
        f"within estimated fit limit: {'yes' if stress['estimated_fits'] else 'no'}. "
        "This is a modeled scenario, not a measured peak."
    )
    # Constraints not declared in slo.yaml fall back to built-in defaults and
    # directly participate in candidate filtering: without a note, the terminal
    # summary and report both read like "the plan satisfies your declared SLO",
    # while the real SLO may be off by an order of magnitude.
    slo_config = load_slo(slo)
    assumed = assumed_constraints(slo_config)
    if assumed:
        click.echo(
            "⚠️ slo.yaml does not declare " + ", ".join(assumed)
            + ": candidates were filtered against these built-in defaults; "
            "if they differ from your real SLO, complete the file and re-run"
        )
    # When the observation span is under 1 second (including all records sharing
    # one timestamp), the rate is the assumed "record count / 1 second": 60
    # same-timestamp requests read as 60 req/s, inflating the derived replica count
    # and capacity. This assumption previously lived only in decision_report.md,
    # yet the terminal summary is what people actually read — looking only at
    # score and confidence, one assumes the recommendation is based on measured
    # throughput.
    workload = result.workload_summary
    if workload.get("rps_span_unknown"):
        click.echo(
            "⚠️ This traffic's observation span is under 1 second (including all records sharing one timestamp): the request rate can only be "
            f"assumed as 'record count / 1 second' at mean {workload.get('avg_rps', 0):.0f} / peak "
            f"{workload.get('peak_rps', 0):.0f} req/s, not a measured value; the recommended replica count and capacity "
            "may therefore be overstated; re-check with traffic spanning enough time before purchasing"
        )
    model_spec = load_model_spec(model)
    context_warning = context_window_warning(
        workload.get("over_context_window_requests"),
        workload.get("total_requests", 0),
        workload.get("context_window_tokens"),
    )
    if context_warning:
        click.echo(f"⚠️ {context_warning}")
    sizing_context = rec.kv_sizing_context_tokens
    if sizing_context is not None and sizing_context < model_spec.max_model_len:
        kv_ratio = model_spec.max_model_len / sizing_context
        click.echo(
            f"⚠️ Memory headroom {format_percent(rec.estimated_memory_headroom)} is not a worst-case upper bound: it is sized on "
            f"{sizing_context} tokens/sequence, while the model accepts {model_spec.max_model_len} "
            f"tokens; a request near the window holds ~{format_number(kv_ratio, reference=1.0)}x the assumed per-sequence "
            "KV, and a few concurrent "
            "long-context requests can exhaust the headroom and OOM; when the long-context share is non-trivial, re-size the KV pool accordingly or "
            "limit the served context length"
        )

    # When hourly_cost_per_gpu in cluster.yaml is 0 (on-prem, no quote yet), the
    # cost column, "monthly cost $0" and the minimize_hourly_cost objective all
    # degrade to a constant: all candidates share the same cost score, and the
    # ranking is actually decided by latency / throughput / quality — "cheapest"
    # becomes meaningless. In practice, setting both scenario_1 pools' prices
    # to 0 flipped the recommendation from TP=4 PP=1 (score=0.840) to PP=2
    # (0.895) — a pipeline configuration without even a single-stage profile
    # took the top spot, while the terminal and report only said "$0.00 / hour, $0 monthly".
    cluster_spec = load_cluster(cluster)
    prices = {pool.id: pool.hourly_cost_per_gpu for pool in cluster_spec.gpu_pools}
    if prices.get(rec.gpu_pool, 0.0) == 0:
        scope = (
            "all GPU pools in cluster.yaml have hourly_cost_per_gpu = 0"
            if all(price == 0 for price in prices.values())
            else f"the recommended pool {rec.gpu_pool} has hourly_cost_per_gpu = 0"
        )
        click.echo(
            f"⚠️ {scope}: the cost column and 'monthly cost $0' mean 'no price', not 'free' — "
            "the minimize_hourly_cost objective degrades to the same constant on every "
            "candidate, and the ranking is actually decided by latency / "
            "throughput / quality alone, so 'cheapest' does not hold (measured on the "
            "built-in scenarios: with prices at 0 the recommended plan flips to "
            "another configuration); fill in real prices and re-run before using cost as a purchasing basis"
        )

    # When memory_gb and the memory in the gpu_type name disagree, the estimate
    # mixes "two different cards": memory feasibility, the max_num_seqs ceiling
    # and headroom use memory_gb while throughput/latency profiles look up
    # gpu_type. Duplicating a pool and changing one field (renaming gpu_type to
    # L40S-48GB while keeping H800's memory_gb: 80) is the most common mistake:
    # a plan judged "fits" on 80GB gets deployed on a 48GB card and OOMs at
    # startup, with no mention in the terminal or report.
    for pool in cluster_spec.gpu_pools:
        if not pool.memory_gb_conflicts_with_type:
            continue
        click.echo(
            f"⚠️ GPU pool {pool.id}'s memory_gb={pool.memory_gb:g} disagrees with the "
            f"{pool.memory_gb_in_type:g}GB implied by its model name {pool.gpu_type}: memory feasibility, "
            "max_num_seqs and the memory headroom are computed from memory_gb, while throughput / latency profiles look up "
            "gpu_type — when the two are not the same card, the 'fits' verdict and headroom above describe a different card; "
            "confirm memory_gb is this card's real memory and re-run"
        )

    # With chunked prefill disabled, one forward pass must hold the whole prompt:
    # max_num_batched_tokens becomes the per-request context ceiling, not
    # max_model_len. scenario_2 (long-generation scenario) previously surfaced
    # max_num_batched_tokens=6104 / max_model_len=32768 / chunked prefill disabled —
    # vLLM refuses to start on that combination, so the summary ended up telling
    # readers to fix the plan themselves.
    # Candidate generation now guarantees consistency (the budget opens
    # chunked prefill when it cannot fit the model window, see
    # `generate_candidates`), so no "fix the plan yourself" warning is needed
    # here: the plan either starts, or never appears in the recommendation.

    # p99_e2e_ms is declared but never participates in candidate filtering:
    # the derived values for the three built-in scenarios are 8.2s / 64s / 48s,
    # all above the declared 8s / 30s / 15s (scenario_2 by 2x), yet the terminal
    # summary only showed score and confidence, reading like "all three SLOs
    # pass". The report had one ⚠️, but the summary is what people read first —
    # it must name it too, and explain the remedy (cut per-token latency,
    # not add cards).
    p99_output_tokens = float(workload.get("output_tokens_p99") or 0.0)
    e2e_p99_ms = rec.estimated_p95_ttft_ms + rec.estimated_p95_itl_ms * max(
        p99_output_tokens - 1.0, 0.0
    )
    if (
        "p99_e2e_ms" in slo_config.constraints.model_fields_set
        and e2e_p99_ms > slo_config.constraints.p99_e2e_ms
    ):
        # "Add replicas" depends on the allowance: when this plan's
        # replicas × TP × PP already equals the pool capacity or
        # maximum_gpu_count, adding replicas cannot be executed — the
        # "total X GPUs / pool capacity Y GPUs" above contradicts this
        # "add replicas".
        spare, limit_name = scale_out_allowance(rec, slo_config)
        if spare >= rec.tensor_parallel * rec.pipeline_parallel:
            remedy = "to cut it, lower per-token latency (add replicas or move to a faster pool)"
        else:
            # The English wording in the report is "the GPU pool's capacity" / "maximum_gpu_count"
            limit_label = "pool capacity" if limit_name == "the GPU pool's capacity" else limit_name
            remedy = (
                "to cut it, lower per-token latency, but adding a replica requires "
                f"{rec.tensor_parallel * rec.pipeline_parallel} more GPUs and "
                f"{limit_label} has only {spare} left: expand the pool / raise the budget first, "
                "or move to a faster pool today"
            )
        click.echo(
            f"⚠️ Estimated P99 end-to-end {format_number(e2e_p99_ms, reference=slo_config.constraints.p99_e2e_ms)}ms already exceeds the "
            f"p99_e2e_ms={slo_config.constraints.p99_e2e_ms:g}ms declared in slo.yaml (P95 TTFT + P95 ITL × "
            f"(P99 output {format_number(p99_output_tokens)} token − 1)): the recommended plan only filters on P95 TTFT / "
            "P95 ITL, and this budget was not part of the screening; "
            f"{remedy}, or confirm the budget should not bind and raise it"
        )
    if dry_run:
        click.echo("dry-run: no files written")
    else:
        click.echo(f"Output directory: {output}")


@main.command("collect-prometheus")
@click.option(
    "--config", required=True, type=click.Path(exists=True, dir_okay=False),
    help="Prometheus connection and query YAML",
)
@click.option(
    "--output", required=True, type=click.Path(dir_okay=False),
    help="Destination telemetry JSONL",
)
@click.option(
    "--end-time", type=click.IntRange(min=1), default=None,
    help="Unix time at a completed window boundary (default: latest completed window)",
)
def collect_prometheus(config, output, end_time):
    """Collect complete, quality-checked telemetry windows from Prometheus."""
    try:
        cfg = load_config(config)
        now = int(time.time())
        end = end_time if end_time is not None else now - now % cfg.window_seconds
        if end > now:
            raise PrometheusError("end time cannot be in the future")
        records, quality = collect(cfg, end_time=end)
        content = "".join(json.dumps(record.model_dump(), ensure_ascii=False) + "\n" for record in records)
        quality["telemetry_sha256"] = hashlib.sha256(content.encode("utf-8")).hexdigest()
        target = Path(output)
        quality_path = target.with_name(target.name + ".quality.json")
        # Publish quality first, with a content hash. The telemetry is published
        # only after every query and validation succeeds.
        _atomic_write_text(quality_path, json.dumps(quality, indent=2) + "\n")
        _atomic_write_text(target, content)
    except (PrometheusError, ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"Collected {len(records)} complete {cfg.window_seconds}s windows to {target}; "
        f"quality details: {quality_path}"
    )


@main.command()
@click.option(
    "--plan",
    "plan_path",
    required=True,
    type=click.Path(exists=True),
    help="Current deployment plan",
)
@click.option(
    "--telemetry", required=True, type=click.Path(exists=True), help="Production metrics JSONL"
)
@click.option(
    "--slo",
    "slo_path",
    required=False,
    default=None,
    type=click.Path(exists=True),
    help="SLO constraints YAML (read from the plan's slo_snapshot when omitted)",
)
@click.option("--output", required=True, type=click.Path(), help="Output directory")
@click.option(
    "--window-seconds",
    type=click.IntRange(min=1),
    default=300,
    show_default=True,
    help="Observation window width (seconds) matching the telemetry timestamps",
)
@click.option(
    "--cooldown-windows",
    type=click.IntRange(min=0),
    default=3,
    show_default=True,
    help="Number of windows after an action during which further actions are suppressed",
)
@click.option(
    "--cost-mode",
    type=click.Choice(["balanced", "cost_saver"]),
    default="balanced",
    show_default=True,
    help="Cost/latency tuning profile: balanced keeps maximum latency headroom; cost_saver waits for higher sustained GPU utilization before pre-scaling",
)
@click.option(
    "--headroom-threshold",
    type=click.FloatRange(min=0.65, max=0.85),
    default=None,
    help="Explicit averaged-GPU headroom threshold in [0.65, 0.85]; overrides --cost-mode when set",
)
@click.option(
    "--forecast-horizon-windows",
    type=click.IntRange(min=1),
    default=None,
    help="Opt-in forecast lookahead in control windows (>= 1); set to ceil(cold_start / window_seconds), omit for one-window lookahead",
)
@click.option(
    "--forecast-period-windows",
    type=click.IntRange(min=2),
    default=None,
    help="Opt-in seasonal feed-forward sizing period in windows (>= 2); requires at least two complete cycles of telemetry",
)
@click.option(
    "--scale-down-damping-factor",
    type=click.FloatRange(min=0.0, max=1.0),
    default=0.5,
    show_default=True,
    help="Scale-down damping factor in [0, 1]: step is max(1, ceil(gap * factor)); 1 disables damping, 0 caps at one replica",
)
@click.option(
    "--forecast-damping-factor",
    type=click.FloatRange(min=0.0, max=1.0),
    default=0.5,
    show_default=True,
    help="Forecast scale-up damping factor in [0, 1]; safety-driven reactive scale-ups are never damped",
)
def reconcile(
    plan_path,
    telemetry,
    slo_path,
    output,
    window_seconds,
    cooldown_windows,
    cost_mode,
    headroom_threshold,
    forecast_period_windows,
    forecast_horizon_windows,
    scale_down_damping_factor,
    forecast_damping_factor,
):
    """Closed-loop adjustment based on production metrics."""
    try:
        result = reconcile_workflow(
            plan_path=plan_path,
            telemetry_path=telemetry,
            output_dir=output,
            slo_path=slo_path,
            window_seconds=window_seconds,
            cooldown_windows=cooldown_windows,
            cost_mode=cost_mode,
            headroom_threshold=headroom_threshold,
            forecast_period_windows=forecast_period_windows,
            forecast_horizon_windows=forecast_horizon_windows,
            scale_down_damping_factor=scale_down_damping_factor,
            forecast_damping_factor=forecast_damping_factor,
        )
    except (RuntimeError, ValueError) as e:
        # Clear error for invalid input (e.g. missing/out-of-range plan fields)
        # instead of a traceback
        raise click.ClickException(str(e)) from e
    # Warn explicitly when the threshold source is a built-in default: the
    # "violation" verdicts are then based on assumed 800/45ms thresholds; if the
    # deployment's real SLO is looser, the recommendation may be wrong and
    # needs human review before execution.
    # Both threshold sources and effective thresholds must be visible in the
    # terminal: a "SLO violated" verdict in the summary without the thresholds
    # leaves operators unable to tell whether the conclusion was drawn from
    # the snapshot, --slo, or built-in defaults.
    thresholds = result.analysis_summary.get("slo_thresholds") or {}
    if thresholds:
        source_text = _SLO_SOURCE_TEXT.get(
            str(result.analysis_summary.get("slo_source")), "unknown"
        )
        click.echo(
            f"Thresholds: p95 TTFT ≤ {thresholds['p95_ttft_ms']:g}ms / "
            f"p95 ITL ≤ {thresholds['p95_itl_ms']:g}ms (source: {source_text})"
        )
    if result.analysis_summary.get("slo_source") == "default":
        click.echo(
            "⚠️ No --slo file or plan snapshot found: built-in default thresholds are used this cycle "
            f"(TTFT {DEFAULT_P95_TTFT_MS:g}ms / ITL {DEFAULT_P95_ITL_MS:g}ms). "
            "The verdicts below are based on assumed thresholds; verify the actual SLO."
        )
    inherited_note = _inherited_threshold_note(result.analysis_summary)
    if inherited_note:
        note, assumed = inherited_note
        click.echo(f"{'⚠️ ' if assumed else 'Note: '}{note}.")
    # Duplicate records in the same 5-minute window are merged (consecutive-window
    # confirmation counts windows): this must be stated explicitly, otherwise
    # the raw row count and the window count actually considered disagree and
    # operators will overcount the evidence windows.
    merged_windows = result.analysis_summary.get("duplicate_windows_merged", 0)
    if merged_windows:
        click.echo(
            f"⚠️ Merged {merged_windows} telemetry record(s) duplicating a newer record in the same window: "
            "each 5-minute window counts only its latest record toward 'consecutive windows', "
            "so one observation cannot be counted as multiple windows."
        )
    # The state file's last-action window is in the future (clock rollback /
    # telemetry replay): cooldown history was discarded and this cycle may
    # repeat the previous action — state it explicitly instead of leaving only
    # a WARNING in the log.
    if result.analysis_summary.get("state_ignored_reason") == "future_window":
        click.echo(
            "⚠️ The cross-cycle state file's last action window "
            f"({result.analysis_summary.get('state_last_action_window')}) is later than the current observation window "
            f"({result.analysis_summary.get('current_window')}): that history was ignored, "
            "the cooldown does not apply this cycle, and the action may repeat the previous one — check the clock and telemetry order."
        )
    elif result.analysis_summary.get("state_ignored_reason"):
        # The state file exists but yields no window: this is different from
        # "first run, no state file". The cooldown history is lost but the
        # artifacts look normal, so operators will assume there was no previous
        # action.
        reason = str(result.analysis_summary.get("state_ignored_reason"))
        detail = _STATE_IGNORED_TEXT.get(reason, f"unknown reason ({reason})")
        click.echo(
            f"⚠️ The cross-cycle state file reconcile_state.json is unusable ({detail}): "
            "the last action window is unknown, the cooldown does not apply this cycle, and the action may repeat the previous one — "
            "confirm the most recent change before executing, and delete the file to rebuild history."
        )
    summary = result.analysis_summary
    if result.actions:
        for action in result.actions:
            # change_gpu_pool's target pool requires manual selection, so
            # to_value is empty; avoid rendering a bare "-> "
            if action.to_value == "" and action.from_value != "":
                change = f"{action.from_value} -> (target pool requires manual selection)"
            else:
                change = f"{action.from_value} -> {action.to_value}"
            # Medium/high-risk actions have requires_restart=true: the terminal
            # summary must call out "restart required", otherwise operators
            # only see risk=medium/high and may execute it as an online hot
            # update (decision_log.md already marks it; both places must agree).
            restart = ", restart required" if action.requires_restart else ""
            click.echo(
                f"Suggested action: {action.action} {action.field} "
                f"{change} "
                f"(risk={action.risk_level}, confidence={action.confidence:.2f}{restart})"
            )
        # Emitting actions does not mean other anomalies are gone (a 37% error
        # rate yields a lower-concurrency action, but the action does not fix the
        # failing requests); these notes must be printed alongside the actions.
        _echo_unresolved_signals(summary, has_actions=True)
    else:
        # Distinguish "no data", "suppressed by cooldown", "elevated error rate",
        # "signal without automated remedy" and "data healthy": with zero
        # telemetry, claiming the deployment is within acceptable parameters
        # is a conclusion drawn from zero evidence; the same applies when a
        # trigger signal was suppressed by cooldown, or a signal cannot be
        # acted on because the configuration is already at a boundary —
        # none of these is evidence of health.
        if summary.get("status") == "no_data":
            click.echo("No telemetry data available: cannot judge whether adjustment is needed.")
        elif not _echo_unresolved_signals(summary, has_actions=False):
            click.echo("No adjustment needed: the current deployment is within acceptable parameters.")
    click.echo(f"Output directory: {output}")


@main.command()
@click.option(
    "--plan",
    "plan_path",
    required=True,
    type=click.Path(exists=True),
    help="Deployment plan YAML (apply rewrites this file in place)",
)
@click.option(
    "--actions",
    "actions_path",
    required=True,
    type=click.Path(exists=True),
    help="actions.json produced by reconcile",
)
@click.option("--output", required=True, type=click.Path(), help="apply backup and log directory")
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Print the changes that would be made without writing any files",
)
@click.option(
    "--canary-steps",
    default=1,
    type=click.IntRange(min=1),
    help="Write replica changes in N validated plan-file stages. "
    "Other changes land in the final stage.",
)
def apply(plan_path, actions_path, output, dry_run, canary_steps):
    """Write reconcile's suggested actions back into deployment_plan.yaml (with backup and rollback log)."""
    try:
        _executor.apply_actions(
            plan_path=plan_path,
            actions_path=actions_path,
            output_dir=output,
            dry_run=dry_run,
            canary_steps=canary_steps,
        )
    except _executor.ApplyError as e:
        raise click.ClickException(str(e)) from e
    if dry_run:
        return
    click.echo(f"applied to {plan_path}")


@main.command()
@click.option("--output", required=True, type=click.Path(exists=True), help="apply output directory")
def rollback(output):
    """Roll back the previous apply: restore deployment_plan.yaml from backup."""
    try:
        restored = _executor.rollback(output)
    except _executor.ApplyError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"restored: {restored}")


@main.command()
@click.option(
    "--plan",
    "plan_path",
    required=True,
    type=click.Path(exists=True),
    help="Deployment plan YAML to verify locally (llama.cpp, vLLM or SGLang backend)",
)
@click.option(
    "--model",
    "model_path",
    required=True,
    type=click.Path(exists=True),
    help="Model path to serve (GGUF for llama.cpp; HF checkpoint/dir for vLLM)",
)
@click.option(
    "--binary",
    default=None,
    help="Path to the backend binary (default: llama-server for llama.cpp,"
    " vllm for vLLM plans, Python interpreter for SGLang plans)",
)
@click.option("--port", default=8080, type=click.IntRange(min=1, max=65535), show_default=True, help="Local port for llama-server")
@click.option(
    "--ngl",
    default=0,
    type=click.IntRange(min=0),
    show_default=True,
    help="GPU layers offloaded (0 = CPU only)",
)
@click.option("--requests", default=10, type=click.IntRange(min=1), show_default=True, help="Number of benchmark requests")
@click.option("--concurrency", default=1, type=click.IntRange(min=1), show_default=True, help="Concurrent streaming requests")
@click.option("--max-tokens", default=128, type=click.IntRange(min=1), show_default=True, help="Tokens generated per request")
@click.option("--prompt", default=None, help="Prompt text for the benchmark requests")
@click.option(
    "--trace", "trace_path", default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=str),
    help="Replay JSONL request prompts and arrival offsets; overrides --requests and --prompt",
)
@click.option("--slo", "slo_path", default=None, type=click.Path(exists=True), help="SLO YAML to judge the measurements against")
@click.option("--output", required=True, type=click.Path(), help="Output directory for verify_report.md / verify_metrics.json")
@click.option(
    "--emit-telemetry",
    is_flag=True,
    default=False,
    help="Also write reconcile-compatible telemetry.jsonl (one observation window per record;"
    " gpu_utilization is a busy-slot proxy from /metrics requests_processing, 0.0 when unsampled)",
)
@click.option(
    "--allow-itl-proxy",
    is_flag=True,
    help="Tag chunk-gap ITL or missing ITL when emitting telemetry",
)
@click.option(
    "--telemetry-window-seconds",
    type=click.FloatRange(min=1.0),
    default=300.0,
    show_default=True,
    help="Observation window width for emitted telemetry (pass the same value to reconcile --window-seconds)",
)
def verify(
    plan_path,
    model_path,
    binary,
    port,
    ngl,
    requests,
    concurrency,
    max_tokens,
    prompt,
    trace_path,
    slo_path,
    output,
    emit_telemetry,
    telemetry_window_seconds,
    allow_itl_proxy,
):
    """Launch the plan's configuration locally and measure real TTFT/ITL."""
    from pathlib import Path

    from autopilot.verifier.bench import BenchError
    from autopilot.verifier.plan_mapper import VerifyError
    from autopilot.verifier.verify import DEFAULT_PROMPT, run_verification

    if allow_itl_proxy and not emit_telemetry:
        raise click.UsageError("--allow-itl-proxy requires --emit-telemetry")
    try:
        passed, report = run_verification(
            Path(plan_path),
            Path(model_path),
            binary=binary,
            port=port,
            ngl=ngl,
            requests=requests,
            concurrency=concurrency,
            max_tokens=max_tokens,
            prompt=prompt or DEFAULT_PROMPT,
            output_dir=Path(output),
            slo_path=Path(slo_path) if slo_path else None,
            emit_telemetry=emit_telemetry,
            telemetry_window_seconds=telemetry_window_seconds,
            allow_itl_proxy=allow_itl_proxy,
            trace_path=Path(trace_path) if trace_path else None,
        )
    except (VerifyError, BenchError) as e:
        raise click.ClickException(str(e)) from e

    click.echo(report)
    if not passed:
        raise click.ClickException("verification did not pass; see the report for details")






@main.command("analyze-tenant-routing")
@click.option("--observation", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--requests", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", type=click.Path(dir_okay=False))
def analyze_tenant_routing_command(observation, requests, output):
    """Analyze observed tenant traffic and request-level SLO fairness offline."""
    from autopilot.analysis.tenant_routing import (
        analyze_tenants,
        load_observation,
        load_tenant_requests,
    )

    try:
        if output and Path(output).resolve() in {Path(observation).resolve(), Path(requests).resolve()}:
            raise ValueError("output must differ from both inputs")
        result = analyze_tenants(load_observation(observation), load_tenant_requests(requests))
        text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if output:
            Path(output).write_text(text, encoding="utf-8")
        else:
            click.echo(text, nl=False)
    except (OSError, UnicodeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@main.command("evaluate-goodput")
@click.option("--requests", "request_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--slo", "slo_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--e2e-limit-ms", type=click.FloatRange(min=0, min_open=True))
@click.option("--duration-seconds", type=click.FloatRange(min=0, min_open=True))
@click.option("--hourly-cost", type=click.FloatRange(min=0))
@click.option("--output", type=click.Path(dir_okay=False))
def evaluate_goodput_command(request_path, slo_path, e2e_limit_ms, duration_seconds, hourly_cost, output):
    """Evaluate request-level SLO goodput from measured outcomes."""
    import json
    from pathlib import Path

    from autopilot.analysis.goodput import evaluate_goodput, load_request_outcomes

    try:
        slo_config = load_slo(slo_path)
        report = evaluate_goodput(
            load_request_outcomes(request_path),
            ttft_limit_ms=slo_config.constraints.p95_ttft_ms,
            itl_limit_ms=slo_config.constraints.p95_itl_ms,
            e2e_limit_ms=e2e_limit_ms,
            duration_seconds=duration_seconds,
            hourly_cost=hourly_cost,
        )
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        click.echo(text, nl=False)

@main.command("kubernetes-preview")
@click.option("--plan", "plan_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--actions", "actions_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--deployment", required=True)
@click.option("--namespace", required=True)
@click.option("--context")
def kubernetes_preview(plan_path, actions_path, deployment, namespace, context):
    """Inspect a Deployment and preview one replica recommendation."""
    import json

    from autopilot.integrations.kubernetes import (
        KubernetesError,
        inspect_scaling_controllers,
        preview_scale,
        read_deployment,
    )

    try:
        current = read_deployment(deployment, namespace, context=context)
        result = preview_scale(
            plan_path, actions_path, current, name=deployment, namespace=namespace
        )
        result["scaling_controllers"] = inspect_scaling_controllers(
            deployment, namespace, context=context
        )
    except (KubernetesError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(result, indent=2))




@main.command("forecast-backtest")
@click.option("--telemetry", "telemetry_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--period-windows", required=True, type=click.IntRange(min=2))
@click.option("--window-seconds", default=300, show_default=True, type=click.IntRange(min=1))
@click.option("--horizon-windows", default=1, show_default=True, type=click.IntRange(min=1))
@click.option("--train-windows", type=click.IntRange(min=1))
@click.option("--output", type=click.Path(dir_okay=False))
def forecast_backtest_command(telemetry_path, period_windows, window_seconds, horizon_windows, train_windows, output):
    """Evaluate the seasonal forecast against subsequent telemetry windows."""
    import json
    from pathlib import Path

    from autopilot.analyzer.forecast_backtest import backtest_forecast
    from autopilot.loader import load_telemetry

    try:
        result = backtest_forecast(
            load_telemetry(telemetry_path), period_windows=period_windows,
            window_seconds=window_seconds, horizon_windows=horizon_windows,
            train_windows=train_windows,
        )
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if output:
            Path(output).write_text(text, encoding="utf-8")
        else:
            click.echo(text, nl=False)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


@main.command("kubernetes-apply")
@click.option("--plan", "plan_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--actions", "actions_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--deployment", required=True)
@click.option("--namespace", required=True)
@click.option("--journal", "journal_path", required=True, type=click.Path(dir_okay=False))
@click.option("--context")
@click.option("--timeout-seconds", type=click.FloatRange(min=0), default=0.0, show_default=True)
@click.option("--steps", type=click.IntRange(1, 1000), default=1, show_default=True)
def kubernetes_apply(plan_path, actions_path, deployment, namespace, journal_path, context, timeout_seconds, steps):
    """Apply one replica action to a Deployment using a recoverable journal."""
    import json

    from autopilot.integrations.kubernetes import KubernetesError, apply_scale

    try:
        result = apply_scale(
            plan_path, actions_path, name=deployment, namespace=namespace,
            journal_path=journal_path, context=context, timeout_seconds=timeout_seconds, steps=steps,
        )
    except (KubernetesError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(result, indent=2))


@main.command("kubernetes-rollback")
@click.option("--journal", "journal_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--timeout-seconds", type=click.FloatRange(min=0), default=0.0, show_default=True)
def kubernetes_rollback(journal_path, timeout_seconds):
    """Restore a replica count if the recorded operation still owns it."""
    import json

    from autopilot.integrations.kubernetes import KubernetesError, rollback_scale

    try:
        result = rollback_scale(journal_path, timeout_seconds=timeout_seconds)
    except (KubernetesError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(result, indent=2))


@main.command("multi-model-budget")
@click.option("--scenario", required=True, type=click.Path(exists=True, dir_okay=False))
def multi_model_budget(scenario):
    """Compare existing model plans against declared shared pool budgets."""
    import json
    from pathlib import Path

    from autopilot.loader import load_yaml
    from autopilot.planner.multi_model_budget import (
        MultiModelScenario,
        estimate_multi_model_budget,
    )

    try:
        spec = MultiModelScenario.model_validate(load_yaml(scenario))
        report = estimate_multi_model_budget(spec, Path(scenario).parent)
        click.echo(json.dumps(report, indent=2, allow_nan=False))
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


@main.command("keda-http-render")
@click.option("--plan", "plan_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--route", required=True, help="InterceptorRoute and ScaledObject name")
@click.option("--namespace", required=True)
@click.option("--deployment", required=True)
@click.option("--service", required=True)
@click.option("--service-port", type=click.IntRange(1, 65535), required=True)
@click.option("--host", required=True, help="HTTP Host matched by the interceptor")
@click.option("--target-concurrency", type=click.IntRange(min=1), required=True)
@click.option("--max-replicas", type=click.IntRange(min=1), required=True)
@click.option("--max-pending-requests", type=click.IntRange(min=1), required=True)
@click.option("--readiness-seconds", type=click.IntRange(min=1), required=True)
@click.option("--request-seconds", type=click.IntRange(min=1), required=True)
@click.option("--response-header-seconds", type=click.IntRange(min=1), required=True)
@click.option("--cooldown-seconds", type=click.IntRange(min=0), default=300, show_default=True)
@click.option("--scaler-address", required=True, help="KEDA HTTP external scaler gRPC address")
@click.option("--fallback-service")
@click.option("--fallback-port", type=click.IntRange(1, 65535))
@click.option("--resource", type=click.Choice(["all", "route", "scaledobject"]), default="all", show_default=True)
@click.option("--output", type=click.Path(dir_okay=False))
def keda_http_render(plan_path, route, namespace, deployment, service, service_port,
                     host, target_concurrency, max_replicas, max_pending_requests,
                     readiness_seconds, request_seconds, response_header_seconds,
                     cooldown_seconds, scaler_address, fallback_service, fallback_port, resource, output):
    """Render KEDA HTTP Add-on 0.16 resources for scale-to-zero."""
    import yaml

    from autopilot.integrations.keda_http import render_zero_path
    from autopilot.workflows.common import _atomic_write_text

    try:
        docs = render_zero_path(
            plan_path, route=route, namespace=namespace, deployment=deployment,
            service=service, service_port=service_port, host=host,
            target_concurrency=target_concurrency, max_replicas=max_replicas,
            max_pending_requests=max_pending_requests, readiness_seconds=readiness_seconds,
            request_seconds=request_seconds, response_header_seconds=response_header_seconds,
            cooldown_seconds=cooldown_seconds, scaler_address=scaler_address,
            fallback_service=fallback_service, fallback_port=fallback_port,
        )
        selected = docs if resource == "all" else [docs[0 if resource == "route" else 1]]
        text = yaml.safe_dump_all(selected, sort_keys=False)
        if output:
            from pathlib import Path

            _atomic_write_text(Path(output), text)
        else:
            click.echo(text, nl=False)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc



@main.command("keda-http-observe")
@click.option("--prometheus-url", required=True)
@click.option("--route", required=True)
@click.option("--namespace", required=True)
@click.option("--window-seconds", type=click.IntRange(min=1), default=300, show_default=True)
@click.option("--max-source-age-seconds", type=click.IntRange(min=1), default=60, show_default=True)
@click.option("--min-source-samples", type=click.IntRange(min=1), default=2, show_default=True)
@click.option("--timeout-seconds", type=click.FloatRange(min=0, min_open=True, max=120), default=10.0, show_default=True)
@click.option("--bearer-token-env")
@click.option("--at", type=click.IntRange(min=1), help="Historical Unix timestamp")
def keda_http_observe(prometheus_url, route, namespace, window_seconds,
                      max_source_age_seconds, min_source_samples, timeout_seconds,
                      bearer_token_env, at):
    """Observe KEDA HTTP interceptor in-flight requests for one route."""
    import json
    import time

    from autopilot.integrations.keda_http import KedaHttpError, observe_demand

    now = int(time.time())
    if at is not None and at > now:
        raise click.ClickException("observation time cannot be in the future")
    try:
        result = observe_demand(
            prometheus_url, route=route, namespace=namespace, at=at or now,
            window_seconds=window_seconds, max_source_age_seconds=max_source_age_seconds,
            min_source_samples=min_source_samples, timeout_seconds=timeout_seconds,
            bearer_token_env=bearer_token_env,
        )
    except (KedaHttpError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(result, indent=2))



@main.command("kubernetes-sync-plan")
@click.option("--journal", "journal_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--plan", "plan_path", required=True, type=click.Path(exists=True, dir_okay=False))
def kubernetes_sync_plan(journal_path, plan_path):
    """Synchronize a local plan with a completed Kubernetes operation."""
    import json

    from autopilot.integrations.kubernetes import KubernetesError
    from autopilot.integrations.kubernetes_sync import sync_plan

    try:
        result = sync_plan(journal_path, plan_path)
    except KubernetesError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
