"""AutoPilot CLI - automated optimization system for LLM GPU inference deployments."""

import logging

import click

from autopilot import __version__
from autopilot.formatting import format_number, format_percent, format_rate
from autopilot.loader import load_cluster, load_model_spec, load_slo
from autopilot.models.slo import DEFAULT_P95_ITL_MS, DEFAULT_P95_TTFT_MS
from autopilot.orchestrator import plan_workflow, reconcile_workflow
from autopilot.reconciler import executor as _executor
from autopilot.reconciler.decision_engine import (
    CONSECUTIVE_WINDOWS_SCALE_DOWN,
    CONSECUTIVE_WINDOWS_SCALE_UP,
    ERROR_RATE_HEALTH_THRESHOLD,
    KV_CACHE_HIGH_THRESHOLD,
    has_active_memory_pressure,
)
from autopilot.reporter.plan_reporter import (
    assumed_constraints,
    confidence_level,
    scale_out_allowance,
)
from autopilot.reporter.reconcile_reporter import UNRESOLVED_SIGNAL_KEYS

#: Confidence tier → description of the profile provenance in the terminal
#: summary (same criteria as the report's Confidence section)
_CONFIDENCE_NOTES = {
    "exact": "exactly matched calibrated profile",
    "interpolated": "profile interpolated/extrapolated from measured tiers on the same GPU",
    "scaled": "profile scaled from measured values on another GPU type with a conservative factor",
    "default": "no calibrated profile available; estimates use conservative defaults",
}

# English explanation of reconcile threshold sources (matching the
# analysis_summary.slo_source values)
_SLO_SOURCE_TEXT = {
    "explicit": "explicit --slo file",
    "snapshot": "plan snapshot (deployment_plan.yaml)",
    "default": "built-in default thresholds",
}

#: Per-field thresholds needing individual explanation → display name
_THRESHOLD_LABELS = {"p95_ttft_ms": "p95 TTFT", "p95_itl_ms": "p95 ITL"}

#: Chinese-phrase-free per-field threshold origins (appended in "inherited … 45ms" style)
_THRESHOLD_ORIGIN_TEXT = {
    "explicit": "this --slo file",
    "snapshot": "plan snapshot",
    "snapshot_assumed": "plan snapshot",
    "default": "built-in default threshold",
}

#: Source explanation for "nobody declared it, it is just a built-in default"
#: (appended inside "= 45ms (…)")
_THRESHOLD_ASSUMED_TEXT = {
    "snapshot_assumed": "built-in default inherited via the snapshot; slo.yaml never declared it",
    "default": "built-in default, never declared",
}

#: Source values meaning "actually a built-in default": violations judged on these may not hold at all
_ASSERTED_THRESHOLD_ORIGINS = ("snapshot_assumed", "default")

#: Explanation when reconcile_state.json yields no window (values from reconciler/state.py)
_STATE_IGNORED_TEXT = {
    "unreadable": "the file is not valid UTF-8 JSON; it may be truncated or written back in another encoding",
    "duplicate_key": "the JSON contains duplicate keys (parsing silently keeps the last value, so the real record cannot be determined)",
    "not_a_dict": "the JSON top level is not an object",
    "missing_field": "the last_action_window field is missing",
    "invalid_window": "last_action_window is not an integer",
    "window_mismatch": "it was written for a different observation-window width",
}


def _inherited_threshold_note(summary: dict) -> tuple[str, bool] | None:
    """Explain thresholds inherited from the snapshot/built-in defaults (rather than user-declared).

    Both cases need an explanation:
    - An explicit --slo only overrides the fields actually written in the file;
      the rest inherit from the plan snapshot (or built-in defaults with no
      snapshot). Printing only "source: explicit --slo file" in the terminal
      would present inherited values as user declarations: a file that only
      changes TTFT leaves ITL at the snapshot's 35ms while operators believe
      35ms was also specified in this run;
    - A threshold in the plan snapshot may itself be a built-in default (the
      plan stage already warned "slo.yaml does not declare P95 ITL"). In that
      case a terminal line "source: plan snapshot" would present the assumed
      value as a user-declared target.

    Returns:
        (note text, whether it is an "nobody declared it" built-in default) —
        when values come from built-in defaults the verdict's basis may not
        hold at all, so it must be emitted as a warning rather than a hint.
    """
    sources = summary.get("slo_threshold_sources") or {}
    thresholds = summary.get("slo_thresholds") or {}
    explicit = summary.get("slo_source") == "explicit"
    if not explicit and summary.get("slo_source") != "snapshot":
        return None
    inherited = []
    for key, label in _THRESHOLD_LABELS.items():
        origin = sources.get(key)
        value = thresholds.get(key)
        if origin is None or origin == "explicit" or value is None:
            continue
        # A threshold the user did declare (just omitted from --slo this time)
        # is unambiguous; explain the inheritance only in the --slo context.
        # Only values that are "actually built-in defaults" must be named.
        if origin == "snapshot" and not explicit:
            continue
        inherited.append((label, str(origin), value))
    if not inherited:
        return None
    if explicit:
        parts = [
            (
                f"{label} (inherited {_THRESHOLD_ORIGIN_TEXT[origin]}'s {value:g}ms)"
                if origin == "snapshot"
                else f"{label} = {value:g}ms ({_THRESHOLD_ASSUMED_TEXT.get(origin, 'unknown source')})"
            )
            for label, origin, value in inherited
        ]
        if any(origin in _ASSERTED_THRESHOLD_ORIGINS for _, origin, _ in inherited):
            # The inherited values were never written in slo.yaml either: it is
            # not a light "add it to --slo to override" — the plan stage itself
            # was selected against built-in defaults.
            tail = (
                ": the verdicts use the thresholds above, none declared in this "
                "file, and the ones marked as built-in defaults were never "
                "declared by anyone — complete slo.yaml first and re-run plan"
            )
        else:
            tail = (
                ": the verdicts use the inherited thresholds above, not declared "
                "in this file; write them explicitly in --slo to override"
            )
        note = "--slo file does not declare " + ", ".join(parts) + tail
    else:
        # The snapshot values are themselves built-in defaults; phrasing them
        # as "inherited from the plan snapshot's 45ms" would nest another "of"
        # layer and still fail to convey "nobody declared it", so the value and
        # provenance are placed side by side.
        parts = [
            f"{label} = {value:g}ms ({_THRESHOLD_ASSUMED_TEXT.get(origin, 'unknown source')})"
            for label, origin, value in inherited
        ]
        note = (
            "In the plan snapshot, " + ", ".join(parts) + ": these thresholds were "
            "never declared; the plan stage was selected against built-in defaults, "
            "so the violation verdicts may not hold either — complete slo.yaml and re-run"
        )
    assumed = any(
        origin in _ASSERTED_THRESHOLD_ORIGINS for _, origin, _ in inherited
    )
    return note, assumed


def _confidence_note(confidence: float) -> str:
    """Turn confidence into one actionable sentence.

    For non-exact matches append a verification suggestion: when the terminal
    only shows a score, 1.0 and 0.3 look equally authoritative, while the latter
    means the latency/capacity estimates may be off by multiples — ordering
    hardware directly on it can buy the wrong card count.
    """
    level = confidence_level(confidence)
    note = _CONFIDENCE_NOTES[level]
    if level != "exact":
        note += "; see the Confidence section of the decision report for the estimation basis, and validate on the target GPU before rollout"
    return note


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
def plan(model, cluster, backends, traffic, profiles, slo, output, dry_run):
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
    # Confidence only describes "how well this one profile query matched",
    # while profile keys are (gpu, backend, precision, tp) — no pipeline
    # dimension. With PP>1 the 1.00 above means "the TP=4 single-stage profile
    # matched exactly"; TTFT/ITL and the capacity headroom exclude pipeline
    # bubbles (worst case (PP-1)/PP efficiency loss). The report carries this ⚠️,
    # but the terminal only printed confidence 1.00, so readers would take
    # "exact match" as "this topology was measured", then set replica counts
    # directly from the capacity headroom. In practice, setting scenario_1's
    # GPU unit price to 0 flipped the recommendation to TP=4 PP=2 and the
    # terminal said nothing about PP being unmeasured.
    if rec.pipeline_parallel > 1:
        bubbles = (rec.pipeline_parallel - 1) / rec.pipeline_parallel
        click.echo(
            f"⚠️ The recommended plan's PP={rec.pipeline_parallel} was never measured: runtime_profiles keys are "
            f"(GPU, backend, precision, TP={rec.tensor_parallel}) with no pipeline dimension, "
            "so the confidence above only covers the single-stage profile; TTFT / ITL and the capacity "
            "headroom exclude pipeline bubbles"
            f" (worst case about {format_percent(bubbles)} efficiency loss, far less with many "
            "micro-batches in flight), and the capacity headroom is an "
            "upper bound — measure per-token latency and throughput on the target deployment before sizing replicas"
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
    # Candidates take the KV context length as min(P99 input + P99 output, max_model_len): requests
    # beyond the window are truncated or rejected outright in the backend, so the plan's
    # latency/throughput/memory only hold for the traffic that fits. The report carries this ⚠️,
    # but the terminal summary printed score and confidence as before, reading as if
    # "the plan can only serve half the traffic" did not exist — it is more fundamental
    # than any SLO miss.
    model_spec = load_model_spec(model)
    p99_context = float(workload.get("input_tokens_p99") or 0.0) + float(
        workload.get("output_tokens_p99") or 0.0
    )
    if p99_context > model_spec.max_model_len:
        click.echo(
            f"⚠️ This trace's P99 input + P99 output = {format_number(p99_context)} tokens already exceeds "
            f"max_model_len={model_spec.max_model_len}: requests beyond the window are truncated or "
            "rejected outright in the backend, so the recommended latency / throughput / memory only hold "
            "for the traffic that fits (KV is capped at max_model_len); measure the share of oversized requests or raise max_model_len before rollout"
        )
    # Memory headroom is computed on the context capped at "P99 input + P99
    # output", not a worst-case upper bound: example scenario_1's 5465
    # tokens/sequence against max_model_len 32768 means a request near the window
    # holds ~6x the assumed KV per sequence. The terminal prints neither the
    # headroom nor this basis; seeing only score and confidence, readers assume
    # "a 78% headroom is safe", but a few concurrent long-context requests are
    # enough to exhaust it and OOM — reconcile treats OOM as the top-priority
    # signal, while planning hides it.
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
    help="Staged (canary) rollout: write the replica change in N validated "
    "stages instead of one jump; non-replica actions land in the final "
    "stage. Rollback always restores the pre-apply backup.",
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
    help="Deployment plan YAML to verify locally (llama.cpp or vLLM backend)",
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
    " vllm for vLLM plans)",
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
    slo_path,
    output,
    emit_telemetry,
    telemetry_window_seconds,
):
    """Launch the plan's configuration locally (llama.cpp or vLLM) and measure real TTFT/ITL."""
    from pathlib import Path

    from autopilot.verifier.bench import BenchError
    from autopilot.verifier.plan_mapper import VerifyError
    from autopilot.verifier.verify import DEFAULT_PROMPT, run_verification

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
        )
    except (VerifyError, BenchError) as e:
        raise click.ClickException(str(e)) from e

    click.echo(report)
    if not passed:
        raise click.ClickException("verification FAILED against the supplied SLO")


def _has_unresolved_non_error_signal(summary: dict) -> bool:
    """Besides error rate, whether any unresolved latency/capacity-class signal remains.

    Must match ``reconcile_reporter._has_unresolved_non_error_signal``: "latency
    metrics are normal" is a premise that only holds when no other signal
    exists. The key set is imported from the reporter's shared constant so the
    two lists cannot drift.
    """
    return bool(any(summary.get(k) for k in UNRESOLVED_SIGNAL_KEYS))


def _echo_unresolved_signals(summary: dict, has_actions: bool) -> bool:
    """Print anomaly signals independent of "did actions get emitted", returning whether anything was printed.

    These notes are mutually independent and can hold simultaneously, so all
    of them must be printed: previously an ``elif`` chain swallowed the whole
    "KV at 92% with no automated relief" capacity risk whenever the error rate
    was elevated. They must also not be masked by actions in the same cycle —
    actions only target latency/SLO signals.
    """
    noticed = False
    if summary.get("cooldown_blocked"):
        # Consistent with decision_log's disclosure: state what the suppressed
        # suggestion was, so operators can judge whether to apply the same
        # change manually ahead of schedule.
        blocked = summary.get("cooldown_blocked_action")
        detail = ""
        if isinstance(blocked, dict) and blocked.get("action"):
            # change_gpu_pool's target pool is empty pending manual selection;
            # concatenating to_value directly renders a bare "-> " arrow, so
            # add "the target pool requires manual selection" to match the
            # main path.
            if blocked.get("to_value") == "" and blocked.get("from_value") != "":
                detail = (
                    f" (suppressed suggestion: {blocked['action']}, "
                    f"{blocked.get('field')} {blocked.get('from_value')} -> "
                    "(target pool requires manual selection))"
                )
            else:
                detail = (
                    f" (suppressed suggestion: {blocked['action']}, "
                    f"{blocked.get('field')} {blocked.get('from_value')} -> "
                    f"{blocked.get('to_value')})"
                )
            # Write the trigger reason with the same wording as decision_log:
            # OOM has no pending_* fallback disclosure, and saying only "a
            # signal was suppressed" leaves operators unable to tell whether
            # it was OOM or an ordinary scale-down.
            if blocked.get("reason"):
                detail += f" (trigger: {blocked['reason']})"
        click.echo(
            "A signal requiring adjustment was detected, but the post-action cooldown is still active: no operation this cycle, "
            f"will retry in a later cycle.{detail}"
        )
        noticed = True
    if summary.get("error_rate_elevated"):
        err = summary.get("errors", {}).get("avg_error_rate", 0)
        if has_actions:
            click.echo(
                f"⚠️ Elevated error rate (mean {format_percent(err, reference=ERROR_RATE_HEALTH_THRESHOLD)}): this cycle's actions only address the triggered configuration/SLO signals and "
                "do not fix failing requests; investigate the application/upstream layer."
            )
        elif _has_unresolved_non_error_signal(summary):
            # Latency/capacity signals also exist this cycle (cooldown
            # suppression, below-threshold violations, capacity risks with no
            # automated remedy): "latency metrics are normal" cannot be claimed,
            # or it would contradict the immediately following "TTFT violated
            # for N consecutive windows".
            click.echo(
                f"⚠️ Elevated error rate (mean {format_percent(err, reference=ERROR_RATE_HEALTH_THRESHOLD)}): latency/capacity signals are also not fully resolved, "
                "and no automated configuration action is recommended; investigate the application/upstream layer."
            )
        else:
            click.echo(
                "Latency metrics are normal but the error rate is elevated: no automated configuration action is recommended; investigate the application/upstream layer."
            )
        noticed = True
    historical_oom = summary.get("oom_historical")
    if historical_oom:
        # Cumulative all-time OOMs once triggered a pool move (needs restart)
        # from a dozen windows ago; dropping the action without disclosure
        # puts "OOM events: 2" and "within acceptable range" on the same
        # screen. Both mislead.
        click.echo(
            f"⚠️ OOM events occurred earlier in this batch of windows ({historical_oom.get('total_events', 0)} in total, "
            f"most recently {historical_oom.get('windows_since_last_oom', 0)} windows ago), "
            f"but the last {historical_oom.get('recent_window_count', 0)} windows had none: "
            "no config change is made on that basis (a pool move needs restart and there were no recent OOMs), "
            "but these OOMs are also not explained by the current windows — confirm whether the trigger "
            "(traffic burst / batch size / cache growth) is truly resolved before calling the deployment healthy."
        )
        noticed = True
    rising_error = summary.get("error_rate_rising")
    if rising_error:
        # The average windowed away the failure happening right now: with 20
        # windows where the latest fails at 60% and the rest clean, the average is
        # 3%, under the 5% threshold, and the terminal previously printed only
        # "No adjustment needed: the current deployment is within acceptable parameters".
        click.echo(
            f"⚠️ The latest window's error rate {format_percent(rising_error.get('latest_error_rate', 0), reference=rising_error.get('threshold', 0))} already exceeds the "
            f"{format_percent(rising_error.get('threshold', 0))} health threshold, but the "
            f"{rising_error.get('windows', 0)}-window average is only "
            f"{format_percent(rising_error.get('avg_error_rate', 0), reference=rising_error.get('threshold', 0))}"
            f" ({rising_error.get('windows', 0)} windows total, "
            f"{rising_error.get('windows_above', 0)} consecutive above the threshold up to the latest): clean historical windows "
            "averaged away the ongoing failure; do not conclude the deployment is healthy — check the latest window's "
            "upstream/application logs first."
        )
        noticed = True
    if summary.get("kv_high_unactionable"):
        kv_avg = summary.get("kv_cache_utilization", {}).get("avg", 0)
        # "Scale out" first requires checking how many cards remain in the pool:
        # when the plan exactly fills the pool capacity, the "pool capacity N
        # GPUs" above contradicts "manually evaluate scale-out" — one more
        # replica needs TP × PP cards, and the pool has none.
        footprint = summary.get("gpu_footprint") or {}
        spare = footprint.get("spare")
        per_replica = footprint.get("gpus_per_replica")
        if spare is None or per_replica is None:
            remedy = "If needed, manually evaluate scaling out or moving to a larger-memory GPU pool."
        elif spare >= per_replica:
            remedy = (
                f"{spare} cards remain idle in the pool; one more replica needs {per_replica}, "
                "so scaling out or moving to a larger-memory pool both work."
            )
        else:
            remedy = (
                f"scaling out is currently infeasible: this deployment already holds "
                f"{footprint.get('used', 0)} of the pool's "
                f"{footprint.get('capacity', 0)} cards, and one more replica needs "
                f"{per_replica} — the only lever today is a larger-memory pool (or expand the pool first)."
            )
        click.echo(
            f"⚠️ KV cache utilization is persistently high (mean {format_percent(kv_avg, reference=KV_CACHE_HIGH_THRESHOLD)}), but the effective KV dtype "
            "is already the lowest-overhead option and no automated remedy exists: watch capacity risk. " + remedy
        )
        noticed = True
    quality_blocked = summary.get("kv_dtype_quality_blocked")
    if quality_blocked:
        # fp8 eliminated by the quality constraint on the plan side is also not
        # switched here: disclose that it was blocked, otherwise high KV shows
        # no hint at all and gets misread as healthy.
        click.echo(
            f"⚠️ KV cache utilization is persistently high, but switching to fp8 is blocked by the quality constraint in slo.yaml: "
            f"the declared minimum_quality_retention "
            f"({quality_blocked.get('minimum_quality_retention', 0)}) is stricter than the combined quality retention "
            "after switching to fp8 KV (weight precision × KV dtype, "
            f"{quality_blocked.get('fp8_quality_retention', 0)}), "
            "so no dtype is switched this cycle: watch capacity risk; if memory pressure matters more than this quality loss, "
            "relax the constraint or manually move to a larger-memory GPU pool."
        )
        noticed = True
    rising = summary.get("kv_high_rising")
    if rising:
        # The latest window crossed the line while the average has not: no dtype
        # switch, but "acceptable" must never be said either.
        click.echo(
            f"⚠️ The latest window's KV cache utilization {format_percent(rising.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)} has crossed"
            f" the high watermark, but the mean {format_percent(rising.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}"
            f" ({rising.get('windows', 0)} windows total, "
            f"{rising.get('windows_above_high', 0)} consecutive above the line up to the latest)"
            " is not yet a sustained high: no KV dtype switch this cycle, but this must not be read as healthy — "
            "KV is approaching the critical threshold, watch the next windows and be ready to lower max_num_seqs or move to a larger-memory pool."
        )
        noticed = True
    beyond = summary.get("load_beyond_plan")
    if beyond:
        # The plan's replica count/capacity headroom/latency estimates are all
        # computed from traffic's rates. When the observed rate is 30x higher,
        # printing only "No adjustment needed: the current deployment is within
        # acceptable parameters" reframes "stale input" as "already tuned", and
        # operators holding that sentence will not re-run plan.
        # planned_avg_rps is optional (schema default None; hand-written or
        # trimmed plans often lack it): `{None:.2f}` raises TypeError and the
        # whole reconcile dies with a bare traceback.
        planned_avg = beyond.get("planned_avg_rps")
        planned_avg_text = (
            f", mean {format_rate(planned_avg)} req/s" if planned_avg is not None else ""
        )
        click.echo(
            f"⚠️ Observed load far exceeds the planning assumption: telemetry peaks at "
            f"{format_rate(beyond.get('observed_peak_rps', 0))} req/s, while this plan was sized for "
            f"{format_rate(beyond.get('planned_peak_rps', 0))} req/s peak{planned_avg_text}, "
            f"a {format_number(float(beyond.get('ratio', 0)))}x difference — "
            "the replica count, capacity headroom and latency estimates in the report only hold for that smaller load: "
            + (
                # With actions in the same cycle (scale-out / OOM lowering
                # concurrency), "no config change this cycle" must not be said,
                # or "suggested action" and "no config change this cycle"
                # contradict each other on one screen; nor may it be framed as
                # only a memory fallback — scale-up itself was computed on the
                # same stale baseline.
                "the actions given this cycle are computed on this stale baseline and do not constitute a re-sizing, "
                if has_actions
                else "the 'no config change this cycle' statement means 'this telemetry is not a basis for changing the config', "
            )
            + "so re-run plan with traffic matching the measured rate before judging the sizing."
        )
        noticed = True
    over = summary.get("plan_over_capacity")
    if over:
        # When the plan itself exceeds the GPU limit, subsequent scale-up/down
        # judgments all start from an unsatisfiable baseline; healthy rounds
        # previously printed only "the current deployment is within acceptable
        # parameters", hiding the contradiction between Replicas: 3 in the
        # report header and GPU Pool Capacity: 8 GPUs.
        limit_label = {
            "GPU budget": "SLO budget maximum_gpu_count",
            "pool capacity": "pool capacity gpu_pool_capacity",
        }.get(over.get("limit_name"), str(over.get("limit_name")))
        click.echo(
            f"⚠️ The current plan itself exceeds the GPU limit: "
            f"{over.get('replicas', 0)} replicas × {over.get('gpus_per_replica', 0)} GPUs each = "
            f"{over.get('footprint', 0)} GPUs, above the "
            f"{over.get('limit_value', 0)} GPUs of {limit_label} — "
            "the scale-up headroom and cost estimates in the report are built on this unsatisfiable baseline; "
            "fix the plan or adjust pool capacity/budget and re-run first."
        )
        noticed = True
    if summary.get("low_util_unactionable"):
        # When memory pressure already exists this cycle, the main advice is
        # usually "move to a larger-memory pool" (OOM / high KV); suggesting
        # "move to a smaller pool to save money" at the same time yields two
        # opposite pool-move advices. Measured with 12 OOMs, 10% GPU utilization
        # and 1 replica, the CLI showed change_gpu_pool on one line and "move to
        # a smaller GPU pool" on the next, leaving operators no direction.
        memory_pressure = has_active_memory_pressure(summary)
        if memory_pressure:
            click.echo(
                "⚠️ GPU utilization is persistently low, but this cycle shows memory pressure (OOM or KV near its limit): "
                "moving to a smaller GPU pool is not advisable now; resolve the memory problem first and evaluate cost optimization afterwards."
            )
        elif summary.get("low_util_floor_replicas", 1) == 0:
            # minimum_replicas=0 was declared and the deployment already sits
            # at it: nothing left to scale down to.
            click.echo(
                "⚠️ GPU utilization is persistently low, but the deployment is already at the declared minimum of 0 replicas "
                "(scale-to-zero floor); there is nothing further to scale down."
            )
        else:
            click.echo(
                "⚠️ GPU utilization is persistently low, but the replica count is already at the scale-down floor (1) and "
                "cannot be scaled down further (declare `minimum_replicas: 0` in the SLO to enable scale-to-zero): "
                "for cost savings, manually evaluate moving to a smaller GPU pool."
            )
        noticed = True
    blocked = summary.get("low_util_blocked_by_kv")
    if blocked:
        # Cost and capacity signals conflict: scale-down amplifies the
        # single-replica KV usage to 184%, executing it OOMs immediately.
        if blocked.get("projected_kv") is None:
            click.echo(
                f"⚠️ GPU utilization has been low for {blocked.get('windows', 0)} consecutive windows, but KV cache has reached "
                f"{format_percent(blocked.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)} (mean "
                f"{format_percent(blocked.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}): "
                "the deployment is at a single replica, so the only remaining step is scaling to 0 — that stops serving "
                "entirely rather than relieving KV pressure. Resolve the memory pressure first."
            )
        else:
            click.echo(
                f"⚠️ GPU utilization has been low for {blocked.get('windows', 0)} consecutive windows, but KV cache has reached "
                f"{format_percent(blocked.get('latest_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)} (mean "
                f"{format_percent(blocked.get('avg_kv', 0), reference=KV_CACHE_HIGH_THRESHOLD)}): "
                f"scaling down from {blocked.get('replicas', 0)} to "
                f"{max(blocked.get('replicas', 0) - 1, 1)} replica(s) would put about "
                f"{format_percent(blocked.get('projected_kv', 0))} of the KV budget on a single replica, so no scale-down this cycle. "
                "Lower max_num_seqs or move to a larger-memory pool first."
            )
        noticed = True
    shortfall = summary.get("scale_down_capacity_shortfall")
    if shortfall:
        # Scale-down cuts supply: with 21% headroom at planning time (just over
        # the 20% gate), halving the replicas turns the headroom under the same
        # planned load into −58%. The summary only said "GPU low, scale down",
        # presenting cost optimization as lossless; the projection after
        # execution and the review requirement must be spelled out.
        click.echo(
            f"⚠️ Scale-down would push the capacity headroom below the declared minimum: the plan was sized with "
            f"{shortfall.get('replicas', 0)} replicas at "
            f"{format_percent(shortfall.get('planned_headroom', 0), reference=shortfall.get('minimum_headroom', 0))} headroom (gate "
            f"{format_percent(shortfall.get('minimum_headroom', 0))}); under the current observed load, scaling down to "
            f"{shortfall.get('target_replicas', 0)} replicas leaves about "
            f"{format_percent(shortfall.get('projected_headroom', 0), reference=shortfall.get('minimum_headroom', 0))}. The scale-down is justified by the measured low load, "
            "but if traffic returns to the planned peak this configuration no longer holds: re-run plan with the measured rate first, then treat it as a correct sizing."
        )
        noticed = True
    # A confirmed latency violation + this cycle's actions do not address it:
    # actions are printed as usual, but they must not crowd out the latency breach.
    for key, metric in (
        ("unaddressed_ttft_violations", "TTFT"),
        ("unaddressed_itl_violations", "ITL"),
    ):
        unaddressed = summary.get(key) or {}
        if not unaddressed:
            continue
        elapsed = (
            f"violated the {metric} SLO for {unaddressed.get('windows', 0)} consecutive windows"
            f" (latest window {format_number(unaddressed.get('latest_ms', 0), reference=unaddressed.get('threshold_ms', 0))}ms > threshold "
            f"{format_number(unaddressed.get('threshold_ms', 0))}ms)"
        )
        if unaddressed.get("mitigating"):
            click.echo(
                f"⚠️ {elapsed}, but the {unaddressed.get('action', '')} suggested this cycle was not sized for this "
                "SLO (it serves another signal and only incidentally lowers queueing): re-test the "
                "metric after execution; a dedicated action may still be needed."
            )
        else:
            click.echo(
                f"⚠️ {elapsed}, but the {unaddressed.get('action', '')} suggested this cycle targets "
                "memory pressure/cost and does not address this latency violation: re-test latency after execution; capacity actions like scale-out/pool moves still need separate scheduling."
            )
        noticed = True
    # A signal appeared with no corresponding action: both below-threshold and
    # at-threshold-but-suppressed cases must be disclosed faithfully.
    for key, metric, need in (
        ("pending_ttft_violations", "TTFT", CONSECUTIVE_WINDOWS_SCALE_UP),
        ("pending_itl_violations", "ITL", CONSECUTIVE_WINDOWS_SCALE_UP),
    ):
        windows_seen = summary.get(key, 0)
        if not windows_seen:
            continue
        if windows_seen >= need:
            # The only thing that suppresses a confirmed signal is the cooldown:
            # `SafeguardEngine.is_allowed` has just two rules, cooldown and
            # "one action per cycle"; a high error rate only adds a note and
            # never blocks actions.
            # The previous text here said "may be suppressed by the cooldown or
            # the error-rate gate": one problem is that it names a gate that
            # does not exist in the code; the other is that the same screen
            # already says "suppressed suggestion: scale_replicas… trigger: TTFT
            # SLO violated for 4 consecutive windows", turning a known answer
            # back into an open question for operators to chase.
            blocked = summary.get("cooldown_blocked_action") or {}
            if summary.get("cooldown_blocked") and blocked.get("origin") == metric.lower():
                detail = ""
                if blocked.get("action"):
                    target = (
                        blocked.get("to_value")
                        if blocked.get("to_value") != ""
                        else "(target pool requires manual selection)"
                    )
                    detail = (
                        f" (suppressed suggestion: {blocked['action']}, {blocked.get('field')} "
                        f"{blocked.get('from_value')} -> {target})"
                    )
                click.echo(
                    f"⚠️ Violated the {metric} SLO for {windows_seen} consecutive windows (reached the "
                    f"{need}-window confirmation threshold); the change that should have run is suppressed by the previous action's cooldown"
                    f"{detail}: it will be re-evaluated automatically after the cooldown ends, usually no manual action needed."
                )
            elif summary.get("cooldown_blocked"):
                detail = ""
                if blocked.get("action"):
                    target = (
                        blocked.get("to_value")
                        if blocked.get("to_value") != ""
                        else "(target pool requires manual selection)"
                    )
                    detail = (
                        f" (suppressed suggestion: {blocked['action']}, {blocked.get('field')} "
                        f"{blocked.get('from_value')} -> {target}, targeting another signal, "
                        f"not this {metric} violation)"
                    )
                click.echo(
                    f"⚠️ Violated the {metric} SLO for {windows_seen} consecutive windows (reached the "
                    f"{need}-window confirmation threshold), but this cycle produced no executable action targeting {metric}; "
                    f"this cycle's candidates were suppressed by the previous action's cooldown{detail}: they will be re-evaluated automatically after the cooldown ends, "
                    "and if the violation persists check the signals and guard records in decision_log."
                )
            else:
                click.echo(
                    f"⚠️ Violated the {metric} SLO for {windows_seen} consecutive windows (reached the "
                    f"{need}-window confirmation threshold), but no executable action was produced this cycle: check the signals and guard records in decision_log "
                    "before deciding whether to intervene manually."
                )
            noticed = True
        else:
            click.echo(
                f"⚠️ Violated the {metric} SLO for {windows_seen} consecutive windows, "
                f"below the {need}-window confirmation threshold: no operation this cycle, keep observing."
            )
            noticed = True
    # "Single replica cannot scale down" / "scale-down blocked by KV projection"
    # already have dedicated wording above; adding another line "may be blocked
    # by cooldown, error-rate gate or KV projection: check the cause" is both
    # redundant and excludes the real causes (already 1 replica / KV projection
    # over budget) from the guess list, actively misleading diagnosis.
    low_util_explained = bool(
        summary.get("low_util_unactionable") or summary.get("low_util_blocked_by_kv")
    )
    pending_low = 0 if low_util_explained else summary.get("pending_low_util_windows", 0)
    if pending_low >= CONSECUTIVE_WINDOWS_SCALE_DOWN:
        blocked = summary.get("cooldown_blocked_action") or {}
        # The cooldown explains this cycle's no-scale-down only when the
        # suppressed suggestion was itself a scale-down; when something else
        # (e.g. a pool move) was suppressed, still prompt a manual check as an
        # unknown cause.
        cooldown_explains = bool(
            summary.get("cooldown_blocked")
            and blocked.get("action") == "scale_replicas"
            and blocked.get("to_value") != ""
            and int(blocked.get("to_value", 0))
            < int(blocked.get("from_value", 0) or 0)
        )
        if cooldown_explains:
            # The cause is known (the suppressed suggestion above already says
            # it is a scale-down triggered by low load): adding a guess list of
            # "maybe cooldown / error rate / projection" turns a known answer
            # back into an open question, sending operators on a pointless
            # manual check.
            click.echo(
                f"⚠️ GPU utilization has been low for {pending_low} consecutive windows (reached the "
                f"{CONSECUTIVE_WINDOWS_SCALE_DOWN}-window confirmation threshold), but this cycle is within the cooldown "
                "and no scale-down happened (see the suppressed suggestion above): it will be re-evaluated after the cooldown ends, usually no manual action needed."
            )
        else:
            # Only two cases remain, and neither should be a guess list (the
            # "error-rate gate" in particular does not exist in the code: a high
            # error rate only adds a note, never blocks actions):
            # - a scale-up-direction signal exists in the same cycle: the
            #   scale-down candidates were actively suppressed and not proposed
            #   (the cooldown only held that scale-up suggestion);
            # - something else was suppressed during the cooldown: all generated
            #   candidates were held by the cooldown;
            # - no candidates were generated at all: the reason is in
            #   decision_log, so point readers there.
            if summary.get("low_util_deferred_for_scaling"):
                click.echo(
                    f"⚠️ GPU utilization has been low for {pending_low} consecutive windows (reached the "
                    f"{CONSECUTIVE_WINDOWS_SCALE_DOWN}-window confirmation threshold), but a scale-up-direction signal exists this cycle "
                    "(see the suppressed suggestion above), so no scale-down was proposed alongside it: re-evaluation "
                    "follows after the cooldown ends, usually no manual action needed."
                )
            elif summary.get("cooldown_blocked"):
                click.echo(
                    f"⚠️ GPU utilization has been low for {pending_low} consecutive windows (reached the "
                    f"{CONSECUTIVE_WINDOWS_SCALE_DOWN}-window confirmation threshold), but this cycle is within the cooldown "
                    "and candidate suggestions were suppressed (see the suppressed suggestion above): "
                    "re-evaluation follows after the cooldown ends, usually no manual action needed."
                )
            else:
                click.echo(
                    f"⚠️ GPU utilization has been low for {pending_low} consecutive windows (reached the "
                    f"{CONSECUTIVE_WINDOWS_SCALE_DOWN}-window confirmation threshold), but no scale-down happened this cycle: "
                    "check the signals and guard records in decision_log before deciding whether to intervene manually."
                )
        noticed = True
    elif pending_low:
        click.echo(
            f"GPU utilization has been low for {pending_low} consecutive windows, "
            f"below the {CONSECUTIVE_WINDOWS_SCALE_DOWN}-window confirmation threshold: no scale-down this cycle, keep observing."
        )
        noticed = True
    return noticed


if __name__ == "__main__":
    main()
