"""Orchestrate the local verification loop: map plan → launch → load → judge."""

import hashlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

from autopilot.formatting import format_number
from autopilot.loader import load_deployment_plan_document, load_slo
from autopilot.models.slo import (
    DEFAULT_P95_ITL_MS,
    DEFAULT_P95_TTFT_MS,
    SloConfig,
)
from autopilot.verifier.backend_adapter import get_backend_adapter
from autopilot.verifier.bench import (
    BenchResult,
    BenchSummary,
    load_replay,
    run_benchmark,
    scrape_kv_usage,
    summarize,
    write_telemetry,
)
from autopilot.verifier.plan_mapper import args_for_port
from autopilot.verifier.server import ServerHandle, ServerPool

DEFAULT_PROMPT = (
    "Summarize the plot of a science fiction story about a city that wakes up."
)


def _load_slo_optional(path: Path | None) -> SloConfig | None:
    if path is None:
        return None
    return load_slo(str(path))


def _verdict(summary: BenchSummary, slo: SloConfig | None) -> tuple[str, list[str]]:
    """Distinguish a passed SLO from inconclusive and measurement-only runs."""
    notes: list[str] = []
    if summary["errors"]:
        notes.append(
            f"{summary['errors']}/{summary['requests']} requests errored. "
            "Latency measurements describe successful requests only."
        )
        return "FAIL", notes
    ttft = summary["p95_ttft_ms"]
    itl = summary["p95_itl_ms"]
    if slo is None:
        notes.append(
            "no SLO supplied: reporting measurements only (defaults are"
            f" p95 TTFT ≤ {DEFAULT_P95_TTFT_MS:.0f}ms, p95 ITL ≤ {DEFAULT_P95_ITL_MS:.0f}ms)"
        )
        if ttft is None:
            notes.append("p95 TTFT unavailable: no successful response provided text content")
            return "INCONCLUSIVE", notes
        return "MEASURED", notes
    missing = False
    exceeded = False
    for name, measured, target in (
        ("TTFT", ttft, slo.constraints.p95_ttft_ms),
        ("ITL", itl, slo.constraints.p95_itl_ms),
    ):
        if measured is None:
            notes.append(f"p95 {name} unavailable: no successful {name} samples")
            missing = True
        elif measured > target:
            notes.append(
                f"p95 {name} {format_number(measured, reference=target)}ms exceeds the SLO's "
                f"{format_number(target, reference=measured)}ms"
            )
            exceeded = True
    if exceeded:
        return "FAIL", notes
    return ("INCONCLUSIVE" if missing else "PASS"), notes


def _format_latency(measured: float | None) -> str:
    return f"{format_number(measured)}ms" if measured is not None else "n/a"


def run_verification(
    plan_path: Path,
    model_path: Path,
    *,
    binary: str | None = None,
    port: int,
    ngl: int,
    requests: int,
    concurrency: int,
    max_tokens: int,
    prompt: str,
    output_dir: Path,
    slo_path: Path | None = None,
    ready_timeout: float = 120.0,
    emit_telemetry: bool = False,
    telemetry_window_seconds: float = 300.0,
    trace_path: Path | None = None,
    allow_itl_proxy: bool = False,
) -> tuple[bool, str]:
    """Write the report and return whether the run passed or measured successfully."""
    replay = load_replay(trace_path, max_tokens) if trace_path is not None else None
    if replay is not None:
        requests = len(replay)
    plan, _, plan_bytes = load_deployment_plan_document(plan_path)
    adapter = get_backend_adapter(plan.backend)
    launch_binary = binary or adapter.default_binary
    mapping = adapter.build_launch_spec(
        plan, model_path=Path(model_path), port=port, ngl=ngl
    )
    pool = ServerPool(
        [
            ServerHandle(
                launch_binary,
                args_for_port(mapping.args, port + i),
                ready_timeout=ready_timeout,
                label=adapter.launch_label,
                isolate_process_group=adapter.isolate_process_group,
            )
            for i in range(plan.replicas)
        ]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    slo = _load_slo_optional(slo_path)

    pool.start()
    try:
        pool.wait_ready()
        run_started = time.time()
        result: BenchResult = run_benchmark(
            pool.base_urls,
            prompt=prompt,
            max_tokens=max_tokens,
            requests=requests,
            concurrency=concurrency,
            replay=replay,
            model_name=adapter.request_model(model_path),
        )
        kv_samples = [v for v in (scrape_kv_usage(u) for u in pool.base_urls) if v is not None]
        kv_usage = sum(kv_samples) / len(kv_samples) if kv_samples else None
    finally:
        pool.stop()

    summary = summarize(result)
    launch_delays = sorted(
        max(0.0, sample.start_offset_s - sample.scheduled_offset_s)
        for sample in result.samples if sample.scheduled_offset_s is not None
    )
    replay_quality = (
        {
            "trace": str(trace_path),
            "scheduled_requests": len(replay),
            "completed_requests": len(result.samples),
            "last_scheduled_offset_s": replay[-1].offset_seconds,
            "max_dispatch_delay_ms": max(launch_delays, default=0.0) * 1000,
            "p95_dispatch_delay_ms": launch_delays[math.ceil(0.95 * len(launch_delays)) - 1] * 1000 if launch_delays else None,
            "requests": [
                {
                    "index": sample.replay_index,
                    "scheduled_offset_s": sample.scheduled_offset_s,
                    "dispatch_offset_s": sample.start_offset_s,
                    "completion_offset_s": sample.end_offset_s,
                    "ttft_ms": sample.ttft_ms,
                    "arrival_to_first_content_ms": (
                        (sample.start_offset_s - sample.scheduled_offset_s) * 1000 + sample.ttft_ms
                        if sample.scheduled_offset_s is not None and sample.ttft_ms is not None
                        else None
                    ),
                    "error": sample.error,
                }
                for sample in sorted(
                    result.samples, key=lambda sample: sample.replay_index or 0
                )
            ],
        }
        if replay is not None
        else None
    )
    verdict, verdict_notes = _verdict(summary, slo)

    metrics_path = output_dir / "verify_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "plan": str(plan_path),
                "model": str(model_path),
                "replicas": plan.replicas,
                "base_urls": pool.base_urls,
                "summary": summary,
                "measurement_context": {
                    "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
                    "started_at": datetime.fromtimestamp(run_started, UTC).isoformat(),
                    "concurrency": concurrency,
                    "max_tokens_per_request": max_tokens if replay is None else None,
                    "workload_mode": "replay" if replay is not None else "fixed_prompt",
                    "runtime_version": None,
                    "ttft_sample_count": sum(s.ttft_ms is not None for s in result.successful),
                    "itl_sample_count": (
                        sum(len(s.itl_ms) for s in result.successful)
                        if all(s.itl_ms for s in result.successful) else 0
                    ),
                    "itl_method": "verified_token_gaps",
                    "throughput_method": "server_reported_completion_tokens_per_wall_second",
                },
                "replay": replay_quality,
                "kv_cache_usage_ratio": kv_usage,
                "verdict": verdict,
                "verdict_notes": verdict_notes,
                "unmapped_plan_fields": [
                    {"field": f, "reason": r} for f, r in mapping.unmapped
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    telemetry_note = ""
    total_slots = plan.max_num_seqs * plan.replicas
    if emit_telemetry:
        telemetry_path = output_dir / "telemetry.jsonl"
        windows_written = write_telemetry(
            result,
            kv_usage,
            telemetry_path,
            window_seconds=telemetry_window_seconds,
            start_time=run_started,
            total_slots=total_slots,
            allow_itl_proxy=allow_itl_proxy,
        )
        telemetry_note = (
            f"\nTelemetry windows: {telemetry_path} ({windows_written} window(s) of"
            f" {telemetry_window_seconds:.0f}s; queue_depth and busy-slot samples from"
            f" {adapter.name} /metrics; gpu_utilization is the busy-slot ratio"
            " requests_processing / total parallel slots — the harness does not read"
            " a GPU compute utilization ratio, so treat 0.0 from an unsampled window"
            " as unknown; chunk-based or missing ITL is tagged and blocks unsafe scale-down;"
            " a window shorter than reconcile's 300s window will be"
            " merged into one record by reconcile)"
        )

    itls_all = [v for s in result.successful for v in s.itl_ms]
    chunk_gaps = [v for s in result.successful for v in s.inter_chunk_ms]
    throughput = summary["throughput_tps"]
    throughput_line = f"{throughput:.1f} tok/s" if throughput is not None else "n/a (token usage unavailable)"
    queue_line = "n/a (no /metrics samples collected)"
    if result.metrics_samples:
        queue_line = (
            f"{max(m.queue_depth for m in result.metrics_samples)} (max queued requests"
            f" across replicas; {len(result.metrics_samples)} /metrics samples —"
            f" {adapter.name} queue metric)"
        )
    processing_samples = [
        m.requests_processing
        for m in result.metrics_samples
        if m.requests_processing is not None
    ]
    if processing_samples and total_slots > 0:
        busy = sum(processing_samples) / len(processing_samples) / total_slots
        utilization_line = (
            f"{min(1.0, max(0.0, busy)):.0%} (mean requests_processing / {total_slots}"
            f" parallel slots — busy-slot proxy; {adapter.name} exposes no GPU"
            " compute utilization ratio to this harness)"
        )
    else:
        utilization_line = "n/a (no /metrics requests_processing samples)"
    lines = [
        "# Local Verification Report",
        "",
        f"- Verdict: **{verdict}**",
        f"- Plan: `{plan_path}` (backend `{plan.backend}`, replicas {plan.replicas},"
        f" max_num_seqs {plan.max_num_seqs})",
        f"- Replicas launched: {plan.replicas} {adapter.launch_label} process(es) at"
        f" {', '.join(pool.base_urls)} (round-robin client)",
        f"- Model: `{model_path}`",
        f"- Load: {requests} requests × concurrency {concurrency},"
        f" max_tokens {max_tokens} in {summary['wall_seconds']:.1f}s",
        "",
        "## Measured",
        "",
        f"- p50 / p95 TTFT: {_format_latency(summary['p50_ttft_ms'])}"
        f" / {_format_latency(summary['p95_ttft_ms'])}",
        f"- p50 / p95 ITL: {_format_latency(summary['p50_itl_ms'])}"
        f" / {_format_latency(summary['p95_itl_ms'])}"
        f" ({len(itls_all)} verified token gaps)",
        f"- p50 / p95 inter-chunk gap: {_format_latency(summary['p50_inter_chunk_ms'])}"
        f" / {_format_latency(summary['p95_inter_chunk_ms'])}"
        f" ({len(chunk_gaps)} gaps across {summary['content_chunks']} non-empty text chunks;"
        " chunks are not necessarily individual tokens)",
        f"- Throughput: {throughput_line} ({summary['errors']} errored requests)",
        f"- KV cache usage at end of run:"
        f" {'n/a (metric unavailable)' if kv_usage is None else f'{kv_usage:.0%}'}",
        f"- Queue depth: {queue_line}",
        f"- Utilization (busy slots): {utilization_line}",
        "",
    ]
    if replay_quality is not None:
        lines.extend([
            "## Open-loop replay",
            "",
            f"- Trace: `{trace_path}`, {replay_quality['scheduled_requests']} scheduled requests",
            f"- p95 / max dispatch delay: {replay_quality['p95_dispatch_delay_ms']:.2f} / {replay_quality['max_dispatch_delay_ms']:.2f} ms",
            "- Dispatch delay includes waiting for the client's concurrency limit. TTFT starts at dispatch and excludes this delay.",
            "",
        ])
    if verdict_notes:
        lines += ["## Verdict Notes", ""] + [f"- {n}" for n in verdict_notes] + [""]
    lines += [
        "## Unverified Assumptions",
        "",
        f"Plan decisions this local run could NOT exercise ({adapter.name}'s limits):",
        "",
    ]
    lines += [f"- `{f}`: {r}" for f, r in mapping.unmapped] or ["- (none)"]
    lines += ["", f"Raw measurements: `{metrics_path}`{telemetry_note}", ""]
    report = "\n".join(lines)
    (output_dir / "verify_report.md").write_text(report, encoding="utf-8")
    return verdict in ("PASS", "MEASURED"), report
