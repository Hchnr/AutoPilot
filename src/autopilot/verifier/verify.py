"""Orchestrate the local verification loop: map plan → launch → load → judge."""

import json
import time
from pathlib import Path

from autopilot.loader import load_deployment_plan, load_slo
from autopilot.models.slo import (
    DEFAULT_P95_ITL_MS,
    DEFAULT_P95_TTFT_MS,
    SloConfig,
)
from autopilot.verifier.backend_adapter import get_backend_adapter
from autopilot.verifier.bench import (
    BenchResult,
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


def _verdict(
    summary: dict, slo: SloConfig | None, error_rate: float
) -> tuple[bool, list[str]]:
    """Compare measured p95s against the SLO; returns (pass, notes)."""
    notes: list[str] = []
    if error_rate > 0:
        notes.append(
            f"{summary['errors']}/{summary['requests']} requests errored — the verdict"
            " describes only the successful ones"
        )
        return False, notes
    if slo is None:
        notes.append(
            "no SLO supplied: reporting measurements only (defaults are"
            f" p95 TTFT ≤ {DEFAULT_P95_TTFT_MS:.0f}ms, p95 ITL ≤ {DEFAULT_P95_ITL_MS:.0f}ms)"
        )
        return True, notes
    ttft_ok = summary["p95_ttft_ms"] <= slo.constraints.p95_ttft_ms
    itl_ok = summary["p95_itl_ms"] <= slo.constraints.p95_itl_ms
    if not ttft_ok:
        notes.append(
            f"p95 TTFT {summary['p95_ttft_ms']:.0f}ms exceeds the SLO's"
            f" {slo.constraints.p95_ttft_ms:.0f}ms"
        )
    if not itl_ok:
        notes.append(
            f"p95 ITL {summary['p95_itl_ms']:.0f}ms exceeds the SLO's"
            f" {slo.constraints.p95_itl_ms:.0f}ms"
        )
    return ttft_ok and itl_ok, notes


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
) -> tuple[bool, str]:
    """Run the full loop and write the report; returns (passed, report text)."""
    plan = load_deployment_plan(plan_path)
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
        )
        kv_samples = [v for v in (scrape_kv_usage(u) for u in pool.base_urls) if v is not None]
        kv_usage = sum(kv_samples) / len(kv_samples) if kv_samples else None
    finally:
        pool.stop()

    summary = summarize(result)
    passed, verdict_notes = _verdict(summary, slo, result.error_count / max(1, len(result.samples)))

    metrics_path = output_dir / "verify_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "plan": str(plan_path),
                "model": str(model_path),
                "replicas": plan.replicas,
                "base_urls": pool.base_urls,
                "summary": summary,
                "kv_cache_usage_ratio": kv_usage,
                "verdict": "PASS" if passed else "FAIL",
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
        )
        telemetry_note = (
            f"\nTelemetry windows: {telemetry_path} ({windows_written} window(s) of"
            f" {telemetry_window_seconds:.0f}s; queue_depth and busy-slot samples from"
            f" {adapter.name} /metrics; gpu_utilization is the busy-slot ratio"
            " requests_processing / total parallel slots — the harness does not read"
            " a GPU compute utilization ratio, so treat 0.0 from an unsampled window"
            " as unknown; a window shorter than reconcile's 300s window will be"
            " merged into one record by reconcile)"
        )

    itls_all = [v for s in result.successful for v in s.itl_ms]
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
        f"- Verdict: **{'PASS' if passed else 'FAIL'}**",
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
        f"- p50 / p95 TTFT: {summary['p50_ttft_ms']:.0f}ms / {summary['p95_ttft_ms']:.0f}ms",
        f"- p50 / p95 ITL: {summary['p50_itl_ms']:.0f}ms / {summary['p95_itl_ms']:.0f}ms"
        f" ({len(itls_all)} token gaps across"
        f" {sum(s.output_tokens for s in result.successful)} generated tokens)",
        f"- Throughput: {summary['throughput_tps']:.1f} tok/s"
        f" ({summary['errors']} errored requests)",
        f"- KV cache usage at end of run:"
        f" {'n/a (metric unavailable)' if kv_usage is None else f'{kv_usage:.0%}'}",
        f"- Queue depth: {queue_line}",
        f"- Utilization (busy slots): {utilization_line}",
        "",
    ]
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
    return passed, report
