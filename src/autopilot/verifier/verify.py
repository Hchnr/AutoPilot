"""Orchestrate the local verification loop: map plan → launch → load → judge."""

import json
from pathlib import Path

from autopilot.loader import load_deployment_plan, load_slo
from autopilot.models.slo import (
    DEFAULT_P95_ITL_MS,
    DEFAULT_P95_TTFT_MS,
    SloConfig,
)
from autopilot.verifier.bench import (
    BenchResult,
    run_benchmark,
    scrape_kv_usage,
    summarize,
    write_telemetry,
)
from autopilot.verifier.plan_mapper import map_plan
from autopilot.verifier.server import ServerHandle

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
    binary: str,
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
    telemetry_window_seconds: float = 10.0,
) -> tuple[bool, str]:
    """Run the full loop and write the report; returns (passed, report text)."""
    plan = load_deployment_plan(plan_path)
    mapping = map_plan(plan, model_path=Path(model_path), port=port, ngl=ngl)
    server = ServerHandle(binary, mapping.args, ready_timeout=ready_timeout)
    output_dir.mkdir(parents=True, exist_ok=True)
    slo = _load_slo_optional(slo_path)

    server.start()
    try:
        server.wait_ready()
        result: BenchResult = run_benchmark(
            server.base_url,
            prompt=prompt,
            max_tokens=max_tokens,
            requests=requests,
            concurrency=concurrency,
        )
        kv_usage = scrape_kv_usage(server.base_url)
    finally:
        server.stop()

    summary = summarize(result)
    passed, verdict_notes = _verdict(summary, slo, result.error_count / max(1, len(result.samples)))

    metrics_path = output_dir / "verify_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "plan": str(plan_path),
                "model": str(model_path),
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
    if emit_telemetry:
        telemetry_path = output_dir / "telemetry.jsonl"
        write_telemetry(
            summary, kv_usage, telemetry_path, window_seconds=telemetry_window_seconds
        )
        telemetry_note = (
            f"\nTelemetry windows: {telemetry_path} (gpu_utilization is a placeholder 0.0 —"
            " llama.cpp does not expose a GPU utilization ratio; do not feed these"
            " windows to reconcile for utilization-driven decisions without knowing this)"
        )

    itls_all = [v for s in result.successful for v in s.itl_ms]
    lines = [
        "# Local Verification Report",
        "",
        f"- Verdict: **{'PASS' if passed else 'FAIL'}**",
        f"- Plan: `{plan_path}` (backend `{plan.backend}`, replicas {plan.replicas},"
        f" max_num_seqs {plan.max_num_seqs})",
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
        "",
    ]
    if verdict_notes:
        lines += ["## Verdict Notes", ""] + [f"- {n}" for n in verdict_notes] + [""]
    lines += [
        "## Unverified Assumptions",
        "",
        "Plan decisions this local run could NOT exercise (llama.cpp's limits):",
        "",
    ]
    lines += [f"- `{f}`: {r}" for f, r in mapping.unmapped] or ["- (none)"]
    lines += ["", f"Raw measurements: `{metrics_path}`{telemetry_note}", ""]
    report = "\n".join(lines)
    (output_dir / "verify_report.md").write_text(report, encoding="utf-8")
    return passed, report
