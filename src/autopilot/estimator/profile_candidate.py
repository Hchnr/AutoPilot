"""Extract review-only calibration evidence from a verification run."""

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import ConfigDict, Field, ValidationError

from autopilot.loader import InputLoadError, load_deployment_plan_document
from autopilot.models.base import StrictInputModel


class _Summary(StrictInputModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False, strict=True)

    requests: int = Field(ge=0)
    errors: int = Field(ge=0)
    wall_seconds: float | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    throughput_tps: float | None = Field(default=None, ge=0)
    p50_ttft_ms: float | None = Field(default=None, ge=0)
    p95_ttft_ms: float | None = Field(default=None, ge=0)
    p50_itl_ms: float | None = Field(default=None, ge=0)
    p95_itl_ms: float | None = Field(default=None, ge=0)


class _Context(StrictInputModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False, strict=True)

    plan_sha256: str | None = None
    started_at: str | None = None
    concurrency: int | None = Field(default=None, ge=1)
    max_tokens_per_request: int | None = Field(default=None, ge=1)
    workload_mode: str | None = None
    runtime_version: str | None = None
    ttft_sample_count: int | None = Field(default=None, ge=0)
    itl_sample_count: int | None = Field(default=None, ge=0)
    itl_method: str | None = None
    throughput_method: str | None = None


def candidate_report(plan_path: str | Path, metrics_path: str | Path) -> dict[str, Any]:
    """Return evidence, never an automatically importable RuntimeProfile."""
    plan, _, plan_bytes = load_deployment_plan_document(plan_path)
    digest = hashlib.sha256(plan_bytes).hexdigest()
    metrics_path = Path(metrics_path)
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
        if not isinstance(metrics, dict) or not isinstance(metrics.get("summary"), dict):
            raise ValueError("expected a verification metrics object with summary")
        summary = _Summary.model_validate(metrics["summary"])
        raw_context = metrics.get("measurement_context")
        if raw_context is not None and not isinstance(raw_context, dict):
            raise ValueError("measurement_context must be an object")
        context = _Context.model_validate(raw_context or {})
        if summary.errors > summary.requests:
            raise ValueError("errors exceed requests")
        if context.plan_sha256 is not None and context.plan_sha256 != digest:
            raise ValueError("verification plan SHA256 does not match supplied plan")
        if context.ttft_sample_count is not None and context.ttft_sample_count > summary.requests - summary.errors:
            raise ValueError("TTFT sample count exceeds successful requests")
    except (OSError, UnicodeDecodeError, ValueError, ValidationError) as exc:
        raise InputLoadError(f"cannot read verification metrics {metrics_path}: {exc}") from exc

    missing = []
    for name, reason in (
        ("maximum_prefill_tokens_per_second", "The verify run does not measure peak prefill throughput."),
        ("maximum_decode_tokens_per_second", "Observed aggregate output throughput is not peak decode capacity."),
        ("base_ttft_ms", "Observed percentiles under load are not an isolated baseline TTFT."),
        ("base_itl_ms", "Observed percentiles under load are not an isolated baseline ITL."),
    ):
        missing.append({"field": name, "reason": reason})
    missing_measurements = [
        name for name, value in (
            ("runtime_version", context.runtime_version),
            ("started_at", context.started_at),
            ("concurrency", context.concurrency),
            ("max_tokens_per_request", context.max_tokens_per_request),
            ("workload_mode", context.workload_mode),
            ("ttft_sample_count", context.ttft_sample_count),
            ("itl_sample_count", context.itl_sample_count),
            ("output_tokens", summary.output_tokens),
            ("throughput_tps", summary.throughput_tps),
            ("p50_ttft_ms", summary.p50_ttft_ms),
            ("p95_ttft_ms", summary.p95_ttft_ms),
            ("p50_itl_ms", summary.p50_itl_ms),
            ("p95_itl_ms", summary.p95_itl_ms),
            ("input_token_counts", None),
            ("dataset_id", None),
            ("runtime_memory_overhead_gb", None),
        ) if value is None
    ]
    return {
        "kind": "profile_candidate_evidence",
        "status": "review_required",
        "importable_profile": False,
        "provenance": {
            "plan": str(plan_path), "plan_sha256": digest,
            "verification_metrics": str(metrics_path),
            "verification_recorded_plan": metrics.get("plan"),
            "plan_association": "matching_sha256" if context.plan_sha256 else "unverified",
            "runtime_version": context.runtime_version,
            "started_at": context.started_at,
        },
        "declared_plan_configuration": {
            "gpu_type": plan.gpu_type, "backend": plan.backend,
            "precision": plan.precision, "tp": plan.tensor_parallel,
            "pp": plan.pipeline_parallel, "kv_cache_dtype": plan.kv_cache_dtype,
            "replicas": plan.replicas,
        },
        "unmapped_plan_fields": metrics.get("unmapped_plan_fields"),
        "observed": {
            "requests": summary.requests, "errors": summary.errors,
            "successful_requests": summary.requests - summary.errors,
            "wall_seconds": summary.wall_seconds, "output_tokens": summary.output_tokens,
            "throughput_tps": summary.throughput_tps,
            "throughput_method": context.throughput_method or "unverified_legacy_semantics",
            "p50_ttft_ms": summary.p50_ttft_ms, "p95_ttft_ms": summary.p95_ttft_ms,
            "ttft_sample_count": context.ttft_sample_count,
            "p50_itl_ms": summary.p50_itl_ms, "p95_itl_ms": summary.p95_itl_ms,
            "itl_sample_count": context.itl_sample_count,
            "itl_method": context.itl_method or "unverified_legacy_semantics",
            "concurrency": context.concurrency,
            "max_tokens_per_request": context.max_tokens_per_request,
            "workload_mode": context.workload_mode,
        },
        "missing_required_profile_fields": missing,
        "missing_measurements": missing_measurements,
        "sample_gaps": [
            name for name, count in (
                ("successful_requests", summary.requests - summary.errors),
                ("ttft_samples", context.ttft_sample_count),
                ("itl_samples", context.itl_sample_count),
            ) if count is None or count == 0
        ],
        "limitations": [
            "Plan configuration is declared, not independently verified hardware or runtime settings.",
            "Runtime version is not detected by verify; a version requirement is not an observed version.",
            "Aggregate throughput includes all replicas and failed requests in the wall time; latency describes successful requests.",
            "Review workload, sample counts, and measurement semantics before calibration; no confidence interval is inferred.",
            "Runtime memory overhead is not measured; the profile schema default is an assumption, not a measurement.",
        ],
    }
