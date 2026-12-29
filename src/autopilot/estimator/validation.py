"""Compare recorded plans against independently supplied verification results."""

import json
import math
import statistics
from pathlib import Path
from typing import Annotated, Any

from pydantic import ConfigDict, Field, StringConstraints, ValidationError

from autopilot.loader import InputLoadError, _iter_jsonl, load_deployment_plan_document
from autopilot.models.base import StrictInputModel
from autopilot.models.profile import ProfilesConfig

_NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ValidationCase(StrictInputModel):
    """References to one recorded planning and verification pair."""

    model_config = ConfigDict(extra="forbid")

    plan: _NonEmpty
    verification_metrics: _NonEmpty
    dataset_id: _NonEmpty


class _Summary(StrictInputModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    requests: int = Field(ge=1)
    errors: int = Field(ge=0)
    p95_ttft_ms: float | None = Field(ge=0)
    p95_itl_ms: float | None = Field(ge=0)


def _read_summary(path: Path) -> tuple[_Summary, str | None]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or not isinstance(data.get("summary"), dict):
            raise ValueError("expected a verify_metrics.json object with summary")
        summary = _Summary.model_validate(data["summary"])
        if summary.errors >= summary.requests:
            raise ValueError("verification must contain successful requests")
        recorded_plan = data.get("plan")
        if recorded_plan is not None and not isinstance(recorded_plan, str):
            raise ValueError("plan must be a path string")
        return summary, recorded_plan
    except (OSError, UnicodeDecodeError, ValueError, ValidationError) as exc:
        raise InputLoadError(f"cannot read verification metrics {path}: {exc}") from exc


def _case_error(predicted: float, observed: float | None) -> dict | None:
    if observed is None:
        return None
    relative = (predicted - observed) / observed if observed > 0 else None
    if relative is not None and not math.isfinite(relative):
        relative = None
    return {
        "predicted_ms": predicted,
        "observed_ms": observed,
        "absolute_error_ms": abs(predicted - observed),
        "relative_error": relative,
        "underestimated": predicted < observed,
    }


def validation_report(
    profiles: ProfilesConfig, cases_path: str | Path
) -> dict:
    """Compare plans and measurements while exposing unverifiable assumptions."""
    path = Path(cases_path)
    calibration_ids = {
        p.measurement.dataset_id
        for p in profiles.profiles
        if p.measurement is not None and p.measurement.dataset_id is not None
    }
    scope_complete = all(
        p.measurement is not None and p.measurement.dataset_id is not None
        for p in profiles.profiles
    )
    records = _iter_jsonl(path)
    if not records:
        raise InputLoadError(f"validation file is empty: {path}")

    results: list[dict[str, Any]] = []
    for line, raw in records:
        try:
            case = ValidationCase.model_validate(raw)
        except ValidationError as exc:
            raise InputLoadError(f"invalid validation case: {path}:{line}: {exc}") from exc
        if case.dataset_id in calibration_ids:
            raise InputLoadError(
                f"validation dataset {case.dataset_id!r} in {path}:{line} "
                "is also declared in the profile measurements"
            )
        plan_path = path.parent / case.plan
        metrics_path = path.parent / case.verification_metrics
        plan, document, _ = load_deployment_plan_document(plan_path)
        if not all(
            name in document and getattr(plan, name) > 0
            for name in ("estimated_p95_ttft_ms", "estimated_p95_itl_ms")
        ):
            raise InputLoadError(f"plan lacks positive recorded latency estimates: {plan_path}")
        summary, recorded_plan = _read_summary(metrics_path)
        results.append(
            {
                "dataset_id": case.dataset_id,
                "plan": case.plan,
                "verification_metrics": case.verification_metrics,
                "verification_recorded_plan": recorded_plan,
                "configuration": {
                    "gpu_type": plan.gpu_type,
                    "model": (
                        plan.profile_provenance.planned_model if plan.profile_provenance else None
                    ),
                    "backend": plan.backend,
                    "backend_version_requirement": (
                        plan.profile_provenance.backend_version_requirement
                        if plan.profile_provenance else None
                    ),
                    "precision": plan.precision,
                    "kv_cache_dtype": plan.kv_cache_dtype,
                    "tp": plan.tensor_parallel,
                    "pp": plan.pipeline_parallel,
                    "replicas": plan.replicas,
                },
                "profile_source": (
                    plan.profile_provenance.source if plan.profile_provenance else None
                ),
                "requests": summary.requests,
                "errors": summary.errors,
                "ttft": _case_error(plan.estimated_p95_ttft_ms, summary.p95_ttft_ms),
                "itl": _case_error(plan.estimated_p95_itl_ms, summary.p95_itl_ms),
            }
        )

    aggregates = _aggregate_errors(results)
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for result in results:
        config = result["configuration"]
        key = tuple(config[name] for name in (
            "gpu_type", "model", "backend", "backend_version_requirement",
            "precision", "kv_cache_dtype", "tp", "pp", "replicas"
        ))
        groups.setdefault(key, []).append(result)
    per_configuration = [
        {"configuration": group[0]["configuration"], "aggregates": _aggregate_errors(group)}
        for group in groups.values()
    ]
    return {
        "cases": results,
        "aggregates": aggregates,
        "per_configuration": per_configuration,
        "dataset_independence": (
            "declared distinct" if scope_complete else "unverified; profile dataset IDs missing"
        ),
        "limitations": (
            "Dataset IDs are supplied by the user. The association between plan, "
            "metrics, hardware, and workload is not independently verified. Latencies "
            "describe successful requests; ITL can be based on stream chunks. These "
            "case-level errors are not a statistical confidence interval."
        ),
    }



def _aggregate_errors(results: list[dict[str, Any]]) -> dict:
    aggregates = {}
    for name in ("ttft", "itl"):
        valid = [result[name] for result in results if result[name] is not None]
        relative = [abs(r["relative_error"]) for r in valid if r["relative_error"] is not None]
        aggregates[name] = {
            "cases": len(valid),
            "underestimated_cases": sum(r["underestimated"] for r in valid),
            "mean_absolute_relative_error": statistics.mean(relative) if relative else None,
        }
    return aggregates
