"""Evaluate request-level service objectives from completed request records."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field, ValidationError

from autopilot.models.base import StrictInputModel


class RequestOutcome(StrictInputModel):
    """One request, with latency measurements in milliseconds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    status: Literal["success", "error", "timeout", "cancelled", "rejected"]
    group: str = Field(default="default", min_length=1)
    ttft_ms: float | None = Field(default=None, ge=0)
    itl_p95_ms: float | None = Field(default=None, ge=0)
    e2e_ms: float | None = Field(default=None, ge=0)


def load_request_outcomes(path: str | Path) -> list[RequestOutcome]:
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                records.append(RequestOutcome.model_validate(value))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid request outcome: {exc}") from exc
    if not records:
        raise ValueError(f"{path}: no request outcomes")
    return records


def evaluate_goodput(
    records: list[RequestOutcome],
    *,
    ttft_limit_ms: float,
    itl_limit_ms: float,
    e2e_limit_ms: float | None = None,
    duration_seconds: float | None = None,
    hourly_cost: float | None = None,
) -> dict:
    """Report requests satisfying all configured thresholds and unknown outcomes."""
    limits = {"ttft_ms": ttft_limit_ms, "itl_p95_ms": itl_limit_ms}
    if e2e_limit_ms is not None:
        limits["e2e_ms"] = e2e_limit_ms
    if any(not math.isfinite(value) or value <= 0 for value in limits.values()):
        raise ValueError("latency thresholds must be finite and positive")
    if duration_seconds is not None and (
        not math.isfinite(duration_seconds) or duration_seconds <= 0
    ):
        raise ValueError("duration_seconds must be finite and positive")
    if hourly_cost is not None and (
        not math.isfinite(hourly_cost) or hourly_cost < 0 or duration_seconds is None
    ):
        raise ValueError("hourly_cost must be finite and non-negative and requires duration_seconds")
    if not records:
        raise ValueError("at least one request outcome is required")

    def counts() -> dict[str, int]:
        return {"requests": 0, "satisfied": 0, "violated": 0, "inconclusive": 0}

    total = counts()
    groups: dict[str, dict[str, int]] = {}
    statuses = {name: 0 for name in ("success", "error", "timeout", "cancelled", "rejected")}
    for record in records:
        statuses[record.status] += 1
        group = groups.setdefault(record.group, counts())
        measurements = [(getattr(record, name), limit) for name, limit in limits.items()]
        if record.status != "success" or any(
            value is not None and value > limit for value, limit in measurements
        ):
            outcome = "violated"
        elif any(value is None for value, _ in measurements):
            outcome = "inconclusive"
        else:
            outcome = "satisfied"
        for summary in (total, group):
            summary["requests"] += 1
            summary[outcome] += 1

    def format_summary(summary: dict[str, int]) -> dict:
        n = summary["requests"]
        result = {
            **summary,
            "attainment_lower_bound": summary["satisfied"] / n,
            "attainment_upper_bound": (summary["satisfied"] + summary["inconclusive"]) / n,
        }
        if duration_seconds is not None:
            result["goodput_requests_per_second"] = summary["satisfied"] / duration_seconds
        return result

    result = {
        "thresholds_ms": limits,
        "duration_seconds": duration_seconds,
        "status_counts": statuses,
        "overall": format_summary(total),
        "groups": {name: format_summary(group) for name, group in sorted(groups.items())},
    }
    if hourly_cost is not None and duration_seconds is not None:
        cost = hourly_cost * duration_seconds / 3600
        result["estimated_cost"] = cost
        result["cost_per_1000_satisfied_requests"] = (
            cost * 1000 / total["satisfied"] if total["satisfied"] else None
        )
    return result
