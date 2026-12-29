"""Offline per-tenant demand, routing and request-level SLO observations."""

from __future__ import annotations

import json
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from autopilot.analysis.goodput import RequestOutcome, evaluate_goodput
from autopilot.loader import load_yaml
from autopilot.models.base import StrictInputModel

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _timestamp(value: object) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise ValueError("timestamp must be ISO 8601 with timezone")
    if parsed.utcoffset() is None:
        raise ValueError("timestamp requires a timezone")
    return parsed.astimezone(UTC)


class TenantSLO(StrictInputModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    tenant: Name
    ttft_limit_ms: float = Field(gt=0)
    itl_limit_ms: float = Field(gt=0)
    attainment_target: float = Field(gt=0, le=1)


class Observation(StrictInputModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    window_start: datetime
    window_end: datetime
    observed_until: datetime
    minimum_requests: int = Field(default=20, ge=1)
    tenants: list[TenantSLO] = Field(min_length=1)

    @field_validator("window_start", "window_end", "observed_until", mode="before")
    @classmethod
    def timestamp(cls, value: object) -> datetime:
        return _timestamp(value)

    @model_validator(mode="after")
    def valid_window(self) -> Observation:
        if not self.window_start < self.window_end <= self.observed_until:
            raise ValueError("require window_start < window_end <= observed_until")
        names = [item.tenant for item in self.tenants]
        if len(names) != len(set(names)):
            raise ValueError("tenant names must be unique")
        return self


class TenantRequest(StrictInputModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    request_id: Name
    tenant: Name
    received_at: datetime
    completed_at: datetime | None = None
    status: Literal["success", "error", "timeout", "cancelled", "rejected", "pending"]
    pool: Name | None = None
    endpoint: Name | None = None
    ttft_ms: float | None = Field(default=None, ge=0)
    ttft_quality: Literal["measured", "first_content_proxy", "missing"] = "missing"
    itl_p95_ms: float | None = Field(default=None, ge=0)
    itl_quality: Literal["measured", "chunk_proxy", "missing"] = "missing"

    @field_validator("received_at", "completed_at", mode="before")
    @classmethod
    def timestamp(cls, value: object) -> datetime | None:
        return None if value is None else _timestamp(value)

    @model_validator(mode="after")
    def valid_request(self) -> TenantRequest:
        if self.endpoint and not self.pool:
            raise ValueError("endpoint requires pool")
        if (self.status == "pending") != (self.completed_at is None):
            raise ValueError("pending requests must omit completed_at; completed requests require it")
        if self.completed_at and self.completed_at < self.received_at:
            raise ValueError("completed_at cannot precede received_at")
        return self


def load_observation(path: str | Path) -> Observation:
    return Observation.model_validate(load_yaml(path))


def load_tenant_requests(path: str | Path) -> list[TenantRequest]:
    records = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                records.append(TenantRequest.model_validate(json.loads(line, object_pairs_hook=_unique_object)))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid request: {exc}") from exc
    return records


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def analyze_tenants(config: Observation, requests: list[TenantRequest]) -> dict:
    """Analyze observed arrivals, with a common completion cutoff and explicit SLOs."""
    names = {item.tenant for item in config.tenants}
    grouped: dict[str, list[TenantRequest]] = {name: [] for name in names}
    request_ids: set[str] = set()
    for request in requests:
        if request.request_id in request_ids:
            raise ValueError(f"duplicate request_id {request.request_id!r}")
        request_ids.add(request.request_id)
        if request.tenant not in names:
            raise ValueError(f"no SLO configured for tenant {request.tenant!r}")
        if not config.window_start <= request.received_at < config.window_end:
            raise ValueError(f"request {request.request_id!r} is outside the arrival window")
        if request.completed_at and request.completed_at > config.observed_until:
            raise ValueError(f"request {request.request_id!r} completes after observed_until")
        grouped[request.tenant].append(request)

    groups = {}
    exact_attainment = []
    for slo in sorted(config.tenants, key=lambda item: item.tenant):
        rows = grouped[slo.tenant]
        terminal = [row for row in rows if row.status != "pending"]
        pending = len(rows) - len(terminal)
        evaluated = None
        if terminal:
            outcomes = [RequestOutcome.model_validate({
                "status": row.status, "group": slo.tenant,
                "ttft_ms": row.ttft_ms if row.ttft_quality == "measured" else None,
                "itl_p95_ms": row.itl_p95_ms if row.itl_quality == "measured" else None,
            }) for row in terminal]
            evaluated = evaluate_goodput(outcomes, ttft_limit_ms=slo.ttft_limit_ms,
                                         itl_limit_ms=slo.itl_limit_ms)["overall"]
        satisfied = evaluated["satisfied"] if evaluated else 0
        violated = evaluated["violated"] if evaluated else 0
        inconclusive = (evaluated["inconclusive"] if evaluated else 0) + pending
        count = len(rows)
        lower = satisfied / count if count else None
        upper = (satisfied + inconclusive) / count if count else None
        objective = "unknown"
        if count >= config.minimum_requests:
            if lower is not None and lower >= slo.attainment_target:
                objective = "met"
            elif upper is not None and upper < slo.attainment_target:
                objective = "not_met"
        if count >= config.minimum_requests and not inconclusive and lower is not None:
            exact_attainment.append(lower)
        pools = Counter(row.pool for row in rows if row.pool is not None)
        endpoints = Counter((row.pool, row.endpoint) for row in rows if row.endpoint is not None)
        groups[slo.tenant] = {
            "requests": count, "satisfied": satisfied, "violated": violated,
            "inconclusive": inconclusive, "pending": pending,
            "status_counts": dict(sorted(Counter(row.status for row in rows).items())),
            "ttft_limit_ms": slo.ttft_limit_ms, "itl_limit_ms": slo.itl_limit_ms,
            "attainment_lower_bound": lower, "attainment_upper_bound": upper,
            "attainment_target": slo.attainment_target, "objective": objective,
            "sample_sufficient": count >= config.minimum_requests,
            "unknown_pool_requests": sum(row.pool is None for row in rows),
            "unknown_endpoint_requests": sum(row.endpoint is None for row in rows),
            "pools": dict(sorted(pools.items())),
            "endpoints": [
                {"pool": pool, "endpoint": endpoint, "requests": count}
                for (pool, endpoint), count in sorted(endpoints.items())
            ],
        }
    fairness = None
    if len(exact_attainment) == len(config.tenants) and len(exact_attainment) >= 2:
        squares = sum(value * value for value in exact_attainment)
        if squares > 0:
            fairness = sum(exact_attainment) ** 2 / (len(exact_attainment) * squares)
            fairness = min(1.0, fairness) if math.isfinite(fairness) else None
    return {
        "scope": "offline observed requests; completeness and gateway configuration unverified",
        "window_start": config.window_start.isoformat(),
        "window_end": config.window_end.isoformat(),
        "observed_until": config.observed_until.isoformat(),
        "minimum_requests": config.minimum_requests,
        "tenants": groups,
        "attainment_equality_jain_index": fairness,
    }
