"""Read-only analysis of endpoint load, cache locality and service quality."""

from __future__ import annotations

import json
import math
from collections import defaultdict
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

from autopilot.models.base import StrictInputModel


class EndpointSnapshot(StrictInputModel):
    """One endpoint's gauges and already-computed counters for one interval.

    Counter fields are increments in [window_start, window_end), not raw
    process counters. The producer must detect counter resets before computing
    deltas; a delta unavailable after a reset is represented by null.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    pool: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    endpoint: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    observed_at: datetime
    window_start: datetime
    window_end: datetime
    ready: bool | None
    source_status: Literal["provided", "ok", "failed"] = "provided"
    source_scraped_at: datetime | None = None
    active_requests: int | None = Field(default=None, ge=0)
    queued_requests: int | None = Field(default=None, ge=0)
    kv_utilization: float | None = Field(default=None, ge=0, le=1)
    prefix_lookups_delta: int | None = Field(default=None, ge=0)
    prefix_hits_delta: int | None = Field(default=None, ge=0)
    completed_requests_delta: int | None = Field(default=None, ge=0)
    failed_requests_delta: int | None = Field(default=None, ge=0)
    p95_ttft_ms: float | None = Field(default=None, ge=0)

    @field_validator("ready", mode="before")
    @classmethod
    def strict_readiness(cls, value: object) -> object:
        if value is not None and not isinstance(value, bool):
            raise ValueError("ready must be a boolean or null")
        return value

    @field_validator("observed_at", "window_start", "window_end", "source_scraped_at", mode="before")
    @classmethod
    def iso_timestamp_only(cls, value: object) -> object:
        if value is None or isinstance(value, datetime):
            return value
        if not isinstance(value, str):
            raise ValueError("timestamps must be ISO 8601 strings with a timezone")
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("timestamps must be ISO 8601 strings with a timezone") from exc

    @field_validator("observed_at", "window_start", "window_end", "source_scraped_at")
    @classmethod
    def timezone_required(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamps must include a timezone")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_window(self) -> EndpointSnapshot:
        if self.window_start >= self.window_end or self.window_end > self.observed_at:
            raise ValueError("require window_start < window_end <= observed_at")
        if self.source_scraped_at and not self.window_start <= self.source_scraped_at <= self.observed_at:
            raise ValueError("source_scraped_at must fall within the collection interval")
        if self.source_status == "failed" and self.ready is not None:
            raise ValueError("failed source readiness must be null")
        for numerator, denominator in (
            (self.prefix_hits_delta, self.prefix_lookups_delta),
            (self.failed_requests_delta, self.completed_requests_delta),
        ):
            if numerator is not None and denominator is not None and numerator > denominator:
                raise ValueError("hits/failures cannot exceed their corresponding totals")
        return self


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def load_snapshots(path: str | Path) -> list[EndpointSnapshot]:
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_object)
                records.append(EndpointSnapshot.model_validate(row))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid snapshot: {exc}") from exc
    if not records:
        raise ValueError(f"{path}: no endpoint snapshots")
    return records


def analyze_routing(
    records: list[EndpointSnapshot],
    *,
    as_of: datetime,
    max_age_seconds: float = 300,
    imbalance_ratio: float = 0.5,
    minimum_load: int = 10,
) -> dict:
    """Summarize fresh ready endpoints and disclose incomplete observations."""
    if not records:
        raise ValueError("at least one endpoint snapshot is required")
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must include a timezone")
    if not math.isfinite(max_age_seconds) or max_age_seconds <= 0:
        raise ValueError("max_age_seconds must be finite and positive")
    if not math.isfinite(imbalance_ratio) or not 0 <= imbalance_ratio <= 1:
        raise ValueError("imbalance_ratio must be finite and in [0, 1]")
    if isinstance(minimum_load, bool) or not isinstance(minimum_load, int) or minimum_load < 1:
        raise ValueError("minimum_load must be a positive integer")

    as_of = as_of.astimezone(UTC)
    pools: dict[str, list[EndpointSnapshot]] = defaultdict(list)
    identities: set[tuple[str, str]] = set()
    for record in records:
        identity = (record.pool, record.endpoint)
        if identity in identities:
            raise ValueError(f"duplicate endpoint {record.endpoint!r} in pool {record.pool!r}")
        identities.add(identity)
        pools[record.pool].append(record)

    result = {
        pool: _analyze_pool(items, as_of, max_age_seconds, imbalance_ratio, minimum_load)
        for pool, items in sorted(pools.items())
    }
    return {
        "as_of": as_of.isoformat(),
        "max_age_seconds": max_age_seconds,
        "scope": "read-only snapshot analysis",
        "pools": result,
    }


def _analyze_pool(
    items: list[EndpointSnapshot],
    as_of: datetime,
    max_age_seconds: float,
    imbalance_ratio: float,
    minimum_load: int,
) -> dict:
    future = [item for item in items if item.observed_at > as_of]
    stale = [
        item for item in items
        if item.observed_at <= as_of
        and (as_of - (item.source_scraped_at or item.window_end)).total_seconds() > max_age_seconds
    ]
    fresh = [item for item in items if item not in future and item not in stale]
    ready = [item for item in fresh if item.ready is True]
    unknown_ready = [item for item in fresh if item.ready is None]
    windows = {(item.window_start, item.window_end) for item in ready}
    aligned = len(windows) == 1
    fields = (
        "active_requests", "queued_requests", "kv_utilization",
        "prefix_lookups_delta", "prefix_hits_delta",
        "completed_requests_delta", "failed_requests_delta", "p95_ttft_ms",
    )
    coverage = {
        field: {
            "available": sum(getattr(item, field) is not None for item in ready),
            "expected": len(ready),
        }
        for field in fields
    }

    def complete(*names: str) -> bool:
        return bool(ready) and not stale and not future and not unknown_ready and aligned and all(
            coverage[name]["available"] == len(ready) for name in names
        )

    def distribution(name: str) -> dict | None:
        if not complete(name):
            return None
        values = [getattr(item, name) for item in ready]
        return {"min": min(values), "max": max(values), "sum": sum(values)}

    def ratio(numerator: str, denominator: str) -> dict | None:
        if not complete(numerator, denominator):
            return None
        num = sum(getattr(item, numerator) for item in ready)
        den = sum(getattr(item, denominator) for item in ready)
        return {"numerator": num, "denominator": den, "ratio": num / den if den else None}

    load = distribution("active_requests")
    queued = distribution("queued_requests")
    kv = distribution("kv_utilization")
    ttft = distribution("p95_ttft_ms")
    recommendations = []
    if unknown_ready:
        recommendations.append({
            "code": "verify_endpoint_readiness",
            "message": "Obtain fresh endpoint readiness before evaluating the whole pool.",
        })
    if future or stale:
        recommendations.append({
            "code": "refresh_snapshots",
            "message": "Refresh stale or future-dated endpoint observations before evaluating the whole pool.",
        })
    if not aligned and ready:
        recommendations.append({
            "code": "align_windows",
            "message": "Collect endpoint measurements for a common interval before aggregating counters or loads.",
        })
    if not ready:
        recommendations.append({
            "code": "no_fresh_ready_endpoints",
            "message": "No fresh ready endpoint is visible; inspect discovery and readiness.",
        })
    if load and len(ready) > 1 and load["max"] >= minimum_load:
        ratio_value = (load["max"] - load["min"]) / load["max"]
        if ratio_value >= imbalance_ratio:
            recommendations.append({
                "code": "investigate_load_skew",
                "message": "Inspect endpoint routing, request mix, and cache locality for load skew.",
                "relative_spread": ratio_value,
            })
    if any(coverage[field]["available"] < len(ready) for field in fields):
        recommendations.append({
            "code": "complete_endpoint_metrics",
            "message": "Collect missing endpoint metrics before drawing fleet-wide conclusions.",
        })
    return {
        "observed_endpoints": len(items),
        "fresh_endpoints": len(fresh),
        "fresh_ready_endpoints": len(ready),
        "fresh_not_ready_endpoints": sum(item.ready is False for item in fresh),
        "fresh_unknown_ready_endpoints": sorted(item.endpoint for item in unknown_ready),
        "failed_source_endpoints": sorted(item.endpoint for item in items if item.source_status == "failed"),
        "stale_endpoints": sorted(item.endpoint for item in stale),
        "future_endpoints": sorted(item.endpoint for item in future),
        "aligned_windows": aligned if ready else None,
        "window_start": next(iter(windows))[0].isoformat() if aligned else None,
        "window_end": next(iter(windows))[1].isoformat() if aligned else None,
        "metric_coverage": coverage,
        "active_requests": load,
        "queued_requests": queued,
        "kv_utilization": {"min": kv["min"], "max": kv["max"]} if kv else None,
        "prefix_hit_rate": ratio("prefix_hits_delta", "prefix_lookups_delta"),
        "request_failure_rate": ratio("failed_requests_delta", "completed_requests_delta"),
        "endpoint_p95_ttft_ms": {"min": ttft["min"], "max": ttft["max"]} if ttft else None,
        "recommendations": recommendations,
    }
