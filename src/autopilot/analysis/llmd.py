"""Read-only vLLM endpoint scrape for llm-d routing observations."""

from __future__ import annotations

import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from prometheus_client.parser import text_string_to_metric_families
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

from autopilot.analysis.routing import EndpointSnapshot
from autopilot.loader import load_yaml


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    pool: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    url: str
    ready: StrictBool | None = None
    readiness_observed_at: datetime | None = None

    @field_validator("url")
    @classmethod
    def valid_url(cls, value: str) -> str:
        parsed = urllib.parse.urlsplit(value)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment):
            raise ValueError("endpoint URL must be http(s), without credentials, query or fragment")
        return value

    @model_validator(mode="after")
    def valid_readiness(self) -> Target:
        if (self.ready is None) != (self.readiness_observed_at is None):
            raise ValueError("ready and readiness_observed_at must be supplied together")
        if self.readiness_observed_at and self.readiness_observed_at.utcoffset() is None:
            raise ValueError("readiness_observed_at requires a timezone")
        return self


class Inventory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    targets: list[Target] = Field(min_length=1)
    bearer_token_env: str | None = None
    timeout_seconds: float = Field(default=5, gt=0, le=60, allow_inf_nan=False)
    max_collection_seconds: float = Field(default=60, gt=0, le=300, allow_inf_nan=False)
    max_readiness_age_seconds: float = Field(default=60, gt=0, le=3600, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_targets(self) -> Inventory:
        ids = [(item.pool, item.endpoint) for item in self.targets]
        urls = [item.url for item in self.targets]
        if len(set(ids)) != len(ids) or len(set(urls)) != len(urls):
            raise ValueError("target identities and URLs must be unique")
        if self.bearer_token_env and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.bearer_token_env):
            raise ValueError("invalid bearer_token_env")
        return self


def load_inventory(path: str | Path) -> Inventory:
    return Inventory.model_validate(load_yaml(path))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "redirect refused", headers, fp)


_NAMES = {
    "vllm:num_requests_running": "active_requests",
    "vllm:num_requests_waiting": "queued_requests",
    "vllm:kv_cache_usage_perc": "kv_utilization",
}


def _parse_gauges(body: str) -> dict[str, int | float]:
    # Multiple engines/models cannot safely be treated as one endpoint. Do not
    # sum or average them, and require the same labels for every returned gauge.
    found: dict[str, list[tuple[dict[str, str], float]]] = {}
    for family in text_string_to_metric_families(body):
        if family.name not in _NAMES:
            continue
        if family.type != "gauge":
            return {}
        for sample in family.samples:
            if sample.name == family.name:
                found.setdefault(family.name, []).append((sample.labels, float(sample.value)))
    if any(len(values) != 1 for values in found.values()):
        return {}
    labels = [values[0][0] for values in found.values()]
    if labels and any(item != labels[0] for item in labels[1:]):
        return {}
    result: dict[str, int | float] = {}
    for name, values in found.items():
        value = values[0][1]
        if not math.isfinite(value) or value < 0:
            continue
        field = _NAMES[name]
        if field == "kv_utilization":
            if value <= 1:
                result[field] = value
        elif value.is_integer():
            result[field] = int(value)
    return result


def collect_llmd(inventory: Inventory) -> list[EndpointSnapshot]:
    token = None
    if inventory.bearer_token_env:
        token = os.environ.get(inventory.bearer_token_env)
        if not token or "\r" in token or "\n" in token:
            raise ValueError("configured bearer token is missing or invalid")
    opener = urllib.request.build_opener(_NoRedirect())
    started = datetime.now(UTC)
    scraped = []
    for target in inventory.targets:
        request = urllib.request.Request(target.url, headers={"Authorization": f"Bearer {token}"} if token else {})
        status = "ok"
        fields: dict[str, int | float] = {}
        try:
            with opener.open(request, timeout=inventory.timeout_seconds) as response:
                data = response.read(1_000_001)
            if len(data) > 1_000_000:
                raise ValueError("response too large")
            fields = _parse_gauges(data.decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError, UnicodeError):
            status = "failed"
        scraped.append((target, datetime.now(UTC), status, fields))
    finished = datetime.now(UTC)
    if (finished - started).total_seconds() > inventory.max_collection_seconds:
        raise ValueError("collection exceeded max_collection_seconds; retry with fewer targets")
    if finished <= started:
        raise ValueError("clock did not advance during collection")
    rows = []
    for target, scraped_at, status, fields in scraped:
        readiness_at = target.readiness_observed_at
        ready = target.ready
        if (status != "ok" or readiness_at is None
                or not 0 <= (finished - readiness_at).total_seconds() <= inventory.max_readiness_age_seconds):
            ready = None
        rows.append(EndpointSnapshot.model_validate({
            "pool": target.pool, "endpoint": target.endpoint, "ready": ready,
            "observed_at": finished, "window_start": started, "window_end": finished,
            "source_status": status, "source_scraped_at": scraped_at, **fields,
        }))
    return rows
