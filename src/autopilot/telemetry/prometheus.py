"""Collect fully qualified telemetry windows from Prometheus.

Queries are configured explicitly so metric names and labels stay tied to the
deployed runtime. All queries return one numeric value for a single service.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from autopilot.loader import load_yaml
from autopilot.models.telemetry import TelemetryRecord


class PrometheusError(ValueError):
    """A query or telemetry quality check failed."""


class MetricQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    value: str = Field(min_length=1)
    # An instant vector query yielding the oldest raw source sample timestamp.
    source_timestamp: str = Field(min_length=1)
    source_samples: str = Field(min_length=1)


class HistogramQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    # A vector of per-instance histogram bucket rates, retaining the le label.
    bucket_rates: str = Field(min_length=1)
    sample_count: str = Field(min_length=1)
    source_timestamp: str = Field(min_length=1)
    source_samples: str = Field(min_length=1)


class Queries(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_rate: MetricQuery
    queue_depth: MetricQuery
    gpu_utilization: MetricQuery
    kv_cache_utilization: MetricQuery
    oom_count: MetricQuery
    error_rate: MetricQuery
    p95_ttft_ms: HistogramQuery
    p95_itl_ms: HistogramQuery


class PrometheusConnection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    timeout_seconds: float = Field(default=10, gt=0, le=120, allow_inf_nan=False)
    bearer_token_env: str | None = None


class PrometheusConfig(PrometheusConnection):
    window_seconds: int = Field(default=300, ge=1)
    windows: int = Field(default=5, ge=1, le=100)
    max_source_age_seconds: int = Field(default=60, ge=1)
    min_latency_samples: int = Field(default=20, ge=1)
    min_source_samples: int = Field(default=2, ge=1)
    queries: Queries


def load_config(path: str | Path) -> PrometheusConfig:
    try:
        config = PrometheusConfig.model_validate(load_yaml(path))
    except ValidationError as exc:
        raise PrometheusError(f"invalid Prometheus configuration: {exc}") from exc
    validate_connection(config)
    for name in type(config.queries).model_fields:
        query = getattr(config.queries, name)
        if "[{{window}}]" not in query.source_samples:
            raise PrometheusError(
                f"{name}.source_samples must use [{{{{window}}}}] for the observation range"
            )
    for name in ("p95_ttft_ms", "p95_itl_ms"):
        query = getattr(config.queries, name)
        if "histogram_quantile" in query.bucket_rates.lower():
            raise PrometheusError(
                f"{name}.bucket_rates must retain raw le buckets; "
                "the collector aggregates buckets before calculating the quantile"
            )
        for field in ("bucket_rates", "sample_count"):
            expression = getattr(query, field)
            if "[{{window}}]" not in expression:
                raise PrometheusError(
                    f"{name}.{field} must use [{{{{window}}}}] for the observation range"
                )
        if not re.search(r"\b(?:rate|increase)\s*\(", query.bucket_rates):
            raise PrometheusError(
                f"{name}.bucket_rates must calculate rates or increases per raw histogram bucket"
            )
    return config



def validate_connection(config: PrometheusConnection) -> None:
    parsed = urllib.parse.urlsplit(config.url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise PrometheusError("Prometheus url must be an http(s) URL without credentials, query, or fragment")
    if config.bearer_token_env is not None and not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*", config.bearer_token_env
    ):
        raise PrometheusError("bearer_token_env must be an environment variable name")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise PrometheusError("Prometheus redirects are not supported")


class PrometheusClient:
    def __init__(self, config: PrometheusConnection):
        validate_connection(config)
        self.config = config
        self.url = config.url.rstrip("/") + "/api/v1/query"
        self.headers = {"Content-Type": "application/x-www-form-urlencoded"}
        self.opener = urllib.request.build_opener(_NoRedirect())
        if config.bearer_token_env:
            token = os.environ.get(config.bearer_token_env)
            if not token or "\n" in token or "\r" in token:
                raise PrometheusError("the configured bearer token environment variable is missing or invalid")
            self.headers["Authorization"] = f"Bearer {token}"

    def query(self, expression: str, at: int, *, field: str) -> float:
        data = urllib.parse.urlencode({"query": expression, "time": str(at)}).encode()
        request = urllib.request.Request(
            self.url, data=data, headers=self.headers, method="POST"
        )
        try:
            with self.opener.open(request, timeout=self.config.timeout_seconds) as response:
                data = response.read(1_000_001)
            if len(data) > 1_000_000:
                raise PrometheusError(f"{field}: query response exceeds 1 MB")
            payload = json.loads(data)
        except (urllib.error.URLError, OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise PrometheusError(f"{field}: Prometheus query failed: {type(exc).__name__}") from exc
        if not isinstance(payload, dict) or payload.get("status") != "success":
            raise PrometheusError(f"{field}: Prometheus query returned an error")
        result = payload.get("data")
        if not isinstance(result, dict) or result.get("resultType") != "vector":
            raise PrometheusError(f"{field}: expected an instant-vector result")
        values = result.get("result")
        if not isinstance(values, list) or len(values) != 1:
            raise PrometheusError(f"{field}: expected exactly one time series")
        try:
            sample_time, raw_value = values[0]["value"]
            sample_time = float(sample_time)
            value = float(raw_value)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise PrometheusError(f"{field}: malformed sample") from exc
        if not math.isfinite(sample_time) or not math.isfinite(value):
            raise PrometheusError(f"{field}: sample is not finite")
        # Prometheus evaluates expressions at the supplied time, but this is
        # not the raw source timestamp; freshness is checked separately.
        if abs(sample_time - at) > 1:
            raise PrometheusError(f"{field}: query returned an unexpected evaluation time")
        return value


def collect(
    config: PrometheusConfig, *, end_time: int
) -> tuple[list[TelemetryRecord], dict]:
    """Collect completed windows; reject the whole set on insufficient data."""
    if end_time <= 0 or end_time % config.window_seconds:
        raise PrometheusError("end time must be a positive window boundary")
    client = PrometheusClient(config)
    windows = []
    quality_windows = []
    for at in range(
        end_time - (config.windows - 1) * config.window_seconds,
        end_time + 1,
        config.window_seconds,
    ):
        if at <= 0:
            raise PrometheusError("window timestamps must be positive")
        values: dict[str, float] = {}
        source_ages: dict[str, float] = {}
        sample_counts: dict[str, float] = {}
        source_samples: dict[str, float] = {}
        for name in type(config.queries).model_fields:
            item = getattr(config.queries, name)
            source = client.query(item.source_timestamp, at, field=f"{name}.source_timestamp")
            age = at - source
            if age < 0 or age > config.max_source_age_seconds:
                raise PrometheusError(
                    f"{name}: source timestamp is stale or in the future "
                    f"(age {age:g}s at {at}, limit {config.max_source_age_seconds}s)"
                )
            source_ages[name] = age
            sample_query = item.source_samples.replace("{{window}}", f"{config.window_seconds}s")
            count = client.query(sample_query, at, field=f"{name}.source_samples")
            if count < config.min_source_samples:
                raise PrometheusError(
                    f"{name}: source scrape count {count:g} below minimum {config.min_source_samples}"
                )
            source_samples[name] = count
            if isinstance(item, HistogramQuery):
                sample_query = item.sample_count.replace("{{window}}", f"{config.window_seconds}s")
                count = client.query(sample_query, at, field=f"{name}.sample_count")
                if count < config.min_latency_samples:
                    raise PrometheusError(
                        f"{name}: sample count {count:g} below minimum {config.min_latency_samples}"
                    )
                sample_counts[name] = count
                bucket_query = item.bucket_rates.replace("{{window}}", f"{config.window_seconds}s")
                expression = f"histogram_quantile(0.95, sum by (le) ({bucket_query}))"
                # Prometheus duration histograms use seconds; TelemetryRecord uses ms.
                value = client.query(expression, at, field=name) * 1000
            else:
                expression = item.value.replace("{{window}}", f"{config.window_seconds}s")
                value = client.query(expression, at, field=name)
            values[name] = value
        for name in ("queue_depth", "oom_count"):
            if not values[name].is_integer():
                raise PrometheusError(f"{name}: expected a whole number")
        try:
            record = TelemetryRecord.model_validate(
                {
                    "timestamp": datetime.fromtimestamp(at, UTC).isoformat(),
                    **values,
                }
            )
        except ValidationError as exc:
            raise PrometheusError(f"invalid telemetry at {at}: {exc}") from exc
        windows.append(record)
        quality_windows.append(
            {
                "timestamp": record.timestamp,
                "source_age_seconds": source_ages,
                "source_sample_count": source_samples,
                "latency_sample_count": sample_counts,
            }
        )
    config_bytes = config.model_dump_json().encode("utf-8")
    return windows, {
        "source": "prometheus",
        "query_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "end_time": end_time,
        "window_seconds": config.window_seconds,
        "max_source_age_seconds": config.max_source_age_seconds,
        "min_latency_samples": config.min_latency_samples,
        "min_source_samples": config.min_source_samples,
        "windows": quality_windows,
    }
