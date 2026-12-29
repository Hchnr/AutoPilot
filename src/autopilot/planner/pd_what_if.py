"""Estimate a disaggregated serving scenario from user-supplied measurements."""

import math
from typing import Literal

from pydantic import ConfigDict, Field, field_validator

from autopilot.models.base import StrictInputModel

DataSource = Literal["measured", "assumed", "mixed", "unknown"]


class Demand(StrictInputModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    request_rate_rps: float | None = Field(default=None, ge=0, le=1e9)
    source: DataSource = "unknown"

    @field_validator("request_rate_rps")
    @classmethod
    def validate_rate(cls, value: float | None) -> float | None:
        if value is not None and 0 < value < 1e-9:
            raise ValueError("nonzero request_rate_rps must be at least 1e-9")
        return value


class WorkerStage(StrictInputModel):
    """Mean per-request service time when one worker is processing alone."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    replicas: int | None = Field(default=None, ge=1, le=256)
    mean_service_ms: float | None = Field(default=None, ge=1e-9, le=1e12)
    hourly_cost_per_replica: float | None = Field(default=None, ge=0, le=1e12)
    source: DataSource = "unknown"
    cost_source: DataSource = "unknown"


class TransferStage(StrictInputModel):
    """Measured effective link throughput for each independent transfer lane."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kv_bytes_per_request: float | None = Field(default=None, gt=0, le=1e18)
    bandwidth_bytes_per_second: float | None = Field(default=None, gt=0, le=1e18)
    fixed_latency_ms: float | None = Field(default=None, ge=0, le=1e12)
    parallel_transfers: int | None = Field(default=None, ge=1, le=256)
    cost_per_gb: float | None = Field(default=None, ge=0, le=1e12)
    source: DataSource = "unknown"
    cost_source: DataSource = "unknown"


class PDScenario(StrictInputModel):
    """Inputs are an advisory scenario, not a deployment plan."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    demand: Demand = Field(default_factory=Demand)
    prefill: WorkerStage = Field(default_factory=WorkerStage)
    decode: WorkerStage = Field(default_factory=WorkerStage)
    transfer: TransferStage = Field(default_factory=TransferStage)
    currency: str | None = Field(default=None, min_length=1)


def _queue(rate: float, count: int, service_ms: float) -> dict:
    """M/M/c mean wait via Erlang C, in steady state."""
    service_seconds = service_ms / 1000.0
    offered = rate * service_seconds
    utilization = offered / count
    capacity = count / service_seconds
    result = {
        "capacity_rps": capacity,
        "utilization": utilization,
        "mean_service_ms": service_ms,
        "mean_queue_ms": None,
    }
    if utilization >= 1:
        return result
    term = 1.0
    total = 1.0
    for i in range(1, count):
        term *= offered / i
        total += term
    term *= offered / count
    wait_numerator = term / (1.0 - utilization)
    wait_probability = wait_numerator / (total + wait_numerator)
    queue_ms = wait_probability / (capacity - rate) * 1000.0
    if not math.isfinite(queue_ms):
        raise ValueError("queue wait exceeds the numeric range; revise scenario inputs")
    result["mean_queue_ms"] = queue_ms
    return result


def estimate_pd_scenario(scenario: PDScenario) -> dict:
    """Return steady-state estimates, input completeness, and assumptions."""
    inputs = scenario.model_dump()
    needed = {
        "demand": ("request_rate_rps",),
        "prefill": ("replicas", "mean_service_ms"),
        "decode": ("replicas", "mean_service_ms"),
        "transfer": (
            "kv_bytes_per_request",
            "bandwidth_bytes_per_second",
            "fixed_latency_ms",
            "parallel_transfers",
        ),
    }
    missing = [
        f"{section}.{field}"
        for section, fields in needed.items()
        for field in fields
        if inputs[section][field] is None
    ]
    cost_missing = [
        f"{section}.{field}"
        for section, field in (
            ("prefill", "hourly_cost_per_replica"),
            ("decode", "hourly_cost_per_replica"),
            ("transfer", "cost_per_gb"),
        )
        if inputs[section][field] is None
    ]
    report = {
        "status": "insufficient_data" if missing else "estimated",
        "inputs": inputs,
        "missing_inputs": missing,
        "missing_cost_inputs": cost_missing,
        "estimates": None,
        "assumptions": [
            "Advisory what-if only; no runtime or deployment configuration is produced.",
            "Steady state uses Poisson arrivals and independent exponential service times for each M/M/c stage.",
            "Mean service times exclude queueing; batching and changes in service time under load are not modeled.",
            "Each transfer lane has the specified effective bandwidth and fixed latency; shared-link contention is not modeled.",
            "Every request goes through prefill, one full KV transfer, and decode; cache hits and failures are not modeled.",
            "The summed mean response is not a TTFT, ITL, percentile, or SLO guarantee.",
            "Sources are user declarations and are not independently verified.",
            "Hourly transfer cost assumes every arriving request transfers the given KV bytes, even in an unstable scenario.",
            "Provisioned replica costs are charged for the full hour and exclude additional infrastructure unless provided in input prices.",
        ],
    }
    if missing:
        return report

    rate = scenario.demand.request_rate_rps
    prefill = scenario.prefill
    decode = scenario.decode
    transfer = scenario.transfer
    assert rate is not None
    assert prefill.replicas is not None and prefill.mean_service_ms is not None
    assert decode.replicas is not None and decode.mean_service_ms is not None
    assert transfer.kv_bytes_per_request is not None
    assert transfer.bandwidth_bytes_per_second is not None
    assert transfer.fixed_latency_ms is not None and transfer.parallel_transfers is not None
    transfer_ms = (
        transfer.kv_bytes_per_request / transfer.bandwidth_bytes_per_second * 1000.0
        + transfer.fixed_latency_ms
    )
    if not math.isfinite(transfer_ms) or transfer_ms < 1e-9:
        raise ValueError("transfer service time must be finite and at least 1e-9 ms")
    stages = {
        "prefill": _queue(rate, prefill.replicas, prefill.mean_service_ms),
        "transfer": _queue(rate, transfer.parallel_transfers, transfer_ms),
        "decode": _queue(rate, decode.replicas, decode.mean_service_ms),
    }
    overloaded = [name for name, stage in stages.items() if stage["mean_queue_ms"] is None]
    mean_response_ms = None
    if not overloaded:
        mean_response_ms = sum(
            stage["mean_service_ms"] + stage["mean_queue_ms"] for stage in stages.values()
        )
    cost = None
    if not cost_missing:
        assert prefill.hourly_cost_per_replica is not None
        assert decode.hourly_cost_per_replica is not None
        assert transfer.cost_per_gb is not None
        prefill_hourly = prefill.replicas * prefill.hourly_cost_per_replica
        decode_hourly = decode.replicas * decode.hourly_cost_per_replica
        transfer_hourly = rate * 3600 * transfer.kv_bytes_per_request / 1e9 * transfer.cost_per_gb
        cost = {
            "currency": scenario.currency,
            "prefill_hourly": prefill_hourly,
            "decode_hourly": decode_hourly,
            "transfer_hourly": transfer_hourly,
            "total_hourly": prefill_hourly + decode_hourly + transfer_hourly,
            "cost_per_1000_requests": (
                (prefill_hourly + decode_hourly + transfer_hourly) / (rate * 3.6)
                if rate > 0 else None
            ),
        }
    report["status"] = "unstable" if overloaded else "estimated"
    report["estimates"] = {
        "stages": stages,
        "bottleneck_capacity_rps": min(stage["capacity_rps"] for stage in stages.values()),
        "unstable_stages": overloaded,
        "mean_response_ms": mean_response_ms,
        "cost": cost,
    }
    return report
