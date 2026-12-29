"""Traffic data structures."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from autopilot.models.base import StrictInputModel

# Request priorities: only these three take part in workload analysis
# (interactive counts as latency-sensitive)
Priority = Literal["interactive", "batch", "background"]


class TrafficRecord(StrictInputModel):
    """A single traffic record.

    Token counts are non-negative integers: negative values pollute
    percentiles/means and concurrency estimation, so they are rejected at
    the load boundary. `priority` is restricted to the known enum: a typo
    (e.g. "interactiv") would silently drop latency-sensitive counts and
    skew workload classification and SLO weights, hence rejection at the
    load boundary.

    Unknown fields are forbidden: a field-name typo (e.g. ``prority``)
    would be silently ignored and fall back to the default ``interactive``,
    quietly treating batch requests as latency-sensitive and inflating the
    latency weight.
    """

    model_config = ConfigDict(extra="forbid")

    timestamp_ms: int  # Absolute Unix time in milliseconds
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    prefix_id: str | None = None
    priority: Priority = "interactive"


class WorkloadSummary(BaseModel):
    """Workload analysis results."""

    # Token length distribution
    input_tokens_p50: float
    input_tokens_p90: float
    input_tokens_p99: float
    output_tokens_p50: float
    output_tokens_p90: float
    output_tokens_p99: float
    # Unknown for summaries produced before per-request totals were recorded.
    context_tokens_p99: float | None = None
    context_window_tokens: int | None = None
    over_context_window_requests: int | None = None

    # Request rates
    avg_rps: float
    peak_rps: float
    burst_ratio: float  # peak / avg
    # When the observed span is under 1 second (including a span of 0, i.e.
    # all records share one timestamp), RPS cannot be measured, and avg/peak
    # degrade to the "record count / 1 second" assumption. The report must
    # declare this assumption accordingly, otherwise N same-instant requests
    # would be read as N rps, and a millisecond-span with 2 requests would be
    # read as 2000 rps, badly overestimating capacity needs (possibly even
    # declaring unsolvable).
    rps_span_unknown: bool = False

    # Prefix reuse
    prefix_reuse_rate: float  # 1 - unique_prefixes / requests_with_prefix (higher = more reuse)
    total_requests: int
    requests_with_prefix: int

    # Concurrency estimation
    estimated_concurrency: float
    # Concurrency at peak load (same Little's law coefficient, replacing
    # avg_rps with peak_rps). The SLO is a promise for "every request", and
    # requests at peak times must be satisfied too; but estimated_concurrency
    # is concurrency at the average rate, and under bursty traffic the two
    # differ by burst_ratio. Latency/SLO estimation uses this value (capacity
    # headroom already uses peak_rps), otherwise the same artifacts would use
    # two different load conventions for two metrics. The default 0 means
    # unknown (old artifacts/manually constructed); consumers fall back to
    # estimated_concurrency.
    peak_concurrency: float = 0.0

    # Classification
    is_prefill_heavy: bool  # input_tokens dominates
    is_latency_sensitive: bool  # interactive requests dominate

    # Temporal patterns
    has_time_pattern: bool  # Whether there are clear peaks and valleys
    peak_window_rps: float = 0.0
    valley_window_rps: float = 0.0
