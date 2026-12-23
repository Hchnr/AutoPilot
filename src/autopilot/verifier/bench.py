"""Streaming load generator for local verification.

Drives concurrent streaming chat completions through a live llama-server
and records per-request time-to-first-token and inter-token latencies.
The transport is deliberately stdlib-only (urllib + SSE line parsing) so
verification adds no dependency to the planning tool.

Timestamps use ``time.monotonic()`` on purpose: wall-clock jumps (NTP,
sleep) would fabricate token latencies.
"""

import json
import math
import statistics
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


class BenchError(RuntimeError):
    """The load run could not be executed against the server."""


@dataclass
class RequestSample:
    ttft_ms: float | None = None  # None = request produced no tokens
    itl_ms: list[float] = field(default_factory=list)
    output_tokens: int = 0
    error: str | None = None
    # Seconds since the start of the run (monotonic clock); used to slice the
    # samples into telemetry windows.
    start_offset_s: float = 0.0
    end_offset_s: float = 0.0


@dataclass
class BenchResult:
    samples: list[RequestSample]
    wall_seconds: float

    @property
    def successful(self) -> list[RequestSample]:
        return [s for s in self.samples if s.error is None]

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.samples if s.error is not None)


def _p95(values: list[float]) -> float:
    """95th percentile, nearest-rank (never extrapolates past the max).

    Verify measures reality: an interpolating estimator
    (``statistics.quantiles``) can return a value above the largest observed
    sample when the list is short (two samples would report 1.4x the slower
    one), which then reads as an SLO violation that never happened.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def summarize(result: BenchResult) -> dict:
    """Aggregate per-request samples into report-ready summary numbers."""
    ok = result.successful
    ttfts = [s.ttft_ms for s in ok if s.ttft_ms is not None]
    itls = [v for s in ok for v in s.itl_ms]
    total_output = sum(s.output_tokens for s in ok)
    return {
        "requests": len(result.samples),
        "errors": result.error_count,
        "wall_seconds": round(result.wall_seconds, 3),
        "p50_ttft_ms": round(statistics.median(ttfts), 2) if ttfts else 0.0,
        "p95_ttft_ms": round(_p95(ttfts), 2),
        "p50_itl_ms": round(statistics.median(itls), 2) if itls else 0.0,
        "p95_itl_ms": round(_p95(itls), 2),
        "output_tokens": total_output,
        "throughput_tps": round(total_output / result.wall_seconds, 2)
        if result.wall_seconds > 0
        else 0.0,
    }


def _post_stream(url: str, payload: dict, timeout: float) -> RequestSample:
    """Send one streaming request and time the token arrivals."""
    sample = RequestSample()
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            prev = time.monotonic()
            first = True
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data == "[DONE]":
                    break
                delta = json.loads(data)["choices"][0]["delta"].get("content", "")
                if delta == "":
                    continue
                now = time.monotonic()
                if first:
                    sample.ttft_ms = (now - prev) * 1000.0
                    first = False
                else:
                    sample.itl_ms.append((now - prev) * 1000.0)
                prev = now
                sample.output_tokens += 1
    except urllib.error.HTTPError as e:
        sample.error = f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"
    except (urllib.error.URLError, OSError, json.JSONDecodeError, KeyError, IndexError) as e:
        sample.error = f"{type(e).__name__}: {e}"
    return sample


def run_benchmark(
    base_url: str | list[str],
    *,
    prompt: str,
    max_tokens: int,
    requests: int,
    concurrency: int,
    timeout: float = 300.0,
) -> BenchResult:
    """Fire ``requests`` streaming completions, ``concurrency`` at a time.

    ``base_url`` may be a list of replica base URLs; requests are spread
    round-robin across them (one connection per request, no client-side
    stickiness).
    """
    if requests < 1 or concurrency < 1:
        raise BenchError("requests and concurrency must be >= 1")
    base_urls = [base_url] if isinstance(base_url, str) else list(base_url)
    if not base_urls:
        raise BenchError("at least one base_url is required")
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    samples: list[RequestSample] = []
    lock = threading.Lock()
    queue = list(range(requests))
    next_replica = 0

    def worker() -> None:
        nonlocal next_replica
        while True:
            with lock:
                if not queue:
                    return
                queue.pop()
                url = f"{base_urls[next_replica % len(base_urls)]}/v1/chat/completions"
                next_replica += 1
            start_offset = time.monotonic() - start
            sample = _post_stream(url, payload, timeout)
            sample.start_offset_s = start_offset
            sample.end_offset_s = time.monotonic() - start
            with lock:
                samples.append(sample)

    start = time.monotonic()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - start
    return BenchResult(samples=samples, wall_seconds=wall)


def scrape_kv_usage(base_url: str, timeout: float = 5.0) -> float | None:
    """Read the KV-cache usage ratio from llama-server's /metrics endpoint.

    Returns None when the metric is absent (older builds) so callers can
    disclose the gap instead of fabricating a zero.
    """
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=timeout) as resp:
            for line in resp.read().decode(errors="replace").splitlines():
                if line.startswith("llama_kv_cache_usage"):
                    try:
                        return float(line.rsplit(" ", 1)[1])
                    except ValueError:
                        return None
    except (urllib.error.URLError, OSError):
        return None
    return None


def write_telemetry(
    result: BenchResult,
    kv_usage: float | None,
    out_path: Path,
    *,
    window_seconds: float = 300.0,
    start_time: float | None = None,
) -> int:
    """Emit the measured load as reconcile-compatible telemetry windows.

    Samples are bucketed by their completion offset, so each line carries the
    p95 TTFT/ITL actually observed in that window (not the whole-run number
    copied everywhere) and its own request rate / error rate. With the
    default 300-second window the rows line up with reconcile's 5-minute
    window index, which is what lets reconcile count consecutive violating
    windows and act.

    ``gpu_utilization`` is a placeholder 0.0 (llama.cpp's /metrics does not
    expose a GPU utilization ratio; on CPU/Metal hosts there is no such
    number at all) — every consumer of these windows must be told, and the
    verify report prints that warning next to the emitted path. A placeholder
    can only ever look "idle", so a long enough run could accumulate low
    utilization windows; reconcile still requires five consecutive ones and
    KV headroom before scaling down.

    Returns the number of windows written.
    """
    from autopilot.models.telemetry import TelemetryRecord

    if window_seconds <= 0:
        raise BenchError("window_seconds must be > 0")
    windows = max(1, math.ceil(result.wall_seconds / window_seconds))
    base_epoch = time.time() if start_time is None else start_time
    lines = []
    for i in range(windows):
        bucket = [
            s for s in result.samples if min(int(s.end_offset_s // window_seconds), windows - 1) == i
        ]
        ok = [s for s in bucket if s.error is None]
        ttfts = [s.ttft_ms for s in ok if s.ttft_ms is not None]
        itls = [v for s in ok for v in s.itl_ms]
        errors = sum(1 for s in bucket if s.error is not None)
        record = TelemetryRecord(
            timestamp=time.strftime(
                "%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(base_epoch + i * window_seconds)
            ),
            request_rate=round(len(bucket) / window_seconds, 4),
            p95_ttft_ms=round(_p95(ttfts), 2),
            p95_itl_ms=round(_p95(itls), 2),
            gpu_utilization=0.0,
            kv_cache_utilization=round(kv_usage, 4) if kv_usage is not None else 0.0,
            error_rate=round(errors / len(bucket), 4) if bucket else 0.0,
        )
        lines.append(record.model_dump_json())
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return windows
