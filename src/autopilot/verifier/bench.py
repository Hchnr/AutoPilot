"""Streaming load generator for local verification.

Drives concurrent streaming chat completions through a live llama-server
and records per-request time-to-first-token and inter-token latencies.
The transport is deliberately stdlib-only (urllib + SSE line parsing) so
verification adds no dependency to the planning tool.

Timestamps use ``time.monotonic()`` on purpose: wall-clock jumps (NTP,
sleep) would fabricate token latencies.
"""

import json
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
    """95th percentile with linear interpolation (nearest-rank-ish).

    Verify measures reality, it does not reproduce the planner's exact
    percentile convention; ``statistics.quantiles`` keeps this dependency-free
    and deterministic.
    """
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100)[94]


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
    base_url: str,
    *,
    prompt: str,
    max_tokens: int,
    requests: int,
    concurrency: int,
    timeout: float = 300.0,
) -> BenchResult:
    """Fire ``requests`` streaming completions, ``concurrency`` at a time."""
    if requests < 1 or concurrency < 1:
        raise BenchError("requests and concurrency must be >= 1")
    url = f"{base_url}/v1/chat/completions"
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    samples: list[RequestSample] = []
    lock = threading.Lock()
    queue = list(range(requests))

    def worker() -> None:
        while True:
            with lock:
                if not queue:
                    return
                queue.pop()
            sample = _post_stream(url, payload, timeout)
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
    summary: dict,
    kv_usage: float | None,
    out_path: Path,
    *,
    window_seconds: float,
) -> None:
    """Emit the measured load as reconcile-compatible telemetry windows.

    ``gpu_utilization`` is a placeholder 0.0 (llama.cpp's /metrics does not
    expose a GPU utilization ratio; on CPU/Metal hosts there is no such
    number at all) — every consumer of these windows must be told, and the
    verify report prints that warning next to the emitted path.
    """
    from autopilot.models.telemetry import TelemetryRecord

    windows = max(1, round(summary["wall_seconds"] / window_seconds))
    wall = summary["wall_seconds"]
    per_window_rps = summary["requests"] / wall if wall > 0 else 0.0
    start = time.time()
    lines = []
    for i in range(windows):
        record = TelemetryRecord(
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(start + i * window_seconds)),
            request_rate=round(per_window_rps, 4),
            p95_ttft_ms=summary["p95_ttft_ms"],
            p95_itl_ms=summary["p95_itl_ms"],
            gpu_utilization=0.0,
            kv_cache_utilization=round(kv_usage, 4) if kv_usage is not None else 0.0,
        )
        lines.append(record.model_dump_json())
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
