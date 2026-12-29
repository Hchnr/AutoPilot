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
import queue
import statistics
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path
from typing import Literal, TypedDict


class BenchError(RuntimeError):
    """The load run could not be executed against the server."""


@dataclass
class RequestSample:
    ttft_ms: float | None = None  # None = request produced no tokens
    itl_ms: list[float] = field(default_factory=list)
    output_tokens: int | None = None
    content_chunks: int = 0
    inter_chunk_ms: list[float] = field(default_factory=list)
    error: str | None = None
    # Seconds since the start of the run (monotonic clock); used to slice the
    # samples into telemetry windows.
    start_offset_s: float = 0.0
    end_offset_s: float = 0.0
    scheduled_offset_s: float | None = None
    replay_index: int | None = None


@dataclass(frozen=True)
class ReplayRequest:
    """One executable prompt and its arrival offset from the run start."""

    offset_seconds: float
    prompt: str
    max_tokens: int


def load_replay(path: Path, default_max_tokens: int) -> list[ReplayRequest]:
    """Read time-ordered JSONL requests before starting an inference server."""
    records = []
    previous = -1.0
    try:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or set(row) - {
                        "offset_seconds", "prompt", "max_tokens"
                    }:
                        raise ValueError("expected offset_seconds, prompt, and optional max_tokens")
                    offset, prompt = row.get("offset_seconds"), row.get("prompt")
                    max_tokens = row.get("max_tokens", default_max_tokens)
                    if isinstance(offset, bool) or not isinstance(offset, (int, float)):
                        raise ValueError("offset_seconds must be finite and non-negative")
                    if not math.isfinite(offset) or offset < 0:
                        raise ValueError("offset_seconds must be finite and non-negative")
                    if offset < previous:
                        raise ValueError("offset_seconds must be in ascending order")
                    if not isinstance(prompt, str) or not prompt:
                        raise ValueError("prompt must be a non-empty string")
                    if type(max_tokens) is not int or max_tokens < 1:
                        raise ValueError("max_tokens must be a positive integer")
                    records.append(ReplayRequest(float(offset), prompt, max_tokens))
                    previous = float(offset)
                except (ValueError, OverflowError) as exc:
                    raise BenchError(f"{path}:{line_number}: {exc}") from exc
    except (OSError, UnicodeError) as exc:
        raise BenchError(f"cannot read replay trace {path}: {exc}") from exc
    if not records:
        raise BenchError(f"replay trace {path} has no requests")
    return records


@dataclass
class MetricsSample:
    """One /metrics scrape taken while the load was running."""

    offset_s: float
    queue_depth: int = 0  # sum of queued requests across replicas
    kv_cache_usage: float | None = None
    # Sum of in-flight requests across replicas (``requests_processing``);
    # None when no replica response carried the gauge. Divided by the plan's
    # total parallel slots it becomes the measured busy-slot utilization.
    requests_processing: int | None = None


@dataclass
class BenchResult:
    samples: list[RequestSample]
    wall_seconds: float
    metrics_samples: list[MetricsSample] = field(default_factory=list)

    @property
    def successful(self) -> list[RequestSample]:
        return [s for s in self.samples if s.error is None]

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.samples if s.error is not None)


def _p95(values: list[float]) -> float:
    """95th percentile of nonempty samples, using nearest rank.

    Verify measures reality: an interpolating estimator
    (``statistics.quantiles``) can return a value above the largest observed
    sample when the list is short (two samples would report 1.4x the slower
    one), which then reads as an SLO violation that never happened.
    """
    ordered = sorted(values)
    index = math.ceil(0.95 * len(ordered)) - 1
    return ordered[index]


class BenchSummary(TypedDict):
    requests: int
    errors: int
    wall_seconds: float
    p50_ttft_ms: float | None
    p95_ttft_ms: float | None
    p50_itl_ms: float | None
    p95_itl_ms: float | None
    output_tokens: int | None
    throughput_tps: float | None
    content_chunks: int
    p50_inter_chunk_ms: float | None
    p95_inter_chunk_ms: float | None


def summarize(result: BenchResult) -> BenchSummary:
    """Aggregate per-request samples into report-ready summary numbers."""
    ok = result.successful
    ttfts = [s.ttft_ms for s in ok if s.ttft_ms is not None]
    itls = [v for s in ok for v in s.itl_ms] if all(s.itl_ms for s in ok) else []
    total_output = (
        sum(s.output_tokens for s in ok if s.output_tokens is not None)
        if ok and all(s.output_tokens is not None for s in ok)
        else None
    )
    chunk_gaps = [v for sample in ok for v in sample.inter_chunk_ms]
    return {
        "requests": len(result.samples),
        "errors": result.error_count,
        "wall_seconds": round(result.wall_seconds, 3),
        "p50_ttft_ms": statistics.median(ttfts) if ttfts else None,
        "p95_ttft_ms": _p95(ttfts) if ttfts else None,
        "p50_itl_ms": statistics.median(itls) if itls else None,
        "p95_itl_ms": _p95(itls) if itls else None,
        "output_tokens": total_output,
        "throughput_tps": round(total_output / result.wall_seconds, 2)
        if total_output is not None and result.wall_seconds > 0
        else None,
        "content_chunks": sum(sample.content_chunks for sample in ok),
        "p50_inter_chunk_ms": statistics.median(chunk_gaps) if chunk_gaps else None,
        "p95_inter_chunk_ms": _p95(chunk_gaps) if chunk_gaps else None,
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
    start = time.monotonic()
    previous_content_at = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8").rstrip("\r\n")
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    if sample.content_chunks == 0:
                        return RequestSample(error="stream completed without text content")
                    return sample
                event = json.loads(data)
                if isinstance(event, dict) and event.get("usage") is not None:
                    usage = event["usage"]
                    if not isinstance(usage, dict):
                        raise ValueError("expected usage to be an object")
                    count = usage.get("completion_tokens")
                    if count is not None:
                        if type(count) is not int or count < 0:
                            raise ValueError("completion_tokens must be a non-negative integer")
                        if sample.output_tokens is not None and count != sample.output_tokens:
                            raise ValueError("conflicting completion token counts")
                        sample.output_tokens = count
                content = _stream_content(event)
                if not content:
                    continue
                now = time.monotonic()
                if previous_content_at is None:
                    sample.ttft_ms = (now - start) * 1000.0
                else:
                    sample.inter_chunk_ms.append((now - previous_content_at) * 1000.0)
                previous_content_at = now
                sample.content_chunks += 1
    except urllib.error.HTTPError as e:
        with e:
            try:
                detail = e.read(200).decode(errors="replace")
            except (OSError, HTTPException):
                detail = e.reason
        return RequestSample(error=f"HTTP {e.code}: {detail}")
    except (OSError, HTTPException, ValueError) as e:
        return RequestSample(error=f"{type(e).__name__}: {e}")
    return RequestSample(error="stream ended before [DONE]")


def _stream_content(event: object) -> str | None:
    """Extract a text delta from an OpenAI-compatible SSE event."""
    choices = event.get("choices") if isinstance(event, dict) else None
    if not isinstance(choices, list):
        raise ValueError("expected a streaming choices list")
    if not choices:
        # The optional usage event carries an empty choices list.
        return None
    delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
    if not isinstance(delta, dict):
        raise ValueError("expected a streaming delta object")
    content = delta.get("content")
    if content is not None and not isinstance(content, str):
        raise ValueError("expected streaming content to be text")
    return content


def run_benchmark(
    base_url: str | list[str],
    *,
    prompt: str | list[str],
    max_tokens: int,
    requests: int,
    concurrency: int,
    timeout: float = 300.0,
    metrics_interval: float = 5.0,
    replay: list[ReplayRequest] | None = None,
    model_name: str | None = None,
) -> BenchResult:
    """Fire ``requests`` streaming completions, ``concurrency`` at a time.

    ``base_url`` may be a list of replica base URLs; requests are spread
    round-robin across them (one connection per request, no client-side
    stickiness). ``prompt`` may be a list of prompts, handed out round-robin
    — varying the prompt start defeats llama.cpp's prefix cache, which
    otherwise turns every request after the first into a near-zero-prefill
    measurement.

    While the load runs, ``/metrics`` is scraped every ``metrics_interval``
    seconds: llama.cpp exposes ``requests_deferred`` (queue depth),
    ``requests_processing`` (in-flight requests → busy-slot utilization) and,
    on some builds, a KV-cache ratio, but no latency percentiles, so this is
    the only way telemetry can carry queue/occupancy signals instead of
    hardcoded zeros.
    """
    if requests < 1 or concurrency < 1:
        raise BenchError("requests and concurrency must be >= 1")
    base_urls = [base_url] if isinstance(base_url, str) else list(base_url)
    if not base_urls:
        raise BenchError("at least one base_url is required")
    prompts = [prompt] if isinstance(prompt, str) else list(prompt)
    if not prompts:
        raise BenchError("at least one prompt is required")
    if replay is not None and not replay:
        raise BenchError("replay must contain at least one request")
    samples: list[RequestSample] = []
    lock = threading.Lock()
    pending = list(range(requests))
    next_replica = 0
    arrivals: queue.Queue[tuple[int, ReplayRequest] | None] = queue.Queue()

    def send(index: int, text: str, limit: int, scheduled: float | None) -> None:
        url = f"{base_urls[index % len(base_urls)]}/v1/chat/completions"
        payload = {
            "messages": [{"role": "user", "content": text}],
            "max_tokens": limit,
            "stream": True,
        }
        if model_name is not None:
            payload["model"] = model_name
        started = time.monotonic() - start
        try:
            sample = _post_stream(url, payload, timeout)
        except Exception as exc:
            # Keep the worker alive so every scheduled request has a result,
            # even if a client library raises an unexpected exception.
            sample = RequestSample(error=f"{type(exc).__name__}: {exc}")
        sample.start_offset_s = started
        sample.end_offset_s = time.monotonic() - start
        sample.scheduled_offset_s = scheduled
        sample.replay_index = index if scheduled is not None else None
        with lock:
            samples.append(sample)

    def worker() -> None:
        nonlocal next_replica
        while True:
            if replay is not None:
                arrival = arrivals.get()
                if arrival is None:
                    return
                index, record = arrival
                send(index, record.prompt, record.max_tokens, record.offset_seconds)
            else:
                with lock:
                    if not pending:
                        return
                    index = pending.pop()
                    replica = next_replica
                    next_replica += 1
                send(replica, prompts[index % len(prompts)], max_tokens, None)

    start = time.monotonic()
    metrics_samples: list[MetricsSample] = []
    stop_sampler = threading.Event()

    def sampler() -> None:
        while not stop_sampler.is_set():
            offset = time.monotonic() - start
            queue_depth = 0
            kv_values: list[float] = []
            processing_total = 0
            processing_seen = False
            responded = False
            for base in base_urls:
                metrics = scrape_metrics(base, timeout=2.0)
                if metrics is None:
                    continue
                responded = True
                queue_depth += int(round(metrics.get("requests_deferred", 0.0)))
                if "requests_processing" in metrics:
                    processing_seen = True
                    processing_total += int(round(metrics["requests_processing"]))
                if "kv_cache_usage" in metrics:
                    kv_values.append(metrics["kv_cache_usage"])
            if responded:
                metrics_samples.append(
                    MetricsSample(
                        offset_s=offset,
                        queue_depth=queue_depth,
                        kv_cache_usage=(
                            sum(kv_values) / len(kv_values) if kv_values else None
                        ),
                        requests_processing=(
                            processing_total if processing_seen else None
                        ),
                    )
                )
            stop_sampler.wait(metrics_interval)

    sampler_thread = threading.Thread(target=sampler, daemon=True)
    sampler_thread.start()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    try:
        for thread in threads:
            thread.start()
        if replay is not None:
            for index, record in enumerate(replay):
                delay = start + record.offset_seconds - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                arrivals.put((index, record))
            for _ in threads:
                arrivals.put(None)
        for thread in threads:
            thread.join()
    finally:
        stop_sampler.set()
        sampler_thread.join(timeout=5.0)
    wall = time.monotonic() - start
    return BenchResult(samples=samples, wall_seconds=wall, metrics_samples=metrics_samples)


def scrape_metrics(base_url: str, timeout: float = 5.0) -> dict[str, float] | None:
    """Parse the llama-server ``/metrics`` fields verification understands.

    Returns None when the endpoint cannot be reached so callers can tell
    "no response" from "responded without the field". Recognized metric names
    (prefix varies across llama.cpp builds: ``llamacpp:``, ``llama_``, bare):

    - ``requests_deferred`` → queue depths (requests waiting for a slot)
    - ``requests_processing`` → in-flight requests
    - ``kv_cache_usage`` / ``kv_cache_usage_ratio`` → KV cache utilization

    SGLang 0.4.6 metrics use sglang:num_queue_reqs,
    sglang:num_running_reqs and sglang:token_usage for KV token usage.

    vLLM exports the same Prometheus gauges with ``{engine=...,model_name=...}``
    labels (e.g. ``vllm:num_requests_waiting{...} 0.0``); labels are stripped
    before suffix matching. Anything unknown is ignored; missing fields simply
    stay absent.
    """
    wanted = {
        # llama.cpp names
        "requests_deferred": "requests_deferred",
        "requests_processing": "requests_processing",
        "kv_cache_usage": "kv_cache_usage",
        "kv_cache_usage_ratio": "kv_cache_usage",
        # vLLM names (vllm:num_requests_waiting/running,
        # vllm:gpu_cache_usage_perc / vllm:kv_cache_usage_perc)
        "num_requests_waiting": "requests_deferred",
        "num_requests_running": "requests_processing",
        "gpu_cache_usage_perc": "kv_cache_usage",
        "kv_cache_usage_perc": "kv_cache_usage",
        # SGLang 0.4.6: token_usage is used KV tokens / max KV tokens.
        "sglang:num_queue_reqs": "requests_deferred",
        "sglang:num_running_reqs": "requests_processing",
        "sglang:token_usage": "kv_cache_usage",
    }
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=timeout) as resp:
            body = resp.read().decode(errors="replace")
    except (urllib.error.URLError, OSError):
        return None
    parsed: dict[str, float] = {}
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        # Prometheus labels live after the metric name; strip them so both
        # llama.cpp's unlabeled gauges and vLLM's labeled gauges match.
        name = parts[0].strip().split("{", 1)[0].strip()
        for candidate, key in wanted.items():
            # Builds prefix the gauge with "llamacpp:" or "llama_"; older
            # builds used the bare name. Match the suffix, not the prefix.
            if name == candidate or name.endswith(f":{candidate}") or name.endswith(
                f"_{candidate}"
            ):
                try:
                    parsed[key] = float(parts[1])
                except ValueError:
                    pass
                break
    return parsed


def scrape_kv_usage(base_url: str, timeout: float = 5.0) -> float | None:
    """Read the KV-cache usage ratio from llama-server's /metrics endpoint.

    Returns None when the metric is absent (older builds) so callers can
    disclose the gap instead of fabricating a zero.
    """
    metrics = scrape_metrics(base_url, timeout=timeout)
    if metrics is None:
        return None
    return metrics.get("kv_cache_usage")


def write_telemetry(
    result: BenchResult,
    kv_usage: float | None,
    out_path: Path,
    *,
    window_seconds: float = 300.0,
    start_time: float | None = None,
    total_slots: int | None = None,
    allow_itl_proxy: bool = False,
) -> int:
    """Emit the measured load as reconcile-compatible telemetry windows.

    Samples are bucketed by their completion offset, so each line carries the
    p95 TTFT/ITL actually observed in that window (not the whole-run number
    copied everywhere) and its own request rate / error rate. With the
    default 300-second window the rows line up with reconcile's 5-minute
    window index, which is what lets reconcile count consecutive violating
    windows and act.

    ``queue_depth`` comes from the ``/metrics`` samples taken during that
    window (mean of the queued-request counts, i.e. ``requests_deferred``);
    it is 0 when the build exposes no queue metric or no sample landed in the
    window. ``kv_cache_utilization`` uses the window's own KV samples when
    present, falling back to the ``kv_usage`` argument (end-of-run scrape).

    ``gpu_utilization`` is sampled, not placeholder: it is the mean of the
    window's ``requests_processing`` samples (summed across replicas) divided
    by ``total_slots`` (replicas × max_num_seqs, i.e. the deployed parallel
    slots), clamped to [0, 1]. llama.cpp exposes no GPU utilization ratio, so
    this is a busy-slot proxy — a measured occupancy of the serving slots
    rather than an idle-looking constant, and it is what the scale-down check
    (sustained `< 0.25`) consumes on the local backend. It stays 0.0 only when
    the caller passes no ``total_slots`` or no sample carried
    ``requests_processing``; consumers must not read that 0.0 as "idle".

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
        metrics_bucket = [
            m
            for m in result.metrics_samples
            if min(int(m.offset_s // window_seconds), windows - 1) == i
        ]
        ok = [s for s in bucket if s.error is None]
        ttfts = [s.ttft_ms for s in ok if s.ttft_ms is not None]
        itls = [v for s in ok for v in s.itl_ms]
        complete_ttft = bool(ok) and all(sample.ttft_ms is not None for sample in ok)
        complete_itl = bool(ok) and all(sample.itl_ms for sample in ok)
        if not complete_ttft or (not complete_itl and not allow_itl_proxy):
            raise BenchError(
                f"telemetry window {i} has no measured TTFT or per-token ITL; "
                "cannot emit reconcile telemetry without inventing a latency value"
            )
        chunk_gaps = [v for sample in ok for v in sample.inter_chunk_ms]
        itl_quality: Literal["measured", "chunk_proxy", "missing"] = (
            "measured" if complete_itl else ("chunk_proxy" if chunk_gaps else "missing")
        )
        itl_value = (
            _p95(itls) if complete_itl else (_p95(chunk_gaps) if chunk_gaps else 0.0)
        )
        errors = sum(1 for s in bucket if s.error is not None)
        queue_depth = (
            int(round(sum(m.queue_depth for m in metrics_bucket) / len(metrics_bucket)))
            if metrics_bucket
            else 0
        )
        window_kv = [m.kv_cache_usage for m in metrics_bucket if m.kv_cache_usage is not None]
        kv_value = sum(window_kv) / len(window_kv) if window_kv else kv_usage
        processing = [
            m.requests_processing
            for m in metrics_bucket
            if m.requests_processing is not None
        ]
        if total_slots and total_slots > 0 and processing:
            gpu_utilization = min(
                1.0, max(0.0, (sum(processing) / len(processing)) / total_slots)
            )
        else:
            gpu_utilization = 0.0
        record = TelemetryRecord(
            timestamp=time.strftime(
                "%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(base_epoch + i * window_seconds)
            ),
            request_rate=round(len(bucket) / window_seconds, 4),
            queue_depth=queue_depth,
            p95_ttft_ms=round(_p95(ttfts), 2) if ttfts else 0.0,
            p95_itl_ms=round(itl_value, 2),
            itl_quality=itl_quality,
            gpu_utilization=round(gpu_utilization, 4),
            kv_cache_utilization=round(kv_value, 4) if kv_value is not None else 0.0,
            error_rate=round(errors / len(bucket), 4) if bucket else 0.0,
        )
        lines.append(record.model_dump_json())
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return windows
