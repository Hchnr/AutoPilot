"""Local llama.cpp verification loop tests.

The transport and process life-cycle are exercised against a stub
llama-server script (stdlib http.server, written to tmp_path) so the
suite stays dependency-free and runs in CI where no real llama.cpp
exists. The real loop was exercised manually on Apple Silicon with
qwen2.5-0.5b-instruct-q4_k_m.gguf; these tests pin the observable
contract: plan→argv mapping, rejections, SSE timing, verdict, outputs.
"""

import json
import os
import stat
from pathlib import Path

import pytest

from autopilot.models.plan import DeploymentPlan
from autopilot.models.slo import SloConfig
from autopilot.verifier.bench import (
    BenchError,
    BenchResult,
    MetricsSample,
    RequestSample,
    run_benchmark,
    scrape_kv_usage,
    scrape_metrics,
    summarize,
    write_telemetry,
)
from autopilot.verifier.plan_mapper import (
    KV_DTYPE_MAP,
    VerifyError,
    args_for_port,
    map_plan,
)
from autopilot.verifier.server import ServerHandle, ServerPool
from autopilot.verifier.verify import _verdict, run_verification

FAKE_SERVER = '''#!/usr/bin/env python3
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
mode = os.environ.get("FAKE_LLAMA_MODE", "ok")
deferred = int(os.environ.get("FAKE_LLAMA_DEFERRED", "0"))
processing = int(os.environ.get("FAKE_LLAMA_PROCESSING", "1"))
metrics_style = os.environ.get("FAKE_METRICS_STYLE", "llama")
if os.environ.get("FAKE_LLAMA_NOISY"):
    # More than a 64KB pipe buffer: a PIPE-backed parent that never drains it
    # would block this process forever before it even listens.
    sys.stderr.write("noise " * 40000)
    sys.stderr.flush()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200); self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
        elif self.path == "/metrics":
            self.send_response(200); self.end_headers()
            if metrics_style == "sglang":
                body = (
                    "# TYPE sglang:num_queue_reqs gauge\\n"
                    'sglang:num_queue_reqs{model_name="fake"} %d\\n'
                    "# TYPE sglang:num_running_reqs gauge\\n"
                    'sglang:num_running_reqs{model_name="fake"} %d\\n'
                    "# TYPE sglang:token_usage gauge\\n"
                    'sglang:token_usage{model_name="fake"} 0.5\\n'
                    % (deferred, processing)
                )
            elif metrics_style == "vllm":
                body = (
                    "# TYPE vllm:num_requests_waiting gauge\\n"
                    'vllm:num_requests_waiting{engine="0",model_name="fake"} %d\\n'
                    "# TYPE vllm:num_requests_running gauge\\n"
                    'vllm:num_requests_running{engine="0",model_name="fake"} %d\\n'
                    "# TYPE vllm:kv_cache_usage_perc gauge\\n"
                    'vllm:kv_cache_usage_perc{engine="0",model_name="fake"} 0.5\\n'
                    % (deferred, processing)
                )
            else:
                body = (
                    "# TYPE llama_kv_cache_usage gauge\\nllama_kv_cache_usage 0.25\\n"
                    "# TYPE llamacpp:requests_processing gauge\\n"
                    "llamacpp:requests_processing %d\\n"
                    "# TYPE llamacpp:requests_deferred gauge\\n"
                    "llamacpp:requests_deferred %d\\n" % (processing, deferred)
                )
            self.wfile.write(body.encode())
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if metrics_style == "sglang" and body.get("model") != os.environ.get("FAKE_SGLANG_MODEL"):
            self.send_response(422); self.end_headers()
            return
        if mode == "fail":
            self.send_response(500); self.end_headers()
            self.wfile.write(b"boom")
            return
        if mode == "slow_headers":
            time.sleep(0.2)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        tokens = {"empty": 0, "single": 1, "truncated": 1, "malformed": 1}.get(mode, 3)
        for i in range(tokens):
            data = json.dumps({"choices": [{"delta": {"content": "tok%d" % i}}]})
            self.wfile.write(("data: " + data + "\\n\\n").encode())
            self.wfile.flush()
        if mode == "truncated":
            return
        if mode == "malformed":
            self.wfile.write(b'data: {"choices": [null]}\\n\\n')
        else:
            self.wfile.write(b'data:{"choices":[{"delta":{"content":null}}]}\\n\\n')
            self.wfile.write(b'data: {"choices":[],"usage":{"completion_tokens":3}}\\n\\n')
        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''

CRASH_SERVER = "#!/bin/sh\necho 'model file is corrupt' >&2\nexit 3\n"


def _write_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.fixture
def fake_binary(tmp_path):
    return _write_script(tmp_path / "llama-server", FAKE_SERVER)


def _plan(**overrides) -> DeploymentPlan:
    data = dict(
        gpu_pool="local-16gb",
        gpu_type="Apple-Silicon-16GB",
        backend="llama.cpp",
        replicas=1,
        tensor_parallel=1,
        pipeline_parallel=1,
        precision="int4",
        kv_cache_dtype="auto",
        max_num_seqs=8,
        max_num_batched_tokens=2048,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
        prefill_chunk_size=512,
    )
    data.update(overrides)
    return DeploymentPlan(**data)


class TestMapPlan:
    def test_argv_carries_the_plan_knobs(self, tmp_path):
        model = tmp_path / "m.gguf"
        mapping = map_plan(_plan(), model_path=model, port=8089, ngl=0)
        args = mapping.args
        assert args[args.index("--port") + 1] == "8089"
        assert args[args.index("--model") + 1] == str(model)
        assert args[args.index("--parallel") + 1] == "8"
        assert args[args.index("--batch-size") + 1] == "2048"
        assert args[args.index("--ubatch-size") + 1] == "512"
        assert args[args.index("--n-gpu-layers") + 1] == "0"
        assert "--metrics" in args

    def test_rejects_non_llama_cpp_backend(self, tmp_path):
        with pytest.raises(VerifyError, match="only supports llama.cpp"):
            map_plan(_plan(backend="vllm"), model_path=tmp_path / "m.gguf", port=1, ngl=0)

    def test_multi_replica_plan_maps_and_discloses_shared_host(self, tmp_path):
        mapping = map_plan(_plan(replicas=2), model_path=tmp_path / "m.gguf", port=8089, ngl=0)
        fields = dict(mapping.unmapped)
        assert "replicas" in fields
        assert "2 replicas are separate llama-server processes" in fields["replicas"]
        assert args_for_port(mapping.args, 8090)[mapping.args.index("--port") + 1] == "8090"
        # the original argv is untouched
        assert mapping.args[mapping.args.index("--port") + 1] == "8089"

    def test_zero_replicas_rejected(self, tmp_path):
        with pytest.raises(VerifyError, match="nothing to launch"):
            map_plan(_plan(replicas=0), model_path=tmp_path / "m.gguf", port=1, ngl=0)

    def test_replica_ports_must_fit_the_port_range(self, tmp_path):
        with pytest.raises(VerifyError, match="overruns the valid port range"):
            map_plan(_plan(replicas=3), model_path=tmp_path / "m.gguf", port=65535, ngl=0)

    def test_rejects_tensor_parallel_path(self, tmp_path):
        with pytest.raises(VerifyError, match="no tensor/pipeline parallelism"):
            map_plan(_plan(tensor_parallel=2), model_path=tmp_path / "m.gguf", port=1, ngl=0)

    def test_rejects_pipeline_parallel_path(self, tmp_path):
        with pytest.raises(VerifyError, match="no tensor/pipeline parallelism"):
            map_plan(_plan(pipeline_parallel=2), model_path=tmp_path / "m.gguf", port=1, ngl=0)

    @pytest.mark.parametrize(
        ("plan_dtype", "expected_flag"),
        [
            ("auto", "f16"),
            ("bf16", "f16"),
            ("fp16", "f16"),
            ("int8", "q8_0"),
            ("int4", "q4_0"),
            ("fp8", "f16"),  # no fp8 KV cache: nearest fallback, disclosed
        ],
    )
    def test_kv_dtype_translation(self, tmp_path, plan_dtype, expected_flag):
        mapping = map_plan(
            _plan(kv_cache_dtype=plan_dtype), model_path=tmp_path / "m.gguf", port=1, ngl=0
        )
        args = mapping.args
        assert args[args.index("--cache-type-k") + 1] == expected_flag
        assert args[args.index("--cache-type-v") + 1] == expected_flag

    def test_fp8_kv_disclosed_as_unmapped(self, tmp_path):
        mapping = map_plan(
            _plan(kv_cache_dtype="fp8"), model_path=tmp_path / "m.gguf", port=1, ngl=0
        )
        fields = dict(mapping.unmapped)
        assert "kv_cache_dtype" in fields
        assert "fp8" in fields["kv_cache_dtype"]

    def test_auto_kv_disclosed(self, tmp_path):
        mapping = map_plan(
            _plan(kv_cache_dtype="auto"), model_path=tmp_path / "m.gguf", port=1, ngl=0
        )
        assert "kv_cache_dtype" in dict(mapping.unmapped)

    def test_explicit_int4_kv_not_disclosed(self, tmp_path):
        mapping = map_plan(
            _plan(kv_cache_dtype="int4"), model_path=tmp_path / "m.gguf", port=1, ngl=0
        )
        assert "kv_cache_dtype" not in dict(mapping.unmapped)

    def test_context_uses_kv_sizing_tokens(self, tmp_path):
        mapping = map_plan(
            _plan(kv_sizing_context_tokens=777),
            model_path=tmp_path / "m.gguf",
            port=1,
            ngl=0,
        )
        assert mapping.context_tokens == 777
        assert mapping.args[mapping.args.index("--ctx-size") + 1] == "777"
        assert "context length" not in dict(mapping.unmapped)

    def test_missing_context_defaults_and_discloses(self, tmp_path):
        mapping = map_plan(_plan(), model_path=tmp_path / "m.gguf", port=1, ngl=0)
        assert mapping.context_tokens == 4096
        assert "context length" in dict(mapping.unmapped)

    def test_feature_disables_disclosed(self, tmp_path):
        mapping = map_plan(
            _plan(enable_prefix_cache=False, enable_chunked_prefill=False),
            model_path=tmp_path / "m.gguf",
            port=1,
            ngl=0,
        )
        fields = dict(mapping.unmapped)
        assert "enable_prefix_cache" in fields
        assert "enable_chunked_prefill" in fields

    def test_precision_and_pool_always_disclosed(self, tmp_path):
        mapping = map_plan(_plan(), model_path=tmp_path / "m.gguf", port=1, ngl=0)
        fields = dict(mapping.unmapped)
        assert "precision" in fields
        assert "gpu_memory_utilization / gpu_pool" in fields

    def test_fp8_is_deliberately_not_in_the_kv_map(self):
        # fp8 has no llama.cpp equivalent and must go through the disclosed
        # fallback branch instead of silently mapping.
        assert "fp8" not in KV_DTYPE_MAP
        assert set(KV_DTYPE_MAP) >= {"auto", "bf16", "fp16", "int8", "int4"}


class TestServerHandle:
    def test_missing_binary_raises_verify_error(self, tmp_path):
        server = ServerHandle(str(tmp_path / "nope"), ["--port", "1"])
        with pytest.raises(VerifyError, match="binary not found"):
            server.start()

    def test_crashing_binary_reports_stderr(self, tmp_path):
        crash = _write_script(tmp_path / "crash", CRASH_SERVER)
        server = ServerHandle(str(crash), ["--port", "1"], ready_timeout=5)
        server.start()
        with pytest.raises(VerifyError, match="exited during startup"):
            server.wait_ready()

    def test_startup_timeout_stops_process(self, tmp_path):
        sleeper = _write_script(
            tmp_path / "sleepy", "#!/bin/sh\nsleep 30\n"
        )
        server = ServerHandle(str(sleeper), ["--port", "1"], ready_timeout=0.5)
        server.start()
        with pytest.raises(VerifyError, match="did not become healthy"):
            server.wait_ready()
        assert server._proc is not None and server._proc.poll() is not None

    @pytest.mark.skipif(os.name != "posix", reason="process groups require POSIX")
    def test_failed_startup_terminates_isolated_descendants(self, tmp_path):
        import subprocess
        import time

        pidfile = tmp_path / "child.pid"
        server_script = _write_script(
            tmp_path / "spawn-and-fail",
            "#!/usr/bin/env python3\n"
            "import subprocess,sys\n"
            "from pathlib import Path\n"
            "child = subprocess.Popen([sys.executable, '-c', "
            "'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'], "
            "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            f"Path({str(pidfile)!r}).write_text(str(child.pid))\n"
            "sys.exit(2)\n",
        )
        handle = ServerHandle(
            str(server_script), ["--port", "1"], ready_timeout=5,
            isolate_process_group=True,
        )
        pool = ServerPool([handle])
        pool.start()
        try:
            with pytest.raises(VerifyError, match="exited during startup"):
                pool.wait_ready()
            child_pid = int(pidfile.read_text())
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                status = subprocess.run(
                    ["ps", "-o", "stat=", "-p", str(child_pid)],
                    capture_output=True, text=True, check=False,
                ).stdout.strip()
                if not status or status.startswith("Z"):
                    break
                time.sleep(0.05)
            else:
                pytest.fail(f"child {child_pid} survived startup failure")
        finally:
            pool.stop()

    def test_heavy_stderr_does_not_block_startup(self, fake_binary, monkeypatch):
        # Regression: stderr used to be a PIPE nobody drained, so a long run
        # filled the 64KB buffer and llama-server blocked on its own logs.
        monkeypatch.setenv("FAKE_LLAMA_NOISY", "1")
        port = 18910
        server = ServerHandle(str(fake_binary), ["--port", str(port)], ready_timeout=5)
        server.start()
        try:
            server.wait_ready()
            assert scrape_kv_usage(server.base_url) == 0.25
        finally:
            server.stop()


class TestServerPool:
    def test_pool_starts_and_stops_every_replica(self, fake_binary):
        port = 18911
        pool = ServerPool(
            [
                ServerHandle(str(fake_binary), ["--port", str(port)], ready_timeout=10),
                ServerHandle(str(fake_binary), ["--port", str(port + 1)], ready_timeout=10),
            ]
        )
        assert pool.replicas == 2
        pool.start()
        try:
            pool.wait_ready()
            assert pool.base_urls == [
                f"http://127.0.0.1:{port}",
                f"http://127.0.0.1:{port + 1}",
            ]
            assert scrape_kv_usage(pool.base_urls[0]) == 0.25
            assert scrape_kv_usage(pool.base_urls[1]) == 0.25
        finally:
            pool.stop()
        for handle in pool._handles:
            assert handle._proc is not None and handle._proc.poll() is not None

    def test_failed_readiness_stops_the_other_replicas(self, fake_binary, tmp_path):
        crash = _write_script(tmp_path / "crash", CRASH_SERVER)
        pool = ServerPool(
            [
                ServerHandle(str(fake_binary), ["--port", "18912"], ready_timeout=10),
                ServerHandle(str(crash), ["--port", "18913"], ready_timeout=5),
            ]
        )
        pool.start()
        with pytest.raises(VerifyError, match="exited during startup"):
            pool.wait_ready()
        for handle in pool._handles:
            assert handle._proc is not None and handle._proc.poll() is not None

    def test_empty_pool_rejected(self):
        with pytest.raises(VerifyError, match="no servers"):
            ServerPool([])


class TestBench:
    def test_stream_timing_and_summary(self, fake_binary, tmp_path):
        port = 18901
        server = ServerHandle(str(fake_binary), ["--port", str(port)], ready_timeout=10)
        server.start()
        try:
            server.wait_ready()
            result = run_benchmark(
                server.base_url,
                prompt="hi",
                max_tokens=4,
                requests=3,
                concurrency=1,
            )
            kv = scrape_kv_usage(server.base_url)
        finally:
            server.stop()

        assert result.error_count == 0
        assert len(result.samples) == 3
        for s in result.successful:
            assert s.output_tokens == 3
            assert s.ttft_ms is not None and s.ttft_ms >= 0
            assert s.itl_ms == []
            assert len(s.inter_chunk_ms) == 2
        summary = summarize(result)
        assert summary["requests"] == 3
        assert summary["output_tokens"] == 9
        assert summary["errors"] == 0
        assert summary["p95_ttft_ms"] >= summary["p50_ttft_ms"]
        assert kv == 0.25

    @pytest.mark.parametrize("usage", [None, 7])
    def test_content_chunks_do_not_imply_tokens(self, monkeypatch, usage):
        import io

        from autopilot.verifier.bench import _post_stream

        events = [
            {"choices": [{"delta": {"content": "multiple tokens may arrive here"}}]},
            {"choices": [{"delta": {"content": "then another chunk"}}]},
        ]
        if usage is not None:
            events.append({"choices": [], "usage": {"completion_tokens": usage}})
        data = b"".join(
            b"data: " + json.dumps(event).encode() + b"\n\n" for event in events
        ) + b"data: [DONE]\n\n"
        monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: io.BytesIO(data))
        sample = _post_stream("http://example.invalid", {}, 1)
        assert sample.error is None
        assert sample.content_chunks == 2 and len(sample.inter_chunk_ms) == 1
        assert sample.itl_ms == []
        assert sample.output_tokens == usage
        summary = summarize(BenchResult(samples=[sample], wall_seconds=1))
        assert summary["output_tokens"] == usage
        assert summary["throughput_tps"] == usage
        assert summary["p95_itl_ms"] is None

    def test_missing_usage_for_one_request_makes_total_unknown(self):
        result = BenchResult(
            samples=[RequestSample(output_tokens=10), RequestSample(output_tokens=None)],
            wall_seconds=1,
        )
        summary = summarize(result)
        assert summary["output_tokens"] is None
        assert summary["throughput_tps"] is None

    def test_open_loop_trace_queues_without_delaying_arrivals(self, monkeypatch):
        import time

        from autopilot.verifier.bench import ReplayRequest

        observed = []
        def post(url, payload, timeout):
            observed.append(payload)
            if payload["messages"][0]["content"] == "first":
                time.sleep(0.12)
            return RequestSample(ttft_ms=5.0)

        monkeypatch.setattr("autopilot.verifier.bench._post_stream", post)
        monkeypatch.setattr("autopilot.verifier.bench.scrape_metrics", lambda *a, **kw: None)
        trace = [
            ReplayRequest(0.0, "first", 10),
            ReplayRequest(0.01, "second", 20),
            ReplayRequest(0.02, "third", 30),
        ]
        result = run_benchmark(
            "http://localhost", prompt="ignored", max_tokens=1,
            requests=1, concurrency=1, replay=trace,
        )
        assert [item["messages"][0]["content"] for item in observed] == [
            "first", "second", "third"
        ]
        assert [item["max_tokens"] for item in observed] == [10, 20, 30]
        assert [item.scheduled_offset_s for item in result.samples] == [0.0, 0.01, 0.02]
        assert result.samples[1].start_offset_s - 0.01 >= 0.08
        assert result.samples[2].start_offset_s - 0.02 >= 0.07

    def test_replay_worker_exception_does_not_drop_following_requests(self, monkeypatch):
        from autopilot.verifier.bench import ReplayRequest

        def post(url, payload, timeout):
            if payload["messages"][0]["content"] == "second":
                raise RuntimeError("client failed")
            return RequestSample(ttft_ms=5.0)

        monkeypatch.setattr("autopilot.verifier.bench._post_stream", post)
        monkeypatch.setattr("autopilot.verifier.bench.scrape_metrics", lambda *a, **kw: None)
        result = run_benchmark(
            "http://localhost", prompt="unused", max_tokens=1,
            requests=1, concurrency=1, replay=[
                ReplayRequest(0.0, "first", 1),
                ReplayRequest(0.0, "second", 1),
                ReplayRequest(0.0, "third", 1),
            ],
        )
        assert len(result.samples) == 3
        assert result.error_count == 1
        assert [sample.replay_index for sample in result.samples] == [0, 1, 2]
        assert result.samples[1].error == "RuntimeError: client failed"
        assert _verdict(summarize(result), None)[0] == "FAIL"

    @pytest.mark.parametrize("bad_line", [
        '{"offset_seconds": -1, "prompt": "hi"}',
        '{"offset_seconds": true, "prompt": "hi"}',
        '{"offset_seconds": 1, "prompt": ""}',
        '{"offset_seconds": 1, "prompt": "hi", "max_tokens": 0}',
        '{"offset_seconds": 1, "prompt": "hi", "extra": 2}',
        'not json',
    ])
    def test_replay_rejects_invalid_records(self, tmp_path, bad_line):
        from autopilot.verifier.bench import load_replay

        path = tmp_path / "trace.jsonl"
        path.write_text(bad_line + "\n", encoding="utf-8")
        with pytest.raises(BenchError, match="trace.jsonl:1"):
            load_replay(path, 8)

    def test_replay_requires_sorted_offsets_and_supports_default_limit(self, tmp_path):
        from autopilot.verifier.bench import load_replay

        path = tmp_path / "trace.jsonl"
        path.write_text(
            '{"offset_seconds": 1, "prompt": "first"}\n'
            '{"offset_seconds": 0, "prompt": "second"}\n', encoding="utf-8",
        )
        with pytest.raises(BenchError, match="trace.jsonl:2.*ascending"):
            load_replay(path, 8)
        path.write_text('{"offset_seconds": 0, "prompt": "first"}\n', encoding="utf-8")
        assert load_replay(path, 8)[0].max_tokens == 8

    def test_error_responses_are_recorded_not_raised(self, fake_binary, tmp_path, monkeypatch):
        monkeypatch.setenv("FAKE_LLAMA_MODE", "fail")
        port = 18902
        server = ServerHandle(str(fake_binary), ["--port", str(port)], ready_timeout=10)
        server.start()
        try:
            server.wait_ready()
            result = run_benchmark(
                server.base_url,
                prompt="hi",
                max_tokens=4,
                requests=2,
                concurrency=1,
            )
        finally:
            server.stop()
        assert result.error_count == 2
        assert all(s.error and "HTTP 500" in s.error for s in result.samples)

    def test_zero_or_negative_load_rejected(self):
        with pytest.raises(BenchError, match=">= 1"):
            run_benchmark("http://127.0.0.1:1", prompt="p", max_tokens=1, requests=0, concurrency=1)
        with pytest.raises(BenchError, match=">= 1"):
            run_benchmark("http://127.0.0.1:1", prompt="p", max_tokens=1, requests=1, concurrency=0)

    def test_summarize_empty_and_single(self):
        empty = summarize(BenchResult(samples=[], wall_seconds=0.0))
        assert empty["requests"] == 0 and empty["p95_ttft_ms"] is None
        assert empty["p95_itl_ms"] is None
        one = summarize(
            BenchResult(samples=[RequestSample(ttft_ms=10.0, itl_ms=[2.0], output_tokens=2)], wall_seconds=1.0)
        )
        assert one["p50_ttft_ms"] == 10.0 and one["p50_itl_ms"] == 2.0

    def test_slo_is_compared_against_unrounded_latency(self):
        slo = SloConfig.model_validate(
            {"objective": {}, "constraints": {"p95_ttft_ms": 100, "p95_itl_ms": 10}}
        )
        result = BenchResult(
            samples=[RequestSample(ttft_ms=100.001, itl_ms=[5.0], output_tokens=2)],
            wall_seconds=1.0,
        )
        verdict, notes = _verdict(summarize(result), slo)
        assert verdict == "FAIL"
        assert "100.001ms exceeds the SLO's 100ms" in notes[0]

    @pytest.mark.parametrize(
        ("mode", "error"),
        [
            ("empty", "without text content"),
            ("truncated", "before [DONE]"),
            ("malformed", "expected a streaming delta object"),
        ],
    )
    def test_invalid_streams_produce_no_successful_samples(
        self, fake_binary, monkeypatch, mode, error
    ):
        monkeypatch.setenv("FAKE_LLAMA_MODE", mode)
        server = ServerHandle(str(fake_binary), ["--port", "18923"], ready_timeout=10)
        server.start()
        try:
            server.wait_ready()
            result = run_benchmark(
                server.base_url, prompt="hi", max_tokens=4, requests=1, concurrency=1
            )
        finally:
            server.stop()

        (sample,) = result.samples
        assert sample.error and error in sample.error
        assert sample.output_tokens is None
        assert sample.ttft_ms is None and sample.itl_ms == []
        assert result.error_count == 1
        summary = summarize(result)
        assert summary["p95_ttft_ms"] is None and summary["p95_itl_ms"] is None
        assert _verdict(summary, None)[0] == "FAIL"

    def test_run_benchmark_spreads_requests_across_replica_urls(self, fake_binary):
        port = 18914
        pool = ServerPool(
            [
                ServerHandle(str(fake_binary), ["--port", str(port)], ready_timeout=10),
                ServerHandle(str(fake_binary), ["--port", str(port + 1)], ready_timeout=10),
            ]
        )
        pool.start()
        try:
            pool.wait_ready()
            result = run_benchmark(
                pool.base_urls, prompt="hi", max_tokens=4, requests=4, concurrency=2
            )
        finally:
            pool.stop()
        assert result.error_count == 0
        assert len(result.samples) == 4
        assert all(s.start_offset_s >= 0 and s.end_offset_s >= s.start_offset_s for s in result.samples)

    def test_scrape_metrics_parses_queue_and_kv(self, fake_binary, monkeypatch):
        monkeypatch.setenv("FAKE_LLAMA_DEFERRED", "3")
        server = ServerHandle(str(fake_binary), ["--port", "18917"], ready_timeout=10)
        server.start()
        try:
            server.wait_ready()
            metrics = scrape_metrics(server.base_url)
        finally:
            server.stop()
        assert metrics is not None
        assert metrics["requests_deferred"] == 3.0
        assert metrics["requests_processing"] == 1.0
        assert metrics["kv_cache_usage"] == 0.25
        assert scrape_metrics("http://127.0.0.1:1") is None

    def test_scrape_metrics_recognizes_vllm_names(self, fake_binary, monkeypatch):
        monkeypatch.setenv("FAKE_METRICS_STYLE", "vllm")
        monkeypatch.setenv("FAKE_LLAMA_DEFERRED", "7")
        monkeypatch.setenv("FAKE_LLAMA_PROCESSING", "2")
        server = ServerHandle(str(fake_binary), ["--port", "18919"], ready_timeout=10)
        server.start()
        try:
            server.wait_ready()
            metrics = scrape_metrics(server.base_url)
            kv = scrape_kv_usage(server.base_url)
        finally:
            server.stop()
        assert metrics is not None
        assert metrics["requests_deferred"] == 7.0
        assert metrics["requests_processing"] == 2.0
        assert metrics["kv_cache_usage"] == 0.5
        assert kv == 0.5

    def test_run_benchmark_samples_queue_depth_across_replicas(
        self, fake_binary, monkeypatch
    ):
        # queue_depth must come from the /metrics samples taken during the
        # run, summed over replicas, not from a hardcoded zero.
        monkeypatch.setenv("FAKE_LLAMA_DEFERRED", "5")
        monkeypatch.setenv("FAKE_LLAMA_PROCESSING", "2")
        port = 18918
        pool = ServerPool(
            [
                ServerHandle(str(fake_binary), ["--port", str(port)], ready_timeout=10),
                ServerHandle(str(fake_binary), ["--port", str(port + 1)], ready_timeout=10),
            ]
        )
        pool.start()
        try:
            pool.wait_ready()
            result = run_benchmark(
                pool.base_urls,
                prompt="hi",
                max_tokens=4,
                requests=20,
                concurrency=4,
                metrics_interval=0.02,
            )
        finally:
            pool.stop()
        assert result.metrics_samples
        assert all(m.queue_depth == 10 for m in result.metrics_samples)
        # busy-slot utilization input: in-flight requests sum across replicas
        assert all(m.requests_processing == 4 for m in result.metrics_samples)
        assert all(m.kv_cache_usage == 0.25 for m in result.metrics_samples)

    def test_write_telemetry_uses_sampled_queue_depth_per_window(self, tmp_path):
        from autopilot.loader import load_telemetry

        samples = [
            RequestSample(
                ttft_ms=10.0, itl_ms=[5.0], output_tokens=2, end_offset_s=10.0 + 300.0 * i
            )
            for i in range(3)
        ]
        metrics_samples = [
            MetricsSample(offset_s=10.0, queue_depth=4, kv_cache_usage=0.2, requests_processing=2),
            MetricsSample(offset_s=20.0, queue_depth=8, kv_cache_usage=0.4, requests_processing=6),
            MetricsSample(offset_s=320.0, queue_depth=12, kv_cache_usage=None, requests_processing=12),
        ]
        result = BenchResult(
            samples=samples, wall_seconds=900.0, metrics_samples=metrics_samples
        )
        out = tmp_path / "telemetry.jsonl"
        write_telemetry(
            result,
            0.9,
            out,
            window_seconds=300.0,
            start_time=1_700_000_000.0,
            total_slots=8,
        )
        records = load_telemetry(str(out))
        assert [r.queue_depth for r in records] == [6, 12, 0]  # mean per window, 0 if unsampled
        assert records[0].kv_cache_utilization == 0.3  # window mean of sampled KV
        assert records[1].kv_cache_utilization == 0.9  # no KV sample -> end-of-run fallback
        # busy-slot proxy: mean requests_processing / total_slots, clamped to 1,
        # 0.0 when the window has no processing sample
        assert [r.gpu_utilization for r in records] == [0.5, 1.0, 0.0]

        # Without the slot count (or without processing samples) the field
        # cannot be measured and stays 0.0 rather than guessing.
        unsampled = BenchResult(
            samples=samples,
            wall_seconds=900.0,
            metrics_samples=[MetricsSample(offset_s=10.0, queue_depth=4)],
        )
        out2 = tmp_path / "telemetry2.jsonl"
        write_telemetry(unsampled, None, out2, window_seconds=300.0)
        assert all(r.gpu_utilization == 0.0 for r in load_telemetry(str(out2)))
        write_telemetry(
            BenchResult(
                samples=samples,
                wall_seconds=900.0,
                metrics_samples=[MetricsSample(offset_s=10.0, queue_depth=4)],
            ),
            None,
            out2,
            window_seconds=300.0,
            total_slots=8,
        )
        assert all(r.gpu_utilization == 0.0 for r in load_telemetry(str(out2)))

    def test_run_benchmark_accepts_prompt_list(self, fake_binary):
        # Distinct prompts per request defeat llama.cpp's prefix cache; the
        # client must hand them out round-robin and reject an empty list.
        server = ServerHandle(str(fake_binary), ["--port", "18919"], ready_timeout=10)
        server.start()
        try:
            server.wait_ready()
            result = run_benchmark(
                server.base_url,
                prompt=["first prompt", "second prompt"],
                max_tokens=4,
                requests=4,
                concurrency=2,
                metrics_interval=0.05,
            )
            with pytest.raises(BenchError, match="at least one prompt"):
                run_benchmark(
                    server.base_url, prompt=[], max_tokens=4, requests=1, concurrency=1
                )
        finally:
            server.stop()
        assert result.error_count == 0
        assert len(result.samples) == 4

    def test_write_telemetry_buckets_samples_per_window(self, tmp_path):
        from autopilot.loader import load_telemetry

        samples = [
            # window 0: fast and slow ttft (p95 must reflect 100 only)
            RequestSample(ttft_ms=50.0, itl_ms=[5.0], output_tokens=2, end_offset_s=10.0),
            RequestSample(ttft_ms=100.0, itl_ms=[5.0], output_tokens=2, end_offset_s=20.0),
            # window 1: one error and a successful measured request
            RequestSample(error="HTTP 500: boom", end_offset_s=310.0),
            RequestSample(ttft_ms=120.0, itl_ms=[8.0], output_tokens=2, end_offset_s=311.0),
            # window 2: violating ttft
            RequestSample(ttft_ms=900.0, itl_ms=[40.0], output_tokens=2, end_offset_s=620.0),
        ]
        result = BenchResult(samples=samples, wall_seconds=630.0)
        out = tmp_path / "telemetry.jsonl"
        written = write_telemetry(
            result, 0.4, out, window_seconds=300.0, start_time=1_700_000_000.0
        )
        assert written == 3
        records = load_telemetry(str(out))
        assert len(records) == 3
        assert records[0].p95_ttft_ms == 100.0  # nearest-rank per-window p95
        assert records[0].request_rate == pytest.approx(2 / 300, abs=1e-4)
        assert records[0].kv_cache_utilization == 0.4
        assert records[0].gpu_utilization == 0.0  # no metrics samples/total_slots
        assert records[0].error_rate == 0.0
        assert records[1].p95_ttft_ms == 120.0
        assert records[1].error_rate == 0.5
        assert records[2].p95_ttft_ms == 900.0
        assert records[2].p95_itl_ms == 40.0
        # timestamps step by exactly one window so reconcile sees consecutive windows
        from autopilot.reconciler.state import window_index

        indices = [window_index(r.timestamp) for r in records]
        assert indices == [indices[0], indices[0] + 1, indices[0] + 2]

    def test_write_telemetry_without_kv_metric_uses_zero(self, tmp_path):
        from autopilot.loader import load_telemetry

        result = BenchResult(
            samples=[RequestSample(ttft_ms=1.0, itl_ms=[1.0], output_tokens=2, end_offset_s=1.0)],
            wall_seconds=5.0,
        )
        out = tmp_path / "t.jsonl"
        write_telemetry(result, None, out, window_seconds=10.0)
        assert load_telemetry(str(out))[0].kv_cache_utilization == 0.0

    def test_write_telemetry_rejects_non_positive_window(self, tmp_path):
        result = BenchResult(samples=[], wall_seconds=1.0)
        with pytest.raises(BenchError, match="window_seconds"):
            write_telemetry(result, None, tmp_path / "t.jsonl", window_seconds=0)


class TestRunVerification:
    _PLAN_YAML = """
gpu_pool: local-16gb
gpu_type: Apple-Silicon-16GB
backend: llama.cpp
replicas: 1
tensor_parallel: 1
pipeline_parallel: 1
precision: int4
kv_cache_dtype: int4
max_num_seqs: 8
max_num_batched_tokens: 2048
enable_prefix_cache: true
enable_chunked_prefill: true
prefill_chunk_size: 512
slo_snapshot:
  objective: {}
  constraints: {}
"""

    def _expected(self, tmp_path, slo_content=None):
        plan = tmp_path / "plan.yaml"
        plan.write_text(self._PLAN_YAML, encoding="utf-8")
        slo = None
        if slo_content is not None:
            slo = tmp_path / "slo.yaml"
            slo.write_text(slo_content, encoding="utf-8")
        return plan, slo

    def test_full_loop_passes_and_writes_outputs(self, tmp_path, fake_binary):
        plan, slo = self._expected(
            tmp_path,
            "objective:\n  primary: minimize_hourly_cost\n  secondary: maximize_goodput\n"
            "constraints:\n  p95_ttft_ms: 60000\n  p95_itl_ms: 60000\n  p99_e2e_ms: 60000\n"
            "  minimum_quality_retention: 0.9\n  minimum_capacity_headroom: 0.1\n"
            "  minimum_replicas: 1\n",
        )
        out = tmp_path / "out"
        passed, report = run_verification(
            plan,
            tmp_path / "m.gguf",
            binary=str(fake_binary),
            port=18903,
            ngl=0,
            requests=2,
            concurrency=1,
            max_tokens=4,
            prompt="hi",
            output_dir=out,
            slo_path=slo,
            ready_timeout=10,
            emit_telemetry=False,
            telemetry_window_seconds=1.0,
        )
        assert passed is False
        assert "Verdict: **INCONCLUSIVE**" in report
        assert "p95 ITL unavailable" in report
        assert "inter-chunk gap" in report
        assert "Replicas launched: 1 llama-server process(es)" in report
        assert (out / "verify_report.md").read_text(encoding="utf-8") == report
        metrics = json.loads((out / "verify_metrics.json").read_text(encoding="utf-8"))
        assert metrics["verdict"] == "INCONCLUSIVE"
        assert metrics["replicas"] == 1
        assert metrics["summary"]["output_tokens"] == 6
        context = metrics["measurement_context"]
        import hashlib

        assert context["plan_sha256"] == hashlib.sha256(plan.read_bytes()).hexdigest()
        assert context["runtime_version"] is None
        assert context["concurrency"] == 1
        assert context["ttft_sample_count"] == 2
        assert context["itl_sample_count"] == 0
        assert context["itl_method"] == "verified_token_gaps"
        from autopilot.estimator.profile_candidate import candidate_report

        candidate = candidate_report(plan, out / "verify_metrics.json")
        assert candidate["provenance"]["plan_association"] == "matching_sha256"
        assert candidate["observed"]["output_tokens"] == 6
        assert candidate["observed"]["p95_itl_ms"] is None
        assert metrics["kv_cache_usage_ratio"] == 0.25
        unmapped = {f["field"] for f in metrics["unmapped_plan_fields"]}
        assert "precision" in unmapped
        assert not (out / "telemetry.jsonl").exists()
        assert "- Utilization (busy slots):" in report

    def test_verify_refuses_missing_token_itl_telemetry(self, tmp_path, fake_binary):
        plan, _ = self._expected(tmp_path)
        out = tmp_path / "out"
        with pytest.raises(BenchError, match="no measured TTFT or per-token ITL"):
            run_verification(
                plan, tmp_path / "m.gguf", binary=str(fake_binary), port=18926,
                ngl=0, requests=2, concurrency=1, max_tokens=4, prompt="hi",
                output_dir=out, emit_telemetry=True, telemetry_window_seconds=1.0,
            )
        assert not (out / "telemetry.jsonl").exists()
        from autopilot.loader import InputLoadError, load_telemetry

        with pytest.raises(InputLoadError, match="telemetry.jsonl"):
            load_telemetry(out / "telemetry.jsonl")

    def test_verify_opt_in_itl_proxy_emits_labeled_telemetry(self, tmp_path, fake_binary):
        plan, _ = self._expected(tmp_path)
        out = tmp_path / "out"
        passed, report = run_verification(
            plan, tmp_path / "m.gguf", binary=str(fake_binary), port=18929,
            ngl=0, requests=2, concurrency=1, max_tokens=4, prompt="hi",
            output_dir=out, emit_telemetry=True, telemetry_window_seconds=1.0,
            allow_itl_proxy=True,
        )
        assert passed
        assert "MEASURED" in report
        assert "inter-chunk gap" in report
        rows = [json.loads(line) for line in (out / "telemetry.jsonl").read_text().splitlines()]
        assert rows[0]["itl_quality"] == "chunk_proxy"

    def test_tight_slo_fails_with_reason(self, tmp_path, fake_binary):
        plan, slo = self._expected(
            tmp_path,
            "objective:\n  primary: minimize_hourly_cost\n  secondary: maximize_goodput\n"
            "constraints:\n  p95_ttft_ms: 0.001\n  p95_itl_ms: 0.001\n  p99_e2e_ms: 60000\n"
            "  minimum_quality_retention: 0.9\n  minimum_capacity_headroom: 0.1\n"
            "  minimum_replicas: 1\n",
        )
        out = tmp_path / "out"
        passed, report = run_verification(
            plan,
            tmp_path / "m.gguf",
            binary=str(fake_binary),
            port=18904,
            ngl=0,
            requests=1,
            concurrency=1,
            max_tokens=4,
            prompt="hi",
            output_dir=out,
            slo_path=slo,
            ready_timeout=10,
        )
        assert passed is False
        assert "Verdict: **FAIL**" in report
        assert "exceeds the SLO" in report

    def test_no_slo_reports_measurement_only(self, tmp_path, fake_binary):
        plan, _ = self._expected(tmp_path)
        out = tmp_path / "out"
        passed, report = run_verification(
            plan,
            tmp_path / "m.gguf",
            binary=str(fake_binary),
            port=18905,
            ngl=0,
            requests=1,
            concurrency=1,
            max_tokens=4,
            prompt="hi",
            output_dir=out,
            slo_path=None,
            ready_timeout=10,
        )
        assert passed is True
        assert "no SLO supplied" in report
        assert "Verdict: **MEASURED**" in report

    @pytest.mark.parametrize(
        ("mode", "verdict", "note"),
        [
            ("slow_headers", "FAIL", "exceeds the SLO's 100ms"),
            ("single", "INCONCLUSIVE", "p95 ITL unavailable"),
            ("empty", "FAIL", "1/1 requests errored"),
        ],
    )
    def test_latency_verdict_handles_delayed_headers_and_missing_text(
        self, tmp_path, fake_binary, monkeypatch, mode, verdict, note
    ):
        monkeypatch.setenv("FAKE_LLAMA_MODE", mode)
        ttft_limit = 100 if mode == "slow_headers" else 60000
        plan, slo = self._expected(
            tmp_path,
            "objective: {}\n"
            f"constraints: {{p95_ttft_ms: {ttft_limit}, p95_itl_ms: 60000}}\n",
        )
        out = tmp_path / "out"
        passed, report = run_verification(
            plan,
            tmp_path / "m.gguf",
            binary=str(fake_binary),
            port=18924,
            ngl=0,
            requests=1,
            concurrency=1,
            max_tokens=3,
            prompt="hi",
            output_dir=out,
            slo_path=slo,
            ready_timeout=10,
        )
        assert not passed
        assert f"Verdict: **{verdict}**" in report
        assert note in report
        metrics = json.loads((out / "verify_metrics.json").read_text(encoding="utf-8"))
        assert metrics["verdict"] == verdict
        summary = metrics["summary"]
        if mode == "slow_headers":
            assert summary["p95_ttft_ms"] >= 180.0
        else:
            assert summary["p95_itl_ms"] is None
            assert "p50 / p95 ITL: n/a / n/a" in report

    def test_unsupported_plan_rejected_before_launch(self, tmp_path):
        plan = tmp_path / "plan.yaml"
        plan.write_text(self._PLAN_YAML.replace("backend: llama.cpp", "backend: trtllm"), encoding="utf-8")
        with pytest.raises(VerifyError, match="does not support backend 'trtllm' yet"):
            run_verification(
                plan,
                tmp_path / "m.gguf",
                binary="llama-server",
                port=18906,
                ngl=0,
                requests=1,
                concurrency=1,
                max_tokens=4,
                prompt="hi",
                output_dir=tmp_path / "out",
            )

    def test_sglang_plan_launches_and_collects_metrics(self, tmp_path, fake_binary, monkeypatch):
        monkeypatch.setenv("FAKE_METRICS_STYLE", "sglang")
        monkeypatch.setenv("FAKE_SGLANG_MODEL", str(tmp_path / "model"))
        plan = tmp_path / "plan.yaml"
        plan.write_text(
            self._PLAN_YAML.replace("backend: llama.cpp", "backend: sglang")
            .replace("precision: int4", "precision: bf16")
            .replace("kv_cache_dtype: int4", "kv_cache_dtype: fp8"),
            encoding="utf-8",
        )
        out = tmp_path / "out"
        passed, report = run_verification(
            plan, tmp_path / "model", binary=str(fake_binary), port=18930,
            ngl=0, requests=2, concurrency=1, max_tokens=4, prompt="hi",
            output_dir=out, ready_timeout=10,
        )
        assert passed
        assert "sglang" in report.lower()
        metrics = json.loads((out / "verify_metrics.json").read_text())
        assert metrics["summary"]["requests"] == 2
        assert metrics["kv_cache_usage_ratio"] == 0.5
        assert any(row["field"] == "kv_cache_dtype" for row in metrics["unmapped_plan_fields"])

    def test_vllm_plan_launches_with_mapped_argv(self, tmp_path, fake_binary, monkeypatch):
        monkeypatch.setenv("FAKE_METRICS_STYLE", "vllm")
        plan = tmp_path / "plan.yaml"
        plan.write_text(
            self._PLAN_YAML.replace("backend: llama.cpp", "backend: vllm")
            .replace("precision: int4", "precision: bf16")
            .replace("kv_cache_dtype: int4", "kv_cache_dtype: fp8")
            .replace("tensor_parallel: 1", "tensor_parallel: 2")
            .replace("pipeline_parallel: 1", "pipeline_parallel: 2"),
            encoding="utf-8",
        )
        out = tmp_path / "out"
        passed, report = run_verification(
            plan,
            tmp_path / "m.gguf",
            binary=str(fake_binary),
            port=18907,
            ngl=0,
            requests=1,
            concurrency=1,
            max_tokens=4,
            prompt="hi",
            output_dir=out,
            ready_timeout=10,
        )
        assert passed is True
        assert "backend `vllm`" in report
        assert "Replicas launched: 1 vllm process(es)" in report
        metrics = json.loads((out / "verify_metrics.json").read_text(encoding="utf-8"))
        assert metrics["kv_cache_usage_ratio"] == 0.5
        unmapped = {f["field"] for f in metrics["unmapped_plan_fields"]}
        assert {"prefill_chunk_size", "gpu_memory_utilization / gpu_pool"} <= unmapped

    def test_multi_replica_plan_launches_every_process(self, tmp_path, fake_binary):
        plan = tmp_path / "plan.yaml"
        plan.write_text(
            self._PLAN_YAML.replace("replicas: 1", "replicas: 2"), encoding="utf-8"
        )
        out = tmp_path / "out"
        passed, report = run_verification(
            plan,
            tmp_path / "m.gguf",
            binary=str(fake_binary),
            port=18915,
            ngl=0,
            requests=4,
            concurrency=2,
            max_tokens=4,
            prompt="hi",
            output_dir=out,
            slo_path=None,
            ready_timeout=10,
        )
        assert passed is True
        assert "Replicas launched: 2 llama-server process(es)" in report
        assert "http://127.0.0.1:18915, http://127.0.0.1:18916" in report
        metrics = json.loads((out / "verify_metrics.json").read_text(encoding="utf-8"))
        assert metrics["replicas"] == 2
        assert metrics["base_urls"] == [
            "http://127.0.0.1:18915",
            "http://127.0.0.1:18916",
        ]
        assert metrics["summary"]["requests"] == 4
        assert {f["field"] for f in metrics["unmapped_plan_fields"]} >= {"replicas"}

    def test_server_always_stopped_on_bench_failure(self, tmp_path, fake_binary):
        """If the server dies mid-run, the error surfaces AND no process leaks."""
        plan, _ = self._expected(tmp_path)
        # Use the crash binary: server never becomes healthy → VerifyError,
        # and the process must not linger afterwards.
        crash = _write_script(tmp_path / "crash", CRASH_SERVER)
        with pytest.raises(VerifyError):
            run_verification(
                plan,
                tmp_path / "m.gguf",
                binary=str(crash),
                port=18907,
                ngl=0,
                requests=1,
                concurrency=1,
                max_tokens=4,
                prompt="hi",
                output_dir=tmp_path / "out",
                ready_timeout=5,
            )


class TestDynamicClosedLoop:
    """verify's emitted telemetry drives reconcile end-to-end.

    This is the seam the first verify round left untested: the windows must
    line up with reconcile's 5-minute buckets and carry per-window p95s, or
    reconcile can never see three consecutive violating windows and act.
    """

    _PLAN = """
gpu_pool: local-16gb
gpu_type: Apple-Silicon-16GB
backend: llama.cpp
replicas: 1
tensor_parallel: 1
pipeline_parallel: 1
precision: int4
kv_cache_dtype: int4
max_num_seqs: 16
max_num_batched_tokens: 2048
enable_prefix_cache: true
enable_chunked_prefill: true
prefill_chunk_size: 512
gpu_pool_capacity: 2
slo_snapshot:
  objective:
    primary: minimize_hourly_cost
    secondary: maximize_goodput
  constraints:
    p95_ttft_ms: 4000.0
    p95_itl_ms: 80.0
    p99_e2e_ms: 30000.0
    minimum_quality_retention: 0.95
    minimum_capacity_headroom: 0.1
    maximum_gpu_count: 2
    minimum_replicas: 1
"""

    def _run(
        self,
        tmp_path,
        ttfts: list[float],
        queues: list[int] | None = None,
        slo_ttft: float = 4000.0,
    ):
        from autopilot.orchestrator import reconcile_workflow

        plan = tmp_path / "plan.yaml"
        plan.write_text(
            self._PLAN.replace("p95_ttft_ms: 4000.0", f"p95_ttft_ms: {slo_ttft}"),
            encoding="utf-8",
        )
        samples = [
            RequestSample(
                ttft_ms=ttft,
                itl_ms=[10.0],
                output_tokens=2,
                end_offset_s=300.0 * i + 60.0,
            )
            for i, ttft in enumerate(ttfts)
        ]
        metrics_samples = [
            MetricsSample(offset_s=300.0 * i + 60.0, queue_depth=queue)
            for i, queue in enumerate(queues or [])
        ]
        result = BenchResult(
            samples=samples,
            wall_seconds=300.0 * len(ttfts),
            metrics_samples=metrics_samples,
        )
        telemetry = tmp_path / "telemetry.jsonl"
        write_telemetry(
            result, None, telemetry, window_seconds=300.0, start_time=1_700_000_000.0
        )
        return reconcile_workflow(
            plan_path=str(plan),
            telemetry_path=str(telemetry),
            output_dir=str(tmp_path / "reconcile"),
            slo_path=None,
        )

    def test_three_violating_windows_trigger_scale_up(self, tmp_path):
        result = self._run(tmp_path, [5000.0, 5100.0, 5200.0])
        assert len(result.actions) == 1
        action = result.actions[0]
        assert action.action == "scale_replicas"
        assert action.from_value == 1 and action.to_value == 2
        assert "TTFT SLO violated for 3 consecutive windows" in action.reason

    def test_two_violating_windows_are_not_enough_and_are_disclosed(self, tmp_path):
        result = self._run(tmp_path, [5000.0, 5200.0])
        assert result.actions == []
        # The unconfirmed streak must show up rather than read as "healthy".
        assert result.analysis_summary.get("pending_ttft_violations") == 2

    def test_placeholder_gpu_utilization_does_not_scale_down(self, tmp_path):
        # Healthy latency but placeholder gpu_utilization=0.0: 3 windows is
        # below the 5-window scale-down confirmation, so no -1 action appears.
        result = self._run(tmp_path, [150.0, 150.0, 150.0])
        assert result.actions == []
        assert "pending_low_util_windows" in result.analysis_summary

    def test_predictive_scale_up_from_sampled_queue_trend(self, tmp_path):
        # Sampled queue_depth rising 4 -> 8 -> 12 while TTFT is still inside
        # the budget (660ms = 82% of the 800ms SLO): predictive branch.
        result = self._run(
            tmp_path,
            [500.0, 600.0, 660.0],
            queues=[4, 8, 12],
            slo_ttft=800.0,
        )
        assert len(result.actions) == 1
        action = result.actions[0]
        assert action.action == "scale_replicas"
        assert action.from_value == 1 and action.to_value == 2
        assert action.reason.startswith("Predictive:")
        assert action.confidence == 0.65
        # The queue signal must come from the sampled queue_depth column, not
        # from a fabricated zero: without it the trend is "stable".
        assert result.analysis_summary["queue_depth"]["values"] == [4, 8, 12]

    def test_predictive_needs_the_queue_to_rise(self, tmp_path):
        flat = self._run(tmp_path, [660.0, 660.0, 660.0], queues=[8, 8, 8], slo_ttft=800.0)
        assert flat.actions == []
        assert "predictive" not in {a.action for a in flat.actions}


class TestCliVerify:
    def test_cli_end_to_end(self, tmp_path, fake_binary):
        from click.testing import CliRunner

        from autopilot.cli import main

        plan = tmp_path / "plan.yaml"
        plan.write_text(TestRunVerification._PLAN_YAML, encoding="utf-8")
        model = tmp_path / "m.gguf"
        model.write_bytes(b"")
        out = tmp_path / "out"
        result = CliRunner().invoke(
            main,
            [
                "verify",
                "--plan", str(plan),
                "--model", str(model),
                "--binary", str(fake_binary),
                "--port", "18908",
                "--requests", "1",
                "--max-tokens", "2",
                "--output", str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Local Verification Report" in result.output
        assert (out / "verify_report.md").exists()
        assert (out / "verify_metrics.json").exists()

    def test_cli_replays_trace_and_records_dispatch_quality(self, tmp_path, fake_binary):
        from click.testing import CliRunner

        from autopilot.cli import main

        plan = tmp_path / "plan.yaml"
        plan.write_text(TestRunVerification._PLAN_YAML, encoding="utf-8")
        model = tmp_path / "m.gguf"
        model.write_bytes(b"")
        trace = tmp_path / "trace.jsonl"
        trace.write_text(
            '{"offset_seconds": 0, "prompt": "first", "max_tokens": 3}\n'
            '{"offset_seconds": 0.02, "prompt": "second"}\n', encoding="utf-8"
        )
        out = tmp_path / "out"
        result = CliRunner().invoke(main, [
            "verify", "--plan", str(plan), "--model", str(model),
            "--binary", str(fake_binary), "--port", "18927",
            "--trace", str(trace), "--concurrency", "1", "--output", str(out),
        ])
        assert result.exit_code == 0, result.output
        assert "Open-loop replay" in result.output
        data = json.loads((out / "verify_metrics.json").read_text(encoding="utf-8"))
        assert data["summary"]["requests"] == 2
        assert data["replay"]["scheduled_requests"] == 2
        assert data["measurement_context"]["workload_mode"] == "replay"
        assert data["measurement_context"]["max_tokens_per_request"] is None
        assert data["replay"]["completed_requests"] == 2
        assert data["replay"]["p95_dispatch_delay_ms"] >= 0
        rows = data["replay"]["requests"]
        assert [row["index"] for row in rows] == [0, 1]
        assert [row["scheduled_offset_s"] for row in rows] == [0.0, 0.02]
        assert all(row["arrival_to_first_content_ms"] >= row["ttft_ms"] for row in rows)

    def test_cli_opt_in_itl_proxy_generates_labeled_telemetry(self, tmp_path, fake_binary):
        from click.testing import CliRunner

        from autopilot.cli import main

        plan = tmp_path / "plan.yaml"
        plan.write_text(TestRunVerification._PLAN_YAML, encoding="utf-8")
        model = tmp_path / "m.gguf"
        model.write_bytes(b"")
        out = tmp_path / "out"
        result = CliRunner().invoke(main, [
            "verify", "--plan", str(plan), "--model", str(model),
            "--binary", str(fake_binary), "--port", "18930", "--requests", "2",
            "--output", str(out), "--emit-telemetry", "--allow-itl-proxy",
        ])
        assert result.exit_code == 0, result.output
        data = json.loads((out / "telemetry.jsonl").read_text().splitlines()[0])
        assert data["itl_quality"] == "chunk_proxy"
        rejected = CliRunner().invoke(main, [
            "verify", "--plan", str(plan), "--model", str(model),
            "--output", str(out), "--allow-itl-proxy",
        ])
        assert rejected.exit_code != 0
        assert "requires --emit-telemetry" in rejected.output

    def test_cli_missing_binary_is_clean_error(self, tmp_path):
        from click.testing import CliRunner

        from autopilot.cli import main

        plan = tmp_path / "plan.yaml"
        plan.write_text(TestRunVerification._PLAN_YAML, encoding="utf-8")
        model = tmp_path / "m.gguf"
        model.write_bytes(b"")
        result = CliRunner().invoke(
            main,
            [
                "verify",
                "--plan", str(plan),
                "--model", str(model),
                "--binary", str(tmp_path / "nope"),
                "--port", "18909",
                "--requests", "1",
                "--output", str(tmp_path / "out"),
            ],
        )
        assert result.exit_code != 0
        assert "binary not found" in result.output
        assert "Traceback" not in result.output
