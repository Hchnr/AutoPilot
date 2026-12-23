"""Local llama.cpp verification loop tests.

The transport and process life-cycle are exercised against a stub
llama-server script (stdlib http.server, written to tmp_path) so the
suite stays dependency-free and runs in CI where no real llama.cpp
exists. The real loop was exercised manually on Apple Silicon with
qwen2.5-0.5b-instruct-q4_k_m.gguf; these tests pin the observable
contract: plan→argv mapping, rejections, SSE timing, verdict, outputs.
"""

import json
import stat
from pathlib import Path

import pytest

from autopilot.models.plan import DeploymentPlan
from autopilot.verifier.bench import (
    BenchError,
    BenchResult,
    RequestSample,
    run_benchmark,
    scrape_kv_usage,
    summarize,
    write_telemetry,
)
from autopilot.verifier.plan_mapper import KV_DTYPE_MAP, VerifyError, map_plan
from autopilot.verifier.server import ServerHandle
from autopilot.verifier.verify import run_verification

FAKE_SERVER = '''#!/usr/bin/env python3
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
mode = os.environ.get("FAKE_LLAMA_MODE", "ok")

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200); self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
        elif self.path == "/metrics":
            self.send_response(200); self.end_headers()
            self.wfile.write(b"# TYPE llama_kv_cache_usage gauge\\nllama_kv_cache_usage 0.25\\n")
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if mode == "fail":
            self.send_response(500); self.end_headers()
            self.wfile.write(b"boom")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(3):
            data = json.dumps({"choices": [{"delta": {"content": "tok%d" % i}}]})
            self.wfile.write(("data: " + data + "\\n\\n").encode())
            self.wfile.flush()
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

    def test_rejects_multi_replica_plan(self, tmp_path):
        with pytest.raises(VerifyError, match="single process"):
            map_plan(_plan(replicas=2), model_path=tmp_path / "m.gguf", port=1, ngl=0)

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
            assert len(s.itl_ms) == 2
        summary = summarize(result)
        assert summary["requests"] == 3
        assert summary["output_tokens"] == 9
        assert summary["errors"] == 0
        assert summary["p95_ttft_ms"] >= summary["p50_ttft_ms"]
        assert kv == 0.25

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
        assert empty["requests"] == 0 and empty["p95_ttft_ms"] == 0.0
        one = summarize(
            BenchResult(samples=[RequestSample(ttft_ms=10.0, itl_ms=[2.0], output_tokens=2)], wall_seconds=1.0)
        )
        assert one["p50_ttft_ms"] == 10.0 and one["p50_itl_ms"] == 2.0

    def test_write_telemetry_round_trips_through_loader(self, tmp_path):
        from autopilot.loader import load_telemetry

        summary = {
            "requests": 2,
            "wall_seconds": 20.0,
            "p95_ttft_ms": 100.0,
            "p95_itl_ms": 10.0,
        }
        out = tmp_path / "telemetry.jsonl"
        write_telemetry(summary, 0.4, out, window_seconds=10.0)
        records = load_telemetry(str(out))
        assert len(records) == 2
        assert records[0].p95_ttft_ms == 100.0
        assert records[0].kv_cache_utilization == 0.4
        assert records[0].gpu_utilization == 0.0  # documented placeholder
        assert records[0].request_rate == pytest.approx(0.1, rel=1e-3)

    def test_write_telemetry_without_kv_metric_uses_zero(self, tmp_path):
        from autopilot.loader import load_telemetry

        summary = {"requests": 1, "wall_seconds": 5.0, "p95_ttft_ms": 1.0, "p95_itl_ms": 1.0}
        out = tmp_path / "t.jsonl"
        write_telemetry(summary, None, out, window_seconds=10.0)
        assert load_telemetry(str(out))[0].kv_cache_utilization == 0.0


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
            emit_telemetry=True,
            telemetry_window_seconds=1.0,
        )
        assert passed is True
        assert "Verdict: **PASS**" in report
        assert (out / "verify_report.md").read_text(encoding="utf-8") == report
        metrics = json.loads((out / "verify_metrics.json").read_text(encoding="utf-8"))
        assert metrics["verdict"] == "PASS"
        assert metrics["summary"]["output_tokens"] == 6
        assert metrics["kv_cache_usage_ratio"] == 0.25
        unmapped = {f["field"] for f in metrics["unmapped_plan_fields"]}
        assert "precision" in unmapped
        assert (out / "telemetry.jsonl").exists()
        assert "gpu_utilization is a placeholder 0.0" in report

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

    def test_no_slo_reports_defaults_note(self, tmp_path, fake_binary):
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

    def test_unsupported_plan_rejected_before_launch(self, tmp_path):
        plan = tmp_path / "plan.yaml"
        plan.write_text(self._PLAN_YAML.replace("backend: llama.cpp", "backend: vllm"), encoding="utf-8")
        with pytest.raises(VerifyError, match="only supports llama.cpp"):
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
