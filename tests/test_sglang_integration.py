"""Optional end-to-end test against an actual local SGLang installation.

Set AUTOPILOT_SGLANG_PYTHON to the Python executable containing SGLang and
AUTOPILOT_SGLANG_MODEL to an existing local Hugging Face checkpoint directory.
The normal suite skips this test and never downloads a model.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest

from autopilot.verifier.server import ServerHandle
from autopilot.verifier.verify import run_verification

pytestmark = pytest.mark.sglang_integration

PYTHON = os.environ.get("AUTOPILOT_SGLANG_PYTHON")
MODEL = os.environ.get("AUTOPILOT_SGLANG_MODEL")


@pytest.mark.skipif(
    not (PYTHON and MODEL),
    reason="set AUTOPILOT_SGLANG_PYTHON and AUTOPILOT_SGLANG_MODEL for a real SGLang run",
)
def test_real_sglang_verify_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert PYTHON and MODEL
    assert Path(PYTHON).is_file() and os.access(PYTHON, os.X_OK), "Python must be an executable file"
    assert Path(MODEL).is_dir(), "model must be a local checkpoint directory"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    plan = tmp_path / "plan.yaml"
    plan.write_text(
        """\
gpu_pool: local-verify
gpu_type: local-device
backend: sglang
replicas: 1
tensor_parallel: 1
pipeline_parallel: 1
precision: bf16
kv_cache_dtype: auto
max_num_seqs: 4
max_num_batched_tokens: 1024
enable_prefix_cache: true
enable_chunked_prefill: true
prefill_chunk_size: 256
kv_sizing_context_tokens: 1024
slo_snapshot:
  objective: {}
  constraints: {}
""",
        encoding="utf-8",
    )
    slo = tmp_path / "slo.yaml"
    slo.write_text(
        """\
objective:
  primary: minimize_hourly_cost
  secondary: maximize_goodput
constraints:
  p95_ttft_ms: 60000
  p95_itl_ms: 60000
  p99_e2e_ms: 120000
  minimum_quality_retention: 0.9
  minimum_capacity_headroom: 0.1
  minimum_replicas: 1
""",
        encoding="utf-8",
    )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    handles: list[ServerHandle] = []
    original_start = ServerHandle.start

    def track_start(handle: ServerHandle) -> None:
        original_start(handle)
        handles.append(handle)

    monkeypatch.setattr(ServerHandle, "start", track_start)
    output = tmp_path / "out"
    try:
        passed, report = run_verification(
            plan, Path(MODEL), binary=PYTHON, port=port, ngl=0,
            requests=4, concurrency=2, max_tokens=16,
            prompt="Say hello in one word.", output_dir=output, slo_path=slo,
            ready_timeout=300, emit_telemetry=False,
        )
    finally:
        # Verify cleanup even if startup, readiness or benchmarking raises.
        # This checks the launched parent, not GPU release by every descendant.
        for handle in handles:
            assert handle._proc is not None and handle._proc.poll() is not None
        if handles:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(1)
                assert sock.connect_ex(("127.0.0.1", port)) != 0, "server port remains open"

    assert len(handles) == 1
    assert passed is False, report
    assert "Verdict: **INCONCLUSIVE**" in report
    assert "backend `sglang`" in report
    metrics = json.loads((output / "verify_metrics.json").read_text(encoding="utf-8"))
    summary = metrics["summary"]
    assert summary["requests"] == 4 and summary["errors"] == 0
    assert summary["content_chunks"] >= 4
    assert summary["p95_ttft_ms"] is not None
    assert summary["p50_itl_ms"] is None and summary["p95_itl_ms"] is None
    assert metrics["measurement_context"]["ttft_sample_count"] == 4
    assert metrics["measurement_context"]["itl_sample_count"] == 0
    if summary["output_tokens"] is None:
        assert summary["throughput_tps"] is None
    else:
        assert summary["output_tokens"] >= 0
        assert summary["throughput_tps"] is not None and summary["throughput_tps"] >= 0
    assert not (output / "telemetry.jsonl").exists()
    kv = metrics["kv_cache_usage_ratio"]
    assert kv is None or 0 <= kv <= 1
