"""Optional real vLLM integration tests.

These tests are skipped unless the environment points at a real vLLM binary
and model. They are executed locally on Apple Silicon with the `vllm-metal`
plugin and in the manual GPU workflow (`.github/workflows/vllm-gpu.yml`) on
CUDA runners; the normal CI suite stays dependency-free and uses stub servers.

Environment:
    AUTOPILOT_VLLM_BINARY   path to the vllm executable (required)
    AUTOPILOT_VLLM_MODEL    local HF checkpoint directory or HF model id
    AUTOPILOT_VLLM_GPUS     visible GPU count (default 1); TP/PP tests gate on it
    AUTOPILOT_VLLM_FP8      set to 1 to run the FP8 test (needs compute cap >= 8.9)
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest

from autopilot.verifier.verify import run_verification

pytestmark = pytest.mark.vllm_integration

BINARY = os.environ.get("AUTOPILOT_VLLM_BINARY")
MODEL = os.environ.get("AUTOPILOT_VLLM_MODEL")
GPU_COUNT = int(os.environ.get("AUTOPILOT_VLLM_GPUS", "1") or "1")
FP8 = os.environ.get("AUTOPILOT_VLLM_FP8") == "1"

requires_real_vllm = pytest.mark.skipif(
    not (BINARY and MODEL),
    reason="set AUTOPILOT_VLLM_BINARY and AUTOPILOT_VLLM_MODEL to run real vLLM tests",
)

SLO_YAML = """\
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
"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_plan(
    tmp_path: Path,
    *,
    precision: str = "bf16",
    tensor_parallel: int = 1,
    pipeline_parallel: int = 1,
) -> Path:
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        f"""\
gpu_pool: local-verify
gpu_type: local-device
backend: vllm
replicas: 1
tensor_parallel: {tensor_parallel}
pipeline_parallel: {pipeline_parallel}
precision: {precision}
kv_cache_dtype: auto
max_num_seqs: 4
max_num_batched_tokens: 1024
enable_prefix_cache: true
enable_chunked_prefill: true
prefill_chunk_size: 256
kv_sizing_context_tokens: 1024
slo_snapshot:
  objective: {{}}
  constraints: {{}}
""",
        encoding="utf-8",
    )
    return plan


def _run_real_vllm(
    tmp_path: Path,
    *,
    precision: str = "bf16",
    tensor_parallel: int = 1,
    pipeline_parallel: int = 1,
) -> tuple[bool, str, Path]:
    plan = _write_plan(
        tmp_path,
        precision=precision,
        tensor_parallel=tensor_parallel,
        pipeline_parallel=pipeline_parallel,
    )
    slo = tmp_path / "slo.yaml"
    slo.write_text(SLO_YAML, encoding="utf-8")
    out = tmp_path / "out"
    assert BINARY and MODEL
    passed, report = run_verification(
        plan,
        Path(MODEL),
        binary=BINARY,
        port=_free_port(),
        ngl=0,
        requests=4,
        concurrency=2,
        max_tokens=8,
        prompt="Say hello in one word.",
        output_dir=out,
        slo_path=slo,
        ready_timeout=180,
        emit_telemetry=True,
        telemetry_window_seconds=1.0,
    )
    return passed, report, out


@requires_real_vllm
def test_real_vllm_verify_end_to_end(tmp_path: Path) -> None:
    passed, report, out = _run_real_vllm(tmp_path)
    assert passed is False, report
    assert "Verdict: **INCONCLUSIVE**" in report
    assert "backend `vllm`" in report
    assert "vllm process(es)" in report
    metrics = json.loads((out / "verify_metrics.json").read_text(encoding="utf-8"))
    assert metrics["summary"]["errors"] == 0
    assert metrics["summary"]["content_chunks"] > 0
    assert metrics["kv_cache_usage_ratio"] is not None, "vLLM /metrics labels must parse"
    telemetry = (out / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    assert telemetry
    record = json.loads(telemetry[0])
    assert record["error_rate"] == 0.0
    assert record["p95_ttft_ms"] > 0


@requires_real_vllm
@pytest.mark.skipif(not FP8, reason="set AUTOPILOT_VLLM_FP8=1 on FP8-capable GPUs")
def test_real_vllm_fp8_precision(tmp_path: Path) -> None:
    passed, report, out = _run_real_vllm(tmp_path, precision="fp8")
    assert passed is False, report
    metrics = json.loads((out / "verify_metrics.json").read_text(encoding="utf-8"))
    unmapped = {field["field"] for field in metrics["unmapped_plan_fields"]}
    assert "precision" in unmapped  # fp8 is expressed via --quantization, disclosed


@requires_real_vllm
@pytest.mark.skipif(GPU_COUNT < 2, reason="requires at least 2 visible GPUs")
def test_real_vllm_tensor_parallel(tmp_path: Path) -> None:
    passed, report, out = _run_real_vllm(tmp_path, tensor_parallel=2)
    assert passed is False, report
    metrics = json.loads((out / "verify_metrics.json").read_text(encoding="utf-8"))
    assert metrics["summary"]["errors"] == 0
    assert "Verdict: **INCONCLUSIVE**" in (out / "verify_report.md").read_text(encoding="utf-8")


@requires_real_vllm
@pytest.mark.skipif(GPU_COUNT < 4, reason="requires at least 4 visible GPUs (TP=2, PP=2)")
def test_real_vllm_pipeline_parallel(tmp_path: Path) -> None:
    passed, report, out = _run_real_vllm(tmp_path, tensor_parallel=2, pipeline_parallel=2)
    assert passed is False, report
    metrics = json.loads((out / "verify_metrics.json").read_text(encoding="utf-8"))
    assert metrics["summary"]["errors"] == 0
