"""Telemetry ITL quality is preserved from verify through reconcile."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from autopilot.models import DeploymentPlan, ReconcileResult
from autopilot.models.telemetry import TelemetryRecord
from autopilot.orchestrator import reconcile_workflow
from autopilot.reconciler.analyzer import analyze_telemetry
from autopilot.reconciler.decision_engine import decide_actions
from autopilot.reporter.metrics_exporter import generate_metrics
from autopilot.reporter.reconcile_reporter import generate_reconcile_report
from autopilot.verifier.bench import (
    BenchError,
    BenchResult,
    MetricsSample,
    RequestSample,
    summarize,
    write_telemetry,
)


def _plan() -> DeploymentPlan:
    return DeploymentPlan(
        gpu_pool="h800", gpu_type="H800-80GB", backend="vllm", replicas=2,
        tensor_parallel=4, pipeline_parallel=1, precision="bf16", kv_cache_dtype="auto",
        max_num_seqs=64, max_num_batched_tokens=8192,
        enable_prefix_cache=True, enable_chunked_prefill=True,
    )


def _records(qualities, *, itl=30.0, ttft=300.0, oom=0):
    start = datetime(2026, 6, 20, 10, tzinfo=UTC)
    return [
        TelemetryRecord(
            timestamp=(start + timedelta(minutes=5 * index)).isoformat(),
            request_rate=4, queue_depth=0, p95_ttft_ms=ttft,
            p95_itl_ms=itl, itl_quality=quality, gpu_utilization=0.1,
            kv_cache_utilization=0.2, oom_count=oom,
        )
        for index, quality in enumerate(qualities)
    ]


@pytest.mark.parametrize("quality", ["chunk_proxy", "missing"])
def test_unverified_itl_blocks_scale_down_and_healthy_report(quality):
    records = _records(["measured", "measured", quality, "measured", "measured"])
    analysis = analyze_telemetry(records)
    actions = decide_actions(_plan(), records, analysis)
    assert not actions
    assert analysis["scale_down_blocked_unverified_itl"]
    assert analysis["itl_quality_unverified"]["unverified_windows"] == 1
    assert analysis["itl"]["measured_windows"] == 4
    report = generate_reconcile_report(ReconcileResult(actions=actions, analysis_summary=analysis))
    assert "ITL is unverified" in report
    assert "Current deployment is within acceptable parameters" not in report
    metrics = generate_metrics(actions, analysis, _plan().model_dump())
    assert 'itl_quality_unverified' in metrics


def test_measured_windows_restore_scale_down_after_proxy_ages_out():
    records = _records(["chunk_proxy"] + ["measured"] * 5)
    analysis = analyze_telemetry(records)
    actions = decide_actions(_plan(), records, analysis)
    assert actions and actions[0].action == "scale_replicas"
    assert actions[0].to_value < actions[0].from_value
    assert "itl_quality_unverified" not in analysis


def test_proxy_breaks_itl_violation_streak_and_does_not_pollute_statistics():
    records = _records(
        ["measured", "measured", "chunk_proxy", "measured", "measured"], itl=100
    )
    records[2].p95_itl_ms = 9999
    analysis = analyze_telemetry(records)
    actions = decide_actions(_plan(), records, analysis)
    assert not actions
    assert analysis["pending_itl_violations"] == 2
    assert analysis["itl"]["max"] == 100


def test_unverified_itl_preserves_oom_and_ttft_safety_actions():
    records = _records(["missing"] * 5, oom=1)
    analysis = analyze_telemetry(records)
    actions = decide_actions(_plan(), records, analysis)
    assert actions and actions[0].action in {"adjust_max_num_seqs", "scale_replicas", "change_kv_cache_dtype"}
    records = _records(["chunk_proxy"] * 5, ttft=2000)
    analysis = analyze_telemetry(records)
    actions = decide_actions(_plan(), records, analysis)
    assert actions
    assert any("TTFT" in action.reason for action in actions)


def test_forecast_capacity_uses_only_measured_itl_windows():
    records = _records(["chunk_proxy"] * 6)
    analysis = analyze_telemetry(records)
    decide_actions(_plan(), records, analysis, forecast_period_windows=2)
    sizing = analysis["forecast_sizing"]
    assert sizing["unverified_itl_windows"] == 6
    assert sizing["zero_replica_windows"] == 0
    assert sizing["capacity_per_replica_rps"] is None


@pytest.mark.parametrize(
    ("chunks", "expected_quality", "expected_itl"),
    [([12.0, 24.0], "chunk_proxy", 24.0), ([], "missing", 0.0)],
)
def test_opt_in_proxy_telemetry_is_tagged_and_safe_through_reconcile(
    tmp_path: Path, chunks, expected_quality, expected_itl
):
    samples = [
        RequestSample(ttft_ms=30, inter_chunk_ms=chunks, end_offset_s=i * 300 + 1)
        for i in range(5)
    ]
    metrics = [
        MetricsSample(offset_s=i * 300 + 1, queue_depth=0,
                      kv_cache_usage=0.2, requests_processing=1)
        for i in range(5)
    ]
    result = BenchResult(samples=samples, wall_seconds=1500, metrics_samples=metrics)
    telemetry_path = tmp_path / "telemetry.jsonl"
    with pytest.raises(BenchError, match="no measured TTFT or per-token ITL"):
        write_telemetry(result, 0.2, telemetry_path, window_seconds=300, total_slots=64)
    assert not telemetry_path.exists()
    assert write_telemetry(
        result, 0.2, telemetry_path, window_seconds=300, total_slots=64,
        start_time=1_700_000_000, allow_itl_proxy=True,
    ) == 5
    rows = [json.loads(line) for line in telemetry_path.read_text().splitlines()]
    assert all(row["itl_quality"] == expected_quality and row["p95_itl_ms"] == expected_itl for row in rows)
    plan_path = tmp_path / "plan.yaml"
    plan_path.write_text(yaml.safe_dump(_plan().model_dump()))
    output_dir = tmp_path / "reconcile"
    reconciled = reconcile_workflow(
        plan_path=str(plan_path), telemetry_path=str(telemetry_path),
        output_dir=str(output_dir),
    )
    assert not reconciled.actions
    assert reconciled.analysis_summary["itl_quality_unverified"]
    assert "ITL is unverified" in (output_dir / "decision_log.md").read_text()


def test_partially_measured_window_cannot_be_mislabeled_measured(tmp_path: Path):
    samples = [
        RequestSample(ttft_ms=10, itl_ms=[10], end_offset_s=1),
        RequestSample(ttft_ms=10, inter_chunk_ms=[30], end_offset_s=2),
    ]
    result = BenchResult(samples=samples, wall_seconds=10)
    out = tmp_path / "telemetry.jsonl"
    assert summarize(result)["p95_itl_ms"] is None
    with pytest.raises(BenchError, match="no measured TTFT or per-token ITL"):
        write_telemetry(result, None, out)
    write_telemetry(result, None, out, allow_itl_proxy=True)
    record = json.loads(out.read_text())
    assert record["itl_quality"] == "chunk_proxy"
    assert record["p95_itl_ms"] == 30


def test_legacy_telemetry_defaults_to_measured_itl():
    record = _records(["measured"])[0]
    data = record.model_dump()
    data.pop("itl_quality")
    assert TelemetryRecord.model_validate(data).itl_quality == "measured"
