"""Tests for configurable control cadence (observation window + cooldown)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from autopilot.cli import main
from autopilot.models import DeploymentPlan
from autopilot.models.telemetry import TelemetryRecord
from autopilot.orchestrator import reconcile_workflow
from autopilot.reconciler.state import (
    STATE_IGNORED_WINDOW_MISMATCH,
    load_state,
    save_last_action_window,
    window_index,
)


def _plan() -> DeploymentPlan:
    return DeploymentPlan(
        gpu_pool="h800",
        gpu_type="H800-80GB",
        backend="vllm",
        replicas=2,
        tensor_parallel=4,
        pipeline_parallel=1,
        precision="bf16",
        kv_cache_dtype="auto",
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
    )


def _write_plan(tmp_path: Path) -> Path:
    path = tmp_path / "deployment_plan.yaml"
    path.write_text(
        yaml.safe_dump(_plan().model_dump(mode="json")), encoding="utf-8"
    )
    return path


def _write_telemetry(
    tmp_path: Path, *, window_seconds: int, count: int = 5, ttft: float = 920.0
) -> Path:
    path = tmp_path / f"telemetry_{window_seconds}.jsonl"
    lines = []
    for i in range(count):
        record = TelemetryRecord(
            timestamp=(
                "2026-06-20T10:00:00Z" if i == 0 else f"2026-06-20T10:{i * (window_seconds // 60):02d}:00Z"
            ),
            request_rate=10.0,
            queue_depth=2 + i * 6,
            p95_ttft_ms=ttft,
            p95_itl_ms=30.0,
            gpu_utilization=0.85,
            kv_cache_utilization=0.7,
            error_rate=0.001,
        )
        lines.append(record.model_dump_json())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_window_index_honours_custom_window_seconds() -> None:
    base = "2026-01-01T00:00:00+00:00"
    one_minute_later = "2026-01-01T00:01:00+00:00"
    assert window_index(base) == window_index(one_minute_later)  # 300s default
    assert window_index(one_minute_later, 60) - window_index(base, 60) == 1
    assert window_index(one_minute_later, 15) - window_index(base, 15) == 4
    with pytest.raises(ValueError, match="positive integer"):
        window_index(base, 0)
    with pytest.raises(ValueError, match="positive integer"):
        window_index(base, True)


def test_state_round_trip_and_window_width_guard(tmp_path: Path) -> None:
    save_last_action_window(tmp_path, 123, "2026-06-20T10:00:00Z", window_seconds=15)
    payload = json.loads((tmp_path / "reconcile_state.json").read_text())
    assert payload["window_seconds"] == 15

    matching = load_state(tmp_path, window_seconds=15)
    assert matching.last_action_window == 123
    assert matching.ignored_reason is None

    mismatched = load_state(tmp_path, window_seconds=300)
    assert mismatched.last_action_window is None
    assert mismatched.ignored_reason == STATE_IGNORED_WINDOW_MISMATCH

    # Legacy state files without the field were written under 300s windows.
    (tmp_path / "reconcile_state.json").write_text(
        json.dumps(
            {
                "last_action_window": 55,
                "last_action_timestamp": "2026-06-20T10:00:00Z",
            }
        )
    )
    legacy_300 = load_state(tmp_path)
    assert legacy_300.last_action_window == 55
    legacy_as_15 = load_state(tmp_path, window_seconds=15)
    assert legacy_as_15.last_action_window is None
    assert legacy_as_15.ignored_reason == STATE_IGNORED_WINDOW_MISMATCH


def test_reconcile_short_windows_trigger_action_where_300s_does_not(
    tmp_path: Path,
) -> None:
    plan_path = _write_plan(tmp_path)
    telemetry_path = _write_telemetry(tmp_path, window_seconds=60)

    short = reconcile_workflow(
        str(plan_path),
        str(telemetry_path),
        str(tmp_path / "short"),
        window_seconds=60,
        cooldown_windows=1,
    )
    assert short.analysis_summary["control_cadence"] == {
        "window_seconds": 60,
        "cooldown_windows": 1,
        "cost_mode": "balanced",
        "headroom_threshold": None,
        "forecast_period_windows": None,
        "forecast_horizon_windows": None,
        "scale_down_damping_factor": 0.5,
        "forecast_damping_factor": 0.5,
    }
    assert short.actions, "5 minutes of SLO violations in 60s windows must trigger an action"

    legacy = reconcile_workflow(
        str(plan_path),
        str(telemetry_path),
        str(tmp_path / "legacy"),
        window_seconds=300,
        cooldown_windows=3,
    )
    # With a 300s window the same 60s-spaced rows collapse into at most two
    # 5-minute buckets, so the 3-window confirmation cannot fire.
    assert legacy.actions == []


def test_reconcile_records_cost_saver_mode(tmp_path: Path) -> None:
    plan_path = _write_plan(tmp_path)
    telemetry_path = _write_telemetry(tmp_path, window_seconds=60)
    result = reconcile_workflow(
        str(plan_path),
        str(telemetry_path),
        str(tmp_path / "cost_saver"),
        window_seconds=60,
        cooldown_windows=1,
        cost_mode="cost_saver",
    )
    assert result.analysis_summary["control_cadence"]["cost_mode"] == "cost_saver"


def test_reconcile_rejects_invalid_forecast_period_before_io(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="forecast_period_windows"):
        reconcile_workflow(
            str(tmp_path / "missing-plan.json"),
            str(tmp_path / "missing-telemetry.json"),
            str(tmp_path / "out"),
            forecast_period_windows=1,
        )
    with pytest.raises(ValueError, match="forecast_horizon_windows"):
        reconcile_workflow(
            str(tmp_path / "missing-plan.json"),
            str(tmp_path / "missing-telemetry.json"),
            str(tmp_path / "out"),
            forecast_horizon_windows=0,
        )
    with pytest.raises(ValueError, match="scale_down_damping_factor"):
        reconcile_workflow(
            str(tmp_path / "missing-plan.json"),
            str(tmp_path / "missing-telemetry.json"),
            str(tmp_path / "out"),
            scale_down_damping_factor=1.5,
        )
    with pytest.raises(ValueError, match="forecast_damping_factor"):
        reconcile_workflow(
            str(tmp_path / "missing-plan.json"),
            str(tmp_path / "missing-telemetry.json"),
            str(tmp_path / "out"),
            forecast_damping_factor=float("nan"),
        )


def test_reconcile_records_opt_in_forecast_period(tmp_path: Path) -> None:
    plan_path = _write_plan(tmp_path)
    telemetry_path = _write_telemetry(tmp_path, window_seconds=60)
    result = reconcile_workflow(
        str(plan_path),
        str(telemetry_path),
        str(tmp_path / "forecast"),
        window_seconds=60,
        cooldown_windows=1,
        forecast_period_windows=2,
        forecast_horizon_windows=2,
        scale_down_damping_factor=0.25,
        forecast_damping_factor=0.75,
    )
    assert (
        result.analysis_summary["control_cadence"]["forecast_period_windows"] == 2
    )
    assert (
        result.analysis_summary["control_cadence"]["forecast_horizon_windows"] == 2
    )
    assert (
        result.analysis_summary["control_cadence"]["scale_down_damping_factor"]
        == 0.25
    )
    assert (
        result.analysis_summary["control_cadence"]["forecast_damping_factor"]
        == 0.75
    )
    assert "forecast_sizing" in result.analysis_summary


@pytest.mark.parametrize("record_replica_count", [True, False])
def test_reconcile_scaled_to_zero_with_seasonal_forecast(
    tmp_path: Path, record_replica_count: bool
) -> None:
    plan_path = tmp_path / "plan.yaml"
    plan = _plan().model_copy(update={"replicas": 0})
    snapshot = {"objective": {}, "constraints": {"minimum_replicas": 0}}
    plan_path.write_text(
        yaml.safe_dump({**plan.model_dump(), "slo_snapshot": snapshot}),
        encoding="utf-8",
    )
    telemetry_path = _write_telemetry(tmp_path, window_seconds=60)
    records = [json.loads(line) for line in telemetry_path.read_text().splitlines()]
    for record in records:
        record.pop("replicas")
        if record_replica_count:
            record["replicas"] = 0
        record.update({"request_rate": 0, "queue_depth": 0, "gpu_utilization": 0})
    telemetry_path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")

    idle_output = tmp_path / "idle"
    idle = reconcile_workflow(
        str(plan_path),
        str(telemetry_path),
        str(idle_output),
        window_seconds=60,
        forecast_period_windows=2,
    )
    assert idle.actions == []
    forecast = idle.analysis_summary["forecast_sizing"]
    assert forecast["zero_replica_windows"] == len(records)
    assert forecast["capacity_reason"] == "no capacity observations"
    report = (idle_output / "decision_log.md").read_text(encoding="utf-8")
    assert "Serving is paused while waiting for demand" in report
    metrics = (idle_output / "metrics.txt").read_text(encoding="utf-8")
    assert 'autopilot_signal_active{signal="zero_replica_status"} 1' in metrics

    records[-1]["queue_depth"] = 3
    telemetry_path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    busy = reconcile_workflow(
        str(plan_path),
        str(telemetry_path),
        str(tmp_path / "busy"),
        window_seconds=60,
        forecast_period_windows=2,
    )
    assert [(a.action, a.from_value, a.to_value) for a in busy.actions] == [
        ("scale_replicas", 0, 1)
    ]
    assert "cold start" in busy.actions[0].reason


def test_reconcile_rejects_invalid_cost_settings_before_io(tmp_path: Path) -> None:
    missing_plan = str(tmp_path / "missing-plan.json")
    missing_telemetry = str(tmp_path / "missing-telemetry.json")
    with pytest.raises(ValueError, match="unknown cost_mode"):
        reconcile_workflow(
            missing_plan,
            missing_telemetry,
            str(tmp_path / "out"),
            cost_mode="invalid",
        )
    with pytest.raises(ValueError, match="headroom_threshold"):
        reconcile_workflow(
            missing_plan,
            missing_telemetry,
            str(tmp_path / "out"),
            headroom_threshold=0.99,
        )
    with pytest.raises(ValueError, match="headroom_threshold"):
        reconcile_workflow(
            missing_plan,
            missing_telemetry,
            str(tmp_path / "out"),
            headroom_threshold=float("nan"),
        )


def test_reconcile_cooldown_window_is_configurable(tmp_path: Path) -> None:
    plan_path = _write_plan(tmp_path)
    telemetry_path = _write_telemetry(tmp_path, window_seconds=60)
    last_window = window_index("2026-06-20T10:04:00Z", 60) - 1

    suppressed_dir = tmp_path / "suppressed"
    suppressed_dir.mkdir()
    save_last_action_window(
        suppressed_dir, last_window, "2026-06-20T10:03:00Z", window_seconds=60
    )
    suppressed = reconcile_workflow(
        str(plan_path),
        str(telemetry_path),
        str(suppressed_dir),
        window_seconds=60,
        cooldown_windows=3,
    )
    assert suppressed.actions == []

    # The same persisted state, with a 1-window cooldown, allows the action at
    # the next window boundary.
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    save_last_action_window(
        allowed_dir, last_window, "2026-06-20T10:03:00Z", window_seconds=60
    )
    allowed = reconcile_workflow(
        str(plan_path),
        str(telemetry_path),
        str(allowed_dir),
        window_seconds=60,
        cooldown_windows=1,
    )
    assert allowed.actions


def test_reconcile_rejects_invalid_cadence_arguments(tmp_path: Path) -> None:
    plan_path = _write_plan(tmp_path)
    telemetry_path = _write_telemetry(tmp_path, window_seconds=60)
    with pytest.raises(ValueError, match="window_seconds"):
        reconcile_workflow(
            str(plan_path), str(telemetry_path), str(tmp_path / "a"), window_seconds=0
        )
    with pytest.raises(ValueError, match="cooldown_windows"):
        reconcile_workflow(
            str(plan_path),
            str(telemetry_path),
            str(tmp_path / "b"),
            cooldown_windows=-1,
        )


def test_cli_reconcile_exposes_window_and_cooldown_options(tmp_path: Path) -> None:
    plan_path = _write_plan(tmp_path)
    telemetry_path = _write_telemetry(tmp_path, window_seconds=60)
    output = tmp_path / "cli_out"
    result = CliRunner().invoke(
        main,
        [
            "reconcile",
            "--plan",
            str(plan_path),
            "--telemetry",
            str(telemetry_path),
            "--output",
            str(output),
            "--window-seconds",
            "60",
            "--cooldown-windows",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    state = json.loads((output / "reconcile_state.json").read_text())
    assert state["window_seconds"] == 60
    assert json.loads((output / "actions.json").read_text())
