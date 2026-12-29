import json
from datetime import UTC, datetime, timedelta

import pytest
from click.testing import CliRunner

from autopilot.analyzer.forecast_backtest import backtest_forecast
from autopilot.cli import main
from autopilot.models.telemetry import TelemetryRecord


def _records(rates):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return [
        TelemetryRecord(
            timestamp=(start + timedelta(seconds=60 * i)).isoformat(),
            request_rate=rate, queue_depth=0, p95_ttft_ms=100, p95_itl_ms=10,
            gpu_utilization=0.5, kv_cache_utilization=0.3,
        )
        for i, rate in enumerate(rates)
    ]


def test_forecast_walk_forward_uses_only_historical_data():
    records = _records([1, 2, 8, 4] * 4)
    result = backtest_forecast(records, period_windows=4, window_seconds=60)
    assert result["forecast"]["samples"] == 8
    assert result["forecast"]["mean_absolute_error_rps"] == pytest.approx(0)
    assert result["persistence_baseline"]["mean_absolute_error_rps"] > 0
    changed = _records([1, 2, 8, 4] * 3 + [100, 2, 8, 4])
    changed_result = backtest_forecast(changed, period_windows=4, window_seconds=60)
    assert changed_result["predictions"][:4] == result["predictions"][:4]
    assert changed_result["forecast"]["underforecast_count"] > 0


def test_horizon_and_missing_window_validation():
    records = _records([1, 2, 8, 4] * 4)
    result = backtest_forecast(records, period_windows=4, window_seconds=60, horizon_windows=2)
    assert result["forecast"]["samples"] == 7
    assert result["predictions"][0]["observed_rps"] == 2
    with pytest.raises(ValueError, match="consecutive"):
        backtest_forecast(records[:4] + records[5:], period_windows=4, window_seconds=60)
    with pytest.raises(ValueError, match="insufficient"):
        backtest_forecast(records[:8], period_windows=4, window_seconds=60)


def test_forecast_backtest_cli(tmp_path):
    trace = tmp_path / "telemetry.jsonl"
    trace.write_text("".join(record.model_dump_json() + "\n" for record in _records([1, 2, 8, 4] * 3)))
    result = CliRunner().invoke(main, [
        "forecast-backtest", "--telemetry", str(trace), "--period-windows", "4",
        "--window-seconds", "60",
    ])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["forecast"]["samples"] == 4
