"""Walk-forward evaluation for the seasonal reconcile predictor."""

from __future__ import annotations

import math
from typing import Any

from autopilot.analyzer.seasonality import forecast_next_rps_from_rates
from autopilot.models.telemetry import TelemetryRecord
from autopilot.reconciler.state import window_index


def backtest_forecast(
    records: list[TelemetryRecord], *, period_windows: int, window_seconds: int,
    horizon_windows: int = 1, train_windows: int | None = None,
) -> dict[str, Any]:
    """Score only future observations, using the production seasonal forecast."""
    if period_windows < 2:
        raise ValueError("period_windows must be at least 2")
    if window_seconds < 1:
        raise ValueError("window_seconds must be positive")
    if horizon_windows < 1:
        raise ValueError("horizon_windows must be positive")
    training = train_windows if train_windows is not None else 2 * period_windows
    if training < 2 * period_windows:
        raise ValueError("train_windows must include at least two complete periods")
    if len(records) < training + horizon_windows:
        raise ValueError("insufficient telemetry for the training period and holdout horizon")
    windows = [window_index(record.timestamp, window_seconds) for record in records]
    if any(right != left + 1 for left, right in zip(windows, windows[1:], strict=False)):
        raise ValueError("telemetry must contain one record for every consecutive window")

    rows = []
    for split in range(training, len(records) - horizon_windows + 1):
        history = [record.request_rate for record in records[:split]]
        forecast = forecast_next_rps_from_rates(
            history,
            period_windows=period_windows,
            window_seconds=float(window_seconds),
            horizon_windows=horizon_windows,
        )
        target = records[split + horizon_windows - 1]
        rows.append({
            "training_end": records[split - 1].timestamp,
            "target_time": target.timestamp,
            "observed_rps": target.request_rate,
            "forecast_rps": forecast.predicted_rps,
            "baseline_rps": history[-1],
            "used_fallback": forecast.used_fallback,
        })

    def metrics(key: str, subset: list[dict]) -> dict[str, Any]:
        errors = [row[key] - row["observed_rps"] for row in subset]
        return {
            "samples": len(errors),
            "mean_absolute_error_rps": math.fsum(abs(error) for error in errors) / len(errors),
            "root_mean_squared_error_rps": math.sqrt(math.fsum(error * error for error in errors) / len(errors)),
            "underforecast_count": sum(error < 0 for error in errors),
        }

    midpoint = len(rows) // 2
    return {
        "period_windows": period_windows,
        "window_seconds": window_seconds,
        "horizon_windows": horizon_windows,
        "initial_train_windows": training,
        "forecast": metrics("forecast_rps", rows),
        "persistence_baseline": metrics("baseline_rps", rows),
        "fallback_count": sum(row["used_fallback"] for row in rows),
        "first_half": metrics("forecast_rps", rows[:midpoint]) if midpoint else None,
        "second_half": metrics("forecast_rps", rows[midpoint:]) if midpoint else None,
        "predictions": rows,
    }
