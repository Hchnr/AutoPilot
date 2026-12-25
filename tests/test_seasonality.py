"""Unit tests for seasonal traffic detection and forecasting."""

import pytest

from autopilot.analyzer.seasonality import (
    detect_seasonality,
    forecast_seasonal_rps,
)
from autopilot.models.traffic import TrafficRecord

BASE_MS = 1_700_000_000_000
WINDOW_MS = 10_000
PERIOD_MS = 60_000


def _records(rates_per_bucket: list[float], window_ms: int = WINDOW_MS):
    """Build records whose request count in each bucket matches the rate."""
    records: list[TrafficRecord] = []
    window_s = window_ms / 1000.0
    for index, rate in enumerate(rates_per_bucket):
        count = round(rate * window_s)
        for offset in range(count):
            records.append(
                TrafficRecord(
                    timestamp_ms=BASE_MS
                    + index * window_ms
                    + min(offset * 10, window_ms - 1),
                    input_tokens=100,
                    output_tokens=50,
                )
            )
    return records


class TestDetectSeasonality:
    def test_detects_repeating_daily_profile(self):
        profile = [1.0, 1.0, 5.0, 5.0, 1.0, 1.0]
        records = _records(profile * 4)
        result = detect_seasonality(
            records, period_ms=PERIOD_MS, window_ms=WINDOW_MS
        )
        assert result.has_seasonality is True
        assert result.cycles_observed == 4
        assert result.slots_per_period == 6
        assert result.slot_mean_rps == pytest.approx(tuple(profile))
        assert result.strength > 0.9

    def test_flat_traffic_is_not_seasonal(self):
        records = _records([3.0] * 18)
        result = detect_seasonality(
            records, period_ms=PERIOD_MS, window_ms=WINDOW_MS
        )
        assert result.has_seasonality is False
        assert result.strength == 0.0
        assert result.baseline_rps == pytest.approx(3.0)

    def test_requires_at_least_two_complete_cycles(self):
        profile = [1.0, 5.0, 1.0, 5.0, 1.0, 5.0]
        records = _records(profile + profile[:3])
        result = detect_seasonality(
            records, period_ms=PERIOD_MS, window_ms=WINDOW_MS
        )
        assert result.has_seasonality is False
        assert result.cycles_observed == 1

    def test_trailing_partial_cycle_does_not_skew_profile(self):
        profile = [1.0, 5.0, 5.0, 1.0, 1.0, 1.0]
        clean = _records(profile * 3)
        dirty = _records(profile * 3 + [20.0, 20.0])
        clean_result = detect_seasonality(
            clean, period_ms=PERIOD_MS, window_ms=WINDOW_MS
        )
        dirty_result = detect_seasonality(
            dirty, period_ms=PERIOD_MS, window_ms=WINDOW_MS
        )
        assert dirty_result.cycles_observed == 3
        assert dirty_result.slot_mean_rps == pytest.approx(clean_result.slot_mean_rps)
        assert dirty_result.baseline_rps == pytest.approx(
            clean_result.baseline_rps
        )

    def test_rejects_invalid_period_and_window(self):
        records = _records([1.0] * 12)
        with pytest.raises(ValueError, match="window_ms must be positive"):
            detect_seasonality(records, period_ms=PERIOD_MS, window_ms=0)
        with pytest.raises(ValueError, match="multiple of window_ms"):
            detect_seasonality(records, period_ms=65_000, window_ms=WINDOW_MS)
        with pytest.raises(ValueError, match="at least two windows"):
            detect_seasonality(records, period_ms=10_000, window_ms=10_000)
        with pytest.raises(ValueError, match="min_cycles must be at least 2"):
            detect_seasonality(
                records,
                period_ms=PERIOD_MS,
                window_ms=WINDOW_MS,
                min_cycles=1,
            )


class TestForecastSeasonalRps:
    def test_forecast_uses_same_phase_mean(self):
        profile = [1.0, 1.0, 5.0, 5.0, 1.0, 1.0]
        records = _records(profile * 3)
        forecast = forecast_seasonal_rps(
            records,
            horizon_ms=WINDOW_MS,
            period_ms=PERIOD_MS,
            window_ms=WINDOW_MS,
        )
        # Last bucket is slot 5 (rate 1); next bucket is slot 0 (rate 1).
        assert forecast.has_seasonality is True
        assert forecast.used_fallback is False
        assert forecast.phase_slot == 0
        assert forecast.predicted_rps == pytest.approx(1.0)
        assert forecast.cycles_observed == 3

    def test_forecast_hits_peak_phase(self):
        profile = [1.0, 1.0, 5.0, 5.0, 1.0, 1.0]
        records = _records(profile * 3)
        # The latest record sits inside bucket 17 (slot 5); advancing three
        # windows reaches bucket 20, which is slot 2 (peak rate 5).
        forecast = forecast_seasonal_rps(
            records,
            horizon_ms=3 * WINDOW_MS,
            period_ms=PERIOD_MS,
            window_ms=WINDOW_MS,
        )
        assert forecast.phase_slot == 2
        assert forecast.predicted_rps == pytest.approx(5.0)

    def test_non_seasonal_forecast_discloses_fallback(self):
        records = _records([2.0] * 18)
        forecast = forecast_seasonal_rps(
            records,
            horizon_ms=WINDOW_MS,
            period_ms=PERIOD_MS,
            window_ms=WINDOW_MS,
        )
        assert forecast.has_seasonality is False
        assert forecast.used_fallback is True
        assert forecast.predicted_rps == pytest.approx(2.0)
        assert forecast.baseline_rps == pytest.approx(2.0)

    def test_empty_records_returns_zero_forecast(self):
        forecast = forecast_seasonal_rps(
            [],
            horizon_ms=WINDOW_MS,
            period_ms=PERIOD_MS,
            window_ms=WINDOW_MS,
        )
        assert forecast.predicted_rps == 0.0
        assert forecast.used_fallback is True
        assert forecast.cycles_observed == 0

    def test_rejects_non_positive_horizon(self):
        records = _records([1.0] * 12)
        with pytest.raises(ValueError, match="horizon_ms must be positive"):
            forecast_seasonal_rps(
                records,
                horizon_ms=0,
                period_ms=PERIOD_MS,
                window_ms=WINDOW_MS,
            )


class TestForecastNextRpsFromRates:
    def test_predicts_next_phase_from_rates(self):
        from autopilot.analyzer.seasonality import forecast_next_rps_from_rates

        rates = [8.0, 8.0, 16.0, 8.0, 8.0, 16.0]
        forecast = forecast_next_rps_from_rates(
            rates, period_windows=3, window_seconds=15.0
        )
        assert forecast.has_seasonality is True
        assert forecast.used_fallback is False
        assert forecast.phase_slot == 0
        assert forecast.predicted_rps == pytest.approx(8.0)
        assert forecast.cycles_observed == 2

    def test_short_or_flat_rates_fall_back(self):
        from autopilot.analyzer.seasonality import forecast_next_rps_from_rates

        short = forecast_next_rps_from_rates(
            [4.0, 4.0, 8.0], period_windows=3, window_seconds=15.0
        )
        assert short.used_fallback is True
        assert short.has_seasonality is False
        flat = forecast_next_rps_from_rates(
            [5.0] * 6, period_windows=3, window_seconds=15.0
        )
        assert flat.used_fallback is True
        assert flat.predicted_rps == pytest.approx(5.0)

    def test_invalid_rate_arguments(self):
        from autopilot.analyzer.seasonality import forecast_next_rps_from_rates

        with pytest.raises(ValueError, match="period_windows must be at least 2"):
            forecast_next_rps_from_rates([1.0], period_windows=1, window_seconds=15)
        with pytest.raises(ValueError, match="horizon_windows must be at least 1"):
            forecast_next_rps_from_rates(
                [1.0, 2.0],
                period_windows=2,
                window_seconds=15,
                horizon_windows=0,
            )
