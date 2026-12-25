"""Seasonal traffic detection and forecasting for replay/daily load shapes.

This module intentionally stays independent from the reconcile loop: it is a
building block for future feed-forward capacity planning, not an automatic
controller input yet. Given timestamped traffic records and an explicit
period, it builds fixed-width buckets, measures how much of the bucket-rate
variance is explained by repeating phase slots, and forecasts a future bucket
with a seasonal-naive mean. When seasonality is not significant it falls back
to the flat baseline rate and says so explicitly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from autopilot.models.traffic import TrafficRecord

MIN_SEASONAL_CYCLES = 2
MIN_SEASONAL_STRENGTH = 0.5
MIN_SEASONAL_SPREAD_RATIO = 0.25


@dataclass(frozen=True)
class SeasonalityResult:
    """Measured repeating pattern for one candidate period."""

    period_ms: int
    window_ms: int
    slots_per_period: int
    cycles_observed: int
    slot_mean_rps: tuple[float, ...]
    baseline_rps: float
    strength: float
    has_seasonality: bool


@dataclass(frozen=True)
class SeasonalForecast:
    """Forecast at a future timestamp with explicit fallback disclosure."""

    target_timestamp_ms: int
    predicted_rps: float
    baseline_rps: float
    phase_slot: int
    has_seasonality: bool
    strength: float
    cycles_observed: int
    used_fallback: bool


def _validate_windows(period_ms: int, window_ms: int) -> int:
    if window_ms <= 0:
        raise ValueError(f"window_ms must be positive, got {window_ms}")
    if period_ms <= 0:
        raise ValueError(f"period_ms must be positive, got {period_ms}")
    if period_ms % window_ms != 0:
        raise ValueError(
            f"period_ms ({period_ms}) must be an integer multiple of "
            f"window_ms ({window_ms})"
        )
    slots = period_ms // window_ms
    if slots < 2:
        raise ValueError(
            "period_ms must contain at least two windows to compare phases, "
            f"got {slots}"
        )
    return slots


def _bucket_rates(
    records: Sequence[TrafficRecord],
    window_ms: int,
) -> tuple[int, list[float]]:
    """Return (epoch offset ms, rates per full consecutive bucket)."""
    if not records:
        return 0, []
    origin_ms = min(record.timestamp_ms for record in records)
    max_ms = max(record.timestamp_ms for record in records)
    total_buckets = (max_ms - origin_ms) // window_ms + 1
    counts = [0] * total_buckets
    for record in records:
        counts[(record.timestamp_ms - origin_ms) // window_ms] += 1
    window_s = window_ms / 1000.0
    return origin_ms, [count / window_s for count in counts]


def detect_seasonality(
    records: Sequence[TrafficRecord],
    *,
    period_ms: int,
    window_ms: int,
    min_cycles: int = MIN_SEASONAL_CYCLES,
) -> SeasonalityResult:
    """Measure a repeating traffic profile for an explicit period.

    Only complete cycles are used. A pattern is declared significant when it
    explains at least half of the bucket-rate variance and its peak-to-valley
    spread clears both 25% of the baseline and the one-request quantization
    floor. Flat or too-short traces return ``has_seasonality=False`` instead
    of fabricating a profile from one cycle or rounding noise.
    """
    slots = _validate_windows(period_ms, window_ms)
    if min_cycles < 2:
        raise ValueError(f"min_cycles must be at least 2, got {min_cycles}")
    _, rates = _bucket_rates(records, window_ms)
    complete_cycles = len(rates) // slots
    if complete_cycles < min_cycles:
        baseline = (
            math.fsum(rates) / len(rates)
            if rates
            else 0.0
        )
        return SeasonalityResult(
            period_ms=period_ms,
            window_ms=window_ms,
            slots_per_period=slots,
            cycles_observed=complete_cycles,
            slot_mean_rps=tuple([baseline] * slots) if rates else (),
            baseline_rps=baseline,
            strength=0.0,
            has_seasonality=False,
        )

    used_rates = rates[: complete_cycles * slots]
    # exact arithmetic tolerance for float sums; counts are integers so mean
    # differences are exact at this scale.
    overall_mean = math.fsum(used_rates) / len(used_rates)
    slot_means: list[float] = []
    for slot in range(slots):
        slot_values = [
            used_rates[cycle * slots + slot] for cycle in range(complete_cycles)
        ]
        slot_means.append(math.fsum(slot_values) / complete_cycles)

    total_var = (
        math.fsum((rate - overall_mean) ** 2 for rate in used_rates)
        / len(used_rates)
    )
    if total_var <= 1e-12:
        return SeasonalityResult(
            period_ms=period_ms,
            window_ms=window_ms,
            slots_per_period=slots,
            cycles_observed=complete_cycles,
            slot_mean_rps=tuple(slot_means),
            baseline_rps=overall_mean,
            strength=0.0,
            has_seasonality=False,
        )

    # Variance explained by the repeating slot profile (fraction of total
    # bucket variance that disappears when each slot is replaced by its mean).
    residual_var = (
        math.fsum(
            (rate - slot_means[index % slots]) ** 2
            for index, rate in enumerate(used_rates)
        )
        / len(used_rates)
    )
    strength = max(0.0, min(1.0, 1.0 - residual_var / total_var))
    spread = max(slot_means) - min(slot_means)
    quantization_floor = 1.0 / (window_ms / 1000.0)
    significant = (
        strength >= MIN_SEASONAL_STRENGTH
        and spread > max(overall_mean * MIN_SEASONAL_SPREAD_RATIO, quantization_floor)
    )
    return SeasonalityResult(
        period_ms=period_ms,
        window_ms=window_ms,
        slots_per_period=slots,
        cycles_observed=complete_cycles,
        slot_mean_rps=tuple(slot_means),
        baseline_rps=overall_mean,
        strength=strength if significant else 0.0,
        has_seasonality=significant,
    )


def forecast_seasonal_rps(
    records: Sequence[TrafficRecord],
    *,
    horizon_ms: int,
    period_ms: int,
    window_ms: int,
    min_cycles: int = MIN_SEASONAL_CYCLES,
) -> SeasonalForecast:
    """Forecast offered RPS at ``last_timestamp + horizon_ms``.

    Uses the mean of the same phase slot across completed cycles when
    seasonality is significant; otherwise returns the observed baseline with
    ``used_fallback=True``. ``horizon_ms`` must be positive and the target is
    anchored to the latest record so the forecast never silently uses future
    data.
    """
    if horizon_ms <= 0:
        raise ValueError(f"horizon_ms must be positive, got {horizon_ms}")
    analysis = detect_seasonality(
        records,
        period_ms=period_ms,
        window_ms=window_ms,
        min_cycles=min_cycles,
    )
    if not records:
        return SeasonalForecast(
            target_timestamp_ms=0,
            predicted_rps=0.0,
            baseline_rps=0.0,
            phase_slot=0,
            has_seasonality=False,
            strength=0.0,
            cycles_observed=0,
            used_fallback=True,
        )

    origin_ms = min(record.timestamp_ms for record in records)
    target_ms = max(record.timestamp_ms for record in records) + horizon_ms
    elapsed_windows = max(0, (target_ms - origin_ms) // window_ms)
    phase_slot = elapsed_windows % analysis.slots_per_period
    if not analysis.has_seasonality or not analysis.slot_mean_rps:
        return SeasonalForecast(
            target_timestamp_ms=target_ms,
            predicted_rps=analysis.baseline_rps,
            baseline_rps=analysis.baseline_rps,
            phase_slot=phase_slot,
            has_seasonality=False,
            strength=analysis.strength,
            cycles_observed=analysis.cycles_observed,
            used_fallback=True,
        )
    return SeasonalForecast(
        target_timestamp_ms=target_ms,
        predicted_rps=analysis.slot_mean_rps[phase_slot],
        baseline_rps=analysis.baseline_rps,
        phase_slot=phase_slot,
        has_seasonality=True,
        strength=analysis.strength,
        cycles_observed=analysis.cycles_observed,
        used_fallback=False,
    )


@dataclass(frozen=True)
class SeasonalRateForecast:
    """Next-bucket forecast from raw per-window rate observations."""

    target_bucket_index: int
    phase_slot: int
    predicted_rps: float
    baseline_rps: float
    strength: float
    has_seasonality: bool
    cycles_observed: int
    used_fallback: bool


def forecast_next_rps_from_rates(
    rates: Sequence[float],
    *,
    period_windows: int,
    window_seconds: float,
    min_cycles: int = MIN_SEASONAL_CYCLES,
    horizon_windows: int = 1,
) -> SeasonalRateForecast:
    """Forecast a future bucket from pre-bucketed per-window request rates.

    This is the reconcile-friendly companion to :func:`forecast_seasonal_rps`:
    telemetry already provides one aggregate rate per window, so there is no
    need to synthesize per-request records. Missing/invalid parameters raise
    ``ValueError``; non-seasonal or short series fall back to the mean rate
    with ``used_fallback=True``.
    """
    if period_windows < 2:
        raise ValueError(
            f"period_windows must be at least 2, got {period_windows}"
        )
    if window_seconds <= 0:
        raise ValueError(
            f"window_seconds must be positive, got {window_seconds}"
        )
    if min_cycles < 2:
        raise ValueError(f"min_cycles must be at least 2, got {min_cycles}")
    if horizon_windows < 1:
        raise ValueError(
            f"horizon_windows must be at least 1, got {horizon_windows}"
        )
    if not rates:
        return SeasonalRateForecast(
            target_bucket_index=0,
            phase_slot=0,
            predicted_rps=0.0,
            baseline_rps=0.0,
            strength=0.0,
            has_seasonality=False,
            cycles_observed=0,
            used_fallback=True,
        )

    values = [max(0.0, float(rate)) for rate in rates]
    baseline = math.fsum(values) / len(values)
    complete_cycles = len(values) // period_windows
    target_index = len(values) + horizon_windows - 1
    phase_slot = target_index % period_windows
    if complete_cycles < min_cycles:
        return SeasonalRateForecast(
            target_bucket_index=target_index,
            phase_slot=phase_slot,
            predicted_rps=baseline,
            baseline_rps=baseline,
            strength=0.0,
            has_seasonality=False,
            cycles_observed=complete_cycles,
            used_fallback=True,
        )

    used = values[: complete_cycles * period_windows]
    overall = math.fsum(used) / len(used)
    slot_means = [
        math.fsum(
            used[cycle * period_windows + slot] for cycle in range(complete_cycles)
        )
        / complete_cycles
        for slot in range(period_windows)
    ]
    total_var = math.fsum((value - overall) ** 2 for value in used) / len(used)
    strength = 0.0
    significant = False
    if total_var > 1e-12:
        residual_var = (
            math.fsum(
                (value - slot_means[index % period_windows]) ** 2
                for index, value in enumerate(used)
            )
            / len(used)
        )
        strength = max(0.0, min(1.0, 1.0 - residual_var / total_var))
        spread = max(slot_means) - min(slot_means)
        quantization_floor = 1.0 / window_seconds
        significant = (
            strength >= MIN_SEASONAL_STRENGTH
            and spread > max(overall * MIN_SEASONAL_SPREAD_RATIO, quantization_floor)
        )
    if not significant:
        return SeasonalRateForecast(
            target_bucket_index=target_index,
            phase_slot=phase_slot,
            predicted_rps=overall,
            baseline_rps=overall,
            strength=0.0,
            has_seasonality=False,
            cycles_observed=complete_cycles,
            used_fallback=True,
        )
    return SeasonalRateForecast(
        target_bucket_index=target_index,
        phase_slot=phase_slot,
        predicted_rps=slot_means[phase_slot],
        baseline_rps=overall,
        strength=strength,
        has_seasonality=True,
        cycles_observed=complete_cycles,
        used_fallback=False,
    )
