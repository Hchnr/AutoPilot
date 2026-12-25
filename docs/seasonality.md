# Seasonal Traffic Detection and Forecasting

`autopilot.analyzer.seasonality` is a standalone building block for future
feed-forward capacity planning. It does **not** change reconcile decisions yet.

## API

```python
from autopilot.analyzer.seasonality import (
    detect_seasonality,
    forecast_seasonal_rps,
)

profile = detect_seasonality(
    records, period_ms=86_400_000, window_ms=3_600_000
)
forecast = forecast_seasonal_rps(
    records,
    horizon_ms=3_600_000,
    period_ms=86_400_000,
    window_ms=3_600_000,
)
```

- `period_ms` must be an integer multiple of `window_ms` and contain at least
  two windows; `min_cycles` must be at least 2.
- Only complete cycles are analyzed; trailing partial cycles are ignored so a
  burst at the end of a trace cannot skew the profile.
- `SeasonalityResult.strength` is the fraction of bucket-rate variance explained
  by the repeating slot profile. A pattern is significant only when strength is
  at least 0.5 and peak-to-valley spread clears both 25% of the baseline and the
  one-request quantization floor.
- `forecast_seasonal_rps` uses the same phase slot's historical mean across
  completed cycles; when seasonality is absent or data is insufficient it
  returns the baseline rate with `used_fallback=True`. The target timestamp is
  anchored to the latest observed record plus `horizon_ms`, never future data.

## Current limitations

- The caller supplies the candidate period (e.g. hourly, daily, weekly); there
  is no automatic period search yet.
- Only a seasonal-naive mean is implemented; no trend or holiday calendar.
- Forecasts are not yet connected to the capacity model or reconcile loop; the
  next step is to combine forecasted RPS with per-replica capacity estimates to
  compute feed-forward target replicas behind an explicit opt-in flag.

## Capacity model companion

`autopilot.analyzer.capacity` provides the first capacity-model building block
for combining a seasonal forecast with observed throughput:

- `estimate_per_replica_capacity(observations, ttft_slo_ms=...)` filters to
  stable windows (empty queue, `p95_ttft_ms <= 0.9 * SLO`) and uses the median
  `request_rate / replicas`. Fewer than `min_stable_windows` usable samples
  returns `per_replica_rps=None` with confidence `none` instead of guessing.
- `target_replicas_for_rate(forecast_rps, estimate, safety_factor=1.2, ...)`
  converts forecast RPS into target replicas with explicit safety margin,
  headroom fraction, minimum/maximum caps, and returns `None` when capacity is
  unknown so callers keep their existing heuristic.

Both APIs are standalone and covered by `tests/test_capacity_model.py`; they
are not yet enabled in reconcile decisions.
