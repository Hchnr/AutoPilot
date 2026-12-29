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
  stable windows (empty queue, `p95_ttft_ms <= 0.9 * SLO`). When
  `gpu_utilization` is available it normalizes capacity as
  `request_rate / (replicas * gpu_utilization)` (skipping windows below
  `min_utilization=0.05` so near-idle noise is not divided by), and otherwise
  falls back to the median `request_rate / replicas` lower bound. Fewer than
  `min_stable_windows` usable samples returns `per_replica_rps=None` with
  confidence `none` instead of guessing.
- `target_replicas_for_rate(forecast_rps, estimate, safety_factor=1.2, ...)`
  converts forecast RPS into target replicas with explicit safety margin,
  headroom fraction, minimum/maximum caps, and returns `None` when capacity is
  unknown so callers keep their existing heuristic.

`forecast_next_rps_from_rates(...)` is the reconcile-friendly wrapper that
forecasts from pre-aggregated `request_rate` values without synthesizing
per-request records.

## Opt-in reconcile integration

Pass `--forecast-period-windows N` (N >= 2) to `autopilot reconcile` or
`reconcile_workflow`. The lookahead is auto-inferred from an optional
input-only plan field `startup_delay_seconds` as
`ceil(startup_delay / window_seconds)` plus one alignment buffer when it
spans multiple windows (clamped to the period), or can be set explicitly with
`--forecast-horizon-windows H` (H >= 1). The hint is excluded from serialized
plan outputs, so legacy plans and golden outputs are unchanged; without either
source the lookahead stays at one window. When enabled and at least two
complete cycles of telemetry exist:

1. A seasonal profile is fitted and the peak predicted RPS across the
   lookahead window is computed (one slot for the default horizon).
2. Per-replica capacity is estimated from stable windows (empty queue, TTFT
   under 90% of SLO) using each window's recorded `replicas` when present (and
   `gpu_utilization` normalization when positive), falling back to the current
   plan replica count only for telemetry that omits it.
3. `target_replicas_for_rate` computes a target with 1.2x safety and 10%
   headroom, bounded by 4x growth and GPU pool/budget caps.
4. Only when seasonality is significant, capacity is known, no earlier
   branch emitted a scale-up, latency is within SLO, and load is not beyond
   the plan is a low-confidence (`0.60`) `scale_replicas` candidate proposed.

Every attempt is disclosed in `analysis_summary.forecast_sizing`; cap-blocked
attempts also set `forecast_scale_up_blocked`. Omitting the flag keeps existing
behavior and artifacts unchanged. Telemetry records may carry an optional `replicas` field; when omitted,
historical windows assume the plan's current replica count (disclosed via
`assumed_replicas`, `replica_history_windows`, `telemetry_windows`, and
`capacity_used_utilization` in the summary). Forecast scale-ups are also
asymmetrically damped: the step from the current replica count is limited to
`max(1, ceil(gap × factor))` with configurable `--forecast-damping-factor`
(default `0.5`, `1` disables damping), and `forecast_sizing` records
`raw_target_replicas` and `damping_factor` alongside the damped
`target_replicas`. Safety-driven reactive scale-ups are not damped.

The opt-in branch uses two anti-oscillation guards: it only proposes a
scale-up when the predicted next window rises at least 10% above the latest
observed request rate and reaches 50% of the seasonal baseline, and it is
evaluated before the low-utilization branch so a rising forecast defers
reclaiming replicas (disclosed as `low_util_deferred_for_forecast`). A
scale-up requires both the 10% rise and the 50%-of-baseline floor; reclaim
deferral uses the direction-only rise (disclosed as `direction_rising`) so the
low-utilization branch never scales down into any upward forecast edge. The
offline periodic-trace validation (`periodic-40min` in
`scripts/autoscaler_benchmark.py`, 5 seeds) shows the opt-in branch reducing
TTFT violations from 27.0% to 13.4%, p95 TTFT from 23933 to 19253 ms, and
the capacity gap from 307 to 155 s. Mean oscillations fall from 6.2 to 6.0
and cost falls from 395 to 386 replica-seconds per 1,000 requests. The trace also exposes remaining
limitations: stable windows require empty queues (a busy low phase leaves
capacity unknown and the branch inactive), and automatic horizon inference
needs the plan's input-only `startup_delay_seconds` hint or an explicit
`--forecast-horizon-windows` (the default stays at one window). See the
[benchmark results and reproduction commands](benchmark.md#periodic-trace-with-seasonal-forecasting).

## Walk-forward forecast evaluation

Run the forecast-backtest command with --telemetry, --period-windows and the
matching --window-seconds to evaluate the current seasonal predictor. The
command trains on at least two complete periods, then predicts each held-out
window from earlier observations. --horizon-windows and --train-windows set
the lookahead and initial training size.

The JSON output contains observed, predicted and last-observation baseline
rates for each target window, MAE, RMSE, underforecast counts, fallback count,
and first/second-half error summaries. Each later prediction uses all prior
windows. Gaps and duplicate windows are rejected rather than filled with
synthetic traffic. A small backtest can help detect a poor period but does not
establish future prediction accuracy.
