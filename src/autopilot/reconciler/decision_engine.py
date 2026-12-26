"""Decision engine public facade.

Historically this module contained the whole decision pipeline. It is kept as
the stable import surface (for example ``from
autopilot.reconciler.decision_engine import decide_actions``) while the
implementation lives in the layered :mod:`autopilot.reconciler.decision`
package.
"""

# ruff: noqa: F401

from autopilot.reconciler.decision.actions import (
    _addresses_latency,
    _append_scale_up,
    _can_adjust_batch,
    _effective_kv_dtype,
    _memory_relief_action,
    _record_latency_breach,
    _relieves_kv_pressure,
    _tp_halving_overflows_memory,
)
from autopilot.reconciler.decision.constants import (
    _FP8_KV_BYTES,
    CONSECUTIVE_WINDOWS_SCALE_DOWN,
    CONSECUTIVE_WINDOWS_SCALE_UP,
    COST_MODES,
    ERROR_RATE_HEALTH_THRESHOLD,
    FAST_PATH_SCALE_UP_CONFIDENCE,
    FORECAST_DAMPING_FACTOR,
    FORECAST_HEADROOM_FRACTION,
    FORECAST_MIN_BASELINE_RATIO,
    FORECAST_MIN_RISE_RATIO,
    FORECAST_SAFETY_FACTOR,
    FORECAST_SIZING_CONFIDENCE,
    GPU_UTIL_COST_SAVER_HEADROOM_THRESHOLD,
    GPU_UTIL_HEADROOM_THRESHOLD,
    GPU_UTIL_HIGH_THRESHOLD,
    GPU_UTIL_LOW_THRESHOLD,
    GPU_UTIL_QUIET_THRESHOLD,
    HEADROOM_SCALE_UP_CONFIDENCE,
    HEADROOM_THRESHOLD_MAX,
    HEADROOM_THRESHOLD_MIN,
    HEADROOM_WINDOWS,
    KV_CACHE_CRITICAL_THRESHOLD,
    KV_CACHE_HIGH_THRESHOLD,
    LOAD_BEYOND_PLAN_FACTOR,
    MAX_PROPORTIONAL_SCALE_FACTOR,
    PREDICTIVE_SCALE_UP_TRIGGER_RATIO,
    RECENT_OOM_WINDOWS,
    SCALE_DOWN_DAMPING_FACTOR,
    SEVERE_TTFT_FAST_PATH_RATIO,
)
from autopilot.reconciler.decision.context_builder import (
    _compute_streaks,
    _record_traffic_and_error_disclosures,
    _resolve_configuration,
    _summarize_oom,
    build_context,
)
from autopilot.reconciler.decision.engine import (
    _select_action,
    decide_actions,
    logger,
)
from autopilot.reconciler.decision.signals import (
    _above_error_threshold,
    _above_ratio_threshold,
    _below_ratio_threshold,
    _exceeds_latency_slo,
    _last_scale_up_index,
    _predictive_scale_up_allowed,
    _proportional_scale_up_target,
    _queue_backlog_ratio,
    _recent_jump,
    _trailing_streak,
    _trailing_window_span,
    dedupe_same_window,
    has_active_memory_pressure,
    is_error_rate_elevated,
    resolve_damping_factor,
    resolve_forecast_horizon_windows,
    resolve_forecast_period_windows,
    resolve_headroom_threshold,
)
