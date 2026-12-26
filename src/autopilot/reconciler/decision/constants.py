"""Constants and thresholds for the reconcile decision engine."""

from autopilot.estimator.memory import KV_DTYPE_BYTES

_FP8_KV_BYTES = KV_DTYPE_BYTES["fp8"]


# Number of consecutive confirmation windows
CONSECUTIVE_WINDOWS_SCALE_UP = 3
CONSECUTIVE_WINDOWS_SCALE_DOWN = 5

# "Still relevant" window count for OOM: OOM is a transient event; summing over
# the whole run would let a single OOM from over a dozen windows ago -- long
# since recovered -- permanently trigger a high-risk pool change (requires
# restart), and the report would not say when it happened. Beyond this many
# windows, no longer act on it, but it must be explicitly disclosed (see
# oom_historical).
RECENT_OOM_WINDOWS = 5

# Thresholds
KV_CACHE_HIGH_THRESHOLD = 0.90
KV_CACHE_CRITICAL_THRESHOLD = 0.95
GPU_UTIL_LOW_THRESHOLD = 0.25
# Below this utilization with an empty queue for the scale-down confirmation
# window, capacity is idle enough to reclaim even without crossing the stricter
# 25% low-utilization threshold (e.g. an early over-scale on a burst trace).
GPU_UTIL_QUIET_THRESHOLD = 0.40
GPU_UTIL_HIGH_THRESHOLD = 0.90

# Error-rate health threshold: an average error rate above this is considered
# abnormal even when latency/SLO metrics look fine.
# Only used for "not misreporting abnormal as healthy"; it does not produce
# config actions on its own -- high error rates usually stem from
# application-layer/upstream failures, and blindly changing the deployment
# config (scale up / lower concurrency) may worsen the incident, so manual
# investigation is left to the operator.
ERROR_RATE_HEALTH_THRESHOLD = 0.05

# How many times above the planned peak the observed rate must be to declare
# "load is beyond this plan's applicable range". The plan's capacity, latency
# and replica counts were all computed from the planned trace's rate; within
# 2x it is still the same order of magnitude (latency signals can keep driving
# scaling), beyond that the plan's inputs are stale.
LOAD_BEYOND_PLAN_FACTOR = 2.0

# Predictive scale-up trigger: when TTFT enters the 80%-100% SLO budget band
# and the queue keeps growing, recommend scaling up early (confidence 0.65,
# lower than any reactive branch), moving the action ahead of the violation.
PREDICTIVE_SCALE_UP_TRIGGER_RATIO = 0.8

# Severe-overload fast path: when a single window breaches TTFT by at least
# this much AND the GPU is saturated, waiting for the full 3-window
# confirmation (plus a long cold start) leaves the service in overload for
# another 30s+ with no additional evidence that the stress is transient.
# Requiring both latency severity and GPU saturation keeps this from firing on
# a one-off latency outlier (an isolated spike does not pin the GPU). Queue
# growth is deliberately NOT required: a fast ramp can push p95 TTFT past the
# SLO while the exported queue depth is still 0 (observed on the local-m4
# trace), and waiting a window for the backlog metric delayed scale-up until
# the next severe window. Confidence is deliberately lower than the confirmed
# path.
SEVERE_TTFT_FAST_PATH_RATIO = 1.25
FAST_PATH_SCALE_UP_CONFIDENCE = 0.80
# HPA-style headroom protection: a slow ramp can sit at 70-85% GPU with p95
# TTFT still under SLO for many windows before the 80% latency band is hit.
# A 3-window average above this threshold adds one replica at moderate
# confidence, bounded by GPU pool headroom (no pool change from this signal).
# Averaging (rather than requiring every window high) avoids a single noisy
# dip postponing the first scale-up; chaining beyond the first replica still
# requires the latest window itself high to avoid stale-average over-scaling.
# The cap/cooldown still bounds overreaction.
GPU_UTIL_HEADROOM_THRESHOLD = 0.70
# Cost-saver profile: trade a little latency headroom for lower steady-state
# capacity by waiting for a slightly higher sustained GPU utilization before
# pre-scaling. Deliberately mild: raising it to 80% regressed burst latency
# back to reference-arm levels in 5-seed benchmarks.
GPU_UTIL_COST_SAVER_HEADROOM_THRESHOLD = 0.75
HEADROOM_SCALE_UP_CONFIDENCE = 0.60
HEADROOM_WINDOWS = 3
COST_MODES = frozenset({"balanced", "cost_saver"})
HEADROOM_THRESHOLD_MIN = 0.65
HEADROOM_THRESHOLD_MAX = 0.85

# Proportional scaling bounds: one cycle can grow capacity to match the observed
# pressure ratio (e.g. TTFT p95 / SLO), capped so a single pathological reading
# cannot ask for an unbounded jump. Never shrinks below +1 on scale-up.
MAX_PROPORTIONAL_SCALE_FACTOR = 4.0

# Feed-forward sizing (opt-in): combine a seasonal forecast with a per-replica
# capacity estimate to propose a target replica count ahead of latency
# violations. Disabled unless forecast_period_windows is explicitly provided.
FORECAST_SIZING_CONFIDENCE = 0.60
FORECAST_SAFETY_FACTOR = 1.2
FORECAST_HEADROOM_FRACTION = 0.10
# Anti-flapping guards for feed-forward sizing: a forecast may only propose a
# scale-up when the next window is actually rising above the latest observed
# rate and is not a deep trough relative to the seasonal baseline. Without
# these, a low-load phase whose capacity estimate is also low keeps asking for
# extra replicas, which the low-utilization branch then immediately removes.
FORECAST_MIN_RISE_RATIO = 1.10
FORECAST_MIN_BASELINE_RATIO = 0.50
# Asymmetric damping: safety-driven reactive scale-ups are never damped, while
# cost-saving scale-downs and low-confidence forecast moves are limited to a
# fraction of the requested gap per action (at least one replica). This gives
# the controller an observation window between steps without delaying SLO
# recovery.
SCALE_DOWN_DAMPING_FACTOR = 0.5
FORECAST_DAMPING_FACTOR = 0.5

