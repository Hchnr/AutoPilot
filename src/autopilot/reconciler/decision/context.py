"""Shared state passed between reconcile decision phases."""

from dataclasses import dataclass, field

from autopilot.models import DeploymentPlan, ReconcileAction
from autopilot.models.slo import SloConstraints
from autopilot.models.telemetry import TelemetryRecord
from autopilot.reconciler.safeguards import SafeguardEngine


@dataclass
class ForecastSignals:
    """Forecast flags shared between the forecast and low-utilization phases."""

    rising: bool = False
    direction_rising: bool = False
    predicted_rps: float | None = None
    latest_rps: float | None = None


@dataclass
class CandidateBuffer:
    """Ordered candidate actions with their originating signal."""

    candidates: list[ReconcileAction] = field(default_factory=list)
    origins: list[str] = field(default_factory=list)
    scale_down_candidate: ReconcileAction | None = None
    scale_down_shortfall: dict | None = None

    def tag(self, origin: str) -> None:
        """Attribute candidates newly appended since the last tag to ``origin``."""
        self.origins.extend([origin] * (len(self.candidates) - len(self.origins)))


@dataclass
class DecisionContext:
    """Resolved inputs, trigger signals and mutable candidate state for one cycle."""

    plan: DeploymentPlan
    telemetry: list[TelemetryRecord]
    analysis: dict
    constraints: SloConstraints | None
    safeguard: SafeguardEngine
    window_seconds: int
    ttft_slo: float
    itl_slo: float
    headroom_threshold: float
    forecast_period_windows: int | None
    forecast_horizon_windows: int | None
    scale_down_damping_factor: float
    forecast_damping_factor: float
    windows: list[int]
    ttft_violations: int
    itl_violations: int
    kv_utils: list[float]
    avg_kv: float
    current_kv: float
    gpu_utils: list[float]
    consecutive_low: int
    consecutive_quiet: int
    last_scale_up_index: int | None
    total_oom: int
    oom_recent: int
    oom_recent_phrase: str
    covered_windows: int
    queue_trend: str
    buffer: CandidateBuffer = field(default_factory=CandidateBuffer)
    forecast: ForecastSignals = field(default_factory=ForecastSignals)
