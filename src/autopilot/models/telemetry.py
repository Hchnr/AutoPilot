"""线上 Telemetry 数据."""

from pydantic import BaseModel, ConfigDict, Field


class TelemetryRecord(BaseModel):
    """单个时间窗口的 Telemetry.

    数值带有物理边界：利用率/错误率必须落在 [0,1]，计数与速率为非负。
    越界值会污染下游阈值判断（如 kv_cache_utilization=2.0 会恒过 0.95 临界），
    因此在加载边界即拒绝。

    禁止未知字段：字段名拼写偏差（如 ``omm_count``）会被静默忽略并回退到
    默认 0，悄悄丢弃真实存在的 OOM 信号，使决策引擎错过最高优先级的应急操作。

    禁止非有限数值（±Inf/NaN）：JSON 允许 ``Infinity`` 字面量，而 ``ge``/``le``
    边界拦不住 ``+Inf``（``inf >= 0`` 成立）。一条 ``p95_itl_ms=Infinity`` 会让
    分析摘要输出 ``avg=inf``、并把本应上升的趋势误判为 ``decreasing``
    （首段有限、末段为 inf 时 ``second/first`` 比值失真），污染下游决策。
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    timestamp: str  # ISO format
    request_rate: float = Field(ge=0)
    queue_depth: int = Field(default=0, ge=0)

    p95_ttft_ms: float = Field(ge=0)
    p95_itl_ms: float = Field(ge=0)

    gpu_utilization: float = Field(ge=0, le=1)
    kv_cache_utilization: float = Field(ge=0, le=1)

    oom_count: int = Field(default=0, ge=0)
    error_rate: float = Field(default=0.0, ge=0, le=1)


class ReconcileAction(BaseModel):
    """Reconcile 建议的操作."""

    action: str  # scale_replicas, adjust_max_num_seqs, etc.
    field: str = ""  # 修改的字段名
    from_value: int | float | bool | str = ""
    to_value: int | float | bool | str = ""
    reason: str
    confidence: float
    risk_level: str = "low"  # low | medium | high
    requires_restart: bool = False


class ReconcileResult(BaseModel):
    """Reconcile 命令的完整输出."""

    actions: list[ReconcileAction]
    analysis_summary: dict = {}
    current_plan: dict = {}
