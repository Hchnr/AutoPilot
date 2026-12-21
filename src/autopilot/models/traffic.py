"""流量数据结构."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from autopilot.models.base import StrictInputModel

# 请求优先级：仅这三类参与 workload 分析（interactive 计入延迟敏感）
Priority = Literal["interactive", "batch", "background"]


class TrafficRecord(StrictInputModel):
    """单条流量记录.

    token 数为非负整数：负数会污染百分位/均值与并发估算，故在加载边界拒绝。
    priority 限定为已知枚举：拼写错误（如 "interactiv"）会静默丢失延迟敏感
    计数，导致 workload 分类与 SLO 权重偏差，故在加载边界拒绝。

    禁止未知字段：字段名拼写偏差（如 ``prority``）会被静默忽略并回退到默认
    的 ``interactive``，悄悄把 batch 请求当作延迟敏感，抬高延迟权重。
    """

    model_config = ConfigDict(extra="forbid")

    timestamp_ms: int  # 绝对时间 Unix 毫秒
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    prefix_id: str | None = None
    priority: Priority = "interactive"


class WorkloadSummary(BaseModel):
    """Workload 分析结果."""

    # Token 长度分布
    input_tokens_p50: float
    input_tokens_p90: float
    input_tokens_p99: float
    output_tokens_p50: float
    output_tokens_p90: float
    output_tokens_p99: float

    # 请求速率
    avg_rps: float
    peak_rps: float
    burst_ratio: float  # peak / avg
    # 观测跨度不足 1 秒（含跨度为 0，即所有记录同时间戳）时 RPS 无法测量，此时
    # avg/peak 退化为「记录数 / 1 秒」的假设口径。报告必须据此声明假设，否则
    # N 条同刻请求会被读成 N rps，而毫秒级跨度会把 2 条请求读成 2000 rps，
    # 容量需求被严重高估（甚至直接判无解）。
    rps_span_unknown: bool = False

    # Prefix 复用
    prefix_reuse_rate: float  # 1 - unique_prefixes / requests_with_prefix（越高复用越多）
    total_requests: int
    requests_with_prefix: int

    # 并发估算
    estimated_concurrency: float
    # 峰值负载下的并发（同一 Little's law 系数，把 avg_rps 换成 peak_rps）。
    # SLO 是对「每一个请求」的承诺，峰值时刻的请求同样要满足；而 estimated_concurrency
    # 是平均速率下的并发，突发流量下两者相差 burst_ratio 倍。延迟/SLO 估算按这个值算
    # （容量余量本来就用 peak_rps），否则同一份产物里两个指标用了不同负载口径。
    # 默认 0 表示未知（旧产物/手工构造），消费方回退到 estimated_concurrency。
    peak_concurrency: float = 0.0

    # 分类
    is_prefill_heavy: bool  # input_tokens 占比高
    is_latency_sensitive: bool  # interactive 请求占比高

    # 时间模式
    has_time_pattern: bool  # 是否有明显峰谷
    peak_window_rps: float = 0.0
    valley_window_rps: float = 0.0
