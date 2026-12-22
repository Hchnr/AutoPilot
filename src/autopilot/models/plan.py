"""部署方案数据结构."""

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from autopilot.models.backend import VALID_KV_CACHE_DTYPES, VALID_PRECISIONS
from autopilot.models.base import StrictInputModel


class DeploymentPlan(StrictInputModel):
    """部署方案.

    禁止未知字段：reconcile 读取的是外部提供的 deployment_plan.yaml，字段名拼写
    偏差（如 ``prefill_chunk`` 误写为 ``prefill_chunk_size``）此前会被静默忽略并
    回退到该字段默认值，使运维以为改了配置实则用的是默认参数。``slo_snapshot``
    是 plan 文件里的附加键，由 ``load_deployment_plan`` 在构造前显式剔除，不属于
    本模型字段。
    """

    # 禁止非有限数值：reconcile 直接消费这些估算值，``.nan`` 会让
    # 「estimated_capacity_headroom > 0」等比较恒为假，静默跳过缩容容量投影；
    # ``.inf`` 则会污染报告数值与成本窗口。与其他外部输入模型保持同一口径。
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    gpu_pool: str
    gpu_type: str
    backend: str

    replicas: int = Field(ge=1)
    tensor_parallel: int = Field(ge=1)
    pipeline_parallel: int = Field(ge=1)

    precision: str
    kv_cache_dtype: str

    max_num_seqs: int = Field(ge=1)
    max_num_batched_tokens: int = Field(ge=1)

    enable_prefix_cache: bool
    enable_chunked_prefill: bool
    prefill_chunk_size: int = Field(default=2048, ge=1)

    # 估算指标
    # 数值范围与 TelemetryRecord 同口径：负成本/负延迟/负显存占用这类物理上不
    # 可能的取值会让 plan 报告写出「$-500.00」「月成本 $-360000」，还会触发
    # 「成本未知（单价为 0）」的分支给出与负成本矛盾的说明；estimated_memory_headroom
    # > 1 则会让 reconcile 的显存占用估算 `1 - headroom` 变成负数，即使峰值显存
    # 已超过单卡容量也判不出 TP 减半会 OOM。confidence/score 是 [0,1] 的概率与
    # 加权分，越界会把 Confidence 档位与终端置信度说明带到自相矛盾的区间。
    estimated_hourly_cost: float = Field(default=0.0, ge=0)
    estimated_peak_memory_per_gpu_gb: float = Field(default=0.0, ge=0)
    # 生成方案时该 GPU 池可用的卡数（集群快照）。`maximum_gpu_count` 是 SLO 的
    # **预算**上限，这里是集群的**物理**上限，reconcile 扩容时取二者较小者：
    # 只看预算会给出池里根本没有卡的配置（池 8 卡、预算 16 时建议 3 副本 × TP4）。
    # 旧 plan 文件没有该字段，反序列化为 None，届时扩容仍只看预算。
    gpu_pool_capacity: int | None = Field(default=None, ge=1)
    estimated_capacity_headroom: float = Field(default=0.0, ge=0, le=1)
    # 显存余量 = (gpu_memory - peak_memory) / gpu_memory，越高越安全
    estimated_memory_headroom: float = Field(default=0.0, ge=0, le=1)
    # 估算 KV cache / 峰值显存时假设的**单序列上下文长度**。KV 是按 trace 的
    # P99 上下文（`min(input_p99 + output_p99, max_model_len)`）预留的，而模型本身
    # 可以接受 max_model_len 那么长的请求。若产物只给「每 token 多少字节」和
    # 「峰值显存 X GB」，读者无从判断这个峰值对应多长的上下文，也就看不出
    # 「长请求会吃掉余量」——`estimated_peak_memory_per_gpu_gb` 是典型负载下的
    # 上界，不是最大值。旧 plan 文件没有该字段，反序列化为 None。
    kv_sizing_context_tokens: int | None = Field(default=None, ge=1)
    estimated_p95_ttft_ms: float = Field(default=0.0, ge=0)
    estimated_p95_itl_ms: float = Field(default=0.0, ge=0)

    # 规划时的负载假设（来自 traffic.jsonl 的分析结果）。容量、延迟与副本数都是
    # 按这个速率算出来的，reconcile 必须能拿观测流量与它比较，否则「按 0.14 RPS
    # 规划的方案在 17 RPS 下违反 SLO」会被读成「只差几个副本」。旧 plan 文件没有
    # 这两个字段，反序列化为 None 表示「规划速率未知」，此时不做任何比较。
    planned_avg_rps: float | None = Field(default=None, ge=0)
    planned_peak_rps: float | None = Field(default=None, ge=0)

    # 评分
    score: float = Field(default=0.0, ge=0, le=1)
    confidence: float = Field(default=1.0, ge=0, le=1)

    # 决策理由
    rationale: dict[str, str] = {}

    # P/D 分离建议（advisory）：仅当负载单相主导且集群 >= 2 池时产出。
    # 建议不改推荐方案本身；旧 plan 文件没有该字段，反序列化为 None。
    disaggregation_advisory: dict | None = Field(default=None)

    # 多池放置建议（advisory）：池打满且有同类型其他池时给出溢出放置。
    multi_pool_placement: dict | None = Field(default=None)

    @field_validator("precision")
    @classmethod
    def validate_precision(cls, v: str) -> str:
        """精度必须为已知取值：拼写错误会让显存估算静默回退到 2 字节."""
        if v not in VALID_PRECISIONS:
            raise ValueError(f"不支持的精度: {v}, 可选: {VALID_PRECISIONS}")
        return v

    @field_validator("kv_cache_dtype")
    @classmethod
    def validate_kv_cache_dtype(cls, v: str) -> str:
        """KV dtype 必须为已知取值.

        reconcile 读取的是外部提供的 plan，拼写错误（如 int4 写成 int-4）会被
        决策引擎按 2 字节处理，从而错误地建议切换到 fp8，实际反而翻倍 KV 占用。
        """
        if v not in VALID_KV_CACHE_DTYPES:
            raise ValueError(
                f"不支持的 KV cache dtype: {v}, 可选: {VALID_KV_CACHE_DTYPES}"
            )
        return v

    @model_validator(mode="after")
    def validate_batch_budget(self) -> "DeploymentPlan":
        """单批 token 预算必须装得下一个满批的序列数.

        `max_num_batched_tokens` 是一次前向的总 token 预算，`max_num_seqs` 是同一步
        最多并行多少条序列；预算小于序列数时，vLLM/SGLang 会在启动时直接拒绝
        （chunked prefill 明确要求 max_num_batched_tokens >= max_num_seqs）。此前该
        组合可以被静默读入，reconcile 甚至给出「当前部署在可接受范围内」，而
        decision_log 里连 max_num_batched_tokens 都不打印——运维看不出这份 plan
        根本起不来。
        """
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError(
                f"max_num_batched_tokens ({self.max_num_batched_tokens}) 小于 "
                f"max_num_seqs ({self.max_num_seqs}): 单批 token 预算装不下一个满批的"
                "序列数，vLLM/SGLang 会拒绝启动该配置。请调大 max_num_batched_tokens "
                "或调小 max_num_seqs。"
            )
        return self


class PlanResult(BaseModel):
    """Plan 命令的完整输出."""

    recommended: DeploymentPlan
    alternatives: list[DeploymentPlan]
    workload_summary: dict = {}
    memory_details: dict = {}
    # P/D 分离建议：仅写 decision_report 与 deployment_plan.yaml（advisory）。
    disaggregation_advisory: dict | None = None
    # 多池放置建议：同上，仅 advisory。
    multi_pool_placement: dict | None = None
