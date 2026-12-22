"""Plan 报告生成器."""

import math

from autopilot.analyzer.workload import (
    ASSUMED_DECODE_MS_PER_TOKEN,
    ASSUMED_PREFILL_MS_PER_TOKEN,
)
from autopilot.formatting import format_number, format_percent, format_rate
from autopilot.models import (
    BackendsConfig,
    DeploymentPlan,
    ModelSpec,
    PlanResult,
    SloConfig,
    WorkloadSummary,
)
from autopilot.models.cluster import declared_memory_gb
from autopilot.models.slo import assumed_constraint_fields


def _format_formula_operand(value: float) -> str:
    """端到端公式操作数保留 15 位有效数字，确保读者复算能还原展示结果.

    默认 ``:g`` 只保留 6 位有效数字：158.3884 + 16.30384 × 799 会被印成
    「158.388 + 16.3038 × 799」，读者复算与展示结果相差 0.04ms；token 数若
    走两位小数的 ``format_number``，799.333 会变成 799.33，乘上 ITL 后误差
    更大。``.15g`` 既保留足够精度，也照旧去掉整数的小数点并清理浮点噪声。
    """
    return f"{value:.15g}"


def _exceeds_p99_budget(value: float, budget: float) -> bool:
    """估算 P99 端到端延迟是否明确超过声明预算（阈值上的浮点误差视为达标）.

    e2e = P95 TTFT + P95 ITL × (P99 output - 1) 由画像插值/放大后的浮点相乘相加
    得到，恰好落在预算上时可能带 1e-12 级噪声（如 12285.000000000002 对预算
    12285）。严格 ``>`` 会输出「12285ms > p99_e2e_ms = 12285.0ms」这条自相矛盾
    的告警；与规划器 ``_within_limit`` / reconcile 延迟门禁共用同一容差口径。
    """
    if value <= budget:
        return False
    return not math.isclose(value, budget, rel_tol=1e-12, abs_tol=1e-9)


def scale_out_allowance(plan: DeploymentPlan, slo: SloConfig) -> tuple[int, str]:
    """算出本方案还能加多少个副本的「额度」以及额度由谁决定.

    「加副本」这条建议并非总能执行：推荐方案自己可能已经吃满额度。此时报告开头
    那两行 `Total GPUs: 8` 与 `GPU Pool Capacity: 8 GPUs` 就和「add replicas」
    直接打架——池里再没有卡，加副本只能先扩池或抬 `maximum_gpu_count`。返回
    （还能新增的卡数, 决定额度的名字），供报告与 CLI 共用，避免两边口吻不一。
    """
    used = plan.replicas * plan.tensor_parallel * plan.pipeline_parallel
    allowance = slo.constraints.maximum_gpu_count
    limit_name = "maximum_gpu_count"
    if plan.gpu_pool_capacity is not None and plan.gpu_pool_capacity < allowance:
        allowance = plan.gpu_pool_capacity
        limit_name = "the GPU pool's capacity"
    return max(allowance - used, 0), limit_name


def confidence_level(confidence: float) -> str:
    """把方案置信度映射到与 ProfileLookup 来源一致的四档.

    ``exact``（精确匹配 / 1.0）、``interpolated``（同卡插值或外推 / 0.7）、
    ``scaled``（跨 GPU 缩放 / 0.5）、``default``（保守默认 / 0.3）。

    报告文案与 CLI 摘要共用这一处阈值：两边各写一份 0.8/0.6/0.4 时，调阈值必然
    漏改一处，终端和报告会对同一份方案给出不同档位。
    """
    if confidence >= 0.8:
        return "exact"
    if confidence >= 0.6:
        return "interpolated"
    if confidence >= 0.4:
        return "scaled"
    return "default"


#: 约束字段 → (报告展示名, 单位)；顺序与报告 Resource Constraints 一致
_CONSTRAINT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("p95_ttft_ms", "P95 TTFT", "ms"),
    ("p95_itl_ms", "P95 ITL", "ms"),
    ("p99_e2e_ms", "P99 end-to-end", "ms"),
    ("minimum_quality_retention", "min quality retention", ""),
    ("minimum_capacity_headroom", "min capacity headroom", "ratio"),
    ("maximum_gpu_count", "max GPU count", ""),
)


def assumed_constraints(slo: SloConfig) -> list[str]:
    """列出 slo.yaml 未显式声明、因而取内置默认值的约束（含生效数值）.

    ``SloConstraints`` 的字段默认值让「没写」与「写成默认值」在产物里长得一样：
    报告一律写成 ``SLO: P95 TTFT ≤ 800ms``，读者会当成自己声明的目标，实际却是
    内置默认。真实 SLO 更宽松时方案被过度预留（多买卡），更严格时方案本身不达标
    而报告仍在自夸满足 SLO——两种都需要读者知道「这个数字不是你要的」。
    """
    # 「没写」的判定收在 models/slo.py 一处：reconcile 侧「快照里哪些阈值其实
    # 是内置默认」读的是同一个函数，避免两边口径漂移。
    assumed_fields = set(assumed_constraint_fields(slo))
    assumed: list[str] = []
    for name, label, unit in _CONSTRAINT_FIELDS:
        if name not in assumed_fields:
            continue
        value = getattr(slo.constraints, name)
        if unit == "ms":
            shown = f"{value:g}ms"
        elif unit == "ratio":
            shown = format_percent(value)
        else:
            shown = f"{value:g}"
        assumed.append(f"{label} {shown}")
    return assumed


def generate_plan_report(
    result: PlanResult,
    workload: WorkloadSummary,
    slo: SloConfig,
    model: ModelSpec,
    backends: BackendsConfig,
) -> str:
    """生成 decision_report.md."""
    plan = result.recommended
    lines = []

    lines.append("# Deployment Decision Report\n")

    # Workload Summary
    lines.append("## Workload Summary\n")
    lines.append(f"- Total requests: {workload.total_requests}")
    lines.append(
        f"- Input tokens: P50={format_number(workload.input_tokens_p50)}, "
        f"P90={format_number(workload.input_tokens_p90)}, "
        f"P99={format_number(workload.input_tokens_p99)}"
    )
    lines.append(
        f"- Output tokens: P50={format_number(workload.output_tokens_p50)}, "
        f"P90={format_number(workload.output_tokens_p90)}, "
        f"P99={format_number(workload.output_tokens_p99)}"
    )
    lines.append(
        f"- Average RPS: {format_rate(workload.avg_rps)}, "
        f"Peak RPS: {format_rate(workload.peak_rps)}"
    )
    if workload.rps_span_unknown:
        # 观测跨度不足 1 秒（含所有记录同时间戳/只有一条记录）时，RPS 是「记录数 /
        # 1 秒」的假设值，不是测量值：直接写成 "Average RPS: N" 会让运维以为这是
        # 实测吞吐，进而按它采购；毫秒级跨度若按实测折算，2 条请求会变成 2000 rps，
        # 方案直接判无解，而真正原因只是 trace 太短。
        lines.append(
            "- ⚠️ **RPS basis is assumed, not measured**: the trace's observation span "
            "is shorter than 1 second (records may even share one timestamp), so no "
            "request rate can be derived from it. The RPS/concurrency figures above "
            "assume the whole trace arrived within 1 second (hence requests-in-trace == "
            "RPS). If the real trace spans longer, the load — and therefore the "
            "capacity, GPU count and cost below — is overstated; re-export the trace "
            "with real per-request timestamps covering at least a few minutes before "
            "acting on this plan."
        )
    # 候选生成器把 KV cache 的上下文长度取 min(P99 input + P99 output, max_model_len)，
    # 即超过上下文窗口的部分被静默截掉：这类请求在后端根本跑不完一整轮（会被截断
    # 或拒绝），方案的延迟/吞吐只对「装得下」的那部分流量成立，必须说明。
    p99_context = workload.input_tokens_p99 + workload.output_tokens_p99
    if p99_context > model.max_model_len:
        lines.append(
            "- ⚠️ **Part of the trace exceeds the model context window**: P99 input + "
            f"P99 output = {format_number(p99_context)} tokens > max_model_len = "
            f"{model.max_model_len}. Requests longer than the window cannot be served in "
            "one pass (the backend truncates or rejects them), so the latency, throughput "
            "and KV-cache sizing below only describe the requests that fit — the KV "
            "estimate assumes the context is capped at max_model_len. Measure the share of "
            "oversized requests (or raise max_model_len) before acting on this plan"
        )
    lines.append(f"- Burst ratio: {workload.burst_ratio:.2f}")
    lines.append(f"- Prefix reuse rate: {workload.prefix_reuse_rate:.2%}")
    lines.append(
        f"- Prefix coverage: {workload.requests_with_prefix / max(workload.total_requests, 1):.2%}"
    )
    lines.append(
        f"- Estimated concurrency: {workload.estimated_concurrency:.1f} "
        f"(Little's law with an assumed {ASSUMED_DECODE_MS_PER_TOKEN:g}ms decode + "
        f"{ASSUMED_PREFILL_MS_PER_TOKEN:g}ms prefill per token — an assumption, not a "
        "measurement; see Unverified Assumptions)"
    )
    # 延迟/SLO 按峰值并发估算，而上面一行是平均并发。两个数字都写出来，读者才
    # 不会以为「Estimated concurrency 8.3」就是 SLO 判定的分母（突发时差 7.9 倍）。
    if workload.peak_concurrency > workload.estimated_concurrency:
        lines.append(
            f"- Peak concurrency: {workload.peak_concurrency:.1f} at peak RPS "
            f"(same assumption; the latency/SLO estimates below and this plan's TTFT/ITL "
            f"checks are sized on this, not on the average-load figure above)"
        )
    lines.append(
        f"- Workload type: {'prefill-heavy' if workload.is_prefill_heavy else 'decode-heavy'}"
    )
    lines.append(
        f"- Latency sensitivity: {'high' if workload.is_latency_sensitive else 'throughput-oriented'}"
    )
    if workload.has_time_pattern:
        lines.append(
            f"- Time pattern: yes (peak={format_rate(workload.peak_window_rps)} RPS, "
            f"valley={format_rate(workload.valley_window_rps)} RPS)"
        )
    else:
        lines.append("- Time pattern: no significant pattern")
    lines.append("")

    # Resource Constraints
    lines.append("## Resource Constraints\n")
    lines.append(
        f"- Model: {model.name} ({model.parameter_count} params, {model.num_layers} layers)"
    )
    lines.append(f"- Max model length: {model.max_model_len}")
    lines.append(
        f"- SLO: P95 TTFT ≤ {slo.constraints.p95_ttft_ms}ms, P95 ITL ≤ {slo.constraints.p95_itl_ms}ms"
    )
    lines.append(f"- Max GPU count: {slo.constraints.maximum_gpu_count}")
    lines.append(
        f"- Min quality retention: {slo.constraints.minimum_quality_retention}"
    )
    lines.append(
        f"- Min capacity headroom: {format_percent(slo.constraints.minimum_capacity_headroom)}"
    )
    # 「没写」与「写成默认值」必须能区分：下面这行是唯一说明上面几个数字里
    # 哪些其实来自内置默认、并不是用户这次声明的目标。
    assumed = assumed_constraints(slo)
    if assumed:
        lines.append(
            "- ⚠️ **Assumed from built-in defaults** (not declared in slo.yaml): "
            + ", ".join(assumed)
            + " — candidates were filtered against these values"
        )
    lines.append("")

    # Recommended Configuration
    lines.append("## Recommended Configuration\n")
    lines.append(f"- GPU Pool: {plan.gpu_pool} ({plan.gpu_type})")
    # 池容量是 reconcile 扩容的物理上限（与 SLO 的 GPU 预算取小），必须可见
    if plan.gpu_pool_capacity is not None:
        lines.append(f"- GPU Pool Capacity: {plan.gpu_pool_capacity} GPUs")
    lines.append(f"- Backend: {plan.backend}")
    lines.append(f"- Replicas: {plan.replicas}")
    lines.append(f"- Tensor Parallel: {plan.tensor_parallel}")
    lines.append(f"- Pipeline Parallel: {plan.pipeline_parallel}")
    lines.append(f"- Precision: {plan.precision}")
    lines.append(f"- KV Cache Dtype: {plan.kv_cache_dtype}")
    lines.append(f"- Max Num Seqs: {plan.max_num_seqs}")
    lines.append(f"- Max Batched Tokens: {plan.max_num_batched_tokens}")
    lines.append(
        f"- Prefix Cache: {'enabled' if plan.enable_prefix_cache else 'disabled'}"
    )
    lines.append(
        f"- Chunked Prefill: {'enabled' if plan.enable_chunked_prefill else 'disabled'}"
    )
    if plan.enable_chunked_prefill:
        lines.append(f"- Prefill Chunk Size: {plan.prefill_chunk_size}")
    lines.append("")

    # Scoring Breakdown
    lines.append("## Scoring Breakdown\n")
    lines.append(f"- Overall score: {plan.score:.4f}")
    lines.append(f"- Optimization objective: {slo.objective.primary}")
    lines.append(f"- Confidence: {plan.confidence:.2f}")
    lines.append("")

    # Memory Estimation
    lines.append("## Memory Estimation\n")
    lines.append(
        f"- Estimated peak memory per GPU: {plan.estimated_peak_memory_per_gpu_gb:.1f} GB"
    )
    if result.memory_details:
        lines.append(
            f"- Model weight per GPU: {result.memory_details.get('model_weight_per_gpu_gb', 0):.1f} GB"
        )
        lines.append(
            f"- KV cache per token: {result.memory_details.get('kv_cache_per_token_bytes', 0):.0f} bytes"
        )
    # KV/峰值的估算口径：按 trace 的 P99 上下文预留，而模型可以接受 max_model_len
    # 那么长的请求。不写出这个数字，「峰值显存 56.5GB、余量 29%」会被当成最坏情况
    # 的上界，而几条长上下文请求就能把余量吃光（见下面的显式告警）。
    if plan.kv_sizing_context_tokens is not None:
        lines.append(
            f"- KV cache sizing context: {plan.kv_sizing_context_tokens} tokens per "
            "sequence (P99 input+output of the trace, capped at "
            f"max_model_len={model.max_model_len})"
        )
        if plan.kv_sizing_context_tokens < model.max_model_len:
            kv_ratio = model.max_model_len / plan.kv_sizing_context_tokens
            lines.append(
                f"- ⚠️ **Memory headroom is not a worst-case bound**: it is sized for "
                f"{plan.kv_sizing_context_tokens}-token sequences, while the model accepts "
                f"up to {model.max_model_len} tokens. A request near max_model_len holds "
                f"~{format_number(kv_ratio, reference=1.0)}× the KV of the assumed sequence, so a handful of "
                "concurrent long-context requests can exhaust the headroom above and OOM. "
                "Sizing the KV pool for the long-context share (or capping the served "
                "context) is a capacity decision this planner does not make"
            )
    lines.append("")

    # Capacity & Headroom
    lines.append("## Capacity & Headroom\n")
    lines.append(
        f"- Estimated capacity headroom: {plan.estimated_capacity_headroom:.2%}"
    )
    lines.append(
        f"- Required minimum: {format_percent(slo.constraints.minimum_capacity_headroom)}"
    )
    lines.append(f"- Estimated memory headroom: {plan.estimated_memory_headroom:.2%}")
    # 型号名里的显存与 memory_gb 矛盾时，上面的峰值显存/余量是按 memory_gb 算的，
    # 而吞吐 / 延迟按 gpu_type 查画像：两份数字描述的不是同一张卡。
    gpu_memory_gb = result.memory_details.get("gpu_memory_gb")
    declared_gb = declared_memory_gb(plan.gpu_type)
    if (
        gpu_memory_gb is not None
        and declared_gb is not None
        and abs(declared_gb - gpu_memory_gb) > 0.5
    ):
        lines.append(
            f"- ⚠️ **`memory_gb` disagrees with the GPU model name**: cluster.yaml "
            f"declares `memory_gb: {gpu_memory_gb:g}` for `gpu_type: {plan.gpu_type}`, "
            f"whose name says {declared_gb:g} GB. Feasibility, `max_num_seqs` and the "
            f"memory headroom above are computed against {gpu_memory_gb:g} GB, while "
            f"throughput / latency come from the profile keyed by `{plan.gpu_type}`. "
            "If these are not the same card, the 'fits' verdict above is about a "
            "different GPU — fix `memory_gb` (or the model name) and re-run"
        )
    lines.append("")

    # Cost Estimation
    lines.append("## Cost Estimation\n")
    total_gpus = plan.replicas * plan.tensor_parallel * plan.pipeline_parallel
    lines.append(f"- Total GPUs: {total_gpus}")
    lines.append(f"- Estimated hourly cost: ${plan.estimated_hourly_cost:.2f}")
    lines.append(f"- Estimated monthly cost: ${plan.estimated_hourly_cost * 720:.0f}")
    # 单价填 0（on-prem / 尚未询价）时三行成本全是 0：读起来像「免费」，实际是
    # 「没有价格」。同一份 0 还会让 minimize_hourly_cost 目标在所有候选上取同一个
    # 常数，排名退化为只看延迟 / 吞吐 / 质量——不点明的话，报告里「最省钱」这句话
    # 和它下面的成本列互相印证，恰好是最容易被当真的错误结论。
    if plan.estimated_hourly_cost <= 0:
        lines.append(
            "- ⚠️ **Cost is unknown, not free**: the GPU pool's "
            "`hourly_cost_per_gpu` is 0 (or every pool in the cluster is), so the "
            "hourly/monthly figures above are a missing price rather than a measured "
            "cost. `minimize_hourly_cost` then scores every candidate identically and "
            "the ranking is decided by latency / throughput / quality alone — with all "
            "prices at 0 the built-in scenarios even recommend a different plan. Fill "
            "in real per-GPU prices and re-run before using these numbers to buy anything"
        )
    lines.append("")

    # Decision Rationale
    lines.append("## Decision Rationale\n")
    for key, reason in plan.rationale.items():
        lines.append(f"- Why this {key}: {reason}")
    lines.append("")

    # Estimated Latency
    lines.append("## Estimated Latency\n")
    lines.append(
        f"- P95 TTFT: {format_number(plan.estimated_p95_ttft_ms)}ms "
        f"(SLO: {slo.constraints.p95_ttft_ms}ms)"
    )
    lines.append(
        f"- P95 ITL: {format_number(plan.estimated_p95_itl_ms)}ms "
        f"(SLO: {slo.constraints.p95_itl_ms}ms)"
    )
    # 端到端延迟 = 首 token 等待 + 其余 token 的间隔之和。SLO 里声明的
    # p99_e2e_ms 从不参与候选过滤，此前的报告也没有任何一行提及它，于是运维会
    # 认为「SLO 三条都被检查了」。实测 scenario_3（输出 P99 2977 token）：TTFT
    # 277ms + ITL 16ms × 2976 ≈ 47.9s，远超声明的 30s，报告却只字未提。
    # 这里按 P99 输出长度推算一个可对照的估计值，超出声明的预算时明确告警，
    # 而不是假装它「由 TTFT/ITL 间接覆盖」。
    e2e_p99_ms = plan.estimated_p95_ttft_ms + plan.estimated_p95_itl_ms * max(
        workload.output_tokens_p99 - 1.0, 0.0
    )
    lines.append(
        f"- Estimated P99 end-to-end latency: {format_number(e2e_p99_ms)}ms "
        f"(P95 TTFT + P95 ITL × (P99 output tokens - 1) = "
        f"{_format_formula_operand(plan.estimated_p95_ttft_ms)} + "
        f"{_format_formula_operand(plan.estimated_p95_itl_ms)} × "
        f"{_format_formula_operand(max(workload.output_tokens_p99 - 1.0, 0.0))})"
    )
    # 操作数与结果都用保留必要小数的写法而非 :.0f：结果若取整展示，
    # 8237.12 会印成 8237ms，与下一行越线告警的 8237.12ms > 8000ms 自相矛盾；
    # 操作数若取整（如 ITL 16.3038 → 16），读者按「158 + 16 × 3942」复算会得
    # 63230 而非 64429——公式存在的意义就是可复核，操作数必须能复现结果。
    # 只在用户显式写了 p99_e2e_ms 时告警：默认值（10000ms）不是任何人的预算，
    # 拿它去否定方案只会刷出一条无从处置的警告。
    declared_e2e = "p99_e2e_ms" in slo.constraints.model_fields_set
    if declared_e2e and _exceeds_p99_budget(
        e2e_p99_ms, slo.constraints.p99_e2e_ms
    ):
        # 「加副本」只在额度没吃满时可执行：池里还剩几张卡，直接看本方案的
        # replicas × TP × PP 与额度之差。吃满时仍写「add replicas」，读者照做会
        # 撞上同一份报告里的 `Total GPUs: 8` / `GPU Pool Capacity: 8 GPUs`。
        spare, limit_name = scale_out_allowance(plan, slo)
        if spare >= plan.tensor_parallel * plan.pipeline_parallel:
            remedy = "Either add replicas / a faster pool to cut per-token latency, or "
        else:
            remedy = (
                "A replica needs "
                f"{plan.tensor_parallel * plan.pipeline_parallel} more GPUs and only "
                f"{spare} remain under {limit_name}, so adding replicas requires raising "
                "that limit first; what can be done today is a pool with faster "
                "per-token latency, or "
            )
        lines.append(
            "- ⚠️ **Estimated end-to-end latency exceeds the declared P99 budget**: "
            f"{format_number(e2e_p99_ms, reference=slo.constraints.p99_e2e_ms)}ms > p99_e2e_ms = {slo.constraints.p99_e2e_ms}ms. "
            "AutoPilot only enforces P95 TTFT and P95 ITL when choosing a plan, so this "
            "plan passes every checked constraint while still missing the end-to-end "
            f"budget. {remedy}"
            "raise p99_e2e_ms if the budget was never meant to bind"
        )
    # Profile 的键是 (gpu_type, backend, precision, tp)，没有 pp 维度：PP>1 的方案拿到的是
    # 「单卡单段」画像，TTFT/ITL/吞吐都不含流水线 bubble（docs/key-considerations.md
    # 记录的损失约 (PP-1)/PP）。不声明时，读者会把 55.5% 的容量余量、433ms 的 TTFT 当成
    # PP=2 拓扑的实测外推，而这两项其实只是单段画像的直接搬用。
    if plan.pipeline_parallel > 1:
        lines.append(
            "- ⚠️ **PP="
            f"{plan.pipeline_parallel} was never measured**: profiles are keyed by "
            f"(GPU, backend, precision, TP={plan.tensor_parallel}) and carry no pipeline "
            "dimension, so the TTFT/ITL above and the capacity headroom come from a "
            "single-stage profile of the same GPU. Pipeline bubbles (≈"
            f"{format_percent((plan.pipeline_parallel - 1) / plan.pipeline_parallel)} efficiency loss "
            "in the worst case, far less with many micro-batches in flight) are not "
            "modeled, so the capacity headroom is an upper bound; measure per-token "
            "latency and throughput on the target deployment before sizing replicas "
            "from it"
        )
    lines.append("")

    # Alternatives
    lines.append("## Alternatives\n")
    if not result.alternatives:
        # 只有一个可行方案时旧报告仍渲染表头，读者看到的是「只有表头的空表」，
        # 无法区分「其余候选都被硬约束淘汰」与「报告生成出错/数据缺失」。
        lines.append(
            "除推荐方案外没有其他可行方案：其余候选均因 SLO、显存、质量保持率或 GPU 预算"
            "约束被淘汰，或因行为等价于推荐方案而被去重。"
        )
        lines.append("")
    else:
        lines.append(
            "| # | GPU Pool | Backend | TP | PP | Precision | KV Dtype | Replicas | Cost/hr | Score | Trade-off |"
        )
        lines.append(
            "|---|----------|---------|----|----|-----------|----------|----------|---------|-------|-----------|"
        )
        for i, alt in enumerate(result.alternatives, 1):
            tradeoff = _describe_tradeoff(plan, alt)
            # `auto` 在行为上等价于权重精度对应的 KV dtype（见 estimator.memory 的
            # PRECISION_BYTES 解析链），报告直接展示裸 `auto` 会让运维无法从备选表
            # 看出实际显存占用，故以 `auto(→实际dtype)` 形式标注。
            kv_display = alt.kv_cache_dtype
            if kv_display == "auto":
                kv_display = f"auto(→{alt.precision})"
            lines.append(
                f"| {i} | {alt.gpu_pool} | {alt.backend} | {alt.tensor_parallel} | "
                f"{alt.pipeline_parallel} | {alt.precision} | {kv_display} | "
                f"{alt.replicas} | "
                f"${alt.estimated_hourly_cost:.1f} | {alt.score:.3f} | {tradeoff} |"
            )
        lines.append("")

    # Confidence Assessment
    lines.append("## Confidence Assessment\n")
    level = confidence_level(plan.confidence)
    if level == "exact":
        # 「exact」只意味着 (gpu, backend, precision, TP) 这一格有实测画像；PP>1 时
        # 该画像描述的是单段部署，把它写成 "for this configuration" 会让读者以为
        # PP=2 拓扑也被校准过（实测：PP=2 方案标 High confidence 1.00）。
        suffix = (
            f", but it describes the TP={plan.tensor_parallel} single-stage topology: "
            f"PP={plan.pipeline_parallel} pipeline behaviour is not separately calibrated "
            "(see Estimated Latency)"
            if plan.pipeline_parallel > 1
            else ""
        )
        lines.append(
            f"- **High confidence** ({plan.confidence:.2f}): Profile data available for "
            f"this configuration{suffix}"
        )
    elif level == "interpolated":
        lines.append(
            f"- **Medium confidence** ({plan.confidence:.2f}): Profile interpolated "
            "or extrapolated from this GPU's measured profiles"
        )
    elif level == "scaled":
        # 0.5 来自跨 GPU 类型缩放（ProfileLookup 的 scaled 级）：数字是别的 GPU 的
        # 实测值乘以保守惩罚，此前统称「interpolated from similar configurations」，
        # 会让读者以为数据来自同款 GPU 的插值。
        lines.append(
            f"- **Medium confidence** ({plan.confidence:.2f}): Profile scaled from a "
            "different GPU type's measurements (0.8x penalty applied), "
            "validate on the target GPU before rollout"
        )
    else:
        lines.append(
            f"- **Low confidence** ({plan.confidence:.2f}): Limited profile data, using conservative estimates"
        )
    lines.append("")

    # Unverified Assumptions
    lines.append("## Unverified Assumptions\n")
    lines.append(
        "- Activation memory is assumed negligible relative to model weights and KV cache"
    )
    lines.append("- CUDA graph memory is included in runtime overhead estimate")
    # KV 与峰值显存按 trace 的 P99 上下文预留，而不是按 max_model_len：不声明
    # 会让「峰值显存 + 显存余量」被当成最坏情况的上界。
    lines.append(
        "- KV cache is sized on the trace's P99 context (see Memory Estimation), not on "
        "max_model_len: longer requests need proportionally more KV, so the peak-memory "
        "figure and the memory headroom above are bounds for the observed workload, not "
        "worst-case guarantees"
    )
    lines.append(
        "- Communication penalty factors are based on historical profiles, not measured for this specific deployment"
    )
    # 并发与 max_num_seqs 都由「单 token 服务时间」推出，而这个服务时间没有任何实测
    # 依据；不声明会让人把 max_num_seqs 当成按实测并发算出的结论。
    lines.append(
        f"- Per-token serving time is assumed to be {ASSUMED_DECODE_MS_PER_TOKEN:g}ms/token "
        f"for decode plus {ASSUMED_PREFILL_MS_PER_TOKEN:g}ms/token for prefill, not measured "
        "on this GPU. It drives both the estimated concurrency above and the batch size "
        "derived from it (max num seqs ≈ concurrency × 1.5): if real per-token latency is "
        "higher, the true concurrency and the batch size needed to serve it are larger than "
        "reported, and throughput/SLO estimates below are optimistic"
    )
    # p99_e2e_ms 只在报告里被推算对照，从不参与候选过滤：声明在 SLO 里的字段
    # 若不加这句，读者会以为「三条 SLO 都被当作硬约束检查过」。
    lines.append(
        "- End-to-end latency is derived, not measured: the figure above multiplies "
        f"P95 ITL by the trace's P99 output length ({format_number(workload.output_tokens_p99)} "
        "tokens) and adds P95 TTFT. p99_e2e_ms in slo.yaml is never used to reject "
        "candidates, so a plan can pass every checked constraint and still miss it"
    )
    # backends.yaml 里的 version 只是用户的声明，AutoPilot 从不去看实际部署
    # 的后端版本：声明后产物里没有任何痕迹，运维会以为「>=0.6.0」被校验过。
    # 这里对方案实际用到的后端逐个披露「声明了但没有校验」。
    declared_versions = []
    used_backends = dict.fromkeys(
        [plan.backend, *(a.backend for a in result.alternatives)]
    )
    for backend_name in used_backends:
        spec = backends.backends.get(backend_name)
        if spec is not None and spec.version:
            declared_versions.append(f"{backend_name} {spec.version}")
    if declared_versions:
        lines.append(
            "- Backend version floors are declared, not verified: "
            + ", ".join(declared_versions)
            + " come from backends.yaml and AutoPilot never inspects the deployed "
            "backend, so a binary older than the declared floor will silently serve "
            "this plan with fewer features (e.g. prefix cache / chunked prefill) than "
            "the estimates assume"
        )
    if level != "exact":
        lines.append(
            "- Latency estimates are based on interpolated, cross-GPU scaled, or "
            "default profiles and may differ from actual performance"
        )
    # 约束缺省值会直接决定候选淘汰与卡数：真实 SLO 更宽松时方案过度预留，
    # 更严格时推荐方案本身就不达标。后果写清楚，读者才知道要不要重跑。
    if assumed:
        lines.append(
            "- Constraints missing from slo.yaml fall back to built-in defaults ("
            + ", ".join(assumed)
            + "). If your real SLO is looser, this plan is over-provisioned (more GPUs "
            "and cost than needed); if tighter, the recommended plan can violate it "
            "while every checked constraint here is reported as met — declare them and "
            "re-run plan"
        )
    lines.append("")

    # Pre-deployment Verification
    lines.append("## Pre-deployment Verification Recommendations\n")
    lines.append(
        "1. Run a short stress test with representative traffic to verify TTFT and ITL"
    )
    lines.append("2. Monitor GPU memory usage during peak load to confirm headroom")
    lines.append(
        "3. Validate KV cache utilization stays below 90% under peak concurrency"
    )
    if plan.precision == "fp8":
        lines.append(
            "4. Run quality evaluation to confirm fp8 quality meets retention threshold"
        )
    if plan.enable_prefix_cache:
        lines.append(
            f"{'5' if plan.precision == 'fp8' else '4'}. Verify prefix cache hit rate with production traffic"
        )
    lines.append("")

    # P/D 分离建议（advisory）：负载单相主导且集群 >= 2 池时给出两池分配的提示。
    # 建议不改变推荐方案本身，报告必须明说 KV 传输开销未建模，否则读者会把
    # advisory 当成可执行方案。
    advisory = result.disaggregation_advisory
    if advisory:
        lines.append("## P/D Disaggregation Advisory\n")
        lines.append(
            f"- Trigger: {advisory['trigger']} workload\n"
            f"- Suggested prefill pool: `{advisory['prefill_pool_id']}`\n"
            f"- Suggested decode pool: `{advisory['decode_pool_id']}`\n"
            f"- Rationale: {advisory['rationale']}\n"
            f"- ⚠️ {advisory['caveat']}\n"
        )
        lines.append("")

    # 多池放置建议（advisory）：池打满且同 GPU 类型还有别的池时，给出溢出
    # 副本放置。建议不改推荐方案本身，必须明示路由开销未建模。
    placement = result.multi_pool_placement
    if placement:
        lines.append("## Multi-Pool Placement Advisory\n")
        for entry in placement["placements"]:
            lines.append(
                f"- `{entry['pool_id']}`: {entry['replicas']} replica(s)"
            )
        if "shortfall" in placement:
            lines.append(
                f"- ⚠️ Still short {placement['shortfall']} replica(s) — no same-GPU-type "
                "pool can absorb the overflow; the plan remains "
                "under-provisioned against needed capacity."
            )
        lines.append(f"- ⚠️ {placement['caveat']}")
        lines.append("")

    return "\n".join(lines)


def _describe_tradeoff(recommended: DeploymentPlan, alternative: DeploymentPlan) -> str:
    """描述备选方案相对于推荐方案的权衡.

    延迟必须同时看 TTFT 和 ITL：备选的 batch 上限更大时典型表现为「TTFT 更低
    （排队波次更少）但 ITL 更高（单批更大）」，只拿 TTFT 当作「lower latency」
    会在同一张表里既说它延迟更低、又（在推荐方案上下文里）回避它逐 token 更慢
    的事实。两项同向时仍可用概括词；混合时必须拆开写。
    """
    parts = []
    if alternative.estimated_hourly_cost > recommended.estimated_hourly_cost:
        parts.append("higher cost")
    elif alternative.estimated_hourly_cost < recommended.estimated_hourly_cost:
        parts.append("lower cost")

    ttft_lower = alternative.estimated_p95_ttft_ms < recommended.estimated_p95_ttft_ms
    ttft_higher = alternative.estimated_p95_ttft_ms > recommended.estimated_p95_ttft_ms
    itl_lower = alternative.estimated_p95_itl_ms < recommended.estimated_p95_itl_ms
    itl_higher = alternative.estimated_p95_itl_ms > recommended.estimated_p95_itl_ms
    if ttft_lower and itl_lower:
        parts.append("lower latency")
    elif ttft_higher and itl_higher:
        parts.append("higher latency")
    elif ttft_lower or ttft_higher or itl_lower or itl_higher:
        # 方向混合或只有单侧差异：逐项写，不用「latency」一笔带过
        if ttft_lower:
            parts.append("lower TTFT")
        elif ttft_higher:
            parts.append("higher TTFT")
        if itl_lower:
            parts.append("lower ITL")
        elif itl_higher:
            parts.append("higher ITL")

    if (
        alternative.estimated_capacity_headroom
        > recommended.estimated_capacity_headroom
    ):
        parts.append("more headroom")
    elif (
        alternative.estimated_capacity_headroom
        < recommended.estimated_capacity_headroom
    ):
        parts.append("less headroom")

    return ", ".join(parts) if parts else "similar profile"
