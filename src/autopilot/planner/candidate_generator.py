"""候选方案生成器 - 穷举搜索空间并剪枝."""

import logging
import math

from autopilot.estimator.gpu_arch import supports_fp8
from autopilot.estimator.memory import DEFAULT_RUNTIME_OVERHEAD_GB, MemoryEstimator
from autopilot.estimator.profile_lookup import ProfileLookup, ProfileLookupResult
from autopilot.models import (
    BackendsConfig,
    ClusterSpec,
    DeploymentPlan,
    ModelSpec,
    SloConfig,
    WorkloadSummary,
)
from autopilot.planner.diagnostics import CandidateDiagnostics

logger = logging.getLogger(__name__)

# Prefix Cache 启用阈值（单一来源，供决策与报告理由共用）
PREFIX_CACHE_MIN_COVERAGE = 0.3
PREFIX_CACHE_MIN_REUSE = 0.3

# max_num_seqs 下限（单一来源）：低于该值单 replica 吞吐过低，不如换 TP/PP 或加卡
MIN_MAX_NUM_SEQS = 16

# 权重精度对质量保持率的影响（单一来源；bf16/fp16 视为无损）。
# 此前仅对 fp8 计惩罚，导致 int8/int4 被当作无损，质量约束形同虚设。
PRECISION_QUALITY_RETENTION: dict[str, float] = {
    "bf16": 1.0,
    "fp16": 1.0,
    "fp8": 0.995,
    "int8": 0.99,
    "int4": 0.96,
}

# KV Cache dtype 额外带来的质量损失（auto 跟随权重精度，不在此表内）
KV_DTYPE_QUALITY_RETENTION: dict[str, float] = {
    "fp8": 0.998,
    "int8": 0.998,
    "int4": 0.995,
}


def combined_quality_retention(precision: str, kv_dtype: str) -> float:
    """权重精度与实际生效 KV dtype 的合并质量保持率（planner/reconcile 同判）.

    ``auto`` 跟随权重精度，因此 fp8 权重 + ``auto`` 与显式 ``fp8`` KV 是同一份
    物理配置，必须按相同保持率判定。收在一处避免 planner 候选过滤与 reconcile
    的 fp8 切换门禁各自计算、口径漂移。
    """
    effective_kv_dtype = precision if kv_dtype == "auto" else kv_dtype
    return PRECISION_QUALITY_RETENTION.get(
        precision, 1.0
    ) * KV_DTYPE_QUALITY_RETENTION.get(effective_kv_dtype, 1.0)


def quality_retention_meets(
    precision: str, kv_dtype: str, minimum_required: float
) -> bool:
    """合并质量保持率是否满足最低要求（恰等于阈值时的浮点噪声视为满足）.

    例：int4 权重 + int4 KV 理论保持率 0.96 × 0.995 = 0.9552，浮点乘积为
    0.9551999999999999，严格 ``<`` 会把等值合法的候选/切换误判为违反约束。
    """
    retention = combined_quality_retention(precision, kv_dtype)
    if retention >= minimum_required:
        return True
    return math.isclose(
        retention, minimum_required, rel_tol=1e-12, abs_tol=1e-15
    )


def exceeds_prefix_cache_threshold(value: float, threshold: float) -> bool:
    """Prefix Cache 指标是否严格超过阈值（恰等于阈值的浮点噪声视为未超过）.

    复用率由 ``1 - unique/with`` 计算：数学上恰好 30% 的复用率（如 7/10）
    得到 0.30000000000000004，严格 ``>`` 会误判达标；而覆盖率恰为 30%
    （3/10）得到 0.29999999999999999 被正确判为未达标。同一阈值下两个口径
    结论相反，且违背「需 >30%」的语义。
    """
    if value <= threshold:
        return False
    return not math.isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-15)


def _resolve_profile(
    profile_lookup: ProfileLookup | None,
    gpu_type: str,
    backend: str,
    precision: str,
    tp: int,
) -> ProfileLookupResult | None:
    """一次查询同时得到运行时开销与吞吐能力（避免同参数重复 lookup 重复告警）."""
    if profile_lookup is None:
        return None
    return profile_lookup.lookup(
        gpu_type=gpu_type, backend=backend, precision=precision, tp=tp
    )


def _warn_unknown_arch_once(
    gpu_type: str, warned: set[tuple[str, str]], aspect: str
) -> None:
    """未知型号的每个未校验方面只告警一次：不替用户猜架构，也不静默放行 fp8."""
    key = (gpu_type, aspect)
    if key in warned:
        return
    warned.add(key)
    logger.warning(
        "无法判断 %s 的 GPU 架构（未收录该型号），因此没有校验 %s 是否受支持；"
        "请自行确认，或把 gpu_type 改成已知型号",
        gpu_type,
        aspect,
    )


def _resolve_runtime_overhead(profile_result: ProfileLookupResult | None) -> float:
    """从 profile 查询结果解析运行时开销；无 profile 时回退默认值."""
    if profile_result is None:
        return DEFAULT_RUNTIME_OVERHEAD_GB
    return profile_result.profile.runtime_memory_overhead_gb


def _max_num_seqs_tier_cap(gpu_memory_gb: float) -> int:
    """单卡显存档位允许的并发上限（≥80GB / ≥48GB / 更小卡各一档）."""
    if gpu_memory_gb >= 80:
        return 256
    if gpu_memory_gb >= 48:
        return 128
    return 64


def _decide_max_num_seqs(workload: WorkloadSummary, gpu_memory_gb: float) -> int:
    """根据 workload 并发估算和 GPU 显存决定 max_num_seqs."""
    # 基础值：并发估算 * 1.5 headroom；不足下限时抬到 MIN_MAX_NUM_SEQS
    base = max(int(workload.estimated_concurrency * 1.5), MIN_MAX_NUM_SEQS)
    # 显存越大允许越多并发
    return min(base, _max_num_seqs_tier_cap(gpu_memory_gb))


def _fit_max_num_seqs(
    *,
    decided: int,
    memory_estimator: MemoryEstimator,
    precision: str,
    kv_dtype: str,
    tp: int,
    pp: int,
    context_length: int,
    gpu_memory_gb: float,
    runtime_overhead_gb: float,
) -> tuple[int, float] | None:
    """把并发上限收敛到「显存实际放得下」的最大值.

    `_decide_max_num_seqs` 只按显存容量粗分档（≥80/48/<48GB），真正的 KV 占用还
    取决于 `max_num_seqs × 上下文长度`。高并发 + 长上下文时它估出的并发上限会放不
    下，旧实现直接把整个 (pool, backend, precision, tp, pp, kv) 组合剪掉，于是出现
    「压低 max_num_seqs 就能跑，却报无可行方案」的假阴性。

    显存占用随 `max_num_seqs` 单调不减，故先试决策值（常见情形一次命中，行为不变），
    放不下则在 [MIN_MAX_NUM_SEQS, decided) 上二分，取下限仍放不下才判定该组合不可行。

    Returns:
        (max_num_seqs, 估算显存 GB)；下限也不可行时返回 None。
    """

    def check(seqs: int) -> tuple[bool, float]:
        return memory_estimator.is_feasible(
            precision=precision,
            kv_dtype=kv_dtype,
            tp=tp,
            pp=pp,
            max_num_seqs=seqs,
            context_length=context_length,
            gpu_memory_gb=gpu_memory_gb,
            runtime_overhead_gb=runtime_overhead_gb,
        )

    feasible, estimated = check(decided)
    if feasible:
        return decided, estimated

    feasible, estimated = check(MIN_MAX_NUM_SEQS)
    if not feasible:
        return None
    best: tuple[int, float] = (MIN_MAX_NUM_SEQS, estimated)

    low, high = MIN_MAX_NUM_SEQS + 1, decided - 1
    while low <= high:
        mid = (low + high) // 2
        feasible, estimated = check(mid)
        if feasible:
            best = (mid, estimated)
            low = mid + 1
        else:
            high = mid - 1

    logger.info(
        "显存受限：max_num_seqs %d → %d（tp=%d pp=%d kv_dtype=%s）",
        decided,
        best[0],
        tp,
        pp,
        kv_dtype,
    )
    return best


def _decide_batch_tokens(workload: WorkloadSummary, max_num_seqs: int) -> int:
    """决定 max_num_batched_tokens."""
    # 取 input P90 * max_num_seqs 的合理上界
    prefill_budget = int(workload.input_tokens_p90 * max_num_seqs * 0.5)
    return max(min(prefill_budget, 16384), 2048)


def _decide_prefix_cache(workload: WorkloadSummary) -> bool:
    """根据 prefix 复用率决定是否开启 prefix cache.

    需要同时满足:
    - 有足够多的请求携带 prefix (>30% 的请求)
    - prefix 本身有较好的复用率 (>0.3)
    """
    prefix_coverage = workload.requests_with_prefix / max(workload.total_requests, 1)
    return exceeds_prefix_cache_threshold(
        prefix_coverage, PREFIX_CACHE_MIN_COVERAGE
    ) and exceeds_prefix_cache_threshold(
        workload.prefix_reuse_rate, PREFIX_CACHE_MIN_REUSE
    )


def _decide_chunked_prefill(workload: WorkloadSummary) -> bool:
    """根据输入长度决定是否开启 chunked prefill."""
    return workload.input_tokens_p90 > 2048


def _decide_prefill_chunk_size(workload: WorkloadSummary) -> int:
    """决定 prefill chunk size.

    prefill-heavy 场景下使用更小的分块，降低超长输入对首 token 延迟(TTFT)的阻塞；
    decode-heavy 场景用较大的分块提升吞吐。
    """
    p50 = workload.input_tokens_p50
    if workload.is_prefill_heavy:
        if p50 > 4096:
            return 2048
        return 1024
    if p50 > 4096:
        return 4096
    elif p50 > 2048:
        return 2048
    else:
        return 1024


def generate_candidates(
    model: ModelSpec,
    cluster: ClusterSpec,
    backends: BackendsConfig,
    workload: WorkloadSummary,
    memory_estimator: MemoryEstimator,
    slo: SloConfig,
    profile_lookup: ProfileLookup | None = None,
    diagnostics: CandidateDiagnostics | None = None,
) -> list[DeploymentPlan]:
    """生成所有可行候选方案.

    搜索空间: gpu_pool × backend × precision × tp × pp × kv_cache_dtype
    剪枝: 显存不可行、GPU 数量不够、TP 不能整除 kv_heads、SLO 硬约束

    ``diagnostics`` 用于记录各剪枝原因命中的次数，无可行方案时报出瓶颈分布。
    """
    candidates = []
    constraints = slo.constraints
    warned_unknown_arch: set[tuple[str, str]] = set()

    for pool in cluster.gpu_pools:
        for backend_name, backend in backends.backends.items():
            # 交集精度
            common_precisions = [
                p
                for p in model.supported_precisions
                if p in backend.supported_precisions
            ]

            for precision in common_precisions:
                # fp8 requires gpu_arch >= sm_89（backends.yaml 里就是这句，但
                # constraints 是自由文本、从未被解析）：A100（sm_80）上照样能选出
                # fp8 权重或 fp8 KV，而 vLLM 在 sm_80 没有 fp8 kernel，方案到引擎
                # 初始化就失败。型号未知时不猜，只告警一次、继续生成。
                fp8_supported = supports_fp8(pool.gpu_type)
                if precision == "fp8" and fp8_supported is False:
                    if diagnostics is not None:
                        diagnostics.considered += 1
                        diagnostics.skipped_fp8_unsupported += 1
                    continue
                if fp8_supported is None and precision == "fp8":
                    _warn_unknown_arch_once(
                        pool.gpu_type, warned_unknown_arch, "fp8 权重精度"
                    )
                for tp in backend.tp_values:
                    # TP 必须能整除 num_kv_heads
                    if model.num_kv_heads % tp != 0:
                        if diagnostics is not None:
                            diagnostics.considered += 1
                            diagnostics.skipped_tp_indivisible += 1
                        continue

                    # 运行时开销仅取决于 pool/backend/precision/tp，循环外解析一次
                    profile_result = _resolve_profile(
                        profile_lookup, pool.gpu_type, backend_name, precision, tp
                    )
                    runtime_overhead = _resolve_runtime_overhead(profile_result)

                    for pp in backend.pp_values:
                        # 层数必须能整除 PP
                        if model.num_layers % pp != 0:
                            if diagnostics is not None:
                                diagnostics.considered += 1
                                diagnostics.skipped_layers_indivisible += 1
                            continue

                        # GPU 数量约束: tp * pp 不能超过 pool count
                        gpus_per_replica = tp * pp
                        if gpus_per_replica > pool.count:
                            if diagnostics is not None:
                                diagnostics.considered += 1
                                diagnostics.skipped_pool_capacity += 1
                            continue

                        for kv_dtype in backend.supported_kv_cache_dtypes:
                            if diagnostics is not None:
                                diagnostics.considered += 1
                            # fp8 KV cache 同样要 sm_89：A100 上开 fp8 KV 会直接拒绝启动
                            if kv_dtype == "fp8":
                                if fp8_supported is False:
                                    if diagnostics is not None:
                                        diagnostics.skipped_fp8_unsupported += 1
                                    continue
                                if fp8_supported is None:
                                    _warn_unknown_arch_once(
                                        pool.gpu_type,
                                        warned_unknown_arch,
                                        "fp8 KV cache",
                                    )
                            # 质量约束: 权重精度 + 实际 KV dtype 的损失累乘。
                            # auto 跟随权重精度，因此 fp8 权重 + auto 与显式 fp8 KV
                            # 是同一份物理配置，必须按相同保持率判定，否则显式
                            # fp8 因 0.995×0.998 被剪、auto 却按 0.995 放行。
                            if not quality_retention_meets(
                                precision,
                                kv_dtype,
                                constraints.minimum_quality_retention,
                            ):
                                if diagnostics is not None:
                                    diagnostics.skipped_quality += 1
                                continue

                            # 决定上下文长度（用 P99 input + output）
                            context_len = int(
                                min(
                                    workload.input_tokens_p99
                                    + workload.output_tokens_p99,
                                    model.max_model_len,
                                )
                            )

                            # 流量 token 全为零（或 99%+ 请求 token 为 0 使 P99 退化为
                            # 0）时上下文长度为 0：KV cache、显存峰值与并发上限全部
                            # 失去意义（按 0 token 会「装下」无穷并发），且
                            # kv_sizing_context_tokens 的 ge=1 校验会以裸 pydantic
                            # 错误崩溃，用户看不出根因在 traffic。在计算处直接拒绝。
                            if context_len < 1:
                                raise ValueError(
                                    "流量的 P99 上下文长度为 0（input_tokens/output_tokens"
                                    " 全为零或几乎全为零），无法估算 KV cache 与并发上限；"
                                    "请检查 traffic.jsonl 的 token 字段是否真实"
                                )

                            # 并发上限按显存收敛：放不下就压低 max_num_seqs，
                            # 而不是把整个组合丢掉（否则会误报「无可行方案」）
                            fitted = _fit_max_num_seqs(
                                decided=_decide_max_num_seqs(
                                    workload, pool.memory_gb
                                ),
                                memory_estimator=memory_estimator,
                                precision=precision,
                                kv_dtype=kv_dtype,
                                tp=tp,
                                pp=pp,
                                context_length=context_len,
                                gpu_memory_gb=pool.memory_gb,
                                runtime_overhead_gb=runtime_overhead,
                            )
                            if fitted is None:
                                if diagnostics is not None:
                                    diagnostics.skipped_memory += 1
                                continue

                            # 决定 batch 参数
                            max_num_seqs, estimated_mem = fitted
                            max_batched_tokens = _decide_batch_tokens(
                                workload, max_num_seqs
                            )

                            # 计算可用 replica 数（gpus_per_replica <= pool.count
                            # 已在上面守卫，故此处至少为 1）
                            max_replicas = pool.count // gpus_per_replica

                            # 根据吞吐需求估算需要的 replica
                            # 简化：确保有足够 headroom
                            needed_replicas = max(
                                _estimate_replicas(
                                    workload,
                                    max_num_seqs,
                                    constraints.minimum_capacity_headroom,
                                ),
                                _required_replicas_by_capacity(
                                    profile_result,
                                    workload,
                                    constraints.minimum_capacity_headroom,
                                ),
                            )
                            replicas = min(max(needed_replicas, 1), max_replicas)

                            # GPU 总数约束
                            total_gpus = replicas * gpus_per_replica
                            if total_gpus > constraints.maximum_gpu_count:
                                # 缩减 replica
                                replicas = (
                                    constraints.maximum_gpu_count // gpus_per_replica
                                )
                                if replicas < 1:
                                    if diagnostics is not None:
                                        diagnostics.skipped_budget += 1
                                    continue
                                total_gpus = replicas * gpus_per_replica

                            # Cache 决策
                            enable_prefix_cache = _decide_prefix_cache(
                                workload
                            ) and backend.features.get("prefix_cache", False)
                            enable_chunked = _decide_chunked_prefill(
                                workload
                            ) and backend.features.get("chunked_prefill", False)
                            chunk_size = _decide_prefill_chunk_size(workload)
                            # 关闭 chunked prefill 时，一次前向必须装下整条 prompt：
                            # 单批 token 预算就是可服务的上下文上限，而 vLLM 在
                            # 「关闭 chunked prefill 且预算 < max_model_len」的组合下
                            # 直接拒绝启动。实测 scenario_2（长生成、短输入）挑出的
                            # 推荐方案正是 6104 vs 32768、chunked prefill 关闭——工具
                            # 推荐一份自己都说起不来的配置，再让读者自己去改。这里改为
                            # 由生成端保证自洽：预算装不下模型窗口就把 chunked prefill
                            # 打开（chunk 压到预算以内），「关闭」只保留给预算够的模型。
                            if (
                                not enable_chunked
                                and backend.features.get("chunked_prefill", False)
                                and max_batched_tokens < model.max_model_len
                            ):
                                enable_chunked = True
                                chunk_size = min(chunk_size, max_batched_tokens)

                            # 后端没有声明 chunked_prefill 能力时上面那步无法救场，只能
                            # 反过来让预算覆盖整个窗口：关闭分块时一次前向必须装下整条
                            # prompt，vLLM 在「预算 < max_model_len」时直接拒绝启动，故
                            # 预算是被窗口定容的**下界**而不是上限。预算不参与延迟/吞吐
                            # 估算（见 scorer），把它抬到窗口长度只是把「开不起来的配置」
                            # 换成「能起来的配置」，不改变分数与容量结论。
                            if (
                                not enable_chunked
                                and max_batched_tokens < model.max_model_len
                            ):
                                max_batched_tokens = max(
                                    model.max_model_len, max_num_seqs
                                )

                            # 成本
                            hourly_cost = total_gpus * pool.hourly_cost_per_gpu

                            candidate = DeploymentPlan(
                                gpu_pool=pool.id,
                                gpu_type=pool.gpu_type,
                                backend=backend_name,
                                replicas=replicas,
                                tensor_parallel=tp,
                                pipeline_parallel=pp,
                                precision=precision,
                                kv_cache_dtype=kv_dtype,
                                max_num_seqs=max_num_seqs,
                                max_num_batched_tokens=max_batched_tokens,
                                enable_prefix_cache=enable_prefix_cache,
                                enable_chunked_prefill=enable_chunked,
                                prefill_chunk_size=chunk_size,
                                estimated_hourly_cost=hourly_cost,
                                estimated_peak_memory_per_gpu_gb=estimated_mem,
                                gpu_pool_capacity=pool.count,
                                # 显存峰值是按这个上下文长度算出来的：写进方案，
                                # 产物才能说明「峰值显存」对应多长的请求（而不是
                                # 让读者以为它覆盖 max_model_len 的最坏情况）。
                                kv_sizing_context_tokens=context_len,
                                # 把规划速率写进方案：reconcile 需要判断观测流量
                                # 是否还在本方案的适用范围内。
                                planned_avg_rps=workload.avg_rps,
                                planned_peak_rps=workload.peak_rps,
                            )
                            candidates.append(candidate)

    if diagnostics is not None:
        diagnostics.generated = len(candidates)
    return candidates


def _required_replicas_by_capacity(
    profile_result: ProfileLookupResult | None,
    workload: WorkloadSummary,
    min_headroom: float,
) -> int:
    """按吞吐能力反推「满足容量余量」所需的最少副本数（无依据时返回 1，即不提要求）.

    ``_estimate_replicas`` 只按并发估算，与评分阶段判定容量余量用的**吞吐**口径
    不一致：长输入但并发低、输出短的负载（如 6 rps、输入 P90 4k、输出 25 token）
    按并发只需要 1 个副本，而 1 个副本的 prefill 吞吐达不到
    ``minimum_capacity_headroom``，该组合就在评分阶段被整条淘汰；池子里明明还有
    卡可以靠加副本来满足，结果要么报「无法生成任何可行部署方案」，要么退而选择
    评分更差的组合。实测 8×H800-80GB + 上述 trace：修复前推荐 TP=8/1 副本
    （评分 0.661、confidence 0.70），修复后推荐 TP=4/2 副本（评分 0.732、
    confidence 1.00、预估 TTFT 269ms vs 338ms），两者总价相同。

    只在拿到实测或按实测插值/缩放的数据时启用：``source == "default"`` 是保守
    猜测（prefill 仅 5000 tok/s），按猜测值放大副本数会让无 profile 的 GPU 成本
    虚高，那种情形仍留给评分阶段用同一份猜测 profile 判定容量余量。
    """
    if profile_result is None or profile_result.source == "default":
        return 1
    profile = profile_result.profile
    decode_capacity = profile.maximum_decode_tokens_per_second
    prefill_capacity = profile.maximum_prefill_tokens_per_second
    # 吞吐字段在 RuntimeProfile 上有 gt=0 校验，二者恒为正
    decode_ratio = workload.peak_rps * workload.output_tokens_p50 / decode_capacity
    prefill_ratio = workload.peak_rps * workload.input_tokens_p90 / prefill_capacity
    needed_value = max(decode_ratio, prefill_ratio) / (1.0 - min_headroom)
    # 浮点连除在整数边界上可能略微向上偏（2.1 / 0.7 = 3.0000000000000004），
    # 直接 ceil 会凭空多算一个副本（成本 +33%）。容差内吸附到整数再取整。
    if math.isclose(
        needed_value, round(needed_value), rel_tol=1e-12, abs_tol=1e-9
    ):
        needed_value = float(round(needed_value))
    needed = math.ceil(needed_value)
    return max(needed, 1)


def _estimate_replicas(
    workload: WorkloadSummary, max_num_seqs: int, headroom: float
) -> int:
    """估算需要的 replica 数（基于并发）."""
    # 每个 replica 能处理 max_num_seqs 个并发
    needed_capacity = workload.estimated_concurrency * (1 + headroom)
    # 考虑突发
    needed_capacity *= workload.burst_ratio
    needed_value = needed_capacity / max_num_seqs
    # 需求恰为单副本并发整数倍时（如 20×1.2×1.25 = 30 = max_num_seqs），
    # int(x)+1 会凭空多算一个副本（成本翻倍）；吸附整数后向上取整。
    if math.isclose(needed_value, round(needed_value), rel_tol=1e-12, abs_tol=1e-9):
        needed_value = float(round(needed_value))
    replicas = math.ceil(needed_value)
    return max(replicas, 1)
