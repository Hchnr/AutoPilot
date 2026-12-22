"""方案评分与排序."""

import logging
import math

from autopilot.estimator.profile_lookup import ProfileLookup
from autopilot.formatting import format_number, format_percent
from autopilot.models import (
    ClusterSpec,
    DeploymentPlan,
    SloConfig,
    WorkloadSummary,
)
from autopilot.planner.candidate_generator import (
    MIN_MAX_NUM_SEQS,
    PREFIX_CACHE_MIN_COVERAGE,
    PREFIX_CACHE_MIN_REUSE,
    _decide_max_num_seqs,
    _max_num_seqs_tier_cap,
    exceeds_prefix_cache_threshold,
)
from autopilot.planner.diagnostics import CandidateDiagnostics

logger = logging.getLogger(__name__)

# 各优化目标的权重向量 (cost, headroom, latency, confidence)
OBJECTIVE_WEIGHTS: dict[str, tuple[float, float, float, float]] = {
    "minimize_hourly_cost": (0.5, 0.2, 0.2, 0.1),
    "maximize_goodput": (0.2, 0.3, 0.4, 0.1),
}


def _weights_for(slo: SloConfig) -> tuple[float, float, float, float]:
    """primary objective 对应的权重向量."""
    return OBJECTIVE_WEIGHTS[slo.objective.primary]


def _resolve_profile(
    plan: DeploymentPlan, profile_lookup: ProfileLookup, cluster: ClusterSpec
):
    """一次解析 GPU 池与 profile，供延迟和余量估算复用."""
    gpu_pool = next((p for p in cluster.gpu_pools if p.id == plan.gpu_pool), None)
    if gpu_pool is None:
        return None, None
    result = profile_lookup.lookup(
        gpu_type=gpu_pool.gpu_type,
        backend=plan.backend,
        precision=plan.precision,
        tp=plan.tensor_parallel,
    )
    return gpu_pool, result


def _within_limit(value: float, limit: float) -> bool:
    """估算值是否不超过 SLO 上限（恰等于上限时的浮点误差视为达标）.

    延迟由多个浮点因子连乘得到：如 ITL = 24ms × 1.35 = 32.400000000000006，
    数学上恰好等于 32.4ms 的 SLO，严格 ``>`` 却会把唯一候选判为超限淘汰。
    """
    if value <= limit:
        return True
    return math.isclose(value, limit, rel_tol=1e-12, abs_tol=1e-9)


def _at_least(value: float, threshold: float) -> bool:
    """估算值是否达到下限（恰等于下限时的浮点误差视为达标）."""
    if value >= threshold:
        return True
    return math.isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-9)


def _estimate_latency(
    plan: DeploymentPlan,
    workload: WorkloadSummary,
    gpu_pool,
    profile_result,
) -> tuple[float, float, float]:
    """估算延迟 (p95_ttft_ms, p95_itl_ms, confidence).

    与 profile 中的吞吐字段自洽：
    - prefill 时间 = input_p90 / 最大 prefill 吞吐
    - TTFT = base_ttft_ms（固定开销：排队 + 首 token）+ prefill 时间

    `max_num_seqs` 是每副本的批次上限（候选生成阶段用它当每副本容量估算副本数），
    因此并发必须区分「批内并发」与「排队轮次」：
    - 批内并发 = min(每副本并发, max_num_seqs)，负载因子据此计算——
      批次不会被撑到超过 max_num_seqs，批内退化到上限即饱和；
    - 超出上限的请求不是被同时处理，而是等下一轮调度，即排队轮次
      = ceil(每副本并发 / max_num_seqs)，只放大 TTFT（ITL 反映的是批内单步耗时）。
    否则估算会宣称「每副本并发 45 > 批次上限 20」的方案 TTFT 仍在 SLO 内。

    并发本身取 `workload.peak_concurrency`（峰值负载口径，缺省回退到平均并发）：
    SLO 覆盖峰值时刻的请求，而容量余量本来就按 peak_rps 估算；若延迟按平均并发
    估算，突发流量（如 burst_ratio 7.9）下 TTFT 会被低估近一个数量级。
    """
    if gpu_pool is None or profile_result is None:
        return 999999.0, 999999.0, 0.0

    profile = profile_result.profile
    confidence = profile_result.confidence

    # 通信惩罚（RuntimeProfile 校验保证覆盖全部 Topology 枚举键，无需兜底常数）
    topology = gpu_pool.topology
    comm_penalty = profile.communication_penalty[topology]

    # 每副本并发拆成「批内并发」与「排队轮次」，见 docstring。
    # 并发按**峰值**负载取：SLO 是对每一个请求的承诺，峰值时刻的请求同样要满足；
    # estimated_concurrency 是平均速率下的并发，突发流量下两者相差 burst_ratio 倍。
    # 用平均并发会把突发场景的 TTFT 系统性低估，让「峰值必然超 SLO」的方案以
    # 「在 SLO 内」被推荐——而同一份报告里的容量余量本来就按 peak_rps 算。
    peak_concurrency = max(workload.peak_concurrency, workload.estimated_concurrency)
    concurrency_per_replica = peak_concurrency / max(plan.replicas, 1)
    batch_limit = max(plan.max_num_seqs, 1)
    in_batch_concurrency = min(concurrency_per_replica, batch_limit)
    load_factor = 1.0 + 0.1 * max(0, in_batch_concurrency - 10)
    raw_waves = concurrency_per_replica / batch_limit
    # 并发恰好是批次上限整数倍时，浮点连除可能略向上偏（如 16.000000000000004 / 16），
    # 直接 ceil 会把 1 轮算成 2 轮，TTFT 凭空翻倍并误判超 SLO。
    if math.isclose(raw_waves, round(raw_waves), rel_tol=1e-12, abs_tol=1e-9):
        raw_waves = float(round(raw_waves))
    queue_waves = max(1, math.ceil(raw_waves))

    # prefill 时间由 profile 吞吐反推（throughput 已含 TP 效率）
    prefill_tps = profile.maximum_prefill_tokens_per_second
    prefill_time_ms = (
        workload.input_tokens_p90 / prefill_tps * 1000.0 if prefill_tps > 0 else 0.0
    )

    estimated_ttft = (
        (profile.base_ttft_ms + prefill_time_ms) * comm_penalty * load_factor * queue_waves
    )

    # ITL 估算: base_itl * comm_penalty * load_factor
    estimated_itl = profile.base_itl_ms * comm_penalty * load_factor

    return estimated_ttft, estimated_itl, confidence


def _fit_replicas_to_latency(
    plan: DeploymentPlan,
    workload: WorkloadSummary,
    gpu_pool,
    profile_result,
    constraints,
) -> tuple[DeploymentPlan, float, float, float] | None:
    """按池与额度上限逐个加副本，返回「满足延迟 SLO 且副本数最小」的方案.

    副本数是候选生成阶段按 ``minimum_capacity_headroom`` 反推的（吞吐口径），
    延迟只是评分阶段的事后过滤。于是当 SLO 实际由 TTFT 绑定时，工具不会再多用
    一个副本去换延迟，而是把整条组合直接淘汰：

    - 池里还有卡、加一个副本就能满足 SLO，却报「无法生成任何可行部署方案」；
    - 更荒谬的是放宽 ``minimum_capacity_headroom``（0.20 → 0.0，配置允许）反而
      从「有方案」变成「无解」——余量目标越小，反推的副本数越少，延迟就越差。
      实测 scenario_1 流量放大 20 倍、8 卡池：0.20 推荐 TP=1/8 副本（TTFT 770ms），
      改成 0.0 后副本数降到 7、TTFT 864ms 超 800ms 的 SLO，工具判定全池无解，
      而同一份配置的 8 副本就在池里可用。

    加副本同时改善 TTFT（每副本并发降低，排队轮次减少）与 ITL（批内负载因子），
    因此这里统一按两条延迟约束判断。超过池可用卡数或 ``maximum_gpu_count`` 时
    不再继续加，返回 ``None`` 表示这条组合确实满足不了。
    """
    gpus_per_replica = plan.tensor_parallel * plan.pipeline_parallel
    max_by_pool = (
        gpu_pool.count // gpus_per_replica if gpu_pool is not None else plan.replicas
    )
    max_by_budget = constraints.maximum_gpu_count // gpus_per_replica
    limit = min(max_by_pool, max_by_budget)
    for replicas in range(plan.replicas + 1, limit + 1):
        trial = plan.model_copy(update={"replicas": replicas})
        ttft, itl, confidence = _estimate_latency(
            trial, workload, gpu_pool, profile_result
        )
        if _within_limit(
            ttft, constraints.p95_ttft_ms
        ) and _within_limit(itl, constraints.p95_itl_ms):
            return trial, ttft, itl, confidence
    return None


def _compute_cost(plan: DeploymentPlan, cluster: ClusterSpec) -> float:
    """计算每小时成本."""
    gpu_pool = next((p for p in cluster.gpu_pools if p.id == plan.gpu_pool), None)
    if gpu_pool is None:
        return float("inf")

    total_gpus = plan.replicas * plan.tensor_parallel * plan.pipeline_parallel
    return total_gpus * gpu_pool.hourly_cost_per_gpu


def _compute_capacity_headroom(
    plan: DeploymentPlan,
    workload: WorkloadSummary,
    gpu_pool,
    profile_result,
) -> float:
    """计算容量余量（同时计入 prefill 与 decode 两个瓶颈）.

    需求侧：
    - decode 负载 = peak_rps × output_tokens_p50
    - prefill 负载 = peak_rps × input_tokens_p90
    供给侧：
    - decode 能力 = maximum_decode_tokens_per_second × replicas
    - prefill 能力 = maximum_prefill_tokens_per_second × replicas

    取两者中更紧的余量作为整体容量余量。
    """
    if gpu_pool is None or profile_result is None:
        return 0.0

    profile = profile_result.profile
    replicas = max(plan.replicas, 1)

    decode_capacity = profile.maximum_decode_tokens_per_second * replicas
    prefill_capacity = profile.maximum_prefill_tokens_per_second * replicas
    # 吞吐字段在 RuntimeProfile 上有 gt=0 校验，二者恒为正

    decode_demand = workload.peak_rps * workload.output_tokens_p50
    prefill_demand = workload.peak_rps * workload.input_tokens_p90

    decode_headroom = (decode_capacity - decode_demand) / decode_capacity
    prefill_headroom = (prefill_capacity - prefill_demand) / prefill_capacity
    return float(min(decode_headroom, prefill_headroom))


def score_and_rank(
    candidates: list[DeploymentPlan],
    workload: WorkloadSummary,
    slo: SloConfig,
    profile_lookup: ProfileLookup,
    cluster: ClusterSpec,
    diagnostics: CandidateDiagnostics | None = None,
) -> list[DeploymentPlan]:
    """对候选方案评分并排序.

    评分维度:
    1. SLO 满足度（硬约束，不满足则淘汰）
    2. 成本效率
    3. 吞吐余量
    4. 置信度

    排序: 综合分降序 → 显存余量降序（同分时更安全者优先）
    → secondary objective 打破残余平局。实际行为等价的候选会被去重。

    ``diagnostics`` 记录各类硬约束淘汰数，供「无可行方案」时给出瓶颈分布。
    """
    scored: list[DeploymentPlan] = []
    constraints = slo.constraints

    for plan in candidates:
        gpu_pool, profile_result = _resolve_profile(plan, profile_lookup, cluster)

        # 估算延迟
        est_ttft, est_itl, confidence = _estimate_latency(
            plan, workload, gpu_pool, profile_result
        )

        # 延迟超 SLO 时先试「加副本」（池/额度还有余量的话），而不是直接淘汰：
        # 副本数是按容量余量目标反推的，延迟只是事后过滤，见 _fit_replicas_to_latency。
        upscaled_from: int | None = None
        if not _within_limit(
            est_ttft, constraints.p95_ttft_ms
        ) or not _within_limit(est_itl, constraints.p95_itl_ms):
            base_replicas = plan.replicas
            fitted = _fit_replicas_to_latency(
                plan, workload, gpu_pool, profile_result, constraints
            )
            if fitted is not None:
                plan, est_ttft, est_itl, confidence = fitted
                upscaled_from = base_replicas

        plan.estimated_p95_ttft_ms = est_ttft
        plan.estimated_p95_itl_ms = est_itl
        plan.confidence = confidence

        # 硬约束: SLO（无论置信度高低都必须满足，低置信度只降分不免检）
        if not _within_limit(est_ttft, constraints.p95_ttft_ms):
            if diagnostics is not None:
                diagnostics.rejected_ttft += 1
            logger.debug(
                "方案淘汰(TTFT超SLO): pool=%s tp=%d ttft=%.0f>%.0f",
                plan.gpu_pool,
                plan.tensor_parallel,
                est_ttft,
                constraints.p95_ttft_ms,
            )
            continue
        if not _within_limit(est_itl, constraints.p95_itl_ms):
            if diagnostics is not None:
                diagnostics.rejected_itl += 1
            logger.debug(
                "方案淘汰(ITL超SLO): pool=%s tp=%d itl=%.0f>%.0f",
                plan.gpu_pool,
                plan.tensor_parallel,
                est_itl,
                constraints.p95_itl_ms,
            )
            continue

        # 成本
        hourly_cost = _compute_cost(plan, cluster)
        plan.estimated_hourly_cost = hourly_cost

        # 容量余量
        headroom = _compute_capacity_headroom(
            plan, workload, gpu_pool, profile_result
        )
        plan.estimated_capacity_headroom = headroom

        # 显存余量（越高越安全，用于同分/近分排序打破平局）
        gpu_memory_gb = gpu_pool.memory_gb if gpu_pool is not None else 0.0
        if gpu_memory_gb > 0:
            plan.estimated_memory_headroom = max(
                0.0,
                (gpu_memory_gb - plan.estimated_peak_memory_per_gpu_gb) / gpu_memory_gb,
            )
        else:
            plan.estimated_memory_headroom = 0.0

        # 容量余量硬约束
        if not _at_least(headroom, constraints.minimum_capacity_headroom):
            if diagnostics is not None:
                diagnostics.rejected_capacity += 1
            logger.debug(
                "方案淘汰(容量余量不足): pool=%s tp=%d headroom=%.2f<%.2f",
                plan.gpu_pool,
                plan.tensor_parallel,
                headroom,
                constraints.minimum_capacity_headroom,
            )
            continue

        # 综合评分（越高越好）
        # 归一化成本: 1 / (1 + cost)
        cost_score = 1.0 / (1.0 + hourly_cost / 100.0)
        # 余量分
        headroom_score = min(headroom, 1.0)
        # 延迟裕度
        ttft_margin = max(0, 1.0 - est_ttft / constraints.p95_ttft_ms)
        itl_margin = max(0, 1.0 - est_itl / constraints.p95_itl_ms)
        latency_score = (ttft_margin + itl_margin) / 2.0

        # 权重仅由 primary objective 决定；secondary 不参与权重，仅用于同分排序
        w_cost, w_head, w_lat, w_conf = _weights_for(slo)

        if workload.is_latency_sensitive:
            # 延迟敏感负载：从成本权重里让渡 0.05 给延迟
            shift = min(0.05, w_cost)
            w_cost -= shift
            w_lat += shift

        score = (
            cost_score * w_cost
            + headroom_score * w_head
            + latency_score * w_lat
            + confidence * w_conf
        )

        plan.score = score

        # 生成 rationale
        plan.rationale = _generate_rationale(plan, workload, cluster)
        if upscaled_from is not None:
            # 副本数是延迟 SLO 顶上去的，产物里必须写明，否则读者会以为它是按
            # 容量/并发推导出来的，换池或调 SLO 后无法解释副本数为何变。
            plan.rationale["replicas"] = (
                f"副本数从按容量余量推导的 {upscaled_from} 个提到 {plan.replicas} 个，"
                f"以把 P95 TTFT 压到 {format_number(est_ttft)}ms、"
                f"ITL 压到 {format_number(est_itl)}ms"
                f"（SLO 上限 {format_number(constraints.p95_ttft_ms)}ms / "
                f"{format_number(constraints.p95_itl_ms)}ms）"
            )

        scored.append(plan)

    # 排序: 综合分降序 → 显存余量降序（同分时更安全者优先）
    # → secondary objective 打破残余平局。
    minimize_cost_secondary = slo.objective.secondary == "minimize_hourly_cost"

    def _sort_key(p: DeploymentPlan) -> tuple[float, float, float]:
        if minimize_cost_secondary:
            secondary = -p.estimated_hourly_cost
        else:  # maximize_goodput：余量更大者优先
            secondary = p.estimated_capacity_headroom
        return (p.score, p.estimated_memory_headroom, secondary)

    scored.sort(key=_sort_key, reverse=True)

    # 去重：仅 kv_cache_dtype 不同但实际行为等价的候选（如 fp8 权重下 auto≡fp8）
    passed = len(scored)
    scored = _dedup_equivalent(scored)

    # 补充「为什么没有选择更大的 TP」：需在所有候选（含更大 TP）间比较，
    # 排序前无法得知推荐方案，故在排序后回填到推荐方案的 tp 理由。
    if scored:
        larger_tp_note = _explain_larger_tp(scored[0], scored)
        if larger_tp_note:
            scored[0].rationale["tp"] = (
                scored[0].rationale["tp"] + "；" + larger_tp_note
            )

    logger.info(
        "评分完成: %d/%d 候选通过硬约束（去重后 %d 个），最高分 %.4f",
        passed,
        len(candidates),
        len(scored),
        scored[0].score if scored else 0.0,
    )
    return scored


def _effective_kv_dtype(plan: DeploymentPlan) -> str:
    """将 auto 解析为实际生效的 KV dtype（auto 跟随模型权重精度）."""
    return plan.precision if plan.kv_cache_dtype == "auto" else plan.kv_cache_dtype


def _explain_larger_tp(
    recommended: DeploymentPlan, scored: list[DeploymentPlan]
) -> str:
    """解释为何未选择更大 TP（任务书/文档要求的可解释性项）.

    仅比较同一 GPU 池、同 backend/precision 的更大 TP 方案；若不存在更大 TP
    候选，返回空串（无需解释）。当推荐 TP 已是该组合下最大时同样返回空串。

    优先取副本数相同的对照：此时总卡数（副本数 × TP × PP）的差异只来自 TP，
    成本倍数与延迟改善才真的可以归因给「更大的 TP」。若只有副本数不同的更大 TP
    方案，成本与延迟差里混着副本数的影响，必须写明——旧实现不加区分地写
    「其成本约为推荐的 0.6 倍…性价比不足」，而实测该对比是 TP=2/7 副本（21.0/h）
    对 TP=4/2 副本（12.0/h）：成本差全部来自副本数，更便宜的方案被扣上
    「性价比不足」的结论，读者无法据此判断 TP 本身是否值得更大。
    """
    alternatives = [
        p
        for p in scored
        if p is not recommended
        and p.gpu_pool == recommended.gpu_pool
        and p.backend == recommended.backend
        and p.precision == recommended.precision
        and p.tensor_parallel > recommended.tensor_parallel
    ]
    if not alternatives:
        return ""

    same_replicas = [p for p in alternatives if p.replicas == recommended.replicas]
    best = same_replicas[0] if same_replicas else alternatives[0]
    # 先取整再定方向：差 0.4ms 时旧实现写「仅改善约 0ms」（改善量被抹成 0），
    # 差 −13.5ms 时写「未见改善」——后者让读者以为两者持平，实际是更大 TP 的
    # P95 TTFT 反而更差。方向必须与产物里的两个估算值一致。
    ttft_delta_ms = round(
        recommended.estimated_p95_ttft_ms - best.estimated_p95_ttft_ms
    )
    if ttft_delta_ms > 0:
        latency_note = f"P95 TTFT 仅改善约 {ttft_delta_ms}ms"
    elif ttft_delta_ms == 0:
        latency_note = "P95 TTFT 未见改善"
    else:
        latency_note = (
            f"P95 TTFT 反而变差约 {-ttft_delta_ms}ms"
            f"（{format_number(recommended.estimated_p95_ttft_ms)}ms → "
            f"{format_number(best.estimated_p95_ttft_ms)}ms）"
        )

    if same_replicas:
        cost_note = ""
        # 默认结论必须与实际比较依据一致：无成本依据（免费池）或更大 TP 并不更贵
        # 时，输的是综合得分，不是性价比。
        verdict = "综合得分更低"
        # 成本为 0（如免费池）时比值无意义，退化为只说明延迟未获益
        if recommended.estimated_hourly_cost > 0:
            ratio = best.estimated_hourly_cost / recommended.estimated_hourly_cost
            # 差 4% 时 ``:.1f`` 会写成「1.0 倍，性价比不足」；成本与推荐相同时的
            # 浮点噪声也不得触发性价比结论。越线展示必须与实际倍数一致。
            costlier = ratio > 1.0 and not math.isclose(
                ratio, 1.0, rel_tol=1e-12, abs_tol=1e-15
            )
            ratio_text = f"{ratio:.1f}"
            if costlier and float(ratio_text) <= 1.0:
                ratio_text = format_number(ratio, reference=1.0)
            cost_note = f"其成本约为推荐的 {ratio_text} 倍，"
            if costlier:
                verdict = "性价比不足"
        return (
            f"未选择更大 TP（如 TP={best.tensor_parallel}）：{cost_note}"
            f"{latency_note}，{verdict}"
        )

    return (
        f"未选择更大 TP（如 TP={best.tensor_parallel}，{best.replicas} 副本 vs 推荐 "
        f"{recommended.replicas} 副本）：每小时成本 "
        f"{best.estimated_hourly_cost:.1f} vs {recommended.estimated_hourly_cost:.1f}，"
        f"差异含副本数影响、不代表 TP 自身代价；{latency_note}，容量余量 "
        f"{format_percent(best.estimated_capacity_headroom)} vs "
        f"{format_percent(recommended.estimated_capacity_headroom)}，综合得分更低"
    )


def _config_key(plan: DeploymentPlan) -> tuple:
    """行为等价判定键：决定实际部署资源/性能的字段组合."""
    return (
        plan.gpu_pool,
        plan.backend,
        plan.precision,
        _effective_kv_dtype(plan),
        plan.replicas,
        plan.tensor_parallel,
        plan.pipeline_parallel,
        plan.max_num_seqs,
        plan.enable_prefix_cache,
        plan.enable_chunked_prefill,
    )


def _dedup_equivalent(plans: list[DeploymentPlan]) -> list[DeploymentPlan]:
    """去除实际行为等价的重复候选，保留排名最高者（列表已按分数降序）."""
    seen: set[tuple] = set()
    unique: list[DeploymentPlan] = []
    for plan in plans:
        key = _config_key(plan)
        if key in seen:
            continue
        seen.add(key)
        unique.append(plan)
    return unique


def _max_num_seqs_reason(plan: DeploymentPlan, workload: WorkloadSummary, gpu_pool):
    """未触发显存收敛时，说明「并发 × 1.5 / 下限 / 档位上限」里哪一条真正生效.

    旧文案固定写「按预估并发 X × 1.5 的批量余量取 N（并受 Y GB 单卡显存档位上限
    约束）」，但低并发下 X × 1.5 只有个位数，N 实际来自 ``MIN_MAX_NUM_SEQS`` 下限；
    80GB 档位上限 256 也远未触及。两个约束都没生效却都被写进理由，运维据此无法
    判断批量是被流量、下限还是显存决定的（同一 workload 换池后批量为何突变）。

    文案只点名**生效的那条约束**，不复述乘法等式：``int(并发 × 1.5)`` 是向下取整，
    并发本身又是浮点估算值，写死「X × 1.5 = N」在 4.7 × 1.5 = 6 这类边界上会与
    读者心算的 7.05 对不上。
    """
    concurrency = workload.estimated_concurrency
    if gpu_pool is None:
        return f"按「并发 × 1.5」的批量余量取 {plan.max_num_seqs}"
    tier_cap = _max_num_seqs_tier_cap(gpu_pool.memory_gb)
    if int(concurrency * 1.5) < MIN_MAX_NUM_SEQS:
        return (
            f"预估并发过低（{concurrency:.1f}），「并发 × 1.5」推导的批量不足下限 "
            f"{MIN_MAX_NUM_SEQS}（更小的并发上限会拖低单副本吞吐，不如换 TP/PP 或加卡），"
            f"故取下限 {plan.max_num_seqs}"
        )
    if int(concurrency * 1.5) > tier_cap:
        return (
            f"「并发 × 1.5」推导的批量超过 {gpu_pool.memory_gb:.0f}GB 单卡显存档位上限 "
            f"{tier_cap}，取档位上限 {plan.max_num_seqs}"
        )
    return (
        f"预估并发 {concurrency:.1f}，按「并发 × 1.5」的批量余量取 {plan.max_num_seqs}，"
        f"未触及 {gpu_pool.memory_gb:.0f}GB 单卡显存档位上限 {tier_cap}"
    )


def _generate_rationale(
    plan: DeploymentPlan, workload: WorkloadSummary, cluster: ClusterSpec
) -> dict[str, str]:
    """为方案生成决策理由."""
    rationale = {}

    gpu_pool = next((p for p in cluster.gpu_pools if p.id == plan.gpu_pool), None)

    # TP 选择
    if plan.tensor_parallel == 1:
        # TP=1 根本不做切分，旧文案「切分到 1 张 GPU，减少单卡显存压力」自相矛盾：
        # 单卡显存压力恰恰没被任何切分缓解（权重按整模型落在单卡上）。
        rationale["tp"] = (
            "TP=1，模型权重与 KV cache 在单卡显存内可容纳，"
            "无需跨卡切分（省去 TP 通信开销）"
        )
    else:
        rationale["tp"] = (
            f"TP={plan.tensor_parallel}，将模型切分到 {plan.tensor_parallel} 张 GPU，"
            f"减少单卡显存压力"
        )
        if plan.tensor_parallel > 2 and gpu_pool and gpu_pool.topology == "nvlink":
            rationale["tp"] += "；NVLink 互联支持大 TP 的高效通信"

    # max_num_seqs 选择：显存受限时会从「并发 × 1.5」的原定值收敛。
    # 收敛只发生在候选生成期的 INFO 日志里，产物（yaml/json/report）若不写明，
    # 运维只能看到一个远小于并发推导值的批量，无法判断它是「按流量推导」还是
    # 「被显存压下来」，也就无从解释同一 workload 换池后批量为何突变。
    decided_max_num_seqs = (
        _decide_max_num_seqs(workload, gpu_pool.memory_gb) if gpu_pool else None
    )
    if decided_max_num_seqs is not None and plan.max_num_seqs < decided_max_num_seqs:
        rationale["max_num_seqs"] = (
            f"受显存约束从原定的 {decided_max_num_seqs} 收敛到 {plan.max_num_seqs}"
            f"（TP={plan.tensor_parallel} PP={plan.pipeline_parallel} "
            f"KV dtype={_effective_kv_dtype(plan)}），避免单卡显存超限"
        )
    else:
        rationale["max_num_seqs"] = _max_num_seqs_reason(plan, workload, gpu_pool)

    # PP 选择
    if plan.pipeline_parallel > 1:
        # profile 没有 pp 维度，PP>1 的延迟/吞吐仍来自 TP 画像，bubble 未建模：
        # 理由里若只写「进一步降低单卡显存」，读者会以为估算也覆盖了流水线行为。
        rationale["pp"] = (
            f"PP={plan.pipeline_parallel}，模型层数多({plan.pipeline_parallel}路流水)，"
            f"进一步降低单卡显存；profile 无 PP 维度，延迟/吞吐按 TP="
            f"{plan.tensor_parallel} 画像估算，流水线 bubble 未建模"
        )
    else:
        rationale["pp"] = "PP=1，模型规模在 TP 切分后单卡可容纳，无需流水线"

    # Precision
    rationale["precision"] = _precision_rationale(plan.precision)

    # Prefix cache
    if plan.enable_prefix_cache:
        rationale["prefix_cache"] = (
            f"启用 Prefix Cache，流量 prefix 覆盖率 {format_percent(_prefix_coverage(workload))}、"
            f"复用率 {format_percent(workload.prefix_reuse_rate)}，可显著减少重复 prefill 计算"
        )
    else:
        rationale["prefix_cache"] = (
            "关闭 Prefix Cache，"
            + _disabled_prefix_cache_reason(workload)
            + "，收益有限且增加显存开销"
        )

    return rationale


def _prefix_coverage(workload: WorkloadSummary) -> float:
    """携带 prefix 的请求占比."""
    return workload.requests_with_prefix / max(workload.total_requests, 1)


def _precision_rationale(precision: str) -> str:
    """按实际精度给出理由，避免把 int8/int4/fp16 一律误述为「BF16 全精度」."""
    if precision == "fp8":
        return "使用 FP8 量化，显存减半且质量损失极小(~0.5%)"
    if precision == "bf16":
        return "使用 BF16 全精度，保证最高推理质量"
    if precision == "fp16":
        return "使用 FP16 精度，与 BF16 显存占用相同，数值范围略小"
    return f"使用 {precision.upper()} 量化，显存进一步压缩，需关注质量保持率"


def _disabled_prefix_cache_reason(workload: WorkloadSummary) -> str:
    """说明关闭 Prefix Cache 的实际瓶颈.

    优先归因到 workload 侧未达标的指标（覆盖率/复用率）；若 workload 两项均
    达标却仍关闭，说明是后端能力不足（未声明支持 prefix_cache），此时不能
    再输出「复用率仅 X%」这类与实际数值矛盾的说明。
    """
    coverage = _prefix_coverage(workload)
    low_coverage = not exceeds_prefix_cache_threshold(
        coverage, PREFIX_CACHE_MIN_COVERAGE
    )
    low_reuse = not exceeds_prefix_cache_threshold(
        workload.prefix_reuse_rate, PREFIX_CACHE_MIN_REUSE
    )
    if not low_coverage and not low_reuse:
        return "当前后端未声明支持 Prefix Cache"
    if low_coverage and low_reuse:
        return (
            f"流量 prefix 覆盖率仅 {_format_prefix_metric(coverage, PREFIX_CACHE_MIN_COVERAGE)}"
            f"(需 >{format_percent(PREFIX_CACHE_MIN_COVERAGE)})、"
            f"复用率仅 {_format_prefix_metric(workload.prefix_reuse_rate, PREFIX_CACHE_MIN_REUSE)}"
            f"(需 >{format_percent(PREFIX_CACHE_MIN_REUSE)})"
        )
    if low_coverage:
        return (
            f"流量 prefix 覆盖率仅 {_format_prefix_metric(coverage, PREFIX_CACHE_MIN_COVERAGE)}"
            f"(需 >{format_percent(PREFIX_CACHE_MIN_COVERAGE)})"
        )
    return (
        f"流量 prefix 复用率仅 {_format_prefix_metric(workload.prefix_reuse_rate, PREFIX_CACHE_MIN_REUSE)}"
        f"(需 >{format_percent(PREFIX_CACHE_MIN_REUSE)})"
    )


def _format_prefix_metric(value: float, threshold: float) -> str:
    """取整到阈值附近时按阈值展示，避免「仅 30.000000000000004%(需 >30%)」."""
    if math.isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-15):
        value = threshold
    return format_percent(value, reference=threshold)
