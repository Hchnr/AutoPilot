"""决策引擎 - 基于 Telemetry 分析生成调整操作."""

import logging
import math
from collections.abc import Callable

from autopilot.estimator.memory import KV_DTYPE_BYTES
from autopilot.formatting import format_percent as _format_percent
from autopilot.models import DeploymentPlan, ReconcileAction
from autopilot.models.slo import (
    DEFAULT_P95_ITL_MS,
    DEFAULT_P95_TTFT_MS,
    SloConstraints,
)
from autopilot.models.telemetry import TelemetryRecord
from autopilot.planner.candidate_generator import (
    MIN_MAX_NUM_SEQS,
    combined_quality_retention,
    quality_retention_meets,
)
from autopilot.reconciler.safeguards import SafeguardEngine
from autopilot.reconciler.state import window_index

logger = logging.getLogger(__name__)

# fp8 KV 的每元素字节数；仅当现有 KV dtype 占用更多字节时切换才省显存
_FP8_KV_BYTES = KV_DTYPE_BYTES["fp8"]


# 连续窗口确认数
CONSECUTIVE_WINDOWS_SCALE_UP = 3
CONSECUTIVE_WINDOWS_SCALE_DOWN = 5

# OOM 的「仍然有效」窗口数：OOM 是瞬时事件，只按全程累计取和会让十几窗之前、
# 早已恢复的一次 OOM 永久触发高风险的换池（需重启）建议，且报告不会说明它发生在
# 什么时候。超过这个窗口数就不再据此改配置，但必须显式披露（见 oom_historical）。
RECENT_OOM_WINDOWS = 5

# 阈值
KV_CACHE_HIGH_THRESHOLD = 0.90
KV_CACHE_CRITICAL_THRESHOLD = 0.95
GPU_UTIL_LOW_THRESHOLD = 0.25
GPU_UTIL_HIGH_THRESHOLD = 0.90

# 错误率健康阈值：平均错误率超过此值即视为异常，即使延迟/SLO 指标正常。
# 仅用于「不把异常误报为健康」，不自动产生配置操作——高错误率多源于应用层/
# 上游故障，盲目改部署配置（扩容/降并发）可能加重故障，故交由人工排查。
ERROR_RATE_HEALTH_THRESHOLD = 0.05

# 观测速率超过规划峰值多少倍时判定「负载已超出本方案的适用范围」。方案里的容量、
# 延迟、副本数都是按规划 trace 的速率算的，2 倍以内仍属同一量级（可继续按延迟
# 信号做扩缩容），超过即说明 plan 的输入已经过期。
LOAD_BEYOND_PLAN_FACTOR = 2.0

# 预测式扩容触发线：TTFT 进入 SLO 预算 80%-100% 区间且队列持续增长时提前建议
# 扩容（置信度 0.65，低于任何反应式分支），把动作提前到违反之前。
PREDICTIVE_SCALE_UP_TRIGGER_RATIO = 0.8


def _above_ratio_threshold(value: float, threshold: float) -> bool:
    """比值是否**明确**高于阈值（阈值上的浮点误差视为等值）.

    多窗口均值经 ``sum(vals) / len(vals)`` 后可能比阈值高出一个浮点误差（例如
    各窗同为 90.00000000000001% 时均值落在阈值浮点容差带内），而报告只印整数
    百分比。若阈值比较用严格 ``>``，这类「看起来正好等于阈值」的输入会被判成
    越线：KV 在 90% 上误触发切 fp8、50% 上被误判减半 TP 会溢出。更麻烦的是
    求和精度随 Python 版本变化（3.12 起 ``sum`` 对浮点做补偿求和，3.11 为朴素
    累加），同一份 telemetry 在 CI 两个版本上可能给出不同操作。因此所有比值
    阈值比较都走这里，容差内视为等于阈值。
    """
    if math.isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-15):
        return False
    return value > threshold


def _below_ratio_threshold(value: float, threshold: float) -> bool:
    """比值是否**明确**低于阈值（阈值上的浮点误差视为等值）.

    与 ``_above_ratio_threshold`` 对称：低 GPU 利用率判据若用严格 ``<``，
    0.24999999999999997（报告打印 25%）这类落在阈值浮点误差带内的样本会被
    算成「低于 25%」，与报告显示的百分比自相矛盾，并可能误触发缩容。
    """
    if math.isclose(value, threshold, rel_tol=1e-12, abs_tol=1e-15):
        return False
    return value < threshold


def _exceeds_latency_slo(value: float, limit: float) -> bool:
    """观测延迟是否明确超过 SLO 上限（阈值上的浮点误差视为达标）.

    与规划器 ``scorer._within_limit`` 同一容差口径：上游 percentile/聚合导出的
    P95 可能带着浮点噪声（如 800.0000000000001），报告按两位小数打印仍是
    「800ms vs 800ms 上限」；严格 ``>`` 会把数学上恰等于预算的窗判成违反，
    连续 3 窗后触发扩容/降批。两条延迟信号必须共用同一判据。
    """
    if value <= limit:
        return False
    return not math.isclose(value, limit, rel_tol=1e-12, abs_tol=1e-9)


def _above_error_threshold(rate: float) -> bool:
    """错误率是否**明确**超过健康阈值（浮点误差内等值视为未超过）.

    ``error_rate_elevated``（均值口径）与 ``error_rate_rising``（最新窗口口径）
    必须共用同一判据：一处用 ``isclose`` 容忍均值求和误差、另一处用严格 ``<=``
    时，均值恰好落在阈值浮点误差带内的轮次（实测错误率 0.08/0.0/0.07，均值
    0.05000000000000001、最新窗口 7%）会被两边同时判为不成立——均值不算偏高、
    又不满足「均值未越线」，最新窗口的故障被静默成「在可接受范围内」。
    """
    return _above_ratio_threshold(rate, ERROR_RATE_HEALTH_THRESHOLD)


def _predictive_scale_up_allowed(
    plan: DeploymentPlan, constraints: SloConstraints | None
) -> bool:
    """预测式扩容的余卡检查：加 1 副本后总 GPU 是否仍在池容量/预算内.

    与反应式 ``_append_scale_up`` 不同，预测分支**不允许**退化到
    change_tp / change_gpu_pool（高风险重配置不应由低置信度的预测信号
    触发）；池里没有余卡时只做披露，不产出动作。
    """
    gpus_per_replica = max(plan.tensor_parallel * plan.pipeline_parallel, 1)
    next_total = (plan.replicas + 1) * gpus_per_replica
    if constraints is not None and constraints.maximum_gpu_count is not None:
        if next_total > constraints.maximum_gpu_count:
            return False
    if plan.gpu_pool_capacity is not None:
        if next_total > plan.gpu_pool_capacity:
            return False
    return True


def is_error_rate_elevated(analysis: dict) -> bool:
    """分析摘要中的平均错误率是否已高到不应声称「部署健康」.

    均值经浮点求和/除法后可能与阈值相差 ~1e-17（例如 3 个精确 0.05 的窗口
    平均出 0.05000000000000001），若直接用严格 > 比较，恰在阈值的错误率会被
    伪触发为「Elevated error rate (5.0%)」——报告里的百分比与阈值相同，自相
    矛盾。因此等值（在浮点误差内）视为未超过。
    """
    return _above_error_threshold(
        float(analysis.get("errors", {}).get("avg_error_rate", 0.0))
    )


def has_active_memory_pressure(analysis: dict) -> bool:
    """本周期是否仍有显存压力（近期 OOM、KV 高位受限或最近窗口越线）.

    只看近期 OOM：累计 ``total_oom`` 包含早已恢复的历史 OOM（决策侧已标记
    ``oom_historical`` 并明确「最近 5 个窗口无 OOM、本次不据此改配置」）。若这里
    仍用 ``total_oom > 0``，同一份报告会一边说近期无 OOM，一边在低利用率提示里
    写「本周期存在显存压力（OOM 或 KV 接近上限）」。报告与 CLI 必须共用这一判据，
    避免两处分叉。

    最近窗口刚越过 KV 高水位（``kv_high_rising``）同样属于显存压力：此时报告
    会提示「盯住后续窗口，必要时降低 max_num_seqs 或换更大显存的池」，若低利用
    提示仍建议「换更小更便宜的池」，同一屏又出现方向相反的换池建议。
    """
    recent_oom = bool(analysis.get("errors", {}).get("total_oom", 0)) and not (
        analysis.get("oom_historical")
    )
    kv_utilization = analysis.get("kv_cache_utilization") or {}
    kv_values = kv_utilization.get("values") or []
    kv_avg = float(kv_utilization.get("avg", 0))
    kv_latest = float(kv_values[-1]) if kv_values else 0.0
    kv_elevated = _above_ratio_threshold(
        kv_avg, KV_CACHE_HIGH_THRESHOLD
    ) or _above_ratio_threshold(kv_latest, KV_CACHE_HIGH_THRESHOLD)
    return bool(
        kv_elevated
        or analysis.get("kv_high_unactionable")
        or analysis.get("kv_dtype_quality_blocked")
        or analysis.get("kv_high_rising")
        or recent_oom
    )



def decide_actions(
    plan: DeploymentPlan,
    telemetry: list[TelemetryRecord],
    analysis: dict,
    constraints: SloConstraints | None = None,
    safeguard: SafeguardEngine | None = None,
) -> list[ReconcileAction]:
    """根据 Telemetry 分析结果决策操作.

    决策逻辑:
    1. 收集全部触发信号
    2. 按显式优先级排序（OOM > KV 临界 > SLO 违反 > KV 偏高 > GPU 低利用）
    3. 取优先级最高且通过守卫的操作

    每次周期只输出一个操作。

    Args:
        constraints: SLO 约束，用于推导 TTFT/ITL 阈值；缺省时使用内置保守默认值。
        safeguard: 防震荡守卫；缺省时新建（无跨周期状态）。

    存在风险信号但无自动可执行手段时（KV dtype 已是最低占用、副本数已为 1），
    会在 ``analysis`` 中写入 ``kv_high_unactionable`` / ``low_util_unactionable``
    标记，供输出层如实提示而非误报部署健康。
    """
    if not telemetry or analysis.get("status") == "no_data":
        return []

    # 同一窗口的重复行先去重：连续窗口确认按窗口计数，重复行不能凑数。
    telemetry, _ = dedupe_same_window(telemetry)

    if safeguard is None:
        safeguard = SafeguardEngine()

    ttft_slo = constraints.p95_ttft_ms if constraints else DEFAULT_P95_TTFT_MS
    itl_slo = constraints.p95_itl_ms if constraints else DEFAULT_P95_ITL_MS

    # --- 计算各信号 ---
    # 「连续窗口」必须是时间上相邻的窗口：telemetry 中间若缺了若干窗口（采集
    # 中断/导出漏行），把首尾相邻的记录当成连续窗口会高估证据时长（例如隔了
    # 3 小时的 2 条记录 + 1 条记录被算成「持续违反 15 分钟」）。
    windows = [window_index(r.timestamp) for r in telemetry]
    ttft_violations = _trailing_streak(
        windows,
        [r.p95_ttft_ms for r in telemetry],
        lambda v: _exceeds_latency_slo(v, ttft_slo),
    )
    itl_violations = _trailing_streak(
        windows,
        [r.p95_itl_ms for r in telemetry],
        lambda v: _exceeds_latency_slo(v, itl_slo),
    )
    kv_utils = [r.kv_cache_utilization for r in telemetry]
    avg_kv = sum(kv_utils) / len(kv_utils)
    # 临界判据看「最近一个窗口」而不是全程均值：KV 从 55% 一路爬到 98% 时均值只有
    # 62%，均值口径恰好把最该处置的当下状态平均掉——不产生任何动作，而报告的
    # max 同屏印着 98%，读者只会认为系统漏判了一个即将 OOM 的窗口。预防性的
    # 「持续偏高 → 换 fp8」仍用均值，因为那条要看的是长期占用而非此刻。
    gpu_utils = [r.gpu_utilization for r in telemetry]
    consecutive_low = _trailing_streak(
        windows, gpu_utils, lambda v: _below_ratio_threshold(v, GPU_UTIL_LOW_THRESHOLD)
    )
    total_oom = sum(r.oom_count for r in telemetry)
    # OOM 是瞬时事件：只有最近窗口内的 OOM 才值得现在改配置。全程累计会让十几窗
    # 之前、之后一直平稳的一次 OOM 永久触发换池建议（risk=high，需重启），而报告
    # 只写「OOM events: 2」不写发生在第几窗，读者无法判断该不该执行。
    # 「最近 N 个窗口」按窗口序号算，不能按「最后 N 行记录」算：telemetry 允许缺窗
    # （采集中断 / 导出漏行），按行数会把缺窗的间隔抹掉——实测一次 OOM 之后缺了
    # 46 个窗口、紧跟 2 个干净窗口，仍被判成「2 events in the last 5 windows」，
    # 触发一次要重启的换池；反向（OOM 之前缺窗）又会把间隔算进「最近窗口」。
    current_window = windows[-1]
    recent_oom = [
        (record.oom_count, window)
        for record, window in zip(telemetry, windows, strict=True)
        if record.oom_count > 0 and current_window - window < RECENT_OOM_WINDOWS
    ]
    oom_recent = sum(count for count, _ in recent_oom)
    # 数据实际覆盖的窗口数可能小于 RECENT_OOM_WINDOWS（采集刚上线 / 中间缺窗），
    # 此时不能说「最近 5 个窗口」，只能声明真正连续观测到的那几个：缺口之前的记录
    # 不属于「最近窗口」。
    covered_windows = min(RECENT_OOM_WINDOWS, _trailing_window_span(windows))
    # 但「最近 N 窗内有 OOM」的 N 必须覆盖到实际计入的 OOM 所在窗口：例如
    # 窗口 16 有一次 OOM、窗口 20 干净且中间缺窗时，连续观测尾部只有 1 窗，
    # 沿用它会写「1 event in the last 1 window」，而最后 1 窗其实是干净的。
    # 按计入的 OOM 最早窗口拉长到 current - earliest + 1（封顶 5）。
    if recent_oom:
        earliest_recent_oom_window = min(window for _, window in recent_oom)
        covered_windows = min(
            RECENT_OOM_WINDOWS,
            max(covered_windows, current_window - earliest_recent_oom_window + 1),
        )
    oom_recent_phrase = (
        f"{oom_recent} event{'s' if oom_recent != 1 else ''} in the last "
        f"{covered_windows} window{'s' if covered_windows != 1 else ''}"
    )
    if total_oom > 0 and oom_recent == 0:
        windows_since_last_oom = analysis.get("errors", {}).get(
            "windows_since_last_oom"
        )
        analysis["oom_historical"] = {
            "total_events": total_oom,
            "windows_since_last_oom": windows_since_last_oom,
            # 「最近 N 窗没有 OOM」只能声明真正被观测覆盖的窗口数：与上方
            # oom_recent_phrase 同一口径。缺窗时 gap 里的窗口未知，不能拿距上次
            # OOM 的窗口数充当「已核查的窗口数」——实测 14:00/14:05/14:10(OOM=2)/
            # 18:00/18:05 会写成「最近 5 个窗口没有 OOM」，而缺窗后只观测到 2 窗。
            "recent_window_count": covered_windows,
        }
    # 队列深度趋势：持续增长佐证拥塞，用于提升扩容置信度
    queue_trend = analysis.get("queue_depth", {}).get("trend", "stable")

    # 观测流量 vs 规划假设：plan 的容量/延迟/副本数是按 traffic.jsonl 的速率算的。
    # 若 telemetry 的请求速率已远超规划峰值，本次 SLO 违反说明的是「plan 的输入
    # 过期」，而不是「这套配置只差几个副本」——按后者处理会得出一个基于错误前提
    # 的扩容结论，所以必须显式暴露。
    planned_peak_rps = plan.planned_peak_rps
    observed_peak_rps = max((r.request_rate for r in telemetry), default=0.0)
    if planned_peak_rps and _above_ratio_threshold(
        observed_peak_rps, LOAD_BEYOND_PLAN_FACTOR * planned_peak_rps
    ):
        analysis["load_beyond_plan"] = {
            "observed_peak_rps": observed_peak_rps,
            "planned_peak_rps": planned_peak_rps,
            "planned_avg_rps": plan.planned_avg_rps,
            "ratio": observed_peak_rps / planned_peak_rps,
        }

    # 错误率与 KV 一样存在「均值把当下平均掉」的问题：健康判据看全程均值是对的
    # （一次抖动不该长期挂着警报），但最新窗口已 60% 请求失败时，19 个干净窗口
    # 会把均值压到 3%——产物只印「error rate: 0.0300」并给出「当前部署在可接受
    # 范围内」，此刻正在发生的故障被历史数据平均成了健康。这里只补披露，不据此
    # 产生配置动作（高错误率多来自应用层/上游，盲目改部署会加重故障）。
    error_rates = [r.error_rate for r in telemetry]
    avg_error_rate = sum(error_rates) / len(error_rates)
    if (
        _above_error_threshold(error_rates[-1])
        and not _above_error_threshold(avg_error_rate)
    ):
        analysis["error_rate_rising"] = {
            "latest_error_rate": error_rates[-1],
            "avg_error_rate": avg_error_rate,
            "threshold": ERROR_RATE_HEALTH_THRESHOLD,
            "windows": len(error_rates),
            "windows_above": _trailing_streak(
                windows, error_rates, _above_error_threshold
            ),
        }

    # --- 按优先级生成候选操作（文档约定的优先级顺序）---
    candidates: list[ReconcileAction] = []
    origins: list[str] = []
    # 低负载缩容候选与其容量投影披露：只有这条候选真正被选中时，报告才能写
    # 「上面的缩容会突破余量下限」；若更高优先级扩容被选中，同轮仍可能生成缩容
    # 候选，此时把它写进报告会出现「建议扩容 2→3，同屏又说缩容 2→1 很危险」。
    scale_down_candidate: ReconcileAction | None = None
    scale_down_shortfall: dict | None = None

    def _tag(origin: str) -> None:
        """把自上次标记以来新追加的候选归到 origin 名下."""
        origins.extend([origin] * (len(candidates) - len(origins)))

    logger.debug(
        "信号: oom=%d kv=%.2f ttft_viol=%d itl_viol=%d gpu_low=%d",
        total_oom,
        avg_kv,
        ttft_violations,
        itl_violations,
        consecutive_low,
    )

    # 1. OOM（安全关键，最高优先级）——但只认最近窗口内的 OOM：全程累计会让
    #    17 个窗口之前、之后一直平稳的一次 OOM 一直触发换池（需重启）。
    if oom_recent > 0:
        # 下限必须与规划器一致（MIN_MAX_NUM_SEQS）：规划器永远不会产出更小的
        # max_num_seqs，若这里降到 9，下一轮 plan 又会回到 ≥16，OOM→9→16→OOM
        # 来回震荡；已经在下限时同样应升级为降 KV 精度/换池，而不是继续压并发。
        reduced = max(int(plan.max_num_seqs * 0.6), MIN_MAX_NUM_SEQS)
        # 仅当确实能降低 max_num_seqs 时才产出操作；否则会产出无效甚至
        # 提高并发的操作，反而加剧 OOM
        if reduced < plan.max_num_seqs:
            candidates.append(
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value=plan.max_num_seqs,
                    to_value=reduced,
                    reason=(
                        f"OOM detected ({oom_recent_phrase}), "
                        "aggressively reducing max_num_seqs"
                    ),
                    confidence=0.95,
                )
            )
        else:
            # 并发已在下限：不能降并发，也无法静默地什么都不做——否则报告会把
            # 「正在发生 OOM」误报为「部署健康」。依次尝试更廉价的显存缓解手段，
            # 仍不可行时升级为高风险换池建议（人工确认）。
            candidates.append(
                _memory_relief_action(
                    plan,
                    reason=f"OOM detected ({oom_recent_phrase})",
                    constraints=constraints,
                )
            )

    _tag("oom")

    # 2. KV Cache 临界（预防 OOM）
    current_kv = kv_utils[-1]
    critical_reason = (
        "KV cache utilization critical ("
        f"{_format_percent(current_kv, reference=KV_CACHE_CRITICAL_THRESHOLD)} "
        "in the latest window)"
    )
    if _above_ratio_threshold(current_kv, KV_CACHE_CRITICAL_THRESHOLD):
        reduced = max(int(plan.max_num_seqs * 0.75), MIN_MAX_NUM_SEQS)
        # 仅当确实能降低 max_num_seqs 时才产出操作，避免空操作独占冷却窗口；
        # 无法降并发时同上，退化为显存缓解/换池建议。
        if reduced < plan.max_num_seqs:
            candidates.append(
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value=plan.max_num_seqs,
                    to_value=reduced,
                    reason=f"{critical_reason}, reducing max_num_seqs to prevent OOM",
                    confidence=0.90,
                )
            )
        else:
            candidates.append(
                _memory_relief_action(plan, reason=critical_reason, constraints=constraints)
            )

    _tag("kv_critical")

    # 3. SLO 违反（用户可感知影响）
    if ttft_violations >= CONSECUTIVE_WINDOWS_SCALE_UP:
        # 队列持续增长说明积压由到达率上升造成，扩容比降并发更能真正缓解
        queue_growing = queue_trend == "increasing"
        if _can_adjust_batch(plan) and not queue_growing:
            candidates.append(
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value=plan.max_num_seqs,
                    to_value=max(plan.max_num_seqs - 32, MIN_MAX_NUM_SEQS),
                    reason=(
                        f"TTFT SLO violated for {ttft_violations} consecutive windows, "
                        "reducing concurrency to lower queuing delay"
                    ),
                    confidence=0.85,
                )
            )
        else:
            _append_scale_up(
                candidates,
                plan,
                constraints,
                reason=(
                    f"TTFT SLO violated for {ttft_violations} consecutive windows"
                    + (
                        " with growing queue depth, scaling up to handle load"
                        if queue_growing
                        else ", scaling up to handle load"
                    )
                ),
                confidence=0.87,
                kv_utilization=avg_kv,
            )
        _tag("ttft")
    elif itl_violations >= CONSECUTIVE_WINDOWS_SCALE_UP:
        # GPU 接近饱和 → 算力瓶颈，扩容；否则是单副本批处理过大拖慢 per-token
        # 延迟，降低 max_num_seqs 更直接（与文档触发矩阵一致）。
        # 判据只看**违反 ITL 的那几个窗口**：用全程 max 会把很久以前的一次尖峰
        # （扩容前的预热突发、历史压测）永久算作「此刻算力饱和」，于是「降批次」
        # 分支再也走不到，只能用加副本去治本来由批内排队造成的 per-token 延迟
        # ——实测：8 个窗口里仅第 5 个窗口 GPU 95%、其余与最后 3 个违反窗口都是
        # 45%，全程 max 口径给出 scale_replicas（副本 1→2，成本翻倍），
        # 按违反窗口判定则应降 max_num_seqs。
        gpu_saturated = _above_ratio_threshold(
            max(gpu_utils[-itl_violations:]), GPU_UTIL_HIGH_THRESHOLD
        )
        if not gpu_saturated and _can_adjust_batch(plan):
            candidates.append(
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value=plan.max_num_seqs,
                    to_value=max(plan.max_num_seqs - 32, MIN_MAX_NUM_SEQS),
                    reason=(
                        f"ITL SLO violated for {itl_violations} consecutive windows "
                        "at moderate GPU utilization, reducing batch to lower per-token latency"
                    ),
                    confidence=0.80,
                )
            )
        else:
            _append_scale_up(
                candidates,
                plan,
                constraints,
                reason=f"ITL SLO violated for {itl_violations} consecutive windows",
                confidence=0.82,
                kv_utilization=avg_kv,
            )
        _tag("itl")

    # 3 与 4 之间不再需要额外的兜底标记：TTFT/ITL 两个分支各自 _tag，未触发时也没有
    # 候选需要归位。

    # 4. KV Cache 偏高（优化，切换 FP8）
    # 仅当现有 KV dtype 每元素占用比 fp8 更多时才切换：
    # - auto 跟随权重精度，fp8 权重下 auto≡fp8（空操作）
    # - int8 与 fp8 同为 1 字节（空操作）
    # - int4 仅 0.5 字节，切到 fp8 会翻倍占用（有害）
    current_kv_bytes = KV_DTYPE_BYTES.get(_effective_kv_dtype(plan), 2.0)
    if _above_ratio_threshold(avg_kv, KV_CACHE_HIGH_THRESHOLD):
        if current_kv_bytes > _FP8_KV_BYTES:
            # 质量约束一致性：plan 侧候选生成会按 minimum_quality_retention 过滤
            # fp8 KV 候选（权重精度 × 生效 KV dtype 的合并保持率），用户声明
            # 0.999 时 planner 永远不会推荐 fp8 方案；若 reconcile 在 KV 偏高时
            # 无视同一约束把 dtype 切到 fp8，就等于替用户接受了一个他已显式拒绝
            # 的质量损失（fp8 权重/int8 权重下权重损失同样计入，不能只看 KV 系数）。
            # 此处复用 planner 的合并保持率判定，被约束拦下时显式披露而非静默跳过。
            fp8_retention = combined_quality_retention(plan.precision, "fp8")
            min_quality = (
                constraints.minimum_quality_retention
                if constraints is not None
                else None
            )
            if min_quality is not None and not quality_retention_meets(
                plan.precision, "fp8", min_quality
            ):
                analysis["kv_dtype_quality_blocked"] = {
                    "minimum_quality_retention": min_quality,
                    "fp8_quality_retention": fp8_retention,
                }
            else:
                candidates.append(
                    ReconcileAction(
                        action="change_kv_cache_dtype",
                        field="kv_cache_dtype",
                        from_value=plan.kv_cache_dtype,
                        to_value="fp8",
                        reason=f"KV cache utilization high ({_format_percent(avg_kv, reference=KV_CACHE_HIGH_THRESHOLD)}), switching to fp8 KV cache to save memory",
                        confidence=0.75,
                    )
                )
        else:
            # 生效 KV dtype 已是最低占用（见上方判定），本轮无法再切 dtype。
            # 「无自动缓解手段」的结论要等候选列表成型后再下（见下方统一置位），
            # 因为降批量/扩容/换池同样是缓解手段。
            pass

    _tag("kv_high")

    # 5. GPU 低利用率（成本节省，最保守）
    if consecutive_low >= CONSECUTIVE_WINDOWS_SCALE_DOWN:
        # 缩容会把同样的并发压到更少的副本上，单副本 KV 占用约按
        # replicas/(replicas-1) 放大（2→1 就是翻倍）。KV 已在高位时缩容等于把
        # 「即将 OOM」变成「马上 OOM」——`_relieves_kv_pressure` 本来就写明
        # 「缩容会抬高单卡占用，不能算作缓解」，不能一边这样判定、一边照旧缩容。
        # 实测：副本 2、GPU 15% 持续 6 窗、KV 92%（dtype 已是 fp8）时，报告同时
        # 给出 scale_replicas 2→1 (risk=low) 与「KV 92% 请人工评估扩容或换池」。
        latency_action = any(origin in ("ttft", "itl") for origin in origins)
        scaling_up = latency_action or any(
            action.action == "scale_replicas"
            and isinstance(action.from_value, int)
            and isinstance(action.to_value, int)
            and action.to_value > action.from_value
            for action in candidates
        )
        kv_has_headroom = not _above_ratio_threshold(
            kv_utils[-1], KV_CACHE_HIGH_THRESHOLD
        ) and not _above_ratio_threshold(avg_kv, KV_CACHE_HIGH_THRESHOLD)
        if plan.replicas > 1 and kv_has_headroom and not scaling_up:
            scale_down_candidate = ReconcileAction(
                action="scale_replicas",
                field="replicas",
                from_value=plan.replicas,
                to_value=plan.replicas - 1,
                reason=(
                    f"GPU utilization below {_format_percent(GPU_UTIL_LOW_THRESHOLD)} for "
                    f"{consecutive_low} consecutive windows, scaling down"
                ),
                confidence=0.70,
            )
            candidates.append(scale_down_candidate)
            # 缩容同时也砍供给：同样的规划负载压到 replicas-1 个副本上，容量余量
            # 按 headroom' = 1 − (1 − headroom) × replicas/(replicas−1) 塌陷。
            # plan 能出世是因为 headroom ≥ minimum_capacity_headroom；缩到 1 个副本
            # 后这条约束在同一份 traffic 下不再成立（0.21 → −0.58，等于规划峰值下
            # 超载 1.58 倍），产物里却只有「risk=low / GPU 偏低，缩容省钱」。
            # 不拦这条动作（负载确实低时省钱是对的），但必须把投影写出来。
            # 旧 plan 的 estimated_capacity_headroom 默认 0 可能只是字段缺失；
            # 但新生成的 plan 总会写入 planned_avg/peak_rps，此时 headroom=0 是
            # 合法实测值（例如 minimum_capacity_headroom=0 且容量刚好打平），
            # 缩容后投影必为负，不能因「0 不大于 0」跳过披露。
            has_headroom_estimate = plan.estimated_capacity_headroom > 0 or (
                plan.planned_avg_rps is not None or plan.planned_peak_rps is not None
            )
            if constraints is not None and has_headroom_estimate:
                projected_headroom = 1.0 - (
                    1.0 - plan.estimated_capacity_headroom
                ) * plan.replicas / (plan.replicas - 1)
                minimum_headroom = constraints.minimum_capacity_headroom
                if projected_headroom < minimum_headroom - 1e-9:
                    scale_down_shortfall = {
                        "replicas": plan.replicas,
                        "target_replicas": plan.replicas - 1,
                        "planned_headroom": plan.estimated_capacity_headroom,
                        "projected_headroom": projected_headroom,
                        "minimum_headroom": minimum_headroom,
                    }
        elif plan.replicas > 1 and not scaling_up:
            # 成本信号成立，但缩容会把 KV 占用推到危险区：显式记录抑制原因与
            # 投影占用（2→1、92% → 184%），供输出层说明「为什么这次不省钱」。
            # 拦截条件取 latest 与 avg 任一越线，投影也必须基于两者较高者：
            # 实测 10 窗里前 9 窗 KV 99%、最新一窗降到 40%（均值 93%）时仍因
            # 均值越线而拦截，旧代码却拿最新 40% 投影成 80%——报告一边说
            # 「越线导致不缩容」，一边给出 80% 的安全数字，读者无法理解为何
            # 被拦（真实按均值投影是 186%）。
            blocking_kv = max(kv_utils[-1], avg_kv)
            analysis["low_util_blocked_by_kv"] = {
                "avg_kv": avg_kv,
                "latest_kv": kv_utils[-1],
                "projected_kv": blocking_kv * plan.replicas / (plan.replicas - 1),
                "replicas": plan.replicas,
                "windows": consecutive_low,
            }
        elif plan.replicas == 1 and not scaling_up:
            # 副本数已为 1，无法进一步缩容：同样是「有信号但不可执行」，
            # 需显式标记供输出层如实提示人工评估，而非误报部署健康。
            # 但若本轮已经因为延迟违反要**加副本**，再补一句「GPU 持续偏低、请换更
            # 小的池省钱」就是同一份报告里的反向建议：实测副本 1、GPU 全程 15%、
            # TTFT 连续违反时，CLI 同时打印「scale_replicas 1 -> 2」与「GPU 利用率
            # 持续偏低…请人工评估更换更小的 GPU 池」，decision_log 的 Unresolved
            # Signals 也照旧声明 not healthy，运维无法同时执行这两条。
            analysis["low_util_unactionable"] = True
        elif scaling_up:
            # 本轮有扩容方向信号（含延迟触发的换池/改 TP 回退），缩容候选被主动
            # 抑制而非冷却拦下。若最终因冷却没有动作，pending_low_util_windows 仍会
            # 披露低负载，输出层需要据此说明「缩容未同时提出」的原因，不能谎称
            # 「所有候选（含缩容）都被冷却压制」——真实运行的候选列表里没有缩容。
            analysis["low_util_deferred_for_scaling"] = True

    _tag("low_util")

    # 预测式扩容（predictive scale-up）：反应式分支要等 TTFT/ITL 连续 3 窗违反
    # 才动作，高峰爬坡期（延迟逼近但未违反 SLO、队列持续加深）会空转 2-3 个对账
    # 周期。Dynamo Planner / llm-d 这类竞品都内置预测式扩缩容，AutoPilot 此前
    # 只有反应式——这里补最低限度的前瞻：TTFT 进入 SLO 预算 80%-100% 区间且
    # 队列持续增长时，产出低置信度的扩容建议，把动作提前到违反之前。
    latest_ttft = telemetry[-1].p95_ttft_ms
    ttft_approaching = _above_ratio_threshold(
        latest_ttft, PREDICTIVE_SCALE_UP_TRIGGER_RATIO * ttft_slo
    ) and not _exceeds_latency_slo(latest_ttft, ttft_slo)
    if (
        ttft_violations == 0
        and itl_violations == 0
        and ttft_approaching
        and queue_trend == "increasing"
        and not analysis.get("load_beyond_plan")
        and len(telemetry) >= 2
    ):
        if _predictive_scale_up_allowed(plan, constraints):
            candidates.append(
                ReconcileAction(
                    action="scale_replicas",
                    field="replicas",
                    from_value=plan.replicas,
                    to_value=plan.replicas + 1,
                    reason=(
                        f"Predictive: TTFT p95 {_format_percent(latest_ttft, reference=ttft_slo)} of "
                        f"the {ttft_slo:.0f}ms budget with increasing queue depth — "
                        "scaling up before the SLO is breached"
                    ),
                    confidence=0.65,
                )
            )
        else:
            # 池里没有余卡（或预算不允许）时，前瞻提示只能止步于披露：
            # 硬推 scale_replicas 会产出一条执行不了的建议；change_tp /
            # change_gpu_pool 这类高风险重配置不应由低置信度的预测信号触发。
            gpus_per_replica = max(
                plan.tensor_parallel * plan.pipeline_parallel, 1
            )
            analysis["predictive_scale_up_blocked"] = {
                "latest_ttft_ms": latest_ttft,
                "ttft_slo_ms": ttft_slo,
                "queue_trend": queue_trend,
                "replicas": plan.replicas,
                "gpus_per_replica": gpus_per_replica,
                "next_total_gpus": (plan.replicas + 1) * gpus_per_replica,
            }
    _tag("predictive")

    # 「KV 偏高但无自动缓解手段」必须等候选列表成型后再判定：只要本轮存在任何真正
    # 降显存的建议（降批量 / 切更低占用 dtype / 扩容 / 换更大显存池），「没有任何
    # 自动手段能降低显存压力」就是假话。此前该标记在候选生成阶段无条件置位，
    # decision_log.md 会一边建议 max_num_seqs 128 → 96（降低 KV 占用），一边在
    # Unresolved Signals 声称 no automated relief available、建议人工扩容。
    if (
        _above_ratio_threshold(avg_kv, KV_CACHE_HIGH_THRESHOLD)
        and not any(_relieves_kv_pressure(a) for a in candidates)
        # dtype 切换被质量约束拦下时，「生效 dtype 已是最低占用」这句话是假的：
        # 实测 bf16 权重 + minimum_quality_retention 0.999 时终端连着印两行——
        # 先写「生效的 KV dtype 已是最低占用，无自动可执行的缓解手段：请人工评估
        # 扩容或换更大显存的池」，紧接着又写「切 fp8 被质量约束拦下」。真实原因
        # 是那条约束（放宽即可减半 KV），而不是 dtype 没有更省的选项；前一句还会
        # 把运维推向买卡。质量拦截已有专属披露键，不再重复置位本标记。
        and "kv_dtype_quality_blocked" not in analysis
    ):
        # 有风险信号但确实无自动可执行的缓解手段：不能静默吞掉，否则输出层会把
        # 「KV 已 92%」误报为部署健康。
        analysis["kv_high_unactionable"] = True

    # 本部署在池里的占位与剩余额度。输出层多条「请人工扩容 / scale out」建议都要
    # 先知道池里还剩几张卡：实测池容量 4 卡、plan 为 replicas=1 × TP4（正好占满）
    # 时，报告同屏写着 `GPU Pool Capacity: 4 GPUs` 与「consider scaling out」，
    # 而再开一个副本要 4 张卡，池里一张都没有。这里只补事实，判断留给输出层。
    if plan.gpu_pool_capacity is not None:
        used_gpus = plan.replicas * plan.tensor_parallel * plan.pipeline_parallel
        analysis["gpu_footprint"] = {
            "used": used_gpus,
            "capacity": plan.gpu_pool_capacity,
            "spare": max(plan.gpu_pool_capacity - used_gpus, 0),
            "gpus_per_replica": plan.tensor_parallel * plan.pipeline_parallel,
        }

    # 最近窗口刚越过高水位、但全程均值还没到：「持续偏高 → 换 fp8」那条看的是长期
    # 占用，此刻不该据此改 dtype；可这不等于健康。实测 9 个窗口 KV 50%→92%（均值
    # 70%）、延迟与 GPU 均正常时，报告一边印着「KV max=92%」，一边给出
    # 「No action needed / 当前部署在可接受范围内」——把正在爬向临界值的窗口说成了
    # 可接受状态。这里只补披露，不新增操作。
    if (
        _above_ratio_threshold(current_kv, KV_CACHE_HIGH_THRESHOLD)
        and not _above_ratio_threshold(avg_kv, KV_CACHE_HIGH_THRESHOLD)
        and not any(_relieves_kv_pressure(a) for a in candidates)
    ):
        analysis["kv_high_rising"] = {
            "latest_kv": current_kv,
            "avg_kv": avg_kv,
            "windows": len(kv_utils),
            # 连续越线窗口数：1 个窗口与「已经连续 3 个窗口越线」的紧迫程度不同，
            # 报告要能区分，不能只给一个「已越线」的布尔值。
            "windows_above_high": _trailing_streak(
                windows,
                kv_utils,
                lambda v: _above_ratio_threshold(v, KV_CACHE_HIGH_THRESHOLD),
            ),
        }

    # plan 自身的 GPU 占地可能已经越界：副本数 × TP × PP 超过池容量或 SLO 预算时，
    # 后续所有「还能不能再扩」的判断都建立在一个不成立的基线上，而指标健康的轮次
    # 会照旧输出「当前部署在可接受范围内」。实测 3 副本 × TP4 = 12 卡、池容量 8 卡、
    # SLO 预算 8 卡、各项指标正常时，同一份产物里写着 Replicas: 3 与
    # GPU Pool Capacity: 8 GPUs，结论却是「可接受」——两条陈述互相矛盾，且都不
    # 提示 plan 需要修正。
    gpus_per_replica = max(plan.tensor_parallel * plan.pipeline_parallel, 1)
    footprint = plan.replicas * gpus_per_replica
    plan_limits: list[tuple[str, int]] = []
    if constraints is not None and constraints.maximum_gpu_count is not None:
        plan_limits.append(("GPU budget", constraints.maximum_gpu_count))
    if plan.gpu_pool_capacity is not None:
        plan_limits.append(("pool capacity", plan.gpu_pool_capacity))
    if plan_limits:
        limit_name, limit_value = min(plan_limits, key=lambda item: item[1])
        if footprint > limit_value:
            analysis["plan_over_capacity"] = {
                "replicas": plan.replicas,
                "gpus_per_replica": gpus_per_replica,
                "footprint": footprint,
                "limit_name": limit_name,
                "limit_value": limit_value,
            }

    # --- 取优先级最高且被守卫允许的操作 ---
    for index, action in enumerate(candidates):
        if safeguard.is_allowed(action):
            if action is scale_down_candidate and scale_down_shortfall is not None:
                analysis["scale_down_capacity_shortfall"] = scale_down_shortfall
            logger.info(
                "决定执行操作: %s %s %s -> %s (risk=%s)",
                action.action,
                action.field,
                action.from_value,
                action.to_value,
                action.risk_level,
            )
            _record_latency_breach(
                analysis,
                action,
                origin=origins[index] if index < len(origins) else "",
                ttft_violations=ttft_violations,
                itl_violations=itl_violations,
                latest=telemetry[-1],
                ttft_slo=ttft_slo,
                itl_slo=itl_slo,
            )
            return [action]

    # 走到这里说明本次没有任何操作（含被守卫压制的情况）。若信号已出现但连续
    # 窗口数未达确认阈值，必须如实标记「确认中」：把 2 个连续违反窗口报成「部署
    # 在可接受范围内」，等于用未确认的风险冒充健康。已达阈值但动作被冷却/错误率
    # 门禁压制的轮次同样写入——否则 streak 数只存在于被丢弃的 action.reason 里，
    # 读者反而看不到违规已持续多久（与 1-2 窗场景的披露不对称）。
    if ttft_violations > 0:
        analysis["pending_ttft_violations"] = ttft_violations
    if itl_violations > 0:
        analysis["pending_itl_violations"] = itl_violations
    if consecutive_low > 0:
        analysis["pending_low_util_windows"] = consecutive_low
    if safeguard.blocked_by_cooldown and safeguard.blocked_action is not None:
        for index, candidate in enumerate(candidates):
            if candidate is safeguard.blocked_action and index < len(origins):
                analysis["cooldown_blocked_origin"] = origins[index]
                break

    return []


def dedupe_same_window(
    telemetry: list[TelemetryRecord],
) -> tuple[list[TelemetryRecord], int]:
    """把同一 5 分钟窗口内的多条记录合并为最新一条（输入已按真实时刻升序）.

    telemetry 每条记录代表一个 5 分钟窗口，扩容需 3 个连续窗口、缩容需 5 个连续
    窗口。导出重试/重复采集会把同一窗口写成多行：若按行计数，一次观测就能凑满
    「多个连续窗口」，绕过防震荡机制并给出错误的扩缩容建议。

    返回去重后的列表（保持窗口升序）与被合并的条数，供调用方如实披露。
    """
    if not telemetry:
        return telemetry, 0
    by_window: dict[int, TelemetryRecord] = {}
    for record in telemetry:
        by_window[window_index(record.timestamp)] = record
    merged = len(telemetry) - len(by_window)
    if not merged:
        return telemetry, 0
    return list(by_window.values()), merged


def _trailing_window_span(windows: list[int]) -> int:
    """从末尾统计「时间上真正连续」的窗口数（步长 1，遇到缺窗即停）.

    与 ``_trailing_streak`` 同一个理由：列表里相邻的两行不一定是相邻窗口。缺口
    白天那条记录不属于「最近窗口」，不能拿来充当观测覆盖。
    """
    span = 1
    for index in range(len(windows) - 1, 0, -1):
        if windows[index] - windows[index - 1] != 1:
            break
        span += 1
    return span


def _trailing_streak(
    windows: list[int], values: list[float], is_match: Callable[[float], bool]
) -> int:
    """从末尾统计「连续的窗口」中满足条件的长度.

    连续窗口必须是窗口序号相邻（步长 1）：telemetry 中间缺窗口（采集中断、导出
    漏行）时，两侧记录在列表里相邻但时间上并不连续，按行计数会把间断的证据拼成
    「持续 N 个窗口」，从而在证据不足时触发扩缩容。
    """
    count = 0
    previous_window: int | None = None
    for window, value in zip(reversed(windows), reversed(values), strict=True):
        if not is_match(value):
            break
        if previous_window is not None and previous_window - window > 1:
            break
        count += 1
        previous_window = window
    return count


def _can_adjust_batch(plan: DeploymentPlan) -> bool:
    """是否还有调整 batch 参数的空间."""
    return plan.max_num_seqs > 32


def _addresses_latency(action: ReconcileAction) -> bool:
    """该建议本身是否在缓解「排队延迟」这个信号.

    只按建议对并发/容量的作用方向判断，不看它由哪个分支产生：降批量与扩副本都会
    减少单副本排队，能直接被当作延迟违反的处置；切 KV dtype、换池、升 TP/PP 与缩容
    则不会缩短本轮的排队延迟（缩容还会进一步拉长）。
    """
    if action.action == "adjust_max_num_seqs":
        return int(action.to_value) < int(action.from_value)
    if action.action == "scale_replicas":
        return int(action.to_value) > int(action.from_value)
    return False


def _record_latency_breach(
    analysis: dict,
    action: ReconcileAction,
    *,
    origin: str,
    ttft_violations: int,
    itl_violations: int,
    latest: TelemetryRecord,
    ttft_slo: float,
    itl_slo: float,
) -> None:
    """记录「延迟违反已确认，但本轮动作不是为它选档的」这一事实.

    延迟违反的 streak 只写在候选动作的 reason 里。当本轮动作由别的信号产生时
    （OOM 触底后只能切 KV dtype／换池、KV 临界只能降批量、GPU 持续偏低要缩容），
    最终只输出那一条动作，`pending_*` 也不会置位（它们只在无动作时才写），于是
    「TTFT 连续 6 个窗口 1600ms（阈值 800ms）」在 CLI 与 decision_log.md 里一个字
    都不剩——读者会把「换 dtype」「降批量」当成延迟问题的处置结果。

    注意 `mitigating` 只表达「这条动作顺带在降排队」，不表达「它已经够用」：
    降批量 64→48 是按 KV 水位选出来的档位，与 1600ms→800ms 的目标毫无关系，
    因此仍需在执行后复测，输出层的措辞也必须分两档。

    豁免按**指标**而不是按「延迟分支」整体：TTFT 与 ITL 在 elif 链里互斥，
    「TTFT 1600ms + ITL 80ms 同时连续 6 窗越线」时动作只为 TTFT 选档，ITL 的
    streak 不在任何 reason 里——整块豁免会让 1.8 倍的 ITL 越线一起消失。
    """
    mitigating = _addresses_latency(action)
    breaches = (
        ("unaddressed_ttft_violations", "ttft", ttft_violations, latest.p95_ttft_ms, ttft_slo),
        ("unaddressed_itl_violations", "itl", itl_violations, latest.p95_itl_ms, itl_slo),
    )
    for key, owner, violations, latest_ms, threshold_ms in breaches:
        if origin == owner:
            # 只豁免「这条动作就是为它选的」那个指标。
            continue
        if violations < CONSECUTIVE_WINDOWS_SCALE_UP:
            continue
        analysis[key] = {
            "windows": violations,
            "latest_ms": latest_ms,
            "threshold_ms": threshold_ms,
            "action": action.action,
            "mitigating": mitigating,
        }


def _relieves_kv_pressure(action: ReconcileAction) -> bool:
    """该建议是否真的会降低 KV / 显存压力.

    用于决定「KV 偏高却没有自动缓解手段」这句话是否成立：降批量、扩副本（每副本
    承载更低并发）、切更低占用的 KV dtype、换更大显存的池都会降低压力；缩容与
    TP 减半则会抬高单卡占用，不能算作缓解。
    """
    if action.action in ("adjust_max_num_seqs", "scale_replicas"):
        from_value = int(action.from_value)
        to_value = int(action.to_value)
        if action.action == "adjust_max_num_seqs":
            return to_value < from_value
        return to_value > from_value
    return action.action in ("change_kv_cache_dtype", "change_gpu_pool")


def _memory_relief_action(
    plan: DeploymentPlan,
    reason: str,
    constraints: SloConstraints | None = None,
) -> ReconcileAction:
    """并发已达下限时的显存缓解建议（降并发不可行时的兜底）.

    OOM / KV 临界本应通过降低 max_num_seqs 缓解，但并发已在下限无法再降。
    此时若什么都不产出，报告会把「正在发生 OOM」误报为「部署健康」。
    依次尝试更廉价的缓解手段：
    - 生效 KV dtype 每元素占用比 fp8 更多 → 切 fp8（中风险，重启短暂）
    - 否则升级为更换 GPU 池建议（高风险，需人工选定目标池）

    切 fp8 同样受 ``minimum_quality_retention`` 约束（与 KV 偏高优化分支、
    plan 侧候选过滤同判）：用户声明的质量约束高于 fp8 保持率时，跳过 dtype
    切换直接落到换池兜底——缓解手段换一档，而不是替用户接受他已显式拒绝的
    质量损失，兜底链也不会断。
    """
    effective_kv = _effective_kv_dtype(plan)
    current_kv_bytes = KV_DTYPE_BYTES.get(effective_kv, 2.0)
    min_quality = (
        constraints.minimum_quality_retention if constraints is not None else None
    )
    fp8_target_retention = combined_quality_retention(plan.precision, "fp8")
    quality_allows_fp8 = min_quality is None or quality_retention_meets(
        plan.precision, "fp8", min_quality
    )
    if current_kv_bytes > _FP8_KV_BYTES and quality_allows_fp8:
        return ReconcileAction(
            action="change_kv_cache_dtype",
            field="kv_cache_dtype",
            from_value=plan.kv_cache_dtype,
            to_value="fp8",
            reason=(
                f"{reason}; max_num_seqs already at floor, "
                "switching to fp8 KV cache to relieve memory pressure"
            ),
            confidence=0.75,
        )
    if current_kv_bytes > _FP8_KV_BYTES:
        dtype_reason = (
            f"{reason}; max_num_seqs already at floor, and switching to fp8 KV "
            f"cache is blocked by the declared minimum_quality_retention "
            f"({min_quality} > {fp8_target_retention}), so a "
            "larger-memory GPU pool is suggested instead"
        )
    else:
        # 文案必须引用**生效** KV dtype：走到这里的原因是「每元素占用不高于 fp8」，
        # 可能是 fp8、int8(1B) 或 int4(0.5B)。此前硬编码「already fp8」，在 int4/int8
        # 场景会把当前 dtype 说错，误导人工判断部署真实状态。
        dtype_reason = (
            f"{reason}; max_num_seqs already at floor and KV cache dtype "
            f"({effective_kv}) already at its lowest-overhead option, "
            "suggesting a larger-memory GPU pool instead"
        )
    return ReconcileAction(
        action="change_gpu_pool",
        field="gpu_pool",
        from_value=plan.gpu_pool,
        to_value="",
        reason=dtype_reason,
        confidence=0.60,
    )


def _tp_halving_overflows_memory(
    plan: DeploymentPlan, kv_utilization: float | None = None
) -> tuple[bool, str]:
    """TP 减半后单卡显存是否放不下，以及触发该判断的依据.

    权重与 KV 都按 1/tp 切分，TP 减半意味着每卡占用约翻倍。若当前已占用
    (1 - memory_headroom)，减半后约 2 倍——超过 100% 就必然 OOM，而 OOM 恰好是
    触发扩容的那类症状，给出这种建议等于把问题原地放大。

    两条判据取更保守者：
    - plan 快照的 estimated_memory_headroom 是**规划时**的估计；
    - 观测到的 KV 利用率是**当下这波流量**的真实占用——触发扩容的流量本来就没被
      算进 plan 估计里，只看快照会低估内存压力。KV 利用率的一半以上翻倍即溢出。

    旧 plan 文件没有 estimated_peak_memory_per_gpu_gb / estimated_memory_headroom
    （反序列化为 0），无法判断，按「未知即不阻断」处理，仍给 change_tp 建议。
    注意只有 peak <= 0 能标记「未知」：新产物的 estimated_memory_headroom 是
    ``max(0, ...)``，0 是合法的「已占满 100%」，若把 0 当未知会允许 TP 减半这种
    必然 OOM 的建议。
    """
    if kv_utilization is not None and _above_ratio_threshold(kv_utilization, 0.5):
        return True, (
            "observed KV cache utilization "
            f"{_format_percent(kv_utilization, reference=0.5)}"
        )
    if plan.estimated_peak_memory_per_gpu_gb <= 0:
        return False, ""
    used_ratio = 1.0 - plan.estimated_memory_headroom
    if _above_ratio_threshold(used_ratio, 0.5):
        return True, (
            f"per-GPU memory already {_format_percent(used_ratio, reference=0.5)} "
            "used (plan estimate)"
        )
    return False, ""


def _append_scale_up(
    candidates: list[ReconcileAction],
    plan: DeploymentPlan,
    constraints: SloConstraints | None,
    reason: str,
    confidence: float,
    kv_utilization: float | None = None,
) -> None:
    """追加扩容候选，尊重 GPU 卡数硬约束.

    - 仍在卡数上限内 → scale_replicas +1
    - 已达上限 → 建议切换到更小的 TP/更高算力 GPU 池（高风险，需人工确认）
    """
    gpus_per_replica = max(plan.tensor_parallel * plan.pipeline_parallel, 1)
    next_total = (plan.replicas + 1) * gpus_per_replica
    # 上限有两套口径：SLO 的 maximum_gpu_count 是**预算**，plan 记录的池容量
    # （gpu_pool_capacity）是集群**物理**上限，取二者较小者。只看预算会给出池里
    # 根本没有卡的配置：池 8 卡、预算 16 时，2 副本 × TP4（已占满 8 卡）仍会被
    # 建议扩到 3 副本 = 12 卡，该建议在集群上无法执行。
    limits: list[tuple[str, int]] = []
    if constraints is not None:
        limits.append(("GPU budget", constraints.maximum_gpu_count))
    if plan.gpu_pool_capacity is not None:
        limits.append(("pool capacity", plan.gpu_pool_capacity))
    limit = min(limits, key=lambda item: item[1]) if limits else None

    if limit is None or next_total <= limit[1]:
        candidates.append(
            ReconcileAction(
                action="scale_replicas",
                field="replicas",
                from_value=plan.replicas,
                to_value=plan.replicas + 1,
                reason=reason,
                confidence=confidence,
            )
        )
        return

    # 已达卡数上限：扩容不可行，升级为高风险重配置建议
    # TP 已最小(1)时无法再降 TP，改建议切换更高算力/更大显存的 GPU 池
    limit_name, max_gpus = limit
    usage = plan.replicas * gpus_per_replica
    # 「已达上限」有两种截然不同的情形，此前都写成 "scaled to X (N/M GPUs used)"：
    # - N == M：确实用满了上限，扩容不可行；
    # - N > M：部署本身**已经超出**上限（预算被下调、或实际部署与 plan 不一致）。
    # 后者的 "8/4 GPUs used" 读起来像「8 个里用了 8 个」，读者无法看出这是一个需要
    # 立即处置的合规问题；而且「已扩到上限」的措辞暗示扩容已经发生过。
    if usage > max_gpus:
        budget_note = (
            f"the deployment already uses {usage} GPUs, above the {limit_name} "
            f"of {max_gpus}"
        )
    else:
        budget_note = f"scaled to {limit_name} ({usage}/{max_gpus} GPUs used)"
    can_halve = plan.tensor_parallel > 1 and plan.tensor_parallel % 2 == 0
    overflows, memory_note = (
        _tp_halving_overflows_memory(plan, kv_utilization) if can_halve else (False, "")
    )
    if can_halve and not overflows:
        action = ReconcileAction(
            action="change_tp",
            field="tensor_parallel",
            from_value=plan.tensor_parallel,
            to_value=plan.tensor_parallel // 2,
            reason=f"{reason}; {budget_note}, suggesting smaller TP instead",
            confidence=min(confidence, 0.7),
        )
    elif can_halve:
        # 显存放不下减半后的配置：TP 减半令每卡权重+KV 翻倍，若当前已占用超过
        # 50%（plan 估计或观测 KV 利用率任一成立），减半后必然 OOM——而 OOM 正是
        # 触发扩容的症状。此时不给出该建议，改建议换更大显存的池（高风险，需人工确认）。
        action = ReconcileAction(
            action="change_gpu_pool",
            field="gpu_pool",
            from_value=plan.gpu_pool,
            to_value="",
            reason=(
                f"{reason}; {budget_note}, halving TP={plan.tensor_parallel} would "
                f"roughly double per-GPU memory ({memory_note}) "
                "and would not fit, suggesting a larger-memory GPU pool instead"
                # 换池只换卡型、不改卡数：超预算时这一步仍然无法让部署回到预算内，
                # 必须同时说明「预算本身要调整」，否则读者会以为换池就解决了。
                + (
                    f"; the pool change keeps the same {usage} GPUs, so "
                    f"{limit_name} must be raised (or capacity freed)"
                    if usage > max_gpus
                    else ""
                )
            ),
            confidence=min(confidence, 0.6),
        )
    elif plan.tensor_parallel > 1:
        # TP 为奇数时 tp//2 **不整除** tp，也就不保证整除 KV head 数：例如
        # kv_heads=5 的 GQA 模型合法 TP 只有 1/5，5//2=2 会给出一个 KV head 数
        # 无法均分的非法配置。此层拿不到模型头数，故不臆造减半值，改为换池建议
        # 交由人工按池规格选定（与「高不确定时保守」的原则一致）。
        action = ReconcileAction(
            action="change_gpu_pool",
            field="gpu_pool",
            from_value=plan.gpu_pool,
            to_value="",
            reason=(
                f"{reason}; {budget_note}, TP={plan.tensor_parallel} is odd so it "
                "cannot be halved without breaking KV-head divisibility, "
                "suggesting a higher-compute GPU pool instead"
            ),
            confidence=min(confidence, 0.6),
        )
    else:
        action = ReconcileAction(
            action="change_gpu_pool",
            field="gpu_pool",
            from_value=plan.gpu_pool,
            to_value="",
            reason=(
                f"{reason}; {budget_note}, TP already minimal, "
                "suggesting a higher-compute GPU pool instead"
            ),
            confidence=min(confidence, 0.65),
        )
    candidates.append(action)


def _effective_kv_dtype(plan: DeploymentPlan) -> str:
    """将 auto 解析为实际生效的 KV dtype（auto 跟随模型权重精度）."""
    return plan.precision if plan.kv_cache_dtype == "auto" else plan.kv_cache_dtype
