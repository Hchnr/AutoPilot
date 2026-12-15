"""Workload 分析器 - 分析流量特征."""

import statistics
from collections import defaultdict
from collections.abc import Sequence

from autopilot.models.traffic import TrafficRecord, WorkloadSummary

# 并发估算 (Little's Law: L = λ × W) 里「单 token 服务时间」的假设值。
# 这些数字不是任何一台 GPU 上的实测值，却直接决定了 estimated_concurrency，进而
# 通过「并发 × 1.5」决定生产配置里的 max_num_seqs（见 candidate_generator），
# 所以报告必须显式声明（plan_reporter 的 Estimated concurrency 与 Unverified
# Assumptions 两处引用这两个常量，避免文档与实现漂移）。
ASSUMED_DECODE_MS_PER_TOKEN = 20.0
ASSUMED_PREFILL_MS_PER_TOKEN = 0.5

# RPS 的分母是观测跨度。跨度小于 1 秒（含 0）时这个分母失去意义：除毫秒级跨度会
# 把 2 条请求算成 2000 rps，真实速率完全取决于导出时选的窗口。此时统一按 1 秒跨度
# 估算，并由 WorkloadSummary.rps_span_unknown 驱动报告中的显式声明。
MIN_MEASURABLE_SPAN_MS = 1000


def _percentile(data: Sequence[float], p: float) -> float:
    """计算百分位数."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    idx = (p / 100.0) * (len(sorted_data) - 1)
    lower = int(idx)
    upper = min(lower + 1, len(sorted_data) - 1)
    frac = idx - lower
    return sorted_data[lower] * (1 - frac) + sorted_data[upper] * frac


def _max_window_rps(timestamps: list[int], window_ms: int) -> float:
    """固定时长滑动窗口内的最大 RPS（窗口内请求数 / 窗口时长）.

    实现为双指针滑窗：对每个起点 i，统计落在 [ts_i, ts_i + window_ms) 内的
    请求数，除以固定窗口时长。始终除以整窗口时长，因此对「窗口边界上的孤立
    记录」不敏感——既不会像按部分跨度归一化那样高估峰值，也不会系统性低估。
    复杂度 O(n log n)（排序）。
    """
    if not timestamps:
        return 0.0
    ts = sorted(timestamps)
    n = len(ts)
    window_s = window_ms / 1000.0
    right = 0
    peak = 0.0
    for left in range(n):
        while right < n and ts[right] < ts[left] + window_ms:
            right += 1
        count = right - left
        rps = count / window_s
        if rps > peak:
            peak = rps
    return peak


def _compute_rps(records: list[TrafficRecord], window_ms: int = 60_000) -> dict:
    """按时间窗口计算 RPS."""
    if not records:
        return {"avg_rps": 0.0, "peak_rps": 0.0, "burst_ratio": 1.0}

    timestamps = [r.timestamp_ms for r in records]
    min_ts = min(timestamps)
    max_ts = max(timestamps)
    duration_ms = max_ts - min_ts

    # 跨度不足 1 秒时 RPS 不可测量：除毫秒级跨度会把 2 条请求读成 2000 rps，容量
    # 需求被高估到「无可行方案」，运维却只会看到「TTFT 超 SLO，请加卡/换池」。
    # 与跨度为 0 一样退化为「记录数 / 1 秒」的假设口径，并由 rps_span_unknown
    # 驱动报告里的显式声明。
    if duration_ms < MIN_MEASURABLE_SPAN_MS:
        return {
            "avg_rps": float(len(records)),
            "peak_rps": float(len(records)),
            "burst_ratio": 1.0,
        }

    duration_s = duration_ms / 1000.0
    avg_rps = len(records) / duration_s

    # 观测时长比一个窗口还短时（如 30s 的压测数据），若仍按整 60s 做分母，窗口内
    # 请求数永远 ≤ 总请求数，peak 必然低于 avg 并被 max(peak, avg) 兜底 —— 于是
    # 任何短 trace 的 burst_ratio 恒为 1.0，尖峰信号整体消失（与「尖峰 10 倍流量」
    # 的实际输入矛盾）。此时把窗口退化为「观测时长的 1/4」（至少 1s），保证短 trace
    # 上仍有 4 个窗口可比较；均匀流量下每窗请求数也是 1/4，peak 仍等于 avg，不会
    # 凭空造出突发。
    duration_ms = max_ts - min_ts
    effective_window_ms = window_ms
    if duration_ms < window_ms:
        effective_window_ms = max(1000, duration_ms // 4)

    # 固定时长滑动窗口峰值，口径与文档一致（窗口内请求数 / 窗口时长）
    peak_rps = max(_max_window_rps(timestamps, effective_window_ms), avg_rps)
    burst_ratio = peak_rps / avg_rps if avg_rps > 0 else 1.0

    return {"avg_rps": avg_rps, "peak_rps": peak_rps, "burst_ratio": burst_ratio}


def _compute_time_pattern(
    records: list[TrafficRecord], window_ms: int = 300_000
) -> dict:
    """检测流量时间模式（峰谷）."""
    if len(records) < 10:
        return {
            "has_time_pattern": False,
            "peak_window_rps": 0.0,
            "valley_window_rps": 0.0,
        }

    timestamps = [r.timestamp_ms for r in records]
    min_ts = min(timestamps)
    max_ts = max(timestamps)

    # 绝对时间对齐分桶（与滑动窗口口径一致：窗口内请求数 / 固定窗口时长）
    buckets: defaultdict[int, int] = defaultdict(int)
    for ts in timestamps:
        buckets[ts // window_ms] += 1

    if len(buckets) < 3:
        return {
            "has_time_pattern": False,
            "peak_window_rps": 0.0,
            "valley_window_rps": 0.0,
        }

    window_s = window_ms / 1000.0
    # 仅使用被 [min_ts, max_ts] 完整覆盖的桶，避免首/末部分桶被低估为“谷值”。
    # 必须枚举区间内**全部**桶 id（defaultdict 只物化非空桶），中间完全空闲的
    # 窗口（0 请求）是真实观测值（0 RPS），不是缺失数据——漏掉它会把含停机
    # 空洞的流量误判为「样本不足、无时间模式」。
    counts: defaultdict[int, int] = defaultdict(int)
    for ts in timestamps:
        counts[ts // window_ms] += 1

    rps_values = [
        counts.get(bucket_id, 0) / window_s
        for bucket_id in range(min_ts // window_ms, max_ts // window_ms + 1)
        if bucket_id * window_ms >= min_ts
        and (bucket_id + 1) * window_ms <= max_ts
    ]
    if len(rps_values) < 3:
        # 完整窗口不足 3 个：样本不足以可靠判断峰谷，直接判定无时间模式。
        # 早期在此回退到「全部桶」，但首/末部分桶的请求数天然偏低，会被当作
        # 谷值，使跨窗口边界的**均匀**流量被误报为存在明显峰谷（peak 与 valley
        # 相差可达 10 倍，纯属分桶边界伪影），故不再回退。
        return {
            "has_time_pattern": False,
            "peak_window_rps": 0.0,
            "valley_window_rps": 0.0,
        }
    peak_rps = max(rps_values)
    valley_rps = min(rps_values)
    mean_rps = statistics.mean(rps_values)

    # 如果峰谷差异超过均值的 50%，认为有时间模式。
    # 但绝对差还必须超过「1 条记录」的量化下限：均匀间隔的流量按整窗口分桶时，
    # 各桶计数最多相差 1 条（floor/ceil 取整），低量时这会占均值很大比例，
    # 把**完全均匀**的流量误判为有明显峰谷。1.0 条记录以下的差异属分桶伪影。
    has_pattern = (peak_rps - valley_rps) > max(mean_rps * 0.5, 1.0 / window_s)

    return {
        "has_time_pattern": has_pattern,
        "peak_window_rps": peak_rps,
        "valley_window_rps": valley_rps,
    }


def analyze_workload(records: list[TrafficRecord]) -> WorkloadSummary:
    """分析流量特征，输出 WorkloadSummary."""
    if not records:
        raise ValueError("流量记录为空，无法分析")

    # Token 长度分布
    input_tokens = [r.input_tokens for r in records]
    output_tokens = [r.output_tokens for r in records]
    timestamps = [r.timestamp_ms for r in records]

    # RPS
    rps_info = _compute_rps(records)
    # 观测跨度：不足 1 秒（含所有记录同时间戳的 0 跨度）时 _compute_rps 退化为
    # 「记录数 / 1 秒」。该假设把 N 条同刻请求读成 N rps、把 1ms 跨度的 2 条请求
    # 读成 2 rps（而非 2000 rps），必须在产物里显式声明
    # （see WorkloadSummary.rps_span_unknown）。
    span_ms = max(timestamps) - min(timestamps)

    # Prefix 复用
    total_requests = len(records)
    requests_with_prefix = sum(1 for r in records if r.prefix_id)
    unique_prefixes = len(set(r.prefix_id for r in records if r.prefix_id))
    prefix_reuse_rate = 0.0
    if requests_with_prefix > 0:
        # 复用率 = 1 - (unique / total_with_prefix)，越高表示复用越多
        prefix_reuse_rate = 1.0 - (unique_prefixes / requests_with_prefix)

    # 并发估算 (Little's Law: L = λ * W)
    avg_input = statistics.mean(input_tokens)
    avg_output = statistics.mean(output_tokens)
    # 假设处理时间约为 output_tokens * ASSUMED_DECODE_MS_PER_TOKEN
    # + input_tokens * ASSUMED_PREFILL_MS_PER_TOKEN（未在当前 GPU 上实测）
    estimated_processing_time_s = (
        avg_output * (ASSUMED_DECODE_MS_PER_TOKEN / 1000.0)
        + avg_input * (ASSUMED_PREFILL_MS_PER_TOKEN / 1000.0)
    )
    estimated_concurrency = rps_info["avg_rps"] * estimated_processing_time_s
    # 峰值口径的同一估算：延迟/SLO 判定要用它。SLO 承诺覆盖峰值时刻的请求，
    # 而容量余量本来就按 peak_rps 算；延迟若按平均并发算，突发流量下 TTFT 会被
    # 系统性低估 burst_ratio 倍，让「峰值一定超 SLO」的方案以「在 SLO 内」被推荐。
    peak_concurrency = rps_info["peak_rps"] * estimated_processing_time_s

    # Workload 分类
    avg_io_ratio = avg_input / max(avg_output, 1)
    is_prefill_heavy = avg_io_ratio > 3.0  # 输入是输出的 3 倍以上

    interactive_count = sum(1 for r in records if r.priority == "interactive")
    is_latency_sensitive = interactive_count / total_requests > 0.5

    # 时间模式
    time_pattern = _compute_time_pattern(records)

    return WorkloadSummary(
        input_tokens_p50=_percentile(input_tokens, 50),
        input_tokens_p90=_percentile(input_tokens, 90),
        input_tokens_p99=_percentile(input_tokens, 99),
        output_tokens_p50=_percentile(output_tokens, 50),
        output_tokens_p90=_percentile(output_tokens, 90),
        output_tokens_p99=_percentile(output_tokens, 99),
        avg_rps=rps_info["avg_rps"],
        peak_rps=rps_info["peak_rps"],
        burst_ratio=rps_info["burst_ratio"],
        rps_span_unknown=span_ms < MIN_MEASURABLE_SPAN_MS,
        prefix_reuse_rate=prefix_reuse_rate,
        total_requests=total_requests,
        requests_with_prefix=requests_with_prefix,
        estimated_concurrency=estimated_concurrency,
        peak_concurrency=peak_concurrency,
        is_prefill_heavy=is_prefill_heavy,
        is_latency_sensitive=is_latency_sensitive,
        has_time_pattern=time_pattern["has_time_pattern"],
        peak_window_rps=time_pattern["peak_window_rps"],
        valley_window_rps=time_pattern["valley_window_rps"],
    )
