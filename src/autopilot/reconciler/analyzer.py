"""Telemetry 分析器 - 分析线上指标趋势."""

import math
from collections.abc import Callable, Sequence

from autopilot.models.telemetry import TelemetryRecord

# 趋势用前后两段均值比较，样本太少时比较没有意义（1 个窗口连前后段都切不出来，
# 2 个窗口各段只有 1 个点，任何抖动都会被读成趋势）。此时报告必须写「不判定」，
# 而不是给出一个看起来确定的 stable。
MIN_TREND_SAMPLES = 3


def analyze_telemetry(records: list[TelemetryRecord]) -> dict:
    """分析 Telemetry 数据，产出趋势摘要.

    Returns:
        分析摘要 dict，包含各指标的趋势和违反情况。
    """
    if not records:
        return {"status": "no_data", "windows": 0}

    n = len(records)

    # 各指标序列
    ttft_values = [r.p95_ttft_ms for r in records]
    itl_values = [r.p95_itl_ms for r in records]
    gpu_util_values = [r.gpu_utilization for r in records]
    kv_util_values = [r.kv_cache_utilization for r in records]
    request_rates = [r.request_rate for r in records]
    queue_depths = [float(r.queue_depth) for r in records]
    error_rates = [r.error_rate for r in records]
    oom_counts = [r.oom_count for r in records]

    return {
        "status": "analyzed",
        "windows": n,
        "ttft": {
            "values": ttft_values,
            "avg": sum(ttft_values) / n,
            "max": max(ttft_values),
            "min": min(ttft_values),
            "trend": _trend(ttft_values),
        },
        "itl": {
            "values": itl_values,
            "avg": sum(itl_values) / n,
            "max": max(itl_values),
            "min": min(itl_values),
            "trend": _trend(itl_values),
        },
        "gpu_utilization": {
            "values": gpu_util_values,
            "avg": sum(gpu_util_values) / n,
            "max": max(gpu_util_values),
            "min": min(gpu_util_values),
        },
        "kv_cache_utilization": {
            "values": kv_util_values,
            "avg": sum(kv_util_values) / n,
            "max": max(kv_util_values),
            "min": min(kv_util_values),
        },
        "request_rate": {
            "values": request_rates,
            "avg": sum(request_rates) / n,
            "max": max(request_rates),
        },
        "queue_depth": {
            "values": queue_depths,
            "avg": sum(queue_depths) / n,
            "max": max(queue_depths),
            "trend": _trend(queue_depths),
        },
        "errors": {
            "total_oom": sum(oom_counts),
            "last_oom_index": _last_index(oom_counts, lambda v: v > 0),
            "windows_since_last_oom": _windows_since_last(oom_counts, lambda v: v > 0),
            "avg_error_rate": sum(error_rates) / n,
            "max_error_rate": max(error_rates),
        },
    }


def _last_index(values: Sequence[float], predicate: Callable[[float], bool]) -> int | None:
    """返回最后一个满足条件的窗口下标；全不满足时返回 None."""
    for index in range(len(values) - 1, -1, -1):
        if predicate(values[index]):
            return index
    return None


def _windows_since_last(
    values: Sequence[float], predicate: Callable[[float], bool]
) -> int | None:
    """返回距最后一个满足条件的窗口的窗口数（当前窗口为 0）；全不满足时 None."""
    index = _last_index(values, predicate)
    if index is None:
        return None
    return len(values) - 1 - index


def _trend(values: list[float]) -> str:
    """简单趋势判断；样本不足时返回 ``unknown``."""
    if len(values) < MIN_TREND_SAMPLES:
        return "unknown"
    first_half = sum(values[: len(values) // 2]) / (len(values) // 2)
    second_half = sum(values[len(values) // 2 :]) / (len(values) - len(values) // 2)
    # 基线为 0 时比值无意义：只要后段开始出现非零值即视为上升
    # （例如队列深度从 0 增长到正数，此前会被误判为 stable）
    if first_half <= 0:
        return "increasing" if second_half > 0 else "stable"
    ratio = second_half / first_half
    # 前后半段均值各经浮点求和/除法，比值可能与阈值相差 ~1e-16（例如前半均值
    # 2.0、后半 2.3，数学精确比 1.15，浮点算出 1.1500000000000001）。直接用
    # 严格比较会把「恰好等于阈值」伪判为趋势变化，而 trend 会被决策引擎消费
    # （队列递增会改变扩容出口），故等值（浮点误差内）视为 stable。
    if ratio > 1.15 and not math.isclose(ratio, 1.15, rel_tol=1e-12, abs_tol=1e-15):
        return "increasing"
    elif ratio < 0.85 and not math.isclose(ratio, 0.85, rel_tol=1e-12, abs_tol=1e-15):
        return "decreasing"
    return "stable"
