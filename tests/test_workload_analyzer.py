"""Workload 分析器测试."""

import pytest

from autopilot.analyzer.workload import (
    ASSUMED_DECODE_MS_PER_TOKEN,
    ASSUMED_PREFILL_MS_PER_TOKEN,
    _compute_rps,
    _compute_time_pattern,
    _max_window_rps,
    _percentile,
    analyze_workload,
)
from autopilot.models.traffic import TrafficRecord


def _make_records(
    count: int = 100,
    input_range=(500, 2000),
    output_range=(100, 500),
    prefix_ids=None,
    priority="interactive",
    burst=False,
) -> list[TrafficRecord]:
    """生成测试流量数据."""
    import random

    random.seed(42)
    base_ts = 1719100800000
    records = []
    for i in range(count):
        if burst and i < count // 5:
            ts = base_ts + random.randint(0, 60_000)  # 20% 集中在1分钟
        else:
            ts = base_ts + random.randint(0, 3_600_000)  # 分散在1小时
        records.append(
            TrafficRecord(
                timestamp_ms=ts,
                input_tokens=random.randint(*input_range),
                output_tokens=random.randint(*output_range),
                prefix_id=random.choice(prefix_ids) if prefix_ids else None,
                priority=priority,
            )
        )
    return records


class TestWorkloadAnalyzer:
    """Workload 分析器测试集."""

    def test_token_distribution(self):
        """验证 Token 长度分布计算."""
        records = _make_records(100, input_range=(1000, 3000), output_range=(200, 600))
        result = analyze_workload(records)

        assert result.input_tokens_p50 > 0
        assert result.input_tokens_p90 >= result.input_tokens_p50
        assert result.input_tokens_p99 >= result.input_tokens_p90
        assert result.output_tokens_p50 > 0
        assert result.output_tokens_p90 >= result.output_tokens_p50

    def test_rps_calculation(self):
        """验证 RPS 计算."""
        records = _make_records(200)
        result = analyze_workload(records)

        assert result.avg_rps > 0
        assert result.peak_rps >= result.avg_rps
        assert result.burst_ratio >= 1.0

    def test_burst_detection(self):
        """验证突发流量检测."""
        steady_records = _make_records(200, burst=False)
        bursty_records = _make_records(200, burst=True)

        steady_result = analyze_workload(steady_records)
        bursty_result = analyze_workload(bursty_records)

        assert bursty_result.burst_ratio > steady_result.burst_ratio

    def test_boundary_aligned_timestamps_no_explosion(self):
        """验证: 时间戳恰好落在窗口边界(末桶 span=0)时 peak_rps 不爆炸.

        回归: 此前末桶跨度被 clamp 到 1e-6 秒，导致 peak_rps≈1e6、burst_ratio≈5e7。
        """
        records = [
            TrafficRecord(
                timestamp_ms=i * 60_000,
                input_tokens=100,
                output_tokens=50,
                priority="interactive",
            )
            for i in range(10)
        ]
        result = analyze_workload(records)
        # 每窗口 1 条记录 / 60s ≈ 0.0167 RPS，峰谷比应是有界的个位数
        assert result.peak_rps < 1.0
        assert result.burst_ratio < 100.0

    def test_stray_trailing_record_no_peak_explosion(self):
        """验证: 窗口边界上的孤立尾随记录不使 peak_rps 爆炸.

        回归: 早期实现用「桶内真实跨度」归一化，末尾只有一个孤立记录时跨度
        仅 1ms，peak_rps 会被抬到约 1000、burst_ratio 达数百，进而错误拉高
        下游容量需求。改用固定窗口时长口径后应彻底消除该敏感性。
        """
        records = [
            TrafficRecord(
                timestamp_ms=i * 100,
                input_tokens=100,
                output_tokens=50,
                priority="interactive",
            )
            for i in range(100)
        ]
        # 追加 1 条落在 60s 边界刚过 1ms 的孤立记录
        records.append(
            TrafficRecord(
                timestamp_ms=60_001,
                input_tokens=100,
                output_tokens=50,
                priority="interactive",
            )
        )
        result = analyze_workload(records)
        # 100 条集中在 10s（≈10 RPS）+ 1 条孤立记录，峰值不应因孤立记录失控
        assert result.peak_rps < 20.0
        assert result.burst_ratio < 20.0

    def test_short_trace_burst_is_detected(self):
        """验证: 观测时长不足一个窗口（如 30s 压测）时仍能识别尖峰.

        回归: 此前固定用 60s 做分母，30s 数据的窗口内请求数永远 ≤ 总数，peak 必然
        低于 avg 并被 max(peak, avg) 兜底 —— 任何短 trace 的 burst_ratio 恒为 1.0，
        「前 10% 时间打 10 倍流量」与完全均匀的 trace 得到完全相同的分析结果，
        下游 burst 预留余量被静默取消。改为短 trace 用「时长/4」作窗口。
        """
        # 300 条请求，30s 内均匀分布 vs 全部挤在前 10% 时间
        uniform = [
            TrafficRecord(
                timestamp_ms=int(i / 300 * 30_000), input_tokens=500, output_tokens=100
            )
            for i in range(300)
        ]
        spiky = [
            TrafficRecord(
                timestamp_ms=int((i / 300) ** 10 * 30_000),
                input_tokens=500,
                output_tokens=100,
            )
            for i in range(300)
        ]
        uniform_result = analyze_workload(uniform)
        spiky_result = analyze_workload(spiky)

        # 均匀流量不应因窗口变小而凭空出现突发
        assert uniform_result.burst_ratio < 1.2
        assert spiky_result.burst_ratio > 2.0
        assert spiky_result.peak_rps > uniform_result.peak_rps * 2

    def test_long_trace_keeps_one_minute_window(self):
        """验证: 观测时长 ≥ 60s 时窗口口径不变（仍按整 60s 归一化）."""
        # 600s 内均匀 600 条 = 1 RPS；滑动窗口内约 60 条 / 60s ≈ 1 RPS
        records = [
            TrafficRecord(timestamp_ms=i * 1_000, input_tokens=100, output_tokens=50)
            for i in range(600)
        ]
        result = analyze_workload(records)
        assert result.avg_rps == pytest.approx(1.0, rel=1e-2)
        assert result.peak_rps == pytest.approx(1.0, rel=0.05)
        assert result.burst_ratio < 1.1

    def test_time_pattern_detects_peak(self):
        """验证: 明显峰谷流量能识别出时间模式，且峰谷值口径一致."""
        records = []
        # 前 5 分钟密集（600 条），后 55 分钟稀疏（300 条）
        records += [
            TrafficRecord(timestamp_ms=i * 500, input_tokens=100, output_tokens=50)
            for i in range(600)
        ]
        records += [
            TrafficRecord(
                timestamp_ms=300_000 + i * 11_000, input_tokens=100, output_tokens=50
            )
            for i in range(300)
        ]
        result = analyze_workload(records)
        assert result.has_time_pattern is True
        assert result.peak_window_rps > result.valley_window_rps

    def test_time_pattern_empty_middle_bucket_detected(self):
        """回归: 中间完全空闲的窗口（0 请求）是真实观测值，不是缺失数据.

        defaultdict 只物化非空桶，早期实现按 ``buckets.items()`` 遍历，会把
        完整覆盖区间内计数为 0 的中间桶整桶丢掉，使含停机空洞的流量被误判为
        「样本不足、无时间模式」。
        """
        W = 300_000
        base = (1_700_000_000_000 // W) * W  # 桶对齐起点
        records = []
        for bucket, n in enumerate((10, 0, 10)):
            for i in range(n):
                records.append(
                    TrafficRecord(
                        timestamp_ms=base + bucket * W + i * 1000,
                        input_tokens=100,
                        output_tokens=50,
                    )
                )
        # 末尾补一条开启下一桶，使第 2 个桶被判定为完整覆盖
        records.append(
            TrafficRecord(
                timestamp_ms=base + 3 * W, input_tokens=100, output_tokens=50
            )
        )
        result = _compute_time_pattern(records)
        assert result["has_time_pattern"] is True
        assert result["valley_window_rps"] == 0.0

    def test_time_pattern_two_bursts_with_idle_gap_detected(self):
        """回归: 两段突发 + 中间整段空闲时，非空桶只有 2 个但完整窗口足够.

        10:00 与 10:20 各 12 条请求，中间 3 个 5 分钟窗口整段空闲（0 RPS）。
        早期前置守卫 ``if len(buckets) < 3`` 只看非空桶（=2）就直接返回
        「无时间模式」，与紧随其后的「空闲窗口是真实观测值」注释矛盾：
        实际完整覆盖 10:00-10:20 共 4 个窗口（12, 0, 0, 0 条），峰谷差显著。
        """
        W = 300_000
        base = (1_700_000_000_000 // W) * W
        records = []
        for bucket in (0, 4):
            for i in range(12):
                records.append(
                    TrafficRecord(
                        timestamp_ms=base + bucket * W + i * 1000,
                        input_tokens=100,
                        output_tokens=50,
                    )
                )
        result = _compute_time_pattern(records)
        assert result["has_time_pattern"] is True
        assert result["valley_window_rps"] == 0.0
        assert result["peak_window_rps"] == pytest.approx(12 / 300.0)

    def test_time_pattern_insufficient_complete_windows_still_skipped(self):
        """对照: 完整窗口不足 3 个时仍不得报出时间模式（不因去掉守卫而放宽）."""
        W = 300_000
        base = (1_700_000_000_000 // W) * W
        records = []
        # 只有桶 0 是完整覆盖区间（桶 1 被末尾部分覆盖，不计入）
        for bucket in (0, 1):
            for i in range(12):
                records.append(
                    TrafficRecord(
                        timestamp_ms=base + bucket * W + i * 1000,
                        input_tokens=100,
                        output_tokens=50,
                    )
                )
        result = _compute_time_pattern(records)
        assert result["has_time_pattern"] is False
        assert result["peak_window_rps"] == 0.0
        assert result["valley_window_rps"] == 0.0

    def test_time_pattern_partial_bucket_not_valley(self):
        """验证: 首/末部分桶不被误判为谷值（改用绝对对齐 + 固定窗口时长后）.

        回归: 早期按「桶内真实跨度」归一化，末尾部分桶跨度极小会被低估成谷值，
        使均匀流量被误判为存在时间模式。
        """
        # 均匀分布 40 分钟，跨 8 个完整 5 分钟桶（无部分桶）
        records = [
            TrafficRecord(timestamp_ms=i * 30_000, input_tokens=100, output_tokens=50)
            for i in range(80)
        ]
        result = analyze_workload(records)
        # 均匀流量不应被识别为有明显时间模式
        assert result.has_time_pattern is False

    def test_time_pattern_uniform_across_boundary_not_detected(self):
        """回归: 均匀流量跨窗口边界且完整窗口不足 3 个时，不得误报时间模式.

        早期在「完整窗口 < 3」时回退到全部桶（含首/末部分桶）。均匀流量落在
        窗口边界附近时，首/末部分桶计数天然偏低，会被当成谷值，于是 peak 与
        valley 相差可达 10 倍，把**完全均匀**的流量误判为存在明显峰谷。
        """
        wm = 300_000
        n = 22
        lo = int(0.9 * wm)  # 起点落在 0 号桶靠后位置，制造两端的部分桶
        hi = int(3.1 * wm)
        step = (hi - lo) / (n - 1)
        records = [
            TrafficRecord(
                timestamp_ms=int(lo + i * step), input_tokens=100, output_tokens=50
            )
            for i in range(n)
        ]
        result = analyze_workload(records)
        assert result.has_time_pattern is False
        assert result.peak_window_rps == 0.0
        assert result.valley_window_rps == 0.0

    def test_time_pattern_low_volume_uniform_not_detected(self):
        """回归: 低量均匀流量的整窗口计数差（最多 1 条）不得被误判为峰谷.

        均匀间隔的请求按整窗口分桶时，各桶计数最多相差 1 条（取整误差）。
        当流量很低时，这 1 条差异会占均值很大比例（如 1 条 vs 2 条 → 相对差
        100%），使**完全均匀**的流量被误报为存在时间模式。绝对差小于 1 条记录
        的差异属分桶量化伪影，应判定为无时间模式。
        """
        # 20 条均匀分布在 1 小时（12 个 5 分钟窗口），各桶计数仅 1~2 条
        n = 20
        span = 3_600_000
        base = 1_700_000_000_000
        records = [
            TrafficRecord(
                timestamp_ms=base + int(i * span / (n - 1)),
                input_tokens=500,
                output_tokens=200,
            )
            for i in range(n)
        ]
        result = analyze_workload(records)
        assert result.has_time_pattern is False

    def test_prefix_reuse_high(self):
        """验证高 prefix 复用率."""
        # 所有请求都用同一个 prefix
        records = _make_records(100, prefix_ids=["shared-prefix"])
        result = analyze_workload(records)

        # 1 unique / 100 total_with_prefix = 0.99 reuse
        assert result.prefix_reuse_rate > 0.9
        assert result.requests_with_prefix == 100

    def test_prefix_reuse_low(self):
        """验证低 prefix 复用率."""
        # 每个请求用唯一 prefix
        records = []
        for i in range(100):
            records.append(
                TrafficRecord(
                    timestamp_ms=1719100800000 + i * 1000,
                    input_tokens=1000,
                    output_tokens=200,
                    prefix_id=f"unique-{i}",
                )
            )
        result = analyze_workload(records)
        # 100 unique / 100 total = 0.0 reuse rate
        assert result.prefix_reuse_rate == 0.0

    def test_prefix_reuse_none(self):
        """验证无 prefix 时."""
        records = _make_records(100, prefix_ids=None)
        result = analyze_workload(records)
        assert result.prefix_reuse_rate == 0.0
        assert result.requests_with_prefix == 0

    def test_workload_classification_prefill_heavy(self):
        """验证 prefill-heavy 分类."""
        records = _make_records(100, input_range=(5000, 10000), output_range=(100, 200))
        result = analyze_workload(records)
        assert result.is_prefill_heavy is True

    def test_workload_classification_decode_heavy(self):
        """验证 decode-heavy 分类."""
        records = _make_records(100, input_range=(100, 300), output_range=(1000, 3000))
        result = analyze_workload(records)
        assert result.is_prefill_heavy is False

    def test_latency_sensitive(self):
        """验证延迟敏感分类."""
        records = _make_records(100, priority="interactive")
        result = analyze_workload(records)
        assert result.is_latency_sensitive is True

        records = _make_records(100, priority="batch")
        result = analyze_workload(records)
        assert result.is_latency_sensitive is False

    def test_concurrency_estimation(self):
        """验证并发估算."""
        records = _make_records(200)
        result = analyze_workload(records)
        assert result.estimated_concurrency > 0

    def test_concurrency_uses_documented_per_token_serving_time(self):
        """验证: 并发估算可被公式复现——它由「单 token 服务时间」假设直接决定.

        该假设既决定报告里的 Estimated concurrency，也通过「并发 × 1.5」决定生产
        配置的 max_num_seqs，所以必须能从常量精确复现，否则文档与实现会漂移。
        """
        records = [
            TrafficRecord(
                timestamp_ms=1719100800000 + i * 1000,
                input_tokens=1000,
                output_tokens=100,
            )
            for i in range(10)
        ]
        result = analyze_workload(records)
        expected_s = (
            ASSUMED_DECODE_MS_PER_TOKEN * 100 + ASSUMED_PREFILL_MS_PER_TOKEN * 1000
        ) / 1000.0
        assert result.estimated_concurrency == pytest.approx(
            result.avg_rps * expected_s, rel=1e-9
        )
        # 文档与报告对外承诺的就是这两个数值，改动需同步报告与文档
        assert ASSUMED_DECODE_MS_PER_TOKEN == 20.0
        assert ASSUMED_PREFILL_MS_PER_TOKEN == 0.5

    def test_empty_records_raises(self):
        """验证空记录报错."""
        with pytest.raises(ValueError):
            analyze_workload([])


class TestDegenerateInputs:
    """退化输入分支：空数据 / 零时长等极端输入不崩溃且语义合理."""

    def test_empty_helpers_return_zero(self):
        """空数据时各内部辅助函数应返回中性值."""
        assert _percentile([], 50) == 0.0
        assert _max_window_rps([], 60_000) == 0.0
        assert _compute_rps([]) == {
            "avg_rps": 0.0,
            "peak_rps": 0.0,
            "burst_ratio": 1.0,
        }
        assert _compute_time_pattern([]) == {
            "has_time_pattern": False,
            "peak_window_rps": 0.0,
            "valley_window_rps": 0.0,
        }

    def test_all_same_timestamp_zero_duration(self):
        """全部记录同时间戳（跨度为 0）时不得除零，退化为逐条计数.

        duration_s <= 0 分支把 avg/peak 都置为记录数（等效 1 秒口径），
        burst_ratio 为 1（无突发证据）。
        """
        records = [
            TrafficRecord(timestamp_ms=1719100800000, input_tokens=100, output_tokens=50)
            for _ in range(10)
        ]
        result = _compute_rps(records)
        assert result["avg_rps"] == 10.0
        assert result["peak_rps"] == 10.0
        assert result["burst_ratio"] == 1.0

    def test_same_timestamp_full_analysis(self):
        """同时间戳流量走完整 analyze_workload 不崩溃且各字段有界."""
        records = [
            TrafficRecord(timestamp_ms=1719100800000, input_tokens=100, output_tokens=50)
            for _ in range(10)
        ]
        result = analyze_workload(records)
        assert result.avg_rps == 10.0
        assert result.burst_ratio == 1.0
        assert result.has_time_pattern is False

    def test_sub_second_span_is_not_treated_as_measured_rps(self):
        """回归: 毫秒级跨度会把 2 条请求算成 2000 rps.

        跨度 1ms 的 trace 按实测折算得到 2000 RPS，plan 会把所有组合判成
        「TTFT 超 SLO」，最终报「无法生成任何可行部署方案，请加卡/换池」——真正
        的原因只是 trace 太短、RPS 无法测量。跨度不足 1 秒时应与零跨度同样退化
        为「记录数 / 1 秒」并打上 rps_span_unknown。
        """
        two_ms = [
            TrafficRecord(
                timestamp_ms=1719100800000 + i, input_tokens=100, output_tokens=50
            )
            for i in range(2)
        ]
        summary = analyze_workload(two_ms)
        assert summary.avg_rps == 2.0  # 不是 2000.0
        assert summary.peak_rps == 2.0
        assert summary.burst_ratio == 1.0
        assert summary.rps_span_unknown is True

        # 跨度刚好 1 秒：可测量，按实测折算（2 条 / 1 s = 2 rps）且不标记
        one_s = [
            TrafficRecord(
                timestamp_ms=1719100800000 + i * 1000,
                input_tokens=100,
                output_tokens=50,
            )
            for i in range(2)
        ]
        measured = analyze_workload(one_s)
        assert measured.avg_rps == 2.0
        assert measured.rps_span_unknown is False

    def test_zero_span_marks_rps_as_assumed(self):
        """观测跨度为 0 时 RPS 是「记录数 / 1 秒」假设值，必须标记 rps_span_unknown.

        该标记驱动报告里的 ⚠️ 声明：没有它，10 条同刻请求会被当作实测 10 rps，
        真实跨度更长时容量/成本被严重高估。
        """
        same_ts = [
            TrafficRecord(timestamp_ms=1719100800000, input_tokens=100, output_tokens=50)
            for _ in range(10)
        ]
        assert analyze_workload(same_ts).rps_span_unknown is True

        # 单条记录同样没有可测量的跨度
        single = [TrafficRecord(timestamp_ms=1719100800000, input_tokens=100, output_tokens=50)]
        assert analyze_workload(single).rps_span_unknown is True

        # 有任何正跨度时 RPS 是实测值，不得误报
        spread = [
            TrafficRecord(timestamp_ms=1719100800000 + i * 60_000, input_tokens=100, output_tokens=50)
            for i in range(10)
        ]
        assert analyze_workload(spread).rps_span_unknown is False

    def test_time_pattern_exact_half_mean_boundary_stays_false(self):
        """回归: 峰谷差恰好等于均值 50% 的边界不得因浮点噪声误报时间模式.

        3 个完整 300s 桶内计数为 (5, 5, 8)：peak-valley=3/300，
        mean*0.5=(18/300/3)*0.5=3/300，数学上只是「等于」而非「超过」50%；
        但 8/300-5/300 与 (18/300)/6 的浮点表示相差一个 ULP，严格 `>` 会误判。
        """
        base = 1719100800000  # 恰好对齐 300s 窗口边界
        records = []
        for bucket, count in enumerate((5, 5, 8)):
            for i in range(count):
                records.append(
                    TrafficRecord(
                        timestamp_ms=base + bucket * 300_000 + i * 1000,
                        input_tokens=100,
                        output_tokens=50,
                    )
                )
        # 下个窗口起点的一条记录用于把 max_ts 推到第三桶完整结束处（该桶本身不完整）
        records.append(
            TrafficRecord(timestamp_ms=base + 900_000, input_tokens=100, output_tokens=50)
        )
        result = _compute_time_pattern(records)
        assert result["peak_window_rps"] == pytest.approx(8 / 300.0)
        assert result["valley_window_rps"] == pytest.approx(5 / 300.0)
        assert result["has_time_pattern"] is False

        # 对照：把峰值提高到 (5, 5, 9)，峰谷差真实超过阈值 50%，必须判为有时间模式
        above = [
            record
            for record in records
            if record.timestamp_ms < base + 2 * 300_000
            or record.timestamp_ms >= base + 900_000
        ]
        above.extend(
            TrafficRecord(
                timestamp_ms=base + 2 * 300_000 + i * 1000,
                input_tokens=100,
                output_tokens=50,
            )
            for i in range(9)
        )
        assert _compute_time_pattern(above)["has_time_pattern"] is True

    def test_time_pattern_below_min_records(self):
        """记录数不足 10 时不检测时间模式，峰谷值归零."""
        records = [
            TrafficRecord(timestamp_ms=1719100800000 + i * 1000, input_tokens=100, output_tokens=50)
            for i in range(5)
        ]
        assert _compute_time_pattern(records)["has_time_pattern"] is False

    def test_percentile_interpolation(self):
        """百分位插值：单元素与两元素边界的线性插值正确."""
        assert _percentile([5.0], 50) == 5.0
        assert _percentile([0.0, 10.0], 50) == 5.0
        assert _percentile([0.0, 10.0], 100) == 10.0

    def test_peak_concurrency_uses_peak_rps(self):
        """回归: 峰值并发与平均并发同一公式，只是把 avg_rps 换成 peak_rps.

        延迟/SLO 判定按峰值并发估算（SLO 覆盖峰值时刻的请求），而容量余量
        本来就按 peak_rps 算；两处口径必须同源，否则突发流量的 TTFT 会被
        低估 burst_ratio 倍，「峰值必然超 SLO」的方案会以「在 SLO 内」被推荐。
        """
        base = 1719100800000
        # 前 10 秒打完 100 条，最后一条把跨度拉到 ~20 分钟：avg 低、60s 窗峰值高
        records = [
            TrafficRecord(timestamp_ms=base + i * 100, input_tokens=1000, output_tokens=100)
            for i in range(100)
        ]
        records.append(
            TrafficRecord(timestamp_ms=base + 1_190_000, input_tokens=1000, output_tokens=100)
        )
        result = analyze_workload(records)
        processing_s = (
            ASSUMED_DECODE_MS_PER_TOKEN * 100 + ASSUMED_PREFILL_MS_PER_TOKEN * 1000
        ) / 1000.0

        assert result.peak_concurrency == pytest.approx(
            result.peak_rps * processing_s, rel=1e-9
        )
        assert result.estimated_concurrency == pytest.approx(
            result.avg_rps * processing_s, rel=1e-9
        )
        # 突发形态下峰值并发必须明显高于平均并发
        assert result.peak_concurrency > result.estimated_concurrency * 1.5

    def test_uniform_traffic_peak_and_average_concurrency_agree(self):
        """对照: 峰值并发不得低于平均并发（否则 SLO 判定会被放松）."""
        for records in (_make_records(200), _make_records(50)):
            result = analyze_workload(records)
            assert result.peak_concurrency >= result.estimated_concurrency
