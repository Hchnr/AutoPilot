"""Reconciler 决策引擎测试."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from autopilot.models import DeploymentPlan, ReconcileResult
from autopilot.models.slo import SloConstraints
from autopilot.models.telemetry import TelemetryRecord
from autopilot.orchestrator import _atomic_write_text
from autopilot.planner.candidate_generator import MIN_MAX_NUM_SEQS
from autopilot.reconciler.analyzer import analyze_telemetry
from autopilot.reconciler.decision_engine import (
    KV_CACHE_HIGH_THRESHOLD,
    decide_actions,
    is_error_rate_elevated,
)
from autopilot.reconciler.safeguards import SafeguardEngine
from autopilot.reconciler.state import (
    STATE_IGNORED_DUPLICATE_KEY,
    STATE_IGNORED_INVALID_WINDOW,
    STATE_IGNORED_MISSING_FIELD,
    STATE_IGNORED_NOT_A_DICT,
    STATE_IGNORED_UNREADABLE,
    StateSnapshot,
    load_last_action_window,
    load_state,
    save_last_action_window,
    window_index,
)
from autopilot.reporter.reconcile_reporter import generate_reconcile_report

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")


@pytest.fixture
def current_plan():
    return DeploymentPlan(
        gpu_pool="h800",
        gpu_type="H800-80GB",
        backend="vllm",
        replicas=2,
        tensor_parallel=4,
        pipeline_parallel=1,
        precision="bf16",
        kv_cache_dtype="auto",
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
    )


def _build_plan(precision: str, kv_cache_dtype: str) -> DeploymentPlan:
    """构造指定权重精度/KV dtype 的计划，用于 KV 切换判定测试."""
    return DeploymentPlan(
        gpu_pool="h800",
        gpu_type="H800-80GB",
        backend="vllm",
        replicas=2,
        tensor_parallel=4,
        pipeline_parallel=1,
        precision=precision,
        kv_cache_dtype=kv_cache_dtype,
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
    )


def _make_telemetry(
    count: int = 5,
    ttft: float = 500,
    itl: float = 30,
    gpu_util: float = 0.6,
    kv_util: float = 0.7,
    oom: int = 0,
) -> list[TelemetryRecord]:
    """生成 telemetry 数据."""
    return [
        TelemetryRecord(
            timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
            request_rate=10.0,
            queue_depth=5,
            p95_ttft_ms=ttft,
            p95_itl_ms=itl,
            gpu_utilization=gpu_util,
            kv_cache_utilization=kv_util,
            oom_count=oom,
            error_rate=0.001,
        )
        for i in range(count)
    ]


def _make_growing_queue_telemetry(
    ttft: float = 920, count: int = 5, kv: float = 0.7
) -> list[TelemetryRecord]:
    """生成队列深度持续增长且 TTFT 违反的 telemetry（触发扩容分支）."""
    return [
        TelemetryRecord(
            timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
            request_rate=10.0,
            queue_depth=qd,
            p95_ttft_ms=ttft,
            p95_itl_ms=30,
            gpu_utilization=0.85,
            kv_cache_utilization=kv,
            error_rate=0.001,
        )
        for i, qd in enumerate(range(2, 2 + count * 6, 6))
    ]


class TestReconciler:
    """Reconcile 决策引擎测试集."""

    def test_slo_violation_triggers_action(self, current_plan):
        """验证: 连续多窗口 SLO 违反触发操作."""
        telemetry = _make_telemetry(count=5, ttft=920)  # 全部超过 800ms SLO
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) > 0
        assert actions[0].action in ["scale_replicas", "adjust_max_num_seqs"]

    def test_single_spike_no_action(self, current_plan):
        """验证: 单窗口波动不触发操作."""
        # 只有最后一个窗口违反
        telemetry = _make_telemetry(count=4, ttft=500)
        telemetry.append(
            TelemetryRecord(
                timestamp="2026-06-20T10:20:00Z",
                request_rate=10.0,
                queue_depth=5,
                p95_ttft_ms=920,
                p95_itl_ms=30,
                gpu_utilization=0.6,
                kv_cache_utilization=0.7,
            )
        )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 0

    def test_low_gpu_util_not_immediate_scale_down(self, current_plan):
        """验证: 缩容比扩容更保守（需要更多窗口）."""
        # 只有3个窗口低利用率 → 不应缩容（需要5个）
        telemetry = _make_telemetry(count=3, gpu_util=0.15)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        # 应该没有缩容操作
        scale_downs = [
            a
            for a in actions
            if a.action == "scale_replicas" and a.to_value < current_plan.replicas
        ]
        assert len(scale_downs) == 0

    def test_sustained_low_util_scales_down(self, current_plan):
        """验证: 持续低利用率触发缩容."""
        telemetry = _make_telemetry(count=6, gpu_util=0.15)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        scale_downs = [
            a
            for a in actions
            if a.action == "scale_replicas" and a.to_value < current_plan.replicas
        ]
        assert len(scale_downs) > 0

    def test_oom_triggers_reduction(self, current_plan):
        """验证: OOM 触发 max_num_seqs 降低."""
        telemetry = _make_telemetry(count=3, oom=2)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) > 0
        assert actions[0].action == "adjust_max_num_seqs"
        assert actions[0].to_value < current_plan.max_num_seqs

    def test_kv_cache_critical_triggers_action(self, current_plan):
        """验证: KV cache 过高触发调整."""
        telemetry = _make_telemetry(count=5, kv_util=0.96)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) > 0

    def test_kv_critical_uses_latest_window_not_history_average(self, current_plan):
        """回归: KV 从 55% 爬到 98% 时均值只有 62%，临界判定必须看当下窗口.

        旧实现拿全窗口均值比 0.95：末窗已 98%，CLI 仍输出「无需调整：当前部署在
        可接受范围内」，而同一份报告同屏印着 `KV cache utilization: max=98%`——
        下一个窗口就可能 OOM，读者只会认为系统漏判。
        """
        telemetry = _make_telemetry(count=5, kv_util=0.55)
        telemetry.append(
            TelemetryRecord(
                timestamp="2026-06-20T10:25:00Z",
                request_rate=10.0,
                queue_depth=5,
                p95_ttft_ms=600,
                p95_itl_ms=30,
                gpu_utilization=0.6,
                kv_cache_utilization=0.98,
                error_rate=0.001,
            )
        )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert [a.action for a in actions] == ["adjust_max_num_seqs"]
        assert "98% in the latest window" in actions[0].reason
        assert actions[0].to_value < current_plan.max_num_seqs

    def test_kv_spike_in_older_window_does_not_raise_alarm_now(self, current_plan):
        """对照: 不回退成「任一历史窗口爆过就永远告警」——只认最近窗口."""
        telemetry = _make_telemetry(count=5, kv_util=0.55)
        telemetry.insert(
            0,
            TelemetryRecord(
                timestamp="2026-06-20T09:55:00Z",
                request_rate=10.0,
                queue_depth=5,
                p95_ttft_ms=600,
                p95_itl_ms=30,
                gpu_utilization=0.6,
                kv_cache_utilization=0.98,
                error_rate=0.001,
            ),
        )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert actions == []

    def test_healthy_system_no_action(self, current_plan):
        """验证: 正常运行不产生操作."""
        telemetry = _make_telemetry(
            count=5, ttft=500, itl=30, gpu_util=0.6, kv_util=0.7
        )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 0

    def test_action_has_required_fields(self, current_plan):
        """验证: 操作包含必需字段."""
        telemetry = _make_telemetry(count=5, ttft=920)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        for action in actions:
            assert action.action != ""
            assert action.reason != ""
            assert 0 < action.confidence <= 1.0
            assert action.risk_level in ["low", "medium", "high"]

    def test_empty_telemetry(self, current_plan):
        """验证: 空 telemetry 不崩溃."""
        analysis = analyze_telemetry([])
        actions = decide_actions(current_plan, [], analysis)
        assert actions == []

    def test_exactly_two_windows_no_action(self, current_plan):
        """验证: 恰好 2 个窗口违反（未达 3 窗口阈值）不触发操作."""
        telemetry = _make_telemetry(count=2, ttft=920)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 0

    def test_exactly_three_windows_triggers(self, current_plan):
        """验证: 恰好 3 个连续窗口违反触发操作."""
        telemetry = _make_telemetry(count=3, ttft=920)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) > 0

    def test_ttft_exactly_at_slo_not_violation(self, current_plan):
        """验证: TTFT 恰好等于 SLO 800ms 不算违反（严格 >，与 docs「超过」措辞一致）."""
        telemetry = _make_telemetry(count=5, ttft=800)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 0

    def test_latency_slo_float_error_boundary_not_violation(self, current_plan):
        """回归: 观测延迟落在 SLO 浮点误差带内时不得判成延迟违反.

        上游 percentile 聚合可能给出 800.0000000000001 / 45.00000000000001，
        报告两位小数打印仍是 800ms / 45ms，与阈值完全相同；旧实现严格 ``>``
        会把连续 3 窗判成违反并触发降批/扩容，与规划器 ``_within_limit`` 的
        容差口径分叉。
        """
        edge = _make_telemetry(
            count=3, ttft=800.0000000000001, itl=45.00000000000001
        )
        edge_analysis = analyze_telemetry(edge)
        assert decide_actions(current_plan, edge, edge_analysis) == []
        assert "pending_ttft_violations" not in edge_analysis
        assert "pending_itl_violations" not in edge_analysis
        # 对照: 明确越线时两条信号仍各自触发操作
        ctrl_ttft = _make_telemetry(count=3, ttft=800.001)
        ttft_actions = decide_actions(
            current_plan, ctrl_ttft, analyze_telemetry(ctrl_ttft)
        )
        assert len(ttft_actions) == 1
        assert "TTFT SLO violated" in ttft_actions[0].reason
        ctrl_itl = _make_telemetry(count=3, itl=45.001)
        itl_actions = decide_actions(
            current_plan, ctrl_itl, analyze_telemetry(ctrl_itl)
        )
        assert len(itl_actions) == 1
        assert "ITL SLO violated" in itl_actions[0].reason

    def test_four_windows_low_util_no_scale_down(self, current_plan):
        """验证: 4 个窗口低利用率（未达 5 窗口阈值）不触发缩容."""
        telemetry = _make_telemetry(count=4, gpu_util=0.15)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        scale_downs = [
            a
            for a in actions
            if a.action == "scale_replicas" and a.to_value < current_plan.replicas
        ]
        assert len(scale_downs) == 0

    def test_five_windows_low_util_triggers_scale_down(self, current_plan):
        """验证: 恰好 5 个窗口低利用率触发缩容."""
        telemetry = _make_telemetry(count=5, gpu_util=0.15)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        scale_downs = [
            a
            for a in actions
            if a.action == "scale_replicas" and a.to_value < current_plan.replicas
        ]
        assert len(scale_downs) > 0

    def test_low_util_exactly_at_threshold_not_counted(self, current_plan):
        """验证: GPU 利用率恰好等于阈值 0.25 不算「低于」（严格 <，与 docs 措辞一致）."""
        telemetry = _make_telemetry(count=5, gpu_util=0.25)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        scale_downs = [
            a
            for a in actions
            if a.action == "scale_replicas" and a.to_value < current_plan.replicas
        ]
        assert len(scale_downs) == 0

    def test_interrupted_violation_resets_counter(self, current_plan):
        """验证: 中间插入正常窗口会重置连续计数."""
        # 2 个违反 + 1 个正常 + 2 个违反 = 不触发（最长连续仅 2）
        telemetry = [
            *_make_telemetry(count=2, ttft=920),
            TelemetryRecord(
                timestamp="2026-06-20T10:10:00Z",
                request_rate=10.0,
                queue_depth=5,
                p95_ttft_ms=500,
                p95_itl_ms=30,  # 正常
                gpu_utilization=0.6,
                kv_cache_utilization=0.7,
            ),
            *[
                TelemetryRecord(
                    timestamp=f"2026-06-20T10:{15 + i * 5}:00Z",
                    request_rate=10.0,
                    queue_depth=5,
                    p95_ttft_ms=920,
                    p95_itl_ms=30,
                    gpu_utilization=0.6,
                    kv_cache_utilization=0.7,
                )
                for i in range(2)
            ],
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 0

    def test_doc_antioscillation_sequence_action_matches_mapping(self, current_plan):
        """回归: docs/closed-loop-control.md 的防震荡示例须与操作映射一致.

        示例序列 850/920/780/900/950/880 在第 6 个窗口触发操作。文档曾错误
        写成 `scale_replicas +1`，但队列深度平稳且 max_num_seqs=64>32，按
        「操作映射」应走 `adjust_max_num_seqs` 分支（扩容仅在队列持续增长或
        并发已达下限时发生）。此用例把文档示例钉死，避免文档与代码再次漂移。
        """
        seq = [850, 920, 780, 900, 950, 880]
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=15.0,
                queue_depth=10,  # 队列平稳
                p95_ttft_ms=ttft,
                p95_itl_ms=30,
                gpu_utilization=0.7,
                kv_cache_utilization=0.6,
            )
            for i, ttft in enumerate(seq)
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "adjust_max_num_seqs"
        assert actions[0].to_value < actions[0].from_value

    def test_doc_antioscillation_windows_1_to_5_no_action(self, current_plan):
        """回归: 示例前 5 个窗口（含 2 窗口违反后中断重置）均不触发操作."""
        seq = [850, 920, 780, 900, 950]
        for i in range(1, len(seq) + 1):
            telemetry = [
                TelemetryRecord(
                    timestamp=f"2026-06-20T10:{j * 5:02d}:00Z",
                    request_rate=15.0,
                    queue_depth=10,
                    p95_ttft_ms=seq[j],
                    p95_itl_ms=30,
                    gpu_utilization=0.7,
                    kv_cache_utilization=0.6,
                )
                for j in range(i)
            ]
            actions = decide_actions(
                current_plan, telemetry, analyze_telemetry(telemetry)
            )
            assert actions == [], f"窗口 {i} 不应触发操作"


class TestQueueDepthTrend:
    """队列深度趋势对决策的影响."""
    def test_ttft_violation_with_growing_queue_scales_up(self, current_plan):
        """验证: TTFT 违反且队列持续增长时，优先扩容而非降并发."""
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=qd,
                p95_ttft_ms=920,
                p95_itl_ms=30,
                gpu_utilization=0.85,
                kv_cache_utilization=0.7,
            )
            for i, qd in enumerate([4, 10, 18, 26, 34])
        ]
        analysis = analyze_telemetry(telemetry)
        assert analysis["queue_depth"]["trend"] == "increasing"
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == current_plan.replicas + 1

    def test_ttft_violation_flat_queue_reduces_concurrency(self, current_plan):
        """验证: 队列平稳时 TTFT 违反走降并发分支."""
        telemetry = _make_telemetry(count=5, ttft=920)
        analysis = analyze_telemetry(telemetry)
        assert analysis["queue_depth"]["trend"] == "stable"
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "adjust_max_num_seqs"

    def test_queue_rising_from_zero_is_increasing(self, current_plan):
        """验证: 队列从 0 基线开始增长也应判为上升（而非误判 stable）.

        回归: 此前 first_half==0 时比值被强制为 1.0，把「从零积压」误判为
        stable，导致 TTFT 违反时错误地走降并发而非扩容。
        """
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=qd,
                p95_ttft_ms=920,
                p95_itl_ms=30,
                gpu_utilization=0.85,
                kv_cache_utilization=0.7,
            )
            for i, qd in enumerate([0, 0, 6, 18, 30])
        ]
        analysis = analyze_telemetry(telemetry)
        assert analysis["queue_depth"]["trend"] == "increasing"
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"

    def test_trend_all_zero_is_stable(self):
        """验证: 全零序列（无积压）判为 stable."""
        from autopilot.reconciler.analyzer import _trend

        assert _trend([0.0, 0.0, 0.0, 0.0, 0.0]) == "stable"

    def test_trend_unknown_below_three_samples(self):
        """回归: 样本不足 3 个时趋势应为 unknown，而不是谎报 stable.

        1 个窗口切不出前后两段，2 个窗口各段只有 1 个点，任何抖动都会被读成趋势。
        """
        from autopilot.reconciler.analyzer import _trend

        assert _trend([100.0]) == "unknown"
        assert _trend([100.0, 200.0]) == "unknown"
        assert _trend([100.0, 200.0, 300.0]) == "increasing"

    def test_trend_boundary_ratio_float_error_is_stable(self):
        """回归: 前后半段均值比的浮点误差不得把恰在阈值的比例伪判为趋势.

        n=5 时前半取 [1.0, 3.0]（均值 2.0），后半为 [0.9, 1.0, 5.0]（均值
        2.3），数学精确比 23/20 = 1.15（严格 > 不触发），但浮点求和/除法算出
        1.1500000000000001，直接比较会伪判 increasing——而 trend 会被决策
        引擎消费（队列递增会改变扩容出口）。0.85 侧当前无伪触发实例，同测
        锁定等值 stable 语义。
        """
        from autopilot.reconciler.analyzer import _trend

        increasing_ratio = [1.0, 3.0, 0.9, 1.0, 5.0]
        assert _trend(increasing_ratio) == "stable"
        assert _trend([20.0, 20.0, 17.0, 17.0, 17.0]) == "stable"

    def test_analysis_marks_trend_unknown_when_windows_insufficient(self):
        """回归: 1-2 个窗口的分析结果里趋势字段不应出现 stable."""
        telemetry = _make_telemetry(count=2, ttft=900)
        analysis = analyze_telemetry(telemetry)
        assert analysis["windows"] == 2
        for key in ("ttft", "itl", "queue_depth"):
            assert analysis[key]["trend"] == "unknown"


class TestDecisionPriority:
    """决策优先级与 SLO 同源测试集."""

    def test_itl_violation_low_gpu_reduces_batch(self, current_plan):
        """验证: ITL 违反且 GPU 未饱和时，降低并发以拉低 per-token 延迟."""
        telemetry = _make_telemetry(count=3, itl=90, gpu_util=0.6)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "adjust_max_num_seqs"
        assert actions[0].to_value < current_plan.max_num_seqs

    def test_itl_violation_high_gpu_scales_up(self, current_plan):
        """验证: ITL 违反且 GPU 接近饱和(>0.9)时，扩容而非降并发."""
        telemetry = _make_telemetry(count=3, itl=90, gpu_util=0.95)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == current_plan.replicas + 1

    def test_itl_violation_stale_gpu_spike_does_not_force_scale_up(self, current_plan):
        """回归: 历史窗口的一次 GPU 尖峰不应把「降批次」分支永久关掉.

        8 个窗口里只有第 1 个窗口 GPU 到 95%（例如扩容前的预热突发），
        其余窗口与最后 3 个违反 ITL 的窗口 GPU 都是 45%。按全程 max 判定会得出
        「算力饱和 → 扩容」，副本 1→2 成本翻倍，却治不了批内排队造成的
        per-token 延迟；按违反窗口判定则应降 max_num_seqs。
        """
        telemetry = _make_telemetry(count=8, itl=30, gpu_util=0.45)
        telemetry[0] = telemetry[0].model_copy(update={"gpu_utilization": 0.95})
        for i in range(5, 8):
            telemetry[i] = telemetry[i].model_copy(update={"p95_itl_ms": 90})
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "adjust_max_num_seqs"
        assert actions[0].to_value < current_plan.max_num_seqs

    def test_itl_violation_gpu_high_inside_streak_scales_up(self, current_plan):
        """回归: 违反窗口内 GPU 接近饱和时仍应扩容（判据范围只看违反窗口）."""
        telemetry = _make_telemetry(count=8, itl=30, gpu_util=0.45)
        for i in range(5, 8):
            telemetry[i] = telemetry[i].model_copy(
                update={"p95_itl_ms": 90, "gpu_utilization": 0.95}
            )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == current_plan.replicas + 1

    def test_itl_violation_batch_at_floor_scales_up(self, current_plan):
        """回归: ITL 违反、GPU 未饱和但并发已达下限(max_num_seqs ≤ 32)时应扩容.

        docs/closed-loop-control.md 的操作映射曾只写「GPU util > 0.9 扩容，
        否则降 max_num_seqs」，遗漏了「不可降并发」这一条件。当 max_num_seqs
        已在 32 及以下时无法再降并发，必须改为扩容，否则会产出空操作。
        """
        plan = current_plan.model_copy(update={"max_num_seqs": 16})
        telemetry = _make_telemetry(count=3, itl=90, gpu_util=0.6)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == plan.replicas + 1

    def test_oom_takes_priority_over_ttft(self, current_plan):
        """OOM 与 TTFT 违反同时存在时，应走 OOM 的激进分支（优先级最高）."""
        telemetry = _make_telemetry(count=5, ttft=920, oom=1)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        action = actions[0]
        assert action.action == "adjust_max_num_seqs"
        # OOM 分支为 ×0.6，TTFT 分支为 -32
        assert action.to_value == max(int(current_plan.max_num_seqs * 0.6), MIN_MAX_NUM_SEQS)
        assert action.confidence == 0.95

    def test_oom_priority_over_kv_critical(self, current_plan):
        """OOM 与 KV 临界同时存在时，OOM 优先."""
        telemetry = _make_telemetry(count=5, kv_util=0.96, oom=3)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].to_value == max(int(current_plan.max_num_seqs * 0.6), MIN_MAX_NUM_SEQS)

    def test_slo_threshold_from_constraints(self, current_plan):
        """自定义 SLO 约束应改变 TTFT 触发阈值."""
        # TTFT=600 超过自定义 500ms SLO，但在默认 800ms 下不触发
        telemetry = _make_telemetry(count=3, ttft=600)
        analysis = analyze_telemetry(telemetry)

        default_actions = decide_actions(current_plan, telemetry, analysis)
        assert len(default_actions) == 0

        strict = SloConstraints(p95_ttft_ms=500, p95_itl_ms=45)
        strict_actions = decide_actions(
            current_plan, telemetry, analysis, constraints=strict
        )
        assert len(strict_actions) == 1

    def test_safeguard_cooldown_blocks_cycle(self, current_plan):
        """冷却期内不应产生任何操作."""
        telemetry = _make_telemetry(count=5, ttft=920)
        analysis = analyze_telemetry(telemetry)
        # 上次操作窗口 = 当前窗口（相距 0 < cooldown 3）
        guard = SafeguardEngine(
            cooldown_windows=3, last_action_window=100, current_window=100
        )
        actions = decide_actions(
            current_plan, telemetry, analysis, safeguard=guard
        )
        assert actions == []

    def test_kv_cache_dtype_medium_risk(self, current_plan):
        """KV cache dtype 切换应被标记为中风险（单一来源）."""
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "change_kv_cache_dtype"
        assert actions[0].risk_level == "medium"
        assert actions[0].requires_restart is True

    def test_kv_critical_noop_not_emitted(self):
        """验证: max_num_seqs 已很低时 KV 临界不产生空操作(不占用冷却窗口)."""
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=2,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="bf16",
            kv_cache_dtype="auto",
            max_num_seqs=16,  # 0.75*16=12 -> 被下限抬回 16 = 无变化
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        telemetry = _make_telemetry(count=1, kv_util=0.98)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        # KV 临界本应产出 adjust_max_num_seqs，但无法真正降低 → 不应产生空操作
        assert all(a.action != "adjust_max_num_seqs" or a.to_value < a.from_value
                   for a in actions)

    def test_oom_noop_not_emitted(self):
        """验证: max_num_seqs 已很低时 OOM 不产生空操作/反增并发的操作."""
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=2,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="bf16",
            kv_cache_dtype="auto",
            max_num_seqs=MIN_MAX_NUM_SEQS,  # 0.6*16=9 -> 被下限抬回 16 = 无变化
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        telemetry = _make_telemetry(count=1, oom=3)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        # OOM 本应降低 max_num_seqs，但无法真正降低 → 不得产出无效/反增操作
        assert all(
            a.action != "adjust_max_num_seqs" or a.to_value < a.from_value
            for a in actions
        )

    def test_oom_at_floor_escalates_kv_switch(self):
        """回归: OOM 且并发已在下限时，须升级为降 KV 精度（不能静默无操作）.

        此前该情况返回空操作，报告会把「正在发生 OOM」误报为「部署健康」。
        """
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="bf16",  # auto KV → bf16 (2B)，切 fp8 可省一半
            kv_cache_dtype="auto",
            max_num_seqs=8,
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        telemetry = _make_telemetry(count=3, oom=2)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "change_kv_cache_dtype"
        assert actions[0].to_value == "fp8"

    def test_quality_constraint_reroutes_floor_relief_to_pool_switch(self):
        """回归: 质量约束拒绝 fp8 时，并发下限的显存兜底须降级为换池而非切 dtype.

        OOM / KV 临界 + 并发在下限时，兜底链依次是切 fp8 → 换池。plan 侧 0.999
        约束下永远不会推荐 fp8 方案；此前 _memory_relief_action 无视同一约束把
        dtype 切到 fp8——替用户接受他已显式拒绝的质量损失。修复后跳过 dtype 切换
        直接落到换池兜底（缓解手段换一档，兜底链不断），reason 披露被约束拦下。
        """
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="bf16",  # auto KV → bf16 (2B)，本可切 fp8
            kv_cache_dtype="auto",
            max_num_seqs=MIN_MAX_NUM_SEQS,
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        constraints = SloConstraints(minimum_quality_retention=0.999)
        # KV 临界触发路径
        telemetry = _make_telemetry(count=1, kv_util=0.97)
        actions = decide_actions(
            plan, telemetry, analyze_telemetry(telemetry), constraints=constraints
        )
        assert len(actions) == 1
        assert actions[0].action == "change_gpu_pool"
        assert actions[0].to_value == ""
        assert "minimum_quality_retention" in actions[0].reason
        assert "blocked by the declared minimum_quality_retention" in actions[0].reason
        # OOM 触发路径同样降级
        telemetry_oom = _make_telemetry(count=3, oom=2)
        actions_oom = decide_actions(
            plan, telemetry_oom, analyze_telemetry(telemetry_oom), constraints=constraints
        )
        assert len(actions_oom) == 1
        assert actions_oom[0].action == "change_gpu_pool"
        assert "minimum_quality_retention" in actions_oom[0].reason
        # 约束不高于 fp8 保持率时照常切 dtype（放行边界不受影响）
        relaxed = SloConstraints(minimum_quality_retention=0.99)
        actions_ok = decide_actions(
            plan, telemetry, analyze_telemetry(telemetry), constraints=relaxed
        )
        assert actions_ok[0].action == "change_kv_cache_dtype"

    def test_floor_relief_quality_gate_includes_weight_precision(self):
        """回归: 并发下限的显存兜底切 KV 时，质量门禁同样须计入权重精度损失.

        fp8 权重 + fp16 KV 的方案自身质量保持率 0.995 合法，但兜底切到 fp8 KV
        后合并保持率变为 0.99301 < 0.995。此前只比较 KV 单项 0.998，误放行并
        产出违反 minimum_quality_retention 的切换；修复后应降级到换池兜底。
        """
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="fp8",
            kv_cache_dtype="fp16",
            max_num_seqs=MIN_MAX_NUM_SEQS,
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        constraints = SloConstraints(minimum_quality_retention=0.995)
        telemetry = _make_telemetry(count=1, kv_util=0.97)
        actions = decide_actions(
            plan, telemetry, analyze_telemetry(telemetry), constraints=constraints
        )
        assert len(actions) == 1
        assert actions[0].action == "change_gpu_pool"
        assert "0.99301" in actions[0].reason
        # 对照: 约束低于合并保持率时仍可切 fp8 KV 缓解显存
        relaxed = SloConstraints(minimum_quality_retention=0.99)
        telemetry_ok = _make_telemetry(count=1, kv_util=0.97)
        actions_ok = decide_actions(
            plan, telemetry_ok, analyze_telemetry(telemetry_ok), constraints=relaxed
        )
        assert actions_ok[0].action == "change_kv_cache_dtype"
        assert actions_ok[0].to_value == "fp8"

    def test_oom_reduction_never_goes_below_planner_floor(self):
        """回归: OOM 降批量不得低于规划器下限 MIN_MAX_NUM_SEQS.

        此前 OOM 分支的下限硬编码为 8：plan 的 max_num_seqs=16（正是规划器下限）时
        会被建议 16 → 9。但规划器永远不会产出小于下限的配置（单副本吞吐过低，宁可
        换 TP/PP 或加卡），下一轮 plan 又回到 ≥16，于是 OOM→9→16→OOM 反复震荡；
        而同一引擎的 KV 临界分支在同样情形下会升级为降 KV 精度/换池。现在两个分支
        共用同一个下限，已在下限时直接升级缓解手段。
        """
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="bf16",  # auto KV → bf16（2B），切 fp8 可省一半
            kv_cache_dtype="auto",
            max_num_seqs=MIN_MAX_NUM_SEQS,
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        telemetry = _make_telemetry(count=1, oom=3)
        actions = decide_actions(plan, telemetry, analyze_telemetry(telemetry))
        assert len(actions) == 1
        assert actions[0].action == "change_kv_cache_dtype"
        assert actions[0].to_value == "fp8"

    def test_oom_at_floor_kv_already_fp8_escalates_pool_switch(self):
        """回归: OOM 且并发在下限、KV 已是 fp8 时，升级为换池建议（高风险）."""
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="fp8",  # auto KV → fp8，无法再降
            kv_cache_dtype="auto",
            max_num_seqs=8,
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        telemetry = _make_telemetry(count=3, oom=2)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "change_gpu_pool"
        assert actions[0].risk_level == "high"

    def test_pool_switch_reason_names_effective_kv_dtype(self):
        """回归: 换池建议的 reason 必须引用生效 KV dtype，而非恒称 fp8.

        进入换池分支的条件是「每元素占用不高于 fp8」，int8(1B)/int4(0.5B) 同样命中。
        此前 reason 硬编码「KV cache already fp8」，在 int4/int8 部署上会把当前
        dtype 说错，运维据此判断部署状态会被误导。
        """
        for kv, expected in (("int4", "int4"), ("int8", "int8")):
            plan = DeploymentPlan(
                gpu_pool="h800",
                gpu_type="H800-80GB",
                backend="vllm",
                replicas=1,
                tensor_parallel=1,
                pipeline_parallel=1,
                precision="int4",
                kv_cache_dtype=kv,
                max_num_seqs=8,
                max_num_batched_tokens=8192,
                enable_prefix_cache=True,
                enable_chunked_prefill=True,
            )
            telemetry = _make_telemetry(count=3, oom=2)
            actions = decide_actions(plan, telemetry, analyze_telemetry(telemetry))
            assert len(actions) == 1
            assert actions[0].action == "change_gpu_pool"
            assert f"({expected})" in actions[0].reason
            assert "already fp8" not in actions[0].reason

    def test_pool_switch_reason_effective_fp8_from_auto(self):
        """对照: fp8 权重 + auto KV 生效即为 fp8，reason 应显示 fp8."""
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="fp8",
            kv_cache_dtype="auto",
            max_num_seqs=8,
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        telemetry = _make_telemetry(count=3, oom=2)
        actions = decide_actions(plan, telemetry, analyze_telemetry(telemetry))
        assert actions[0].action == "change_gpu_pool"
        assert "(fp8)" in actions[0].reason

    def test_kv_critical_at_floor_escalates_kv_switch(self):
        """回归: KV 临界且并发在下限时，同样升级为降 KV 精度而非静默无操作."""
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="bf16",
            kv_cache_dtype="auto",
            max_num_seqs=16,  # 0.75*16=12 -> 被下限抬回 16 = 无变化
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        telemetry = _make_telemetry(count=1, kv_util=0.97)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "change_kv_cache_dtype"
        assert actions[0].to_value == "fp8"

    def test_oom_reduces_when_room(self, current_plan):
        """验证: 并发仍有下调空间时 OOM 产出激进降并发操作."""
        telemetry = _make_telemetry(count=1, oom=3)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "adjust_max_num_seqs"
        assert actions[0].to_value < actions[0].from_value
        assert actions[0].to_value == max(int(current_plan.max_num_seqs * 0.6), MIN_MAX_NUM_SEQS)

    def test_scale_up_within_gpu_budget(self, current_plan):
        """验证: GPU 预算充足时 SLO 违反走 scale_replicas 扩容."""
        telemetry = _make_growing_queue_telemetry(ttft=920)
        analysis = analyze_telemetry(telemetry)
        # current_plan: replicas=2, tp=4 → 8 GPU；上限 16 仍有空间
        constraints = SloConstraints(p95_ttft_ms=800, p95_itl_ms=45,
                                     maximum_gpu_count=16)
        actions = decide_actions(
            current_plan, telemetry, analysis, constraints=constraints
        )
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == current_plan.replicas + 1

    def test_scale_up_stops_at_pool_capacity_below_budget(self, current_plan):
        """回归: 池容量小于 GPU 预算时，扩容止步于池容量而不是预算.

        集群池只有 8 卡、SLO budget 16 时，2 副本 × TP4 已占满整池，旧实现仍
        建议扩到 3 副本 = 12 卡——集群上根本没有这些卡，建议无法执行。
        """
        plan = current_plan.model_copy(update={"gpu_pool_capacity": 8})
        telemetry = _make_growing_queue_telemetry(ttft=920, kv=0.3)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert actions[0].action == "change_tp"
        assert "pool capacity (8/8 GPUs used)" in actions[0].reason
        assert "GPU budget" not in actions[0].reason

    def test_scale_up_within_pool_capacity(self, current_plan):
        """验证: 池容量还有空卡时照常扩容，不被预算之外的口径拦住."""
        plan = current_plan.model_copy(update={"gpu_pool_capacity": 16})
        telemetry = _make_growing_queue_telemetry(ttft=920)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == plan.replicas + 1

    def test_scale_up_uses_budget_when_pool_capacity_is_larger(self, current_plan):
        """验证: 池容量大于预算时以预算为准，理由点明是预算限制."""
        plan = current_plan.model_copy(update={"gpu_pool_capacity": 64})
        telemetry = _make_growing_queue_telemetry(ttft=920, kv=0.3)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=8
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert actions[0].action == "change_tp"
        assert "GPU budget (8/8 GPUs used)" in actions[0].reason

    def test_scale_up_at_gpu_budget_escalates(self, current_plan):
        """验证: 已达 maximum_gpu_count 上限时不扩容，升级为高风险重配置建议."""
        telemetry = _make_growing_queue_telemetry(ttft=920, kv=0.3)
        analysis = analyze_telemetry(telemetry)
        # current_plan: replicas=2, tp=4 → 已用 8 GPU；上限 8 无空间
        constraints = SloConstraints(p95_ttft_ms=800, p95_itl_ms=45,
                                     maximum_gpu_count=8)
        actions = decide_actions(
            current_plan, telemetry, analysis, constraints=constraints
        )
        assert len(actions) == 1
        assert actions[0].action == "change_tp"
        assert actions[0].risk_level == "high"
        assert actions[0].requires_restart is True

    def test_scale_up_at_budget_rejects_tp_halving_that_would_oom(self, current_plan):
        """回归: 显存放不下「TP 减半」时不给出该建议（会直接把 OOM 放大）。

        权重与 KV 都按 1/tp 切分，TP 减半 → 每卡占用约翻倍。当前已占 80%
        （memory_headroom=0.2）时减半后约 160%，必然 OOM；而 OOM 正是触发扩容的
        症状。此时应改建议换更大显存的池，而不是原地放大问题。
        """
        plan = current_plan.model_copy(
            update={
                "gpu_pool_capacity": 8,
                "estimated_peak_memory_per_gpu_gb": 64.0,
                "estimated_memory_headroom": 0.2,
            }
        )
        telemetry = _make_growing_queue_telemetry(ttft=920, kv=0.3)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert actions[0].action == "change_gpu_pool"
        assert "roughly double per-GPU memory" in actions[0].reason
        assert "80% used" in actions[0].reason
        assert actions[0].to_value == ""

    def test_scale_up_over_budget_does_not_claim_scaled_to_limit(self, current_plan):
        """回归: 部署已超卡数上限时不能说「已扩到上限（8/4 GPUs used）」.

        预算被下调（或实际部署与 plan 不一致）时当前占用会大于上限。此时
        "(8/4 GPUs used)" 读起来像「8 个里用了 8 个」，读者看不出这是一个需要
        立即处置的合规问题，「scaled to ...」也暗示扩容已经发生过。必须直说
        「已用 8 卡，超过预算 4 卡」，再给减半 TP 的建议（减半后 4 卡正好回到预算内）。
        """
        plan = current_plan.model_copy(
            update={
                "replicas": 2,
                "gpu_pool_capacity": 8,
                "estimated_peak_memory_per_gpu_gb": 32.0,
                "estimated_memory_headroom": 0.6,
            }
        )
        telemetry = _make_growing_queue_telemetry(ttft=920, kv=0.3)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=4
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert actions[0].action == "change_tp"
        assert "already uses 8 GPUs, above the GPU budget of 4" in actions[0].reason
        assert "/4 GPUs used" not in actions[0].reason

    def test_scale_up_over_budget_pool_change_asks_to_raise_budget(self, current_plan):
        """超预算且减半 TP 会 OOM 时：换池只改卡型不改卡数，必须说明预算本身要调.

        否则读者会以为「换一个更大显存的池」就同时解决了超预算问题——换池后仍是
        8 卡，依然在 4 卡预算之外。
        """
        plan = current_plan.model_copy(
            update={
                "replicas": 2,
                "gpu_pool_capacity": 8,
                "estimated_peak_memory_per_gpu_gb": 32.0,
                "estimated_memory_headroom": 0.6,
            }
        )
        telemetry = _make_growing_queue_telemetry(ttft=920, kv=0.92)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=4
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert actions[0].action == "change_gpu_pool"
        assert "already uses 8 GPUs, above the GPU budget of 4" in actions[0].reason
        assert "keeps the same 8 GPUs, so GPU budget must be raised" in actions[0].reason

    def test_scale_up_at_budget_keeps_tp_halving_when_memory_fits(self, current_plan):
        """对照: 显存有余量（已占 40%）时仍给 TP 减半建议（减半后约 80%）."""
        plan = current_plan.model_copy(
            update={
                "gpu_pool_capacity": 8,
                "estimated_peak_memory_per_gpu_gb": 32.0,
                "estimated_memory_headroom": 0.6,
            }
        )
        telemetry = _make_growing_queue_telemetry(ttft=920, kv=0.3)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert actions[0].action == "change_tp"
        assert actions[0].to_value == 2

    def test_scale_up_at_budget_uses_observed_kv_over_stale_plan_estimate(
        self, current_plan
    ):
        """回归: 观测 KV 利用率超过 50% 时不给 TP 减半建议，即便 plan 估计「放得下」.

        plan 快照的 estimated_memory_headroom 是**规划时**的估计，触发扩容的这波
        流量本来就没被算进去。实测场景：plan 估计只占 40%（减半后 80%，看似可行），
        但观测 KV 已达 60%——TP 减半令每卡 KV 需求翻倍到 120%，必然 OOM，而 OOM
        正是触发扩容的症状。此时必须按观测值判否，改建议换更大显存的池。
        """
        plan = current_plan.model_copy(
            update={
                "gpu_pool_capacity": 8,
                "estimated_peak_memory_per_gpu_gb": 32.0,
                "estimated_memory_headroom": 0.6,
            }
        )
        telemetry = _make_growing_queue_telemetry(ttft=920, kv=0.6)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert actions[0].action == "change_gpu_pool"
        assert "observed KV cache utilization 60%" in actions[0].reason
        assert "plan estimate" not in actions[0].reason

    def test_scale_up_at_budget_keeps_tp_halving_for_legacy_plan(self, current_plan):
        """对照: 旧产物缺显存字段（默认 0）时无法判断，不因此静默改变建议."""
        plan = current_plan.model_copy(update={"gpu_pool_capacity": 8})
        telemetry = _make_growing_queue_telemetry(ttft=920, kv=0.3)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert actions[0].action == "change_tp"

    def test_scale_up_at_budget_treats_zero_memory_headroom_as_full(
        self, current_plan
    ):
        """回归: estimated_memory_headroom=0 是「已占满 100%」，不是「未知」.

        实测 plan 快照 peak=80GB、headroom=0.0（峰值恰好等于单卡显存）、观测
        KV 仅 30%、池 8 卡已满：旧代码把 headroom<=0 与旧产物的默认 0 一起当作
        「无法判断」，给出 change_tp 4→2；但 TP 减半会让每卡权重+KV 翻倍到
        160GB，必然 OOM——而这正是触发扩容的症状。只有 peak<=0 才能代表字段缺失。
        """
        plan = current_plan.model_copy(
            update={
                "gpu_pool_capacity": 8,
                "estimated_peak_memory_per_gpu_gb": 80.0,
                "estimated_memory_headroom": 0.0,
            }
        )
        telemetry = _make_growing_queue_telemetry(ttft=920, kv=0.3)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert actions[0].action == "change_gpu_pool"
        assert (
            "per-GPU memory already 100% used (plan estimate)" in actions[0].reason
        )
        assert "would not fit" in actions[0].reason

    def test_scale_up_at_budget_with_odd_tp_suggests_pool(self):
        """回归: TP 为奇数时不给出「减半 TP」建议.

        tp//2 并不整除奇数 tp，也就不保证整除 KV head 数：kv_heads=5 的 GQA 模型
        合法 TP 只有 1/5，当时会产出 change_tp 5→2 这种 KV head 无法均分的非法
        配置。此层拿不到模型头数，应保守改为换池建议。
        """
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=5,
            pipeline_parallel=1,
            precision="bf16",
            kv_cache_dtype="auto",
            max_num_seqs=32,
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        telemetry = _make_growing_queue_telemetry(ttft=920)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(p95_ttft_ms=800, p95_itl_ms=45,
                                     maximum_gpu_count=5)
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert actions[0].action == "change_gpu_pool"
        assert "cannot be halved" in actions[0].reason

    def test_scale_up_at_budget_with_tp1_suggests_pool(self):
        """验证: TP 已为 1 且达 GPU 上限时，不产出 change_tp 空操作，改建议换池."""
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=2,
            tensor_parallel=1,
            pipeline_parallel=1,
            precision="bf16",
            kv_cache_dtype="auto",
            max_num_seqs=64,
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        telemetry = _make_growing_queue_telemetry(ttft=920)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(p95_ttft_ms=800, p95_itl_ms=45,
                                     maximum_gpu_count=2)
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert actions[0].action == "change_gpu_pool"
        assert actions[0].from_value != actions[0].to_value

    def test_fp8_weights_auto_kv_is_noop(self):
        """验证: fp8 权重下 auto KV 已等价 fp8，KV 偏高不再产出空操作切换."""
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="fp8",
            kv_cache_dtype="auto",
            max_num_seqs=64,
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert all(a.action != "change_kv_cache_dtype" for a in actions)

    def test_int8_kv_high_is_noop(self):
        """验证: int8 KV 与 fp8 同为 1 字节，切到 fp8 不省显存 → 不产出空操作."""
        plan = _build_plan(precision="int8", kv_cache_dtype="int8")
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert all(a.action != "change_kv_cache_dtype" for a in actions)

    def test_int4_kv_high_not_switched_to_fp8(self):
        """验证: int4 KV(0.5B) 切到 fp8(1B) 会翻倍占用 → 不应产出该操作.

        回归: 此前只判断 != fp8，int4 也会被建议切到 fp8，反而加剧显存压力。
        """
        plan = _build_plan(precision="int4", kv_cache_dtype="int4")
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert all(a.action != "change_kv_cache_dtype" for a in actions)

    def test_bf16_kv_high_switches_to_fp8(self):
        """验证: bf16 KV(2B) 切到 fp8(1B) 确实省显存 → 应产出切换操作."""
        plan = _build_plan(precision="bf16", kv_cache_dtype="bf16")
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "change_kv_cache_dtype"
        assert actions[0].to_value == "fp8"

    def test_quality_constraint_blocks_kv_fp8_switch(self):
        """回归: minimum_quality_retention 高于 fp8 保持率时不得切 KV dtype.

        plan 侧候选生成按 minimum_quality_retention 过滤 fp8 KV 候选，用户声明
        0.999 时 planner 永远不会推荐 fp8 方案；reconcile 此前却无视同一约束把
        KV dtype 切到 fp8——替用户接受他已显式拒绝的质量损失。修复后与 planner
        用同一系数表判定：被拦下时置 kv_dtype_quality_blocked 供输出层披露。
        """
        plan = _build_plan(precision="bf16", kv_cache_dtype="bf16")
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(minimum_quality_retention=0.999)
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert all(a.action != "change_kv_cache_dtype" for a in actions)
        assert analysis["kv_dtype_quality_blocked"]["minimum_quality_retention"] == 0.999
        assert analysis["kv_dtype_quality_blocked"]["fp8_quality_retention"] == 0.998
        # 拦截由专属披露键覆盖；不得再置「生效 dtype 已是最低占用」的标记——
        # 此时 dtype 是 bf16（2 字节），「已是最低占用」是假话，且与
        # 「切 fp8 被质量约束拦下」并列时会同时建议「放宽约束」与「去扩容」
        assert "kv_high_unactionable" not in analysis

    def test_quality_constraint_below_fp8_retention_allows_switch(self):
        """验证: minimum_quality_retention ≤ fp8 保持率时切换照常放行.

        边界对齐：约束 0.996 低于 fp8 的 0.998 → 不拦截；0.998 等值 → 也不拦截
        （约束只拒绝「比 fp8 更严格」的声明）。
        """
        plan = _build_plan(precision="bf16", kv_cache_dtype="bf16")
        for q in (0.996, 0.998):
            telemetry = _make_telemetry(count=1, kv_util=0.92)
            analysis = analyze_telemetry(telemetry)
            constraints = SloConstraints(minimum_quality_retention=q)
            actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
            assert len(actions) == 1, q
            assert actions[0].action == "change_kv_cache_dtype", q
            assert "kv_dtype_quality_blocked" not in analysis, q

    def test_quality_constraint_includes_weight_precision_on_kv_fp8_switch(self):
        """回归: 切 fp8 KV 的质量门禁须按「权重精度 × KV dtype」合并口径判定.

        方案本身是 fp8 权重 + fp16 KV：planner 侧保持率 0.995 × 1.0 = 0.995，
        在 minimum_quality_retention=0.995 下合法（等值放行）。但切 fp8 KV 后合并
        保持率降为 0.995 × 0.998 = 0.99301 < 0.995。此前 reconcile 只拿 KV 单项
        系数 0.998 与约束比较，误判 0.995 ≤ 0.998 从而放行切换——把一个 planner
        会淘汰的配置强加给用户；现在与 planner 同口径拦截并披露合并保持率。
        """
        plan = _build_plan(precision="fp8", kv_cache_dtype="fp16")
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(minimum_quality_retention=0.995)
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert all(a.action != "change_kv_cache_dtype" for a in actions)
        blocked = analysis["kv_dtype_quality_blocked"]
        assert blocked["minimum_quality_retention"] == 0.995
        assert blocked["fp8_quality_retention"] == pytest.approx(0.99301)
        assert "kv_high_unactionable" not in analysis
        # 对照: 约束低于合并保持率（0.99 ≤ 0.99301）时照常允许切换
        relaxed = SloConstraints(minimum_quality_retention=0.99)
        telemetry_ok = _make_telemetry(count=1, kv_util=0.92)
        analysis_ok = analyze_telemetry(telemetry_ok)
        actions_ok = decide_actions(
            plan, telemetry_ok, analysis_ok, constraints=relaxed
        )
        assert len(actions_ok) == 1
        assert actions_ok[0].action == "change_kv_cache_dtype"
        assert "kv_dtype_quality_blocked" not in analysis_ok
        # int8 权重（0.99）同样叠加：0.99 × 0.998 = 0.98802，0.99 声明应被拦截
        int8_plan = _build_plan(precision="int8", kv_cache_dtype="fp16")
        telemetry_int8 = _make_telemetry(count=1, kv_util=0.92)
        analysis_int8 = analyze_telemetry(telemetry_int8)
        actions_int8 = decide_actions(
            int8_plan,
            telemetry_int8,
            analysis_int8,
            constraints=SloConstraints(minimum_quality_retention=0.99),
        )
        assert all(a.action != "change_kv_cache_dtype" for a in actions_int8)
        assert analysis_int8["kv_dtype_quality_blocked"][
            "fp8_quality_retention"
        ] == pytest.approx(0.98802)

    def test_quality_constraint_exact_retention_boundary_allows_fp8_switch(self):
        """回归: int4 权重切 fp8 KV 的合并保持率 0.96×0.998=0.95808 等值放行.

        浮点乘积为 0.9580799999999999，旧实现严格 ``min_quality > retain``
        会把阈值恰设 0.95808 的合法切换误拦并披露 blocked。
        """
        plan = _build_plan(precision="int4", kv_cache_dtype="fp16")
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(minimum_quality_retention=0.95808)
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert actions[0].action == "change_kv_cache_dtype"
        assert "kv_dtype_quality_blocked" not in analysis

        # 对照：阈值略高（0.95809，远超浮点误差）时必须拦截并披露
        strict = SloConstraints(minimum_quality_retention=0.95809)
        telemetry_strict = _make_telemetry(count=1, kv_util=0.92)
        analysis_strict = analyze_telemetry(telemetry_strict)
        actions_strict = decide_actions(
            plan, telemetry_strict, analysis_strict, constraints=strict
        )
        assert all(a.action != "change_kv_cache_dtype" for a in actions_strict)
        assert analysis_strict["kv_dtype_quality_blocked"][
            "minimum_quality_retention"
        ] == 0.95809


class TestErrorRateHealth:
    """错误率健康判定：延迟正常但错误率高时不得声称部署健康."""

    def test_elevated_error_rate_detected(self):
        """平均错误率超过阈值应被判定为异常."""
        analysis = {"errors": {"avg_error_rate": 0.38, "total_oom": 0}}
        assert is_error_rate_elevated(analysis) is True

    def test_normal_error_rate_not_flagged(self):
        """正常错误率（如 0.1%）不应触发异常标记."""
        analysis = {"errors": {"avg_error_rate": 0.001, "total_oom": 0}}
        assert is_error_rate_elevated(analysis) is False

    def test_missing_errors_field_not_flagged(self):
        """分析摘要缺 errors 字段时保守视为正常，不误报."""
        assert is_error_rate_elevated({"status": "analyzed"}) is False

    def test_threshold_boundary_not_flagged(self):
        """恰好等于阈值（不 strictly greater）不判定为异常."""
        analysis = {"errors": {"avg_error_rate": 0.05}}
        assert is_error_rate_elevated(analysis) is False

    def test_threshold_boundary_mean_float_error_not_flagged(self):
        """回归: 均值浮点误差不得把恰在阈值的错误率伪触发为异常.

        3 个精确 0.05 的窗口求平均得到 0.05000000000000001（比 0.05 大约
        1.4e-17），直接用严格 > 比较会误报「Elevated error rate (5.0%)」，
        与阈值数字自相矛盾。
        """
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                p95_ttft_ms=200,
                p95_itl_ms=20,
                gpu_utilization=0.5,
                kv_cache_utilization=0.5,
                queue_depth=2,
                request_rate=10.0,
                error_rate=0.05,
            )
            for i in range(3)
        ]
        analysis = analyze_telemetry(telemetry)
        assert analysis["errors"]["avg_error_rate"] > 0.05  # 浮点误差确实存在
        assert is_error_rate_elevated(analysis) is False

    def test_high_error_rate_produces_no_config_action(self, current_plan):
        """高错误率不应产出自动配置操作（多为应用层/上游故障，改配置可能加重）."""
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=15.0,
                queue_depth=3,
                p95_ttft_ms=300,
                p95_itl_ms=20,
                gpu_utilization=0.5,
                kv_cache_utilization=0.5,
                oom_count=0,
                error_rate=0.4,
            )
            for i in range(3)
        ]
        analysis = analyze_telemetry(telemetry)
        assert is_error_rate_elevated(analysis) is True
        actions = decide_actions(current_plan, telemetry, analysis)
        assert actions == []

    def test_kv_high_with_fp8_flags_unactionable(self):
        """回归: KV 偏高但生效 dtype 已是最低占用时须显式标记，不得静默.

        此前该场景产出零操作且无任何标记，输出层会声称「部署在可接受范围内」，
        把 KV 92% 的活跃风险信号误报为健康。
        """
        plan = _build_plan("fp8", "auto")  # auto→fp8，已是最低占用
        telemetry = _make_telemetry(count=5, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert actions == []
        assert analysis.get("kv_high_unactionable") is True
        assert "low_util_unactionable" not in analysis

    def test_kv_unactionable_remedy_respects_pool_spare_capacity(self):
        """回归: 「scale out」这条缓解建议要看池里还剩几张卡.

        plan 为 replicas=1 × TP4、池容量 4 卡（正好占满）时，同一份报告上方印着
        `GPU Pool Capacity: 4 GPUs`，下方却写「consider scaling out」——再开一个
        副本要 4 张卡，池里一张都没有。现在 analysis 带上 gpu_footprint，池满时
        改写为「只剩换更大显存的池」。
        """
        plan = _build_plan("fp8", "auto").model_copy(update={"gpu_pool_capacity": 4})
        telemetry = _make_telemetry(count=5, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        decide_actions(plan, telemetry, analysis)
        assert analysis.get("kv_high_unactionable") is True
        footprint = analysis["gpu_footprint"]
        assert footprint == {
            "used": 8,
            "capacity": 4,
            "spare": 0,
            "gpus_per_replica": 4,
        }
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[],
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "scaling out is not available" in report
        assert "consider scaling out or moving" not in report

    def test_kv_unactionable_remedy_keeps_scale_out_with_spare_gpus(self):
        """对照: 池里还剩得下一个副本（16 卡池占 8 卡）时保留「可扩容」这条路径."""
        plan = _build_plan("fp8", "auto").model_copy(update={"gpu_pool_capacity": 16})
        telemetry = _make_telemetry(count=5, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        decide_actions(plan, telemetry, analysis)
        footprint = analysis["gpu_footprint"]
        assert footprint["spare"] == 8
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[],
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "spare GPU(s)" in report
        assert "scaling out is not available" not in report

    def test_kv_critical_batch_reduction_is_not_labelled_unactionable(self):
        """回归: 本轮已有降批量的缓解手段时，不得再声称「无自动缓解手段」.

        此前该标记在候选生成阶段无条件置位：KV 96%、fp8 权重（auto≡fp8，已是最低
        占用）时报告会一边建议 max_num_seqs 128 → 96（明确降低 KV 占用），一边在
        Unresolved Signals 写 no automated relief available 并建议人工扩容。
        """
        plan = _build_plan("fp8", "auto").model_copy(
            update={"max_num_seqs": 128, "gpu_pool_capacity": 8}
        )
        telemetry = _make_telemetry(count=3, kv_util=0.96)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(
            plan, telemetry, analysis, SloConstraints(p95_ttft_ms=800, p95_itl_ms=45)
        )
        assert len(actions) == 1
        assert actions[0].action == "adjust_max_num_seqs"
        assert actions[0].to_value < actions[0].from_value
        assert "kv_high_unactionable" not in analysis
        report = generate_reconcile_report(
            ReconcileResult(
                current_plan=plan.model_dump(),
                actions=actions,
                analysis_summary=analysis,
            )
        )
        assert "no automated relief available" not in report

    def test_kv_high_with_bf16_still_produces_action(self):
        """对照: KV 偏高且 dtype 可优化（bf16）时仍产出切换操作，不加标记."""
        plan = _build_plan("bf16", "auto")  # auto→bf16（2 字节），可切 fp8
        telemetry = _make_telemetry(count=5, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "change_kv_cache_dtype"
        assert "kv_high_unactionable" not in analysis

    def test_kv_rising_into_high_band_is_disclosed(self):
        """回归: KV 只在最近窗口越过高水位时也须披露，不得报「可接受范围」.

        实测：9 个窗口 KV 50%→92%（均值 70%）、延迟与 GPU 全程正常。均值口径
        不触发「持续偏高 → 换 fp8」，于是零操作零标记，报告一边印着
        「KV max=92%」、一边写 No action needed / 在可接受范围内——把正在爬向
        临界值的窗口说成了可接受状态。
        """
        plan = _build_plan("fp8", "auto")  # auto→fp8，无 dtype 手段可切
        kv_series = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.92]
        telemetry = [
            record.model_copy(update={"kv_cache_utilization": kv})
            for record, kv in zip(
                _make_telemetry(count=len(kv_series)), kv_series, strict=True
            )
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert actions == []
        rising = analysis["kv_high_rising"]
        assert rising["latest_kv"] == pytest.approx(0.92)
        assert rising["avg_kv"] < KV_CACHE_HIGH_THRESHOLD
        assert rising["windows_above_high"] == 1
        # 均值没到「持续偏高」，因此不应同时置位 unactionable 标记
        assert "kv_high_unactionable" not in analysis
        report = generate_reconcile_report(
            ReconcileResult(
                current_plan=plan.model_dump(),
                actions=actions,
                analysis_summary=analysis,
            )
        )
        assert "crossed the high watermark in the latest window (92%)" in report
        assert "**No action needed.**" not in report

    def test_rising_counts_are_consecutive_streaks_not_total_windows(self):
        """回归: windows_above / windows_above_high 是截至最新窗口的连续越线数.

        KV [95,50,50,50,92] 有 2 个窗口越线，但最新窗口的连续越线只有 1 窗；
        错误率 20 窗里首窗 60%、末窗 6%、其余为 0 同样有 2 个窗口越线而连续 1 窗。
        旧报告写「5 个窗口中 1 个越线」/「1 of them above it」，把连续数说成了
        总窗数中的比例；现文案明确为「consecutive streak / 截至最新已连续」。
        """
        plan = _build_plan("fp8", "auto")
        kv_series = [0.95, 0.50, 0.50, 0.50, 0.92]
        kv_telemetry = [
            record.model_copy(update={"kv_cache_utilization": kv})
            for record, kv in zip(
                _make_telemetry(count=len(kv_series)), kv_series, strict=True
            )
        ]
        kv_analysis = analyze_telemetry(kv_telemetry)
        decide_actions(plan, kv_telemetry, kv_analysis)
        rising = kv_analysis["kv_high_rising"]
        assert rising["windows"] == 5
        assert rising["windows_above_high"] == 1
        kv_report = generate_reconcile_report(
            ReconcileResult(
                current_plan=plan.model_dump(),
                actions=[],
                analysis_summary=kv_analysis,
            )
        )
        assert "consecutive streak above it: 1 window(s)" in kv_report
        assert "1 of them above it" not in kv_report

        # 对照: 错误率非连续尖峰，连续越线数 1、总越线数 2
        error_series = [0.60] + [0.0] * 18 + [0.06]
        error_telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T{10 + i // 12}:{(i * 5) % 60:02d}:00Z",
                request_rate=0.4,
                queue_depth=1,
                p95_ttft_ms=300,
                p95_itl_ms=15,
                gpu_utilization=0.5,
                kv_cache_utilization=0.4,
                oom_count=0,
                error_rate=rate,
            )
            for i, rate in enumerate(error_series)
        ]
        error_analysis = analyze_telemetry(error_telemetry)
        assert decide_actions(plan, error_telemetry, error_analysis) == []
        error_rising = error_analysis["error_rate_rising"]
        assert error_rising["windows"] == 20
        assert error_rising["windows_above"] == 1
        error_report = generate_reconcile_report(
            ReconcileResult(
                current_plan=plan.model_dump(),
                actions=[],
                analysis_summary=error_analysis,
            )
        )
        assert "consecutive streak above the threshold: 1 window(s)" in error_report
        assert "1 of them above the threshold" not in error_report
        # 括号必须成对：旧文案把 \"(still below threshold).**\" 的前括号删掉后
        # 留下了孤立的右括号（...3%; consecutive streak ... window(s)).**），
        # 渲染为 \"window(s)).**\"。对照 KV rising 段同样有完整的括号包裹。
        assert (
            "(consecutive streak above the threshold: 1 window(s)).** "
            "Averaging historically clean windows"
        ) in error_report
        assert "window(s)).** Averaging historically clean windows" in error_report

    def test_kv_sustained_high_is_not_double_labelled(self):
        """对照: 全程 92% 均值本身已偏高，走 unactionable 分支，不加 rising 标记."""
        plan = _build_plan("fp8", "auto")
        telemetry = _make_telemetry(count=5, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        decide_actions(plan, telemetry, analysis)
        assert analysis.get("kv_high_unactionable") is True
        assert "kv_high_rising" not in analysis

    def test_kv_rising_with_relieving_action_is_not_flagged(self):
        """对照: 本轮已有降批量的缓解手段时，不再单独披露 rising.

        「KV 在爬升」这句话的作用是指出「没有任何动作覆盖它」；既然本轮已经建议
        max_num_seqs 128 → 96（明确降低 KV 占用），再补一条就是在同一份报告里
        自相矛盾。
        """
        plan = _build_plan("fp8", "auto").model_copy(
            update={"max_num_seqs": 128, "gpu_pool_capacity": 8}
        )
        kv_series = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.92]
        telemetry = [
            record.model_copy(
                update={
                    "kv_cache_utilization": kv,
                    # 末 3 窗 TTFT 违反 → 产出一个降批量候选（队列稳定，不扩容）
                    "p95_ttft_ms": 920 if index >= 6 else 300,
                }
            )
            for index, (record, kv) in enumerate(
                zip(_make_telemetry(count=len(kv_series)), kv_series, strict=True)
            )
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(
            plan, telemetry, analysis, SloConstraints(p95_ttft_ms=800, p95_itl_ms=45)
        )
        assert len(actions) == 1
        assert actions[0].action == "adjust_max_num_seqs"
        assert "kv_high_rising" not in analysis

    def test_low_util_at_single_replica_flags_unactionable(self):
        """回归: GPU 持续低利用但副本数已为 1 时须显式标记，不得静默.

        此前 scale_replicas 候选被 replicas>1 守卫直接跳过，输出层会把
        「利用率 <25% 持续 5 窗」的成本信号误报为「在可接受范围内」。
        """
        plan = _build_plan("bf16", "auto").model_copy(update={"replicas": 1})
        telemetry = _make_telemetry(count=5, gpu_util=0.10)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert actions == []
        assert analysis.get("low_util_unactionable") is True
        assert "kv_high_unactionable" not in analysis

    def test_oom_outside_recent_windows_does_not_move_pool(self):
        """回归: 16 窗之前的一次 OOM 不得再触发换池（risk=high，需重启）.

        实测 20 窗遥测里只有第 4 窗 oom_count=2，之后 16 个窗口全部干净（GPU 50%、
        KV 40%、延迟正常），旧实现按全程累计 `total_oom` 判定，仍输出
        `change_gpu_pool h800-sxm -> (需人工指定目标池)` 并标「需重启」，
        而 decision_log 只写「OOM events: 2」，不写发生在第几窗——运维无法判断
        该不该执行一次要重启的迁移。
        """
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T{10 + i // 12}:{(i * 5) % 60:02d}:00Z",
                request_rate=0.4,
                queue_depth=1,
                p95_ttft_ms=300,
                p95_itl_ms=15,
                gpu_utilization=0.5,
                kv_cache_utilization=0.4,
                oom_count=(2 if i == 3 else 0),
                error_rate=0.001,
            )
            for i in range(20)
        ]
        plan = _build_plan("fp8", "auto")
        analysis = analyze_telemetry(telemetry)
        assert analysis["errors"]["windows_since_last_oom"] == 16
        assert decide_actions(plan, telemetry, analysis) == []
        historical = analysis["oom_historical"]
        assert historical["total_events"] == 2
        assert historical["windows_since_last_oom"] == 16
        assert historical["recent_window_count"] == 5
        # 最近窗口内的 OOM 仍必须动作（安全关键），不得被上一条误伤
        fresh = [
            record.model_copy(update={"oom_count": (1 if i == 18 else 0)})
            for i, record in enumerate(telemetry)
        ]
        fresh_analysis = analyze_telemetry(fresh)
        actions = decide_actions(plan, fresh, fresh_analysis)
        assert len(actions) == 1
        assert "1 event in the last 5 windows" in actions[0].reason
        assert "oom_historical" not in fresh_analysis

    def test_oom_recency_measured_in_windows_not_rows(self):
        """回归: OOM 距今几个窗口必须按窗口序号算，不能按「最后 N 行记录」算.

        telemetry 允许缺窗（采集中断 / 导出漏行），「连续违反」的判定早就按窗口
        序号算。实测一次 OOM 之后缺了 46 个窗口、紧跟 2 个干净窗口，旧实现把
        「最后 5 行」当成「最近 5 个窗口」，输出
        `change_gpu_pool h800-sxm -> (需人工指定目标池)`（risk=high，需重启）并写
        「2 events in the last 5 windows」——实际上那 2 次 OOM 发生在约 4 小时前，
        最近两个窗口完全干净。
        """
        telemetry = [
            TelemetryRecord(
                timestamp=timestamp,
                request_rate=0.4,
                queue_depth=1,
                p95_ttft_ms=300,
                p95_itl_ms=15,
                gpu_utilization=0.5,
                kv_cache_utilization=0.4,
                oom_count=oom,
                error_rate=0.001,
            )
            for timestamp, oom in (
                ("2026-06-20T14:00:00Z", 0),
                ("2026-06-20T14:05:00Z", 0),
                ("2026-06-20T14:10:00Z", 2),
                # 缺 45 个窗口：14:15 - 17:55 没有数据
                ("2026-06-20T18:00:00Z", 0),
                ("2026-06-20T18:05:00Z", 0),
            )
        ]
        plan = _build_plan("fp8", "auto")
        analysis = analyze_telemetry(telemetry)

        assert analysis["errors"]["windows_since_last_oom"] == 47
        assert decide_actions(plan, telemetry, analysis) == []
        historical = analysis["oom_historical"]
        assert historical["total_events"] == 2
        assert historical["windows_since_last_oom"] == 47
        # 缺口之后只观测到 18:00 / 18:05 两窗，不能声明「最近 5 窗没有 OOM」
        assert historical["recent_window_count"] == 2

    def test_historical_oom_window_count_matches_observed_coverage(self):
        """回归: 历史 OOM 的「最近 N 窗没有 OOM」不得把缺口算进已核查窗口.

        14:00 / 14:05 / 14:10(OOM=2) / 18:00 / 18:05 这组遥测里，缺窗后的干净窗口
        只有 18:00 与 18:05 两窗（14:15-17:55 无数据）。旧实现按距上次 OOM 的窗口
        数（47）取 min(5, 47)=5，报告与终端写「最近 5 个窗口没有 OOM」，把 3 个
        从未采集的窗口说成已核查干净。
        """
        telemetry = [
            TelemetryRecord(
                timestamp=timestamp,
                request_rate=0.4,
                queue_depth=1,
                p95_ttft_ms=300,
                p95_itl_ms=15,
                gpu_utilization=0.5,
                kv_cache_utilization=0.4,
                oom_count=oom,
                error_rate=0.001,
            )
            for timestamp, oom in (
                ("2026-06-20T14:00:00Z", 0),
                ("2026-06-20T14:05:00Z", 0),
                ("2026-06-20T14:10:00Z", 2),
                # 缺 45 个窗口：14:15 - 17:55 没有数据
                ("2026-06-20T18:00:00Z", 0),
                ("2026-06-20T18:05:00Z", 0),
            )
        ]
        plan = _build_plan("fp8", "auto")
        analysis = analyze_telemetry(telemetry)
        decide_actions(plan, telemetry, analysis)
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[],
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "none in the last 2 windows" in report
        assert "none in the last 5 windows" not in report
        # 距今 47 窗的事实仍要保留，不能改成 2
        assert "47 windows ago" in report

    def test_recent_oom_window_count_matches_observed_coverage(self):
        """回归: 缺窗时不能把缺口算进「最近 N 个窗口」的观测覆盖.

        三条记录落在窗口 0、100、101（OOM 在后两条），旧实现按行数写
        「2 events in the last 3 windows」，把 99 个窗口之前那条 14:00 的记录也
        算成「最近窗口」之一；实际观测覆盖只有窗口 100-101 两窗，前面 99 窗未知。
        """
        telemetry = [
            TelemetryRecord(
                timestamp=timestamp,
                request_rate=0.4,
                queue_depth=1,
                p95_ttft_ms=300,
                p95_itl_ms=15,
                gpu_utilization=0.5,
                kv_cache_utilization=0.4,
                oom_count=oom,
                error_rate=0.001,
            )
            for timestamp, oom in (
                ("2026-06-20T14:00:00Z", 0),
                ("2026-06-20T22:00:00Z", 1),
                ("2026-06-20T22:05:00Z", 1),
            )
        ]
        plan = _build_plan("fp8", "auto")
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)

        assert len(actions) == 1
        assert "2 events in the last 2 windows" in actions[0].reason
        assert "3 windows" not in actions[0].reason

    def test_recent_oom_phrase_covers_oom_window_across_gap(self):
        """回归: 缺窗时「最近 N 窗内有 OOM」的 N 必须覆盖真正计入的 OOM 所在窗口.

        窗口 16 有一次 OOM、窗口 20 干净（中间 17-19 缺窗）：按窗口序号
        current - 16 = 4 < 5，这次 OOM 属于「最近 5 窗」；但末尾连续观测只有
        窗口 20 一窗，旧实现写「1 event in the last 1 window」——最后一窗明明
        没有 OOM，事件实际在 4 窗之前。窗口数应拉长到覆盖该事件（封顶 5）。
        """
        telemetry = [
            TelemetryRecord(
                timestamp=timestamp,
                request_rate=0.4,
                queue_depth=1,
                p95_ttft_ms=300,
                p95_itl_ms=15,
                gpu_utilization=0.5,
                kv_cache_utilization=0.4,
                oom_count=oom,
                error_rate=0.001,
            )
            for timestamp, oom in (
                ("2026-06-20T14:00:00Z", 1),
                # 缺 3 个窗口（14:05-14:15），14:20 干净
                ("2026-06-20T14:20:00Z", 0),
            )
        ]
        plan = _build_plan("fp8", "auto")
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)

        assert len(actions) == 1
        assert "1 event in the last 5 windows" in actions[0].reason
        assert "last 1 window" not in actions[0].reason

    def test_latest_window_error_spike_is_not_averaged_away(self):
        """回归: 最新窗口错误率 60%、其余 19 窗干净时不得被判为健康.

        健康判据用全程均值是对的（一次抖动不该长期挂警报），但 19 个干净窗口把
        均值压到 3%（低于 5% 阈值），于是：不产出动作（正确）+ 不置任何信号
        （错误）→ 输出层打印「无需调整：当前部署在可接受范围内」，而此刻请求
        正在成批失败。
        """
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T{10 + i // 12}:{(i * 5) % 60:02d}:00Z",
                request_rate=0.4,
                queue_depth=1,
                p95_ttft_ms=300,
                p95_itl_ms=15,
                gpu_utilization=0.5,
                kv_cache_utilization=0.4,
                oom_count=0,
                error_rate=(0.6 if i == 19 else 0.0),
            )
            for i in range(20)
        ]
        plan = _build_plan("fp8", "auto")
        analysis = analyze_telemetry(telemetry)
        assert decide_actions(plan, telemetry, analysis) == []
        rising = analysis["error_rate_rising"]
        assert rising["latest_error_rate"] == 0.6
        assert rising["windows"] == 20
        assert rising["windows_above"] == 1
        assert rising["threshold"] == 0.05
        # 最后一窗也在阈值内时不得置位（不能把正常抖动报成故障）
        calm = [
            record.model_copy(update={"error_rate": 0.001}) for record in telemetry
        ]
        calm_analysis = analyze_telemetry(calm)
        decide_actions(plan, calm, calm_analysis)
        assert "error_rate_rising" not in calm_analysis

    def test_threshold_mean_float_error_still_discloses_latest_spike(self):
        """回归: 均值落在阈值浮点误差带内时，最新窗口尖峰不得被静默.

        实测 3 窗错误率 0.05000000000000001/0.0/0.1：均值为
        0.05000000000000001，isclose 判定未超阈值（不触发 Elevated），但旧的
        rising 条件要求严格 ``avg <= 0.05`` 不成立 → 两个信号都不置位，最新
        窗口 10% 失败率下报告仍打印 No action needed。均值与最新窗口必须共用
        同一容差判据；容差带内的窗口也不得计入 windows_above。
        """
        plan = _build_plan("fp8", "auto")
        edge = [
            record.model_copy(update={"error_rate": rate})
            for record, rate in zip(
                _make_telemetry(count=3),
                [0.05000000000000001, 0.0, 0.1],
                strict=True,
            )
        ]
        edge_analysis = analyze_telemetry(edge)
        assert edge_analysis["errors"]["avg_error_rate"] > 0.05
        assert is_error_rate_elevated(edge_analysis) is False
        assert decide_actions(plan, edge, edge_analysis) == []
        rising = edge_analysis["error_rate_rising"]
        assert rising["latest_error_rate"] == 0.1
        assert rising["windows_above"] == 1
        report = generate_reconcile_report(
            ReconcileResult(
                current_plan=plan.model_dump(),
                actions=[],
                analysis_summary=edge_analysis,
            )
        )
        assert "Error rate spiked in the latest window" in report
        assert "No action needed" not in report
        # 对照: 所有窗口都恰在阈值（浮点噪声内）且最新窗未越线时不得置位
        calm = [record.model_copy(update={"error_rate": 0.05}) for record in edge]
        calm_analysis = analyze_telemetry(calm)
        decide_actions(plan, calm, calm_analysis)
        assert is_error_rate_elevated(calm_analysis) is False
        assert "error_rate_rising" not in calm_analysis

    def test_kv_high_threshold_float_edge_avoids_dtype_switch(self):
        """回归: KV 均值落在 90% 浮点误差带内时不得误切 fp8 KV dtype.

        实测 3 窗 KV 均为 0.9000000000000002（内置 sum 均值即
        0.9000000000000002 > 0.9）：旧的严格比较会触发 change_kv_cache_dtype，
        理由却打印 "KV cache utilization high (90%)"，自相矛盾；同一份数据在
        3.11 朴素求和与 3.12 补偿求和下还会得出不同操作。均值与最新窗口必须
        共用容差判据。
        """
        plan = _build_plan("bf16", "auto")
        base = _make_telemetry(count=3, gpu_util=0.6)
        edge = [
            record.model_copy(update={"kv_cache_utilization": 0.9000000000000002})
            for record in base
        ]
        edge_analysis = analyze_telemetry(edge)
        assert edge_analysis["kv_cache_utilization"]["avg"] > 0.9
        assert decide_actions(plan, edge, edge_analysis) == []
        assert "kv_high_rising" not in edge_analysis
        assert "kv_high_unactionable" not in edge_analysis
        # 对照: 明确高于 90% 时仍须切换到 fp8 KV cache
        ctrl = [record.model_copy(update={"kv_cache_utilization": 0.92}) for record in base]
        ctrl_actions = decide_actions(plan, ctrl, analyze_telemetry(ctrl))
        assert [action.action for action in ctrl_actions] == ["change_kv_cache_dtype"]
        assert ctrl_actions[0].to_value == "fp8"
        assert "KV cache utilization high (92%)" in ctrl_actions[0].reason

    def test_tp_halving_at_half_kv_does_not_claim_overflow(self):
        """回归: KV 恰好落在 50% 浮点误差带内时不得判定 TP 减半会溢出.

        实测 3 窗 KV 均为 0.5000000000000001（内置 sum 均值即
        0.5000000000000001 > 0.5）：扩容触顶后旧的严格比较 __ * 2 > 1.0
        判定减半 TP 会翻倍显存，转而要求 change_gpu_pool，理由却写
        "observed KV cache utilization 50%"，与「50% 翻倍仍放得下」矛盾。
        """
        plan = _build_plan("bf16", "auto").model_copy(
            update={
                "gpu_pool_capacity": 8,
                "estimated_peak_memory_per_gpu_gb": 32.0,
                "estimated_memory_headroom": 0.6,
            }
        )
        base = _make_telemetry(count=3, ttft=920, gpu_util=0.85)
        loaded = [
            record.model_copy(update={"queue_depth": qd})
            for record, qd in zip(base, [2, 8, 14], strict=True)
        ]
        edge = [
            record.model_copy(update={"kv_cache_utilization": 0.5000000000000001})
            for record in loaded
        ]
        edge_actions = decide_actions(plan, edge, analyze_telemetry(edge))
        assert [action.action for action in edge_actions] == ["change_tp"]
        assert edge_actions[0].from_value == 4
        assert edge_actions[0].to_value == 2
        assert "would not fit" not in edge_actions[0].reason
        # 对照: 明确高于 50% 时仍须改换更大显存 GPU 池
        ctrl = [record.model_copy(update={"kv_cache_utilization": 0.55}) for record in loaded]
        ctrl_actions = decide_actions(plan, ctrl, analyze_telemetry(ctrl))
        assert [action.action for action in ctrl_actions] == ["change_gpu_pool"]
        assert "observed KV cache utilization 55%" in ctrl_actions[0].reason
        assert "would not fit" in ctrl_actions[0].reason

    def test_itl_gpu_saturation_float_edge_reduces_batch(self, current_plan):
        """回归: GPU 落在 90% 浮点误差带内时不得按「饱和」扩容.

        实测违反窗口 GPU 为 0.9000000000000001（报告打印 90%）：旧的严格 ``>``
        判定 gpu_saturated=True，产出 scale_replicas（副本翻倍成本翻倍），而
        容差口径应与 KV/错误率一致，视为恰在阈值 → 走降 max_num_seqs 分支。
        """
        edge = _make_telemetry(count=3, itl=90, gpu_util=0.9000000000000001)
        analysis = analyze_telemetry(edge)
        actions = decide_actions(current_plan, edge, analysis)
        assert len(actions) == 1
        assert actions[0].action == "adjust_max_num_seqs"
        assert actions[0].to_value < current_plan.max_num_seqs
        # 对照: 明确高于 90% 时仍须按饱和扩容
        ctrl = _make_telemetry(count=3, itl=90, gpu_util=0.95)
        ctrl_actions = decide_actions(current_plan, ctrl, analyze_telemetry(ctrl))
        assert [action.action for action in ctrl_actions] == ["scale_replicas"]
        assert ctrl_actions[0].to_value == current_plan.replicas + 1

    def test_low_gpu_threshold_float_edge_does_not_scale_down(self, current_plan):
        """回归: GPU 落在 25% 浮点误差带内时不得按「低于 25%」缩容.

        实测 6 窗 GPU 均为 0.24999999999999997（报告打印 25%）：旧的严格 ``<``
        判定连续低利用率，理由却写 "GPU utilization below 25%"，与显示的 25%
        自相矛盾，并触发 2→1 副本缩容。
        """
        edge = _make_telemetry(count=6, gpu_util=0.24999999999999997)
        actions = decide_actions(current_plan, edge, analyze_telemetry(edge))
        assert actions == []
        # 对照: 明确低于 25% 时仍须缩容
        ctrl = _make_telemetry(count=6, gpu_util=0.24)
        ctrl_actions = decide_actions(current_plan, ctrl, analyze_telemetry(ctrl))
        assert [action.action for action in ctrl_actions] == ["scale_replicas"]
        assert ctrl_actions[0].to_value == current_plan.replicas - 1

    def test_action_reasons_keep_precision_just_above_thresholds(self):
        """回归: 刚越过阈值时理由里的百分比不能舍入成阈值本身.

        KV 最新值 95.04% 触发临界降批量，旧理由打印 "critical (95%)"；
        扩容触顶且观测 KV 50.04% 触发 TP 减半拦截，旧理由打印
        "observed KV cache utilization 50%"，与「超过 50% 会溢出」的判定矛盾。
        """
        plan = _build_plan("bf16", "auto")
        critical = _make_telemetry(count=1, kv_util=0.9504, gpu_util=0.60)
        critical_actions = decide_actions(plan, critical, analyze_telemetry(critical))
        assert [action.action for action in critical_actions] == ["adjust_max_num_seqs"]
        assert "critical (95.04% in the latest window)" in critical_actions[0].reason
        assert "critical (95%" not in critical_actions[0].reason

        plan_at_limit = _build_plan("bf16", "auto").model_copy(
            update={
                "gpu_pool_capacity": 8,
                "estimated_peak_memory_per_gpu_gb": 32.0,
                "estimated_memory_headroom": 0.6,
            }
        )
        base = _make_telemetry(count=3, ttft=920, gpu_util=0.85)
        loaded = [
            record.model_copy(
                update={"queue_depth": qd, "kv_cache_utilization": 0.5004}
            )
            for record, qd in zip(base, [2, 8, 14], strict=True)
        ]
        tp_actions = decide_actions(plan_at_limit, loaded, analyze_telemetry(loaded))
        assert [action.action for action in tp_actions] == ["change_gpu_pool"]
        assert "observed KV cache utilization 50.04%" in tp_actions[0].reason

    def test_kv_action_reasons_keep_precision_within_rounding_margin(self):
        """回归: 刚越过 95%/90% 的极小余量也不得印成阈值本身.

        0.95000001 / 0.90000001 均明确高于判定阈值（远超 1e-12 容差），
        旧理由却分别打印 "critical (95%)" 与 "high (90%)"；与既有的 95.04% /
        50.04% 回归同源，需要 reference 参数保证展示值能看出确实越线。
        """
        plan = _build_plan("bf16", "auto")
        critical = _make_telemetry(count=1, kv_util=0.95000001, gpu_util=0.60)
        critical_actions = decide_actions(
            plan, critical, analyze_telemetry(critical)
        )
        assert [action.action for action in critical_actions] == [
            "adjust_max_num_seqs"
        ]
        assert "critical (95.000001% in the latest window)" in critical_actions[
            0
        ].reason

        high = _make_telemetry(count=3, kv_util=0.90000001, gpu_util=0.60)
        high_actions = decide_actions(plan, high, analyze_telemetry(high))
        assert [action.action for action in high_actions] == [
            "change_kv_cache_dtype"
        ]
        assert "high (90.000001%)" in high_actions[0].reason

    def test_tp_halving_overflow_reason_keeps_precision_near_half(self):
        """回归: 刚越过 50% 显存溢出线时，理由不得把实测值舍入成 50%.

        实测 KV 均值 0.50000001（远超 1e-12 容差、会判 TP 减半溢出），旧文案
        打印 "observed KV cache utilization 50%" 同时声称 "would not fit"，
        读者按 50% 翻倍只有 100% 无法理解为何放不下。plan 估算占用路径同理。
        """
        plan = _build_plan("bf16", "auto").model_copy(
            update={
                "gpu_pool_capacity": 8,
                "estimated_peak_memory_per_gpu_gb": 32.0,
                "estimated_memory_headroom": 0.6,
            }
        )
        base = _make_telemetry(count=3, ttft=920, gpu_util=0.85)
        loaded = [
            record.model_copy(update={"queue_depth": qd})
            for record, qd in zip(base, [2, 8, 14], strict=True)
        ]
        observed = [
            record.model_copy(update={"kv_cache_utilization": 0.50000001})
            for record in loaded
        ]
        observed_actions = decide_actions(
            plan, observed, analyze_telemetry(observed)
        )
        assert [action.action for action in observed_actions] == ["change_gpu_pool"]
        assert "50.000001%" in observed_actions[0].reason
        assert "utilization 50%" not in observed_actions[0].reason

        plan_estimate = plan.model_copy(
            update={"estimated_memory_headroom": 0.49999999}
        )
        low_kv = [
            record.model_copy(update={"kv_cache_utilization": 0.10})
            for record in loaded
        ]
        estimate_actions = decide_actions(
            plan_estimate, low_kv, analyze_telemetry(low_kv)
        )
        assert [action.action for action in estimate_actions] == ["change_gpu_pool"]
        assert "50.000001% used (plan estimate)" in estimate_actions[0].reason

    def test_plan_over_capacity_disclosed_even_when_metrics_healthy(self):
        """回归: plan 自身超出 GPU 上限时，健康指标不得被报成「可接受」.

        实测：手工把 plan 改成 3 副本 × TP4 = 12 卡（池容量 8 卡、SLO 预算 8 卡），
        各项指标正常时产物一边写着 Replicas: 3 / GPU Pool Capacity: 8 GPUs，
        一边给出「当前部署在可接受范围内」，读者无从发现这份 plan 根本放不下。
        """
        plan = _build_plan("bf16", "auto").model_copy(
            update={"replicas": 3, "gpu_pool_capacity": 8}
        )
        telemetry = _make_telemetry(count=5, gpu_util=0.55, kv_util=0.45)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert actions == []
        over = analysis["plan_over_capacity"]
        assert over["footprint"] == 12
        assert over["gpus_per_replica"] == 4
        assert over["limit_value"] == 8
        assert over["limit_name"] == "pool capacity"
        # 合法 plan（2 副本 × 4 = 8 卡）不得置位
        ok_plan = _build_plan("bf16", "auto").model_copy(
            update={"replicas": 2, "gpu_pool_capacity": 8}
        )
        ok_analysis = analyze_telemetry(telemetry)
        decide_actions(ok_plan, telemetry, ok_analysis)
        assert "plan_over_capacity" not in ok_analysis

    def test_scale_down_suppressed_when_kv_near_full(self):
        """回归: KV 已在高位时不得缩容，否则「即将 OOM」会变成「马上 OOM」.

        实测：副本 2、GPU 连续 6 窗 15%、KV 92%（dtype 已是 int4，无 dtype 手段），
        旧实现同时给出 scale_replicas 2→1 (risk=low) 与「KV 92% 请人工评估扩容」
        两条互相矛盾的建议；而 `_relieves_kv_pressure` 自己就写明「缩容会抬高单卡
        占用，不能算作缓解」。缩容后单副本 KV 约 92% × 2/1 = 184%。
        """
        plan = _build_plan("int4", "int4")
        telemetry = _make_telemetry(count=6, kv_util=0.92, gpu_util=0.15)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert actions == []
        blocked = analysis["low_util_blocked_by_kv"]
        assert blocked["replicas"] == 2
        assert blocked["windows"] == 6
        assert blocked["projected_kv"] == pytest.approx(0.92 * 2 / 1)
        assert "low_util_unactionable" not in analysis

    def test_kv_suppressed_scale_down_projects_from_blocking_average(self):
        """回归: 拦截由均值触发时，投影不能拿较低的最新值算出「安全」数字.

        10 窗中前 9 窗 KV 99%、最新一窗 40%（均值 93% > 90%，最新未越线），
        缩容仍应被拦截；旧实现投影用最新值 40% × 2 = 80%（低于 90% 高水位），
        报告一边说「KV 压力导致不缩容」，一边给出看似安全的 80%。投影必须
        基于触发拦截的较高值（均值 93% → 186%）。
        """
        plan = _build_plan("int4", "int4")
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=5,
                p95_ttft_ms=500,
                p95_itl_ms=30,
                gpu_utilization=0.15,
                kv_cache_utilization=0.99 if i < 9 else 0.40,
                oom_count=0,
                error_rate=0.001,
            )
            for i in range(10)
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert actions == []
        blocked = analysis["low_util_blocked_by_kv"]
        assert blocked["latest_kv"] == pytest.approx(0.40)
        assert blocked["avg_kv"] > 0.90
        assert blocked["projected_kv"] == pytest.approx(blocked["avg_kv"] * 2 / 1)
        assert blocked["projected_kv"] > 0.90

    def test_scale_down_allowed_when_kv_has_headroom(self):
        """对照: KV 有余量时低利用照样缩容，抑制只针对 KV 高位."""
        plan = _build_plan("int4", "int4")
        telemetry = _make_telemetry(count=6, kv_util=0.50, gpu_util=0.15)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == 1
        assert "low_util_blocked_by_kv" not in analysis
        assert "low_util_deferred_for_scaling" not in analysis

    def test_scale_up_suppresses_scale_down_when_kv_pressure(self):
        """回归: 副本 >1 且同轮要扩容时，不得再生成/披露缩容建议.

        实测副本 2、TTFT 连续 6 窗违反、GPU 15%、KV 92%（int4 无 dtype 手段）：
        旧实现只给副本 1 的情况做了 scaling_up 抑制，副本 2 仍记录
        low_util_blocked_by_kv，报告一边建议 scale_replicas 2→3，一边在
        Unresolved Signals 写「缩容被 KV 压力拦下，先降 max_num_seqs 或换大池」，
        既凭空多出逆向建议又漏掉正在执行的扩容本身就是 KV 缓解手段。现在副本>1
        与副本 1 一致，扩容存在时既不加缩容候选也不写抑制披露。
        """
        plan = _build_plan("int4", "int4").model_copy(
            update={"max_num_seqs": 16}
        )
        telemetry = _make_telemetry(
            count=6, ttft=1500, kv_util=0.92, gpu_util=0.15
        )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert [
            (action.action, action.from_value, action.to_value)
            for action in actions
        ] == [("scale_replicas", 2, 3)]
        assert "low_util_blocked_by_kv" not in analysis
        assert analysis["low_util_deferred_for_scaling"] is True

    def test_latency_fallback_action_suppresses_low_util_cheaper_pool_advice(self):
        """回归: 延迟违反触发换池/改 TP 回退时，不得再劝换更小更便宜的池.

        副本 1、TP1、GPU 15%、KV 30%、TTFT 连续 6 窗违反且池容量仅 1 卡：
        扩容不可行，回退动作为 change_gpu_pool 并说明「suggesting a
        higher-compute GPU pool instead」。旧 scaling_up 只认 scale_replicas
        上调，导致同时置位 low_util_unactionable，报告一边建议换更高算力池，
        一边在 Unresolved Signals 劝人工换更小/更便宜 GPU 池省钱，两条完全相反。
        任何 TTFT/ITL 触发的缓解动作（含无法扩副本时的换池/改 TP 回退）都代表
        本轮在应对延迟容量问题，应抑制该成本建议。
        """
        plan = _build_plan("int4", "int4").model_copy(
            update={
                "replicas": 1,
                "tensor_parallel": 1,
                "max_num_seqs": 16,
                "gpu_pool_capacity": 1,
            }
        )
        telemetry = _make_telemetry(
            count=6, ttft=1500, kv_util=0.30, gpu_util=0.15
        )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert [action.action for action in actions] == ["change_gpu_pool"]
        assert "higher-compute GPU pool instead" in actions[0].reason
        assert "low_util_unactionable" not in analysis
        assert analysis["low_util_deferred_for_scaling"] is True
        report = generate_reconcile_report(
            ReconcileResult(
                actions=actions,
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "smaller/cheaper GPU pool" not in report

    def test_scale_down_reports_capacity_shortfall(self):
        """回归: 缩容同时砍供给，容量余量被压到声明下限以下时必须披露.

        实测：plan 以 2 副本规划、estimated_capacity_headroom=0.21（刚好越过
        minimum_capacity_headroom=0.20），telemetry 连续 6 窗 GPU 15%、KV 30%、
        延迟正常 → 只给出「scale_replicas 2 -> 1 (risk=low, confidence=0.70)」。
        但同一份规划流量压到 1 个副本上，余量按 1 − (1 − 0.21) × 2/1 = −58%
        塌陷：执行后这份配置在规划峰值下已经超载 1.58 倍，报告却把它当无损的
        成本优化。KV 投影已有专门抑制与披露，容量投影同样是缩容的代价。
        """
        plan = _build_plan("bf16", "auto").model_copy(
            update={"estimated_capacity_headroom": 0.21}
        )
        telemetry = _make_telemetry(count=6, kv_util=0.30, gpu_util=0.15)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, minimum_capacity_headroom=0.20
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == 1
        shortfall = analysis["scale_down_capacity_shortfall"]
        assert shortfall["replicas"] == 2
        assert shortfall["target_replicas"] == 1
        assert shortfall["planned_headroom"] == pytest.approx(0.21)
        assert shortfall["projected_headroom"] == pytest.approx(-0.58)
        assert shortfall["minimum_headroom"] == pytest.approx(0.20)
        report = generate_reconcile_report(
            ReconcileResult(
                actions=actions,
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert (
            "Scale-down drops capacity headroom below the declared minimum" in report
        )
        assert "-58%" in report
        assert "(minimum 20%)" in report

    def test_scale_down_capacity_shortfall_at_zero_headroom(self):
        """回归: 合法 headroom=0 的 plan 缩容时不得被当成「字段缺失」跳过披露.

        新生成的 plan 会写 planned_avg_rps/planned_peak_rps；用户声明
        minimum_capacity_headroom=0 时，容量刚好打平的方案 headroom=0 是合法值。
        旧判定 ``headroom > 0`` 把 0 当成未知，跳过 scale_down_capacity_shortfall，
        缩到 1 副本后余量从 0% 塌到 −100% 却只显示 risk=low 的缩容动作。
        旧产物（无 planned 速率字段且 headroom 为默认 0）仍需保持安静。
        """
        plan = _build_plan("bf16", "auto").model_copy(
            update={
                "estimated_capacity_headroom": 0.0,
                "planned_avg_rps": 0.14,
                "planned_peak_rps": 0.5,
            }
        )
        telemetry = _make_telemetry(count=6, kv_util=0.30, gpu_util=0.15)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, minimum_capacity_headroom=0.0
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        shortfall = analysis["scale_down_capacity_shortfall"]
        assert shortfall["planned_headroom"] == pytest.approx(0.0)
        assert shortfall["projected_headroom"] == pytest.approx(-1.0)
        assert shortfall["minimum_headroom"] == pytest.approx(0.0)

        # 旧产物（planned 速率缺失、headroom 为默认 0）不可被误报为 0% 余量
        legacy = _build_plan("bf16", "auto")
        legacy_analysis = analyze_telemetry(telemetry)
        decide_actions(legacy, telemetry, legacy_analysis, constraints=constraints)
        assert "scale_down_capacity_shortfall" not in legacy_analysis

    def test_scale_down_with_ample_capacity_is_quiet(self):
        """对照: 余量充足（0.92 → 0.84）时缩容不提容量代价."""
        plan = _build_plan("bf16", "auto").model_copy(
            update={"estimated_capacity_headroom": 0.92}
        )
        telemetry = _make_telemetry(count=6, kv_util=0.30, gpu_util=0.15)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, minimum_capacity_headroom=0.20
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert "scale_down_capacity_shortfall" not in analysis
        report = generate_reconcile_report(
            ReconcileResult(
                actions=actions,
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "Scale-down drops capacity headroom" not in report

    def test_scale_down_suppression_is_reported(self):
        """抑制必须写进报告：说明「为什么这次不省钱」及投影 KV 占用."""
        plan = _build_plan("int4", "int4")
        telemetry = _make_telemetry(count=6, kv_util=0.92, gpu_util=0.15)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        report = generate_reconcile_report(
            ReconcileResult(
                actions=actions,
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "Scale-down suppressed by KV cache pressure" in report
        assert "184% of the KV budget" in report
        assert "No action needed" not in report

    def test_low_util_suppressed_when_scaling_up(self):
        """回归: 已建议加副本时不得再建议「换更小的池省钱」.

        实测：副本 1、GPU 全程 15%、TTFT 连续违反（max_num_seqs 已在可调下限）→
        主建议 scale_replicas 1→2，同时 Unresolved Signals 声明 GPU 持续偏低、
        请人工换更小的 GPU 池。两条建议方向相反，同一份报告里无法同时执行。
        """
        plan = _build_plan("bf16", "auto").model_copy(
            update={"replicas": 1, "max_num_seqs": 16}
        )
        telemetry = _make_telemetry(count=6, gpu_util=0.15, ttft=1500)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == 2
        assert "low_util_unactionable" not in analysis

    def test_low_util_unactionable_not_duplicated_in_report(self):
        """回归: 单副本不可缩容只报一次，不再叠加泛化的「no scale-down」条目."""
        plan = _build_plan("bf16", "auto").model_copy(update={"replicas": 1})
        telemetry = _make_telemetry(count=5, gpu_util=0.10)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        report = generate_reconcile_report(
            ReconcileResult(
                actions=actions,
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "already at a single replica" in report
        assert "no scale-down was made this cycle" not in report

    def test_low_util_multi_replica_still_scales_down(self, current_plan):
        """对照: 副本数 >1 时低利用仍产出缩容操作，不加标记."""
        telemetry = _make_telemetry(count=5, gpu_util=0.10)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert "low_util_unactionable" not in analysis

    def test_kv_high_and_low_util_unactionable_can_coexist(self):
        """两个 unactionable 标记可以同时置位（输出层须两条都报）.

        场景：KV dtype 已是 int4（最低占用）、副本数已为 1、KV 均值 92%、
        GPU 连续 5 窗 10%、延迟指标正常——两个「有信号但无自动手段」同时成立。
        """
        plan = _build_plan("int4", "int4").model_copy(update={"replicas": 1})
        telemetry = _make_telemetry(count=5, kv_util=0.92, gpu_util=0.10)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert actions == []
        assert analysis.get("kv_high_unactionable") is True
        assert analysis.get("low_util_unactionable") is True

    def test_low_util_with_actionable_kv_high_counts_as_memory_pressure(self):
        """回归: KV 均值偏高且已给出切 dtype 建议时，低利用提示不得劝换更小池.

        实测：副本数 1、GPU 连续偏低、KV 均值 92% 触发 change_kv_cache_dtype
        （为了省显存防 OOM）。旧 has_active_memory_pressure 只看 kv_high_rising/
        unactionable/quality_blocked/OOM，漏掉「KV 偏高但自动手段可用」，报告
        一边建议切 fp8 省显存，一边建议人工换更小的 GPU 池省钱。
        """
        plan = _build_plan("bf16", "auto").model_copy(update={"replicas": 1})
        telemetry = _make_telemetry(count=6, kv_util=0.92, gpu_util=0.10)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "change_kv_cache_dtype"
        assert analysis.get("low_util_unactionable") is True
        report = generate_reconcile_report(
            ReconcileResult(
                actions=actions,
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "this cycle also shows memory pressure" in report
        assert "evaluate a smaller/cheaper GPU pool manually" not in report


class TestReconcileStateLoading:
    """跨周期状态文件读取的健壮性（损坏文件不应让 reconcile 崩溃）."""

    def test_no_state_file_returns_none(self, tmp_path):
        assert load_last_action_window(tmp_path) is None

    def test_valid_state_roundtrip(self, tmp_path):
        save_last_action_window(tmp_path, 12345, "2026-06-20T10:00:00Z")
        assert load_last_action_window(tmp_path) == 12345

    def test_corrupt_json_returns_none(self, tmp_path):
        (tmp_path / "reconcile_state.json").write_text("{not json", encoding="utf-8")
        assert load_last_action_window(tmp_path) is None

    def test_non_numeric_value_returns_none(self, tmp_path):
        """回归: last_action_window 为字符串时不应抛 ValueError 崩溃."""
        (tmp_path / "reconcile_state.json").write_text(
            json.dumps({"last_action_window": "abc"}), encoding="utf-8"
        )
        assert load_last_action_window(tmp_path) is None

    def test_non_dict_payload_returns_none(self, tmp_path):
        """回归: 顶层为 list/str 时不应抛 AttributeError 崩溃."""
        for payload in ([1, 2, 3], "hello"):
            (tmp_path / "reconcile_state.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            assert load_last_action_window(tmp_path) is None

    def test_null_value_returns_none(self, tmp_path):
        (tmp_path / "reconcile_state.json").write_text(
            json.dumps({"last_action_window": None}), encoding="utf-8"
        )
        assert load_last_action_window(tmp_path) is None

    def test_non_utf8_state_file_returns_none(self, tmp_path):
        """回归: 状态文件被写坏成非 UTF-8 时应视作无历史状态.

        断电截断或其他工具按别的编码写回时，read_text 抛 UnicodeDecodeError，
        此前未被捕获，reconcile 会以裸 traceback 崩溃，违背「优雅降级」承诺。
        """
        (tmp_path / "reconcile_state.json").write_bytes(b"\xff\xfe\x00\x01")
        assert load_last_action_window(tmp_path) is None

    def test_concurrent_writers_do_not_steal_shared_tmp(self, tmp_path):
        """回归: 并发写同一目录时唯一临时文件名应消除 replace 竞态.

        此前临时文件固定为 reconcile_state.json.tmp：进程 A 的 replace 会把
        进程 B 正在写的临时文件移走，B 随即报 ENOENT 写入失败。改为带进程号
        的唯一文件名后，多进程并发写全部成功且最终文件始终是有效 JSON。
        """
        script = (
            "import sys; sys.path.insert(0, %r); "
            "from autopilot.reconciler.state import save_last_action_window; "
            "save_last_action_window(%r, 1, '2026-06-20T10:00:00Z')"
        )
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", script % (str(SRC_DIR), str(tmp_path))],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(8)
        ]
        for p in procs:
            _, err = p.communicate()
            assert p.returncode == 0, err
        snapshot = load_state(tmp_path)
        assert snapshot == StateSnapshot(last_action_window=1)
        assert [f.name for f in tmp_path.iterdir()] == ["reconcile_state.json"]

    def test_state_path_is_directory_raises_value_error(self, tmp_path):
        """回归: 状态文件路径被外部创建为目录时，写入应抛 ValueError 而非
        泄漏 IsADirectoryError traceback（CLI 才能转成友好错误）."""
        (tmp_path / "reconcile_state.json").mkdir()
        with pytest.raises(ValueError, match="写入跨周期状态文件失败"):
            save_last_action_window(tmp_path, 12345, "2026-06-20T10:00:00Z")

    def test_output_dir_occupied_by_file_raises_value_error(self, tmp_path):
        """回归: output_dir 被普通文件占用时，临时文件清理也会抛
        NotADirectoryError，旧实现从 except 分支泄漏该异常掩盖原始写入错误，
        违反「写入失败转 ValueError」契约."""
        occupied = tmp_path / "reconcile"
        occupied.write_text("not a directory", encoding="utf-8")
        with pytest.raises(ValueError, match="写入跨周期状态文件失败"):
            save_last_action_window(occupied, 12345, "2026-06-20T10:00:00Z")

    def test_load_state_distinguishes_missing_from_corrupt(self, tmp_path):
        """回归: 「没有历史」与「历史读不出来」必须可区分.

        ``load_last_action_window`` 把两者都折叠成 ``None``，调用方因此无法把
        「冷却历史被丢弃」写进产物：状态文件被截断/改类型时，本轮冷却不生效、
        上一次扩容可能被立刻重复，而产物看起来像「从未有过操作」。
        """
        assert load_state(tmp_path) == StateSnapshot()
        save_last_action_window(tmp_path, 12345, "2026-06-20T10:00:00Z")
        assert load_state(tmp_path) == StateSnapshot(last_action_window=12345)

        state_path = tmp_path / "reconcile_state.json"
        cases = (
            ("{not json", STATE_IGNORED_UNREADABLE),
            (json.dumps([1, 2, 3]), STATE_IGNORED_NOT_A_DICT),
            (json.dumps({"last_action_window": None}), STATE_IGNORED_MISSING_FIELD),
            (json.dumps({"last_action_window": "abc"}), STATE_IGNORED_INVALID_WINDOW),
        )
        for payload, expected in cases:
            state_path.write_text(payload, encoding="utf-8")
            snapshot = load_state(tmp_path)
            assert snapshot.last_action_window is None
            assert snapshot.ignored_reason == expected

    def test_load_state_rejects_non_integer_window_types(self, tmp_path):
        """回归: 数值字符串/浮点/布尔不是合法窗口，不得被 int() 悄悄转换.

        ``{"last_action_window": "12345"}``、``12345.7``、``true``/``false``
        在 JSON 里都不是整数，却被 ``int(value)`` 静默接受（布尔 false 还会
        变成窗口 0，让冷却期直接失效）。文档承诺「字段被改成字符串/改类型」
        会作为历史损坏披露，因此只接受 JSON 整数。
        """
        state_path = tmp_path / "reconcile_state.json"
        for bad in ("12345", 12345.7, True, False, [], {}):
            state_path.write_text(
                json.dumps({"last_action_window": bad}), encoding="utf-8"
            )
            snapshot = load_state(tmp_path)
            assert snapshot.last_action_window is None, bad
            assert snapshot.ignored_reason == STATE_IGNORED_INVALID_WINDOW, bad
        # 对照：正常整数仍被接受
        state_path.write_text(
            json.dumps({"last_action_window": 12345}), encoding="utf-8"
        )
        assert load_state(tmp_path) == StateSnapshot(last_action_window=12345)

    def test_load_state_marks_non_utf8_unreadable(self, tmp_path):
        """非 UTF-8 状态文件同样归为 unreadable，而不是当成「没有历史」."""
        (tmp_path / "reconcile_state.json").write_bytes(b"\xff\xfe\x00\x01")
        assert load_state(tmp_path).ignored_reason == STATE_IGNORED_UNREADABLE

    def test_load_state_rejects_duplicate_keys(self, tmp_path):
        """回归: 状态 JSON 重复键不得静默 last-wins.

        json.loads 默认保留最后一个同名键：手动合并/回滚状态文件留下
        ``{"last_action_window": 12345, "last_action_window": 12346}`` 时，
        解析会悄悄选中后一个窗口——若它是过期值，冷却期长度/是否生效全部错位，
        而产物看起来像一份正常历史。重复键应作为不可用状态披露。
        """
        state_path = tmp_path / "reconcile_state.json"
        state_path.write_text(
            '{"last_action_window": 12345, "last_action_window": 12346}',
            encoding="utf-8",
        )
        snapshot = load_state(tmp_path)
        assert snapshot.last_action_window is None
        assert snapshot.ignored_reason == STATE_IGNORED_DUPLICATE_KEY
        assert load_last_action_window(tmp_path) is None
        # 对照: 无重复键的正常状态仍正常读取
        state_path.write_text(
            '{"last_action_window": 12345, "last_action_timestamp": "2026-06-20T10:00:00Z"}',
            encoding="utf-8",
        )
        assert load_state(tmp_path) == StateSnapshot(last_action_window=12345)


class TestWindowStateParsing:
    """状态文件窗口序号的时间戳解析边界."""

    def test_naive_timestamp_treated_as_utc(self):
        """回归: 无时区后缀的时间戳按 UTC 处理，不崩溃."""
        assert isinstance(window_index("2026-06-20T10:00:00"), int)

    def test_offset_and_z_equivalent(self):
        """显式偏移与 Z 后缀换算出同一窗口序号."""
        assert window_index("2026-06-20T10:00:00Z") == window_index(
            "2026-06-20T18:00:00+08:00"
        )


class TestAtomicWriteGuard:
    """原子写入的 OSError→ValueError 转换."""

    def test_write_failure_raises_value_error(self):
        """目标目录不存在时写入失败，须抛 ValueError 而非裸 OSError."""
        with pytest.raises(ValueError, match="写入文件失败"):
            _atomic_write_text(Path("/nonexistent_dir_xyz_no_perm/f.md"), "x")

    def test_parent_occupied_by_file_raises_value_error(self, tmp_path):
        """回归: 父路径被普通文件占用时，清理临时文件抛 NotADirectoryError
        会掩盖原始写入 OSError，须仍转换并抛出 ValueError."""
        occupied = tmp_path / "occupied"
        occupied.write_text("file", encoding="utf-8")
        with pytest.raises(ValueError, match="写入文件失败"):
            _atomic_write_text(occupied / "report.md", "x")

    def test_concurrent_writers_do_not_steal_shared_tmp(self, tmp_path):
        """回归: 并发写同一目标文件时唯一临时文件名应消除 replace 竞态.

        此前临时文件固定为 <name>.tmp：先完成的 os.replace 会把另一进程
        正在写的临时文件移走，后者随即报 ENOENT 写入失败（实测 8 进程
        全部失败）。改为带进程号的唯一文件名后并发写全部成功。
        """
        script = (
            "import sys; sys.path.insert(0, %r); "
            "from pathlib import Path; "
            "from autopilot.orchestrator import _atomic_write_text; "
            "_atomic_write_text(Path(%r), 'x' * 2000)"
        )
        target = str(tmp_path / "plan.yaml")
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", script % (SRC_DIR, target)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(8)
        ]
        for p in procs:
            _, err = p.communicate()
            assert p.returncode == 0, err
        assert [f.name for f in tmp_path.iterdir()] == ["plan.yaml"]


class TestWindowGranularity:
    """「连续窗口」按窗口计数：重复行不能凑数，缺窗口也不能拼成连续."""

    def _records(self, stamps: list[str], ttft: float = 920) -> list[TelemetryRecord]:
        return [
            TelemetryRecord(
                timestamp=stamp,
                request_rate=10.0,
                queue_depth=5,
                p95_ttft_ms=ttft,
                p95_itl_ms=30,
                gpu_utilization=0.6,
                kv_cache_utilization=0.7,
            )
            for stamp in stamps
        ]

    def test_duplicate_rows_in_one_window_do_not_confirm(self, current_plan):
        """回归: 同一 5 分钟窗口内 3 行记录只算 1 个窗口，不触发调整.

        导出重试会把同一窗口写成多行；按行计数会让一次观测凑满「3 个连续窗口」，
        绕过防震荡确认并产出错误的扩缩容建议。
        """
        telemetry = self._records(
            [
                "2026-06-20T10:00:00Z",
                "2026-06-20T10:01:00Z",
                "2026-06-20T10:02:00Z",
            ]
        )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert actions == []
        assert analysis["pending_ttft_violations"] == 1

    def test_window_gap_breaks_consecutive_streak(self, current_plan):
        """回归: 中间缺窗口时不能把两侧记录拼成「连续违反」."""
        telemetry = self._records(
            [
                "2026-06-20T10:00:00Z",
                "2026-06-20T13:00:00Z",
                "2026-06-20T13:05:00Z",
            ]
        )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert actions == []
        assert analysis["pending_ttft_violations"] == 2

    def test_contiguous_windows_still_confirm(self, current_plan):
        """对照: 真正相邻的 3 个窗口仍按原逻辑触发调整."""
        telemetry = self._records(
            [
                "2026-06-20T13:00:00Z",
                "2026-06-20T13:05:00Z",
                "2026-06-20T13:10:00Z",
            ]
        )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert "pending_ttft_violations" not in analysis

    def test_pending_violation_flagged_instead_of_healthy(self, current_plan):
        """回归: 未达确认阈值时标记「确认中」，输出层据此不声称部署健康."""
        telemetry = self._records(
            ["2026-06-20T13:00:00Z", "2026-06-20T13:05:00Z"]
        )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert actions == []
        assert analysis["pending_ttft_violations"] == 2
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[],
                analysis_summary=analysis,
                current_plan=current_plan.model_dump(),
            )
        )
        assert "below the 3-window confirmation threshold" in report
        assert "No action needed" not in report

    def test_confirmed_streak_survives_cooldown_suppression(self, current_plan):
        """回归: 已达确认阈值但被冷却压制的轮次必须披露 streak 数.

        达阈值时 streak 只存在于 action.reason 里；动作被冷却丢弃后若不补写
        pending 键，读者反而看不到违规已持续多久（与 1-2 窗场景披露不对称）。
        """
        telemetry = self._records(
            [
                "2026-06-20T13:00:00Z",
                "2026-06-20T13:05:00Z",
                "2026-06-20T13:10:00Z",
            ]
        )
        analysis = analyze_telemetry(telemetry)
        window = window_index("2026-06-20T13:10:00Z")
        guard = SafeguardEngine(
            cooldown_windows=3, last_action_window=window, current_window=window
        )
        actions = decide_actions(
            current_plan, telemetry, analysis, safeguard=guard
        )
        assert actions == []
        assert analysis["pending_ttft_violations"] == 3
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[],
                analysis_summary=analysis,
                current_plan=current_plan.model_dump(),
            )
        )
        assert "TTFT SLO violated for 3 consecutive window(s)" in report
        assert "no action was made this cycle" in report
        assert "No action needed" not in report

    def test_confirmed_streak_names_the_cooldown_as_the_holder(self, current_plan):
        """回归: 冷却期压制时，报告要把「已达阈值的违反」与上一条被压制建议连起来.

        `SafeguardEngine.is_allowed` 只有冷却与单次单操作两条规则：动作被压制时
        原因只有冷却期这一条。报告若只写「no action was made this cycle」，读者
        就得自己把上一段（被压制的是哪条建议、触发原因是什么）拼回来。
        """
        telemetry = self._records(
            [
                "2026-06-20T13:00:00Z",
                "2026-06-20T13:05:00Z",
                "2026-06-20T13:10:00Z",
            ]
        )
        analysis = analyze_telemetry(telemetry)
        window = window_index("2026-06-20T13:10:00Z")
        guard = SafeguardEngine(
            cooldown_windows=3, last_action_window=window, current_window=window
        )
        actions = decide_actions(
            current_plan, telemetry, analysis, safeguard=guard
        )
        assert actions == []
        assert analysis["pending_ttft_violations"] == 3
        # 编排层在此处补写冷却期标记与被打回的建议（见 orchestrator 的对应分支）。
        analysis["cooldown_blocked"] = True
        assert analysis["cooldown_blocked_origin"] == "ttft"
        analysis["cooldown_blocked_action"] = {
            "action": "scale_replicas",
            "field": "replicas",
            "from_value": 2,
            "to_value": 3,
            "reason": "TTFT SLO violated for 3 consecutive windows",
            "origin": analysis["cooldown_blocked_origin"],
        }
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[],
                analysis_summary=analysis,
                current_plan=current_plan.model_dump(),
            )
        )
        assert "held by the post-action cooldown" in report
        assert "is the suppressed suggestion above" in report
        assert "No action needed" not in report

    def test_confirmed_low_util_streak_survives_suppression(self, current_plan):
        """回归: 达缩容阈值但被冷却压制的轮次同样披露 streak 数."""
        plan = current_plan
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T13:{5 * i:02d}:00Z",
                request_rate=10.0,
                queue_depth=0,
                p95_ttft_ms=100,
                p95_itl_ms=30,
                gpu_utilization=0.10,
                kv_cache_utilization=0.20,
            )
            for i in range(5)
        ]
        analysis = analyze_telemetry(telemetry)
        window = window_index("2026-06-20T13:20:00Z")
        guard = SafeguardEngine(
            cooldown_windows=3, last_action_window=window, current_window=window
        )
        actions = decide_actions(plan, telemetry, analysis, safeguard=guard)
        assert actions == []
        assert analysis["pending_low_util_windows"] == 5
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[],
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "GPU utilization low for 5 consecutive window(s)" in report
        assert "no scale-down was made this cycle" in report

    def test_suppressed_pool_suggestion_renders_manual_selection(self, current_plan):
        """回归: 被冷却压制的换池建议不得渲染成空箭头.

        change_gpu_pool 的 to_value 留空待人工选定。冷却压制披露若直接拼
        to_value，会显示 "h800-sxm -> )" 这样的空箭头；主路径已有「需人工
        指定目标池」分支，压制披露必须同样处理。
        """
        plan = _build_plan("fp8", "fp8")
        plan.max_num_seqs = MIN_MAX_NUM_SEQS
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T13:{5 * i:02d}:00Z",
                request_rate=10.0,
                queue_depth=5,
                p95_ttft_ms=100,
                p95_itl_ms=30,
                gpu_utilization=0.6,
                kv_cache_utilization=0.97,
            )
            for i in range(3)
        ]
        analysis = analyze_telemetry(telemetry)
        window = window_index("2026-06-20T13:10:00Z")
        guard = SafeguardEngine(
            cooldown_windows=3, last_action_window=window, current_window=window
        )
        actions = decide_actions(plan, telemetry, analysis, safeguard=guard)
        assert actions == []
        # orchestrator 在 decide_actions 后把被压制动作补写进 analysis：
        # 这里按 orchestrator.reconcile_workflow L372-L384 的逻辑手工补写，
        # 直接回归渲染分支。
        blocked = guard.blocked_action
        assert blocked is not None and blocked.action == "change_gpu_pool"
        assert blocked.to_value == ""
        analysis["cooldown_blocked"] = True
        analysis["cooldown_blocked_action"] = {
            "action": blocked.action,
            "field": blocked.field,
            "from_value": blocked.from_value,
            "to_value": blocked.to_value,
        }
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[],
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "target requires manual selection" in report
        assert "-> )." not in report

    def test_observed_load_far_above_plan_is_flagged(self, current_plan):
        """回归: 观测速率远超规划速率时必须声明「方案已过期」.

        plan 里的容量、延迟与副本数都按 traffic.jsonl 的速率算出。示例场景 1 规划
        峰值 0.5 RPS，而 telemetry 实测 21 RPS（42 倍）：这时 TTFT 违反说明的是
        规划输入过期，而不是「只差几个副本」。此前报告只给出扩副本动作，不提这层
        前提，读者会把结论当成本方案的真实容量上限。
        """
        plan = current_plan.model_copy(
            update={"planned_avg_rps": 0.14, "planned_peak_rps": 0.5}
        )
        telemetry = _make_growing_queue_telemetry()
        analysis = analyze_telemetry(telemetry)
        decide_actions(plan, telemetry, analysis)
        beyond = analysis["load_beyond_plan"]
        assert beyond["observed_peak_rps"] == 10.0
        assert beyond["ratio"] == pytest.approx(20.0)
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[], analysis_summary=analysis, current_plan=plan.model_dump()
            )
        )
        assert "Observed load is far above the planning assumption" in report
        assert "20× more" in report
        assert "re-run `plan` with traffic that matches the observed rate" in report

    def test_load_at_exact_factor_with_float_noise_is_not_flagged(
        self, current_plan
    ):
        """回归: 观测峰值数学上恰为规划峰值 2 倍时，浮点噪声不得误报方案过期.

        2×0.3 的阈值是 0.6，若监控导出的观测值比该浮点值高 1 ulp（0.6000000000000001），
        旧实现用严格 ``>`` 判为「远超规划假设」，报告还会把 ratio 用 ``:.0f`` 印成
        「2× more」——文字声称超出 2 倍，数字却正好是 2 倍，自相矛盾。
        """
        plan = current_plan.model_copy(
            update={"planned_peak_rps": 0.3, "planned_avg_rps": 0.1}
        )
        boundary = math.nextafter(0.6, math.inf)
        telemetry = _make_telemetry(count=3)
        telemetry = [
            record.model_copy(update={"request_rate": boundary}) for record in telemetry
        ]
        analysis = analyze_telemetry(telemetry)
        decide_actions(plan, telemetry, analysis)
        assert "load_beyond_plan" not in analysis

        above = [
            record.model_copy(update={"request_rate": 0.61}) for record in telemetry
        ]
        analysis_above = analyze_telemetry(above)
        decide_actions(plan, above, analysis_above)
        assert "load_beyond_plan" in analysis_above

    def test_load_within_plan_factor_is_not_flagged(self, current_plan):
        """对照: 观测速率在规划峰值的 2 倍以内时不告警，避免噪声."""
        plan = current_plan.model_copy(
            update={"planned_avg_rps": 0.14, "planned_peak_rps": 10.0}
        )
        telemetry = _make_growing_queue_telemetry()
        analysis = analyze_telemetry(telemetry)
        decide_actions(plan, telemetry, analysis)
        assert "load_beyond_plan" not in analysis
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[], analysis_summary=analysis, current_plan=plan.model_dump()
            )
        )
        assert "Observed load is far above the planning assumption" not in report

    def test_plan_with_peak_but_no_avg_rps_does_not_crash(self, current_plan):
        """回归: 只有峰值没有均值时，报告不得用 `{None:.2f}` 崩掉.

        `planned_avg_rps` 是可选字段；`beyond.get('planned_avg_rps', 0)` 在「键存在
        但值为 None」时返回 None，`f"{None:.2f}"` 直接抛
        `TypeError: unsupported format string passed to NoneType.__format__`。
        同一段话在报告开头的 `_unresolved_notes` 里已经按「均值可为 None」处理，
        两处口径必须一致：缺均值就只报峰值。
        """
        plan = current_plan.model_copy(
            update={"planned_avg_rps": None, "planned_peak_rps": 0.5}
        )
        telemetry = _make_growing_queue_telemetry()
        analysis = analyze_telemetry(telemetry)
        decide_actions(plan, telemetry, analysis)
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[], analysis_summary=analysis, current_plan=plan.model_dump()
            )
        )
        assert "is out of date" in report
        assert "sized for 0.50 req/s," in report
        assert "(avg" not in report

    def test_plan_without_planned_rps_skips_load_comparison(self, current_plan):
        """旧 plan 文件没有规划速率：不得凭空比较或告警."""
        assert current_plan.planned_peak_rps is None
        telemetry = _make_growing_queue_telemetry()
        analysis = analyze_telemetry(telemetry)
        decide_actions(current_plan, telemetry, analysis)
        assert "load_beyond_plan" not in analysis

    def test_pending_itl_violation_flagged(self, current_plan):
        """回归: ITL 连续违反未达 3 窗时同样标记「确认中」并写进报告."""
        telemetry = []
        for stamp in ["2026-06-20T13:00:00Z", "2026-06-20T13:05:00Z"]:
            telemetry.append(
                TelemetryRecord(
                    timestamp=stamp,
                    request_rate=10.0,
                    queue_depth=1,
                    p95_ttft_ms=500,
                    p95_itl_ms=60,
                    gpu_utilization=0.85,
                    kv_cache_utilization=0.5,
                )
            )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert actions == []
        assert analysis["pending_itl_violations"] == 2
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[],
                analysis_summary=analysis,
                current_plan=current_plan.model_dump(),
            )
        )
        assert "ITL SLO violated for 2 consecutive window(s)" in report

    def test_pending_low_utilization_flagged(self, current_plan):
        """回归: GPU 利用率偏低但未达 5 窗缩容阈值时标记「确认中」而非报健康."""
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T13:{i * 5:02d}:00Z",
                request_rate=1.0,
                queue_depth=0,
                p95_ttft_ms=200,
                p95_itl_ms=20,
                gpu_utilization=0.1,
                kv_cache_utilization=0.1,
            )
            for i in range(4)
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert actions == []
        assert analysis["pending_low_util_windows"] == 4
        report = generate_reconcile_report(
            ReconcileResult(
                actions=[],
                analysis_summary=analysis,
                current_plan=current_plan.model_dump(),
            )
        )
        assert "GPU utilization low for 4 consecutive window(s)" in report
        assert "No action needed" not in report


class TestUnaddressedLatencyDisclosure:
    """动作不处置延迟违反时，延迟 streak 不能随被丢弃的 reason 一起消失."""

    def _memory_bound_plan(self, current_plan: DeploymentPlan) -> DeploymentPlan:
        """并发已在下限的计划：OOM 只能退化到切 KV dtype / 换池."""
        return current_plan.model_copy(
            update={"max_num_seqs": MIN_MAX_NUM_SEQS, "precision": "bf16"}
        )

    def _records(
        self,
        windows: int,
        *,
        oom: int = 0,
        ttft: float = 1600,
        itl: float = 80,
        queue_depth: int = 70,
        gpu: float = 0.95,
    ) -> list[TelemetryRecord]:
        return [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{5 * i:02d}:00Z",
                request_rate=0.4,
                queue_depth=queue_depth,
                p95_ttft_ms=ttft,
                p95_itl_ms=itl,
                gpu_utilization=gpu,
                kv_cache_utilization=0.97,
                oom_count=oom,
                error_rate=0.001,
            )
            for i in range(windows)
        ]

    def test_memory_action_keeps_latency_violations_visible(self, current_plan):
        """回归: OOM 触底后只切 KV dtype，TTFT/ITL 连续违反必须仍然披露.

        实测 6 个窗口 TTFT 1600ms（阈值 800ms）、ITL 80ms（阈值 45ms）、KV 97%、
        OOM 12 次时，产物里只有 change_kv_cache_dtype，延迟越线在 CLI 与
        decision_log 中一个字都没有——读者会把「换 dtype」当成延迟问题的处置。
        """
        plan = self._memory_bound_plan(current_plan)
        telemetry = self._records(6, oom=2)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert [a.action for a in actions] == ["change_kv_cache_dtype"]
        assert analysis["unaddressed_ttft_violations"] == {
            "windows": 6,
            "latest_ms": 1600.0,
            "threshold_ms": 800.0,
            "action": "change_kv_cache_dtype",
            "mitigating": False,
        }
        assert analysis["unaddressed_itl_violations"]["windows"] == 6
        assert "pending_ttft_violations" not in analysis
        report = generate_reconcile_report(
            ReconcileResult(
                actions=actions,
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "TTFT SLO violated for 6 consecutive window(s)" in report
        assert "does not address it" in report
        assert "Not Healthy" in report or "not a statement" in report

    def test_unaddressed_latency_report_keeps_boundary_precision(
        self, current_plan
    ):
        """回归: 报告里未处置延迟行也不能把 800.4ms 取整成 800ms 对上 800ms 阈值."""
        plan = self._memory_bound_plan(current_plan)
        telemetry = self._records(3, ttft=800.4, itl=45.0)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert [a.action for a in actions] == ["change_kv_cache_dtype"]
        assert analysis["unaddressed_ttft_violations"]["latest_ms"] == 800.4
        assert analysis["unaddressed_ttft_violations"]["threshold_ms"] == 800.0
        report = generate_reconcile_report(
            ReconcileResult(
                actions=actions,
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "- TTFT: avg=800.4ms, max=800.4ms" in report
        assert "latest 800.4ms vs the 800ms limit" in report
        assert "latest 800ms vs the 800ms limit" not in report

    def test_ttft_action_still_discloses_itl_breach(self, current_plan):
        """回归: 动作只为 TTFT 选档时，同时越线的 ITL 不得跟着沉默.

        TTFT 与 ITL 在 elif 链里互斥：实测 TTFT 1600ms（阈值 800ms）+ ITL 80ms
        （阈值 45ms）连续 6 窗越线时，动作 reason 只写 TTFT streak，ITL 的 1.8 倍
        越线在 CLI 与 decision_log 中一个字都没有。
        """
        plan = self._memory_bound_plan(current_plan)
        telemetry = self._records(6, queue_depth=70)
        for record in telemetry:
            record.gpu_utilization = 0.6
            record.kv_cache_utilization = 0.4
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert [a.action for a in actions] == ["scale_replicas"]
        # 动作就是为 TTFT 选的档，reason 已写明，不重复；ITL 没有进入任何 reason。
        assert "unaddressed_ttft_violations" not in analysis
        itl = analysis["unaddressed_itl_violations"]
        assert itl["windows"] == 6
        assert itl["mitigating"] is True
        report = generate_reconcile_report(
            ReconcileResult(
                actions=actions,
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "ITL SLO violated for 6 consecutive window(s)" in report
        assert "was not sized for it" in report
        assert "does not address it" not in report

    def test_only_confirmed_metric_is_disclosed(self, current_plan):
        """只披露真正连续越线的那个指标：TTFT 正常、ITL 越线时不得带出 TTFT."""
        plan = self._memory_bound_plan(current_plan)
        telemetry = self._records(6, oom=2, ttft=200)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert [a.action for a in actions] == ["change_kv_cache_dtype"]
        assert "unaddressed_ttft_violations" not in analysis
        assert analysis["unaddressed_itl_violations"]["windows"] == 6

    def test_batch_reduction_for_kv_still_discloses_latency_breach(self, current_plan):
        """回归: KV 临界只能降批量时，延迟 streak 不得因为「降批量也算降排队」消失.

        实测 max_num_seqs=64、KV 97%、TTFT 连续 6 窗 1600ms（阈值 800ms）、
        ITL 80ms（阈值 45ms）时，本轮动作只有 adjust_max_num_seqs 64 -> 48
        （按 KV 水位算的档位），CLI 与 decision_log 对 2 倍越线一字不提。
        """
        plan = current_plan.model_copy(
            update={"max_num_seqs": 64, "precision": "bf16", "kv_cache_dtype": "bf16"}
        )
        telemetry = self._records(6, gpu=0.9)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert [a.action for a in actions] == ["adjust_max_num_seqs"]
        assert actions[0].to_value < actions[0].from_value
        breach = analysis["unaddressed_ttft_violations"]
        assert breach["windows"] == 6
        assert breach["mitigating"] is True
        assert analysis["unaddressed_itl_violations"]["mitigating"] is True
        report = generate_reconcile_report(
            ReconcileResult(
                actions=actions,
                analysis_summary=analysis,
                current_plan=plan.model_dump(),
            )
        )
        assert "TTFT SLO violated for 6 consecutive window(s)" in report
        assert "was not sized for it" in report
        assert "does not address it" not in report

    def test_latency_selected_action_does_not_repeat_its_own_streak(self, current_plan):
        """对照: 动作本身就是为延迟违反选的档时，不再重复披露（避免同一件事写两遍）."""
        plan = current_plan.model_copy(update={"max_num_seqs": 16, "precision": "bf16"})
        telemetry = self._records(4, queue_depth=5, gpu=0.6)
        for record in telemetry:
            record.kv_cache_utilization = 0.4
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert [a.action for a in actions] == ["scale_replicas"]
        assert "unaddressed_ttft_violations" not in analysis
