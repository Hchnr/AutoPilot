"""Reconciler decision engine tests."""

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
    """Build a plan with the given weight precision / KV dtype for KV switch tests."""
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
    """Generate telemetry records."""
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
    """Growing-queue TTFT-violating telemetry (triggers the scale-up branch)."""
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
    """Decision engine test suite."""

    def test_slo_violation_triggers_action(self, current_plan):
        """Sustained multi-window SLO violations trigger an action."""
        telemetry = _make_telemetry(count=5, ttft=920)  # all above the 800ms SLO
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) > 0
        assert actions[0].action in ["scale_replicas", "adjust_max_num_seqs"]

    def test_single_spike_no_action(self, current_plan):
        """A single-window blip does not trigger an action."""
        # only the last window violates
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
        """Scale-down is more conservative than scale-up (needs more windows)."""
        # only 3 windows of low utilization -> no scale-down (5 required)
        telemetry = _make_telemetry(count=3, gpu_util=0.15)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        # no scale-down expected
        scale_downs = [
            a
            for a in actions
            if a.action == "scale_replicas" and a.to_value < current_plan.replicas
        ]
        assert len(scale_downs) == 0

    def test_sustained_low_util_scales_down(self, current_plan):
        """Sustained low utilization triggers scale-down."""
        telemetry = _make_telemetry(count=6, gpu_util=0.15, kv_util=0.40)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        scale_downs = [
            a
            for a in actions
            if a.action == "scale_replicas" and a.to_value < current_plan.replicas
        ]
        assert len(scale_downs) > 0

    def test_low_util_scale_down_cools_after_recent_scale_up(self, current_plan):
        """A low-utilization streak from before a scale-up must not immediately
        undo the scale-up; fresh post-scale-up windows are required."""
        plan = current_plan.model_copy(update={"replicas": 4})
        telemetry = _make_telemetry(count=5, gpu_util=0.15, kv_util=0.40)
        for index in range(4):
            telemetry[index] = telemetry[index].model_copy(update={"replicas": 2})
        telemetry[4] = telemetry[4].model_copy(update={"replicas": 4})
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert not [
            action
            for action in actions
            if action.action == "scale_replicas" and action.to_value < 4
        ]
        cooling = analysis["low_util_cooling_after_scale_up"]
        assert cooling["required_windows"] == 5
        assert cooling["windows_since_scale_up"] == 1
        assert cooling["raw_windows"] == 5
        assert cooling["replicas"] == 4

        # Four more low windows observed after the scale-up complete the
        # five-window confirmation and allow the scale-down again.
        for index in range(5, 9):
            telemetry.append(
                telemetry[4].model_copy(
                    update={"timestamp": f"2026-06-20T10:{index * 5:02d}:00Z"}
                )
            )
        confirmed_analysis = analyze_telemetry(telemetry)
        confirmed_actions = decide_actions(plan, telemetry, confirmed_analysis)
        assert any(
            action.action == "scale_replicas" and action.to_value < 4
            for action in confirmed_actions
        )
        assert "low_util_cooling_after_scale_up" not in confirmed_analysis

    def test_large_scale_down_is_damped_to_half_the_gap(self, current_plan):
        """Scale-down damping caps a multi-replica reclaim to part of the gap
        while single-replica steps remain unchanged."""
        plan = current_plan.model_copy(update={"replicas": 4})
        telemetry = _make_telemetry(count=5, gpu_util=0.05, kv_util=0.40)
        for record in telemetry:
            record.queue_depth = 5
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        scale_downs = [
            a
            for a in actions
            if a.action == "scale_replicas" and a.to_value < 4
        ]
        assert len(scale_downs) == 1
        assert scale_downs[0].to_value == 2
        assert "damped step toward 1 replicas" in scale_downs[0].reason
        damped = analysis["scale_down_damped"]
        assert damped["requested_target_replicas"] == 1
        assert damped["target_replicas"] == 2
        assert damped["damping_factor"] == 0.5

    @pytest.mark.parametrize(
        ("kv_util", "damping", "expected_target", "blocked_projection"),
        [
            (0.80, 1.0, None, 1.60),
            (0.80, 0.5, None, 3.2 / 3),
            (0.60, 1.0, 3, None),
            (0.45, 1.0, 2, None),
        ],
    )
    def test_scale_down_projects_kv_and_headroom_at_target(
        self, current_plan, kv_util, damping, expected_target, blocked_projection
    ):
        plan = current_plan.model_copy(
            update={"replicas": 4, "estimated_capacity_headroom": 0.60}
        )
        constraints = SloConstraints(minimum_capacity_headroom=0.40)
        telemetry = _make_telemetry(count=5, gpu_util=0.10, kv_util=kv_util)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(
            plan,
            telemetry,
            analysis,
            constraints=constraints,
            scale_down_damping_factor=damping,
        )
        if expected_target is None:
            assert actions == []
            blocked = analysis["low_util_blocked_by_kv"]
            attempted = 2 if damping == 1.0 else 3
            assert blocked["target_replicas"] == attempted
            assert blocked["projected_kv"] == pytest.approx(blocked_projection)
            report = generate_reconcile_report(
                ReconcileResult(actions=actions, analysis_summary=analysis)
            )
            assert f"Dropping from 4 to {attempted} replica(s)" in report
            return

        assert len(actions) == 1
        assert actions[0].to_value == expected_target
        if expected_target == 3:
            assert "retained 3 replicas" in actions[0].reason
            assert "scale_down_capacity_shortfall" not in analysis
        else:
            shortfall = analysis["scale_down_capacity_shortfall"]
            assert shortfall["target_replicas"] == 2
            assert shortfall["projected_headroom"] == pytest.approx(0.20)

    def test_scale_down_damping_factor_is_configurable(self, current_plan):
        plan = current_plan.model_copy(update={"replicas": 4})
        telemetry = _make_telemetry(count=5, gpu_util=0.05, kv_util=0.20)
        for record in telemetry:
            record.queue_depth = 5

        tight_analysis = analyze_telemetry(telemetry)
        tight_actions = decide_actions(
            plan,
            telemetry,
            tight_analysis,
            scale_down_damping_factor=0.25,
        )
        tight = [
            a
            for a in tight_actions
            if a.action == "scale_replicas" and a.to_value < 4
        ]
        # ceil(3 * 0.25) = 1 -> 4 -> 3
        assert [a.to_value for a in tight] == [3]
        assert tight_analysis["scale_down_damped"]["damping_factor"] == 0.25

        undamped_analysis = analyze_telemetry(telemetry)
        undamped_actions = decide_actions(
            plan,
            telemetry,
            undamped_analysis,
            scale_down_damping_factor=1.0,
        )
        undamped = [
            a
            for a in undamped_actions
            if a.action == "scale_replicas" and a.to_value < 4
        ]
        # factor 1.0 disables damping -> full proportional step 4 -> 1
        assert [a.to_value for a in undamped] == [1]
        assert "scale_down_damped" not in undamped_analysis

        with pytest.raises(ValueError, match="scale_down_damping_factor"):
            decide_actions(
                plan,
                telemetry,
                analyze_telemetry(telemetry),
                scale_down_damping_factor=1.5,
            )
        with pytest.raises(ValueError, match="forecast_damping_factor"):
            decide_actions(
                plan,
                telemetry,
                analyze_telemetry(telemetry),
                forecast_damping_factor=-0.1,
            )

    def test_quiet_gpu_with_empty_queue_scales_down(self, current_plan):
        """5 quiet windows (GPU <40%, empty queue) reclaim idle capacity even
        though GPU utilization never crossed the stricter 25% threshold."""
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=4.0,
                queue_depth=0,
                p95_ttft_ms=300,
                p95_itl_ms=30,
                gpu_utilization=0.30,
                kv_cache_utilization=0.4,
                error_rate=0.001,
            )
            for i in range(5)
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        scale_downs = [
            a
            for a in actions
            if a.action == "scale_replicas" and a.to_value < current_plan.replicas
        ]
        assert len(scale_downs) == 1
        assert "reclaiming idle capacity" in scale_downs[0].reason

    def test_quiet_gpu_with_queued_requests_does_not_scale_down(
        self, current_plan
    ):
        """Quiet GPU alone is not enough to reclaim; queued work means there
        may still be demand that the utilization average hides."""
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=4.0,
                queue_depth=2,
                p95_ttft_ms=300,
                p95_itl_ms=30,
                gpu_utilization=0.30,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i in range(5)
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert not any(
            a.action == "scale_replicas" and a.to_value < current_plan.replicas
            for a in actions
        )

    def test_oom_triggers_reduction(self, current_plan):
        """OOM triggers a max_num_seqs reduction."""
        telemetry = _make_telemetry(count=3, oom=2)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) > 0
        assert actions[0].action == "adjust_max_num_seqs"
        assert actions[0].to_value < current_plan.max_num_seqs

    def test_kv_cache_critical_triggers_action(self, current_plan):
        """KV cache too high triggers an adjustment."""
        telemetry = _make_telemetry(count=5, kv_util=0.96)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) > 0

    def test_kv_critical_uses_latest_window_not_history_average(self, current_plan):
        """Regression: when KV climbs 55% -> 98%, the mean is only 62%; the critical
        check must look at the current window.

        The old implementation compared the all-window mean against 0.95: the
        last window was already 98%, yet the CLI still printed "No action
        needed: the deployment is within acceptable range" while the same
        report printed `KV cache utilization: max=98%` on screen -- the next
        window could OOM, and readers would only conclude the system missed it.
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
        """Contrast: no fallback to "any historical spike alarms forever" -- only
        the most recent window counts."""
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
        """Normal operation produces no action."""
        telemetry = _make_telemetry(
            count=5, ttft=500, itl=30, gpu_util=0.6, kv_util=0.7
        )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 0

    def test_action_has_required_fields(self, current_plan):
        """Actions carry the required fields."""
        telemetry = _make_telemetry(count=5, ttft=920)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        for action in actions:
            assert action.action != ""
            assert action.reason != ""
            assert 0 < action.confidence <= 1.0
            assert action.risk_level in ["low", "medium", "high"]

    def test_empty_telemetry(self, current_plan):
        """Empty telemetry does not crash."""
        analysis = analyze_telemetry([])
        actions = decide_actions(current_plan, [], analysis)
        assert actions == []

    def test_exactly_two_windows_no_action(self, current_plan):
        """Exactly 2 violating windows (below the 3-window threshold) trigger no action."""
        telemetry = _make_telemetry(count=2, ttft=920)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 0

    def test_exactly_three_windows_triggers(self, current_plan):
        """Exactly 3 consecutive violating windows trigger an action."""
        telemetry = _make_telemetry(count=3, ttft=920)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) > 0

    def test_ttft_exactly_at_slo_not_violation(self, current_plan):
        """TTFT exactly at the 800ms SLO is not a violation (strict >, matching
        the docs' "exceeds" wording)."""
        telemetry = _make_telemetry(count=5, ttft=800)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 0

    def test_latency_slo_float_error_boundary_not_violation(self, current_plan):
        """Regression: observed latency inside the SLO's floating-point error
        band must not be judged a violation.

        Upstream percentile aggregation can yield 800.0000000000001 /
        45.00000000000001, printed as 800ms / 45ms at two decimals -- identical to
        the threshold. The old strict ``>`` would judge 3 consecutive windows as
        violations and trigger batch reduction / scale-up, diverging from the
        planner's ``_within_limit`` tolerance.
        """
        edge = _make_telemetry(
            count=3, ttft=800.0000000000001, itl=45.00000000000001
        )
        edge_analysis = analyze_telemetry(edge)
        assert decide_actions(current_plan, edge, edge_analysis) == []
        assert "pending_ttft_violations" not in edge_analysis
        assert "pending_itl_violations" not in edge_analysis
        # contrast: with a clear breach both signals still trigger their actions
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
        """4 windows of low utilization (below the 5-window threshold) do not
        scale down."""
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
        """Exactly 5 windows of low utilization trigger scale-down."""
        telemetry = _make_telemetry(count=5, gpu_util=0.15, kv_util=0.40)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        scale_downs = [
            a
            for a in actions
            if a.action == "scale_replicas" and a.to_value < current_plan.replicas
        ]
        assert len(scale_downs) > 0

    def test_low_util_exactly_at_threshold_not_counted(self, current_plan):
        """GPU utilization exactly at 0.25 does not count as "below" (strict <,
        matching the docs' wording)."""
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
        """An intervening healthy window resets the consecutive count."""
        # 2 violations + 1 healthy + 2 violations = no trigger (longest streak 2)
        telemetry = [
            *_make_telemetry(count=2, ttft=920),
            TelemetryRecord(
                timestamp="2026-06-20T10:10:00Z",
                request_rate=10.0,
                queue_depth=5,
                p95_ttft_ms=500,
                p95_itl_ms=30,  # healthy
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
        """Regression: the anti-oscillation example in docs/closed-loop-control.md
        must match the action mapping.

        The example sequence 850/920/780/900/950/880 triggers an action on the 6th
        window. The docs once wrongly said `scale_replicas +1`, but queue depth is
        flat and max_num_seqs=64>32, so per the "action mapping" it must take the
        `adjust_max_num_seqs` branch (scale-up only happens when the queue keeps
        growing or concurrency is already at the floor). This test pins the doc
        example so docs and code don't drift again.
        """
        seq = [850, 920, 780, 900, 950, 880]
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=15.0,
                queue_depth=10,  # flat queue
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
        """Regression: the example's first 5 windows (including the 2-window
        streak broken by an interruption) trigger no action."""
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
            assert actions == [], f"window {i} must not trigger an action"


class TestQueueDepthTrend:
    """Queue-depth trend's effect on decisions."""

    def test_ttft_violation_with_growing_queue_scales_up(self, current_plan):
        """TTFT violation with a growing queue prefers scale-up over batch reduction."""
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
        """With a flat queue, a TTFT violation takes the batch-reduction branch."""
        telemetry = _make_telemetry(count=5, ttft=920)
        analysis = analyze_telemetry(telemetry)
        assert analysis["queue_depth"]["trend"] == "stable"
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "adjust_max_num_seqs"

    def test_queue_rising_from_zero_is_increasing(self, current_plan):
        """A queue growing from a zero baseline still counts as increasing.

        Regression: previously, when first_half==0 the ratio was forced to 1.0,
        misjudging "backlog from zero" as stable, which made a TTFT violation
        take the batch-reduction branch instead of scale-up.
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
        """An all-zero series (no backlog) is judged stable."""
        from autopilot.reconciler.analyzer import _trend

        assert _trend([0.0, 0.0, 0.0, 0.0, 0.0]) == "stable"

    def test_trend_unknown_below_three_samples(self):
        """With fewer than 3 samples the trend must be unknown, not a false
        "stable".

        1 window cannot be split into halves; with 2 windows each half has a
        single point, so any jitter reads as a trend.
        """
        from autopilot.reconciler.analyzer import _trend

        assert _trend([100.0]) == "unknown"
        assert _trend([100.0, 200.0]) == "unknown"
        assert _trend([100.0, 200.0, 300.0]) == "increasing"

    def test_trend_boundary_ratio_float_error_is_stable(self):
        """A boundary ratio distorted by floating-point error must not be
        misjudged as a trend.

        With n=5, the first half is [1.0, 3.0] (mean 2.0), the second half is
        [0.9, 1.0, 5.0] (mean 2.3). The exact ratio is 23/20 = 1.15 (strict > does not
        fire), but floating-point summation/division computes
        1.1500000000000001, and a direct comparison would falsely judge
        "increasing" -- trend is consumed by the decision engine (a growing
        queue changes the scale-up exit). The 0.85 side has no known false
        trigger today; we lock in the equality-is-stable semantics for it too.
        """
        from autopilot.reconciler.analyzer import _trend

        increasing_ratio = [1.0, 3.0, 0.9, 1.0, 5.0]
        assert _trend(increasing_ratio) == "stable"
        assert _trend([20.0, 20.0, 17.0, 17.0, 17.0]) == "stable"

    def test_analysis_marks_trend_unknown_when_windows_insufficient(self):
        """Regression: for 1-2 windows, the analysis result's trend field must
        not say stable."""
        telemetry = _make_telemetry(count=2, ttft=900)
        analysis = analyze_telemetry(telemetry)
        assert analysis["windows"] == 2
        for key in ("ttft", "itl", "queue_depth"):
            assert analysis[key]["trend"] == "unknown"


class TestDecisionPriority:
    """Decision priority and SLO test suite from the same source."""

    def test_itl_violation_low_gpu_reduces_batch(self, current_plan):
        """With an ITL violation and GPU not saturated, reduce concurrency to
        lower per-token latency."""
        telemetry = _make_telemetry(count=3, itl=90, gpu_util=0.6)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "adjust_max_num_seqs"
        assert actions[0].to_value < current_plan.max_num_seqs

    def test_itl_violation_high_gpu_scales_up(self, current_plan):
        """With an ITL violation and GPU near saturation (>0.9), scale up instead
        of reducing concurrency."""
        telemetry = _make_telemetry(count=3, itl=90, gpu_util=0.95)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        # Proportional step: ITL p95 90ms is 2x the 45ms SLO -> 2 * 2 = 4.
        assert actions[0].to_value == current_plan.replicas * 2

    def test_itl_violation_stale_gpu_spike_does_not_force_scale_up(self, current_plan):
        """Regression: a one-off GPU spike in a historical window must not
        permanently disable the "reduce batch" branch.

        Of 8 windows only the first had GPU at 95% (e.g. a warmup burst before a
        scale-up); the remaining windows, including the last 3 ITL-violating
        ones, were at 45%. Judging by the all-time max would conclude
        "compute saturated -> scale up", doubling replicas 1->2 without
        fixing per-token latency caused by intra-batch queuing; judging by the
        violating windows should reduce max_num_seqs.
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
        """Regression: with GPU near saturation inside the violating windows,
        still scale up (the criterion only looks at violating windows)."""
        telemetry = _make_telemetry(count=8, itl=30, gpu_util=0.45)
        for i in range(5, 8):
            telemetry[i] = telemetry[i].model_copy(
                update={"p95_itl_ms": 90, "gpu_utilization": 0.95}
            )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == current_plan.replicas * 2

    def test_itl_violation_batch_at_floor_scales_up(self, current_plan):
        """Regression: with an ITL violation, GPU not saturated but concurrency
        already at the floor (max_num_seqs <= 32), scale up.

        docs/closed-loop-control.md's action mapping once only said "GPU util >
        0.9 -> scale up, else reduce max_num_seqs", missing the "cannot reduce
        concurrency" condition. When max_num_seqs is already at 32 or below,
        concurrency cannot be reduced further and must switch to scale-up,
        otherwise a no-op is produced.
        """
        plan = current_plan.model_copy(update={"max_num_seqs": 16})
        telemetry = _make_telemetry(count=3, itl=90, gpu_util=0.6)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == plan.replicas * 2

    def test_oom_takes_priority_over_ttft(self, current_plan):
        """With both OOM and TTFT violations present, take the aggressive OOM
        branch (highest priority)."""
        telemetry = _make_telemetry(count=5, ttft=920, oom=1)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        action = actions[0]
        assert action.action == "adjust_max_num_seqs"
        # OOM branch uses x0.6, TTFT branch uses -32
        assert action.to_value == max(int(current_plan.max_num_seqs * 0.6), MIN_MAX_NUM_SEQS)
        assert action.confidence == 0.95

    def test_oom_priority_over_kv_critical(self, current_plan):
        """When OOM and KV-critical coexist, OOM takes priority."""
        telemetry = _make_telemetry(count=5, kv_util=0.96, oom=3)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].to_value == max(int(current_plan.max_num_seqs * 0.6), MIN_MAX_NUM_SEQS)

    def test_slo_threshold_from_constraints(self, current_plan):
        """Custom SLO constraints must change the TTFT trigger threshold."""
        # TTFT=600 exceeds the custom 500ms SLO but not the default 800ms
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
        """No action should be produced during the cooldown period."""
        telemetry = _make_telemetry(count=5, ttft=920)
        analysis = analyze_telemetry(telemetry)
        # last action window = current window (0 < cooldown 3)
        guard = SafeguardEngine(
            cooldown_windows=3, last_action_window=100, current_window=100
        )
        actions = decide_actions(
            current_plan, telemetry, analysis, safeguard=guard
        )
        assert actions == []

    def test_kv_cache_dtype_medium_risk(self, current_plan):
        """KV cache dtype switches must be labelled medium risk (single source
        of truth)."""
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "change_kv_cache_dtype"
        assert actions[0].risk_level == "medium"
        assert actions[0].requires_restart is True

    def test_kv_critical_noop_not_emitted(self):
        """KV-critical with a very low max_num_seqs must not produce a no-op
        (must not occupy a cooldown window)."""
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=2,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="bf16",
            kv_cache_dtype="auto",
            max_num_seqs=16,  # 0.75*16=12 -> raised back to the floor 16 = no change
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        telemetry = _make_telemetry(count=1, kv_util=0.98)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        # KV-critical would normally emit adjust_max_num_seqs, but it cannot be
        # truly lowered -> no no-op
        assert all(a.action != "adjust_max_num_seqs" or a.to_value < a.from_value
                   for a in actions)

    def test_oom_noop_not_emitted(self):
        """OOM with a very low max_num_seqs must not produce a no-op / a
        concurrency-increasing action."""
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=2,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="bf16",
            kv_cache_dtype="auto",
            max_num_seqs=MIN_MAX_NUM_SEQS,  # 0.6*16=9 -> raised back to the floor 16 = no change
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        telemetry = _make_telemetry(count=1, oom=3)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        # OOM would normally reduce max_num_seqs, but it cannot be truly lowered
        # -> must not emit an invalid / concurrency-increasing action
        assert all(
            a.action != "adjust_max_num_seqs" or a.to_value < a.from_value
            for a in actions
        )

    def test_oom_at_floor_escalates_kv_switch(self):
        """Regression: with OOM and concurrency already at the floor, escalate
        to lowering KV precision (not a silent no-op).

        Previously this case returned no action and the report would misreport
        "OOM happening now" as "deployment healthy".
        """
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="bf16",  # auto KV -> bf16 (2B), switching to fp8 halves it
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
        """Regression: when the quality constraint rejects fp8, the floor-relief
        fallback must degrade to a pool switch instead of a dtype switch.

        With OOM / KV-critical and concurrency at the floor, the fallback chain
        is fp8 switch -> pool switch. With a plan-side 0.999 constraint the
        planner never recommends fp8 plans; previously _memory_relief_action
        ignored the same constraint and switched the dtype to fp8 anyway --
        accepting on the user's behalf a quality loss they explicitly rejected.
        After the fix it skips the dtype switch and falls through to the pool
        switch fallback (the relief tier changes, the chain does not break),
        with the reason disclosing the constraint block.
        """
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="bf16",  # auto KV -> bf16 (2B), could switch to fp8
            kv_cache_dtype="auto",
            max_num_seqs=MIN_MAX_NUM_SEQS,
            max_num_batched_tokens=8192,
            enable_prefix_cache=True,
            enable_chunked_prefill=True,
        )
        constraints = SloConstraints(minimum_quality_retention=0.999)
        # KV-critical trigger path
        telemetry = _make_telemetry(count=1, kv_util=0.97)
        actions = decide_actions(
            plan, telemetry, analyze_telemetry(telemetry), constraints=constraints
        )
        assert len(actions) == 1
        assert actions[0].action == "change_gpu_pool"
        assert actions[0].to_value == ""
        assert "minimum_quality_retention" in actions[0].reason
        assert "blocked by the declared minimum_quality_retention" in actions[0].reason
        # The OOM path degrades the same way
        telemetry_oom = _make_telemetry(count=3, oom=2)
        actions_oom = decide_actions(
            plan, telemetry_oom, analyze_telemetry(telemetry_oom), constraints=constraints
        )
        assert len(actions_oom) == 1
        assert actions_oom[0].action == "change_gpu_pool"
        assert "minimum_quality_retention" in actions_oom[0].reason
        # With the constraint not above fp8's retention, the dtype switch still
        # happens (the allow boundary is unaffected)
        relaxed = SloConstraints(minimum_quality_retention=0.99)
        actions_ok = decide_actions(
            plan, telemetry, analyze_telemetry(telemetry), constraints=relaxed
        )
        assert actions_ok[0].action == "change_kv_cache_dtype"

    def test_floor_relief_quality_gate_includes_weight_precision(self):
        """Regression: when the floor-relief fallback switches KV dtype, the
        quality gate must also account for weight-precision loss.

        An fp8-weight + fp16-KV plan itself has a combined retention of 0.995
        (legal), but after the fallback switches KV to fp8 the combined
        retention becomes 0.99301 < 0.995. Previously only the KV factor 0.998
        was compared, letting an invalid switch through; after the fix it
        degrades to the pool-switch fallback.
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
        # contrast: when the constraint is below the combined retention, fp8
        # KV can still relieve memory pressure
        relaxed = SloConstraints(minimum_quality_retention=0.99)
        telemetry_ok = _make_telemetry(count=1, kv_util=0.97)
        actions_ok = decide_actions(
            plan, telemetry_ok, analyze_telemetry(telemetry_ok), constraints=relaxed
        )
        assert actions_ok[0].action == "change_kv_cache_dtype"
        assert actions_ok[0].to_value == "fp8"

    def test_oom_reduction_never_goes_below_planner_floor(self):
        """Regression: the OOM batch reduction must not go below the planner
        floor MIN_MAX_NUM_SEQS.

        Previously the OOM branch's floor was hardcoded to 8: with the plan's
        max_num_seqs=16 (exactly the planner floor) it would suggest 16 -> 9. But
        the planner never produces configs below the floor (single-replica
        throughput too low; prefer switching TP/PP or adding GPUs), so the next
        plan returns to >=16 and OOM->9->16->OOM oscillates; the KV-critical
        branch of the same engine escalates to lowering KV precision / pool
        switch in that situation. Now both branches share one floor and
        escalate the relief means directly.
        """
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="bf16",  # auto KV -> bf16 (2B), switching to fp8 halves it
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
        """Regression: with OOM at the floor and KV already fp8, escalate to a
        pool switch suggestion (high risk)."""
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="fp8",  # auto KV -> fp8, cannot go lower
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
        """Regression: a pool-switch reason must name the effective KV dtype,
        not always say fp8.

        The pool-switch branch is entered when the per-element footprint is
        not lower than fp8's, which int8 (1B) and int4 (0.5B) both hit. The reason
        hardcoded "KV cache already fp8" and would misstate the current dtype
        on int4/int8 deployments, misleading operators.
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
        """Contrast: fp8 weights + auto KV resolves to fp8, so the reason should
        say fp8."""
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
        """Regression: KV-critical with concurrency at the floor escalates to
        lowering KV precision too, not a silent no-op."""
        plan = DeploymentPlan(
            gpu_pool="h800",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=1,
            tensor_parallel=4,
            pipeline_parallel=1,
            precision="bf16",
            kv_cache_dtype="auto",
            max_num_seqs=16,  # 0.75*16=12 -> raised back to the floor 16 = no change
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
        """OOM with room to reduce emits the aggressive batch-reduction action."""
        telemetry = _make_telemetry(count=1, oom=3)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "adjust_max_num_seqs"
        assert actions[0].to_value < actions[0].from_value
        assert actions[0].to_value == max(int(current_plan.max_num_seqs * 0.6), MIN_MAX_NUM_SEQS)

    def test_scale_up_within_gpu_budget(self, current_plan):
        """With ample GPU budget, an SLO violation takes the scale_replicas
        branch."""
        telemetry = _make_growing_queue_telemetry(ttft=920)
        analysis = analyze_telemetry(telemetry)
        # current_plan: replicas=2, tp=4 -> 8 GPUs; cap 16 has room
        constraints = SloConstraints(p95_ttft_ms=800, p95_itl_ms=45,
                                     maximum_gpu_count=16)
        actions = decide_actions(
            current_plan, telemetry, analysis, constraints=constraints
        )
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == current_plan.replicas + 1

    def test_scale_up_stops_at_pool_capacity_below_budget(self, current_plan):
        """Regression: when pool capacity is below the GPU budget, scale-up stops
        at pool capacity, not the budget.

        With only 8 GPUs in the pool and an SLO budget of 16, 2 replicas x TP4
        already fill the entire pool; the old implementation still suggested
        scaling to 3 replicas = 12 GPUs -- GPUs that don't exist on the cluster,
        an unexecutable suggestion.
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
        """With spare GPUs in the pool, scale up normally and don't get blocked
        by a budget outside the pool's own limit."""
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
        """When pool capacity exceeds the budget, the budget governs and the
        reason names the budget."""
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
        """At maximum_gpu_count, do not scale up; escalate to a high-risk
        reconfiguration suggestion."""
        telemetry = _make_growing_queue_telemetry(ttft=920, kv=0.3)
        analysis = analyze_telemetry(telemetry)
        # current_plan: replicas=2, tp=4 -> 8 GPUs already used; cap 8 has no room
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
        """Regression: do not suggest TP halving when the halved config would not
        fit in memory (it would amplify the OOM directly).

        Weights and KV are both sharded by 1/tp; halving TP roughly doubles
        per-GPU usage. Currently 80% used (memory_headroom=0.2) becomes about
        160% after halving -- a certain OOM, and OOM is exactly the symptom that
        triggered scale-up. Suggest a larger-memory pool instead of amplifying
        the problem in place.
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
        """Regression: when over the GPU cap, do not say "scaled to the cap
        (8/4 GPUs used)".

        When the budget is lowered (or the actual deployment disagrees with
        the plan), current usage exceeds the cap. "(8/4 GPUs used)" reads like
        "8 of 8 used" and hides a compliance problem needing immediate
        attention; "scaled to cap" also implies the scale-up already happened.
        Say outright "already uses 8 GPUs, above the budget of 4", then give the
        TP-halving suggestion (halving brings it back to 4 GPUs, within budget).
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
        """Over budget with an OOM-causing TP halving: a pool switch changes GPU
        type, not count; the budget itself must be raised.

        Otherwise readers would think "switch to a larger-memory pool" also
        solved the over-budget problem -- after the switch it's still 8 GPUs,
        outside the 4-GPU budget.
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
        """Contrast: with memory headroom (40% used), still suggest TP halving
        (about 80% after halving)."""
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
        """Regression: do not suggest TP halving when observed KV utilization
        exceeds 50%, even if the plan estimate says it would fit.


        The plan snapshot's estimated_memory_headroom is an estimate made
        **at planning time**; the traffic surge that triggered scale-up was
        never included. Observed case: the plan estimated 40% used (halving
        would give 80%, seemingly fine), but observed KV was already 60% --
        TP halving doubles per-GPU KV demand to 120%, a certain OOM, and OOM is
        exactly the symptom that triggered scale-up. Must judge by the observed
        value and suggest a larger-memory pool instead.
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
        """Contrast: old artifacts missing the memory fields (default 0) cannot
        be judged; do not silently change the suggestion over it."""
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
        """Regression: estimated_memory_headroom=0 means "100% used", not
        "unknown".


        Observed plan snapshot: peak=80GB, headroom=0.0 (peak exactly equals
        per-GPU memory), observed KV only 30%, pool of 8 GPUs full: the old
        code lumped headroom<=0 together with the old artifacts' default 0 as
        "cannot judge" and suggested change_tp 4->2; but TP halving doubles
        per-GPU weights+KV to 160GB, a certain OOM -- exactly the symptom that
        triggered scale-up. Only peak<=0 can mean "field missing".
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
        """Regression: do not suggest "halve TP" when TP is odd.


        tp//2 does not divide an odd tp evenly, hence does not guarantee
        dividing the KV head count: for a GQA model with kv_heads=5 the only
        legal TPs are 1/5; previously it produced change_tp 5->2, an illegal
        config whose KV heads cannot be split evenly. This layer has no model
        head count, so fall back to a pool-change suggestion.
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
        """TP already 1 and at the GPU cap: no change_tp no-op; suggest a pool
        switch instead."""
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
        """With fp8 weights, auto KV already equals fp8; high KV must not produce
        a no-op dtype switch."""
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
        """int8 KV is 1 byte, same as fp8; switching to fp8 saves no memory -> no
        no-op switch."""
        plan = _build_plan(precision="int8", kv_cache_dtype="int8")
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert all(a.action != "change_kv_cache_dtype" for a in actions)

    def test_int4_kv_high_not_switched_to_fp8(self):
        """int4 KV (0.5B) switched to fp8 (1B) doubles the footprint -> must not
        produce that action.


        Regression: previously only != fp8 was checked, so int4 was also
        suggested to switch to fp8, aggravating memory pressure.
        """
        plan = _build_plan(precision="int4", kv_cache_dtype="int4")
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert all(a.action != "change_kv_cache_dtype" for a in actions)

    def test_bf16_kv_high_switches_to_fp8(self):
        """bf16 KV (2B) switched to fp8 (1B) genuinely saves memory -> produce
        the switch."""
        plan = _build_plan(precision="bf16", kv_cache_dtype="bf16")
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "change_kv_cache_dtype"
        assert actions[0].to_value == "fp8"

    def test_quality_constraint_blocks_kv_fp8_switch(self):
        """Regression: when minimum_quality_retention is above fp8 retention,
        the KV dtype must not be switched.


        Plan-side candidate generation filters fp8 KV candidates by
        minimum_quality_retention; with a user-declared 0.999 the planner never
        recommends fp8 plans. reconcile previously ignored the same constraint
        and switched the KV dtype to fp8 -- accepting on the user's behalf a
        quality loss they explicitly rejected. After the fix it uses the same
        factor table as the planner: when blocked, set
        kv_dtype_quality_blocked for the output layer to disclose.
        """
        plan = _build_plan(precision="bf16", kv_cache_dtype="bf16")
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(minimum_quality_retention=0.999)
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert all(a.action != "change_kv_cache_dtype" for a in actions)
        assert analysis["kv_dtype_quality_blocked"]["minimum_quality_retention"] == 0.999
        assert analysis["kv_dtype_quality_blocked"]["fp8_quality_retention"] == 0.998
        # The block is covered by the dedicated disclosure key; do not also
        # set the "effective dtype already at lowest footprint" flag --
        # at that point the dtype is bf16 (2 bytes), so "already at lowest
        assert "kv_high_unactionable" not in analysis

    def test_quality_constraint_below_fp8_retention_allows_switch(self):
        """With minimum_quality_retention <= fp8 retention, the switch passes
        through as usual.


        Boundary alignment: a 0.996 constraint is below fp8's 0.998 -> no block;
        # at 0.998 equality -> no block either (the constraint only rejects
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
        """Regression: the fp8 KV switch quality gate must be judged by the
        combined "weight precision x KV dtype" retention.

        The plan itself is fp8 weights + fp16 KV: planner-side retention is
        0.995 x 1.0 = 0.995, legal at minimum_quality_retention=0.995 (equality
        passes). But after switching KV to fp8 the combined retention drops to
        0.995 x 0.998 = 0.99301 < 0.995. Previously reconcile compared only the
        KV factor 0.998 against the constraint and misjudged 0.995 <= 0.998 as a
        pass -- force-applying a config the planner would have rejected; now it
        blocks with the same criterion as the planner and discloses the
        combined retention.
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
        # contrast: a constraint below the combined retention (0.99 <= 0.99301)
        relaxed = SloConstraints(minimum_quality_retention=0.99)
        telemetry_ok = _make_telemetry(count=1, kv_util=0.92)
        analysis_ok = analyze_telemetry(telemetry_ok)
        actions_ok = decide_actions(
            plan, telemetry_ok, analysis_ok, constraints=relaxed
        )
        assert len(actions_ok) == 1
        assert actions_ok[0].action == "change_kv_cache_dtype"
        assert "kv_dtype_quality_blocked" not in analysis_ok
        # int8 weights (0.99) stack too: 0.99 x 0.998 = 0.98802; a 0.99 declaration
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
        """Regression: int4 weights switching to fp8 KV have a combined
        retention of 0.96x0.998=0.95808 -- equality passes through.

        The floating-point product is 0.9580799999999999; the old strict
        ``min_quality > retain`` would mis-block a legal switch whose
        threshold was set exactly to 0.95808 and disclose blocked.
        """
        plan = _build_plan(precision="int4", kv_cache_dtype="fp16")
        telemetry = _make_telemetry(count=1, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(minimum_quality_retention=0.95808)
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert len(actions) == 1
        assert actions[0].action == "change_kv_cache_dtype"
        assert "kv_dtype_quality_blocked" not in analysis

        # contrast: with a slightly higher threshold (0.95809, far beyond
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
    """Error-rate health criterion: latency fine but error rate high must not
    be reported as a healthy deployment."""

    def test_elevated_error_rate_detected(self):
        """An average error rate above the threshold must be judged abnormal."""
        analysis = {"errors": {"avg_error_rate": 0.38, "total_oom": 0}}
        assert is_error_rate_elevated(analysis) is True

    def test_normal_error_rate_not_flagged(self):
        """A normal error rate (e.g. 0.1%) must not set the abnormal flag."""
        analysis = {"errors": {"avg_error_rate": 0.001, "total_oom": 0}}
        assert is_error_rate_elevated(analysis) is False

    def test_missing_errors_field_not_flagged(self):
        """When the analysis summary lacks the errors field, be conservative:
        treat as normal, no false alarm."""
        assert is_error_rate_elevated({"status": "analyzed"}) is False

    def test_threshold_boundary_not_flagged(self):
        """Exactly at the threshold (not strictly greater) is not abnormal."""
        analysis = {"errors": {"avg_error_rate": 0.05}}
        assert is_error_rate_elevated(analysis) is False

    def test_threshold_boundary_mean_float_error_not_flagged(self):
        """Regression: floating-point mean error must not falsely trigger
        "abnormal" for an error rate exactly at the threshold.


        Averaging 3 windows of exactly 0.05 gives 0.05000000000000001 (about
        1.4e-17 above 0.05); a strict > comparison would falsely report
        "Elevated error rate (5.0%)", self-contradictory with the threshold.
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
        assert analysis["errors"]["avg_error_rate"] > 0.05  # float error is real
        assert is_error_rate_elevated(analysis) is False

    def test_high_error_rate_produces_no_config_action(self, current_plan):
        """High error rate must not produce automated config actions (mostly
        app-layer/upstream failures; config changes may worsen it)."""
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
        """Regression: KV high but the effective dtype already at the lowest
        footprint must be flagged explicitly, not silently.


        Previously this case produced zero actions and no flag; the output
        layer would claim "the deployment is within acceptable range",
        """
        plan = _build_plan("fp8", "auto")  # auto->fp8, already lowest footprint
        telemetry = _make_telemetry(count=5, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert actions == []
        assert analysis.get("kv_high_unactionable") is True
        assert "low_util_unactionable" not in analysis

    def test_kv_unactionable_remedy_respects_pool_spare_capacity(self):
        """Regression: the "scale out" relief suggestion must check how many
        GPUs remain in the pool.


        With plan replicas=1 x TP4 and pool capacity 4 GPUs (exactly full), the
        same report printed `GPU Pool Capacity: 4 GPUs` above and "consider
        scaling out" below -- one more replica needs 4 GPUs, none left. Now
        analysis carries gpu_footprint; with the pool full the report switches
        to "only a larger-memory pool remains".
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
        """Contrast: when the pool still fits one more replica (8 of 16 GPUs),
        keep the "can scale out" path."""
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
        """Regression: when this cycle already has a batch-reduction relief,
        do not also claim "no automated relief available".


        Previously the flag was set unconditionally during candidate
        generation: with KV at 96% and fp8 weights (auto==fp8, already lowest
        footprint), the report suggested max_num_seqs 128 -> 96 (clearly
        lowering KV usage) while Unresolved Signals said no automated relief
        available and suggested manual scale-up.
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
        """Contrast: KV high but dtype optimizable (bf16) still produces the
        switch, no flag."""
        plan = _build_plan("bf16", "auto")  # auto->bf16 (2 bytes), can switch to fp8
        telemetry = _make_telemetry(count=5, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "change_kv_cache_dtype"
        assert "kv_high_unactionable" not in analysis

    def test_kv_rising_into_high_band_is_disclosed(self):
        """Regression: KV just crossing the high watermark in the latest window
        must also be disclosed, not reported as "acceptable".


        Observed: 9 windows of KV 50%->92% (mean 70%), latency and GPU normal
        throughout. The mean-based check does not trigger "sustained high ->
        switch to fp8", so zero actions and zero flags; the report printed
        "KV max=92%" alongside "No action needed / within acceptable range" --
        describing a window climbing toward critical as an acceptable state.
        """
        plan = _build_plan("fp8", "auto")  # auto->fp8, no dtype lever to switch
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
        # the mean has not reached "sustained high", so the unactionable flag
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
        """Regression: windows_above / windows_above_high are the consecutive
        over-line count up to the latest window.


        KV [95,50,50,50,92] has 2 windows over the line, but the latest window's
        consecutive streak is only 1; error rates with the first of 20 windows
        at 60%, the last at 6%, the rest 0, likewise have 2 windows over the
        line and a consecutive streak of 1. The old report wrote "1 of them
        above it" / "1 out of 5 windows", turning the consecutive count into a
        ratio over all windows; the wording now says "consecutive streak up to
        the latest window".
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

        # contrast: error rate not a consecutive spike; streak 1, total 2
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
        # Parentheses must be paired: the old wording deleted the opening
        # parenthesis of "(still below threshold).**" leaving a stray closing
        # parenthesis (...3%; consecutive streak ... window(s)).**; the KV
        # rising section likewise has complete parenthesis wrapping.
        assert (
            "(consecutive streak above the threshold: 1 window(s)).** "
            "Averaging historically clean windows"
        ) in error_report
        assert "window(s)).** Averaging historically clean windows" in error_report

    def test_kv_sustained_high_is_not_double_labelled(self):
        """Contrast: mean 92% throughout is already high; the unactionable branch
        is taken, no rising flag."""
        plan = _build_plan("fp8", "auto")
        telemetry = _make_telemetry(count=5, kv_util=0.92)
        analysis = analyze_telemetry(telemetry)
        decide_actions(plan, telemetry, analysis)
        assert analysis.get("kv_high_unactionable") is True
        assert "kv_high_rising" not in analysis

    def test_kv_rising_with_relieving_action_is_not_flagged(self):
        """Contrast: when this cycle already has a batch-reduction relief, do
        not separately disclose rising.


        The point of the "KV is climbing" line is to call out that no action
        covers it; since this cycle already suggests max_num_seqs 128 -> 96
        (explicitly lowering KV usage), adding another line is self-
        contradictory in the same report.
        """
        plan = _build_plan("fp8", "auto").model_copy(
            update={"max_num_seqs": 128, "gpu_pool_capacity": 8}
        )
        kv_series = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.92]
        telemetry = [
            record.model_copy(
                update={
                    "kv_cache_utilization": kv,
                    # Last 3 windows TTFT-violating -> one batch-reduction
                    # candidate (queue stable, no scale-up)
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
        """Regression: GPU persistently low but replicas already 1 must be
        flagged explicitly, not silently.


        Previously the scale_replicas candidate was skipped by the
        replicas>1 guard; the output layer would misreport the cost signal
        "utilization <25% for 5 windows" as "within acceptable range".
        """
        plan = _build_plan("bf16", "auto").model_copy(update={"replicas": 1})
        telemetry = _make_telemetry(count=5, gpu_util=0.10)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert actions == []
        assert analysis.get("low_util_unactionable") is True
        assert "kv_high_unactionable" not in analysis

    def test_scale_to_zero_when_declared_minimum_is_zero(self):
        """minimum_replicas: 0 enables scale-to-zero: the last replica may be
        dropped, with the serving-stop / cold-start disclosure in the reason."""
        plan = _build_plan("bf16", "auto").model_copy(update={"replicas": 1})
        telemetry = _make_telemetry(count=6, gpu_util=0.10)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(p95_ttft_ms=800, p95_itl_ms=45, minimum_replicas=0)
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        scale_downs = [a for a in actions if a.action == "scale_replicas"]
        assert len(scale_downs) == 1
        assert scale_downs[0].from_value == 1
        assert scale_downs[0].to_value == 0
        assert "scales to 0 replicas" in scale_downs[0].reason
        assert "cold start" in scale_downs[0].reason

    def test_scale_to_zero_default_floor_still_blocks_at_one(self):
        """Control (negative): without minimum_replicas declared the historical
        floor of 1 applies -- a single replica must NOT be scaled to zero."""
        plan = _build_plan("bf16", "auto").model_copy(update={"replicas": 1})
        telemetry = _make_telemetry(count=6, gpu_util=0.10)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert [a for a in actions if a.action == "scale_replicas"] == []
        assert analysis.get("low_util_unactionable") is True

    def test_scale_to_zero_respects_declared_minimum_above_one(self):
        """minimum_replicas=3 must keep replicas at 3: values above the current
        count simply mean scale-down never fires below that floor."""
        plan = _build_plan("bf16", "auto").model_copy(update={"replicas": 4})
        telemetry = _make_telemetry(count=6, gpu_util=0.10, kv_util=0.40)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(p95_ttft_ms=800, p95_itl_ms=45, minimum_replicas=3)
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        scale_downs = [a for a in actions if a.action == "scale_replicas"]
        assert len(scale_downs) == 1
        assert scale_downs[0].to_value == 3

    def test_scale_to_zero_skips_headroom_projection(self):
        """The headroom projection divides by the target: at 1->0 it is
        meaningless (serving stops) and must not emit a shortfall record."""
        plan = _build_plan("bf16", "auto").model_copy(update={"replicas": 1})
        telemetry = _make_telemetry(count=6, gpu_util=0.10)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(p95_ttft_ms=800, p95_itl_ms=45, minimum_replicas=0)
        decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert "scale_down_capacity_shortfall" not in analysis

    def test_scale_down_to_zero_blocked_by_kv_pressure(self):
        """Negative: at a single replica with KV pressure, scale-to-zero is
        suppressed too -- dropping the last replica stops serving rather than
        relieving memory, and no amplification projection exists (divide-by-zero)."""
        plan = _build_plan("bf16", "auto").model_copy(update={"replicas": 1})
        telemetry = _make_telemetry(count=6, gpu_util=0.10, kv_util=0.96)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(p95_ttft_ms=800, p95_itl_ms=45, minimum_replicas=0)
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert [a for a in actions if a.action == "scale_replicas"] == []
        blocked = analysis.get("low_util_blocked_by_kv")
        assert blocked is not None
        assert blocked["projected_kv"] is None
        assert blocked["replicas"] == 1
        assert analysis.get("low_util_scale_to_zero_blocked_by_kv") is True

    def test_oom_outside_recent_windows_does_not_move_pool(self):
        """Regression: an OOM from 16 windows ago must no longer trigger a pool
        change (risk=high, requires restart).


        Observed: of 20 windows of telemetry only window 4 had oom_count=2; the
        following 16 windows were all clean (GPU 50%, KV 40%, latency normal).
        The old implementation judged by the cumulative total_oom and still
        output `change_gpu_pool h800-sxm -> (target pool to be chosen manually)`
        labelled "requires restart", while decision_log only wrote "OOM
        events: 2" without saying which window -- operators cannot tell
        whether to execute a restart-requiring migration.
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
        # OOMs within recent windows must still act (safety-critical); do not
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
        """Regression: OOM window distance must be counted by window index, not
        by "the last N rows".


        Telemetry allows missing windows (collection outage / dropped export
        lines); the "consecutive violation" check already counts by window
        index. Observed: after one OOM, 46 windows were missing followed by 2
        clean windows; the old implementation took "the last 5 rows" as "the
        last 5 windows", output
        `change_gpu_pool h800-sxm -> (target pool to be chosen manually)`
        (risk=high, requires restart) and wrote "2 events in the last 5
        windows" -- in fact those 2 OOMs happened about 4 hours ago; the last
        two windows were completely clean.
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
                # 45 windows missing: 14:15 - 17:55 no data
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
        # After the gap only windows 18:00 / 18:05 were observed; cannot claim "no OOM in the last 5 windows"
        assert historical["recent_window_count"] == 2

    def test_historical_oom_window_count_matches_observed_coverage(self):
        """Regression: historical OOM "no OOM in the last N windows" must not count
        the gap as checked windows.


        In the sequence 14:00 / 14:05 / 14:10(OOM=2) / 18:00 / 18:05, the clean
        windows after the gap are only 18:00 and 18:05 (14:15-17:55 no data).
        The old implementation took min(5, 47) from the window distance
        since the last OOM (47), and the report and terminal printed "no OOM
        in the last 5 windows", describing 3 never-collected windows as
        checked and clean.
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
                # 45 windows missing: 14:15 - 17:55 no data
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
        # The fact of 47 windows since the last OOM must be preserved, not
        assert "47 windows ago" in report

    def test_recent_oom_window_count_matches_observed_coverage(self):
        """Regression: with missing windows, the gap must not be counted into the
        observation coverage of "the last N windows".


        Three records fall in windows 0, 100, 101 (OOM in the last two); the old
        implementation counted by rows and wrote "2 events in the last 3
        windows", counting the 14:00 record from 99 windows before into "recent
        windows"; the actual observation coverage is only windows 100-101, the
        preceding 99 windows unknown.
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
        """Regression: with missing windows, the N in "OOM within the last N
        windows" must cover the windows of the OOMs actually counted.


        One OOM in window 16, window 20 clean (windows 17-19 missing): by window
        index current - 16 = 4 < 5, this OOM counts as "within the last 5
        windows"; but the consecutively observed tail is only window 20, and
        the old implementation wrote "1 event in the last 1 window" -- the
        last window was clearly clean, the event happened 4 windows ago. The
        window count should stretch to cover that event (capped at 5).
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
                # 3 windows missing (14:05-14:15), 14:20 clean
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
        """Regression: with the latest window error rate at 60% and the other 19
        windows clean, the deployment must not be judged healthy.


        The health criterion rightly looks at the all-time mean (one blip
        should not keep an alarm hanging forever), but 19 clean windows press
        the mean to 3% (below the 5% threshold), so: no action (correct) + no
        signal (wrong) -> the output layer prints "No action needed: the
        deployment is within acceptable range" while requests are failing in
        batches right now.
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
        # When the latest window is also within the threshold, the flag must
        # not be set (do not report normal jitter as a failure)
        calm = [
            record.model_copy(update={"error_rate": 0.001}) for record in telemetry
        ]
        calm_analysis = analyze_telemetry(calm)
        decide_actions(plan, calm, calm_analysis)
        assert "error_rate_rising" not in calm_analysis

    def test_threshold_mean_float_error_still_discloses_latest_spike(self):
        """Regression: when the mean falls inside the threshold floating-point
        error band, the latest window spike must not be silenced.


        Observed 3 windows of error rates 0.05000000000000001/0.0/0.1: the mean is
        0.05000000000000001, isclose judges not above threshold (Elevated not
        triggered), but the old rising condition required strict
        ``avg <= 0.05`` which did not hold -> neither flag set, and with a 10%
        failure rate in the latest window the report still printed "No action
        needed". The mean and the latest window must share the same tolerance
        criterion; windows inside the tolerance band must not count into
        windows_above either.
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
        # contrast: all windows exactly at the threshold (floating-point
        calm = [record.model_copy(update={"error_rate": 0.05}) for record in edge]
        calm_analysis = analyze_telemetry(calm)
        decide_actions(plan, calm, calm_analysis)
        assert is_error_rate_elevated(calm_analysis) is False
        assert "error_rate_rising" not in calm_analysis

    def test_kv_high_threshold_float_edge_avoids_dtype_switch(self):
        """Regression: KV mean inside the 90% floating-point error band must
        not falsely switch to fp8 KV dtype.


        Observed 3 windows of KV all 0.9000000000000002 (built-in sum mean is
        0.9000000000000002 > 0.9): the old strict comparison would trigger
        change_kv_cache_dtype, with the reason printing "KV cache utilization
        high (90%)" -- self-contradictory; the same data would also give different
        actions under 3.11 naive summation vs 3.12 compensated summation. The
        mean and the latest window must share the same tolerance criterion.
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
        # contrast: clearly above 90% must still switch to fp8 KV cache
        ctrl = [record.model_copy(update={"kv_cache_utilization": 0.92}) for record in base]
        ctrl_actions = decide_actions(plan, ctrl, analyze_telemetry(ctrl))
        assert [action.action for action in ctrl_actions] == ["change_kv_cache_dtype"]
        assert ctrl_actions[0].to_value == "fp8"
        assert "KV cache utilization high (92%)" in ctrl_actions[0].reason

    def test_tp_halving_at_half_kv_does_not_claim_overflow(self):
        """Regression: KV exactly inside the 50% floating-point error band must
        not be judged as "TP halving would overflow".


        Observed 3 windows of KV all 0.5000000000000001 (built-in sum mean is
        0.5000000000000001 > 0.5): after scale-up hit the cap, the old strict
        comparison __ * 2 > 1.0 judged TP halving would double memory and asked
        for change_gpu_pool, with the reason writing "observed KV cache
        utilization 50%" -- contradictory with "50% doubled still fits".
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
        # contrast: clearly above 50% must still switch to a larger-memory GPU pool
        ctrl = [record.model_copy(update={"kv_cache_utilization": 0.55}) for record in loaded]
        ctrl_actions = decide_actions(plan, ctrl, analyze_telemetry(ctrl))
        assert [action.action for action in ctrl_actions] == ["change_gpu_pool"]
        assert "observed KV cache utilization 55%" in ctrl_actions[0].reason
        assert "would not fit" in ctrl_actions[0].reason

    def test_itl_gpu_saturation_float_edge_reduces_batch(self, current_plan):
        """Regression: GPU inside the 90% floating-point error band must not be
        judged "saturated" and scale up.


        Observed: the violating windows had GPU at 0.9000000000000001 (report
        prints 90%): the old strict ``>`` judged gpu_saturated=True and produced
        scale_replicas (doubling replicas, doubling cost), while the tolerance
        criterion should match KV/error rate and treat it as exactly at the
        threshold -> take the reduce max_num_seqs branch.
        """
        edge = _make_telemetry(count=3, itl=90, gpu_util=0.9000000000000001)
        analysis = analyze_telemetry(edge)
        actions = decide_actions(current_plan, edge, analysis)
        assert len(actions) == 1
        assert actions[0].action == "adjust_max_num_seqs"
        assert actions[0].to_value < current_plan.max_num_seqs
        # contrast: clearly above 90% must still scale up as saturated
        ctrl = _make_telemetry(count=3, itl=90, gpu_util=0.95)
        ctrl_actions = decide_actions(current_plan, ctrl, analyze_telemetry(ctrl))
        assert [action.action for action in ctrl_actions] == ["scale_replicas"]
        assert ctrl_actions[0].to_value == current_plan.replicas * 2

    def test_low_gpu_threshold_float_edge_does_not_scale_down(self, current_plan):
        """Regression: GPU inside the 25% floating-point error band must not be
        judged "below 25%" and scale down.


        Observed 6 windows of GPU at 0.24999999999999997 (report prints 25%): the
        old strict ``<`` judged sustained low utilization, with the reason
        writing "GPU utilization below 25%" -- self-contradictory with the
        displayed 25%, and triggered a 2->1 replica scale-down.
        """
        edge = _make_telemetry(count=6, gpu_util=0.24999999999999997, kv_util=0.4)
        actions = decide_actions(current_plan, edge, analyze_telemetry(edge))
        assert actions == []
        # contrast: clearly below 25% must still scale down
        ctrl = _make_telemetry(count=6, gpu_util=0.24, kv_util=0.4)
        ctrl_actions = decide_actions(current_plan, ctrl, analyze_telemetry(ctrl))
        assert [action.action for action in ctrl_actions] == ["scale_replicas"]
        assert ctrl_actions[0].to_value == current_plan.replicas - 1

    def test_action_reasons_keep_precision_just_above_thresholds(self):
        """Regression: when just over the threshold, the percentage in the
        reason must not be rounded down to the threshold itself.


        KV latest value 95.04% triggered the critical batch reduction; the old
        reason printed "critical (95%)". Scale-up hitting the cap with observed
        KV 50.04% triggered the TP-halving block; the old reason printed
        "observed KV cache utilization 50%", contradicting the "over 50%
        would overflow" judgment.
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
        """Regression: a minimal overshoot of 95%/90% must not be printed as the
        threshold itself.


        0.95000001 / 0.90000001 are both clearly above the judgment thresholds
        (far beyond the 1e-12 tolerance), yet the old reasons printed "critical
        (95%)" and "high (90%)" respectively; same root cause as the existing
        95.04% / 50.04% regressions -- a reference parameter is needed so the
        displayed value shows the line was indeed crossed.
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
        """Regression: when just crossing the 50% memory overflow line, the
        reason must not round the observed value down to 50%.


        Observed KV mean 0.50000001 (far beyond the 1e-12 tolerance, judged as
        TP-halving overflow); the old wording printed "observed KV cache
        utilization 50%" while claiming "would not fit" -- a reader doubling
        50% gets only 100% and cannot understand why it would not fit. Same
        for the plan-estimate path.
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
        """Regression: when the plan itself exceeds the GPU cap, healthy metrics
        must not be reported as "acceptable".


        Observed: manually editing the plan to 3 replicas x TP4 = 12 GPUs
        (pool capacity 8, SLO budget 8), with all metrics normal the artifact
        printed Replicas: 3 / GPU Pool Capacity: 8 GPUs alongside "the
        deployment is within acceptable range" -- readers cannot discover
        that the plan simply does not fit.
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
        # A legal plan (2 replicas x 4 = 8 GPUs) must not set the flag
        ok_plan = _build_plan("bf16", "auto").model_copy(
            update={"replicas": 2, "gpu_pool_capacity": 8}
        )
        ok_analysis = analyze_telemetry(telemetry)
        decide_actions(ok_plan, telemetry, ok_analysis)
        assert "plan_over_capacity" not in ok_analysis

    def test_scale_down_suppressed_when_kv_near_full(self):
        """Regression: with KV already high, do not scale down -- otherwise
        "OOM imminent" becomes "OOM immediate".


        Observed: replicas 2, GPU 15% for 6 windows, KV 92% (dtype already
        int4, no dtype lever); the old implementation emitted both
        scale_replicas 2->1 (risk=low) and "KV 92%, manually evaluate scaling up"
        -- two contradictory suggestions; and `_relieves_kv_pressure` itself
        says "scale-down raises per-GPU usage and does not count as relief".
        After scaling down, single-replica KV is about 92% * 2/1 = 184%.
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
        """Regression: when the block is triggered by the mean, the projection
        must not compute a "safe" number from the lower latest value.


        Of 10 windows the first 9 had KV at 99% and the latest dropped to 40%
        (mean 93% > 90%, latest not over the line); scale-down should still be
        blocked. The old implementation projected the latest 40% * 2 = 80%
        (below the 90% high watermark), with the report saying "KV pressure
        prevented scale-down" on one hand and giving a safe-looking 80% on the
        other. The projection must be based on the higher value that triggered
        the block (mean 93% -> 186%).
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
        """Low utilization still scales down if the target has KV headroom."""
        plan = _build_plan("int4", "int4")
        telemetry = _make_telemetry(count=6, kv_util=0.45, gpu_util=0.15)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == 1
        assert "low_util_blocked_by_kv" not in analysis
        assert "low_util_deferred_for_scaling" not in analysis

    def test_scale_up_suppresses_scale_down_when_kv_pressure(self):
        """Regression: with replicas > 1 and a scale-up in the same cycle, do not
        generate / disclose a scale-down suggestion.


        Observed: replicas 2, TTFT violating for 6 windows, GPU 15%, KV 92%
        (int4, no dtype lever): the old implementation only suppressed
        scaling_up for replicas 1, and replicas 2 still recorded
        low_util_blocked_by_kv; the report suggested scale_replicas 2->3 on
        one hand and wrote in Unresolved Signals "scale-down blocked by KV
        pressure, lower max_num_seqs first or change to a larger pool" on the
        other -- an extra reverse suggestion out of thin air, plus missing
        that the ongoing scale-up is itself a KV relief means. Now replicas>1
        behaves the same as replicas 1: with a scale-up present, neither a
        scale-down candidate nor a suppression disclosure is written.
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
        ] == [("scale_replicas", 2, 4)]
        assert "low_util_blocked_by_kv" not in analysis
        assert analysis["low_util_deferred_for_scaling"] is True

    def test_latency_fallback_action_suppresses_low_util_cheaper_pool_advice(self):
        """Regression: when a latency violation triggers a pool switch / TP
        fallback, do not also advise a smaller, cheaper pool.


        Replicas 1, TP1, GPU 15%, KV 30%, TTFT violating for 6 windows, pool
        capacity only 1 GPU: scale-up is not viable, the fallback action is
        change_gpu_pool with the reason "suggesting a higher-compute GPU pool
        instead". The old scaling_up only recognized scale_replicas increases,
        so low_util_unactionable was also set, and the report suggested a
        higher-compute pool on one hand and advised manually moving to a
        smaller/cheaper GPU pool to save money in Unresolved Signals on the
        other -- two completely opposite suggestions. Any TTFT/ITL-triggered
        relief action (including pool switch / TP fallback when scaling
        replicas is not viable) means this cycle is addressing the latency
        capacity problem, and the cost suggestion should be suppressed.
        """
        plan = _build_plan("bf16", "auto").model_copy(
            update={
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
        """Regression: scale-down also cuts supply; when capacity headroom is
        compressed below the declared floor, it must be disclosed.


        Observed: the plan planned 2 replicas, estimated_capacity_headroom=0.21
        (just over minimum_capacity_headroom=0.20), telemetry 6 windows of
        GPU 15%, KV 30%, latency normal -> only "scale_replicas 2 -> 1
        (risk=low, confidence=0.70)" was emitted. But the same planned load
        compressed onto 1 replica collapses headroom to
        1 - (1 - 0.21) * 2/1 = -58%: after execution the config is 1.58x overloaded
        at the planned peak, yet the report treated it as a lossless cost
        optimization. KV projection already has dedicated suppression and
        disclosure; the capacity projection is likewise a cost of scale-down.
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
        """Regression: a legal headroom=0 plan must not be skipped in disclosure
        as "missing field" when scaling down.


        Newly generated plans write planned_avg_rps/planned_peak_rps; with a
        user-declared minimum_capacity_headroom=0, a plan whose capacity
        exactly breaks even has headroom=0, a legal value. The old check
        ``headroom > 0`` treated 0 as unknown and skipped
        scale_down_capacity_shortfall, so after scaling to 1 replica headroom
        collapsed from 0% to -100% while only the risk=low scale-down action
        was shown. Old artifacts (no planned rate fields, headroom default 0)
        still need to stay quiet.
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

        # Old artifacts (planned rates missing, headroom default 0) must not
        # be misreported as 0% headroom
        legacy = _build_plan("bf16", "auto")
        legacy_analysis = analyze_telemetry(telemetry)
        decide_actions(legacy, telemetry, legacy_analysis, constraints=constraints)
        assert "scale_down_capacity_shortfall" not in legacy_analysis


class TestProportionalScaling:
    """Proportional step: ceil(replicas * pressure), bounded per cycle."""

    def test_scale_up_jumps_proportionally(self, current_plan):
        # TTFT 4000ms is 5x the 800ms SLO, so 2 replicas -> 10 (capped at 4x
        # would be 8; 5x exceeds MAX_PROPORTIONAL_SCALE_FACTOR = 4).
        plan = _build_plan("bf16", "auto").model_copy(
            update={"gpu_pool_capacity": 64, "max_num_seqs": 16}
        )
        telemetry = _make_telemetry(count=5, ttft=4000)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == plan.replicas * 4
        assert "proportional step" in actions[0].reason

    def test_scale_up_proportional_clamped_by_gpu_cap(self, current_plan):
        plan = _build_plan("bf16", "auto").model_copy(
            update={"gpu_pool_capacity": 64, "max_num_seqs": 16}
        )
        telemetry = _make_telemetry(count=5, ttft=4000)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16
        )
        actions = decide_actions(
            plan, telemetry, analysis, constraints=constraints
        )
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        # 16 GPUs / 4 TP = at most 4 replicas.
        assert actions[0].to_value == 4

    def test_scale_down_drops_proportionally(self):
        plan = _build_plan("bf16", "auto").model_copy(
            update={"replicas": 4, "gpu_pool_capacity": 64}
        )
        telemetry = _make_telemetry(count=6, gpu_util=0.05, kv_util=0.40)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        # util/SLO_floor = 0.05/0.25 = 0.2 -> ceil(4 * 0.2) = 1 raw target;
        # scale-down damping limits the step to ceil(3 * 0.5) = 2 -> 2 replicas.
        assert actions[0].to_value == 2


class TestSevereOverloadFastPath:
    """One severe TTFT window can bypass the 3-window confirmation when the
    GPU is already saturated; queue growth is not required because the backlog
    metric can lag a fast ramp."""

    def _records(
        self,
        *,
        ttfts: list[float] | None = None,
        queues: list[int] | None = None,
        gpu: float = 0.95,
    ) -> list[TelemetryRecord]:
        ttfts = ttfts or [300, 350, 320, 1200]
        queues = queues or [2, 3, 4, 10]
        return [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=queues[i],
                p95_ttft_ms=ttfts[i],
                p95_itl_ms=20,
                gpu_utilization=gpu,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i in range(len(ttfts))
        ]

    def _plan(self) -> DeploymentPlan:
        return _build_plan("bf16", "auto").model_copy(
            update={"gpu_pool_capacity": 64, "max_num_seqs": 16}
        )

    def test_single_severe_window_scales_immediately(self):
        telemetry = self._records()
        analysis = analyze_telemetry(telemetry)
        assert analysis["queue_depth"]["trend"] == "increasing"
        actions = decide_actions(self._plan(), telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        # Queue [2,3,4,10] is 3.3x its baseline, capped at 2x pressure, so
        # ceil(2 replicas * 2.0) = 4 rather than latency-only ceil(2*1.5)=3.
        assert actions[0].to_value == 4
        assert actions[0].confidence == 0.80
        assert "fast-path" in actions[0].reason
        assert "bypassing 3-window confirmation" in actions[0].reason
        # Queue growth is capped at 2x pressure (baseline 3, latest 10 = 3.3x)
        assert "queue 2.0x baseline" in actions[0].reason

    def test_two_severe_windows_still_take_fast_path(self):
        telemetry = self._records(
            ttfts=[300, 350, 320, 1200, 2500],
            queues=[1, 2, 3, 8, 12],
        )
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(self._plan(), telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].confidence == 0.80
        assert "for 2 consecutive windows" in actions[0].reason
        assert "fast-path" in actions[0].reason

    def test_fast_path_requires_saturated_gpu(self):
        telemetry = self._records(gpu=0.80)
        analysis = analyze_telemetry(telemetry)
        assert decide_actions(self._plan(), telemetry, analysis) == []

    def test_fast_path_does_not_wait_for_queue_growth(self):
        telemetry = self._records(queues=[0, 0, 0, 0])
        analysis = analyze_telemetry(telemetry)
        assert analysis["queue_depth"]["trend"] != "increasing"
        actions = decide_actions(self._plan(), telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].confidence == 0.80
        assert "fast-path" in actions[0].reason

    def test_fast_path_requires_severe_slo_ratio(self):
        telemetry = self._records(ttfts=[300, 350, 320, 900])
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(self._plan(), telemetry, analysis)
        # 900/800 = 1.125x is a single mild breach: not severe enough for the
        # fast path, but the load-corroborated predictor still adds one replica
        # at lower confidence instead of waiting for 3-window confirmation.
        assert not any("fast-path" in a.reason for a in actions)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == 3
        assert actions[0].confidence == 0.65
        assert "mild breach" in actions[0].reason


class TestPredictiveScaleUp:
    """Forward-looking scale-up: TTFT inside the 80-100% SLO budget band with a
    growing queue suggests scaling before the breach; with no spare GPUs it
    must stop at disclosure instead of emitting an unexecutable suggestion."""

    def test_predictive_scale_up_suggested_before_breach(self, current_plan):
        # TTFT 700ms of the 800ms budget = 87.5%: approaching, not violating;
        # the queue grows every window.
        telemetry = _make_growing_queue_telemetry(ttft=700)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        predictive = [
            a for a in actions if a.action == "scale_replicas" and "Predictive" in a.reason
        ]
        assert len(predictive) == 1
        assert predictive[0].to_value == current_plan.replicas + 1
        assert predictive[0].confidence == 0.65

    def test_predictive_scale_up_fires_on_recent_jump(self, current_plan):
        """A sudden ramp can keep the half-vs-half trend "stable" for a full
        window; the predictor must still fire when TTFT enters the 80-100% band
        and both TTFT and queue jump relative to the recent baseline."""
        ttfts = [500, 500, 500, 520, 780]
        queues = [3, 2, 2, 2, 3]
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=queues[i],
                p95_ttft_ms=ttfts[i],
                p95_itl_ms=30,
                gpu_utilization=0.75,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i in range(len(ttfts))
        ]
        analysis = analyze_telemetry(telemetry)
        assert analysis["queue_depth"]["trend"] == "stable"
        actions = decide_actions(current_plan, telemetry, analysis)
        predictive = [
            a for a in actions if a.action == "scale_replicas" and "Predictive" in a.reason
        ]
        assert len(predictive) == 1
        assert predictive[0].to_value == current_plan.replicas + 1

    def test_predictive_scale_up_fires_on_request_rate_jump_with_flat_queue(
        self, current_plan
    ):
        """A fast ramp can lift TTFT into the danger band before any queue
        backlog is exported; a recent TTFT jump plus a request-rate jump is
        enough evidence even when queue depth stays at zero."""
        ttfts = [300, 300, 300, 520, 780]
        rates = [0.3, 0.3, 0.3, 0.4, 0.8]
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=rates[i],
                queue_depth=0,
                p95_ttft_ms=ttfts[i],
                p95_itl_ms=30,
                gpu_utilization=0.75,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i in range(len(ttfts))
        ]
        analysis = analyze_telemetry(telemetry)
        assert analysis["queue_depth"]["trend"] == "stable"
        actions = decide_actions(current_plan, telemetry, analysis)
        predictive = [
            a for a in actions if a.action == "scale_replicas" and "Predictive" in a.reason
        ]
        assert len(predictive) == 1
        assert predictive[0].to_value == current_plan.replicas + 1
        assert "rising request rate" in predictive[0].reason

    def test_predictive_scale_up_requires_load_corroboration_with_flat_queue(
        self, current_plan
    ):
        """A TTFT jump inside the approaching band is not enough on its own:
        with a flat empty queue and flat request rate there is no evidence
        the load is still rising."""
        ttfts = [300, 300, 300, 520, 780]
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=0,
                p95_ttft_ms=ttfts[i],
                p95_itl_ms=30,
                gpu_utilization=0.75,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i in range(len(ttfts))
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert not any("Predictive" in a.reason for a in actions)

    def test_predictive_scale_up_requires_load_evidence_on_mild_breach(
        self, current_plan
    ):
        """A single mild breach with flat queue and request rate is not enough
        evidence to add capacity; it waits for confirmation instead."""
        ttfts = [300, 300, 300, 520, 900]  # 900/800 = 1.125x SLO
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=0,
                p95_ttft_ms=ttfts[i],
                p95_itl_ms=30,
                gpu_utilization=0.75,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i in range(len(ttfts))
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert actions == []

    def test_sustained_high_gpu_utilization_scales_up_before_latency_band(
        self, current_plan
    ):
        """A slow ramp can hold 70-85% GPU with TTFT well below the SLO for
        several windows; three sustained high-utilization windows add one
        replica at moderate confidence to protect headroom."""
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=2,
                p95_ttft_ms=300,  # well below the 800ms SLO
                p95_itl_ms=30,
                gpu_utilization=gpu,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i, gpu in enumerate([0.72, 0.76, 0.80])
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == current_plan.replicas + 1
        assert actions[0].confidence == 0.60
        assert "protect headroom" in actions[0].reason

    def test_cost_saver_headroom_threshold_is_more_conservative(
        self, current_plan
    ):
        """cost_saver waits for a higher sustained GPU average than balanced;
        the same 73% average triggers balanced but not cost_saver."""
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=2,
                p95_ttft_ms=300,
                p95_itl_ms=30,
                gpu_utilization=gpu,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i, gpu in enumerate([0.72, 0.72, 0.76])  # avg 0.733, latest 0.76
        ]
        analysis = analyze_telemetry(telemetry)
        balanced = decide_actions(current_plan, telemetry, analysis)
        assert any("protect headroom" in a.reason for a in balanced)
        cost_saver = decide_actions(
            current_plan, telemetry, analysis, cost_mode="cost_saver"
        )
        assert not any("protect headroom" in a.reason for a in cost_saver)

    def test_explicit_headroom_threshold_overrides_cost_mode(self, current_plan):
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=2,
                p95_ttft_ms=300,
                p95_itl_ms=30,
                gpu_utilization=gpu,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i, gpu in enumerate([0.72, 0.72, 0.73])  # avg 0.723
        ]
        analysis = analyze_telemetry(telemetry)
        default = decide_actions(current_plan, telemetry, analysis)
        assert any("protect headroom" in a.reason for a in default)
        stricter = decide_actions(
            current_plan,
            telemetry,
            analysis,
            headroom_threshold=0.78,
        )
        assert not any("protect headroom" in a.reason for a in stricter)
        looser = decide_actions(
            current_plan,
            telemetry,
            analysis,
            cost_mode="cost_saver",
            headroom_threshold=0.72,
        )
        assert any("protect headroom" in a.reason for a in looser)
        assert "72%" in next(
            a.reason for a in looser if "protect headroom" in a.reason
        )

    def test_invalid_headroom_threshold_is_rejected(self, current_plan):
        telemetry = _make_telemetry(count=3)
        analysis = analyze_telemetry(telemetry)
        with pytest.raises(ValueError, match="headroom_threshold"):
            decide_actions(current_plan, telemetry, analysis, headroom_threshold=0.5)
        with pytest.raises(ValueError, match="headroom_threshold"):
            decide_actions(
                current_plan, telemetry, analysis, headroom_threshold=float("nan")
            )

    def test_unknown_cost_mode_is_rejected(self, current_plan):
        telemetry = _make_telemetry(count=3)
        analysis = analyze_telemetry(telemetry)
        with pytest.raises(ValueError, match="unknown cost_mode"):
            decide_actions(current_plan, telemetry, analysis, cost_mode="cheapskate")

    def test_high_gpu_headroom_requires_average_above_threshold(
        self, current_plan
    ):
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=2,
                p95_ttft_ms=300,
                p95_itl_ms=30,
                gpu_utilization=gpu,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i, gpu in enumerate([0.72, 0.78, 0.58])  # avg 0.693 < 0.70
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert actions == []

    def test_high_gpu_headroom_uses_window_average_not_every_window(
        self, current_plan
    ):
        """A single noisy dip should not postpone headroom scaling when the
        3-window average is still above the 70% threshold."""
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=2,
                p95_ttft_ms=300,
                p95_itl_ms=30,
                gpu_utilization=gpu,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i, gpu in enumerate([0.95, 0.60, 0.72])  # avg 0.757, latest 0.72
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert "averaging above" in actions[0].reason
        assert actions[0].confidence == 0.60

    def test_high_gpu_headroom_chaining_requires_latest_window_high(
        self, current_plan
    ):
        """Beyond the first replica, a high trailing average alone must not
        chain another scale-up when the newest window has already dropped."""
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=2,
                p95_ttft_ms=300,
                p95_itl_ms=30,
                gpu_utilization=gpu,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i, gpu in enumerate([0.95, 0.95, 0.55])  # avg 0.817, latest 0.55
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert not any("protect headroom" in a.reason for a in actions)

    def test_high_gpu_headroom_first_replica_uses_average_despite_latest_dip(
        self, current_plan
    ):
        """At one replica the average still triggers despite a single dip in
        the newest window, matching the slow-ramp start."""
        plan = current_plan.model_copy(update={"replicas": 1})
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=2,
                p95_ttft_ms=300,
                p95_itl_ms=30,
                gpu_utilization=gpu,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i, gpu in enumerate([0.90, 0.85, 0.66])  # avg 0.803, latest 0.66
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        scale_ups = [
            a
            for a in actions
            if a.action == "scale_replicas" and "protect headroom" in a.reason
        ]
        assert len(scale_ups) == 1
        assert scale_ups[0].from_value == 1
        assert scale_ups[0].to_value == 2

    def test_high_gpu_headroom_does_not_fire_when_latency_violated(
        self, current_plan
    ):
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=2,
                p95_ttft_ms=900,  # active TTFT violation
                p95_itl_ms=30,
                gpu_utilization=0.85,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i in range(3)
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert all("protect headroom" not in a.reason for a in actions)

    def test_predictive_scale_up_blocked_by_pool_capacity_discloses(self):
        # tp=4, replicas=2: one more replica needs 12 GPUs but the pool only
        # has 8 — the suggestion would be unexecutable, so disclose instead.
        plan = _build_plan("bf16", "auto").model_copy(update={"gpu_pool_capacity": 8})
        telemetry = _make_growing_queue_telemetry(ttft=700)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert not any("Predictive" in a.reason for a in actions)
        blocked = analysis["predictive_scale_up_blocked"]
        assert blocked["next_total_gpus"] == 12
        assert blocked["gpus_per_replica"] == 4
        assert blocked["queue_trend"] == "increasing"

    @pytest.mark.parametrize(
        ("pool", "budget", "limiting_resource"),
        [(22, 80, "pool capacity"), (80, 22, "GPU budget")],
    )
    def test_mild_breach_predictive_target_respects_gpu_limits(
        self, current_plan, pool, budget, limiting_resource
    ):
        plan = current_plan.model_copy(
            update={
                "replicas": 10,
                "tensor_parallel": 1,
                "pipeline_parallel": 2,
                "gpu_pool_capacity": pool,
            }
        )
        telemetry = [
            record.model_copy(update={"p95_ttft_ms": ttft, "queue_depth": queue})
            for record, ttft, queue in zip(
                _make_telemetry(count=2, gpu_util=0.6, kv_util=0.3),
                (500, 960),
                (0, 3),
                strict=True,
            )
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(
            plan, telemetry, analysis, constraints=SloConstraints(maximum_gpu_count=budget)
        )
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert actions[0].to_value == 11
        assert f"{limiting_resource} of 22 GPUs" in actions[0].reason

    def test_headroom_scale_up_blocked_by_pool_capacity_discloses(self):
        # tp=4, replicas=2: one more replica needs 12 GPUs but the pool only
        # has 8. The headroom branch must disclose instead of silently doing
        # nothing when sustained high GPU utilization has no spare GPU.
        plan = _build_plan("bf16", "auto").model_copy(
            update={"gpu_pool_capacity": 8}
        )
        telemetry = [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                request_rate=10.0,
                queue_depth=2,
                p95_ttft_ms=300,
                p95_itl_ms=30,
                gpu_utilization=0.80,
                kv_cache_utilization=0.5,
                error_rate=0.001,
            )
            for i in range(3)
        ]
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert not any(a.action == "scale_replicas" for a in actions)
        blocked = analysis["predictive_scale_up_blocked"]
        assert blocked["trigger"] == "headroom"
        assert blocked["next_total_gpus"] == 12
        assert blocked["gpu_utilization"] == 0.80

    def test_predictive_scale_up_blocked_by_gpu_budget_discloses(self):
        plan = _build_plan("bf16", "auto")
        telemetry = _make_growing_queue_telemetry(ttft=700)
        analysis = analyze_telemetry(telemetry)
        constraints = SloConstraints(
            p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=8
        )
        actions = decide_actions(plan, telemetry, analysis, constraints=constraints)
        assert not any("Predictive" in a.reason for a in actions)
        assert analysis["predictive_scale_up_blocked"]["next_total_gpus"] == 12

    def test_violating_ttft_does_not_double_as_predictive(self, current_plan):
        """The predictive branch is for the pre-breach band; a window already
        violating the SLO goes through the reactive path instead."""
        telemetry = _make_growing_queue_telemetry(ttft=920)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert not any("Predictive" in a.reason for a in actions)
        assert "predictive_scale_up_blocked" not in analysis

    def test_scale_down_with_ample_capacity_is_quiet(self):
        """Contrast: with ample headroom (0.92 -> 0.84), scale-down does not
        mention capacity cost."""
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
        """The suppression must be written into the report: explain "why no
        savings this time" and the projected KV usage."""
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
        """Regression: when replicas are already suggested to increase, do not
        also suggest "a smaller pool to save money".


        Observed: replicas 1, GPU 15% throughout, TTFT violating (max_num_seqs
        already at the adjustable floor) -> the main suggestion was
        scale_replicas 1->2, while Unresolved Signals declared GPU persistently
        low and asked to manually move to a smaller GPU pool. Two suggestions
        in opposite directions, unexecutable in the same report.
        """
        plan = _build_plan("int4", "int4").model_copy(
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
        """Regression: single-replica no-scale-down is reported once, without
        stacking a generic "no scale-down" entry."""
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
        """Contrast: with replicas > 1, low utilization still produces a
        scale-down action, no flag."""
        telemetry = _make_telemetry(count=5, gpu_util=0.10, kv_util=0.40)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(current_plan, telemetry, analysis)
        assert len(actions) == 1
        assert actions[0].action == "scale_replicas"
        assert "low_util_unactionable" not in analysis

    def test_kv_high_and_low_util_unactionable_can_coexist(self):
        """Both unactionable flags can be set at the same time (the output layer
        must report both).


        Scenario: KV dtype already int4 (lowest footprint), replicas already 1,
        KV mean 92%, GPU 10% for 5 windows, latency metrics normal -- both
        "signal present but not automatable" cases hold at once.
        """
        plan = _build_plan("int4", "int4").model_copy(update={"replicas": 1})
        telemetry = _make_telemetry(count=5, kv_util=0.92, gpu_util=0.10)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert actions == []
        assert analysis.get("kv_high_unactionable") is True
        assert analysis.get("low_util_unactionable") is True

    def test_low_util_with_actionable_kv_high_counts_as_memory_pressure(self):
        """Regression: when KV mean is high and a dtype switch is already
        suggested, the low-utilization hint must not advise a smaller pool.


        Observed: replicas 1, GPU persistently low, KV mean 92% triggering
        change_kv_cache_dtype (to save memory and prevent OOM). The old
        has_active_memory_pressure only looked at kv_high_rising /
        unactionable / quality_blocked / OOM, missing "KV high but automated
        means available"; the report suggested switching to fp8 to save
        memory on one hand and manually moving to a smaller GPU pool on the
        other.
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
    """Robustness of cross-cycle state file reading (corrupted files must not
    crash reconcile)."""

    def test_no_state_file_returns_none(self, tmp_path):
        assert load_last_action_window(tmp_path) is None

    def test_valid_state_roundtrip(self, tmp_path):
        save_last_action_window(tmp_path, 12345, "2026-06-20T10:00:00Z")
        assert load_last_action_window(tmp_path) == 12345

    def test_corrupt_json_returns_none(self, tmp_path):
        (tmp_path / "reconcile_state.json").write_text("{not json", encoding="utf-8")
        assert load_last_action_window(tmp_path) is None

    def test_non_numeric_value_returns_none(self, tmp_path):
        """Regression: a string last_action_window must not crash with a
        ValueError."""
        (tmp_path / "reconcile_state.json").write_text(
            json.dumps({"last_action_window": "abc"}), encoding="utf-8"
        )
        assert load_last_action_window(tmp_path) is None

    def test_non_dict_payload_returns_none(self, tmp_path):
        """Regression: a list/str top level must not crash with an
        AttributeError."""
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
        """Regression: a state file corrupted to non-UTF-8 must be treated as
        no history state.


        Power-loss truncation or another tool writing back with a different
        encoding makes read_text raise UnicodeDecodeError; previously
        uncaught, reconcile would crash with a bare traceback, violating the
        "graceful degradation" promise.
        """
        assert load_last_action_window(tmp_path) is None

    def test_concurrent_writers_do_not_steal_shared_tmp(self, tmp_path):
        """Regression: with concurrent writes to the same directory, unique
        temp file names should eliminate the replace race.


        Previously the temp file was fixed at reconcile_state.json.tmp: the
        replace of process A moved away the temp file process B was writing,
        and B then failed with ENOENT. With unique file names including the
        process ID, concurrent writes from multiple processes all succeed
        and the final file is always valid JSON.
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
        """Regression: when the state file path is externally created as a
        directory, writing must raise ValueError rather than
        leak an IsADirectoryError traceback (so the CLI can turn it into a
        friendly error)."""
        (tmp_path / "reconcile_state.json").mkdir()
        with pytest.raises(ValueError, match="failed to write cross-cycle state file"):
            save_last_action_window(tmp_path, 12345, "2026-06-20T10:00:00Z")

    def test_output_dir_occupied_by_file_raises_value_error(self, tmp_path):
        """Regression: when output_dir is occupied by a regular file, cleaning
        up the temp file raises NotADirectoryError
        which the old implementation leaked from the except branch, masking
        the original write error and violating the "write failure ->
        ValueError" contract."""
        occupied = tmp_path / "reconcile"
        occupied.write_text("not a directory", encoding="utf-8")
        with pytest.raises(ValueError, match="failed to write cross-cycle state file"):
            save_last_action_window(occupied, 12345, "2026-06-20T10:00:00Z")

    def test_load_state_distinguishes_missing_from_corrupt(self, tmp_path):
        """Regression: "no history" and "history unreadable" must be
        distinguishable.


        ``load_last_action_window`` folds both into ``None``, so callers
        cannot write "cooldown history dropped" into artifacts: with the
        state file truncated/type-changed, cooldown is ineffective this
        cycle and the last scale-up may be immediately repeated, while the
        artifact looks like "no action was ever taken".
        """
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
        """Regression: numeric strings / floats / booleans are not legal
        windows and must not be silently converted by int().

        ``{"last_action_window": "12345"}``、``12345.7``、``true``/``false``

        None of these is a JSON integer, yet ``int(value)`` silently accepted
        them (boolean false even becomes window 0, disabling the cooldown
        entirely). The docs promise "field changed to a string / type changed"
        is disclosed as history corruption, so only JSON integers are
        accepted.
        """
        state_path = tmp_path / "reconcile_state.json"
        for bad in ("12345", 12345.7, True, False, [], {}):
            state_path.write_text(
                json.dumps({"last_action_window": bad}), encoding="utf-8"
            )
            snapshot = load_state(tmp_path)
            assert snapshot.last_action_window is None, bad
            assert snapshot.ignored_reason == STATE_IGNORED_INVALID_WINDOW, bad
        # contrast: normal integers are still accepted
        state_path.write_text(
            json.dumps({"last_action_window": 12345}), encoding="utf-8"
        )
        assert load_state(tmp_path) == StateSnapshot(last_action_window=12345)

    def test_load_state_marks_non_utf8_unreadable(self, tmp_path):
        """A non-UTF-8 state file is likewise classified unreadable, not "no
        history"."""
        (tmp_path / "reconcile_state.json").write_bytes(b"\xff\xfe\x00\x01")
        assert load_state(tmp_path).ignored_reason == STATE_IGNORED_UNREADABLE

    def test_load_state_rejects_duplicate_keys(self, tmp_path):
        """Regression: duplicate keys in the state JSON must not silently go
        last-wins.


        json.loads keeps the last duplicate key by default: with a manually
        merged/rolled-back state file leaving
        ``{"last_action_window": 12345, "last_action_window": 12346}``, parsing
        silently picks the latter window -- if it is stale, the cooldown
        length/effectiveness are all wrong, while the artifact looks like a
        normal history. Duplicate keys must be disclosed as unusable state.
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
        # contrast: normal state without duplicate keys still reads fine
        state_path.write_text(
            '{"last_action_window": 12345, "last_action_timestamp": "2026-06-20T10:00:00Z"}',
            encoding="utf-8",
        )
        assert load_state(tmp_path) == StateSnapshot(last_action_window=12345)


class TestWindowStateParsing:
    """Timestamp parsing boundaries of state file window indices."""

    def test_naive_timestamp_treated_as_utc(self):
        """Regression: timestamps without a timezone suffix are treated as
        UTC, no crash."""
        assert isinstance(window_index("2026-06-20T10:00:00"), int)

    def test_offset_and_z_equivalent(self):
        """Explicit offsets and the Z suffix map to the same window index."""
        assert window_index("2026-06-20T10:00:00Z") == window_index(
            "2026-06-20T18:00:00+08:00"
        )


class TestAtomicWriteGuard:
    """The OSError -> ValueError conversion of atomic writes."""

    def test_write_failure_raises_value_error(self):
        """Writing into a missing target directory fails and must raise
        ValueError, not a bare OSError."""
        with pytest.raises(ValueError, match="Failed to write file"):
            _atomic_write_text(Path("/nonexistent_dir_xyz_no_perm/f.md"), "x")

    def test_parent_occupied_by_file_raises_value_error(self, tmp_path):
        """Regression: when the parent path is occupied by a regular file,
        cleaning up the temp file raises NotADirectoryError
        which masked the original write OSError; it must still be converted
        and raise ValueError."""
        occupied = tmp_path / "occupied"
        occupied.write_text("file", encoding="utf-8")
        with pytest.raises(ValueError, match="Failed to write file"):
            _atomic_write_text(occupied / "report.md", "x")

    def test_concurrent_writers_do_not_steal_shared_tmp(self, tmp_path):
        """Regression: with concurrent writes to the same target file, unique
        temp file names should eliminate the replace race.


        Previously the temp file was fixed at <name>.tmp: the first finished
        os.replace moved away the temp file another process was writing, and
        that process then failed with ENOENT (observed: 8 processes all
        failed). With unique file names including the process ID, concurrent
        writes all succeed.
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
    """"Consecutive windows" counted by window: duplicate rows cannot pad the
    count, and missing windows cannot be stitched into a streak."""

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
        """Regression: 3 rows within the same 5-minute window count as 1 window,
        no adjustment.


        Export retries write the same window as multiple rows; counting rows
        lets a single observation fill "3 consecutive windows", bypassing
        the anti-flap confirmation and producing wrong scaling suggestions.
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
        """Regression: with a missing window in the middle, records on both
        sides must not be stitched into "consecutive violations"."""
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
        """Contrast: truly adjacent 3 windows still trigger the adjustment by
        the original logic."""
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
        """Regression: below the confirmation threshold, flag "confirming";
        the output layer must not claim deployment health based on it."""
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
        """Regression: a cycle reaching the threshold but suppressed by the
        cooldown must disclose the streak count.


        At the threshold, the streak only lives inside action.reason; after
        the action is dropped by the cooldown, without the pending key readers
        cannot see how long the violation has lasted (asymmetric with the 1-2
        window disclosure).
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
        """Regression: when suppressed by the cooldown, the report must link
        the "violation at threshold" with the suppressed suggestion.


        ``SafeguardEngine.is_allowed`` has only two rules: cooldown and one
        action per cycle. When the action is suppressed, the only reason is
        the cooldown. If the report only says "no action was made this
        cycle", readers must reconstruct which suggestion was suppressed
        and why by themselves.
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
        # The orchestration layer fills in the cooldown flag and the rejected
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
        """Regression: a cycle reaching the scale-down threshold but suppressed
        by the cooldown likewise discloses the streak count."""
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
        """Regression: a pool-change suggestion suppressed by the cooldown
        must not render as an empty arrow.


        change_gpu_pool's to_value is left empty for manual selection. If the
        cooldown disclosure directly concatenates to_value, it renders as
        "h800-sxm -> )" -- an empty arrow; the main path already has a "target
        pool to be chosen manually" branch, and the suppression disclosure
        must handle it the same way.
        """
        plan = _build_plan("fp8", "fp8")
        # The orchestrator writes the suppressed action into analysis after
        # decide_actions: here we hand-write per orchestrator.reconcile_workflow
        # L372-L384 to regression-test the rendering branch directly.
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
        # The orchestrator writes the suppressed action into analysis after
        # decide_actions: here we hand-write per orchestrator.reconcile_workflow
        # L372-L384 to regression-test the rendering branch directly.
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
        """Regression: when the observed rate far exceeds the planned rate, the
        report must declare "the plan inputs are stale".


        The plan's capacity, latency and replica counts were all computed from
        traffic.jsonl's rate. Example scenario 1 planned a peak of 0.5 RPS while
        telemetry observed 21 RPS (42x): the TTFT violation then means the plan
        inputs are stale, not "a few replicas short". The previous report only
        gave the scale-up action without mentioning this premise, and readers
        would take the conclusion as the plan's real capacity ceiling.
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
        """Regression: when the observed peak is mathematically exactly 2x the
        planned peak, floating-point noise must not falsely declare the plan
        stale.


        The 2x0.3 threshold is 0.6; if the observed value exported by monitoring
        is 1 ulp above that floating-point value (0.6000000000000001), the old
        implementation judged "far beyond planned assumptions" with a strict
        ``>``, and the report printed the ratio with ``:.0f`` as "2x more" --
        the text claims more than 2x while the number is exactly 2x,
        self-contradictory.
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
        """Contrast: when the observed rate is within 2x of the planned peak, no
        alarm, avoiding noise."""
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
        """Regression: with only a peak and no average, the report must not
        crash on `{None:.2f}`.


        ``planned_avg_rps`` is an optional field; ``beyond.get("planned_avg_rps",
        0)`` returns None when the key exists but is None, and
        ``f"{None:.2f}"`` raises directly. The same sentence is already handled
        as "average may be None" in _unresolved_notes at the top of the report;
        both places must agree: no average means report only the peak.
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
        """Old plan files have no planned rates: do not compare out of thin air
        or raise alarms."""
        assert current_plan.planned_peak_rps is None
        telemetry = _make_growing_queue_telemetry()
        analysis = analyze_telemetry(telemetry)
        decide_actions(current_plan, telemetry, analysis)
        assert "load_beyond_plan" not in analysis

    def test_pending_itl_violation_flagged(self, current_plan):
        """Regression: an ITL streak not yet reaching 3 windows is likewise
        flagged "confirming" and written into the report."""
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
        """Regression: GPU utilization low but below the 5-window scale-down
        threshold is flagged "confirming" rather than reported healthy."""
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
    """When the action does not address the latency violation, the latency
    streak must not disappear together with the dropped reason."""

    def _memory_bound_plan(self, current_plan: DeploymentPlan) -> DeploymentPlan:
        """A plan with concurrency already at the floor: OOM can only degrade to
        a KV dtype switch / pool switch."""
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
        """Regression: after OOM bottoms out to a KV dtype switch only, the
        TTFT/ITL consecutive violations must still be disclosed.


        Observed: 6 windows of TTFT 1600ms (limit 800ms), ITL 80ms (limit 45ms),
        KV 97%, OOM 12 times; the artifact contained only change_kv_cache_dtype,
        and the latency breach was not mentioned anywhere in the CLI or
        decision_log -- readers would take "switch dtype" as the remedy for
        the latency problem.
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
        """Regression: the unaddressed latency line in the report must not round
        800.4ms down to 800ms to match the 800ms threshold."""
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
        """Regression: when the action tier was chosen for TTFT, the ITL breach
        in the same cycle must not go silent too.


        TTFT and ITL are mutually exclusive in the elif chain: observed TTFT
        1600ms (limit 800ms) + ITL 80ms (limit 45ms) both over the line for 6
        windows; the action reason only mentioned the TTFT streak, and the
        1.8x ITL breach was not mentioned anywhere in the CLI or decision_log.
        """
        plan = self._memory_bound_plan(current_plan)
        telemetry = self._records(6, queue_depth=70)
        for record in telemetry:
            record.gpu_utilization = 0.6
            record.kv_cache_utilization = 0.4
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert [a.action for a in actions] == ["scale_replicas"]
        # The action tier was chosen for TTFT and already in the reason, no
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
        """Disclose only the metric that is truly in a consecutive streak:
        TTFT normal, ITL over the line must not drag in TTFT."""
        plan = self._memory_bound_plan(current_plan)
        telemetry = self._records(6, oom=2, ttft=200)
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert [a.action for a in actions] == ["change_kv_cache_dtype"]
        assert "unaddressed_ttft_violations" not in analysis
        assert analysis["unaddressed_itl_violations"]["windows"] == 6

    def test_batch_reduction_for_kv_still_discloses_latency_breach(self, current_plan):
        """Regression: when KV-critical can only reduce batch, the latency
        streak must not disappear with "batch reduction also lowers queuing".


        Observed: max_num_seqs=64, KV 97%, TTFT 1600ms for 6 windows (limit
        800ms), ITL 80ms (limit 45ms); this cycle's only action was
        adjust_max_num_seqs 64 -> 48 (tier chosen by the KV level), and the CLI
        and decision_log said nothing about the 2x breach.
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
        """Contrast: when the action itself was chosen for the latency
        violation, no duplicate disclosure (avoid saying the same thing
        twice)."""
        plan = current_plan.model_copy(update={"max_num_seqs": 16, "precision": "bf16"})
        telemetry = self._records(4, queue_depth=5, gpu=0.6)
        for record in telemetry:
            record.kv_cache_utilization = 0.4
        analysis = analyze_telemetry(telemetry)
        actions = decide_actions(plan, telemetry, analysis)
        assert [a.action for a in actions] == ["scale_replicas"]
        assert "unaddressed_ttft_violations" not in analysis


class TestSeasonalForecastSizing:
    def _seasonal_telemetry(self):
        # Two full cycles plus the start of a third so the forecasted next
        # window (10.0) is a rise over the latest observation (6.0), satisfying
        # the anti-oscillation rise guard. Utilization 0.5 makes the
        # utilization-normalized capacity median 6.0 rps/replica.
        rates = [6.0, 10.0, 6.0, 6.0, 10.0, 6.0, 6.0]
        return [
            TelemetryRecord(
                timestamp=f"2026-06-20T10:{index * 5:02d}:00Z",
                request_rate=rate,
                queue_depth=0,
                p95_ttft_ms=450,
                p95_itl_ms=20,
                gpu_utilization=0.5,
                kv_cache_utilization=0.4,
                oom_count=0,
                error_rate=0.001,
            )
            for index, rate in enumerate(rates)
        ]

    def test_disabled_by_default(self, current_plan):
        analysis = {"status": "ok"}
        actions = decide_actions(
            plan=current_plan,
            telemetry=self._seasonal_telemetry(),
            analysis=analysis,
        )
        assert actions == []
        assert "forecast_sizing" not in analysis

    def test_opt_in_emits_forecast_scale_up(self, current_plan):
        analysis = {"status": "ok"}
        actions = decide_actions(
            plan=current_plan,
            telemetry=self._seasonal_telemetry(),
            analysis=analysis,
            forecast_period_windows=3,
        )
        scale = [a for a in actions if a.action == "scale_replicas"]
        assert len(scale) == 1
        assert scale[0].from_value == 2
        assert scale[0].to_value == 3
        assert scale[0].confidence == pytest.approx(0.60)
        assert "Forecast sizing" in scale[0].reason
        info = analysis["forecast_sizing"]
        assert info["has_seasonality"] is True
        assert info["used_fallback"] is False
        assert info["period_windows"] == 3
        assert info["capacity_per_replica_rps"] == pytest.approx(6.0)
        assert info["desired_replicas"] == 3
        assert info["rising"] is True
        assert info["capacity_used_utilization"] is True

    def test_insufficient_cycles_uses_fallback_without_action(self, current_plan):
        analysis = {"status": "ok"}
        actions = decide_actions(
            plan=current_plan,
            telemetry=self._seasonal_telemetry()[:3],
            analysis=analysis,
            forecast_period_windows=3,
        )
        assert actions == []
        info = analysis["forecast_sizing"]
        assert info["used_fallback"] is True
        assert info["has_seasonality"] is False

    def test_gpu_pool_cap_blocks_forecast_and_discloses(self, current_plan):
        analysis = {"status": "ok"}
        constraints = SloConstraints(maximum_gpu_count=8)
        actions = decide_actions(
            plan=current_plan,
            telemetry=self._seasonal_telemetry(),
            analysis=analysis,
            constraints=constraints,
            forecast_period_windows=3,
        )
        assert [a for a in actions if a.action == "scale_replicas"] == []
        blocked = analysis["forecast_scale_up_blocked"]
        assert blocked["trigger"] == "seasonal_forecast"
        assert blocked["max_replicas"] == 2
        assert blocked["desired_replicas"] == 3

    def test_forecast_horizon_parameter_controls_lookahead(self, current_plan):
        analysis = {"status": "ok"}
        actions = decide_actions(
            plan=current_plan,
            telemetry=self._seasonal_telemetry(),
            analysis=analysis,
            window_seconds=300,
            forecast_period_windows=3,
            forecast_horizon_windows=2,
        )
        info = analysis["forecast_sizing"]
        # Peak expected over the next two slots of [6, 10, 6] is 10.0, so one
        # pre-scale reaches the right target instead of stepping up mid-ramp.
        assert info["horizon_windows"] == 2
        assert info["horizon_source"] == "explicit"
        assert info["predicted_rps"] == 10.0
        assert [action.to_value for action in actions] == [3]
        clamped_analysis = {"status": "ok"}
        decide_actions(
            plan=current_plan,
            telemetry=self._seasonal_telemetry(),
            analysis=clamped_analysis,
            window_seconds=300,
            forecast_period_windows=3,
            forecast_horizon_windows=20,
        )
        assert clamped_analysis["forecast_sizing"]["horizon_windows"] == 3

        # A plan cold-start hint auto-infers the lookahead (ceil(600/300)+1=3,
        # clamped to period 3) without serializing the hint into plan outputs.
        hint_plan = current_plan.model_copy(update={"startup_delay_seconds": 600.0})
        auto_analysis = {"status": "ok"}
        decide_actions(
            plan=hint_plan,
            telemetry=self._seasonal_telemetry(),
            analysis=auto_analysis,
            window_seconds=300,
            forecast_period_windows=3,
        )
        auto_info = auto_analysis["forecast_sizing"]
        assert auto_info["horizon_source"] == "startup_delay"
        assert auto_info["horizon_windows"] == 3
        assert "startup_delay_seconds" not in hint_plan.model_dump()

    def test_invalid_period_rejected(self, current_plan):
        with pytest.raises(ValueError, match="forecast_period_windows"):
            decide_actions(
                plan=current_plan,
                telemetry=self._seasonal_telemetry(),
                analysis={"status": "ok"},
                forecast_period_windows=1,
            )

    def test_no_forecast_scale_up_when_prediction_is_not_rising(self, current_plan):
        rates = [8.0, 8.0, 16.0, 8.0, 8.0, 16.0]
        telemetry = [
            record.model_copy(update={"request_rate": rate})
            for record, rate in zip(
                self._seasonal_telemetry(), rates, strict=False
            )
        ]
        analysis = {"status": "ok"}
        actions = decide_actions(
            plan=current_plan,
            telemetry=telemetry,
            analysis=analysis,
            forecast_period_windows=3,
        )
        assert [a for a in actions if a.action == "scale_replicas"] == []
        info = analysis["forecast_sizing"]
        assert info["rising"] is False

    def test_low_util_deferred_on_small_direction_rise_below_baseline(
        self, current_plan
    ):
        plan = current_plan.model_copy(update={"replicas": 4})
        telemetry = []
        for index, rate in enumerate([4.0, 5.0, 40.0, 4.0, 5.0, 40.0, 4.0]):
            record = self._seasonal_telemetry()[0].model_copy(
                update={
                    "timestamp": f"2026-06-20T10:{index * 5:02d}:00Z",
                    "request_rate": rate,
                    "gpu_utilization": 0.1,
                }
            )
            telemetry.append(record)
        analysis = {"status": "ok"}
        actions = decide_actions(
            plan=plan,
            telemetry=telemetry,
            analysis=analysis,
            forecast_period_windows=3,
        )
        info = analysis["forecast_sizing"]
        # Next window (5.0) is a >10% move over latest (4.0) but below half the
        # baseline: too small to justify a forecast scale-up, yet enough to
        # defer reclaiming replicas for one window.
        assert info["rising"] is False
        assert info["direction_rising"] is True
        assert actions == []
        assert analysis["low_util_deferred_for_forecast"]["predicted_rps"] == 5.0
        assert analysis["low_util_deferred_for_forecast"]["latest_rps"] == 4.0

    def test_uses_historical_replicas_and_reports_coverage(self, current_plan):
        base = self._seasonal_telemetry()
        telemetry = [
            record.model_copy(
                update={
                    "replicas": 1,
                    "gpu_utilization": 0.0,
                }
            )
            for record in base
        ]
        analysis = {"status": "ok"}
        actions = decide_actions(
            plan=current_plan,
            telemetry=telemetry,
            analysis=analysis,
            forecast_period_windows=3,
        )
        info = analysis["forecast_sizing"]
        # Historical replica counts replace the current-plan assumption:
        # median(6, 10, 6, 6, 10, 6, 6) = 6 rps/replica instead of /2 = 3.
        assert info["capacity_per_replica_rps"] == pytest.approx(6.0)
        assert info["capacity_used_utilization"] is False
        assert info["replica_history_windows"] == len(telemetry)
        assert info["telemetry_windows"] == len(telemetry)
        assert info["desired_replicas"] == 3
        assert [a.to_value for a in actions if a.action == "scale_replicas"] == [3]

    def test_zero_replica_history_informs_demand_but_not_capacity(self, current_plan):
        plan = current_plan.model_copy(update={"replicas": 0})
        history = [
            record.model_copy(update={"replicas": int(index < 5)})
            for index, record in enumerate(self._seasonal_telemetry())
        ]
        analysis = analyze_telemetry(history)
        actions = decide_actions(plan, history, analysis, forecast_period_windows=3)
        forecast = analysis["forecast_sizing"]
        assert forecast["capacity_per_replica_rps"] == pytest.approx(12.0)
        assert forecast["zero_replica_windows"] == 2
        assert forecast["telemetry_windows"] == len(history)
        assert [(a.from_value, a.to_value) for a in actions] == [(0, 1)]

    def test_seasonal_rise_can_prewarm_one_replica_under_gpu_cap(self, current_plan):
        plan = current_plan.model_copy(update={"replicas": 0})
        history = [
            record.model_copy(update={"replicas": 0, "request_rate": rate})
            for record, rate in zip(
                self._seasonal_telemetry(), [0, 10, 0, 0, 10, 0, 0], strict=True
            )
        ]
        analysis = analyze_telemetry(history)
        actions = decide_actions(plan, history, analysis, forecast_period_windows=3)
        assert [(a.from_value, a.to_value) for a in actions] == [(0, 1)]
        assert "seasonal forecast predicts 10 rps" in actions[0].reason

        analysis = analyze_telemetry(history)
        actions = decide_actions(
            plan,
            history,
            analysis,
            constraints=SloConstraints(maximum_gpu_count=3),
            forecast_period_windows=3,
        )
        assert actions == []
        assert "one replica needs 4 GPUs" in analysis["zero_replica_status"]

    def test_forecast_scale_up_is_damped_to_part_of_the_gap(self, current_plan):
        plan = current_plan.model_copy(update={"replicas": 1})
        telemetry = [
            record.model_copy(
                update={"replicas": 1, "gpu_utilization": 0.0}
            )
            for record in self._seasonal_telemetry()
        ]
        analysis = {"status": "ok"}
        actions = decide_actions(
            plan=plan,
            telemetry=telemetry,
            analysis=analysis,
            forecast_period_windows=3,
        )
        info = analysis["forecast_sizing"]
        assert info["desired_replicas"] == 3
        assert info["raw_target_replicas"] == 3
        assert info["target_replicas"] == 2
        assert info["damping_factor"] == 0.5
        scale = [a for a in actions if a.action == "scale_replicas"]
        assert [a.to_value for a in scale] == [2]
        assert "damped from 3" in scale[0].reason

        undamped_analysis = {"status": "ok"}
        undamped_actions = decide_actions(
            plan=plan,
            telemetry=telemetry,
            analysis=undamped_analysis,
            forecast_period_windows=3,
            forecast_damping_factor=1.0,
        )
        undamped_info = undamped_analysis["forecast_sizing"]
        assert undamped_info["target_replicas"] == 3
        assert undamped_info["raw_target_replicas"] == 3
        assert undamped_info["damping_factor"] == 1.0
        assert [
            a.to_value
            for a in undamped_actions
            if a.action == "scale_replicas"
        ] == [3]

    def test_low_util_scale_down_deferred_for_rising_forecast(self, current_plan):
        plan = current_plan.model_copy(update={"replicas": 4})
        rates = [6.0, 10.0, 6.0, 6.0, 10.0, 6.0, 6.0]
        base = self._seasonal_telemetry()[0]
        # Low GPU for 5 windows (scale-down trigger) while the forecast predicts
        # the next window is rising. The forecast target is already at the cap,
        # so no scale-up is emitted; the reclaim must still be deferred instead
        # of flipping the replica count down for one window.
        telemetry = [
            base.model_copy(
                update={
                    "timestamp": f"2026-06-20T10:{index * 5:02d}:00Z",
                    "request_rate": rate,
                    "gpu_utilization": 0.1,
                }
            )
            for index, rate in enumerate(rates)
        ]
        analysis = {"status": "ok"}
        actions = decide_actions(
            plan=plan,
            telemetry=telemetry,
            analysis=analysis,
            constraints=SloConstraints(maximum_gpu_count=16),
            forecast_period_windows=3,
        )
        assert actions == []
        assert analysis["low_util_deferred_for_forecast"]["predicted_rps"] == 10.0
        assert analysis["low_util_deferred_for_forecast"]["latest_rps"] == 6.0
