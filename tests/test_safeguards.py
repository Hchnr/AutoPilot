"""Anti-oscillation safeguard tests."""

import re
from pathlib import Path

from autopilot.models.telemetry import ReconcileAction
from autopilot.reconciler.safeguards import SafeguardEngine

DOCS = Path(__file__).resolve().parent.parent / "docs"


def _make_action(action: str = "scale_replicas", **kwargs) -> ReconcileAction:
    defaults = dict(
        action=action,
        field="replicas",
        from_value=2,
        to_value=3,
        reason="test",
        confidence=0.85,
        risk_level="low",
        requires_restart=False,
    )
    defaults.update(kwargs)
    return ReconcileAction(**defaults)


class TestSafeguards:
    """Anti-oscillation safeguard test suite."""

    def test_cooldown_blocks_action(self):
        """Verify: new actions are blocked during the cooldown period."""
        engine = SafeguardEngine(
            cooldown_windows=3,
            last_action_window=8,
            current_window=10,  # only 2 windows since the last action
        )
        action = _make_action()
        assert engine.is_allowed(action) is False

    def test_cooldown_blocked_flag_set_on_suppression(self):
        """Regression: blocked_by_cooldown must be set when suppression occurs.

        Otherwise callers cannot distinguish "all healthy" from "adjustment
        needed but in cooldown", and a second reconcile of the same SLO-violating
        telemetry would misreport the deployment as healthy.
        """
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=8, current_window=10
        )
        assert engine.blocked_by_cooldown is False
        assert engine.is_allowed(_make_action()) is False
        assert engine.blocked_by_cooldown is True

    def test_cooldown_records_blocked_action(self):
        """Regression: suppressed candidate actions must be recorded so
        reports can disclose what was suppressed.

        With only a boolean flag, the report can say "a signal was suppressed"
        — operators would not know whether it was a scale-up or a concurrency
        reduction, by how much, and whether the same change needs to be applied
        manually first.
        """
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=8, current_window=10
        )
        action = _make_action()
        assert engine.is_allowed(action) is False
        assert engine.blocked_action is action

    def test_cooldown_blocked_action_keeps_first_candidate(self):
        """Regression: when multiple candidates are suppressed, the first
        (highest priority) is recorded."""
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=8, current_window=10
        )
        first = _make_action()
        second = _make_action()
        assert engine.is_allowed(first) is False
        assert engine.is_allowed(second) is False
        assert engine.blocked_action is first

    def test_cooldown_flag_not_set_when_allowed(self):
        """Control: when the cooldown has expired and the action is allowed,
        blocked_by_cooldown must not be set."""
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=5, current_window=10
        )
        assert engine.is_allowed(_make_action()) is True
        assert engine.blocked_by_cooldown is False

    def test_cooldown_allows_after_period(self):
        """Verify: actions are allowed after the cooldown period."""
        engine = SafeguardEngine(
            cooldown_windows=3,
            last_action_window=5,
            current_window=10,  # 5 windows since the last action
        )
        action = _make_action()
        assert engine.is_allowed(action) is True

    def test_cooldown_boundary_exactly_three_windows(self):
        """Verify: the cooldown boundary is exactly 3 windows — allowed at 3
        windows since the last action, still blocked at 2.

        Regression: the docs once counted all "3 windows after the action
        window" as cooldown (equivalent to 4 windows), contradicting the
        "at least 3 windows elapsed" semantics in code/plan.md/testing.md.
        This pins the boundary to prevent implementation/docs drift.
        """
        blocked = SafeguardEngine(
            cooldown_windows=3, last_action_window=6, current_window=8
        )
        assert blocked.is_allowed(_make_action()) is False  # delta=2
        allowed = SafeguardEngine(
            cooldown_windows=3, last_action_window=6, current_window=9
        )
        assert allowed.is_allowed(_make_action()) is True  # delta=3

    def test_doc_cooldown_example_matches_safeguards(self):
        """Regression: the docs' anti-oscillation example must match the
        cooldown boundary window by window.

        The doc example says "window 6 action -> windows 7-8 cooldown -> window
        9 allowed (3 windows since last action)", but the closing prose of the
        same section once read "blocks the following 3 windows" (equivalent to
        4 windows / 20 minutes): by that wording, window 9 should also be
        suppressed, contradicting the adjacent example line, and operators
        following the prose would wait an extra window for nothing. This test
        drives SafeguardEngine directly from the example text — whichever
        window the example marks as cooldown must be blocked and whichever it
        marks as allowed must be allowed, so any prose drift is caught.
        """
        doc = (DOCS / "closed-loop-control.md").read_text(encoding="utf-8")
        example = [
            line
            for line in doc.splitlines()
            if line.startswith(("Window ", "Windows "))
        ]
        assert example, "docs/closed-loop-control.md is missing the anti-oscillation example"

        action_window: int | None = None
        blocked: list[int] = []
        allowed: list[int] = []
        for line in example:
            windows = [int(n) for n in re.findall(r"\d+", line.split(":", 1)[0])]
            if "3 full windows since last action" in line:
                allowed.extend(windows)
            elif "action:" in line:
                assert len(windows) == 1
                action_window = windows[0]
            elif "cooldown" in line:
                blocked.extend(range(windows[0], windows[-1] + 1))
        assert action_window is not None, "example is missing the action window"
        assert blocked and allowed, "example must include both cooldown and allowed windows"

        for window in blocked:
            engine = SafeguardEngine(
                cooldown_windows=3,
                last_action_window=action_window,
                current_window=window,
            )
            assert engine.is_allowed(_make_action()) is False, (
                f"window {window} is marked as cooldown in the example, but the implementation allowed it"
            )
        for window in allowed:
            engine = SafeguardEngine(
                cooldown_windows=3,
                last_action_window=action_window,
                current_window=window,
            )
            assert engine.is_allowed(_make_action()) is True, (
                f"window {window} is marked as allowed in the example, but the implementation blocked it"
            )

    def test_no_previous_action_allowed(self):
        """Verify: allowed when there is no previous action."""
        engine = SafeguardEngine(
            cooldown_windows=3,
            last_action_window=None,
            current_window=0,
        )
        action = _make_action()
        assert engine.is_allowed(action) is True

    def test_single_action_per_cycle(self):
        """Verify: only one action is allowed per cycle."""
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=None, current_window=10
        )
        action1 = _make_action(action="scale_replicas")
        action2 = _make_action(action="adjust_max_num_seqs")
        assert engine.is_allowed(action1) is True
        assert engine.is_allowed(action2) is False

    def test_high_risk_flagged(self):
        """Verify: high-risk actions are flagged."""
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=None, current_window=10
        )
        action = _make_action(action="change_tp")
        engine.is_allowed(action)
        assert action.risk_level == "high"
        assert action.requires_restart is True

    def test_scale_replicas_low_risk(self):
        """Verify: scale_replicas is low risk."""
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=None, current_window=10
        )
        action = _make_action(action="scale_replicas")
        engine.is_allowed(action)
        assert action.risk_level == "low"

    def test_classify_risk_change_precision(self):
        """Verify: changing precision is high risk."""
        action = _make_action(action="change_precision")
        SafeguardEngine.classify_risk(action)
        assert action.risk_level == "high"
        assert action.requires_restart is True

    def test_classify_risk_adjust_batch(self):
        """Verify: adjusting batch parameters is low risk (no restart, can be
        rolled back immediately)."""
        action = _make_action(action="adjust_max_num_seqs")
        SafeguardEngine.classify_risk(action)
        assert action.risk_level == "low"
        assert action.requires_restart is False

    def test_classify_risk_change_gpu_pool(self):
        """Verify: switching GPU pool is high risk."""
        action = _make_action(action="change_gpu_pool")
        SafeguardEngine.classify_risk(action)
        assert action.risk_level == "high"
        assert action.requires_restart is True

    def test_classify_risk_change_tp(self):
        """Verify: changing TP is high risk."""
        action = _make_action(action="change_tp")
        SafeguardEngine.classify_risk(action)
        assert action.risk_level == "high"
        assert action.requires_restart is True

    def test_classify_risk_change_kv_cache(self):
        """Verify: changing KV cache precision is medium risk (restart needed
        but downtime is brief)."""
        action = _make_action(action="change_kv_cache_dtype")
        SafeguardEngine.classify_risk(action)
        assert action.risk_level == "medium"
        assert action.requires_restart is True

    def test_classify_risk_unknown_action_conservative(self):
        """Verify: unknown actions are treated most conservatively (medium
        risk and requires restart), not misjudged as losslessly rollbackable."""
        action = _make_action(action="some_future_action")
        SafeguardEngine.classify_risk(action)
        assert action.risk_level == "medium"
        assert action.requires_restart is True
