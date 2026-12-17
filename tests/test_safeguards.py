"""防震荡安全机制测试."""


from autopilot.models.telemetry import ReconcileAction
from autopilot.reconciler.safeguards import SafeguardEngine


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
    """防震荡安全机制测试集."""

    def test_cooldown_blocks_action(self):
        """验证: cooldown 期间阻止新操作."""
        engine = SafeguardEngine(
            cooldown_windows=3,
            last_action_window=8,
            current_window=10,  # 距上次操作只有 2 个窗口
        )
        action = _make_action()
        assert engine.is_allowed(action) is False

    def test_cooldown_blocked_flag_set_on_suppression(self):
        """回归: 被冷却期压制时须置位 blocked_by_cooldown.

        否则调用方无法区分「一切正常」与「本该调整但处于冷却」，会把同一条
        违反 SLO 的 telemetry 第二次 reconcile 误报为部署健康。
        """
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=8, current_window=10
        )
        assert engine.blocked_by_cooldown is False
        assert engine.is_allowed(_make_action()) is False
        assert engine.blocked_by_cooldown is True

    def test_cooldown_records_blocked_action(self):
        """回归: 被冷却压制的候选动作须被记录，供报告披露压的是什么.

        只置布尔位的话，报告只能说「有信号被压制」——运维不知道被压的是扩容
        还是降并发、幅度多少，无法判断是否需要人工提前执行同样的变更。
        """
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=8, current_window=10
        )
        action = _make_action()
        assert engine.is_allowed(action) is False
        assert engine.blocked_action is action

    def test_cooldown_blocked_action_keeps_first_candidate(self):
        """回归: 多个候选被压制时记录第一个（优先级最高的）."""
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=8, current_window=10
        )
        first = _make_action()
        second = _make_action()
        assert engine.is_allowed(first) is False
        assert engine.is_allowed(second) is False
        assert engine.blocked_action is first

    def test_cooldown_flag_not_set_when_allowed(self):
        """对照: 冷却期满、操作被允许时不得置位 blocked_by_cooldown."""
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=5, current_window=10
        )
        assert engine.is_allowed(_make_action()) is True
        assert engine.blocked_by_cooldown is False

    def test_cooldown_allows_after_period(self):
        """验证: cooldown 过后允许操作."""
        engine = SafeguardEngine(
            cooldown_windows=3,
            last_action_window=5,
            current_window=10,  # 距上次操作 5 个窗口
        )
        action = _make_action()
        assert engine.is_allowed(action) is True

    def test_cooldown_boundary_exactly_three_windows(self):
        """验证: 冷却边界恰为 3 窗口 — 距上次操作 3 窗口即允许，2 窗口仍阻断.

        回归: 文档曾把「操作窗口后的 3 个窗口」都算作冷却（等价 4 窗口），
        与代码/plan.md/testing.md 的「至少经过 3 个窗口」语义矛盾。这里把边界
        钉死，避免实现与文档再次漂移。
        """
        blocked = SafeguardEngine(
            cooldown_windows=3, last_action_window=6, current_window=8
        )
        assert blocked.is_allowed(_make_action()) is False  # delta=2
        allowed = SafeguardEngine(
            cooldown_windows=3, last_action_window=6, current_window=9
        )
        assert allowed.is_allowed(_make_action()) is True  # delta=3

    def test_no_previous_action_allowed(self):
        """验证: 无之前操作时允许."""
        engine = SafeguardEngine(
            cooldown_windows=3,
            last_action_window=None,
            current_window=0,
        )
        action = _make_action()
        assert engine.is_allowed(action) is True

    def test_single_action_per_cycle(self):
        """验证: 每个周期只允许一个操作."""
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=None, current_window=10
        )
        action1 = _make_action(action="scale_replicas")
        action2 = _make_action(action="adjust_max_num_seqs")
        assert engine.is_allowed(action1) is True
        assert engine.is_allowed(action2) is False

    def test_high_risk_flagged(self):
        """验证: 高风险操作被标记."""
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=None, current_window=10
        )
        action = _make_action(action="change_tp")
        engine.is_allowed(action)
        assert action.risk_level == "high"
        assert action.requires_restart is True

    def test_scale_replicas_low_risk(self):
        """验证: scale_replicas 是低风险."""
        engine = SafeguardEngine(
            cooldown_windows=3, last_action_window=None, current_window=10
        )
        action = _make_action(action="scale_replicas")
        engine.is_allowed(action)
        assert action.risk_level == "low"

    def test_classify_risk_change_precision(self):
        """验证: 修改 precision 是高风险."""
        action = _make_action(action="change_precision")
        SafeguardEngine.classify_risk(action)
        assert action.risk_level == "high"
        assert action.requires_restart is True

    def test_classify_risk_adjust_batch(self):
        """验证: 调整 batch 参数是低风险（无需重启，可立即回滚）."""
        action = _make_action(action="adjust_max_num_seqs")
        SafeguardEngine.classify_risk(action)
        assert action.risk_level == "low"
        assert action.requires_restart is False

    def test_classify_risk_change_gpu_pool(self):
        """验证: 切换 GPU 池是高风险."""
        action = _make_action(action="change_gpu_pool")
        SafeguardEngine.classify_risk(action)
        assert action.risk_level == "high"
        assert action.requires_restart is True

    def test_classify_risk_change_tp(self):
        """验证: 修改 TP 是高风险."""
        action = _make_action(action="change_tp")
        SafeguardEngine.classify_risk(action)
        assert action.risk_level == "high"
        assert action.requires_restart is True

    def test_classify_risk_change_kv_cache(self):
        """验证: 修改 KV cache 精度是中风险（需要重启但停机短暂）."""
        action = _make_action(action="change_kv_cache_dtype")
        SafeguardEngine.classify_risk(action)
        assert action.risk_level == "medium"
        assert action.requires_restart is True

    def test_classify_risk_unknown_action_conservative(self):
        """验证: 未知操作按最保守处理（中风险且需重启），不误判为可无损回滚."""
        action = _make_action(action="some_future_action")
        SafeguardEngine.classify_risk(action)
        assert action.risk_level == "medium"
        assert action.requires_restart is True
