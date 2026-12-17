"""防震荡安全机制."""

from autopilot.models.telemetry import ReconcileAction

# 高风险操作：重大重配置，较长停机，建议人工确认
HIGH_RISK_ACTIONS = {
    "change_tp",
    "change_pp",
    "change_gpu_pool",
    "change_precision",
}

# 中风险操作：需要重启但属于配置开关，停机短暂
MEDIUM_RISK_ACTIONS = {
    "change_kv_cache_dtype",
}

# 低风险操作：无需重启，可立即回滚
LOW_RISK_ACTIONS = {
    "scale_replicas",
    "adjust_max_num_seqs",
}


class SafeguardEngine:
    """防震荡安全守卫.

    机制:
    - Cooldown: 上次操作后的冷却期
    - Hysteresis: 扩容/缩容使用不同阈值
    - 风险分级: 统一由 classify_risk 判定，调用方不再手填
    - 单次只允许一个操作

    该对象可跨 Reconcile 周期复用：通过在构造时传入上次操作窗口
    (``last_action_window``) 与当前窗口 (``current_window``)，
    cooldown 判断才能真正生效。
    """

    def __init__(
        self,
        cooldown_windows: int = 3,
        last_action_window: int | None = None,
        current_window: int = 0,
    ):
        self.cooldown_windows = cooldown_windows
        self.last_action_window = last_action_window
        self.current_window = current_window
        self._action_count = 0
        # 记录「有信号触发但被冷却期压制」：调用方据此区分「一切正常」与
        # 「本该调整但处于冷却」，避免把被压制的告警误报为部署健康。
        self.blocked_by_cooldown = False
        # 被冷却压制的首个候选动作：报告只说「有信号被压制」而不说压的是什么，
        # 运维无法判断要不要人工提前执行，故保留供披露。
        self.blocked_action: ReconcileAction | None = None

    def is_allowed(self, action: ReconcileAction) -> bool:
        """检查操作是否被允许.

        Rules:
        1. Cooldown 期间不允许新操作
        2. 单次只允许一个操作
        3. 统一风险分级（单一来源）
        """
        # Cooldown 检查
        if self.last_action_window is not None:
            if (self.current_window - self.last_action_window) < self.cooldown_windows:
                self.blocked_by_cooldown = True
                if self.blocked_action is None:
                    self.blocked_action = action
                return False

        # 单次只允许一个操作
        if self._action_count >= 1:
            return False

        # 统一风险分级
        SafeguardEngine.classify_risk(action)

        self._action_count += 1
        return True

    @staticmethod
    def classify_risk(action: ReconcileAction) -> ReconcileAction:
        """对操作进行风险分类（风险等级的唯一来源）."""
        if action.action in HIGH_RISK_ACTIONS:
            action.risk_level = "high"
            action.requires_restart = True
        elif action.action in MEDIUM_RISK_ACTIONS:
            action.risk_level = "medium"
            action.requires_restart = True
        elif action.action in LOW_RISK_ACTIONS:
            action.risk_level = "low"
            action.requires_restart = False
        else:
            # 未知操作按最保守处理：中风险且需重启，避免误判为可无损回滚
            action.risk_level = "medium"
            action.requires_restart = True
        return action
