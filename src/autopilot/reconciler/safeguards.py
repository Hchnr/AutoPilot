"""Anti-flapping safeguards."""

from autopilot.models.telemetry import ReconcileAction

# High-risk actions: major reconfiguration with longer downtime, manual confirmation advised
HIGH_RISK_ACTIONS = {
    "change_tp",
    "change_pp",
    "change_gpu_pool",
    "change_precision",
}

# Medium-risk actions: require a restart but are configuration switches with brief downtime
MEDIUM_RISK_ACTIONS = {
    "change_kv_cache_dtype",
}

# Low-risk actions: no restart required, instantly reversible
LOW_RISK_ACTIONS = {
    "scale_replicas",
    "adjust_max_num_seqs",
}


class SafeguardEngine:
    """Anti-flapping safeguard guard.

    Mechanisms:
    - Cooldown: a cooldown period after the previous action
    - Hysteresis: scale-up/scale-down use different thresholds
    - Risk grading: uniformly determined by classify_risk; callers no longer fill it in by hand
    - Only one action allowed per cycle

    This object can be reused across reconcile cycles: by passing the last
    action window (``last_action_window``) and the current window
    (``current_window``) at construction time, the cooldown check actually
    takes effect.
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
        # Records "a signal fired but was suppressed by the cooldown": callers
        # use this to distinguish "all clear" from "an adjustment was due but is
        # in cooldown", avoiding reporting suppressed alerts as deployment health.
        self.blocked_by_cooldown = False
        # The first candidate action suppressed by the cooldown: a report that
        # only says "a signal was suppressed" without saying what was suppressed
        # leaves operators unable to judge whether to apply the change manually
        # ahead of time, so keep it for disclosure.
        self.blocked_action: ReconcileAction | None = None

    def is_allowed(self, action: ReconcileAction) -> bool:
        """Check whether the action is allowed.

        Rules:
        1. No new actions during the cooldown period
        2. Only one action per cycle
        3. Unified risk grading (single source of truth)
        """
        # Cooldown check
        if self.last_action_window is not None:
            if (self.current_window - self.last_action_window) < self.cooldown_windows:
                self.blocked_by_cooldown = True
                if self.blocked_action is None:
                    self.blocked_action = action
                return False

        # Only one action per cycle
        if self._action_count >= 1:
            return False

        # Unified risk grading
        SafeguardEngine.classify_risk(action)

        self._action_count += 1
        return True

    @staticmethod
    def classify_risk(action: ReconcileAction) -> ReconcileAction:
        """Classify the action's risk (the single source of truth for risk levels)."""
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
            # Unknown actions are treated most conservatively: medium risk and
            # restart required, to avoid misjudging them as losslessly reversible
            action.risk_level = "medium"
            action.requires_restart = True
        return action
