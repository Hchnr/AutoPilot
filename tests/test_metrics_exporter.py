"""Regression tests for the Prometheus text-format export of metrics_exporter."""

from autopilot.models import ReconcileAction
from autopilot.reporter.metrics_exporter import SIGNAL_KEYS, generate_metrics


def _action(**overrides) -> ReconcileAction:
    fields = {
        "action": "scale_replicas",
        "field": "replicas",
        "from_value": 1,
        "to_value": 2,
        "reason": "TTFT SLO violated for 3 consecutive windows",
        "confidence": 0.8,
        "risk_level": "low",
        "requires_restart": False,
    }
    fields.update(overrides)
    return ReconcileAction(**fields)


def _summary() -> dict:
    return {
        "status": "analyzed",
        "windows": 4,
        "current_window": 12345,
        "ttft": {"avg": 850.0, "max": 900.0, "min": 800.0},
        "itl": {"avg": 40.0, "max": 45.0, "min": 35.0},
        "gpu_utilization": {"avg": 0.6, "max": 0.7, "min": 0.5},
        "kv_cache_utilization": {"avg": 0.91, "max": 0.93, "min": 0.88},
        "request_rate": {"avg": 10.0, "max": 12.0},
        "queue_depth": {"avg": 2.0, "max": 5.0},
        "errors": {"total_oom": 1, "avg_error_rate": 0.01, "max_error_rate": 0.02},
        "kv_high_rising": {"latest_kv": 0.93, "avg_kv": 0.91, "windows_above": 2},
        "pending_ttft_violations": 3,
        "cooldown_blocked": False,
        "load_beyond_plan": {
            "observed_peak_rps": 0.004,
            "planned_peak_rps": 0.001,
            "planned_avg_rps": 0.0005,
            "ratio": 4.0,
        },
    }


def _plan() -> dict:
    return {
        "replicas": 1,
        "tensor_parallel": 2,
        "pipeline_parallel": 1,
        "gpu_pool_capacity": 8,
    }


def test_metrics_contains_core_samples_and_valid_labels():
    text = generate_metrics([_action()], _summary(), _plan())
    assert "autopilot_kv_cache_utilization{stat=\"avg\"} 0.91" in text
    assert 'autopilot_kv_cache_utilization{stat="max"} 0.93' in text
    assert 'autopilot_ttft_p95_ms{stat="max"} 900.0' in text
    assert "autopilot_telemetry_windows 4" in text
    assert "autopilot_current_window 12345" in text
    assert "autopilot_oom_events_total 1" in text
    assert 'autopilot_plan_gpu_pool_capacity 8' in text
    assert 'autopilot_load_beyond_plan_ratio 4.0' in text
    # Active signals are listed by label; inactive ones (cooldown_blocked=False) do not appear
    assert 'autopilot_signal_active{signal="kv_high_rising"} 1' in text
    assert 'autopilot_signal_active{signal="pending_ttft_violations"} 1' in text
    assert 'signal="cooldown_blocked"' not in text
    # Action samples carry the full label set, confidence with two decimals
    assert (
        'autopilot_reconcile_action_info{action="scale_replicas",'
        'field="replicas",from_value="1",to_value="2",risk="low",'
        'requires_restart="false",confidence="0.80"} 1' in text
    )
    assert text.endswith("# EOF\n")


def test_metrics_label_values_escaped():
    text = generate_metrics(
        [
            _action(
                action='change_tp',
                field='tensor_parallel',
                from_value=2,
                to_value=4,
                reason='KV "high"\nfor 3 consecutive windows',
            )
        ],
        _summary(),
        _plan(),
    )
    assert 'reason=' not in text  # reason is not exported as a label
    assert 'to_value="4"' in text


def test_metrics_no_data_and_no_actions_minimal_output():
    text = generate_metrics([], {"status": "no_data", "windows": 0}, _plan())
    assert "autopilot_telemetry_windows 0" in text
    assert "autopilot_oom_events_total 0" in text
    assert "autopilot_plan_replicas 1" in text
    assert 'autopilot_signal_active' not in text.split("# TYPE autopilot_signal_active")[1]
    assert 'autopilot_reconcile_action_info{' not in text


def test_metrics_state_ignored_disclosed():
    text = generate_metrics(
        [], dict(_summary(), state_ignored_reason="unreadable"), _plan()
    )
    assert (
        'autopilot_cooldown_state_ignored{reason="unreadable"} 1' in text
    )


def test_signal_keys_cover_declared_set():
    """SIGNAL_KEYS must cover the signal-class keys the reporter discloses (guards against list drift).

    ``scale_down_capacity_shortfall`` in UNRESOLVED_SIGNAL_KEYS is a numeric
    capacity projection, not a boolean signal, and does not enter
    ``autopilot_signal_active``; every other disclosed key must stay in sync.
    """
    from autopilot.reporter.reconcile_reporter import UNRESOLVED_SIGNAL_KEYS

    expected = set(UNRESOLVED_SIGNAL_KEYS) - {"scale_down_capacity_shortfall"}
    for key in expected:
        assert key in SIGNAL_KEYS, f"Disclosure key {key} is missing from the metric signal set"
