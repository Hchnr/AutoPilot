"""executor: apply / rollback executor regression tests."""

import json

import pytest
import yaml

from autopilot.reconciler.executor import (
    ApplyError,
    apply_actions,
    rollback,
)


def _write_plan(path, replicas=1, max_num_seqs=64, tp=2):
    data = {
        "gpu_pool": "pool-a",
        "gpu_type": "H100-80GB",
        "backend": "vllm",
        "replicas": replicas,
        "tensor_parallel": tp,
        "pipeline_parallel": 1,
        "precision": "bf16",
        "kv_cache_dtype": "auto",
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": 8192,
        "enable_prefix_cache": True,
        "enable_chunked_prefill": True,
        "prefill_chunk_size": 2048,
    }
    path.write_text(yaml.dump(data), encoding="utf-8")
    return path


def _write_actions(path, records):
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_apply_rewrites_plan_and_writes_backup_and_log(tmp_path):
    plan = _write_plan(tmp_path / "deployment_plan.yaml")
    actions = _write_actions(
        tmp_path / "actions.json",
        [
            {
                "action": "scale_replicas",
                "field": "replicas",
                "from_value": 1,
                "to_value": 2,
                "reason": "TTFT violations",
                "confidence": 0.8,
                "risk_level": "low",
                "requires_restart": False,
            },
            {
                "action": "adjust_max_num_seqs",
                "field": "max_num_seqs",
                "from_value": 64,
                "to_value": 48,
                "reason": "KV pressure",
                "confidence": 0.7,
                "risk_level": "low",
                "requires_restart": False,
            },
        ],
    )
    out = tmp_path / "apply_out"
    apply_actions(plan, actions, out)

    merged = yaml.safe_load(plan.read_text(encoding="utf-8"))
    assert merged["replicas"] == 2
    assert merged["max_num_seqs"] == 48
    backup = yaml.safe_load((out / "plan_before_apply.yaml").read_text(encoding="utf-8"))
    assert backup["replicas"] == 1
    log = json.loads((out / "apply_log.json").read_text(encoding="utf-8"))
    assert log["rolled_back"] is False
    assert len(log["actions"]) == 2


def test_apply_dry_run_writes_nothing(tmp_path, capsys):
    plan = _write_plan(tmp_path / "deployment_plan.yaml")
    actions = _write_actions(
        tmp_path / "actions.json",
        [
            {
                "action": "adjust_max_num_seqs",
                "field": "max_num_seqs",
                "from_value": 64,
                "to_value": 32,
                "reason": "KV pressure",
                "confidence": 0.7,
                "risk_level": "low",
                "requires_restart": False,
            }
        ],
    )
    out = tmp_path / "apply_out"
    apply_actions(plan, actions, out, dry_run=True)

    assert yaml.safe_load(plan.read_text(encoding="utf-8"))["max_num_seqs"] == 64
    assert not out.exists()
    assert "dry-run: no files written" in capsys.readouterr().out


def test_apply_rejects_invalid_action(tmp_path):
    plan = _write_plan(tmp_path / "deployment_plan.yaml")
    actions = _write_actions(
        tmp_path / "actions.json",
        [
            {
                "action": "restart_backend",
                "field": "nonexistent",
                "from_value": 1,
                "to_value": 2,
                "reason": "x",
                "confidence": 0.8,
                "risk_level": "low",
                "requires_restart": False,
            }
        ],
    )
    out = tmp_path / "apply_out"
    with pytest.raises(ApplyError, match="not executable by apply"):
        apply_actions(plan, actions, out)
    # Atomicity: on failure, neither the plan nor the output directory may be modified
    assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 1
    assert not out.exists()


def test_apply_rejects_value_violating_plan_schema(tmp_path):
    plan = _write_plan(tmp_path / "deployment_plan.yaml")
    actions = _write_actions(
        tmp_path / "actions.json",
        [
            {
                "action": "scale_replicas",
                "field": "replicas",
                "from_value": 1,
                "to_value": 0,
                "reason": "overreacted signal",
                "confidence": 0.8,
                "risk_level": "low",
                "requires_restart": False,
            }
        ],
    )
    out = tmp_path / "apply_out"
    with pytest.raises(ApplyError, match="invalid plan"):
        apply_actions(plan, actions, out)
    assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 1
    assert not out.exists()


def test_rollback_restores_original_plan(tmp_path):
    plan = _write_plan(tmp_path / "deployment_plan.yaml", replicas=1)
    actions = _write_actions(
        tmp_path / "actions.json",
        [
            {
                "action": "scale_replicas",
                "field": "replicas",
                "from_value": 1,
                "to_value": 2,
                "reason": "TTFT violations",
                "confidence": 0.8,
                "risk_level": "low",
                "requires_restart": False,
            }
        ],
    )
    out = tmp_path / "apply_out"
    apply_actions(plan, actions, out)
    assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 2

    rollback(out)
    assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 1
    log = json.loads((out / "apply_log.json").read_text(encoding="utf-8"))
    assert log["rolled_back"] is True
    assert log["rolled_back_at"]


def test_rollback_twice_is_rejected(tmp_path):
    plan = _write_plan(tmp_path / "deployment_plan.yaml")
    actions = _write_actions(
        tmp_path / "actions.json",
        [
            {
                "action": "scale_replicas",
                "field": "replicas",
                "from_value": 1,
                "to_value": 2,
                "reason": "TTFT violations",
                "confidence": 0.8,
                "risk_level": "low",
                "requires_restart": False,
            }
        ],
    )
    out = tmp_path / "apply_out"
    apply_actions(plan, actions, out)
    rollback(out)
    with pytest.raises(ApplyError, match="already been rolled back"):
        rollback(out)


def test_rollback_without_apply_log_is_rejected(tmp_path):
    out = tmp_path / "empty_out"
    out.mkdir()
    with pytest.raises(ApplyError, match="nothing was applied here"):
        rollback(out)
