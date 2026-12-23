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
                "to_value": -2,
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


def _scale_actions(records=None, frm=1, to=4):
    records = records if records is not None else []
    records.append(
        {
            "action": "scale_replicas",
            "field": "replicas",
            "from_value": frm,
            "to_value": to,
            "reason": "TTFT violations",
            "confidence": 0.8,
            "risk_level": "low",
            "requires_restart": False,
        }
    )
    return records


def test_canary_apply_stages_replica_change(tmp_path):
    """--canary-steps 2 writes the replica change in validated stages:
    stage 1 lands the halfway point, stage 2 the exact target."""
    plan = _write_plan(tmp_path / "deployment_plan.yaml", replicas=1)
    actions = _write_actions(tmp_path / "actions.json", _scale_actions(frm=1, to=4))
    out = tmp_path / "apply_out"
    apply_actions(plan, actions, out, canary_steps=2)

    assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 4
    log = json.loads((out / "apply_log.json").read_text(encoding="utf-8"))
    assert log["mode"] == "canary"
    assert log["canary_stage"] == "2/2"
    assert log["actions"][0]["to_value"] == 4
    # The backup must still be the pre-apply original (rollback target).
    backup = yaml.safe_load((out / "plan_before_apply.yaml").read_text(encoding="utf-8"))
    assert backup["replicas"] == 1


def test_canary_intermediate_stage_is_validated_and_written(tmp_path, capsys):
    """Each stage is a real plan write (validated), not just a printout:
    after the run the plan equals the final stage and every stage was echoed."""
    plan = _write_plan(tmp_path / "deployment_plan.yaml", replicas=2)
    actions = _write_actions(tmp_path / "actions.json", _scale_actions(frm=2, to=3))
    out = tmp_path / "apply_out"
    apply_actions(plan, actions, out, canary_steps=3)

    output = capsys.readouterr().out
    assert "canary stage 1/3" in output and "canary stage 3/3" in output
    # round(2 + 1*1/3) = 2, round(2 + 1*2/3) = 2, final = 3: the plan must
    # end at the exact target, never short of it due to rounding.
    assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 3


def test_canary_non_replica_actions_land_only_in_final_stage(tmp_path):
    """dtype/pool/TP changes have no meaningful halfway state: they must be
    absent from intermediate stages and present in the final one."""
    plan = _write_plan(tmp_path / "deployment_plan.yaml", replicas=1)
    records = _scale_actions(frm=1, to=4)
    records.append(
        {
            "action": "change_kv_cache_dtype",
            "field": "kv_cache_dtype",
            "from_value": "auto",
            "to_value": "fp8",
            "reason": "KV pressure",
            "confidence": 0.9,
            "risk_level": "high",
            "requires_restart": True,
        }
    )
    actions = _write_actions(tmp_path / "actions.json", records)
    out = tmp_path / "apply_out"
    apply_actions(plan, actions, out, canary_steps=2)

    final = yaml.safe_load(plan.read_text(encoding="utf-8"))
    assert final["replicas"] == 4
    assert final["kv_cache_dtype"] == "fp8"


def test_canary_dry_run_prints_stages_and_writes_nothing(tmp_path, capsys):
    plan = _write_plan(tmp_path / "deployment_plan.yaml", replicas=1)
    actions = _write_actions(tmp_path / "actions.json", _scale_actions(frm=1, to=4))
    out = tmp_path / "apply_out"
    apply_actions(plan, actions, out, dry_run=True, canary_steps=2)

    output = capsys.readouterr().out
    assert "stage 1/2" in output and "stage 2/2" in output
    assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 1
    assert not out.exists()


def test_canary_requires_at_least_one_replica_action(tmp_path):
    """Non-replica actions have no intermediate state to stage: canary mode
    without any scale_replicas action is a user error, not a silent no-op."""
    plan = _write_plan(tmp_path / "deployment_plan.yaml")
    actions = _write_actions(
        tmp_path / "actions.json",
        [
            {
                "action": "adjust_max_num_seqs",
                "field": "max_num_seqs",
                "from_value": 64,
                "to_value": 48,
                "reason": "KV pressure",
                "confidence": 0.7,
                "risk_level": "low",
                "requires_restart": False,
            }
        ],
    )
    out = tmp_path / "apply_out"
    with pytest.raises(ApplyError, match="requires at least one scale_replicas"):
        apply_actions(plan, actions, out, canary_steps=2)
    assert yaml.safe_load(plan.read_text(encoding="utf-8"))["max_num_seqs"] == 64
    assert not out.exists()


def test_canary_rejects_invalid_step_count(tmp_path):
    plan = _write_plan(tmp_path / "deployment_plan.yaml")
    actions = _write_actions(tmp_path / "actions.json", _scale_actions())
    with pytest.raises(ApplyError, match="canary_steps must be >= 1"):
        apply_actions(plan, actions, tmp_path / "out", canary_steps=0)


def test_rollback_after_canary_restores_original(tmp_path):
    """Rollback semantics are unchanged under canary: the pre-apply backup is
    authoritative regardless of how many stages completed."""
    plan = _write_plan(tmp_path / "deployment_plan.yaml", replicas=1)
    actions = _write_actions(tmp_path / "actions.json", _scale_actions(frm=1, to=4))
    out = tmp_path / "apply_out"
    apply_actions(plan, actions, out, canary_steps=3)
    assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 4

    rollback(out)
    assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 1


class TestApplyInputValidation:
    """Malformed actions files and action records fail with a clear ApplyError."""

    def _plan(self, tmp_path):
        return _write_plan(tmp_path / "deployment_plan.yaml")

    def test_actions_file_not_found(self, tmp_path):
        with pytest.raises(ApplyError, match="actions file not found"):
            apply_actions(
                self._plan(tmp_path), tmp_path / "missing.json", tmp_path / "out"
            )

    def test_actions_file_invalid_json(self, tmp_path):
        actions = tmp_path / "actions.json"
        actions.write_text("{not json", encoding="utf-8")
        with pytest.raises(ApplyError, match="not valid JSON"):
            apply_actions(self._plan(tmp_path), actions, tmp_path / "out")

    def test_actions_file_not_a_list(self, tmp_path):
        actions = _write_actions(tmp_path / "actions.json", {"action": "scale_replicas"})
        with pytest.raises(ApplyError, match="must contain a JSON array"):
            apply_actions(self._plan(tmp_path), actions, tmp_path / "out")

    def test_actions_file_invalid_record(self, tmp_path):
        actions = _write_actions(tmp_path / "actions.json", [{"action": 123}])
        with pytest.raises(ApplyError, match="invalid action record"):
            apply_actions(self._plan(tmp_path), actions, tmp_path / "out")

    def test_actions_file_empty(self, tmp_path):
        actions = _write_actions(tmp_path / "actions.json", [])
        with pytest.raises(ApplyError, match="no actions"):
            apply_actions(self._plan(tmp_path), actions, tmp_path / "out")

    def test_action_field_mismatch_rejected(self, tmp_path):
        record = _scale_actions(frm=1, to=2)[0]
        record["field"] = "max_num_seqs"
        actions = _write_actions(tmp_path / "actions.json", [record])
        with pytest.raises(ApplyError, match="mutates field"):
            apply_actions(self._plan(tmp_path), actions, tmp_path / "out")

    def test_action_empty_to_value_rejected(self, tmp_path):
        record = _scale_actions(frm=1, to=2)[0]
        record["to_value"] = ""
        actions = _write_actions(tmp_path / "actions.json", [record])
        with pytest.raises(ApplyError, match="no target value"):
            apply_actions(self._plan(tmp_path), actions, tmp_path / "out")


class TestRollbackFailureModes:
    def test_rollback_corrupt_log_rejected(self, tmp_path):
        (tmp_path / "apply_log.json").write_text("{broken", encoding="utf-8")
        with pytest.raises(ApplyError, match="not valid JSON"):
            rollback(tmp_path)

    def test_rollback_missing_backup_rejected(self, tmp_path):
        """A valid log whose backup file vanished cannot restore anything:
        refuse instead of overwriting the plan with nothing."""
        plan = tmp_path / "deployment_plan.yaml"
        plan.write_text("replicas: 1", encoding="utf-8")
        (tmp_path / "apply_log.json").write_text(
            json.dumps(
                {
                    "rolled_back": False,
                    "plan_path": str(plan),
                    "backup_file": "plan_before_apply.yaml",
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ApplyError, match="backup file missing"):
            rollback(tmp_path)
