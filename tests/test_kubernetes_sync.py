"""Synchronize only confirmed Kubernetes outcomes to the local plan."""

import json

import pytest
import yaml
from click.testing import CliRunner

from autopilot.cli import main
from autopilot.integrations import kubernetes
from autopilot.integrations.kubernetes_sync import sync_plan
from autopilot.reconciler import executor
from tests.test_kubernetes_apply import FakeDeployment
from tests.test_kubernetes_preview import _artifacts


@pytest.fixture
def cluster(monkeypatch):
    fake = FakeDeployment()
    monkeypatch.setattr(kubernetes, "read_deployment", fake.read)
    monkeypatch.setattr(kubernetes, "_run_patch", fake.patch)
    monkeypatch.setattr(
        kubernetes, "_require_exclusive_scaling",
        lambda name, namespace, *, context, binary: None,
    )
    return fake


def apply(tmp_path, plan, actions):
    return kubernetes.apply_scale(
        plan, actions, name="model", namespace="inference", journal_path=tmp_path / "op.json",
    )


def test_sync_requires_ready_and_preserves_plan_metadata(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    doc = yaml.safe_load(plan.read_text())
    doc["startup_delay_seconds"] = 47
    plan.write_text(yaml.safe_dump(doc))
    import hashlib

    action_data = json.loads(actions.read_text())
    action_data[0]["plan_revision"] = hashlib.sha256(plan.read_bytes()).hexdigest()
    actions.write_text(json.dumps(action_data))
    apply(tmp_path, plan, actions)
    journal = tmp_path / "op.json"
    before = plan.read_bytes()
    with pytest.raises(kubernetes.KubernetesError, match="requires a ready"):
        sync_plan(journal, plan)
    assert plan.read_bytes() == before
    cluster.ready()
    apply(tmp_path, plan, actions)
    result = sync_plan(journal, plan)
    assert result["status"] == "synced"
    data = yaml.safe_load(plan.read_text())
    assert data["replicas"] == 3
    assert data["slo_snapshot"] == doc["slo_snapshot"]
    assert data["startup_delay_seconds"] == 47
    assert sync_plan(journal, plan)["status"] == "unchanged"


def test_sync_after_rollback_returns_original_replica_count(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    apply(tmp_path, plan, actions)
    cluster.ready()
    apply(tmp_path, plan, actions)
    journal = tmp_path / "op.json"
    sync_plan(journal, plan)
    kubernetes.rollback_scale(journal)
    cluster.ready()
    kubernetes.rollback_scale(journal)
    result = sync_plan(journal, plan)
    assert result["replicas"] == 2
    assert yaml.safe_load(plan.read_text())["replicas"] == 2
    assert len(json.loads(journal.read_text())["plan_syncs"]) == 2


def test_sync_refuses_plan_edit_or_external_replica_change(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    apply(tmp_path, plan, actions)
    cluster.ready()
    apply(tmp_path, plan, actions)
    journal = tmp_path / "op.json"
    original = plan.read_bytes()
    plan.write_bytes(original + b"\n")
    with pytest.raises(kubernetes.KubernetesError, match="plan changed"):
        sync_plan(journal, plan)
    assert plan.read_bytes() == original + b"\n"
    plan.write_bytes(original)
    cluster.doc["spec"]["replicas"] = 4
    cluster.doc["metadata"]["generation"] += 1
    with pytest.raises(kubernetes.KubernetesError, match="no longer matches"):
        sync_plan(journal, plan)
    assert plan.read_bytes() == original


def test_sync_recovers_when_journal_write_fails_after_plan_write(tmp_path, cluster, monkeypatch):
    plan, actions = _artifacts(tmp_path)
    apply(tmp_path, plan, actions)
    cluster.ready()
    apply(tmp_path, plan, actions)
    journal = tmp_path / "op.json"
    original = kubernetes._save_journal
    calls = 0

    def save(path, value):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated interruption")
        original(path, value)

    monkeypatch.setattr(kubernetes, "_save_journal", save)
    with pytest.raises(kubernetes.KubernetesError, match="simulated interruption"):
        sync_plan(journal, plan)
    assert yaml.safe_load(plan.read_text())["replicas"] == 3
    assert "pending_plan_sync" in json.loads(journal.read_text())
    monkeypatch.setattr(kubernetes, "_save_journal", original)
    assert sync_plan(journal, plan)["status"] == "synced"
    assert "pending_plan_sync" not in json.loads(journal.read_text())


@pytest.mark.parametrize("write_plan", [True, False])
def test_rollback_can_supersede_interrupted_sync(tmp_path, cluster, monkeypatch, write_plan):
    plan, actions = _artifacts(tmp_path)
    apply(tmp_path, plan, actions)
    cluster.ready()
    apply(tmp_path, plan, actions)
    journal = tmp_path / "op.json"
    if write_plan:
        original_save = kubernetes._save_journal
        count = 0

        def fail_second(path, value):
            nonlocal count
            count += 1
            if count == 2:
                raise OSError("interrupted")
            original_save(path, value)

        monkeypatch.setattr(kubernetes, "_save_journal", fail_second)
    else:
        def fail_plan(*args):
            raise OSError("interrupted")

        monkeypatch.setattr("autopilot.integrations.kubernetes_sync._atomic_write", fail_plan)
    with pytest.raises(kubernetes.KubernetesError, match="interrupted"):
        sync_plan(journal, plan)
    monkeypatch.setattr(kubernetes, "_save_journal", executor._save_log)
    monkeypatch.setattr("autopilot.integrations.kubernetes_sync._atomic_write", executor._atomic_write)
    kubernetes.rollback_scale(journal)
    cluster.ready()
    kubernetes.rollback_scale(journal)
    sync_plan(journal, plan)
    assert yaml.safe_load(plan.read_text())["replicas"] == 2
    assert "pending_plan_sync" not in json.loads(journal.read_text())


def test_cli_sync_outputs_plan_revision(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    apply(tmp_path, plan, actions)
    cluster.ready()
    apply(tmp_path, plan, actions)
    result = CliRunner().invoke(main, [
        "kubernetes-sync-plan", "--plan", str(plan), "--journal", str(tmp_path / "op.json"),
    ])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["replicas"] == 3


def test_sync_after_rollback_refuses_newer_plan_edits(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    apply(tmp_path, plan, actions)
    cluster.ready()
    apply(tmp_path, plan, actions)
    journal = tmp_path / "op.json"
    sync_plan(journal, plan)
    kubernetes.rollback_scale(journal)
    cluster.ready()
    kubernetes.rollback_scale(journal)
    changed = plan.read_bytes() + b"\n# edited externally\n"
    plan.write_bytes(changed)
    with pytest.raises(kubernetes.KubernetesError, match="plan changed"):
        sync_plan(journal, plan)
    assert plan.read_bytes() == changed


def test_sync_rechecks_current_readiness_after_recorded_ready(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    apply(tmp_path, plan, actions)
    cluster.ready()
    apply(tmp_path, plan, actions)
    before = plan.read_bytes()
    cluster.doc["status"]["readyReplicas"] = 1
    with pytest.raises(kubernetes.KubernetesError, match="has not reached"):
        sync_plan(tmp_path / "op.json", plan)
    assert plan.read_bytes() == before
