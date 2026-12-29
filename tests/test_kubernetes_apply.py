"""Fault-injection tests for the Deployment replica actuator."""

import copy
import hashlib
import json

import pytest
import yaml
from click.testing import CliRunner

from autopilot.cli import main
from autopilot.integrations import kubernetes
from tests.test_kubernetes_preview import _artifacts, _deployment


class FakeDeployment:
    def __init__(self):
        self.doc = _deployment()
        self.calls = []
        self.fail_after_write = False
        self.concurrent_change = False

    def read(self, name, namespace, *, context=None, binary="kubectl"):
        assert (name, namespace) == ("model", "inference")
        return copy.deepcopy(self.doc)

    def patch(self, name, namespace, context, binary, patch):
        self.calls.append(patch)
        if self.concurrent_change:
            self.doc["metadata"]["resourceVersion"] = "changed"
        metadata = self.doc["metadata"]
        spec = self.doc["spec"]
        marker_key = "autopilot.io/operation-id"
        for op in patch:
            if op["op"] != "test":
                continue
            actual = {
                "/metadata/uid": metadata["uid"],
                "/metadata/resourceVersion": metadata["resourceVersion"],
                "/metadata/generation": metadata["generation"],
                "/spec/replicas": spec["replicas"],
                "/metadata/annotations/autopilot.io~1operation-id": metadata.get("annotations", {}).get(marker_key),
            }[op["path"]]
            if actual != op["value"]:
                raise kubernetes.KubernetesError("CAS failed")
        new_replicas = next(op["value"] for op in patch if op["op"] == "replace")
        if new_replicas != spec["replicas"]:
            metadata["generation"] += 1
        spec["replicas"] = new_replicas
        metadata["resourceVersion"] = str(int(metadata["resourceVersion"]) + 1)
        annotation = patch[-1]
        if annotation["path"] == "/metadata/annotations":
            metadata["annotations"] = annotation["value"]
        else:
            metadata["annotations"][marker_key] = annotation["value"]
        if self.fail_after_write:
            self.fail_after_write = False
            raise kubernetes.KubernetesError("connection interrupted after write")

    def ready(self):
        count = self.doc["spec"]["replicas"]
        generation = self.doc["metadata"]["generation"]
        self.doc["status"] = {
            "observedGeneration": generation, "readyReplicas": count,
            "availableReplicas": count, "updatedReplicas": count,
        }


@pytest.fixture
def cluster(monkeypatch):
    fake = FakeDeployment()
    monkeypatch.setattr(kubernetes, "read_deployment", fake.read)
    monkeypatch.setattr(
        kubernetes, "_require_exclusive_scaling",
        lambda name, namespace, *, context, binary: None,
    )
    monkeypatch.setattr(kubernetes, "_run_patch", fake.patch)
    return fake


def invoke_apply(tmp_path, plan, actions):
    return kubernetes.apply_scale(
        plan, actions, name="model", namespace="inference",
        journal_path=tmp_path / "op.json",
    )


def test_apply_is_journaled_before_patch_and_waits_for_real_readiness(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    result = invoke_apply(tmp_path, plan, actions)
    assert result["status"] == "submitted"
    assert result["observed"]["ready_replicas"] == 1
    assert len(cluster.calls) == 1
    patch = cluster.calls[0]
    assert patch[:3] == [
        {"op": "test", "path": "/metadata/uid", "value": "u1"},
        {"op": "test", "path": "/metadata/resourceVersion", "value": "123"},
        {"op": "test", "path": "/spec/replicas", "value": 2},
    ]
    assert json.loads((tmp_path / "op.json").read_text())["operation_id"] == result["operation_id"]
    cluster.ready()
    result = invoke_apply(tmp_path, plan, actions)
    assert result["status"] == "ready"
    assert result["observed"]["ready_replicas"] == 3
    assert len(cluster.calls) == 1


def test_timeout_after_successful_patch_recovers_without_reapplying(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    cluster.fail_after_write = True
    with pytest.raises(kubernetes.KubernetesError, match="interrupted"):
        invoke_apply(tmp_path, plan, actions)
    assert json.loads((tmp_path / "op.json").read_text())["status"] == "prepared"
    assert cluster.doc["spec"]["replicas"] == 3
    cluster.ready()
    assert invoke_apply(tmp_path, plan, actions)["status"] == "ready"
    assert len(cluster.calls) == 1


def test_compare_and_swap_refuses_external_change(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    cluster.concurrent_change = True
    with pytest.raises(kubernetes.KubernetesError, match="CAS failed"):
        invoke_apply(tmp_path, plan, actions)
    assert cluster.doc["spec"]["replicas"] == 2
    with pytest.raises(kubernetes.KubernetesError, match="changed before apply"):
        invoke_apply(tmp_path, plan, actions)
    assert len(cluster.calls) == 1


def test_retry_rejects_different_action_and_replaced_deployment(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    invoke_apply(tmp_path, plan, actions)
    action_text = actions.read_text()
    actions.write_text(action_text + " ")
    with pytest.raises(kubernetes.KubernetesError, match="journal does not match"):
        invoke_apply(tmp_path, plan, actions)
    actions.write_text(action_text)
    cluster.doc["metadata"]["uid"] = "replacement"
    with pytest.raises(kubernetes.KubernetesError, match="identity changed"):
        invoke_apply(tmp_path, plan, actions)
    assert len(cluster.calls) == 1


def test_rollback_recovers_after_ambiguous_write(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    invoke_apply(tmp_path, plan, actions)
    cluster.fail_after_write = True
    journal = tmp_path / "op.json"
    with pytest.raises(kubernetes.KubernetesError, match="interrupted"):
        kubernetes.rollback_scale(journal)
    assert json.loads(journal.read_text())["status"] == "rolling_back"
    assert cluster.doc["spec"]["replicas"] == 2
    cluster.ready()
    result = kubernetes.rollback_scale(journal)
    assert result["status"] == "rolled_back"
    assert kubernetes.rollback_scale(journal)["status"] == "rolled_back"
    assert len(cluster.calls) == 2


def test_rollback_does_not_overwrite_external_scale(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    invoke_apply(tmp_path, plan, actions)
    cluster.doc["spec"]["replicas"] = 4
    cluster.doc["metadata"]["generation"] += 1
    with pytest.raises(kubernetes.KubernetesError, match="refusing to restore"):
        kubernetes.rollback_scale(tmp_path / "op.json")
    assert cluster.doc["spec"]["replicas"] == 4
    assert len(cluster.calls) == 1


def test_cli_exposes_apply_and_rollback(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    journal = tmp_path / "op.json"
    runner = CliRunner()
    result = runner.invoke(main, [
        "kubernetes-apply", "--plan", str(plan), "--actions", str(actions),
        "--deployment", "model", "--namespace", "inference", "--journal", str(journal),
    ])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["status"] == "submitted"
    result = runner.invoke(main, ["kubernetes-rollback", "--journal", str(journal)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["status"] == "rolling_back"
    cluster.ready()
    result = runner.invoke(main, ["kubernetes-rollback", "--journal", str(journal)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["status"] == "rolled_back"


def test_journal_is_written_before_first_patch(tmp_path, cluster, monkeypatch):
    plan, actions = _artifacts(tmp_path)
    original_patch = cluster.patch

    def inspect_journal(*args):
        journal = json.loads((tmp_path / "op.json").read_text())
        assert journal["status"] == "prepared"
        assert journal["uid"] == "u1"
        return original_patch(*args)

    monkeypatch.setattr(kubernetes, "_run_patch", inspect_journal)
    assert invoke_apply(tmp_path, plan, actions)["status"] == "submitted"


def test_rollout_deadline_is_recorded_and_can_be_rolled_back(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    invoke_apply(tmp_path, plan, actions)
    cluster.doc["status"]["conditions"] = [{
        "type": "Progressing", "status": "False", "reason": "ProgressDeadlineExceeded",
    }]
    assert invoke_apply(tmp_path, plan, actions)["status"] == "failed"
    assert json.loads((tmp_path / "op.json").read_text())["events"][-1]["reason"] == "ProgressDeadlineExceeded"
    assert kubernetes.rollback_scale(tmp_path / "op.json")["status"] == "rolling_back"
    assert cluster.doc["spec"]["replicas"] == 2


def test_rejects_deployment_without_explicit_replica_precondition(tmp_path, cluster):
    plan, actions = _artifacts(tmp_path)
    del cluster.doc["spec"]["replicas"]
    plan_data = yaml.safe_load(plan.read_text())
    plan_data["replicas"] = 1
    plan.write_text(yaml.safe_dump(plan_data))
    records = json.loads(actions.read_text())
    records[0]["from_value"] = 1
    records[0]["plan_revision"] = hashlib.sha256(plan.read_bytes()).hexdigest()
    actions.write_text(json.dumps(records))
    with pytest.raises(kubernetes.KubernetesError, match="explicitly declare"):
        invoke_apply(tmp_path, plan, actions)
    assert not cluster.calls


@pytest.mark.parametrize("artifact", ["plan", "actions"])
def test_journal_must_not_overwrite_an_input(tmp_path, cluster, artifact):
    plan, actions = _artifacts(tmp_path)
    journal = plan if artifact == "plan" else actions
    before = journal.read_bytes()
    with pytest.raises(kubernetes.KubernetesError, match="must not overwrite"):
        kubernetes.apply_scale(
            plan, actions, name="model", namespace="inference", journal_path=journal,
        )
    assert journal.read_bytes() == before
    assert not cluster.calls


def test_patch_invokes_kubectl_without_shell(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(kubernetes.subprocess, "run", run)
    patch = [{"op": "test", "path": "/metadata/uid", "value": "u1"}]
    kubernetes._run_patch("model", "inference", "dev", "kubectl", patch)
    args, kwargs = calls[0]
    assert args[:6] == ["kubectl", "--context", "dev", "patch", "deployment", "model"]
    assert json.loads(args[args.index("--patch") + 1]) == patch
    assert kwargs["check"] is True and kwargs.get("shell") is None
