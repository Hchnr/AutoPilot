"""Read-only controller detection and ownership conflict tests."""

import json
import subprocess

import pytest
from click.testing import CliRunner

from autopilot.cli import main
from autopilot.integrations import kubernetes
from tests.test_kubernetes_apply import FakeDeployment
from tests.test_kubernetes_preview import _artifacts


class ControllerAPI:
    def __init__(self):
        self.installed = False
        self.hpas = []
        self.scaled = []
        self.calls = []
        self.failure = None

    def run(self, args, **kwargs):
        self.calls.append(args)
        assert kwargs["check"] is True
        assert kwargs.get("shell") is None
        command = args[1:]
        if command[:1] == ["--context"]:
            command = command[2:]
        if self.failure == command[0]:
            raise subprocess.CalledProcessError(1, args, stderr="RBAC denied")
        if command[0] == "api-resources":
            value = "scaledobjects.keda.sh\n" if self.installed else ""
        elif command[1] == "horizontalpodautoscalers":
            value = json.dumps({"items": self.hpas})
        elif command[1] == "scaledobjects.keda.sh":
            value = json.dumps({"items": self.scaled})
        else:
            raise AssertionError(command)
        return subprocess.CompletedProcess(args, 0, stdout=value, stderr="")


def item(name, target, kind="Deployment"):
    return {"metadata": {"name": name}, "spec": {"scaleTargetRef": {"name": target, "kind": kind}}}


def test_inspect_without_keda_crd_does_not_list_scaledobjects(monkeypatch):
    api = ControllerAPI()
    monkeypatch.setattr(kubernetes.subprocess, "run", api.run)
    result = kubernetes.inspect_scaling_controllers("model", "inference", context="dev")
    assert result == {"keda_api_available": False, "conflicts": []}
    assert not any("scaledobjects.keda.sh" in args for args in api.calls)
    assert all(args[:3] == ["kubectl", "--context", "dev"] for args in api.calls)


def test_identifies_only_matching_target_controllers(monkeypatch):
    api = ControllerAPI()
    api.installed = True
    api.hpas = [item("other", "different"), item("hpa", "model")]
    api.scaled = [
        item("keda", "model"), item("other-kind", "model", "StatefulSet"),
        {"metadata": {"name": "implicit-kind"}, "spec": {"scaleTargetRef": {"name": "model"}}},
    ]
    monkeypatch.setattr(kubernetes.subprocess, "run", api.run)
    result = kubernetes.inspect_scaling_controllers("model", "inference")
    assert result == {
        "keda_api_available": True,
        "conflicts": [
            {"kind": "HorizontalPodAutoscaler", "name": "hpa"},
            {"kind": "ScaledObject", "name": "keda"},
            {"kind": "ScaledObject", "name": "implicit-kind"},
        ],
    }


@pytest.mark.parametrize("failure", ["get", "api-resources"])
def test_inspection_api_failures_are_not_treated_as_no_controller(monkeypatch, failure):
    api = ControllerAPI()
    api.failure = failure
    monkeypatch.setattr(kubernetes.subprocess, "run", api.run)
    with pytest.raises(kubernetes.KubernetesError, match="check API access"):
        kubernetes.inspect_scaling_controllers("model", "inference")


def test_preview_reports_competitor_without_modifying_cluster(tmp_path, monkeypatch):
    plan, actions = _artifacts(tmp_path)
    api = ControllerAPI()
    api.installed = True
    api.scaled = [item("keda", "model")]
    fake = FakeDeployment()
    monkeypatch.setattr(kubernetes, "read_deployment", fake.read)
    monkeypatch.setattr(kubernetes.subprocess, "run", api.run)
    result = CliRunner().invoke(main, [
        "kubernetes-preview", "--plan", str(plan), "--actions", str(actions),
        "--deployment", "model", "--namespace", "inference",
    ])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["scaling_controllers"]["conflicts"] == [
        {"kind": "ScaledObject", "name": "keda"}
    ]


def test_new_controller_blocks_rollback_until_removed(tmp_path, monkeypatch):
    plan, actions = _artifacts(tmp_path)
    api = ControllerAPI()
    fake = FakeDeployment()
    monkeypatch.setattr(kubernetes, "read_deployment", fake.read)
    monkeypatch.setattr(kubernetes, "_run_patch", fake.patch)
    monkeypatch.setattr(kubernetes.subprocess, "run", api.run)
    journal = tmp_path / "op.json"
    kubernetes.apply_scale(plan, actions, name="model", namespace="inference", journal_path=journal)
    assert fake.doc["spec"]["replicas"] == 3
    api.installed = True
    api.scaled = [item("keda", "model")]
    with pytest.raises(kubernetes.KubernetesError, match="competing scaling controllers"):
        kubernetes.rollback_scale(journal)
    assert fake.doc["spec"]["replicas"] == 3
    assert len(fake.calls) == 1
    api.scaled.clear()
    kubernetes.rollback_scale(journal)
    assert fake.doc["spec"]["replicas"] == 2
    assert len(fake.calls) == 2
