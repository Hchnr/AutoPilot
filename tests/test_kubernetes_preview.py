import json
from hashlib import sha256
from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from autopilot.cli import main
from autopilot.integrations.kubernetes import (
    KubernetesError,
    preview_scale,
    read_deployment,
)


def _artifacts(tmp_path):
    plan = {
        "gpu_pool": "h100", "gpu_type": "H100-80GB", "backend": "vllm",
        "replicas": 2, "tensor_parallel": 2, "pipeline_parallel": 1,
        "precision": "bf16", "kv_cache_dtype": "auto", "max_num_seqs": 32,
        "max_num_batched_tokens": 8192, "enable_prefix_cache": True,
        "enable_chunked_prefill": True, "gpu_pool_capacity": 8,
        "slo_snapshot": {"objective": {}, "constraints": {"maximum_gpu_count": 8}},
    }
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(plan))
    actions = tmp_path / "actions.json"
    actions.write_text(json.dumps([{
        "action": "scale_replicas", "field": "replicas", "from_value": 2,
        "to_value": 3, "reason": "load", "confidence": 0.9,
        "plan_revision": sha256(path.read_bytes()).hexdigest(),
    }]))
    return path, actions


def _deployment():
    return {
        "metadata": {"name": "model", "namespace": "inference", "uid": "u1",
                     "resourceVersion": "123", "generation": 4},
        "spec": {"replicas": 2},
        "status": {"readyReplicas": 1, "availableReplicas": 1,
                   "updatedReplicas": 2, "observedGeneration": 3},
    }


def test_preview_reports_real_state_without_writing(tmp_path):
    plan, actions = _artifacts(tmp_path)
    result = preview_scale(plan, actions, _deployment(), name="model", namespace="inference")
    assert result["desired_replicas"] == 2
    assert result["ready_replicas"] == 1
    assert result["generation"] == 4
    assert result["observed_generation"] == 3
    assert result["target_replicas"] == 3


def test_preview_rejects_plan_change_and_resource_conflicts(tmp_path):
    plan, actions = _artifacts(tmp_path)
    deployment = _deployment()
    deployment["spec"]["replicas"] = 1
    with pytest.raises(KubernetesError, match="reconcile again"):
        preview_scale(plan, actions, deployment, name="model", namespace="inference")
    plan.write_text(plan.read_text() + "\n")
    with pytest.raises(KubernetesError, match="exact plan revision"):
        preview_scale(plan, actions, _deployment(), name="model", namespace="inference")


def test_preview_rejects_above_gpu_budget(tmp_path):
    plan, actions = _artifacts(tmp_path)
    data = json.loads(actions.read_text())
    data[0]["to_value"] = 5
    actions.write_text(json.dumps(data))
    with pytest.raises(KubernetesError, match="GPU budget"):
        preview_scale(plan, actions, _deployment(), name="model", namespace="inference")


def test_cli_reads_deployment_without_shell_and_reports_error(tmp_path):
    plan, actions = _artifacts(tmp_path)
    def response(args, **kwargs):
        from subprocess import CompletedProcess

        if args[3] == "api-resources":
            return CompletedProcess(args, 0, stdout="", stderr="")
        if "horizontalpodautoscalers" in args:
            return CompletedProcess(args, 0, stdout=json.dumps({"items": []}), stderr="")
        return CompletedProcess(args, 0, stdout=json.dumps(_deployment()), stderr="")

    with patch("autopilot.integrations.kubernetes.subprocess.run", side_effect=response) as run:
        result = CliRunner().invoke(main, [
            "kubernetes-preview", "--plan", str(plan), "--actions", str(actions),
            "--deployment", "model", "--namespace", "inference", "--context", "dev",
        ])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["target_replicas"] == 3
    assert data["scaling_controllers"] == {"keda_api_available": False, "conflicts": []}
    args = run.call_args_list[0].args[0]
    assert args == ["kubectl", "--context", "dev", "get", "deployment", "model",
                    "--namespace", "inference", "-o", "json"]
    assert run.call_args.kwargs.get("shell") is None


def test_read_rejects_invalid_response():
    with patch("autopilot.integrations.kubernetes.subprocess.run") as run:
        run.return_value.stdout = "not json"
        with pytest.raises(KubernetesError, match="invalid JSON"):
            read_deployment("model", "inference")
