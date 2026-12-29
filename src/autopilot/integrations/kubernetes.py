"""Read Kubernetes Deployment state and compare it with a proposed plan action."""

from __future__ import annotations

import json
import subprocess
from hashlib import sha256
from pathlib import Path
from typing import Any

from autopilot.loader import load_deployment_plan_document
from autopilot.models.slo import SloConfig
from autopilot.reconciler.executor import ApplyError, _load_actions, _prepare_stages


class KubernetesError(Exception):
    """A Deployment could not be read or does not match the requested action."""


def read_deployment(
    name: str, namespace: str, *, context: str | None = None, binary: str = "kubectl"
) -> dict[str, Any]:
    args = [binary]
    if context:
        args.extend(["--context", context])
    args.extend(["get", "deployment", name, "--namespace", namespace, "-o", "json"])
    try:
        result = subprocess.run(args, check=True, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        raise KubernetesError(f"could not read Deployment {namespace}/{name}: {detail}") from exc
    try:
        doc = json.loads(result.stdout)
    except ValueError as exc:
        raise KubernetesError("kubectl returned invalid JSON") from exc
    if not isinstance(doc, dict):
        raise KubernetesError("kubectl returned a non-object Deployment")
    return doc


def preview_scale(
    plan_path: str | Path, actions_path: str | Path, deployment: dict, *,
    name: str, namespace: str,
) -> dict[str, Any]:
    """Validate the action against the exact plan and observed Deployment."""
    try:
        plan, document, before = load_deployment_plan_document(plan_path)
        actions, revision = _load_actions(Path(actions_path))
        if revision is None or revision != sha256(before).hexdigest():
            raise KubernetesError("actions must reference the current exact plan revision")
        _prepare_stages(Path(plan_path), plan, document, actions, 1)
    except (OSError, ValueError, ApplyError) as exc:
        raise KubernetesError(str(exc)) from exc
    if len(actions) != 1 or actions[0].action != "scale_replicas":
        raise KubernetesError("exactly one scale_replicas action is required")
    metadata = deployment.get("metadata")
    spec = deployment.get("spec")
    status = deployment.get("status", {})
    if not isinstance(metadata, dict) or not isinstance(spec, dict) or not isinstance(status, dict):
        raise KubernetesError("Deployment metadata, spec, and status must be objects")
    if metadata.get("name") != name or metadata.get("namespace") != namespace:
        raise KubernetesError("Deployment identity does not match the requested target")
    uid, version, generation = (metadata.get(key) for key in ("uid", "resourceVersion", "generation"))
    if not isinstance(uid, str) or not uid or not isinstance(version, str) or not version:
        raise KubernetesError("Deployment UID and resourceVersion are required")
    if not isinstance(generation, int) or isinstance(generation, bool) or generation < 1:
        raise KubernetesError("Deployment generation must be a positive integer")
    desired = spec.get("replicas", 1)
    if not isinstance(desired, int) or isinstance(desired, bool) or desired < 0:
        raise KubernetesError("Deployment spec.replicas must be a non-negative integer")
    if desired != plan.replicas:
        raise KubernetesError(
            f"Deployment has {desired} desired replicas but the plan has {plan.replicas}; reconcile again"
        )
    action = actions[0]
    target = action.to_value
    if not isinstance(target, int) or isinstance(target, bool) or target < 0:
        raise KubernetesError("scale target must be a non-negative integer")
    gpu_count = target * plan.tensor_parallel * plan.pipeline_parallel
    snapshot = document.get("slo_snapshot")
    try:
        budget = (
            SloConfig.model_validate(snapshot).constraints.maximum_gpu_count
            if snapshot is not None
            else None
        )
    except ValueError as exc:
        raise KubernetesError(f"invalid SLO snapshot: {exc}") from exc
    if budget is not None and gpu_count > budget:
        raise KubernetesError("scale target exceeds the plan's GPU budget")
    if plan.gpu_pool_capacity is not None and gpu_count > plan.gpu_pool_capacity:
        raise KubernetesError("scale target exceeds the plan's GPU pool capacity")
    return {
        "namespace": namespace,
        "deployment": name,
        "uid": uid,
        "resource_version": version,
        "generation": generation,
        "observed_generation": status.get("observedGeneration"),
        "desired_replicas": desired,
        "ready_replicas": status.get("readyReplicas"),
        "available_replicas": status.get("availableReplicas"),
        "updated_replicas": status.get("updatedReplicas"),
        "target_replicas": target,
        "plan_revision": revision,
        "reason": action.reason,
    }
