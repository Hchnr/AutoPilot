"""Read Kubernetes Deployment state and compare it with a proposed plan action."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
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


# An annotation identifies the operation if kubectl times out after the API
# server has applied the patch but before the client receives the response.
_OPERATION_ANNOTATION = "autopilot.io/operation-id"
_OPERATION_PATH = "/metadata/annotations/autopilot.io~1operation-id"



def _kubectl_output(args: list[str], *, context: str | None, binary: str) -> str:
    command = [binary]
    if context:
        command.extend(["--context", context])
    command.extend(args)
    try:
        result = subprocess.run(
            command, check=True, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        raise KubernetesError(
            f"could not inspect scaling controllers ({args[0]}); "
            "check API access and permissions"
        ) from exc
    return result.stdout


def _list_controllers(
    resource: str, namespace: str, *, context: str | None, binary: str,
) -> list[dict]:
    output = _kubectl_output(
        ["get", resource, "--namespace", namespace, "-o", "json"],
        context=context, binary=binary,
    )
    try:
        doc = json.loads(output)
    except ValueError as exc:
        raise KubernetesError(f"invalid {resource} list response") from exc
    items = doc.get("items") if isinstance(doc, dict) else None
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise KubernetesError(f"invalid {resource} list response")
    return items


def inspect_scaling_controllers(
    name: str, namespace: str, *, context: str | None = None, binary: str = "kubectl",
) -> dict:
    """List HPA and KEDA objects targeting a Deployment, without modifying it."""
    # HPA owns the 1-to-N path. KEDA also writes 0-to-1 before an HPA exists.
    hpas = _list_controllers("horizontalpodautoscalers", namespace, context=context, binary=binary)
    discovered = _kubectl_output(
        ["api-resources", "--api-group=keda.sh", "-o", "name", "--cached=false"],
        context=context, binary=binary,
    ).splitlines()
    keda_available = "scaledobjects.keda.sh" in {line.strip() for line in discovered}
    scaled_objects = (
        _list_controllers("scaledobjects.keda.sh", namespace, context=context, binary=binary)
        if keda_available else []
    )
    conflicts = []
    for kind, items in (("HorizontalPodAutoscaler", hpas), ("ScaledObject", scaled_objects)):
        for item in items:
            spec = item.get("spec")
            metadata = item.get("metadata")
            if not isinstance(spec, dict) or not isinstance(metadata, dict):
                raise KubernetesError(f"invalid {kind} object in controller list")
            reference = spec.get("scaleTargetRef")
            if not isinstance(reference, dict):
                raise KubernetesError(f"invalid scaleTargetRef in {kind} controller list")
            target_kind = reference.get("kind", "Deployment" if kind == "ScaledObject" else None)
            if target_kind == "Deployment" and reference.get("name") == name:
                controller_name = metadata.get("name")
                if not isinstance(controller_name, str) or not controller_name:
                    raise KubernetesError(f"{kind} targeting Deployment lacks a name")
                conflicts.append({"kind": kind, "name": controller_name})
    return {"keda_api_available": keda_available, "conflicts": conflicts}


def _require_exclusive_scaling(
    name: str, namespace: str, *, context: str | None, binary: str,
) -> None:
    ownership = inspect_scaling_controllers(name, namespace, context=context, binary=binary)
    if ownership["conflicts"]:
        labels = ", ".join(
            f"{item['kind']}/{item['name']}" for item in ownership["conflicts"]
        )
        raise KubernetesError(
            f"Deployment has competing scaling controllers: {labels}; "
            "remove or coordinate them before writing"
        )

def _run_patch(
    name: str, namespace: str, context: str | None, binary: str, patch: list[dict]
) -> None:
    args = [binary]
    if context:
        args.extend(["--context", context])
    args.extend([
        "patch", "deployment", name, "--namespace", namespace,
        "--type=json", "--patch", json.dumps(patch, separators=(",", ":")),
        "-o", "json",
    ])
    try:
        subprocess.run(args, check=True, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        raise KubernetesError(
            "Deployment patch failed or its outcome is unknown; "
            "retry with the same journal to inspect the live state"
        ) from exc


def _annotations(deployment: dict) -> dict:
    annotations = deployment.get("metadata", {}).get("annotations")
    if annotations is None:
        return {}
    if not isinstance(annotations, dict):
        raise KubernetesError("Deployment annotations must be an object")
    return annotations


def _scale_patch(deployment: dict, desired: int, marker: str) -> list[dict]:
    """CAS the identity, revision and replica value with one API mutation."""
    metadata = deployment["metadata"]
    spec = deployment["spec"]
    if "replicas" not in spec:
        raise KubernetesError("Deployment must explicitly declare spec.replicas for compare-and-swap")
    patch = [
        {"op": "test", "path": "/metadata/uid", "value": metadata["uid"]},
        {"op": "test", "path": "/metadata/resourceVersion", "value": metadata["resourceVersion"]},
        {"op": "test", "path": "/spec/replicas", "value": spec["replicas"]},
        {"op": "replace", "path": "/spec/replicas", "value": desired},
    ]
    if metadata.get("annotations") is None:
        patch.append({
            "op": "add", "path": "/metadata/annotations",
            "value": {_OPERATION_ANNOTATION: marker},
        })
    else:
        _annotations(deployment)
        patch.append({"op": "add", "path": _OPERATION_PATH, "value": marker})
    return patch


def _observed(
    journal: dict, deployment: dict
) -> tuple[int, int, str, int | None, int, int, int]:
    meta = deployment.get("metadata", {})
    spec = deployment.get("spec", {})
    status = deployment.get("status", {})
    if not all(isinstance(part, dict) for part in (meta, spec, status)):
        raise KubernetesError("Deployment metadata, spec and status must be objects")
    if (
        meta.get("name") != journal["deployment"]
        or meta.get("namespace") != journal["namespace"]
        or meta.get("uid") != journal["uid"]
    ):
        raise KubernetesError("Deployment identity changed during the operation")
    replicas = spec.get("replicas")
    generation = meta.get("generation")
    version = meta.get("resourceVersion")
    if (
        type(replicas) is not int or replicas < 0
        or type(generation) is not int or generation < 1
        or not isinstance(version, str) or not version
    ):
        raise KubernetesError("Deployment returned invalid replicas, generation or resourceVersion")
    observed = status.get("observedGeneration")
    if observed is not None and (type(observed) is not int or observed < 0):
        raise KubernetesError("Deployment returned invalid observedGeneration")
    counts = []
    for key in ("readyReplicas", "availableReplicas", "updatedReplicas"):
        count = status.get(key, 0)
        if type(count) is not int or count < 0:
            raise KubernetesError(f"Deployment returned invalid {key}")
        counts.append(count)
    return replicas, generation, version, observed, counts[0], counts[1], counts[2]


def _save_journal(path: Path, journal: dict) -> None:
    from autopilot.reconciler.executor import _atomic_write

    _atomic_write(path, (json.dumps(journal, indent=2, ensure_ascii=False) + "\n").encode())


def _load_journal(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise KubernetesError(f"cannot read operation journal: {path}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise KubernetesError("unsupported operation journal")
    return data


def _journal_status(journal: dict, deployment: dict) -> None:
    replicas, generation, version, observed, ready, available, updated = _observed(journal, deployment)
    journal["observed"] = {
        "replicas": replicas, "generation": generation,
        "resource_version": version, "observed_generation": observed,
        "ready_replicas": ready, "available_replicas": available,
        "updated_replicas": updated,
    }


def apply_scale(
    plan_path: str | Path, actions_path: str | Path, *,
    name: str, namespace: str, journal_path: str | Path,
    context: str | None = None, binary: str = "kubectl", timeout_seconds: float = 0,
    steps: int = 1,
) -> dict:
    """Apply one scale action with a durable journal and Kubernetes CAS.

    Reusing a journal resumes the original operation. A response timeout after
    a successful patch is resolved by the operation annotation on the object.
    """
    if steps != 1:
        from autopilot.integrations.kubernetes_rollout import apply_staged

        return apply_staged(plan_path, actions_path, name=name, namespace=namespace,
                            journal_path=journal_path, steps=steps, context=context,
                            binary=binary, timeout_seconds=timeout_seconds)

    import math
    import time
    from uuid import uuid4

    from autopilot.reconciler.executor import _locked

    if not math.isfinite(timeout_seconds) or timeout_seconds < 0:
        raise KubernetesError("timeout_seconds must be finite and non-negative")
    journal_path = Path(journal_path).resolve()
    if journal_path in {Path(plan_path).resolve(), Path(actions_path).resolve()}:
        raise KubernetesError("operation journal must not overwrite the plan or actions")
    try:
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        with _locked(journal_path):
            plan_bytes = Path(plan_path).read_bytes()
            revision = sha256(plan_bytes).hexdigest()
            action_bytes = Path(actions_path).read_bytes()
            action_revision = sha256(action_bytes).hexdigest()
            deployment = read_deployment(name, namespace, context=context, binary=binary)
            if journal_path.exists():
                journal = _load_journal(journal_path)
                if journal.get("operation_kind") == "staged":
                    raise KubernetesError("staged journal requires the original --steps value")
                if (
                    journal.get("plan_revision") != revision
                    or journal.get("action_revision") != action_revision
                    or journal.get("deployment") != name
                    or journal.get("namespace") != namespace
                    or journal.get("context") != context
                ):
                    raise KubernetesError("journal does not match these plan, actions or target")
                if journal.get("status") in ("rolling_back", "rolled_back"):
                    raise KubernetesError("operation is being rolled back or already rolled back")
            else:
                preview = preview_scale(plan_path, actions_path, deployment, name=name, namespace=namespace)
                if "replicas" not in deployment["spec"]:
                    raise KubernetesError("Deployment must explicitly declare spec.replicas for compare-and-swap")
                journal = {
                    "schema_version": 1, "operation_id": uuid4().hex,
                    "status": "prepared",
                    "deployment": name, "namespace": namespace, "context": context,
                    "uid": preview["uid"], "initial_resource_version": preview["resource_version"],
                    "initial_generation": preview["generation"],
                    "original_replicas": preview["desired_replicas"],
                    "target_replicas": preview["target_replicas"],
                    "plan_revision": revision, "action_revision": action_revision,
                    "events": [{"status": "prepared", "at": datetime.now(UTC).isoformat()}],
                }
                _save_journal(journal_path, journal)

            replicas, generation, version, observed, ready, available, updated = _observed(journal, deployment)
            marker = _annotations(deployment).get(_OPERATION_ANNOTATION)
            op_id = journal["operation_id"]
            original = journal["original_replicas"]
            target = journal["target_replicas"]
            if replicas == original and marker != op_id and journal["status"] == "prepared":
                if version != journal["initial_resource_version"] or generation != journal["initial_generation"]:
                    raise KubernetesError("Deployment changed before apply; start a new operation after reconciliation")
                if sha256(Path(plan_path).read_bytes()).hexdigest() != revision or sha256(Path(actions_path).read_bytes()).hexdigest() != action_revision:
                    raise KubernetesError("plan or actions changed before applying")
                patch = _scale_patch(deployment, target, op_id)
                _require_exclusive_scaling(name, namespace, context=context, binary=binary)
                _run_patch(name, namespace, context, binary, patch)
                deployment = read_deployment(name, namespace, context=context, binary=binary)
            replicas, generation, version, observed, ready, available, updated = _observed(journal, deployment)
            if (
                replicas != target or _annotations(deployment).get(_OPERATION_ANNOTATION) != op_id
                or generation != journal["initial_generation"] + (target != original)
            ):
                raise KubernetesError("Deployment state no longer matches this operation; no further changes made")
            if journal["status"] == "prepared":
                journal["status"] = "submitted"
                journal["events"].append({"status": "submitted", "at": datetime.now(UTC).isoformat()})
                _journal_status(journal, deployment)
                _save_journal(journal_path, journal)

            deadline = time.monotonic() + timeout_seconds
            while True:
                replicas, generation, version, observed, ready, available, updated = _observed(journal, deployment)
                if (
                    replicas != target or generation != journal["initial_generation"] + (target != original)
                    or _annotations(deployment).get(_OPERATION_ANNOTATION) != op_id
                ):
                    raise KubernetesError("Deployment changed after apply; refusing to overwrite it")
                _journal_status(journal, deployment)
                conditions = deployment.get("status", {}).get("conditions", [])
                if isinstance(conditions, list) and any(
                    isinstance(condition, dict)
                    and condition.get("type") == "Progressing"
                    and condition.get("status") == "False"
                    and condition.get("reason") == "ProgressDeadlineExceeded"
                    for condition in conditions
                ):
                    if journal["status"] != "failed":
                        journal["status"] = "failed"
                        journal["events"].append(
                            {"status": "failed", "reason": "ProgressDeadlineExceeded",
                             "at": datetime.now(UTC).isoformat()}
                        )
                    _save_journal(journal_path, journal)
                    return journal
                if observed is not None and observed >= generation and ready == available == updated == target:
                    if journal["status"] != "ready":
                        journal["status"] = "ready"
                        journal["events"].append({"status": "ready", "at": datetime.now(UTC).isoformat()})
                    _save_journal(journal_path, journal)
                    return journal
                if time.monotonic() >= deadline:
                    _save_journal(journal_path, journal)
                    return journal
                time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
                deployment = read_deployment(name, namespace, context=context, binary=binary)
    except (OSError, KeyError, TypeError) as exc:
        raise KubernetesError(f"operation journal or plan could not be read or written: {exc}") from exc


def rollback_scale(
    journal_path: str | Path, *, binary: str = "kubectl", timeout_seconds: float = 0
) -> dict:
    """Restore the prior count only while this operation still owns the target."""
    import math
    import time

    from autopilot.reconciler.executor import _locked

    if not math.isfinite(timeout_seconds) or timeout_seconds < 0:
        raise KubernetesError("timeout_seconds must be finite and non-negative")
    journal_path = Path(journal_path).resolve()
    if _load_journal(journal_path).get("operation_kind") == "staged":
        from autopilot.integrations.kubernetes_rollout import rollback_staged

        return rollback_staged(journal_path, binary=binary, timeout_seconds=timeout_seconds)
    try:
        with _locked(journal_path):
            journal = _load_journal(journal_path)
            if journal.get("operation_kind") == "staged":
                raise KubernetesError("journal changed; retry rollback")
            name, namespace, context = journal["deployment"], journal["namespace"], journal["context"]
            deployment = read_deployment(name, namespace, context=context, binary=binary)
            replicas, generation, version, observed, ready, available, updated = _observed(journal, deployment)
            op_id = journal["operation_id"]
            marker = _annotations(deployment).get(_OPERATION_ANNOTATION)
            original = journal["original_replicas"]
            target = journal["target_replicas"]
            applied_generation = journal["initial_generation"] + (target != original)
            rollback_generation = applied_generation + (target != original)

            if (
                journal["status"] == "rolled_back"
                and journal["events"][-1]["status"] == "cancelled"
                and replicas == original and version == journal["initial_resource_version"]
                and generation == journal["initial_generation"] and marker != op_id
            ):
                return journal
            if (
                journal["status"] == "prepared" and replicas == original
                and version == journal["initial_resource_version"]
                and generation == journal["initial_generation"] and marker != op_id
            ):
                journal["status"] = "rolled_back"
                journal["events"].append({"status": "cancelled", "at": datetime.now(UTC).isoformat()})
                _journal_status(journal, deployment)
                _save_journal(journal_path, journal)
                return journal

            if marker == op_id and replicas == target and generation == applied_generation:
                if journal["status"] not in ("prepared", "submitted", "ready", "failed", "rolling_back"):
                    raise KubernetesError("journal cannot roll back in its current state")
                if journal["status"] != "rolling_back":
                    journal["status"] = "rolling_back"
                    journal["events"].append({"status": "rolling_back", "at": datetime.now(UTC).isoformat()})
                    _save_journal(journal_path, journal)
                patch = _scale_patch(deployment, original, op_id + ":rollback")
                patch.insert(3, {"op": "test", "path": _OPERATION_PATH, "value": op_id})
                patch.insert(3, {"op": "test", "path": "/metadata/generation", "value": applied_generation})
                _require_exclusive_scaling(name, namespace, context=context, binary=binary)
                _run_patch(name, namespace, context, binary, patch)
                deployment = read_deployment(name, namespace, context=context, binary=binary)
            deadline = time.monotonic() + timeout_seconds
            while True:
                replicas, generation, version, observed, ready, available, updated = _observed(journal, deployment)
                if (
                    replicas != original or generation != rollback_generation
                    or _annotations(deployment).get(_OPERATION_ANNOTATION) != op_id + ":rollback"
                ):
                    raise KubernetesError("Deployment changed after apply; refusing to restore over it")
                _journal_status(journal, deployment)
                if observed is not None and observed >= generation and ready == available == updated == original:
                    if journal["status"] != "rolled_back":
                        journal["status"] = "rolled_back"
                        journal["events"].append({"status": "rolled_back", "at": datetime.now(UTC).isoformat()})
                    _save_journal(journal_path, journal)
                    return journal
                if time.monotonic() >= deadline:
                    _save_journal(journal_path, journal)
                    return journal
                time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
                deployment = read_deployment(name, namespace, context=context, binary=binary)
    except (OSError, KeyError, TypeError) as exc:
        raise KubernetesError(f"could not use operation journal: {exc}") from exc
