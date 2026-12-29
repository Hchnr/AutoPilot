"""Synchronize a plan with a completed Kubernetes replica operation."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from autopilot.integrations import kubernetes
from autopilot.loader import load_deployment_plan_document
from autopilot.reconciler.executor import (
    _atomic_write,
    _locked,
    _plan_content,
    _validated,
)


def sync_plan(
    journal_path: str | Path,
    plan_path: str | Path,
    *,
    binary: str = "kubectl",
) -> dict:
    """Record only a live, ready Deployment state in the original local plan.

    Journal intent is persisted before replacing the plan. A retry identifies
    the old and new byte revisions and completes the interrupted operation.
    """
    journal_path = Path(journal_path).resolve()
    plan_path = Path(plan_path).resolve()
    if journal_path == plan_path:
        raise kubernetes.KubernetesError("journal and plan must be different files")
    try:
        with _locked(journal_path), _locked(plan_path):
            journal = kubernetes._load_journal(journal_path)
            mode = journal.get("status")
            if mode not in {"ready", "rolled_back"}:
                raise kubernetes.KubernetesError(
                    "plan sync requires a ready or rolled_back Kubernetes operation"
                )
            if mode == "rolled_back" and journal["events"][-1]["status"] == "cancelled":
                raise kubernetes.KubernetesError(
                    "the Kubernetes operation was cancelled before it modified the Deployment"
                )
            deployment = kubernetes.read_deployment(
                journal["deployment"], journal["namespace"],
                context=journal["context"], binary=binary,
            )
            current, generation, version, observed, ready, available, updated = (
                kubernetes._observed(journal, deployment)
            )
            original = journal["original_replicas"]
            target = journal["target_replicas"]
            if mode == "ready":
                expected_replicas = target
                expected_generation = journal.get("applied_generation", journal["initial_generation"] + (target != original))
                expected_marker = journal["operation_id"]
            else:
                expected_replicas = original
                expected_generation = journal.get("rollback_generation", journal["initial_generation"] + 2 * (target != original))
                expected_marker = journal["operation_id"] + ":rollback"
            if (
                current != expected_replicas
                or generation != expected_generation
                or kubernetes._annotations(deployment).get(kubernetes._OPERATION_ANNOTATION) != expected_marker
            ):
                raise kubernetes.KubernetesError(
                    "Deployment no longer matches the recorded operation; refusing to sync"
                )
            if observed is None or observed < generation or ready != current or available != current or updated != current:
                raise kubernetes.KubernetesError(
                    "Deployment has not reached the recorded ready replica count"
                )

            plan, document, before = load_deployment_plan_document(plan_path)
            before_hash = hashlib.sha256(before).hexdigest()
            expected_hash = journal.get("synced_plan_revision", journal["plan_revision"])
            pending = journal.get("pending_plan_sync")
            if isinstance(pending, dict) and pending.get("mode") != mode and mode == "rolled_back":
                if before_hash == pending.get("to_revision"):
                    journal["synced_plan_revision"] = before_hash
                    journal.setdefault("plan_syncs", []).append(
                        {**pending, "completed_at": datetime.now(UTC).isoformat()}
                    )
                    expected_hash = before_hash
                elif before_hash != pending.get("from_revision"):
                    raise kubernetes.KubernetesError("plan changed during the pending sync")
                journal.pop("pending_plan_sync")
                kubernetes._save_journal(journal_path, journal)
                pending = None
            if pending is not None:
                if not isinstance(pending, dict) or pending.get("mode") != mode or pending.get("replicas") != current:
                    raise kubernetes.KubernetesError(
                        "an unfinished plan sync targets a different operation state"
                    )
                if before_hash not in {pending.get("from_revision"), pending.get("to_revision")}:
                    raise kubernetes.KubernetesError("plan changed during the pending sync")
                expected_hash = pending["from_revision"]
            elif before_hash != expected_hash:
                raise kubernetes.KubernetesError("plan changed since the operation or last sync")

            if pending is None and plan.replicas == current:
                return {"status": "unchanged", "replicas": current, "plan_revision": before_hash}

            if pending is None:
                _validated(document | {"replicas": current}, plan_path)
                updated_bytes = _plan_content(document | {"replicas": current})
                next_hash = hashlib.sha256(updated_bytes).hexdigest()
                pending = {
                    "mode": mode, "replicas": current,
                    "from_revision": expected_hash, "to_revision": next_hash,
                    "deployment_uid": journal["uid"], "generation": generation,
                    "resource_version": version,
                }
                journal["pending_plan_sync"] = pending
                kubernetes._save_journal(journal_path, journal)
            elif before_hash == pending["from_revision"]:
                _validated(document | {"replicas": current}, plan_path)
                updated_bytes = _plan_content(document | {"replicas": current})
                if hashlib.sha256(updated_bytes).hexdigest() != pending["to_revision"]:
                    raise kubernetes.KubernetesError("plan sync contents no longer match the journal")
            else:
                updated_bytes = before

            if before_hash == pending["from_revision"]:
                # Refresh the observation immediately before replacing the plan.
                # An external writer cannot be locked by this local protocol.
                latest = kubernetes.read_deployment(
                    journal["deployment"], journal["namespace"],
                    context=journal["context"], binary=binary,
                )
                r, g, _, o, rd, av, up = kubernetes._observed(journal, latest)
                if (
                    r != current or g != generation or o is None or o < g
                    or rd != r or av != r or up != r
                    or kubernetes._annotations(latest).get(kubernetes._OPERATION_ANNOTATION) != expected_marker
                ):
                    raise kubernetes.KubernetesError("Deployment changed during plan sync")
                if hashlib.sha256(plan_path.read_bytes()).hexdigest() != pending["from_revision"]:
                    raise kubernetes.KubernetesError("plan changed during the pending sync")
                _atomic_write(plan_path, updated_bytes)
            journal["synced_plan_revision"] = pending["to_revision"]
            journal.setdefault("plan_syncs", []).append(
                {**pending, "completed_at": datetime.now(UTC).isoformat()}
            )
            journal.pop("pending_plan_sync", None)
            kubernetes._save_journal(journal_path, journal)
            return {
                "status": "synced", "replicas": current,
                "plan_revision": journal["synced_plan_revision"],
                "deployment_uid": journal["uid"], "generation": generation,
            }
    except (OSError, KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, kubernetes.KubernetesError):
            raise
        raise kubernetes.KubernetesError(f"could not sync local plan: {exc}") from exc
