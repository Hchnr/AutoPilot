"""Validate, apply, and roll back updates to a local deployment plan.

A write-ahead log records each proposed stage before replacing the plan.
Rollback can recover a stopped apply while refusing to overwrite a newer plan.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import yaml
from pydantic import TypeAdapter, ValidationError

from autopilot.loader import (
    InputLoadError,
    load_deployment_plan_document,
    validate_deployment_plan,
)
from autopilot.models.plan import DeploymentPlan
from autopilot.models.telemetry import ReconcileAction

# Only actions that name an executable field update can be applied.
ACTION_FIELDS: dict[str, str] = {
    "scale_replicas": "replicas",
    "adjust_max_num_seqs": "max_num_seqs",
    "change_tp": "tensor_parallel",
    "change_kv_cache_dtype": "kv_cache_dtype",
    "change_gpu_pool": "gpu_pool",
}

BACKUP_FILENAME = "plan_before_apply.yaml"
LOG_FILENAME = "apply_log.json"
_INTEGER = TypeAdapter(int)


class ApplyError(Exception):
    """Raised when actions cannot be applied or rollback is impossible."""


@dataclass(frozen=True)
class _Stage:
    actions: list[ReconcileAction]
    replicas: int
    content: bytes


def _load_actions(path: Path) -> tuple[list[ReconcileAction], str | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ApplyError(f"actions file not found: {path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ApplyError(f"actions file is not valid JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise ApplyError("actions file must contain a JSON array")
    if not payload:
        raise ApplyError("actions file contains no actions — nothing to apply")
    try:
        actions = [ReconcileAction.model_validate(item) for item in payload]
    except ValidationError as exc:
        raise ApplyError(f"invalid action record: {exc}") from exc
    revision = payload[0].get("plan_revision")
    if revision is not None and not isinstance(revision, str):
        raise ApplyError("invalid action record: plan_revision must be a string")
    if any(item.get("plan_revision") != revision for item in payload):
        raise ApplyError("actions must reference a single plan revision")
    return actions, revision


def _validated(data: dict, path: Path) -> DeploymentPlan:
    try:
        return validate_deployment_plan(data, path)
    except InputLoadError as exc:
        raise ApplyError(
            f"applying these actions would produce an invalid plan: {exc}"
        ) from exc


def _plan_content(data: dict) -> bytes:
    text: str = yaml.safe_dump(data, default_flow_style=False, allow_unicode=True)
    return text.encode("utf-8")


def _prepare_stages(
    path: Path,
    plan: DeploymentPlan,
    document: dict,
    actions: list[ReconcileAction],
    steps: int,
) -> list[_Stage]:
    updates: dict = {}
    for action in actions:
        field = ACTION_FIELDS.get(action.action)
        if field is None:
            raise ApplyError(
                f"action {action.action!r} is not executable by apply "
                f"(expected one of {sorted(ACTION_FIELDS)})"
            )
        if action.field != field:
            raise ApplyError(
                f"action {action.action!r} mutates field {field!r}, "
                f"but the record targets {action.field!r}"
            )
        if action.to_value == "":
            raise ApplyError(
                f"action {action.action!r} has no target value (to_value empty)"
            )
        if field in updates:
            raise ApplyError(f"more than one action targets {field!r}")
        original = getattr(plan, field)
        declared = action.from_value
        if isinstance(original, int) and not isinstance(declared, bool):
            try:
                declared = _INTEGER.validate_python(declared)
            except ValidationError:
                pass  # Keep the original input for the stale-action error.
        if type(declared) is not type(original) or declared != original:
            raise ApplyError(
                f"stale action for {field!r}: expected {action.from_value!r}, "
                f"plan has {original!r}; run reconcile again"
            )
        updates[field] = action.to_value

    final = _validated(document | updates, path)
    replica_action = next(
        (action for action in actions if action.field == "replicas"), None
    )
    if steps > 1 and replica_action is None:
        raise ApplyError(
            "canary apply requires at least one scale_replicas action; "
            "the other action types have no intermediate state to stage"
        )

    stages: list[_Stage] = []
    previous = plan
    for step in range(1, steps + 1):
        if step == steps:
            staged_actions = actions
            current = final
        else:
            assert replica_action is not None
            # Intermediate stages only update replicas, using the same initial
            # and final values regardless of rounding in a preceding stage.
            replicas = round(
                plan.replicas + (final.replicas - plan.replicas) * step / steps
            )
            staged_actions = [replica_action]
            current = _validated(document | {"replicas": replicas}, path)

        typed_updates = {
            action.field: getattr(current, action.field) for action in staged_actions
        }
        records = [
            action.model_copy(
                update={
                    "from_value": getattr(previous, action.field),
                    "to_value": typed_updates[action.field],
                }
            )
            for action in staged_actions
        ]
        stages.append(
            _Stage(records, current.replicas, _plan_content(document | typed_updates))
        )
        previous = current
    return stages


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    # Lock a stable sidecar rather than the file itself. Atomic replacement
    # changes the file's inode, so unlinking the sidecar would split waiters
    # into two independent groups.
    lock_path = path.with_name(f".{path.name}.autopilot.lock")
    with lock_path.open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _sync_directory(path: Path) -> None:
    if sys.platform != "win32":
        directory_fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)


def _create_output_dir(path: Path) -> None:
    # A new journal directory also needs a durable link from its parent.
    missing = []
    ancestor = path
    while not ancestor.exists():
        missing.append(ancestor)
        ancestor = ancestor.parent
    path.mkdir(parents=True, exist_ok=True)
    for entry in reversed(missing):
        _sync_directory(entry.parent)


def _atomic_write(path: Path, content: bytes) -> None:
    """Replace a file with a flushed same-directory temporary file."""
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    tmp = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temp_path = Path(tmp.name)
    try:
        with tmp:
            if mode is not None:
                temp_path.chmod(mode)
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(temp_path, path)
        _sync_directory(path.parent)
    finally:
        temp_path.unlink(missing_ok=True)


def _read_log(path: Path) -> dict:
    try:
        log = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ApplyError(
            f"no {LOG_FILENAME} in {path.parent} — nothing was applied here"
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ApplyError(f"apply log is not valid JSON: {exc}") from exc
    if not isinstance(log, dict):
        raise ApplyError("apply log must be a JSON object")
    return log


def _save_log(path: Path, log: dict) -> None:
    _atomic_write(path, json.dumps(log, indent=2, ensure_ascii=False).encode("utf-8"))


def _commit_stages(
    plan_path: Path,
    log_path: Path,
    before: bytes,
    actions: list[ReconcileAction],
    stages: list[_Stage],
) -> Path:
    if log_path.exists() and _read_log(log_path).get("status") in (
        "applying",
        "rolling_back",
    ):
        raise ApplyError(
            f"unfinished operation in {log_path.parent}; run rollback first"
        )

    # Retain the old backup until the new log commits. If a replacement of the
    # log fails, the previous log still references its own original bytes.
    backup_path = log_path.with_name(BACKUP_FILENAME)
    if backup_path.exists():
        backup_path = backup_path.with_name(
            f"{backup_path.stem}-{uuid4().hex}{backup_path.suffix}"
        )
    _atomic_write(backup_path, before)

    steps = len(stages)
    original_revision = sha256(before).hexdigest()
    log: dict = {
        "applied_at": datetime.now(UTC).isoformat(),
        "plan_path": str(plan_path),
        "backup_file": backup_path.name,
        "original_revision": original_revision,
        "applied_revision": original_revision,
        "rolled_back": False,
        "status": "applying",
        "mode": "canary" if steps > 1 else "single",
        "canary_steps": steps,
        "actions": [action.model_dump() for action in actions],
        "stages": [],
    }
    for step, stage in enumerate(stages, start=1):
        if sha256(plan_path.read_bytes()).hexdigest() != log["applied_revision"]:
            raise ApplyError(f"plan changed before stage {step}; run reconcile again")
        entry = {
            "stage": step,
            "revision": sha256(stage.content).hexdigest(),
            "actions": [action.model_dump() for action in stage.actions],
        }
        log["pending_stage"] = entry
        _save_log(log_path, log)
        if sha256(plan_path.read_bytes()).hexdigest() != log["applied_revision"]:
            raise ApplyError(f"plan changed before stage {step}; run reconcile again")
        _atomic_write(plan_path, stage.content)
        log["stages"].append(entry)
        log["applied_revision"] = entry["revision"]
        log.pop("pending_stage")
        if steps > 1:
            log["canary_stage"] = f"{step}/{steps}"
        if step == steps:
            log["status"] = "applied"
        _save_log(log_path, log)
        print(
            f"canary stage {step}/{steps}: wrote plan with "
            f"{len(stage.actions)} action(s) — replicas now {stage.replicas}"
        )
    return backup_path


def apply_actions(
    plan_path: str | Path,
    actions_path: str | Path,
    output_dir: str | Path,
    dry_run: bool = False,
    canary_steps: int = 1,
) -> list[ReconcileAction]:
    """Validate all stages before writing, then apply them to the same plan revision."""
    if canary_steps < 1:
        raise ApplyError(f"canary_steps must be >= 1, got {canary_steps}")

    try:
        plan_path = Path(plan_path).resolve()
        plan, document, before = load_deployment_plan_document(plan_path)
        actions, revision = _load_actions(Path(actions_path))
        if revision is not None and revision != sha256(before).hexdigest():
            raise ApplyError(
                "stale actions: plan revision has changed; run reconcile again"
            )
        stages = _prepare_stages(plan_path, plan, document, actions, canary_steps)

        if dry_run:
            for step, stage in enumerate(stages, start=1):
                for action in stage.actions:
                    print(
                        f"stage {step}/{canary_steps}: would set {action.field}: "
                        f"{action.from_value} -> {action.to_value} ({action.reason})"
                    )
            print(f"dry-run: no files written ({canary_steps} stage(s) staged)")
            return actions

        output_dir = Path(output_dir).resolve()
        log_path = output_dir / LOG_FILENAME
        if plan_path == log_path:
            raise ApplyError(
                "apply log would overwrite the plan; choose another output directory"
            )
        _create_output_dir(output_dir)
        # Every write obtains locks in the same output-then-plan order.
        with _locked(log_path), _locked(plan_path):
            if plan_path.read_bytes() != before:
                raise ApplyError("plan changed before apply; run reconcile again")
            backup_path = _commit_stages(plan_path, log_path, before, actions, stages)
    except (OSError, InputLoadError) as exc:
        raise ApplyError(f"could not apply changes: {exc}") from exc

    print(
        f"applied {len(actions)} action(s) to {plan_path} in {canary_steps} "
        f"stage(s); backup at {backup_path}"
    )
    return actions


def _legacy_applied_revision(backup_path: Path, log: dict) -> str:
    """Recreate the exact YAML an older apply wrote, from its backup and log."""
    plan, _, _ = load_deployment_plan_document(backup_path)
    actions = log.get("actions")
    if not isinstance(actions, list) or not actions:
        raise ApplyError("legacy apply log has no actions to verify the applied plan")
    data = plan.model_dump()
    for action in actions:
        if (
            not isinstance(action, dict)
            or action.get("field") not in ACTION_FIELDS.values()
        ):
            raise ApplyError("legacy apply log contains an invalid action")
        if "to_value" not in action:
            raise ApplyError("legacy apply log is missing an action target")
        data[action["field"]] = action["to_value"]
    legacy_yaml = yaml.dump(data, default_flow_style=False, allow_unicode=True)
    return sha256(legacy_yaml.replace("\n", os.linesep).encode("utf-8")).hexdigest()


def _restore_plan(
    plan_path: Path, backup_path: Path, log_path: Path, log: dict
) -> None:
    try:
        backup = backup_path.read_bytes()
    except FileNotFoundError as exc:
        raise ApplyError(f"backup file missing: {backup_path}") from exc

    original_revision = sha256(backup).hexdigest()
    if "original_revision" in log and log["original_revision"] != original_revision:
        raise ApplyError(f"backup revision has changed: {backup_path}")

    applied_revision = log.get("applied_revision")
    if applied_revision is None:
        applied_revision = _legacy_applied_revision(backup_path, log)
    allowed_revisions = [applied_revision]
    pending = log.get("pending_stage")
    if isinstance(pending, dict):
        allowed_revisions.append(pending.get("revision"))
    if log.get("status") == "rolling_back":
        # A previous rollback may have restored the file before clearing its
        # journal. Accept that exact backup revision when finishing the log.
        allowed_revisions.append(original_revision)
    current = sha256(plan_path.read_bytes()).hexdigest()
    if current not in allowed_revisions:
        raise ApplyError("plan has changed since apply; refusing to overwrite it")

    if isinstance(pending, dict):
        log.setdefault(
            "interrupted_stage",
            dict(
                pending,
                observed_applied=current != applied_revision
                and current == pending.get("revision"),
            ),
        )
    log.update(
        status="rolling_back",
        original_revision=original_revision,
        applied_revision=applied_revision,
    )
    _save_log(log_path, log)
    if sha256(plan_path.read_bytes()).hexdigest() != current:
        raise ApplyError("plan changed during rollback; refusing to overwrite it")
    if current != original_revision:
        _atomic_write(plan_path, backup)
    log.update(
        status="rolled_back",
        rolled_back=True,
        rolled_back_at=datetime.now(UTC).isoformat(),
    )
    log.pop("pending_stage", None)
    _save_log(log_path, log)


def rollback(output_dir: str | Path) -> Path:
    """Restore the recorded backup if the current plan still matches this apply."""
    log_path = Path(output_dir).resolve() / LOG_FILENAME
    if not log_path.exists():
        raise ApplyError(
            f"no {LOG_FILENAME} in {log_path.parent} — nothing was applied here"
        )
    try:
        with _locked(log_path):
            log = _read_log(log_path)
            if log.get("rolled_back"):
                raise ApplyError(
                    "this apply has already been rolled back; refusing to restore the same backup twice"
                )
            plan_name, backup_name = log.get("plan_path"), log.get("backup_file")
            if not isinstance(plan_name, str) or not plan_name:
                raise ApplyError("apply log has an invalid plan path")
            if (
                not isinstance(backup_name, str)
                or not backup_name
                or Path(backup_name).name != backup_name
            ):
                raise ApplyError("apply log has an invalid backup filename")
            plan_path = Path(plan_name).resolve()
            if plan_path == log_path:
                raise ApplyError("apply log and plan path must be different files")
            backup_path = log_path.with_name(backup_name)
            with _locked(plan_path):
                _restore_plan(plan_path, backup_path, log_path, log)
    except (OSError, InputLoadError) as exc:
        raise ApplyError(f"could not roll back changes: {exc}") from exc
    print(f"restored {plan_path} from {backup_path}")
    return plan_path
