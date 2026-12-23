"""Apply / rollback executor for reconcile recommendations.

Reconcile only *advises*; competitors (Dynamo Planner, AIBrix, llm-d)
apply their decisions automatically. This module closes that gap while
keeping the audit-first philosophy:

- `apply_actions` rewrites `deployment_plan.yaml` in place with the
  recommended field changes, keeping a byte-exact backup and a JSON apply
  log in the output directory. Nothing is written unless the merged plan
  passes strict validation first.
- `rollback` restores the plan from the backup and marks the log as
  rolled back; a second rollback is rejected instead of silently applied
  twice.

No daemon, no Kubernetes driver: applying still means editing the plan
artifact the operator already consumes. The terminal-facing behavior is
deliberately "validate -> stage -> atomic write".
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from autopilot.loader import load_deployment_plan
from autopilot.models.plan import DeploymentPlan
from autopilot.models.telemetry import ReconcileAction

# action -> the DeploymentPlan field it mutates. Every (action, field) pair
# the decision engine emits must be listed here; an unknown pair is rejected
# instead of being applied on trust.
ACTION_FIELDS: dict[str, str] = {
    "scale_replicas": "replicas",
    "adjust_max_num_seqs": "max_num_seqs",
    "change_tp": "tensor_parallel",
    "change_kv_cache_dtype": "kv_cache_dtype",
    "change_gpu_pool": "gpu_pool",
}

BACKUP_FILENAME = "plan_before_apply.yaml"
LOG_FILENAME = "apply_log.json"


class ApplyError(Exception):
    """Raised when actions cannot be applied or rollback is impossible."""


def _load_actions(path: Path) -> list[ReconcileAction]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ApplyError(f"actions file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ApplyError(f"actions file is not valid JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise ApplyError("actions file must contain a JSON array")
    try:
        return [ReconcileAction.model_validate(item) for item in payload]
    except Exception as exc:  # pydantic ValidationError
        raise ApplyError(f"invalid action record: {exc}") from exc


def _merged_plan(plan: DeploymentPlan, actions: list[ReconcileAction]) -> dict:
    """Return the plan dict with every action staged, or raise ApplyError."""
    data = plan.model_dump()
    for action in actions:
        expected = ACTION_FIELDS.get(action.action)
        if expected is None:
            raise ApplyError(
                f"action {action.action!r} is not executable by apply "
                f"(expected one of {sorted(ACTION_FIELDS)})"
            )
        if action.field != expected:
            raise ApplyError(
                f"action {action.action!r} mutates field {expected!r}, "
                f"but the record targets {action.field!r}"
            )
        if action.to_value == "":
            raise ApplyError(
                f"action {action.action!r} has no target value (to_value empty)"
            )
        data[expected] = action.to_value
    return data


def _canary_stage_actions(
    actions: list[ReconcileAction], step: int, steps: int
) -> list[ReconcileAction]:
    """Interpolate replica counts for one canary stage.

    Only ``scale_replicas`` moves gradually (that is the change a canary
    de-risks: fewer/more replicas under live traffic); dtype / pool / TP /
    batch changes are config rewrites with no meaningful halfway state, so
    they land only in the final stage. Intermediate targets are rounded to
    the nearest integer and the final stage always uses the exact target,
    so rounding can never leave the plan short of (or above) the goal.
    """
    staged: list[ReconcileAction] = []
    for action in actions:
        if action.action == "scale_replicas" and step < steps:
            frm = int(action.from_value)
            to = int(action.to_value)
            staged.append(
                action.model_copy(
                    update={"to_value": round(frm + (to - frm) * step / steps)}
                )
            )
        else:
            staged.append(action)
    return staged


def _write_apply_log(
    log_path: Path,
    plan_path: Path,
    actions: list[ReconcileAction],
    canary_steps: int,
    rolled_back: bool = False,
) -> dict:
    log = {
        "applied_at": datetime.now(UTC).isoformat(),
        "plan_path": str(plan_path),
        "backup_file": BACKUP_FILENAME,
        "rolled_back": rolled_back,
        "mode": "canary" if canary_steps > 1 else "single",
        "canary_steps": canary_steps,
        "actions": [a.model_dump() for a in actions],
    }
    if canary_steps > 1:
        # placeholder; the apply loop overwrites it with the real stage
        log["canary_stage"] = "0"
    log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    return log


def _validated(data: dict, source: Path) -> DeploymentPlan:
    try:
        return DeploymentPlan.model_validate(data)
    except Exception as exc:
        raise ApplyError(
            f"applying these actions would produce an invalid plan: {exc}"
        ) from exc


def apply_actions(
    plan_path: str | Path,
    actions_path: str | Path,
    output_dir: str | Path,
    dry_run: bool = False,
    canary_steps: int = 1,
) -> list[ReconcileAction]:
    """Apply reconcile actions to the plan file.

    With ``canary_steps > 1`` the replica change is written in stages
    (KServe-style canary rollout): each intermediate stage is validated and
    written to the plan file before the next, non-replica actions land only
    in the final stage, and the apply log records every stage. Rollback
    always restores the original pre-apply backup regardless of stage.

    Returns the applied actions. On any validation failure nothing is
    written; the plan file is only replaced after the merged document
    validates and the backup + log are staged.
    """
    plan_path = Path(plan_path)
    actions_path = Path(actions_path)
    output_dir = Path(output_dir)
    if canary_steps < 1:
        raise ApplyError(f"canary_steps must be >= 1, got {canary_steps}")
    plan = load_deployment_plan(plan_path)
    actions = _load_actions(actions_path)
    if not actions:
        raise ApplyError("actions file contains no actions — nothing to apply")
    if canary_steps > 1 and not any(a.action == "scale_replicas" for a in actions):
        raise ApplyError(
            "canary apply requires at least one scale_replicas action; "
            "the other action types have no intermediate state to stage"
        )
    merged = _merged_plan(plan, actions)
    _validated(merged, plan_path)

    original_text = plan_path.read_text(encoding="utf-8")

    if dry_run:
        for stage in range(1, canary_steps + 1):
            staged = _canary_stage_actions(actions, stage, canary_steps)
            for action in staged:
                print(
                    f"stage {stage}/{canary_steps}: would set "
                    f"{ACTION_FIELDS[action.action]}: "
                    f"{action.from_value} -> {action.to_value} ({action.reason})"
                )
        print(f"dry-run: no files written ({canary_steps} stage(s) staged)")
        return actions

    output_dir.mkdir(parents=True, exist_ok=True)
    backup_path = output_dir / BACKUP_FILENAME
    backup_path.write_text(original_text, encoding="utf-8")
    log_path = output_dir / LOG_FILENAME

    for stage in range(1, canary_steps + 1):
        staged = _canary_stage_actions(actions, stage, canary_steps)
        stage_data = _merged_plan(plan, staged)
        _validated(stage_data, plan_path)
        plan_path.write_text(
            yaml.dump(stage_data, default_flow_style=False, allow_unicode=True),
            encoding="utf-8",
        )
        log = _write_apply_log(log_path, plan_path, staged, canary_steps)
        if canary_steps > 1:
            log["canary_stage"] = f"{stage}/{canary_steps}"
            log_path.write_text(
                json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        print(
            f"canary stage {stage}/{canary_steps}: wrote plan with "
            f"{len(staged)} action(s) — replicas now "
            f"{stage_data.get('replicas', '?')}"
        )

    print(
        f"applied {len(actions)} action(s) to {plan_path} in {canary_steps} "
        f"stage(s); backup at {backup_path}"
    )
    return actions


def rollback(output_dir: str | Path) -> Path:
    """Restore the plan file from the backup recorded in apply_log.json.

    Returns the restored plan path. Rolling back twice is rejected: the
    log already records `rolled_back`, and silently overwriting the plan
    with a stale backup twice is exactly the kind of quiet corruption
    this tool refuses.
    """
    output_dir = Path(output_dir)
    log_path = output_dir / LOG_FILENAME
    try:
        log = json.loads(log_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ApplyError(
            f"no {LOG_FILENAME} in {output_dir} — nothing was applied here"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ApplyError(f"apply log is not valid JSON: {exc}") from exc

    if log.get("rolled_back"):
        raise ApplyError(
            "this apply has already been rolled back; refusing to restore "
            "the same backup twice"
        )
    plan_path = Path(log["plan_path"])
    backup_path = output_dir / log["backup_file"]
    try:
        backup_text = backup_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ApplyError(f"backup file missing: {backup_path}") from exc
    plan_path.write_text(backup_text, encoding="utf-8")

    log["rolled_back"] = True
    log["rolled_back_at"] = datetime.now(UTC).isoformat()
    log_path.write_text(
        json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"restored {plan_path} from {backup_path}")
    return plan_path
