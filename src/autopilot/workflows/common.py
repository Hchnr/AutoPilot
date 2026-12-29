"""Shared artifact IO and plan-metadata helpers for the workflows."""

import logging
import os
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write text: write a temp file first, then replace, avoiding a half-written file.

    On write failure (e.g. read-only directory, full disk) it converts to
    ``ValueError`` so the CLI can surface a clear error instead of a bare
    ``OSError``/``PermissionError`` traceback.

    The temp file name includes the process id: if multiple reconcile/plan
    processes write to the same directory, a shared fixed ``.tmp`` path lets
    the first finished ``replace`` move the other process's temp file, which
    then fails with ENOENT; a unique name removes this race at the root.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            # Cleanup can also raise NotADirectoryError when the parent path is
            # not a directory; cleanup failure must not mask the original write
            # OSError, otherwise the ValueError contract breaks.
            pass
        raise ValueError(f"Failed to write file: {path}: {e}") from e


def _prepare_output_dir(output_dir: str | Path) -> Path:
    """Prepare the output directory and return the Path.

    - output points to an existing file -> mkdir would raise FileExistsError
      and crash with a traceback; here we fail early with a clear ValueError
      (which the CLI converts to a friendly error).
    - Directory not writable (read-only mount / insufficient permissions) ->
      mkdir/write raises OSError, also converted to ValueError to avoid leaking
      a PermissionError traceback.
    """
    output = Path(output_dir)
    if output.exists() and not output.is_dir():
        raise ValueError(f"Output path already exists and is not a directory: {output}")
    try:
        output.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise ValueError(f"Cannot create output directory: {output}: {e}") from e
    return output



def _load_plan_slo_snapshot(plan_path: str):
    """Read slo_snapshot from deployment_plan.yaml (if present)."""
    with open(plan_path, encoding="utf-8-sig") as f:
        return _parse_plan_slo_snapshot(yaml.safe_load(f) or {})


def _parse_plan_slo_snapshot(data: dict):
    from autopilot.models import SloConfig

    snapshot = data.get("slo_snapshot")
    if not snapshot:
        return None
    try:
        return SloConfig(**snapshot)
    except Exception as e:
        logger.warning(
            "Failed to parse slo_snapshot in plan; falling back to built-in default thresholds: %s", e
        )
        return None


def _load_plan_assumed_constraints(plan_path: str) -> set[str]:
    """Read slo_assumed_constraints from deployment_plan.yaml (if present).

    This key records the names of constraint fields that were "not written in
    slo.yaml and actually took the built-in default" during the plan phase. Its
    absence is treated as there being no such fields (old artifacts: every
    threshold in the snapshot is taken as user-declared).
    """
    with open(plan_path, encoding="utf-8-sig") as f:
        return _parse_plan_assumed_constraints(yaml.safe_load(f) or {})


def _parse_plan_assumed_constraints(data: dict) -> set[str]:
    assumed = data.get("slo_assumed_constraints")
    if not isinstance(assumed, list):
        return set()
    return {str(name) for name in assumed}
