"""Cross-cycle state persistence for reconcile.

Each reconcile call was originally stateless, which made SafeguardEngine's
cooldown never take effect. This module persists "which window the last action
happened in" to the output directory, making cross-cycle cooldowns possible.

Windows are quantized to fixed buckets (5-minute / 300s by default, or the
explicit window size chosen for shorter-cadence control); Unix timestamps are
converted to integer window indices, consistent with the Telemetry window
semantics.
"""

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

WINDOW_SECONDS = 300
STATE_FILENAME = "reconcile_state.json"


def _validate_window_seconds(window_seconds: int) -> int:
    if isinstance(window_seconds, bool) or not isinstance(window_seconds, int) or window_seconds <= 0:
        raise ValueError(f"window_seconds must be a positive integer, got {window_seconds!r}")
    return window_seconds


def window_index(timestamp: str, window_seconds: int = WINDOW_SECONDS) -> int:
    """Convert an ISO timestamp into a fixed-window index (default 5 minutes)."""
    window_seconds = _validate_window_seconds(window_seconds)
    ts = timestamp.replace("Z", "+00:00")
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp()) // window_seconds


#: Drop reasons for when a state file exists but no usable window can be read
#: from it; the value is written into artifacts for operator review.
#: "No state file" is the normal first-run situation and has no reason; a file
#: that exists but yields no window means it was truncated/rewritten, and what
#: was dropped is anti-flapping history -- the artifact must say so.
STATE_IGNORED_UNREADABLE = "unreadable"
STATE_IGNORED_DUPLICATE_KEY = "duplicate_key"
STATE_IGNORED_NOT_A_DICT = "not_a_dict"
STATE_IGNORED_MISSING_FIELD = "missing_field"
STATE_IGNORED_INVALID_WINDOW = "invalid_window"
STATE_IGNORED_WINDOW_MISMATCH = "window_mismatch"


class _DuplicateKeyError(ValueError):
    """A duplicate key appeared in the state JSON (json.loads silently keeps the last value by default)."""


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"duplicate key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class StateSnapshot:
    """The result of one state read: a usable window index plus a drop reason
    (None when normal / no file)."""

    last_action_window: int | None = None
    ignored_reason: str | None = None


def load_state(
    output_dir: str | Path, window_seconds: int = WINDOW_SECONDS
) -> StateSnapshot:
    """Read cross-cycle state, distinguishing "no history" from "history unreadable".

    ``load_last_action_window`` folds both cases into ``None``, so callers
    cannot tell artifacts that "the cooldown history was dropped". A state file
    corrupted by external writes (power-loss truncation, another tool writing
    back with a different encoding, a field changed to a string) is exactly the
    scenario that **most needs an alarm**: the cooldown is ineffective this
    cycle, a scale-up just performed may be immediately repeated, yet the
    artifact looks like "no action was ever taken" -- contradicting the
    explicitly disclosed ``future_window`` path.
    """
    path = Path(output_dir) / STATE_FILENAME
    if not path.exists():
        return StateSnapshot()
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
        )
    except _DuplicateKeyError:
        return StateSnapshot(ignored_reason=STATE_IGNORED_DUPLICATE_KEY)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return StateSnapshot(ignored_reason=STATE_IGNORED_UNREADABLE)
    if not isinstance(data, dict):
        return StateSnapshot(ignored_reason=STATE_IGNORED_NOT_A_DICT)
    value = data.get("last_action_window")
    if value is None:
        return StateSnapshot(ignored_reason=STATE_IGNORED_MISSING_FIELD)
    # int(value) silently converts "12345", 12345.7 and True/False into
    # integers: the documented "field changed to a string / type changed" case
    # should raise an alarm, but silently accepting it makes tampered cooldown
    # history look valid (boolean false -> 0 would also disable the cooldown
    # entirely). JSON integers parse as int, so no leniency is needed;
    # anything else is dropped as invalid_window and disclosed.
    if isinstance(value, bool) or not isinstance(value, int):
        return StateSnapshot(ignored_reason=STATE_IGNORED_INVALID_WINDOW)
    # A window index only means something together with the bucket width it
    # was computed with: switching reconcile from 300s to 60s windows makes an
    # old index incomparable, and keeping it would either extend the cooldown
    # indefinitely or disable it unpredictably. Legacy files without the field
    # are 300s-era state.
    stored_window_seconds = data.get("window_seconds", WINDOW_SECONDS)
    if (
        isinstance(stored_window_seconds, bool)
        or not isinstance(stored_window_seconds, int)
        or stored_window_seconds != _validate_window_seconds(window_seconds)
    ):
        return StateSnapshot(ignored_reason=STATE_IGNORED_WINDOW_MISMATCH)
    return StateSnapshot(last_action_window=value)


def load_last_action_window(output_dir: str | Path) -> int | None:
    """Read the window index of the last action; returns None when there is no
    state file or the content is invalid.

    The state file may be externally edited/corrupted (not a dict, non-numeric
    field, etc.); any unparseable case should be treated as "no history state"
    and degrade gracefully, rather than letting reconcile crash with a
    traceback. To distinguish "no history" from "corrupted history" use
    :func:`load_state` (``load_state`` is the sole implementation; this is just
    a convenience accessor).
    """
    return load_state(output_dir).last_action_window


def save_last_action_window(
    output_dir: str | Path,
    last_action_window: int,
    timestamp: str,
    window_seconds: int = WINDOW_SECONDS,
) -> None:
    """Record the window index of this action (atomic write).

    Write failures are converted to ``ValueError`` so the CLI can produce a
    clear error: if the state file path was externally created as a directory
    (or the directory is not writable), ``replace`` would raise an
    ``IsADirectoryError``/``PermissionError`` raw traceback instead of a
    friendly message. The error handling here matches the atomic-write
    convention in orchestrator.
    The temp file name includes the process ID: if multiple reconcile processes
    write to the same directory, a shared fixed ``.tmp`` path lets the first
    finished ``replace`` move away the other process's temp file, which then
    fails with ENOENT; a unique file name eliminates this race at the root.
    """
    path = Path(output_dir) / STATE_FILENAME
    payload = {
        "last_action_window": last_action_window,
        "last_action_timestamp": timestamp,
        "window_seconds": _validate_window_seconds(window_seconds),
    }
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    except OSError as e:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            # When the parent path is not a directory (e.g. output_dir is
            # occupied by a regular file) cleanup also raises
            # NotADirectoryError; a cleanup failure must not mask the
            # original write OSError.
            pass
        raise ValueError(f"failed to write cross-cycle state file: {path}: {e}") from e
