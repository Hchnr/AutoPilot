"""Reproducibility metadata for simulator runs and externally collected results."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def source_fingerprint(root: Path = ROOT) -> str:
    """Hash the code and project configuration that influence the benchmark."""
    paths = sorted(
        [*root.glob("scripts/*.py"), *root.glob("src/autopilot/**/*.py"), root / "pyproject.toml"],
        key=lambda path: path.relative_to(root).as_posix(),
    )
    digest = hashlib.sha256()
    for path in paths:
        relative = path.relative_to(root).as_posix().encode()
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def code_provenance(root: Path = ROOT) -> dict[str, object]:
    """Describe the executing code and runtime, including uncommitted edits."""
    commit = None
    dirty = None
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True,
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "source_sha256": source_fingerprint(root),
        "git_commit": commit,
        "tracked_changes_present": dirty,
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": sys.platform,
        "machine": platform.machine(),
    }
