"""Reconcile 跨周期状态持久化.

每次 reconcile 调用原本是无状态的，导致 SafeguardEngine 的 cooldown 永远不生效。
这里把「上次操作发生在哪个窗口」持久化到输出目录，使跨周期冷却成为可能。

窗口以固定 5 分钟（300 秒）为粒度，用 Unix 时间戳换算成整数窗口序号，
与 Telemetry 窗口语义一致。
"""

import json
from datetime import UTC, datetime
from pathlib import Path

WINDOW_SECONDS = 300
STATE_FILENAME = "reconcile_state.json"


def window_index(timestamp: str) -> int:
    """把 ISO 时间戳换算为 5 分钟窗口序号."""
    ts = timestamp.replace("Z", "+00:00")
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp()) // WINDOW_SECONDS


def load_last_action_window(output_dir: str | Path) -> int | None:
    """读取上次操作所在窗口序号；无状态文件或内容非法时返回 None.

    状态文件可能被外部编辑/损坏（非 dict、字段非数值等），
    任何无法解析的情况都应视为「无历史状态」而优雅降级，
    而不是让 reconcile 以 traceback 崩溃。
    """
    path = Path(output_dir) / STATE_FILENAME
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    except UnicodeDecodeError:
        # 状态文件被外部写坏成非 UTF-8（断电截断、其他工具按别的编码写回）
        # 时，read_text 会抛 UnicodeDecodeError。按 docstring 的承诺视为无历史
        # 状态，而不是让 reconcile 以裸 traceback 崩溃。
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("last_action_window")
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def save_last_action_window(
    output_dir: str | Path, last_action_window: int, timestamp: str
) -> None:
    """记录本次操作所在窗口序号（原子写入）.

    写入失败时转为 ``ValueError``，CLI 才能给出清晰错误：状态文件路径若被
    外部创建为目录（或目录不可写），``replace`` 会抛 ``IsADirectoryError``/
    ``PermissionError`` 裸 traceback 而非友好提示。此处与 orchestrator 的
    原子写入保持一致的错误处理口径。
    """
    path = Path(output_dir) / STATE_FILENAME
    payload = {
        "last_action_window": last_action_window,
        "last_action_timestamp": timestamp,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    except OSError as e:
        raise ValueError(f"写入跨周期状态文件失败: {path}: {e}") from e
