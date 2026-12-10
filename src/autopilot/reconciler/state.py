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
    """记录本次操作所在窗口序号（原子写入）."""
    path = Path(output_dir) / STATE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "last_action_window": last_action_window,
        "last_action_timestamp": timestamp,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
