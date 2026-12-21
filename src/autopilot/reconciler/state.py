"""Reconcile 跨周期状态持久化.

每次 reconcile 调用原本是无状态的，导致 SafeguardEngine 的 cooldown 永远不生效。
这里把「上次操作发生在哪个窗口」持久化到输出目录，使跨周期冷却成为可能。

窗口以固定 5 分钟（300 秒）为粒度，用 Unix 时间戳换算成整数窗口序号，
与 Telemetry 窗口语义一致。
"""

import json
import os
from dataclasses import dataclass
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


#: 状态文件存在但读不出可用窗口时的丢弃原因，取值会写进产物供运维复核。
#: 「无状态文件」是首次运行的正常情况，没有原因；文件存在却解析不出窗口说明
#: 它被截断/改写，丢掉的是防震荡历史，必须让产物说出这一点。
STATE_IGNORED_UNREADABLE = "unreadable"
STATE_IGNORED_DUPLICATE_KEY = "duplicate_key"
STATE_IGNORED_NOT_A_DICT = "not_a_dict"
STATE_IGNORED_MISSING_FIELD = "missing_field"
STATE_IGNORED_INVALID_WINDOW = "invalid_window"


class _DuplicateKeyError(ValueError):
    """状态 JSON 出现重复键（json.loads 默认静默取最后一个值）."""


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"重复键: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class StateSnapshot:
    """一次状态读取的结果：可用窗口序号 + 丢弃原因（正常/无文件时为 None）."""

    last_action_window: int | None = None
    ignored_reason: str | None = None


def load_state(output_dir: str | Path) -> StateSnapshot:
    """读取跨周期状态，并区分「没有历史」与「历史读不出来」.

    ``load_last_action_window`` 把两种情况都折叠成 ``None``，调用方无法告知产物
    「冷却历史被丢弃了」。而状态文件被外部写坏（断电截断、其他工具按别的编码写回、
    字段被改成字符串）恰恰是**最需要报警**的场景：冷却期在本轮不生效，上一次刚做
    过的扩容可能被立即重复执行，产物却看起来像「从未有过操作」——与
    ``future_window`` 那条已经显式披露的路径自相矛盾。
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
    # int(value) 会把 "12345"、12345.7、True/False 都悄悄转成整数：文档里「字段被
    # 改成字符串/改类型」本应触发告警，静默接受会让被篡改的冷却历史看似有效
    # （布尔 false→0 还会让冷却期直接失效）。JSON 整数解析出来就是 int，
    # 无需宽进；不符合就按 invalid_window 丢弃并披露。
    if isinstance(value, bool) or not isinstance(value, int):
        return StateSnapshot(ignored_reason=STATE_IGNORED_INVALID_WINDOW)
    return StateSnapshot(last_action_window=value)


def load_last_action_window(output_dir: str | Path) -> int | None:
    """读取上次操作所在窗口序号；无状态文件或内容非法时返回 None.

    状态文件可能被外部编辑/损坏（非 dict、字段非数值等），
    任何无法解析的情况都应视为「无历史状态」而优雅降级，
    而不是让 reconcile 以 traceback 崩溃。需要区分「没有历史」与「历史损坏」时
    用 :func:`load_state`（``load_state`` 是唯一实现，这里只是取值便捷入口）。
    """
    return load_state(output_dir).last_action_window


def save_last_action_window(
    output_dir: str | Path, last_action_window: int, timestamp: str
) -> None:
    """记录本次操作所在窗口序号（原子写入）.

    写入失败时转为 ``ValueError``，CLI 才能给出清晰错误：状态文件路径若被
    外部创建为目录（或目录不可写），``replace`` 会抛 ``IsADirectoryError``/
    ``PermissionError`` 裸 traceback 而非友好提示。此处与 orchestrator 的
    原子写入保持一致的错误处理口径。
    临时文件名带上进程号：若多个 reconcile 进程写同一目录，共享的固定
    ``.tmp`` 路径会让先完成的 ``replace`` 把另一进程的临时文件移走，
    后者随即报 ENOENT 写入失败；唯一文件名从根上消除这一竞态。
    """
    path = Path(output_dir) / STATE_FILENAME
    payload = {
        "last_action_window": last_action_window,
        "last_action_timestamp": timestamp,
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
            # 父路径不是目录（如 output_dir 被普通文件占用）时清理也会抛
            # NotADirectoryError；清理失败不得掩盖原始的写入 OSError。
            pass
        raise ValueError(f"写入跨周期状态文件失败: {path}: {e}") from e
