"""数据加载工具."""

import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from autopilot.models import (
    BackendsConfig,
    ClusterSpec,
    DeploymentPlan,
    ModelSpec,
    ProfilesConfig,
    SloConfig,
    TelemetryRecord,
    TrafficRecord,
)


class InputLoadError(ValueError):
    """输入文件解析错误，携带文件与行号上下文."""


def _encoding_hint(path: Path) -> str:
    """识别常见的非 UTF-8 编码 BOM，给出可执行的修复建议.

    Windows 记事本的「Unicode」选项保存出来的就是 UTF-16LE（带 BOM）。这类文件
    解码失败时若只报 ``'utf-8' codec can't decode byte 0xff in position 0``，
    用户很难意识到是编码问题，更不知道要「另存为 UTF-8」。
    """
    try:
        head = path.read_bytes()[:4]
    except OSError:  # pragma: no cover - 读取头字节失败时不影响主错误
        return ""
    if head.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return "（文件看起来是 UTF-32 编码，请另存为 UTF-8）"
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "（文件看起来是 UTF-16 编码，请另存为 UTF-8）"
    return ""


def _parse_iso_epoch(timestamp: str) -> float:
    """把 ISO 时间戳解析为 Unix 秒（用于可靠的时序排序）.

    兼容末尾 'Z'、显式时区偏移与无时区（按 UTC 处理）。
    直接对 ISO 字符串做字典序排序在混用不同时区偏移时会得到错误顺序，
    因此这里统一按真实时刻排序。
    """
    ts = timestamp.replace("Z", "+00:00")
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def load_yaml(path: str | Path) -> dict:
    """加载 YAML 文件.

    读取失败（如把目录当作输入文件传入）时抛 ``InputLoadError``，CLI 才能给出
    清晰错误；否则会泄漏 ``IsADirectoryError``/裸 ``OSError`` traceback
    （``click.Path(exists=True)`` 允许目录通过校验）。

    统一用 ``utf-8-sig`` 读取：Windows 记事本/Excel 默认会给 UTF-8 文件加 BOM，
    与 JSONL 侧保持一致地容忍（纯 UTF-8 解码结果不受影响）。
    """
    path = Path(path)
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise InputLoadError(f"解析 YAML 失败: {path}: {e}") from e
    except UnicodeDecodeError as e:
        # 非 UTF-8 内容（如 GBK 编码、二进制垃圾）在读取阶段就会抛
        # UnicodeDecodeError，它不是 OSError 也不是 YAMLError，会以裸 traceback
        # 泄漏给用户。这里统一转成带路径的 InputLoadError。
        raise InputLoadError(
            f"文件不是合法 UTF-8 编码: {path}: {e}{_encoding_hint(path)}"
        ) from e
    except OSError as e:
        raise InputLoadError(f"无法读取文件: {path}: {e}") from e
    if data is None:
        raise InputLoadError(f"文件为空或内容为 null: {path}")
    if not isinstance(data, dict):
        raise InputLoadError(
            f"YAML 顶层应为映射(dict): {path} (实际 {type(data).__name__})"
        )
    return data


def load_jsonl(path: str | Path) -> list[dict]:
    """加载 JSONL 文件，坏行附带文件/行号报错.

    每一行必须解析为 JSON 对象(dict)。合法 JSON 但非对象（如 ``123``、
    ``"str"``、``[1,2]``）会在此处以清晰错误拒绝，而不是等到 ``**record``
    展开时抛 TypeError traceback。

    读取失败（如把目录当作输入文件传入）同样抛 ``InputLoadError``，
    避免泄漏 ``IsADirectoryError`` 等裸 ``OSError`` traceback。

    用 ``utf-8-sig`` 读取以容忍 UTF-8 BOM：此前用 ``utf-8`` 时，BOM 会留在首行
    开头导致第一行 JSON 解析失败（``Unexpected UTF-8 BOM``），而同样的文件作为
    YAML 却能正常加载——Windows 编辑器（记事本/Excel）默认写 BOM，这个不一致
    会让「看起来完全正常」的 telemetry/traffic 文件莫名报首行错误。
    """
    path = Path(path)
    records = []
    try:
        with open(path, encoding="utf-8-sig") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as e:
                    raise InputLoadError(
                        f"解析 JSONL 失败: {path}:{lineno}: {e.msg}"
                    ) from e
                if not isinstance(record, dict):
                    raise InputLoadError(
                        f"JSONL 每行应为对象(dict): {path}:{lineno} "
                        f"(实际 {type(record).__name__})"
                    )
                records.append(record)
    except UnicodeDecodeError as e:
        # 同 load_yaml：非 UTF-8 内容在逐行解码时抛 UnicodeDecodeError，
        # 必须转成带路径的 InputLoadError 而不是泄漏裸 traceback。
        raise InputLoadError(
            f"文件不是合法 UTF-8 编码: {path}: {e}{_encoding_hint(path)}"
        ) from e
    except OSError as e:
        raise InputLoadError(f"无法读取文件: {path}: {e}") from e
    return records


def load_model_spec(path: str | Path) -> ModelSpec:
    """加载模型 spec."""
    data = load_yaml(path)
    return ModelSpec(**data)


def load_cluster(path: str | Path) -> ClusterSpec:
    """加载集群配置."""
    data = load_yaml(path)
    return ClusterSpec(**data)


def load_backends(path: str | Path) -> BackendsConfig:
    """加载后端配置."""
    data = load_yaml(path)
    return BackendsConfig.from_dict(data)


def load_traffic(path: str | Path) -> list[TrafficRecord]:
    """加载流量数据."""
    records = load_jsonl(path)
    return [TrafficRecord(**r) for r in records]


def load_profiles(path: str | Path) -> ProfilesConfig:
    """加载运行画像."""
    data = load_yaml(path)
    return ProfilesConfig(**data)


def load_slo(path: str | Path) -> SloConfig:
    """加载 SLO 配置."""
    data = load_yaml(path)
    return SloConfig(**data)


def load_telemetry(path: str | Path) -> list[TelemetryRecord]:
    """加载 Telemetry 数据，按真实时刻升序排序.

    决策引擎的「连续窗口」与窗口序号推算都依赖时间顺序，
    这里统一按解析后的真实时刻排序（而非 ISO 字符串字典序），
    避免混用不同时区偏移时排序错误。
    """
    records = load_jsonl(path)
    telemetry = [TelemetryRecord(**r) for r in records]
    try:
        telemetry.sort(key=lambda t: _parse_iso_epoch(t.timestamp))
    except ValueError as e:
        raise InputLoadError(f"Telemetry 时间戳格式非法: {path}: {e}") from e
    return telemetry


def load_deployment_plan(path: str | Path) -> DeploymentPlan:
    """加载已有部署方案.

    plan 文件里会附带 ``slo_snapshot`` 键（供 reconcile 复用同源阈值），它不属于
    ``DeploymentPlan`` 字段，故在构造前先剔除。其余未知字段不再静默忽略：字段名
    拼写偏差会由 ``DeploymentPlan(extra="forbid")`` 在加载期拒绝，避免运维以为改了
    配置实则回退到默认值。
    """
    data = load_yaml(path)
    data.pop("slo_snapshot", None)
    return DeploymentPlan(**data)
