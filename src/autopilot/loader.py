"""数据加载工具."""

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ValidationError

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


M = TypeVar("M", bound=BaseModel)

# pydantic 的校验错误原文是英文，且末尾带 pydantic 文档链接。直接倒给用户既不知道
# 是哪个文件、也不知道是第几条记录，CLI 里还会和其它「Error: ...」风格不一致。
# 按 pydantic 的错误类型（而非英文 msg 前缀）翻译，并把 ctx 里的边界值带回消息：
# 越界时只说「Input should be greater than or equal to 0」等于不给可执行信息，
# 而「应大于等于 0」才让人直接知道该改哪个值。未覆盖的类型保留原文。
_VALIDATION_TYPE_HINTS: dict[str, str] = {
    "missing": "缺少必填字段",
    "extra_forbidden": "不支持的字段",
    "greater_than": "应大于 {gt}",
    "greater_than_equal": "应大于等于 {ge}",
    "less_than": "应小于 {lt}",
    "less_than_equal": "应小于等于 {le}",
    "string_too_short": "长度不能少于 {min_length}",
    "string_too_long": "长度不能超过 {max_length}",
    "int_parsing": "应为整数（无法解析）",
    "int_type": "应为整数",
    "float_parsing": "应为数字（无法解析）",
    "float_type": "应为数字",
    "bool_parsing": "应为布尔值",
    "bool_type": "应为布尔值",
    "string_type": "应为字符串",
    "list_type": "应为列表",
    "dict_type": "应为映射/对象",
    "model_type": "应为映射/对象: {class_name}",
    "literal_error": "取值必须是 {expected} 之一",
    "enum": "取值必须是 {expected} 之一",
    "finite_number": "应为有限数值（不接受 NaN/Inf）",
    "invalid_key": "键必须是字符串（YAML 里 1:、true: 会解析成非字符串键）",
}

# 自定义校验器（field_validator）抛的 ValueError，pydantic 会加上英文前缀
_VALUE_ERROR_PREFIX = "Value error, "


def _format_validation_error(error: ValidationError, limit: int = 3) -> str:
    """把 pydantic 校验错误压成一行：``字段: 原因; ...``（最多列 limit 条）."""
    items = error.errors()
    parts = [f"{_error_loc(item)}: {_translate_error(item)}" for item in items[:limit]]
    if len(items) > limit:
        parts.append(f"...（共 {len(items)} 处字段错误）")
    return "; ".join(parts)


def _error_loc(item: Mapping[str, Any]) -> str:
    return ".".join(str(p) for p in item["loc"]) or "<root>"


class _CtxView(dict[str, Any]):
    """ctx 视图：模板里出现但 ctx 未提供的占位符渲染为空，不抛 KeyError."""

    def __missing__(self, key: str) -> str:
        return ""


def _translate_error(item: Mapping[str, Any]) -> str:
    """按错误类型把原因译成中文；未覆盖的类型保留 pydantic 原文."""
    msg: str = item.get("msg", "")
    template = _VALIDATION_TYPE_HINTS.get(item.get("type", ""))
    if template is not None:
        return template.format_map(_CtxView(item.get("ctx") or {}))
    if msg.startswith(_VALUE_ERROR_PREFIX):
        # 自定义校验器的中文原因不该被英文前缀包着
        return msg[len(_VALUE_ERROR_PREFIX) :]
    return msg


def _validate_model(
    model: type[M],
    data: dict,
    path: str | Path,
    kind: str,
    lineno: int | None = None,
) -> M:
    """构造校验模型，失败时抛带文件（与行号）的 InputLoadError.

    直接调用 ``Model(**data)`` 会让 ``ValidationError`` 冒到 CLI，输出是
    「Field required [type=missing, input_value=...] + pydantic 文档链接」的一坨，
    既没有文件名也没有行号（telemetry/traffic 有上千行时无从定位）。
    另外 YAML 顶层出现非字符串键（如 ``1:``、``true:``）时，``**data`` 解包会在
    进入 pydantic 之前抛 TypeError（keywords must be strings），CLI 只捕获
    RuntimeError/ValueError 会泄漏裸 traceback；``model_validate`` 直接接收 dict，
    由 pydantic 把这些键作为不支持的字段报进 ValidationError。
    """
    try:
        return model.model_validate(data)
    except ValidationError as e:
        where = f"{path}:{lineno}" if lineno is not None else f"{path}"
        raise InputLoadError(
            f"{kind} 字段校验失败: {where}: {_format_validation_error(e)}"
        ) from e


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


def _walk_yaml_node(
    node: yaml.Node,
    loader: yaml.SafeLoader,
    prefix: str = "",
    visited: set[int] | None = None,
) -> list[str]:
    """遍历映射与序列节点，收集其下所有映射的重复键.

    序列（YAML 列表）节点必须显式下钻——如 backends.yaml ``gpu_pool:`` 下的
    池映射经列表包一层，直接在映射递归里只会对 value_node 判断 MappingNode，
    序列项内的嵌套映射会被漏检。

    ``visited`` 记录已遍历节点的 id：``yaml.compose`` 会把别名解析为同一个节点
    对象，自引用别名（``a: &x [*x]``）会让递归无限展开并抛 RecursionError，
    多层别名复用时也会指数级重复遍历；同一节点的重复键在首次遍历已能查出。
    """
    if visited is None:
        visited = set()
    node_id = id(node)
    if node_id in visited:
        return []
    visited.add(node_id)
    if isinstance(node, yaml.MappingNode):
        return _duplicate_yaml_keys(node, loader, prefix, visited)
    if isinstance(node, yaml.SequenceNode):
        return [
            d
            for item in node.value
            for d in _walk_yaml_node(item, loader, prefix, visited)
        ]
    return []


def _resolved_yaml_key(loader: yaml.SafeLoader, key_node: yaml.Node) -> object:
    """按 safe_load 的实际语义解析键，用于判断两个键是否会落到同一个 dict 槽.

    只比较原始文本会把 ``1`` 与 ``"1"`` 误判为重复（它们在 Python 里是两个
    不同的键），又漏掉 ``true``/``True``、``null``/``~``、``1``/``1.0`` 这类
    写法不同但 safe_load 后相等、会被静默覆盖的键。
    """
    if isinstance(key_node, yaml.ScalarNode):
        try:
            return loader.construct_object(key_node)
        except yaml.YAMLError:
            # 未知/自定义标签留给随后的 safe_load 报带路径的错误
            return key_node.value
    return str(key_node.value)


def _duplicate_yaml_keys(
    node: yaml.Node,
    loader: yaml.SafeLoader,
    prefix: str = "",
    visited: set[int] | None = None,
) -> list[str]:
    """递归收集 YAML 映射节点里的重复键（PyYAML safe_load 静默取最后一个值）.

    运维复制粘贴配置块时常见同文件重复键：静默 last-wins 会让第一个值被无提示
    地丢弃，与仓库「拒绝静默回退」哲学冲突，故在 safe_load 之前用节点树显式检测。
    """
    seen: set[object] = set()
    dups: list[str] = []
    for key_node, value_node in node.value:
        key = _resolved_yaml_key(loader, key_node)
        display = str(key_node.value)
        if key in seen:
            dups.append(f"{prefix}{display}")
        seen.add(key)
        child_prefix = f"{prefix}{display}."
        dups.extend(_walk_yaml_node(key_node, loader, child_prefix, visited))
        dups.extend(_walk_yaml_node(value_node, loader, child_prefix, visited))
    return dups


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """json.loads 的 object_pairs_hook：JSON 行内重复键显式拒绝.

    json.loads 对重复键静默 last-wins（Python dict 语义），与 YAML 侧的
    ``_duplicate_yaml_keys`` 同源问题：重复键是配置/数据错误，静默覆盖
    违反「拒绝静默回退」哲学。
    """
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"重复键: {key}")
        result[key] = value
    return result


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
        text = path.read_text(encoding="utf-8-sig")
        node = yaml.compose(text)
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
    if node is None or node.tag == "tag:yaml.org,2002:null":
        raise InputLoadError(f"文件为空或内容为 null: {path}")
    if not isinstance(node, yaml.MappingNode):
        raise InputLoadError(
            f"YAML 顶层应为映射(dict): {path} (实际 {type(node).__name__})"
        )
    try:
        dups = _walk_yaml_node(node, yaml.SafeLoader(""))
    except (yaml.YAMLError, ValueError) as e:
        # 构造阶段除 ConstructorError 外，非法日期/显式 !!int 等标量解析会抛
        # ValueError（如 2024-13-45）；不包装会丢失文件路径与 YAML 上下文。
        raise InputLoadError(f"解析 YAML 失败: {path}: {e}") from e
    if dups:
        shown = "、".join(dups[:3])
        extra = f"（共 {len(dups)} 处）" if len(dups) > 3 else ""
        raise InputLoadError(
            f"YAML 存在重复键: {path}: {shown}{extra}；PyYAML 会静默取最后一个值，请删除重复项"
        )
    try:
        data = yaml.safe_load(text)
    except (yaml.YAMLError, ValueError) as e:
        # compose 阶段只做语法解析；未知/自定义标签（如 ``!custom``）要到
        # safe_load 的 constructor 阶段才会抛 ConstructorError（同属 YAMLError），
        # 非法日期等标量构造会抛 ValueError，不在这里包装会泄漏裸 traceback。
        raise InputLoadError(f"解析 YAML 失败: {path}: {e}") from e
    # 顶层是 MappingNode 不等于构造结果是 dict：``!!set`` 的节点也是 MappingNode，
    # safe_load 返回 set；此前用 assert，畸形输入会以裸 AssertionError 泄漏，
    # 而不是带路径的 InputLoadError。
    if not isinstance(data, dict):
        raise InputLoadError(
            f"YAML 顶层应为映射(dict): {path} (实际 {type(data).__name__})"
        )
    return data


def _iter_jsonl(path: str | Path) -> list[tuple[int, dict]]:
    """加载 JSONL 文件，返回 ``(行号, 记录)``，坏行附带文件/行号报错."""
    path = Path(path)
    records: list[tuple[int, dict]] = []
    try:
        with open(path, encoding="utf-8-sig") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line, object_pairs_hook=_reject_dup_keys)
                except json.JSONDecodeError as e:
                    raise InputLoadError(
                        f"解析 JSONL 失败: {path}:{lineno}: {e.msg}"
                    ) from e
                except ValueError as e:
                    # object_pairs_hook 抛出的重复键错误
                    raise InputLoadError(
                        f"解析 JSONL 失败: {path}:{lineno}: {e}"
                    ) from e
                if not isinstance(record, dict):
                    raise InputLoadError(
                        f"JSONL 每行应为对象(dict): {path}:{lineno} "
                        f"(实际 {type(record).__name__})"
                    )
                records.append((lineno, record))
    except UnicodeDecodeError as e:
        # 同 load_yaml：非 UTF-8 内容在逐行解码时抛 UnicodeDecodeError，
        # 必须转成带路径的 InputLoadError 而不是泄漏裸 traceback。
        raise InputLoadError(
            f"文件不是合法 UTF-8 编码: {path}: {e}{_encoding_hint(path)}"
        ) from e
    except OSError as e:
        raise InputLoadError(f"无法读取文件: {path}: {e}") from e
    return records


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
    return [record for _, record in _iter_jsonl(path)]


def load_model_spec(path: str | Path) -> ModelSpec:
    """加载模型 spec."""
    data = load_yaml(path)
    return _validate_model(ModelSpec, data, path, "模型配置")


def load_cluster(path: str | Path) -> ClusterSpec:
    """加载集群配置."""
    data = load_yaml(path)
    return _validate_model(ClusterSpec, data, path, "集群配置")


def load_backends(path: str | Path) -> BackendsConfig:
    """加载后端配置."""
    data = load_yaml(path)
    try:
        return BackendsConfig.from_dict(data)
    except ValidationError as e:
        raise InputLoadError(
            f"后端配置 字段校验失败: {path}: {_format_validation_error(e)}"
        ) from e
    except ValueError as e:
        # 结构错误（未知顶层键、backends 非映射/为空、backend spec 非映射、
        # 显式 name 与映射键不一致）由 from_dict 抛裸 ValueError，消息里写死
        # "backends.yaml"；不包装会丢失真实 --backends 路径，与其余 loader
        # 统一通过 InputLoadError 携带路径的约定不一致。
        raise InputLoadError(f"后端配置 字段校验失败: {path}: {e}") from e


def load_traffic(path: str | Path) -> list[TrafficRecord]:
    """加载流量数据（逐条校验，错误带文件行号）."""
    return [
        _validate_model(TrafficRecord, record, path, "流量数据", lineno)
        for lineno, record in _iter_jsonl(path)
    ]


def load_profiles(path: str | Path) -> ProfilesConfig:
    """加载运行画像."""
    data = load_yaml(path)
    return _validate_model(ProfilesConfig, data, path, "运行画像")


def load_slo(path: str | Path) -> SloConfig:
    """加载 SLO 配置."""
    data = load_yaml(path)
    return _validate_model(SloConfig, data, path, "SLO 配置")


def load_telemetry(path: str | Path) -> list[TelemetryRecord]:
    """加载 Telemetry 数据，按真实时刻升序排序.

    逐条校验并带上文件行号：一份按窗口采样的 telemetry 动辄上千行，
    只报「Field required」而不说是第几行时无从定位。时间戳的 ISO 格式由
    ``TelemetryRecord`` 在校验器里保证，故此处排序不会再遇到解析失败。

    决策引擎的「连续窗口」与窗口序号推算都依赖时间顺序，
    这里统一按解析后的真实时刻排序（而非 ISO 字符串字典序），
    避免混用不同时区偏移时排序错误。
    """
    telemetry = [
        _validate_model(TelemetryRecord, record, path, "Telemetry 数据", lineno)
        for lineno, record in _iter_jsonl(path)
    ]
    telemetry.sort(key=lambda t: _parse_iso_epoch(t.timestamp))
    return telemetry


def load_deployment_plan(path: str | Path) -> DeploymentPlan:
    """加载已有部署方案.

    plan 文件里会附带 ``slo_snapshot`` / ``slo_assumed_constraints`` 键（供 reconcile
    复用同源阈值，并说明其中哪些其实是内置默认），它们不属于 ``DeploymentPlan``
    字段，故在构造前先剔除。其余未知字段不再静默忽略：字段名拼写偏差会由
    ``DeploymentPlan(extra="forbid")`` 在加载期拒绝，避免运维以为改了配置实则回退到
    默认值。
    """
    data = load_yaml(path)
    data.pop("slo_snapshot", None)
    data.pop("slo_assumed_constraints", None)
    return _validate_model(DeploymentPlan, data, path, "部署方案")
