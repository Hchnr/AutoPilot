"""Data loading utilities."""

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
    """Input file parsing error, carrying file and line number context."""


M = TypeVar("M", bound=BaseModel)

# Pydantic's raw validation error messages end with a link to the pydantic
# docs. Handing them to the user directly tells them neither which file nor
# which record failed, and the style would be inconsistent with other
# "Error: ..." output in the CLI. Errors are translated by pydantic's error
# type (not the English msg prefix), and boundary values from ctx are folded
# back into the message: on an out-of-range value, saying only "Input should
# be greater than or equal to 0" gives no actionable information, whereas
# "should be greater than or equal to 0" tells the user exactly which value
# to change. Types not covered here keep the original text.
_VALIDATION_TYPE_HINTS: dict[str, str] = {
    "missing": "missing required field",
    "extra_forbidden": "unsupported field",
    "greater_than": "should be greater than {gt}",
    "greater_than_equal": "should be greater than or equal to {ge}",
    "less_than": "should be less than {lt}",
    "less_than_equal": "should be less than or equal to {le}",
    "string_too_short": "length must not be less than {min_length}",
    "string_too_long": "length must not exceed {max_length}",
    "int_parsing": "expected an integer (unparseable)",
    "int_type": "expected an integer",
    "float_parsing": "expected a number (unparseable)",
    "float_type": "expected a number",
    "bool_parsing": "expected a boolean",
    "bool_type": "expected a boolean",
    "string_type": "expected a string",
    "list_type": "expected a list",
    "dict_type": "expected a mapping/object",
    "model_type": "expected a mapping/object: {class_name}",
    "literal_error": "value must be one of {expected}",
    "enum": "value must be one of {expected}",
    "finite_number": "expected a finite number (NaN/Inf not accepted)",
    "invalid_key": "keys must be strings (in YAML, 1: and true: parse as non-string keys)",
}

# ValueErrors raised by custom validators (field_validator) get an English
# prefix added by pydantic
_VALUE_ERROR_PREFIX = "Value error, "


def _format_validation_error(error: ValidationError, limit: int = 3) -> str:
    """Compress a pydantic validation error into one line:
    ``field: reason; ...`` (at most `limit` entries)."""
    items = error.errors()
    parts = [f"{_error_loc(item)}: {_translate_error(item)}" for item in items[:limit]]
    if len(items) > limit:
        parts.append(f"... ({len(items)} field errors in total)")
    return "; ".join(parts)


def _error_loc(item: Mapping[str, Any]) -> str:
    return ".".join(str(p) for p in item["loc"]) or "<root>"


class _CtxView(dict[str, Any]):
    """ctx view: placeholders referenced by a template but absent from ctx
    render as empty instead of raising KeyError."""

    def __missing__(self, key: str) -> str:
        return ""


def _translate_error(item: Mapping[str, Any]) -> str:
    """Translate the reason by error type; uncovered types keep pydantic's
    original text."""
    msg: str = item.get("msg", "")
    template = _VALIDATION_TYPE_HINTS.get(item.get("type", ""))
    if template is not None:
        return template.format_map(_CtxView(item.get("ctx") or {}))
    if msg.startswith(_VALUE_ERROR_PREFIX):
        # Reasons from custom validators should not be wrapped in the English prefix
        return msg[len(_VALUE_ERROR_PREFIX) :]
    return msg


def _validate_model(
    model: type[M],
    data: dict,
    path: str | Path,
    kind: str,
    lineno: int | None = None,
) -> M:
    """Construct and validate the model, raising an InputLoadError carrying
    the file (and line number) on failure.

    Calling ``Model(**data)`` directly lets ``ValidationError`` bubble up to
    the CLI, producing a blob like "Field required [type=missing,
    input_value=...] + pydantic doc link" with neither a file name nor a line
    number (impossible to locate among thousands of telemetry/traffic lines).
    Also, when the YAML top level has non-string keys (e.g. ``1:``,
    ``true:``), ``**data`` unpacking raises TypeError before pydantic is even
    reached ("keywords must be strings"); the CLI only catches
    RuntimeError/ValueError and would leak a bare traceback.
    ``model_validate`` takes the dict directly, letting pydantic report those
    keys as unsupported fields within the ValidationError.
    """
    try:
        return model.model_validate(data)
    except ValidationError as e:
        where = f"{path}:{lineno}" if lineno is not None else f"{path}"
        raise InputLoadError(
            f"{kind} field validation failed: {where}: {_format_validation_error(e)}"
        ) from e


def _encoding_hint(path: Path) -> str:
    """Detect common non-UTF-8 BOM encodings and give an actionable fix.

    Windows Notepad's "Unicode" option saves UTF-16LE (with BOM). If such a
    file only reports ``'utf-8' codec can't decode byte 0xff in position 0``
    on decode failure, users can hardly tell it is an encoding issue, let
    alone that they should "save as UTF-8".
    """
    try:
        head = path.read_bytes()[:4]
    except OSError:  # pragma: no cover - failing to read the header does not affect the main error
        return ""
    if head.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return " (the file looks like UTF-32 encoded; please save it as UTF-8)"
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return " (the file looks like UTF-16 encoded; please save it as UTF-8)"
    return ""


def _parse_iso_epoch(timestamp: str) -> float:
    """Parse an ISO timestamp into Unix seconds (for reliable chronological
    sorting).

    Tolerates a trailing 'Z', explicit timezone offsets, and no timezone
    (treated as UTC). Lexicographic sorting of ISO strings yields wrong
    order when different timezone offsets are mixed, so sorting is done by
    the actual point in time here.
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
    """Walk mapping and sequence nodes, collecting duplicate keys in all
    mappings beneath them.

    Sequence (YAML list) nodes must be descended into explicitly — e.g. the
    pool mappings under ``gpu_pool:`` in backends.yaml are wrapped in a list;
    only checking value_node for MappingNode in the mapping recursion would
    miss nested mappings inside sequence items.

    ``visited`` records the ids of visited nodes: ``yaml.compose`` resolves
    aliases to the same node object, so self-referencing aliases
    (``a: &x [*x]``) would expand the recursion indefinitely and raise
    RecursionError, and multi-level alias reuse would be traversed
    exponentially; duplicates of the same node are already found on the
    first visit.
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
    """Resolve a key with the actual semantics of safe_load, to decide whether
    two keys would land in the same dict slot.

    Comparing raw text would falsely flag ``1`` and ``"1"`` as duplicates
    (they are two distinct keys in Python), while missing keys like
    ``true``/``True``, ``null``/``~``, ``1``/``1.0`` that differ in text but
    are equal after safe_load and would be silently overwritten.
    """
    if isinstance(key_node, yaml.ScalarNode):
        try:
            return loader.construct_object(key_node)
        except yaml.YAMLError:
            # Unknown/custom tags are left for the subsequent safe_load to
            # report with a path
            return key_node.value
    return str(key_node.value)


def _duplicate_yaml_keys(
    node: yaml.Node,
    loader: yaml.SafeLoader,
    prefix: str = "",
    visited: set[int] | None = None,
) -> list[str]:
    """Recursively collect duplicate keys in a YAML mapping node (PyYAML's
    safe_load silently keeps the last value).

    Duplicate keys in the same file are common when operators copy-paste
    config blocks: silent last-wins drops the first value without notice,
    conflicting with the repository's "no silent fallback" philosophy, so
    they are explicitly detected via the node tree before safe_load.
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
    """object_pairs_hook for json.loads: explicitly reject duplicate keys
    within a JSON line.

    json.loads silently applies last-wins to duplicate keys (Python dict
    semantics) — the same problem as ``_duplicate_yaml_keys`` on the YAML
    side: duplicate keys are a config/data error, and silent overwriting
    violates the "no silent fallback" philosophy.
    """
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def load_yaml(path: str | Path) -> dict:
    """Load a YAML file.

    Read failures (e.g. passing a directory as the input file) raise
    ``InputLoadError`` so the CLI can give a clear error; otherwise an
    ``IsADirectoryError``/bare ``OSError`` traceback would leak (the
    ``click.Path(exists=True)`` validation lets directories through).

    Files are read with ``utf-8-sig`` uniformly: Windows Notepad/Excel add a
    BOM to UTF-8 files by default, and this tolerates it consistently with
    the JSONL side (pure UTF-8 decoding results are unaffected).
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        # Non-UTF-8 content (e.g. GBK-encoded, binary garbage) raises
        # UnicodeDecodeError at read time; it is neither OSError nor
        # YAMLError and would leak a bare traceback to the user. Here it is
        # uniformly converted into an InputLoadError with the path.
        raise InputLoadError(
            f"file is not valid UTF-8: {path}: {e}{_encoding_hint(path)}"
        ) from e
    except OSError as e:
        raise InputLoadError(f"cannot read file: {path}: {e}") from e
    return _parse_yaml(text, path)


def _parse_yaml(text: str, path: Path) -> dict:
    try:
        node = yaml.compose(text)
    except yaml.YAMLError as e:
        raise InputLoadError(f"failed to parse YAML: {path}: {e}") from e
    if node is None or node.tag == "tag:yaml.org,2002:null":
        raise InputLoadError(f"file is empty or content is null: {path}")
    if not isinstance(node, yaml.MappingNode):
        raise InputLoadError(
            f"YAML top level must be a mapping (dict): {path} (got {type(node).__name__})"
        )
    try:
        dups = _walk_yaml_node(node, yaml.SafeLoader(""))
    except (yaml.YAMLError, ValueError) as e:
        # In the construction phase, besides ConstructorError, invalid
        # dates/explicit !!int and other scalar parsing raise ValueError
        # (e.g. 2024-13-45); without wrapping, the file path and YAML context
        # are lost.
        raise InputLoadError(f"failed to parse YAML: {path}: {e}") from e
    if dups:
        shown = ", ".join(dups[:3])
        extra = f" ({len(dups)} in total)" if len(dups) > 3 else ""
        raise InputLoadError(
            f"YAML has duplicate keys: {path}: {shown}{extra}; PyYAML silently keeps"
            " the last value, please remove the duplicates"
        )
    try:
        data = yaml.safe_load(text)
    except (yaml.YAMLError, ValueError) as e:
        # The compose phase only does syntax parsing; unknown/custom tags
        # (e.g. ``!custom``) only raise ConstructorError in safe_load's
        # constructor phase (also a YAMLError), and constructing invalid dates
        # and similar scalars raises ValueError; without wrapping here, a bare
        # traceback would leak.
        raise InputLoadError(f"failed to parse YAML: {path}: {e}") from e
    # The top level being a MappingNode does not mean the constructed result
    # is a dict: ``!!set`` nodes are MappingNode too, and safe_load returns a
    # set; an assert was used previously, so malformed input leaked a bare
    # AssertionError instead of an InputLoadError with the path.
    if not isinstance(data, dict):
        raise InputLoadError(
            f"YAML top level must be a mapping (dict): {path} (got {type(data).__name__})"
        )
    return data


def _iter_jsonl(path: str | Path) -> list[tuple[int, dict]]:
    """Load a JSONL file, returning ``(line number, record)``; bad lines
    report errors with file/line numbers."""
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
                        f"failed to parse JSONL: {path}:{lineno}: {e.msg}"
                    ) from e
                except ValueError as e:
                    # Duplicate-key error raised by object_pairs_hook
                    raise InputLoadError(
                        f"failed to parse JSONL: {path}:{lineno}: {e}"
                    ) from e
                if not isinstance(record, dict):
                    raise InputLoadError(
                        f"each JSONL line must be an object (dict): {path}:{lineno} "
                        f"(got {type(record).__name__})"
                    )
                records.append((lineno, record))
    except UnicodeDecodeError as e:
        # Same as load_yaml: non-UTF-8 content raises UnicodeDecodeError while
        # decoding line by line; it must be converted to an InputLoadError
        # with the path rather than leaking a bare traceback.
        raise InputLoadError(
            f"file is not valid UTF-8: {path}: {e}{_encoding_hint(path)}"
        ) from e
    except OSError as e:
        raise InputLoadError(f"cannot read file: {path}: {e}") from e
    return records


def load_jsonl(path: str | Path) -> list[dict]:
    """Load a JSONL file; bad lines report errors with file/line numbers.

    Every line must parse to a JSON object (dict). Valid JSON that is not an
    object (e.g. ``123``, ``"str"``, ``[1,2]``) is rejected here with a clear
    error instead of raising a TypeError traceback when ``**record`` is
    expanded later.

    Read failures (e.g. passing a directory as the input file) likewise raise
    ``InputLoadError``, avoiding leaking bare ``IsADirectoryError`` and other
    ``OSError`` tracebacks.

    Files are read with ``utf-8-sig`` to tolerate a UTF-8 BOM: previously
    with ``utf-8``, a BOM would remain at the start of the first line and
    make the first JSON line fail to parse (``Unexpected UTF-8 BOM``), while
    the same file loaded fine as YAML — Windows editors (Notepad/Excel) write
    a BOM by default, and this inconsistency would make "perfectly normal"
    telemetry/traffic files fail inexplicably on the first line.
    """
    return [record for _, record in _iter_jsonl(path)]


def load_model_spec(path: str | Path) -> ModelSpec:
    """Load the model spec."""
    data = load_yaml(path)
    return _validate_model(ModelSpec, data, path, "model config")


def load_cluster(path: str | Path) -> ClusterSpec:
    """Load the cluster config."""
    data = load_yaml(path)
    return _validate_model(ClusterSpec, data, path, "cluster config")


def load_backends(path: str | Path) -> BackendsConfig:
    """Load the backend config."""
    data = load_yaml(path)
    try:
        return BackendsConfig.from_dict(data)
    except ValidationError as e:
        raise InputLoadError(
            f"backend config field validation failed: {path}: {_format_validation_error(e)}"
        ) from e
    except ValueError as e:
        # Structural errors (unknown top-level keys, backends not a
        # mapping/empty, a backend spec not a mapping, explicit name
        # inconsistent with the mapping key) are raised by from_dict as bare
        # ValueErrors whose messages hardcode "backends.yaml"; without
        # wrapping, the real --backends path is lost, inconsistent with the
        # other loaders' convention of carrying the path via InputLoadError.
        raise InputLoadError(f"backend config field validation failed: {path}: {e}") from e


def load_traffic(path: str | Path) -> list[TrafficRecord]:
    """Load traffic data (validated record by record, errors carry file line
    numbers)."""
    return [
        _validate_model(TrafficRecord, record, path, "traffic data", lineno)
        for lineno, record in _iter_jsonl(path)
    ]


def load_profiles(path: str | Path) -> ProfilesConfig:
    """Load runtime profiles."""
    data = load_yaml(path)
    return _validate_model(ProfilesConfig, data, path, "runtime profile")


def load_slo(path: str | Path) -> SloConfig:
    """Load the SLO config."""
    data = load_yaml(path)
    return _validate_model(SloConfig, data, path, "SLO config")


def load_telemetry(path: str | Path) -> list[TelemetryRecord]:
    """Load telemetry data, sorted ascending by the actual point in time.

    Records are validated one by one with file line numbers: a
    window-sampled telemetry file easily has thousands of lines, and
    reporting only "Field required" without saying which line makes
    locating impossible. The timestamp's ISO format is guaranteed by
    ``TelemetryRecord``'s validator, so sorting here will not encounter
    parse failures.

    The decision engine's "consecutive windows" logic and window index
    computation both rely on the time order, so sorting is done by the
    parsed actual point in time (not the lexicographic order of ISO
    strings), avoiding wrong order when different timezone offsets are
    mixed.
    """
    telemetry = [
        _validate_model(TelemetryRecord, record, path, "telemetry data", lineno)
        for lineno, record in _iter_jsonl(path)
    ]
    telemetry.sort(key=lambda t: _parse_iso_epoch(t.timestamp))
    return telemetry


def load_deployment_plan(path: str | Path) -> DeploymentPlan:
    """Load an existing deployment plan.

    Plan files carry extra ``slo_snapshot`` / ``slo_assumed_constraints``
    keys (so reconcile can reuse the same-source thresholds and reveal which
    of them are actually built-in defaults); they are not ``DeploymentPlan``
    fields, so they are stripped before construction. Other unknown fields
    are no longer silently ignored: field-name typos are rejected at load
    time by ``DeploymentPlan(extra="forbid")``, preventing the operator from
    believing the config changed while it actually fell back to defaults.
    """
    return validate_deployment_plan(load_yaml(path), path)


def validate_deployment_plan(data: dict, path: str | Path) -> DeploymentPlan:
    """Validate the deployment model without modifying the on-disk mapping."""
    model_data = data.copy()
    model_data.pop("slo_snapshot", None)
    model_data.pop("slo_assumed_constraints", None)
    return _validate_model(DeploymentPlan, model_data, path, "deployment plan")


def load_deployment_plan_document(
    path: str | Path,
) -> tuple[DeploymentPlan, dict, bytes]:
    """Read and validate one exact plan revision, including artifact metadata."""
    path = Path(path)
    try:
        content = path.read_bytes()
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise InputLoadError(
            f"file is not valid UTF-8: {path}: {e}{_encoding_hint(path)}"
        ) from e
    except OSError as e:
        raise InputLoadError(f"cannot read file: {path}: {e}") from e
    data = _parse_yaml(text, path)
    return validate_deployment_plan(data, path), data, content
