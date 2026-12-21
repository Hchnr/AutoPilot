"""数据模型公共基类."""

from types import UnionType
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel, ValidationInfo, field_validator


def _allows_bool(annotation: object) -> bool:
    """字段类型本身是否允许布尔值（含 ``T | None`` 等联合类型）."""
    if annotation is bool or annotation is Any:
        return True
    if get_origin(annotation) in (Union, UnionType):
        return any(_allows_bool(arg) for arg in get_args(annotation))
    return False


def _reject_bool_nested(value: Any, annotation: object) -> None:
    """按字段注解递归检查容器内的布尔值.

    顶层字段校验只能拦住 ``tp_values: true`` 这类整体传布尔的输入；列表/字典
    里的元素仍会被 Pydantic 宽松转换，例如 ``tp_values: [true]`` 变成 ``[1]``、
    ``communication_penalty: {nvlink: true}`` 变成 ``1.0``，同样是把布尔当数值，
    必须一并拒绝。注解本身允许 bool 的容器（如 ``dict[str, bool]``）不受影响。
    """
    if isinstance(value, bool):
        if not _allows_bool(annotation):
            raise ValueError(f"不接受布尔值（期望类型 {annotation}）")
        return

    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        args = get_args(annotation)
        last_error: ValueError | None = None
        for arg in args:
            if arg is type(None):
                if value is None:
                    return
                continue
            try:
                _reject_bool_nested(value, arg)
            except ValueError as exc:
                last_error = exc
            else:
                return
        if last_error is not None:
            raise last_error
        return

    if isinstance(value, (list, tuple, set, frozenset)):
        args = get_args(annotation)
        if not args:
            return
        if origin is tuple and len(args) > 1 and args[-1] is not Ellipsis:
            for item, item_ann in zip(value, args, strict=False):
                _reject_bool_nested(item, item_ann)
        else:
            elem_ann = args[0]
            for item in value:
                _reject_bool_nested(item, elem_ann)
        return

    if isinstance(value, dict):
        args = get_args(annotation)
        if len(args) == 2:
            key_ann, value_ann = args
            for key, item in value.items():
                _reject_bool_nested(key, key_ann)
                _reject_bool_nested(item, value_ann)
        return


class StrictInputModel(BaseModel):
    """输入模型基类：拒绝把 YAML/JSON 的布尔值当作数字或字符串.

    Pydantic 宽松模式会把 ``true``/``false`` 静默转成 ``1``/``0``（或
    ``1.0``/``0.0``）：telemetry 里 ``error_rate: true`` 会被读成 100% 错误率、
    ``oom_count: true`` 读成 1 次 OOM、``queue_depth: false`` 读成 0；plan 里
    ``replicas: true`` 读成单副本、``max_num_seqs: true`` 读成 1。列表/字典
    元素同样会被转换（``tp_values: [true]`` → ``[1]``、
    ``communication_penalty: {nvlink: true}`` → ``1.0``）。这些输入在 schema
    上都是非法的，却会悄悄触发或抑制 reconcile 动作，因此在加载边界直接拒绝，
    而不是接受 Python 中 ``bool`` 是 ``int`` 子类带来的隐式转换。

    真正的布尔字段（如 ``enable_prefix_cache``）及联合类型/容器中显式包含
    ``bool`` 的字段不受影响。
    """

    @field_validator("*", mode="before")
    @classmethod
    def _reject_bool_for_non_bool(cls, value: Any, info: ValidationInfo) -> Any:
        field = cls.model_fields.get(info.field_name or "")
        if field is not None:
            _reject_bool_nested(value, field.annotation)
        return value
