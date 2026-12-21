"""数据模型公共基类."""

from types import UnionType
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel, ValidationInfo, field_validator


def _allows_bool(annotation: object) -> bool:
    """字段类型本身是否允许布尔值（含 ``T | None`` 等联合类型）."""
    if annotation is bool:
        return True
    if get_origin(annotation) in (Union, UnionType):
        return any(_allows_bool(arg) for arg in get_args(annotation))
    return False


class StrictInputModel(BaseModel):
    """输入模型基类：拒绝把 YAML/JSON 的布尔值当作数字或字符串.

    Pydantic 宽松模式会把 ``true``/``false`` 静默转成 ``1``/``0``（或
    ``1.0``/``0.0``）：telemetry 里 ``error_rate: true`` 会被读成 100% 错误率、
    ``oom_count: true`` 读成 1 次 OOM、``queue_depth: false`` 读成 0；plan 里
    ``replicas: true`` 读成单副本、``max_num_seqs: true`` 读成 1。这些输入在
    schema 上都是非法的，却会悄悄触发或抑制 reconcile 动作，因此在加载边界
    直接拒绝，而不是接受 Python 中 ``bool`` 是 ``int`` 子类带来的隐式转换。

    真正的布尔字段（如 ``enable_prefix_cache``）及联合类型中显式包含 ``bool``
    的字段不受影响。
    """

    @field_validator("*", mode="before")
    @classmethod
    def _reject_bool_for_non_bool(cls, value: Any, info: ValidationInfo) -> Any:
        if isinstance(value, bool):
            field = cls.model_fields.get(info.field_name or "")
            if field is not None and not _allows_bool(field.annotation):
                raise ValueError(
                    f"不接受布尔值（期望类型 {field.annotation}）"
                )
        return value
