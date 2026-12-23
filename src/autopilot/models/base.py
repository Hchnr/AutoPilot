"""Common base classes for the data models."""

from types import UnionType
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel, ValidationInfo, field_validator


def _allows_bool(annotation: object) -> bool:
    """Whether the field's own type allows booleans (including unions like ``T | None``)."""
    if annotation is bool or annotation is Any:
        return True
    if get_origin(annotation) in (Union, UnionType):
        return any(_allows_bool(arg) for arg in get_args(annotation))
    return False


def _reject_bool_nested(value: Any, annotation: object) -> None:
    """Recursively check containers for booleans according to the field annotations.

    Top-level field validation can only catch inputs like ``tp_values: true``
    that pass a boolean for the whole field; elements inside lists/dicts are
    still coerced leniently by Pydantic, e.g. ``tp_values: [true]`` becomes
    ``[1]`` and ``communication_penalty: {nvlink: true}`` becomes ``1.0``.
    Treating a boolean as a number must also be rejected. Containers whose
    annotation explicitly allows bool (e.g. ``dict[str, bool]``) are unaffected.
    """
    if isinstance(value, bool):
        if not _allows_bool(annotation):
            raise ValueError(f"boolean values are not accepted (expected type {annotation})")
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
    """Base class for input models: rejects booleans masquerading as numbers or strings.

    Pydantic's lax mode silently coerces ``true``/``false`` into ``1``/``0``
    (or ``1.0``/``0.0``): in telemetry, ``error_rate: true`` would be read as
    a 100% error rate, ``oom_count: true`` as 1 OOM event, and
    ``queue_depth: false`` as 0; in plan, ``replicas: true`` becomes a single
    replica and ``max_num_seqs: true`` becomes 1. List/dict elements are
    coerced the same way (``tp_values: [true]`` → ``[1]``,
    ``communication_penalty: {nvlink: true}`` → ``1.0``). All of these inputs
    are invalid per the schema, yet they would silently trigger or suppress
    reconcile actions, so they are rejected at the load boundary instead of
    relying on Python's implicit conversion where ``bool`` subclasses ``int``.

    Genuine boolean fields (e.g. ``enable_prefix_cache``) and fields whose
    union/container types explicitly include ``bool`` are unaffected.
    """

    @field_validator("*", mode="before")
    @classmethod
    def _reject_bool_for_non_bool(cls, value: Any, info: ValidationInfo) -> Any:
        field = cls.model_fields.get(info.field_name or "")
        if field is not None:
            _reject_bool_nested(value, field.annotation)
        return value
