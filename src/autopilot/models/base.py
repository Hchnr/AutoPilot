"""Common base classes for the data models."""

from functools import cache
from types import NoneType, UnionType
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel, ValidationInfo, field_validator


def _allows_bool(annotation: object) -> bool:
    """Whether the field's own type allows booleans (including unions like ``T | None``)."""
    if annotation is bool or annotation is Any:
        return True
    if get_origin(annotation) in (Union, UnionType):
        return any(_allows_bool(arg) for arg in get_args(annotation))
    return False


@cache
def _build_bool_checker(annotation: Any):
    """Compile a field annotation into a dedicated bool-rejection closure.

    The check itself must reject booleans where the type doesn't allow them
    (see :class:`StrictInputModel` for why). Running ``get_origin``/``get_args``
    inside the validator puts typing-introspection on the per-record hot path
    (traffic traces validate thousands of records; profiling showed this
    validator dominating ingestion time). Compiling each annotation once into
    nested closures keeps the exact same acceptance/rejection semantics —
    including error messages — while the per-value work drops to plain
    ``isinstance`` checks and container loops.
    """
    if annotation is bool or annotation is Any:
        return None  # nothing to check

    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        args = get_args(annotation)
        # An arg that allows bool (bool / Any / a nested union containing
        # them) accepts every value in the original recursive walk, so the
        # whole union accepts everything and no check is needed.
        if any(
            _allows_bool(arg) for arg in args if arg is not NoneType
        ):
            return None
        has_none = NoneType in args
        sub_checkers = [
            c
            for arg in args
            if arg is not NoneType
            for c in (_build_bool_checker(arg),)
            if c is not None
        ]
        if not sub_checkers:
            return None
        if has_none:

            def check_union_with_none(value: Any) -> None:
                if value is None:
                    return
                last_error: ValueError | None = None
                for sub in sub_checkers:
                    try:
                        sub(value)
                    except ValueError as exc:
                        last_error = exc
                    else:
                        return
                if last_error is not None:
                    raise last_error

            return check_union_with_none

        def check_union(value: Any) -> None:
            last_error: ValueError | None = None
            for sub in sub_checkers:
                try:
                    sub(value)
                except ValueError as exc:
                    last_error = exc
                else:
                    return
            if last_error is not None:
                raise last_error

        return check_union

    if origin in (list, tuple, set, frozenset):
        args = get_args(annotation)
        if not args:
            return None
        if origin is tuple and len(args) > 1 and args[-1] is not Ellipsis:
            # Keep None placeholders so checker positions stay aligned with
            # the tuple elements (a bool element simply accepts anything).
            elem_checkers = tuple(_build_bool_checker(arg) for arg in args)

            def check_fixed_tuple(value: Any) -> None:
                if not isinstance(value, (list, tuple, set, frozenset)):
                    return
                for item, sub in zip(value, elem_checkers, strict=False):
                    if sub is not None:
                        sub(item)

            return check_fixed_tuple

        elem = _build_bool_checker(args[0])
        if elem is None:
            return None

        def check_sequence(value: Any) -> None:
            if not isinstance(value, (list, tuple, set, frozenset)):
                return
            for item in value:
                elem(item)

        return check_sequence

    if origin is dict:
        args = get_args(annotation)
        if len(args) != 2:
            return None
        key_checker = _build_bool_checker(args[0])
        value_checker = _build_bool_checker(args[1])
        if key_checker is None and value_checker is None:
            return None

        def check_mapping(value: Any) -> None:
            if not isinstance(value, dict):
                return
            for key, item in value.items():
                if key_checker is not None:
                    key_checker(key)
                if value_checker is not None:
                    value_checker(item)

        return check_mapping

    # Scalar (int / float / str / enums / models ...): the only failure mode
    # is the value itself being a bool. Note `type(value) is bool` — bool
    # cannot be subclassed, so this is exact.
    def check_scalar(value: Any) -> None:
        if value is True or value is False:
            raise ValueError(
                f"boolean values are not accepted (expected type {annotation})"
            )

    return check_scalar


def _reject_bool_nested(value: Any, annotation: object) -> None:
    """Recursively check containers for booleans according to the field annotations.

    Kept as the standalone entry point (tests and callers outside the
    per-field validator use it); the per-field hot path uses the cache in
    :class:`StrictInputModel` instead.
    """
    checker = _build_bool_checker(annotation)
    if checker is not None:
        checker(value)


class _Missing:
    """Sentinel distinct from ``None`` (a cached ``None`` means "no check needed")."""


_MISSING = _Missing()
_FIELD_CHECKER_CACHE: dict[tuple[type, str], Any] = {}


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
        name = info.field_name or ""
        key = (cls, name)
        checker = _FIELD_CHECKER_CACHE.get(key, _MISSING)
        if checker is _MISSING:
            field = cls.model_fields.get(name)
            checker = None
            if field is not None and field.annotation is not None:
                # typing objects are hashable; functools' stubs disagree with
                # `type[Any]` here, hence the ignore.
                checker = _build_bool_checker(field.annotation)  # type: ignore[arg-type]
            _FIELD_CHECKER_CACHE[key] = checker
        if checker is not None:
            checker(value)
        return value
