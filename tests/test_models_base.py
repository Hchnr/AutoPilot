"""StrictInputModel compiled bool-checker tests.

The per-field validator compiles each field annotation once into a nested
closure; these tests pin the acceptance/rejection semantics of every compiled
branch (scalar, union with/without None, fixed tuple, sequences, mappings) so
the compilation cannot silently change what is accepted — especially the
cases where a bool must still pass (bool-typed args, unions containing bool,
containers of bool).
"""

from typing import Any

import pytest
from pydantic import BaseModel

from autopilot.models.base import StrictInputModel, _reject_bool_nested

BOOL_ERROR = "boolean values are not accepted"


class _AllShapes(StrictInputModel):
    opt: int | None
    uni: int | str
    tup: tuple[int, str]
    tup_with_bool: tuple[int, bool, str]
    seq: list[int]
    int_set: set[int]
    mapping: dict[str, int]
    bool_mapping: dict[str, bool]
    nested: dict[str, list[int]]
    flag: bool


class TestUnionShapes:
    def test_optional_union_accepts_none_and_value_rejects_bool(self):
        m = _AllShapes.model_validate(
            {"opt": None, "uni": 3, "tup": [1, "x"], "tup_with_bool": [1, True, "x"],
             "seq": [1], "int_set": [1], "mapping": {"a": 1}, "bool_mapping": {"a": True},
             "nested": {"a": [1]}, "flag": True}
        )
        assert m.opt is None and m.uni == 3

    def test_optional_union_rejects_bool(self):
        with pytest.raises(ValueError, match=BOOL_ERROR):
            _AllShapes.model_validate(
                {"opt": True, "uni": 3, "tup": [1, "x"], "tup_with_bool": [1, True, "x"],
                 "seq": [1], "int_set": [1], "mapping": {"a": 1}, "bool_mapping": {"a": True},
                 "nested": {"a": [1]}, "flag": True}
            )

    def test_union_without_bool_arg_accepts_both_members_rejects_bool(self):
        assert _AllShapes.model_validate(
            {"opt": 1, "uni": "text", "tup": [1, "x"], "tup_with_bool": [1, True, "x"],
             "seq": [1], "int_set": [1], "mapping": {"a": 1}, "bool_mapping": {"a": True},
             "nested": {"a": [1]}, "flag": False}
        ).uni == "text"
        with pytest.raises(ValueError, match=BOOL_ERROR):
            _AllShapes.model_validate(
                {"opt": 1, "uni": True, "tup": [1, "x"], "tup_with_bool": [1, True, "x"],
                 "seq": [1], "int_set": [1], "mapping": {"a": 1}, "bool_mapping": {"a": True},
                 "nested": {"a": [1]}, "flag": False}
            )


class TestContainerShapes:
    def test_fixed_tuple_rejects_bool_in_either_position(self):
        for bad in ([True, "x"], [1, True]):
            with pytest.raises(ValueError, match=BOOL_ERROR):
                _AllShapes.model_validate(
                    {"opt": 1, "uni": 3, "tup": bad, "tup_with_bool": [1, True, "x"],
                     "seq": [1], "int_set": [1], "mapping": {"a": 1}, "bool_mapping": {"a": True},
                     "nested": {"a": [1]}, "flag": False}
                )

    def test_sequence_rejects_bool_element(self):
        with pytest.raises(ValueError, match=BOOL_ERROR):
            _AllShapes.model_validate(
                {"opt": 1, "uni": 3, "tup": [1, "x"], "tup_with_bool": [1, True, "x"],
                 "seq": [1, True], "int_set": [1], "mapping": {"a": 1}, "bool_mapping": {"a": True},
                 "nested": {"a": [1]}, "flag": False}
            )

    def test_set_rejects_bool_element(self):
        with pytest.raises(ValueError, match=BOOL_ERROR):
            _AllShapes.model_validate(
                {"opt": 1, "uni": 3, "tup": [1, "x"], "tup_with_bool": [1, True, "x"],
                 "seq": [1], "int_set": [1, True], "mapping": {"a": 1}, "bool_mapping": {"a": True},
                 "nested": {"a": [1]}, "flag": False}
            )

    def test_mapping_rejects_bool_value_but_bool_typed_mapping_accepts(self):
        with pytest.raises(ValueError, match=BOOL_ERROR):
            _AllShapes.model_validate(
                {"opt": 1, "uni": 3, "tup": [1, "x"], "tup_with_bool": [1, True, "x"],
                 "seq": [1], "int_set": [1], "mapping": {"a": True}, "bool_mapping": {"a": True},
                 "nested": {"a": [1]}, "flag": False}
            )

    def test_nested_mapping_of_lists_rejects_deep_bool(self):
        with pytest.raises(ValueError, match=BOOL_ERROR):
            _AllShapes.model_validate(
                {"opt": 1, "uni": 3, "tup": [1, "x"], "tup_with_bool": [1, True, "x"],
                 "seq": [1], "int_set": [1], "mapping": {"a": 1}, "bool_mapping": {"a": True},
                 "nested": {"a": [True]}, "flag": False}
            )

    def test_error_message_names_the_expected_type(self):
        with pytest.raises(ValueError, match=r"expected type <class 'int'>"):
            _reject_bool_nested(True, int)


class TestStandaloneChecker:
    """`_reject_bool_nested` is the public entry point for non-validator callers."""

    @pytest.mark.parametrize("annotation", [bool, Any])
    def test_no_check_needed_annotations_accept_bool(self, annotation):
        _reject_bool_nested(True, annotation)

    def test_union_containing_any_accepts_everything(self):
        # `int | Any` accepts a bool via the Any arm in the original recursive
        # walk; the compiled union must not start rejecting it.
        _reject_bool_nested(True, int | Any)

    def test_union_of_only_bool_and_any_has_no_check(self):
        _reject_bool_nested(True, bool | Any)

    def test_fixed_tuple_checker_ignores_non_container_value(self):
        _reject_bool_nested(5, tuple[int, int])

    def test_bool_typed_sequence_has_no_element_check(self):
        _reject_bool_nested([True], list[bool])

    def test_unparameterized_mapping_has_no_element_check(self):
        _reject_bool_nested({"a": True}, dict)

    def test_bool_valued_mapping_accepts_bools_everywhere(self):
        _reject_bool_nested({"a": True}, dict[str, bool])

    def test_mapping_checker_ignores_non_dict_input(self):
        _reject_bool_nested(5, dict[str, int])

    def test_scalar_annotation_rejects_bool(self):
        with pytest.raises(ValueError, match=BOOL_ERROR):
            _reject_bool_nested(True, float)

    def test_container_checker_ignores_non_container_input(self):
        # A scalar where a list is expected is pydantic's job to reject; the
        # bool guard simply has nothing to walk.
        _reject_bool_nested(5, list[int])

    def test_empty_container_annotation_has_no_element_check(self):
        _reject_bool_nested([True], list)


class TestPerModelCache:
    def test_same_field_name_on_different_models_gets_own_checker(self):
        """The checker cache is keyed by (model, field): two models using the
        same field name with different annotations must not share a compiled
        checker (a str field would otherwise be checked as int or vice versa)."""

        class _IntField(StrictInputModel):
            value: int

        class _StrField(StrictInputModel):
            value: str

        assert _IntField.model_validate({"value": 5}).value == 5
        assert _StrField.model_validate({"value": "text"}).value == "text"
        with pytest.raises(ValueError, match=BOOL_ERROR):
            _IntField.model_validate({"value": True})
        with pytest.raises(ValueError, match=BOOL_ERROR):
            _StrField.model_validate({"value": True})

    def test_plain_pydantic_model_is_not_affected(self):
        """Only StrictInputModel installs the validator; plain BaseModel keeps
        pydantic's lax bool->int coercion (documented contrast, guards against
        accidentally wiring the validator into a shared base)."""

        class _Lax(BaseModel):
            value: int

        assert _Lax.model_validate({"value": True}).value == 1
