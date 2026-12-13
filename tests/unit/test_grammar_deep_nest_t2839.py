"""tests/unit/test_grammar_deep_nest_t2839.py (T2839):
Audit tests for `src/python/engine/grammar_schema.py` recursion-depth limits,
deeply nested schema compilation (depth 8–16), and cyclic `$ref` / cyclic dict guards.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine.grammar import JsonSchemaGrammar
from engine.grammar_schema import (
    MAX_SCHEMA_DEPTH,
    SchemaError,
    validate_json_value,
    validate_schema,
)


def _nested_object_schema(depth: int, leaf: dict[str, Any] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = leaf if leaf is not None else {"type": "integer"}
    for i in range(depth):
        schema = {
            "type": "object",
            "properties": {f"k{i}": schema},
            "required": [f"k{i}"],
            "additionalProperties": False,
        }
    return schema


def _nested_object_value(depth: int, leaf: Any) -> Any:
    val = leaf
    for i in range(depth):
        val = {f"k{i}": val}
    return val


def _nested_array_schema(depth: int, leaf: dict[str, Any] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = leaf if leaf is not None else {"type": "string"}
    for _ in range(depth):
        schema = {"type": "array", "items": schema}
    return schema


def _nested_array_value(depth: int, leaf: Any) -> Any:
    val = leaf
    for _ in range(depth):
        val = [val]
    return val


@pytest.mark.parametrize("depth", [8, 12, 16])
def test_deep_nested_object_and_array_schemas_compile_and_validate(depth: int) -> None:
    obj_schema = validate_schema(_nested_object_schema(depth))
    obj_grammar = JsonSchemaGrammar(obj_schema)
    assert obj_grammar is not None

    ok, errs = validate_json_value(_nested_object_value(depth, 7), obj_schema)
    assert ok is True
    assert errs == []

    bad_ok, bad_errs = validate_json_value(_nested_object_value(depth, "not-an-int"), obj_schema)
    assert bad_ok is False
    assert len(bad_errs) == 1

    arr_schema = validate_schema(_nested_array_schema(depth))
    arr_grammar = JsonSchemaGrammar(arr_schema)
    assert arr_grammar is not None

    ok_arr, errs_arr = validate_json_value(_nested_array_value(depth, "ok"), arr_schema)
    assert ok_arr is True
    assert errs_arr == []


def test_mixed_union_and_ref_chain_depth_10_compiles() -> None:
    schema: dict[str, Any] = {
        "$defs": {
            "leaf": {"type": "boolean"},
        },
        "anyOf": [
            _nested_object_schema(8, {"$ref": "#/$defs/leaf"}),
            _nested_array_schema(8, {"$ref": "#/$defs/leaf"}),
        ],
    }
    validated = validate_schema(schema)
    grammar = JsonSchemaGrammar(validated)
    assert grammar is not None

    ok, errs = validate_json_value(_nested_object_value(8, True), validated)
    assert ok is True
    assert errs == []


def test_schema_depth_boundary_and_extreme_depth_raise_value_error() -> None:
    # Exactly MAX_SCHEMA_DEPTH is accepted without RecursionError
    at_limit = validate_schema(_nested_object_schema(MAX_SCHEMA_DEPTH))
    assert at_limit["type"] == "object"

    # Exceeding MAX_SCHEMA_DEPTH by 1 or by a large margin raises SchemaError (ValueError)
    for excessive_depth in (MAX_SCHEMA_DEPTH + 1, 100):
        too_deep_obj = _nested_object_schema(excessive_depth)
        with pytest.raises(ValueError, match="depth") as exc_info:
            validate_schema(too_deep_obj)
        assert isinstance(exc_info.value, SchemaError)

        too_deep_arr = _nested_array_schema(excessive_depth)
        with pytest.raises(ValueError, match="depth"):
            validate_schema(too_deep_arr)


def test_cyclic_ref_and_cyclic_dict_guards() -> None:
    # Direct self-cycle: A -> A
    direct_cycle = {
        "$defs": {"a": {"$ref": "#/$defs/a"}},
        "$ref": "#/$defs/a",
    }
    with pytest.raises(ValueError, match="circular reference"):
        validate_schema(direct_cycle)

    # Mutual non-productive cycle: A -> B -> C -> A
    mutual_cycle = {
        "$defs": {
            "a": {"$ref": "#/$defs/b"},
            "b": {"$ref": "#/$defs/c"},
            "c": {"$ref": "#/$defs/a"},
        },
        "$ref": "#/$defs/a",
    }
    with pytest.raises(ValueError, match="circular reference"):
        validate_schema(mutual_cycle)

    # Raw Python cyclic dict cannot trigger unhandled RecursionError
    cyclic_dict: dict[str, Any] = {"type": "object", "properties": {}}
    cyclic_dict["properties"]["self"] = cyclic_dict
    with pytest.raises(ValueError, match="depth"):
        validate_schema(cyclic_dict)


def test_productive_recursive_ref_bounds_runtime_value_depth() -> None:
    recursive_schema = validate_schema(
        {
            "$defs": {
                "node": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "integer"},
                        "next": {"$ref": "#/$defs/node"},
                    },
                    "required": ["value"],
                    "additionalProperties": False,
                }
            },
            "$ref": "#/$defs/node",
        }
    )

    # Depth 10 value succeeds
    v10: dict[str, Any] = {"value": 0}
    for i in range(1, 10):
        v10 = {"value": i, "next": v10}
    ok, errs = validate_json_value(v10, recursive_schema)
    assert ok is True
    assert errs == []

    # Depth > MAX_SCHEMA_DEPTH fails cleanly with depth error instead of RecursionError
    too_deep: dict[str, Any] = {"value": 0}
    for i in range(1, MAX_SCHEMA_DEPTH + 5):
        too_deep = {"value": i, "next": too_deep}
    deep_ok, deep_errs = validate_json_value(too_deep, recursive_schema)
    assert deep_ok is False
    assert any("depth" in err for err in deep_errs)
