"""tests/unit/test_grammar_guards.py (T1631):
Unit test coverage, error guards, schema recursion/union/pattern bounds, and LRU mask-cache
memory limits for `src/python/engine/grammar.py`, `grammar_schema.py`, and `grammar_mask.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine.grammar import (
    JsonSchemaGrammar,
    SchemaError,
    VocabIndex,
    allowed_token_mask,
    schema_from_questions,
    validate_json_value,
)
from engine.grammar_mask import _MASK_CACHE_LIMIT
from engine.grammar_schema import (
    MAX_PATTERN_LENGTH,
    MAX_SCHEMA_DEPTH,
    MAX_UNION_BRANCHES,
    validate_schema,
)


def test_schema_depth_limit_and_ref_cycle_guards():
    # Deeply nested object exceeding MAX_SCHEMA_DEPTH must raise SchemaError
    deep: dict = {"type": "string"}
    for _ in range(MAX_SCHEMA_DEPTH + 2):
        deep = {"type": "object", "properties": {"a": deep}}
    with pytest.raises(SchemaError, match="depth"):
        validate_schema(deep)

    # Direct non-productive circular $ref (A -> A) must raise SchemaError
    direct_cycle = {
        "$defs": {"a": {"$ref": "#/$defs/a"}},
        "$ref": "#/$defs/a",
    }
    with pytest.raises(SchemaError, match="circular reference"):
        validate_schema(direct_cycle)

    # Productive recursion through an object property is allowed
    productive = {
        "$defs": {"node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/node"}}}},
        "$ref": "#/$defs/node",
    }
    validate_schema(productive)

    # External / missing $ref must raise SchemaError
    with pytest.raises(SchemaError):
        validate_schema({"$ref": "https://example.com/schema.json"})
    with pytest.raises(SchemaError):
        validate_schema({"$ref": "#/$defs/does_not_exist"})


def test_union_branch_and_pattern_and_range_guards():
    # Too many anyOf branches
    too_many = {"anyOf": [{"const": i} for i in range(MAX_UNION_BRANCHES + 1)]}
    with pytest.raises(SchemaError):
        validate_schema(too_many)

    # Pattern exceeding MAX_PATTERN_LENGTH or invalid regex
    with pytest.raises(SchemaError):
        validate_schema({"type": "string", "pattern": "a" * (MAX_PATTERN_LENGTH + 1)})
    with pytest.raises(SchemaError):
        validate_schema({"type": "string", "pattern": "[unclosed"})

    # Contradictory min/max bounds
    with pytest.raises(SchemaError):
        validate_schema({"type": "string", "minLength": 10, "maxLength": 5})
    with pytest.raises(SchemaError):
        validate_schema({"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 2})
    with pytest.raises(SchemaError):
        validate_schema({"type": "number", "minimum": 10, "maximum": 5})


def test_validate_json_value_bool_vs_int_and_constraints():
    # JSON Schema: true/false are booleans, NEVER integers or numbers
    ok_int, errs_int = validate_json_value(True, {"type": "integer"})
    assert not ok_int and errs_int
    ok_num, errs_num = validate_json_value(False, {"type": "number"})
    assert not ok_num and errs_num

    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 2, "maxLength": 5},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
            "level": {"enum": ["low", "high"]},
        },
        "required": ["name", "level"],
        "additionalProperties": False,
    }
    ok, errs = validate_json_value({"name": "abc", "tags": ["x"], "level": "low"}, schema)
    assert ok and errs == []

    # Missing required, extra key, out-of-range length/items, invalid enum
    ok_bad, errs_bad = validate_json_value({"name": "a", "tags": [], "level": "mid", "extra": 1}, schema)
    assert not ok_bad and len(errs_bad) >= 3


def test_allowed_token_mask_empty_vocab_dead_state_and_additive_mode():
    grammar = JsonSchemaGrammar({"type": "boolean"})
    init = grammar.initial_state()

    # Empty vocab returns empty mask cleanly
    empty_idx = VocabIndex([], eos_token_id=0)
    m_empty = allowed_token_mask(grammar, init, empty_idx)
    assert m_empty.shape == (0,) and m_empty.dtype == np.bool_

    # Out-of-range eos_token_id does not raise IndexError on complete state
    vocab = ["true", "false", "xyz", "\n"]
    idx = VocabIndex(vocab, eos_token_id=999)
    done_state = grammar.advance_text(init, "true")
    assert done_state.is_complete()
    m_done = allowed_token_mask(grammar, done_state, idx)
    assert m_done.shape == (4,)

    # Dead state allows zero tokens (additive mask is all -inf)
    dead = grammar.advance_text(init, "xyz")
    assert dead.is_dead()
    m_dead = allowed_token_mask(grammar, dead, idx, as_additive=True)
    assert m_dead.dtype == np.float32
    assert np.all(np.isneginf(m_dead))

    # Additive mode returns 0.0 for allowed and -inf for disallowed
    m_add = allowed_token_mask(grammar, init, idx, as_additive=True)
    assert m_add[0] == 0.0 and m_add[1] == 0.0 and np.isneginf(m_add[2])


def test_vocab_index_mask_cache_eviction_stays_bounded():
    grammar = JsonSchemaGrammar({"type": "string"})
    vocab = ['"', "a", "b", "c", "\\n", "\x00"]
    idx = VocabIndex(vocab, eos_token_id=None)

    state = grammar.advance_text(grammar.initial_state(), '"')
    # Generate > _MASK_CACHE_LIMIT distinct string lengths (using bounded maxLength schema)
    bounded_grammar = JsonSchemaGrammar({"type": "string", "maxLength": _MASK_CACHE_LIMIT + 50})
    st = bounded_grammar.advance_text(bounded_grammar.initial_state(), '"')
    for _ in range(_MASK_CACHE_LIMIT + 40):
        allowed_token_mask(bounded_grammar, st, idx, use_cache=True)
        st = bounded_grammar.advance_char(st, "a")
    assert len(idx._mask_cache) <= _MASK_CACHE_LIMIT

    # Raw control char token ("\x00") must be disallowed inside string body
    m_str = allowed_token_mask(grammar, state, idx)
    assert bool(m_str[5]) is False
    assert bool(m_str[1]) is True

    idx.clear_cache()
    assert len(idx._mask_cache) == 0


def test_schema_from_questions_builds_valid_schema():
    schema = schema_from_questions(
        [
            {"name": "ok", "type": "noul"},
            {"name": "color", "type": "choice", "options": ["red", "blue"]},
        ]
    )
    validate_schema(schema)
    assert set(schema["properties"].keys()) == {"ok", "color"}
