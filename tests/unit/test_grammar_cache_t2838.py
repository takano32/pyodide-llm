"""T2838: Unit tests for bounded automaton state caching in JsonSchemaGrammar."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine import grammar as grammar_mod
from engine.grammar import JsonSchemaGrammar, SchemaError


@pytest.fixture(autouse=True)
def _reset_grammar_cache() -> None:
    JsonSchemaGrammar.clear_cache()


def test_repeated_identical_schema_hits_cache_with_zero_recompilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schema_a = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "score": {"type": "integer"},
        },
        "required": ["name", "score"],
    }
    # Same schema with reversed key insertion order should canonicalize to the same cache key
    schema_reordered = {
        "required": ["name", "score"],
        "properties": {
            "score": {"type": "integer"},
            "name": {"minLength": 1, "type": "string"},
        },
        "type": "object",
    }

    compile_calls = 0
    orig_compile = JsonSchemaGrammar._compile

    def counted_compile(self: JsonSchemaGrammar, sub: dict) -> int:
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(self, sub)

    monkeypatch.setattr(JsonSchemaGrammar, "_compile", counted_compile)

    g1 = JsonSchemaGrammar(schema_a)
    assert g1.cache_hit is False
    assert compile_calls > 0
    first_compile_calls = compile_calls

    # Drive automaton transitions on g1 to populate char/first_chars caches
    s1 = g1.advance_text(g1.initial_state(), '{"name":"ok","score":42}')
    assert s1.is_complete()
    assert g1.allowed_first_chars(g1.initial_state()) == frozenset({" ", "\t", "\n", "\r", "{"})
    cached_chars_after_g1 = len(g1._char_cache)
    assert cached_chars_after_g1 > 0

    # Second instantiation with reordered identical schema must hit cache with 0 _compile calls
    g2 = JsonSchemaGrammar(schema_reordered)
    assert g2.cache_hit is True
    assert compile_calls == first_compile_calls
    assert g2._nodes is g1._nodes
    assert g2.initial_state() == g1.initial_state()
    assert g2._char_cache is g1._char_cache
    assert g2._first_chars_cache is g1._first_chars_cache
    assert len(g2._char_cache) >= cached_chars_after_g1

    s2 = g2.advance_text(g2.initial_state(), '{"name":"ok","score":42}')
    assert s2 == s1
    assert s2.is_complete()

    stats = JsonSchemaGrammar.cache_stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["size"] == 1
    assert stats["evictions"] == 0


def test_cache_isolation_across_distinct_schemas_and_options() -> None:
    schema_user = {
        "type": "object",
        "properties": {"id": {"type": "integer"}},
        "required": ["id"],
    }
    schema_item = {
        "type": "object",
        "properties": {"label": {"type": "string"}},
        "required": ["label"],
    }

    g_user = JsonSchemaGrammar(schema_user)
    g_item = JsonSchemaGrammar(schema_item)
    g_str_default = JsonSchemaGrammar({"type": "string"})
    g_str_short = JsonSchemaGrammar({"type": "string"}, max_string_length=4)

    assert g_user.cache_hit is False
    assert g_item.cache_hit is False
    assert g_str_default.cache_hit is False
    assert g_str_short.cache_hit is False

    # Mutating g_user.schema must not corrupt cached copies returned to subsequent callers
    g_user.schema["properties"]["id"] = {"type": "boolean"}
    g_user_again = JsonSchemaGrammar(
        {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
    )
    assert g_user_again.cache_hit is True
    assert g_user_again.schema["properties"]["id"] == {"type": "integer"}
    assert g_user_again.advance_text(g_user_again.initial_state(), '{"id":123}').is_complete()
    assert g_item.advance_text(g_item.initial_state(), '{"id":123}').is_dead()

    # Different max_string_length must remain isolated
    assert g_str_short.advance_text(g_str_short.initial_state(), '"abcdef"').is_dead()
    assert g_str_default.advance_text(g_str_default.initial_state(), '"abcdef"').is_complete()


def test_bounded_lru_eviction_and_use_cache_false() -> None:
    limit = grammar_mod._MAX_GRAMMAR_CACHE_ENTRIES
    for i in range(limit):
        g = JsonSchemaGrammar({"type": "object", "properties": {f"k{i}": {"type": "integer"}}})
        assert g.cache_hit is False

    # Touch entry 0 so it becomes MRU; entry 1 becomes LRU
    g0_hit = JsonSchemaGrammar({"type": "object", "properties": {"k0": {"type": "integer"}}})
    assert g0_hit.cache_hit is True

    # Adding one more distinct schema evicts entry 1, keeping size == limit
    g_new = JsonSchemaGrammar({"type": "object", "properties": {"k_extra": {"type": "integer"}}})
    assert g_new.cache_hit is False

    stats = JsonSchemaGrammar.cache_stats()
    assert stats["size"] == limit
    assert stats["maxsize"] == limit
    assert stats["evictions"] == 1
    assert stats["hits"] == 1
    assert stats["misses"] == limit + 1

    # Entry 0 is still cached, while entry 1 was evicted
    assert JsonSchemaGrammar({"type": "object", "properties": {"k0": {"type": "integer"}}}).cache_hit is True
    assert JsonSchemaGrammar({"type": "object", "properties": {"k1": {"type": "integer"}}}).cache_hit is False

    # use_cache=False bypasses cache without hitting or mutating cache size
    before = JsonSchemaGrammar.cache_stats()
    g_nocache = JsonSchemaGrammar({"type": "object", "properties": {"k0": {"type": "integer"}}}, use_cache=False)
    assert g_nocache.cache_hit is False
    assert JsonSchemaGrammar.cache_stats() == before

    JsonSchemaGrammar.clear_cache()
    assert JsonSchemaGrammar.cache_stats() == {
        "hits": 0,
        "misses": 0,
        "evictions": 0,
        "size": 0,
        "maxsize": limit,
    }


def test_invalid_schema_raises_schema_error_and_does_not_pollute_cache() -> None:
    with pytest.raises(SchemaError):
        JsonSchemaGrammar({"type": "not_a_real_type"})
    with pytest.raises(SchemaError):
        JsonSchemaGrammar({"$ref": "#/$defs/missing"})
    assert JsonSchemaGrammar.cache_stats()["size"] == 0
