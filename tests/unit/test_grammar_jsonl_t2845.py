"""T2845: Unit tests for JSONL / NDJSON multi-object streaming grammar (`JsonlGrammar`)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine.grammar import (
    JsonlGrammar,
    SchemaError,
    VocabIndex,
    allowed_token_mask,
    create_structured_grammar,
)

RECORD_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "integer"},
        "label": {"type": "string", "minLength": 1},
    },
    "required": ["id", "label"],
}


def test_jsonl_accepts_single_and_multi_line_objects_with_or_without_trailing_newline() -> None:
    grammar = JsonlGrammar(RECORD_SCHEMA)

    single = '{"id":1,"label":"alpha"}'
    st_single = grammar.advance_text(grammar.initial_state(), single)
    assert not st_single.is_dead()
    assert st_single.is_complete()
    assert grammar.parse(single) == [{"id": 1, "label": "alpha"}]

    single_nl = '{"id":1,"label":"alpha"}\n'
    st_single_nl = grammar.advance_text(grammar.initial_state(), single_nl)
    assert not st_single_nl.is_dead()
    assert st_single_nl.is_complete()
    assert grammar.parse(single_nl) == [{"id": 1, "label": "alpha"}]

    multi = '{"id":1,"label":"alpha"}\n{"id":2,"label":"beta"}\n{"id":3,"label":"gamma"}'
    st_multi = grammar.advance_text(grammar.initial_state(), multi)
    assert not st_multi.is_dead()
    assert st_multi.is_complete()
    assert grammar.parse(multi) == [
        {"id": 1, "label": "alpha"},
        {"id": 2, "label": "beta"},
        {"id": 3, "label": "gamma"},
    ]

    multi_trailing = f"{multi}\n"
    assert grammar.parse(multi_trailing) == [
        {"id": 1, "label": "alpha"},
        {"id": 2, "label": "beta"},
        {"id": 3, "label": "gamma"},
    ]


def test_jsonl_rejects_empty_blank_lines_multiline_objects_and_invalid_lines() -> None:
    grammar = JsonlGrammar(RECORD_SCHEMA)

    # Empty input is not complete
    init = grammar.initial_state()
    assert not init.is_dead()
    assert not init.is_complete()
    with pytest.raises(SchemaError):
        grammar.parse("")

    # Leading newline / blank line / double trailing newline are dead
    for bad in (
        "\n",
        '\n{"id":1,"label":"a"}',
        '{"id":1,"label":"a"}\n\n',
        '{"id":1,"label":"a"}\n\n{"id":2,"label":"b"}',
        '{"id":1,\n"label":"a"}',  # multi-line JSON object is invalid in JSONL
        '{"id":1,"label":"a"}\r\n{"id":2,"label":"b"}',  # CR rejected
        '{"id":1}\n{"id":2,"label":"b"}',  # missing required field on line 1
        '{"id":1,"label":"a"}\n{"id":"wrong","label":"b"}',  # wrong type on line 2
        '{"id":1,"label":"a"}\nnot json',
        '{"id":1,"label":"a"} {"id":2,"label":"b"}',  # missing newline delimiter
    ):
        st = grammar.advance_text(grammar.initial_state(), bad)
        assert st.is_dead() or not st.is_complete(), f"Expected rejection for: {bad!r}"
        with pytest.raises(SchemaError):
            grammar.parse(bad)


def test_jsonl_min_lines_and_max_lines_bounds() -> None:
    with pytest.raises(SchemaError):
        JsonlGrammar(RECORD_SCHEMA, min_lines=0)
    with pytest.raises(SchemaError):
        JsonlGrammar(RECORD_SCHEMA, min_lines=3, max_lines=2)

    bounded = JsonlGrammar(RECORD_SCHEMA, min_lines=2, max_lines=2)

    one_line = '{"id":1,"label":"a"}\n'
    st_one = bounded.advance_text(bounded.initial_state(), one_line)
    assert not st_one.is_dead()
    assert not st_one.is_complete()

    two_lines = '{"id":1,"label":"a"}\n{"id":2,"label":"b"}'
    assert bounded.parse(two_lines) == [
        {"id": 1, "label": "a"},
        {"id": 2, "label": "b"},
    ]

    two_lines_nl = f"{two_lines}\n"
    st_two_nl = bounded.advance_text(bounded.initial_state(), two_lines_nl)
    assert st_two_nl.is_complete()
    assert bounded.allowed_first_chars(st_two_nl) == frozenset()

    three_lines = f'{two_lines}\n{{"id":3,"label":"c"}}'
    assert bounded.advance_text(bounded.initial_state(), three_lines).is_dead()
    with pytest.raises(SchemaError):
        bounded.parse(three_lines)


def test_jsonl_factory_presets_and_logit_mask_compatibility() -> None:
    for preset in ("jsonl", "ndjson", " JSONL "):
        g = create_structured_grammar(preset, item_schema=RECORD_SCHEMA, min_lines=1, max_lines=3)
        assert isinstance(g, JsonlGrammar)
        assert g.parse('{"id":7,"label":"ok"}\n') == [{"id": 7, "label": "ok"}]

    default_obj_jsonl = create_structured_grammar("jsonl")
    assert isinstance(default_obj_jsonl, JsonlGrammar)
    assert default_obj_jsonl.parse("{}\n{}") == [{}, {}]

    # Verify allowed_first_chars and allowed_token_mask integration
    g = JsonlGrammar(RECORD_SCHEMA)
    vocab = ["{", "}", "\n", "xyz", "0", '"']
    idx = VocabIndex(vocab, eos_token_id=1)

    init_chars = g.allowed_first_chars(g.initial_state())
    assert init_chars is not None
    assert "{" in init_chars
    assert "\n" not in init_chars

    after_one = g.advance_text(g.initial_state(), '{"id":1,"label":"a"}')
    end_chars = g.allowed_first_chars(after_one)
    assert end_chars is not None
    assert "\n" in end_chars

    mask = allowed_token_mask(g, after_one, idx)
    assert bool(mask[2]) is True  # "\n" allowed to start next record
    assert bool(mask[3]) is False  # "xyz" disallowed
