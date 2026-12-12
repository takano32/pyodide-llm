"""Tests for T1288: CSV / TSV / YAML lightweight structured grammar presets and parsing."""

from __future__ import annotations

import pytest
from engine.grammar import (
    DelimitedTableGrammar,
    SchemaError,
    YamlKeyValueGrammar,
    create_structured_grammar,
)


def test_csv_preset_accepts_and_parses_quoted_cells() -> None:
    grammar = create_structured_grammar("csv", columns=["name", "role", "note"])
    assert isinstance(grammar, DelimitedTableGrammar)
    payload = 'name,role,note\nAlice,Engineer,"WebGPU, WGSL"\nBob,Reviewer,"Escaped ""quote"""\n'
    rows = grammar.parse(payload)
    assert rows == [
        {"name": "Alice", "role": "Engineer", "note": "WebGPU, WGSL"},
        {"name": "Bob", "role": "Reviewer", "note": 'Escaped "quote"'},
    ]
    # Wrong header or extra column is rejected
    assert grammar.step(grammar.initial_state(), "wrong,header,here\n") is None
    assert grammar.step(grammar.initial_state(), "name,role,note\na,b,c,d\n") is None


def test_tsv_preset_accepts_and_parses_rows() -> None:
    grammar = create_structured_grammar("tsv", columns=["id", "score"])
    assert isinstance(grammar, DelimitedTableGrammar)
    payload = "id\tscore\n1\t0.95\n2\t0.88"
    rows = grammar.parse(payload)
    assert rows == [{"id": "1", "score": "0.95"}, {"id": "2", "score": "0.88"}]
    # Missing tab on a row is not accepting
    bad_state = grammar.step(grammar.initial_state(), "id\tscore\nonly_one_col")
    assert bad_state is not None and not grammar.is_accepting(bad_state)


def test_yaml_preset_accepts_scalars_and_lists_and_enforces_keys() -> None:
    grammar = create_structured_grammar(
        "yaml",
        allowed_keys=["title", "published", "rating", "tags"],
        required_keys=["title", "tags"],
    )
    assert isinstance(grammar, YamlKeyValueGrammar)
    payload = "title: Local LLM\npublished: true\nrating: 4.5\ntags:\n  - webgpu\n  - pyodide\n"
    parsed = grammar.parse(payload)
    assert parsed == {
        "title": "Local LLM",
        "published": True,
        "rating": 4.5,
        "tags": ["webgpu", "pyodide"],
    }
    # Disallowed key is rejected incrementally
    assert grammar.step(grammar.initial_state(), "secret: nope\n") is None
    # Missing required key fails parse
    with pytest.raises(SchemaError):
        grammar.parse("title: Only Title\n")


def test_unknown_preset_raises_schema_error() -> None:
    with pytest.raises(SchemaError, match="Unknown structured grammar preset"):
        create_structured_grammar("xml")
