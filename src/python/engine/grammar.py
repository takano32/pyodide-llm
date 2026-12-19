"""T916 / T1197: Lightweight incremental JSON / JSON Schema state-machine parser and logit mask facade.

Split into:
- `engine.grammar_schema`: JSON Schema & value validation + question schema compiler
- `engine.grammar_ir`: compiled schema IR, limits, and immutable `GrammarState` types
- `engine.grammar_json`: compiled `JsonSchemaGrammar` incremental state machine
- `engine.grammar_formats`: `DelimitedTableGrammar`, `YamlKeyValueGrammar`, `JsonlGrammar`, and preset factory
- `engine.grammar_mask`: `VocabIndex` and `allowed_token_mask` logit mask evaluation
"""
from __future__ import annotations

from engine.grammar_formats import (
    DelimitedTableGrammar,
    JsonlGrammar,
    JsonlState,
    YamlKeyValueGrammar,
    create_structured_grammar,
)
from engine.grammar_ir import MAX_GRAMMAR_CACHE_ENTRIES, CompiledLiterals, GrammarState
from engine.grammar_json import JsonSchemaGrammar
from engine.grammar_mask import VocabIndex, allowed_token_mask
from engine.grammar_schema import (
    SchemaError,
    resolve_local_ref,
    schema_from_questions,
    validate_json_value,
    validate_schema,
)

_CompiledLiterals = CompiledLiterals
_MAX_GRAMMAR_CACHE_ENTRIES = MAX_GRAMMAR_CACHE_ENTRIES

__all__ = [
    "DelimitedTableGrammar",
    "GrammarState",
    "JsonSchemaGrammar",
    "JsonlGrammar",
    "JsonlState",
    "SchemaError",
    "VocabIndex",
    "YamlKeyValueGrammar",
    "allowed_token_mask",
    "create_structured_grammar",
    "resolve_local_ref",
    "schema_from_questions",
    "validate_json_value",
    "validate_schema",
]
