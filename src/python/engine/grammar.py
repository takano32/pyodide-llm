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
    _YAML_KEY_CHARS,
    DelimitedTableGrammar,
    JsonlGrammar,
    JsonlState,
    YamlKeyValueGrammar,
    _DelimitedState,
    _YamlState,
    create_structured_grammar,
)
from engine.grammar_ir import (
    _DIGITS,
    _ESCAPE_CHARS,
    _HEX_DIGITS,
    _MAX_CONSECUTIVE_WS,
    _MAX_GRAMMAR_CACHE_ENTRIES,
    _MAX_NUMBER_DIGITS,
    _MAX_SCHEMA_NODES,
    _MAX_STACK_DEPTH,
    _NONZERO_DIGITS,
    _WHITESPACE,
    GrammarState,
    _Branch,
    _CompiledArray,
    _CompiledGrammarPlan,
    _CompiledLiterals,
    _CompiledNode,
    _CompiledNumber,
    _CompiledObject,
    _CompiledString,
    _CompiledUnion,
    _Frame,
)
from engine.grammar_json import JsonSchemaGrammar
from engine.grammar_mask import VocabIndex, allowed_token_mask
from engine.grammar_schema import (
    SchemaError,
    resolve_local_ref,
    schema_from_questions,
    validate_json_value,
    validate_schema,
)

__all__ = [
    "DelimitedTableGrammar",
    "GrammarState",
    "JsonSchemaGrammar",
    "JsonlGrammar",
    "JsonlState",
    "SchemaError",
    "VocabIndex",
    "YamlKeyValueGrammar",
    "_Branch",
    "_CompiledArray",
    "_CompiledGrammarPlan",
    "_CompiledLiterals",
    "_CompiledNode",
    "_CompiledNumber",
    "_CompiledObject",
    "_CompiledString",
    "_CompiledUnion",
    "_DIGITS",
    "_DelimitedState",
    "_ESCAPE_CHARS",
    "_Frame",
    "_HEX_DIGITS",
    "_MAX_CONSECUTIVE_WS",
    "_MAX_GRAMMAR_CACHE_ENTRIES",
    "_MAX_NUMBER_DIGITS",
    "_MAX_SCHEMA_NODES",
    "_MAX_STACK_DEPTH",
    "_NONZERO_DIGITS",
    "_WHITESPACE",
    "_YAML_KEY_CHARS",
    "_YamlState",
    "allowed_token_mask",
    "create_structured_grammar",
    "resolve_local_ref",
    "schema_from_questions",
    "validate_json_value",
    "validate_schema",
]
