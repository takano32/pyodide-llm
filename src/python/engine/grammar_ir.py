"""Compiled JSON Schema grammar IR, limits, and immutable parser state types."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_WHITESPACE = frozenset({" ", "\t", "\n", "\r"})
_DIGITS = frozenset("0123456789")
_NONZERO_DIGITS = frozenset("123456789")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_ESCAPE_CHARS = frozenset('"\\/bfnrtu')
_MAX_CONSECUTIVE_WS = 4
_MAX_NUMBER_DIGITS = 24
_MAX_STACK_DEPTH = 48
_MAX_SCHEMA_NODES = 1024
_MAX_GRAMMAR_CACHE_ENTRIES = 128



# ---------------------------------------------------------------------------
# Compiled schema IR and immutable incremental parser state machine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CompiledObject:
    prop_ids: tuple[tuple[str, str, int], ...]  # (raw_key, json_encoded_key, child_schema_id)
    required_keys: frozenset[str]
    key_to_schema: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class _CompiledArray:
    item_id: int
    min_items: int
    max_items: int | None


@dataclass(frozen=True)
class _CompiledString:
    min_length: int = 0
    max_length: int | None = None
    pattern: re.Pattern[str] | None = None


@dataclass(frozen=True)
class _CompiledNumber:
    is_float: bool


@dataclass(frozen=True)
class _CompiledLiterals:
    literals: tuple[str, ...]  # canonical JSON-encoded strings


@dataclass(frozen=True)
class _CompiledUnion:
    member_ids: tuple[int, ...]


_CompiledNode = _CompiledObject | _CompiledArray | _CompiledString | _CompiledNumber | _CompiledLiterals | _CompiledUnion


# Stack frame tuples (plain tuples for fast hashing and equality):
# ("val", schema_id)
# ("lits", literals_tuple, pos)
# ("str", phase, count)  where phase in ("open", "body", "esc", "u1", "u2", "u3", "u4")
# ("num", is_float, phase, digits) where phase in ("start", "neg", "zero", "int", "dot", "frac", "exp", "exp_sign", "exp_dig")
# ("obj_start", schema_id)
# ("obj_key_or_end", schema_id, seen_frozenset, must_have_key)
# ("obj_key_match", schema_id, seen_frozenset, candidates_tuple, pos)  # candidates: tuple[(raw_key, json_key, child_id)]
# ("obj_colon", schema_id, seen_frozenset, child_id)
# ("obj_after_val", schema_id, seen_frozenset)
# ("arr_start", schema_id)
# ("arr_item_or_end", schema_id, count, must_have_item)
# ("arr_after_item", schema_id, count)

_Frame = tuple[Any, ...]
# Branch is (stack_tuple, ws_count)
_Branch = tuple[tuple[_Frame, ...], int]


@dataclass(frozen=True)
class GrammarState:
    """Immutable state of the incremental JSON Schema parser."""

    branches: frozenset[_Branch]

    def is_complete(self) -> bool:
        """True if at least one active branch has completed a valid root JSON value."""
        for stack, _ in self.branches:
            if len(stack) == 0:
                return True
            if len(stack) == 1 and stack[0][0] == "num" and stack[0][2] in ("zero", "int", "frac", "exp_dig1", "exp_dig2"):
                return True
        return False

    def is_dead(self) -> bool:
        """True if no valid continuation exists."""
        return len(self.branches) == 0


@dataclass(frozen=True)
class _CompiledGrammarPlan:
    """Immutable compiled schema IR and shared automaton transition caches."""

    schema: dict[str, Any]
    nodes: tuple[_CompiledNode | None, ...]
    root_id: int
    initial_state: GrammarState
    char_cache: dict[tuple[GrammarState, str], GrammarState]
    first_chars_cache: dict[GrammarState, frozenset[str]]

__all__ = [
    "GrammarState",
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
]
