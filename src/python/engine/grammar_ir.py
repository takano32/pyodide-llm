"""Compiled JSON Schema grammar IR, limits, and immutable parser state types."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

WHITESPACE = frozenset({" ", "\t", "\n", "\r"})
DIGITS = frozenset("0123456789")
NONZERO_DIGITS = frozenset("123456789")
HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
ESCAPE_CHARS = frozenset('"\\/bfnrtu')
MAX_CONSECUTIVE_WS = 4
MAX_NUMBER_DIGITS = 24
MAX_STACK_DEPTH = 48
MAX_SCHEMA_NODES = 1024
MAX_GRAMMAR_CACHE_ENTRIES = 128



# ---------------------------------------------------------------------------
# Compiled schema IR and immutable incremental parser state machine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledObject:
    prop_ids: tuple[tuple[str, str, int], ...]  # (raw_key, json_encoded_key, child_schema_id)
    required_keys: frozenset[str]
    key_to_schema: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class CompiledArray:
    item_id: int
    min_items: int
    max_items: int | None


@dataclass(frozen=True)
class CompiledString:
    min_length: int = 0
    max_length: int | None = None
    pattern: re.Pattern[str] | None = None


@dataclass(frozen=True)
class CompiledNumber:
    is_float: bool


@dataclass(frozen=True)
class CompiledLiterals:
    literals: tuple[str, ...]  # canonical JSON-encoded strings


@dataclass(frozen=True)
class CompiledUnion:
    member_ids: tuple[int, ...]


CompiledNode = CompiledObject | CompiledArray | CompiledString | CompiledNumber | CompiledLiterals | CompiledUnion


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

Frame = tuple[Any, ...]
# Branch is (stack_tuple, ws_count)
Branch = tuple[tuple[Frame, ...], int]


@dataclass(frozen=True)
class GrammarState:
    """Immutable state of the incremental JSON Schema parser."""

    branches: frozenset[Branch]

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
class CompiledGrammarPlan:
    """Immutable compiled schema IR and shared automaton transition caches."""

    schema: dict[str, Any]
    nodes: tuple[CompiledNode | None, ...]
    root_id: int
    initial_state: GrammarState
    char_cache: dict[tuple[GrammarState, str], GrammarState]
    first_chars_cache: dict[GrammarState, frozenset[str]]

__all__ = [
    "Branch",
    "CompiledArray",
    "CompiledGrammarPlan",
    "CompiledLiterals",
    "CompiledNode",
    "CompiledNumber",
    "CompiledObject",
    "CompiledString",
    "CompiledUnion",
    "DIGITS",
    "ESCAPE_CHARS",
    "Frame",
    "GrammarState",
    "HEX_DIGITS",
    "MAX_CONSECUTIVE_WS",
    "MAX_GRAMMAR_CACHE_ENTRIES",
    "MAX_NUMBER_DIGITS",
    "MAX_SCHEMA_NODES",
    "MAX_STACK_DEPTH",
    "NONZERO_DIGITS",
    "WHITESPACE",
]
