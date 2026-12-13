"""T916 / T1197: Lightweight incremental JSON / JSON Schema state-machine parser and logit mask facade.

Split into:
- `engine.grammar_schema`: JSON Schema & value validation + question schema compiler
- `engine.grammar`: compiled schema IR and incremental `JsonSchemaGrammar` state machine
- `engine.grammar_mask`: `VocabIndex` and `allowed_token_mask` logit mask evaluation
"""
from __future__ import annotations

import copy
import csv
import io
import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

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
    "allowed_token_mask",
    "create_structured_grammar",
    "schema_from_questions",
    "validate_json_value",
    "validate_schema",
]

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


class JsonSchemaGrammar:
    """Incremental JSON Schema state-machine parser for constrained token decoding."""

    _compiled_cache: OrderedDict[tuple[str, int | None], _CompiledGrammarPlan] = OrderedDict()
    _cache_hits: int = 0
    _cache_misses: int = 0
    _cache_evictions: int = 0

    @classmethod
    def cache_stats(cls) -> dict[str, int]:
        """Return bounded grammar compilation cache telemetry."""
        return {
            "hits": cls._cache_hits,
            "misses": cls._cache_misses,
            "evictions": cls._cache_evictions,
            "size": len(cls._compiled_cache),
            "maxsize": _MAX_GRAMMAR_CACHE_ENTRIES,
        }

    @classmethod
    def clear_cache(cls) -> None:
        """Clear all cached compiled grammar plans and reset cache telemetry."""
        cls._compiled_cache.clear()
        cls._cache_hits = 0
        cls._cache_misses = 0
        cls._cache_evictions = 0

    @staticmethod
    def _schema_cache_key(
        schema: dict[str, Any],
        max_string_length: int | None,
    ) -> tuple[str, int | None] | None:
        if not isinstance(schema, dict):
            return None
        try:
            canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except (TypeError, ValueError):
            return None
        return (canonical, max_string_length)

    def __init__(
        self,
        schema: dict[str, Any],
        *,
        max_string_length: int | None = None,
        use_cache: bool = True,
    ) -> None:
        self._default_max_str = max_string_length
        cache_key = self._schema_cache_key(schema, max_string_length) if use_cache else None
        cached = self._compiled_cache.get(cache_key) if cache_key is not None else None
        if cached is not None:
            assert cache_key is not None
            type(self)._compiled_cache.move_to_end(cache_key)
            type(self)._cache_hits += 1
            self.cache_hit = True
            self.schema = copy.deepcopy(cached.schema)
            self._nodes: list[_CompiledNode | None] | tuple[_CompiledNode | None, ...] = cached.nodes
            self._ref_nodes: dict[str, int] = {}
            self._root_id = cached.root_id
            self._initial_state = cached.initial_state
            self._char_cache = cached.char_cache
            self._first_chars_cache = cached.first_chars_cache
            return

        if use_cache:
            type(self)._cache_misses += 1
        self.cache_hit = False
        self.schema = validate_schema(schema)
        self._nodes = []
        self._ref_nodes = {}
        self._root_id = self._compile(self.schema)
        self._initial_state = GrammarState(frozenset({((("val", self._root_id),), 0)}))
        self._char_cache = {}
        self._first_chars_cache = {}

        if cache_key is not None:
            plan = _CompiledGrammarPlan(
                schema=copy.deepcopy(self.schema),
                nodes=tuple(self._nodes),
                root_id=self._root_id,
                initial_state=self._initial_state,
                char_cache=self._char_cache,
                first_chars_cache=self._first_chars_cache,
            )
            self._nodes = plan.nodes
            type(self)._compiled_cache[cache_key] = plan
            if len(type(self)._compiled_cache) > _MAX_GRAMMAR_CACHE_ENTRIES:
                type(self)._compiled_cache.popitem(last=False)
                type(self)._cache_evictions += 1

    def _add_node(self, node: _CompiledNode) -> int:
        assert isinstance(self._nodes, list)
        if len(self._nodes) >= _MAX_SCHEMA_NODES:
            raise SchemaError(f"Compiled schema node limit exceeded ({_MAX_SCHEMA_NODES})")
        idx = len(self._nodes)
        self._nodes.append(node)
        return idx

    def _compile(self, schema: dict[str, Any]) -> int:
        if "$ref" in schema:
            ref = schema["$ref"]
            existing = self._ref_nodes.get(ref)
            if existing is not None:
                if schema.get("nullable") is True:
                    null_id = self._add_node(_CompiledLiterals(("null",)))
                    return self._add_node(_CompiledUnion((existing, null_id)))
                return existing
            if len(self._nodes) >= _MAX_SCHEMA_NODES:
                raise SchemaError(f"Compiled schema node limit exceeded ({_MAX_SCHEMA_NODES})")
            assert isinstance(self._nodes, list)
            slot = len(self._nodes)
            self._nodes.append(None)
            self._ref_nodes[ref] = slot
            target = resolve_local_ref(ref, self.schema)
            target_id = self._compile(target)
            target_node = self._nodes[target_id]
            assert target_node is not None
            self._nodes[slot] = target_node
            if schema.get("nullable") is True:
                null_id = self._add_node(_CompiledLiterals(("null",)))
                return self._add_node(_CompiledUnion((slot, null_id)))
            return slot

        for union_key in ("anyOf", "oneOf"):
            if union_key in schema:
                member_ids = [self._compile(sub) for sub in schema[union_key]]
                if schema.get("nullable") is True:
                    member_ids.append(self._add_node(_CompiledLiterals(("null",))))
                return self._add_node(_CompiledUnion(tuple(member_ids)))

        if "enum" in schema:
            lits = [json.dumps(val, ensure_ascii=False) for val in schema["enum"]]
            if schema.get("nullable") is True and "null" not in lits:
                lits.append("null")
            return self._add_node(_CompiledLiterals(tuple(dict.fromkeys(lits))))

        raw_type = schema["type"]
        types = [raw_type] if isinstance(raw_type, str) else list(raw_type)
        if schema.get("nullable") is True and "null" not in types:
            types.append("null")

        if len(types) > 1:
            sub_ids: list[int] = []
            for t in types:
                sub = dict(schema)
                sub["type"] = t
                sub.pop("nullable", None)
                sub_ids.append(self._compile(sub))
            return self._add_node(_CompiledUnion(tuple(sub_ids)))

        t = types[0]
        if t == "null":
            return self._add_node(_CompiledLiterals(("null",)))
        if t == "boolean":
            return self._add_node(_CompiledLiterals(("true", "false")))
        if t == "integer":
            return self._add_node(_CompiledNumber(is_float=False))
        if t == "number":
            return self._add_node(_CompiledNumber(is_float=True))
        if t == "string":
            min_len = int(schema.get("minLength", 0))
            max_len = schema.get("maxLength", self._default_max_str)
            raw_pat = schema.get("pattern")
            compiled_pat = re.compile(raw_pat) if isinstance(raw_pat, str) else None
            return self._add_node(_CompiledString(min_length=min_len, max_length=max_len, pattern=compiled_pat))
        if t == "array":
            item_id = self._compile(schema["items"])
            return self._add_node(
                _CompiledArray(
                    item_id=item_id,
                    min_items=schema.get("minItems", 0),
                    max_items=schema.get("maxItems"),
                )
            )
        if t == "object":
            props = schema.get("properties") or {}
            prop_entries: list[tuple[str, str, int]] = []
            for key, prop_schema in props.items():
                cid = self._compile(prop_schema)
                prop_entries.append((key, json.dumps(key, ensure_ascii=False), cid))
            req = frozenset(schema.get("required") or ())
            return self._add_node(
                _CompiledObject(
                    prop_ids=tuple(prop_entries),
                    required_keys=req,
                    key_to_schema=tuple((k, cid) for k, _, cid in prop_entries),
                )
            )
        raise SchemaError(f"Unsupported type during compilation: {t!r}")

    def initial_state(self) -> GrammarState:
        return self._initial_state

    def _expand_val(self, schema_id: int, rest: tuple[_Frame, ...], ws: int) -> list[_Branch]:
        if len(rest) >= _MAX_STACK_DEPTH:
            return []
        node = self._nodes[schema_id]
        if node is None:
            return []
        if isinstance(node, _CompiledUnion):
            out: list[_Branch] = []
            for mid in node.member_ids:
                out.extend(self._expand_val(mid, rest, ws))
            return out
        if isinstance(node, _CompiledLiterals):
            return [((("lits", node.literals, 0),) + rest, ws)]
        if isinstance(node, _CompiledString):
            return [((("str", "open", 0, schema_id, ""),) + rest, ws)]
        if isinstance(node, _CompiledNumber):
            return [((("num", node.is_float, "start", 0),) + rest, ws)]
        if isinstance(node, _CompiledObject):
            return [((("obj_start", schema_id),) + rest, ws)]
        if isinstance(node, _CompiledArray):
            return [((("arr_start", schema_id),) + rest, ws)]
        return []

    def _step_branch(self, branch: _Branch, ch: str) -> list[_Branch]:
        stack, ws = branch
        if not stack:
            if ch in _WHITESPACE and ws < _MAX_CONSECUTIVE_WS:
                return [((), ws + 1)]
            return []

        top = stack[0]
        rest = stack[1:]
        kind = top[0]

        if kind == "val":
            if ch in _WHITESPACE:
                return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []
            out: list[_Branch] = []
            for expanded in self._expand_val(top[1], rest, 0):
                out.extend(self._step_branch(expanded, ch))
            return out

        if kind == "lits":
            lits: tuple[str, ...] = top[1]
            pos: int = top[2]
            if pos == 0 and ch in _WHITESPACE:
                return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []
            matched = tuple(s for s in lits if pos < len(s) and s[pos] == ch)
            if not matched:
                return []
            next_pos = pos + 1
            out = []
            done = any(len(s) == next_pos for s in matched)
            continuing = tuple(s for s in matched if len(s) > next_pos)
            if done:
                out.append((rest, 0))
            if continuing:
                out.append(((("lits", continuing, next_pos),) + rest, 0))
            return out

        if kind == "str":
            phase: str = top[1]
            count: int = top[2]
            str_schema_id: int = top[3]
            buf: str = top[4]
            snode = self._nodes[str_schema_id]
            assert isinstance(snode, _CompiledString)
            min_len = snode.min_length
            max_len = snode.max_length
            pat = snode.pattern
            if phase == "open":
                if ch in _WHITESPACE:
                    return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []
                if ch == '"':
                    return [((("str", "body", 0, str_schema_id, ""),) + rest, 0)]
                return []
            if phase == "body":
                if ch == '"':
                    if count < min_len:
                        return []
                    if pat is not None and pat.search(buf) is None:
                        return []
                    return [(rest, 0)]
                if max_len is not None and count >= max_len:
                    return []
                if ch == "\\":
                    return [((("str", "esc", count + 1, str_schema_id, buf),) + rest, 0)]
                if ord(ch) >= 0x20:
                    next_buf = (buf + ch) if pat is not None else ""
                    return [((("str", "body", count + 1, str_schema_id, next_buf),) + rest, 0)]
                return []
            if phase == "esc":
                if ch == "u":
                    return [((("str", "u1", count, str_schema_id, buf),) + rest, 0)]
                if ch in _ESCAPE_CHARS:
                    esc_map = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
                    next_buf = (buf + esc_map.get(ch, ch)) if pat is not None else ""
                    return [((("str", "body", count, str_schema_id, next_buf),) + rest, 0)]
                return []
            if phase in ("u1", "u2", "u3", "u4"):
                if ch in _HEX_DIGITS:
                    nxt = {"u1": "u2", "u2": "u3", "u3": "u4", "u4": "body"}[phase]
                    return [((("str", nxt, count, str_schema_id, buf),) + rest, 0)]
                return []
            return []

        if kind == "num":
            is_float: bool = top[1]
            phase = top[2]
            digits: int = top[3]
            if phase == "start":
                if ch in _WHITESPACE:
                    return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []
                if ch == "-":
                    return [((("num", is_float, "neg", 0),) + rest, 0)]
                if ch == "0":
                    return [((("num", is_float, "zero", 1),) + rest, 0)]
                if ch in _NONZERO_DIGITS:
                    return [((("num", is_float, "int", 1),) + rest, 0)]
                return []
            if phase == "neg":
                if ch == "0":
                    return [((("num", is_float, "zero", 1),) + rest, 0)]
                if ch in _NONZERO_DIGITS:
                    return [((("num", is_float, "int", 1),) + rest, 0)]
                return []
            if phase == "zero":
                out = []
                if is_float and ch == ".":
                    out.append(((("num", is_float, "dot", digits),) + rest, 0))
                if is_float and ch in ("e", "E"):
                    out.append(((("num", is_float, "exp", digits),) + rest, 0))
                out.extend(self._step_branch((rest, 0), ch))
                return out
            if phase == "int":
                out = []
                if ch in _DIGITS and digits < _MAX_NUMBER_DIGITS:
                    out.append(((("num", is_float, "int", digits + 1),) + rest, 0))
                if is_float and ch == ".":
                    out.append(((("num", is_float, "dot", digits),) + rest, 0))
                if is_float and ch in ("e", "E"):
                    out.append(((("num", is_float, "exp", digits),) + rest, 0))
                out.extend(self._step_branch((rest, 0), ch))
                return out
            if phase == "dot":
                if ch in _DIGITS and digits < _MAX_NUMBER_DIGITS:
                    return [((("num", is_float, "frac", digits + 1),) + rest, 0)]
                return []
            if phase == "frac":
                out = []
                if ch in _DIGITS and digits < _MAX_NUMBER_DIGITS:
                    out.append(((("num", is_float, "frac", digits + 1),) + rest, 0))
                if ch in ("e", "E"):
                    out.append(((("num", is_float, "exp", digits),) + rest, 0))
                out.extend(self._step_branch((rest, 0), ch))
                return out
            if phase == "exp":
                if ch in ("+", "-"):
                    return [((("num", is_float, "exp_sign", digits),) + rest, 0)]
                if ch in _DIGITS:
                    return [((("num", is_float, "exp_dig1", digits + 1),) + rest, 0)]
                return []
            if phase == "exp_sign":
                if ch in _DIGITS:
                    return [((("num", is_float, "exp_dig1", digits + 1),) + rest, 0)]
                return []
            if phase == "exp_dig1":
                out = []
                if ch in _DIGITS:
                    out.append(((("num", is_float, "exp_dig2", digits + 1),) + rest, 0))
                out.extend(self._step_branch((rest, 0), ch))
                return out
            if phase == "exp_dig2":
                return self._step_branch((rest, 0), ch)
            return []

        if kind == "obj_start":
            if ch in _WHITESPACE:
                return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []
            if ch == "{":
                return [((("obj_key_or_end", top[1], frozenset(), False),) + rest, 0)]
            return []

        if kind == "obj_key_or_end":
            schema_id: int = top[1]
            seen: frozenset[str] = top[2]
            must_have_key: bool = top[3]
            if ch in _WHITESPACE:
                return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []
            obj = self._nodes[schema_id]
            assert isinstance(obj, _CompiledObject)
            out = []
            if ch == "}" and not must_have_key and obj.required_keys.issubset(seen):
                out.append((rest, 0))
            if ch == '"':
                remaining = tuple(entry for entry in obj.prop_ids if entry[0] not in seen)
                if remaining:
                    # entry[1] is json-encoded key starting with '"'
                    out.append(((("obj_key_match", schema_id, seen, remaining, 1),) + rest, 0))
            return out

        if kind == "obj_key_match":
            schema_id = top[1]
            seen = top[2]
            candidates: tuple[tuple[str, str, int], ...] = top[3]
            pos = top[4]
            matched_cands = tuple(c for c in candidates if pos < len(c[1]) and c[1][pos] == ch)
            if not matched_cands:
                return []
            next_pos = pos + 1
            out = []
            still: list[tuple[str, str, int]] = []
            for cand in matched_cands:
                if len(cand[1]) == next_pos:
                    out.append(((("obj_colon", schema_id, seen | {cand[0]}, cand[2]),) + rest, 0))
                else:
                    still.append(cand)
            if still:
                out.append(((("obj_key_match", schema_id, seen, tuple(still), next_pos),) + rest, 0))
            return out

        if kind == "obj_colon":
            if ch in _WHITESPACE:
                return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []
            if ch == ":":
                schema_id, seen, child_id = top[1], top[2], top[3]
                return [((("val", child_id), ("obj_after_val", schema_id, seen)) + rest, 0)]
            return []

        if kind == "obj_after_val":
            if ch in _WHITESPACE:
                return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []
            schema_id, seen = top[1], top[2]
            obj = self._nodes[schema_id]
            assert isinstance(obj, _CompiledObject)
            if ch == "}" and obj.required_keys.issubset(seen):
                return [(rest, 0)]
            if ch == ",":
                has_more = any(entry[0] not in seen for entry in obj.prop_ids)
                if has_more:
                    return [((("obj_key_or_end", schema_id, seen, True),) + rest, 0)]
            return []

        if kind == "arr_start":
            if ch in _WHITESPACE:
                return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []
            if ch == "[":
                return [((("arr_item_or_end", top[1], 0, False),) + rest, 0)]
            return []

        if kind == "arr_item_or_end":
            schema_id, count, must_have_item = top[1], top[2], top[3]
            if ch in _WHITESPACE:
                return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []
            arr = self._nodes[schema_id]
            assert isinstance(arr, _CompiledArray)
            out = []
            if ch == "]" and not must_have_item and count >= arr.min_items:
                out.append((rest, 0))
            if arr.max_items is None or count < arr.max_items:
                item_branch: _Branch = ((("val", arr.item_id), ("arr_after_item", schema_id, count + 1)) + rest, 0)
                out.extend(self._step_branch(item_branch, ch))
            return out

        if kind == "arr_after_item":
            schema_id, count = top[1], top[2]
            if ch in _WHITESPACE:
                return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []
            arr = self._nodes[schema_id]
            assert isinstance(arr, _CompiledArray)
            if ch == "]" and count >= arr.min_items:
                return [(rest, 0)]
            if ch == "," and (arr.max_items is None or count < arr.max_items):
                return [((("arr_item_or_end", schema_id, count, True),) + rest, 0)]
            return []

        return []

    def advance_char(self, state: GrammarState, ch: str) -> GrammarState:
        """Advance parser state by a single character."""
        key = (state, ch)
        cached = self._char_cache.get(key)
        if cached is not None:
            return cached
        next_branches: set[_Branch] = set()
        for branch in state.branches:
            next_branches.update(self._step_branch(branch, ch))
        nxt = GrammarState(frozenset(next_branches))
        if len(self._char_cache) < 65536:
            self._char_cache[key] = nxt
        return nxt

    def advance_text(self, state: GrammarState, text: str) -> GrammarState:
        """Advance parser state by a string of characters."""
        cur = state
        for ch in text:
            cur = self.advance_char(cur, ch)
            if cur.is_dead():
                return cur
        return cur

    def _is_pure_string_body(self, state: GrammarState) -> int | None:
        """If every branch is in free-form string body with room left, return remaining max length (-1 for unbounded)."""
        if len(state.branches) != 1:
            return None
        stack, _ = next(iter(state.branches))
        if not stack or stack[0][0] != "str" or stack[0][1] != "body":
            return None
        count: int = stack[0][2]
        snode = self._nodes[stack[0][3]]
        assert isinstance(snode, _CompiledString)
        if snode.pattern is not None:
            return None
        max_len = snode.max_length
        if max_len is None:
            return -1
        return max(0, max_len - count)

    def _allowed_first_chars_branch(self, branch: _Branch) -> set[str] | None:
        """Return set of allowed next chars, or None to signify 'any printable non-control char (string body)'."""
        stack, ws = branch
        if not stack:
            return set(_WHITESPACE) if ws < _MAX_CONSECUTIVE_WS else set()

        top = stack[0]
        rest = stack[1:]
        kind = top[0]
        ws_set = set(_WHITESPACE) if ws < _MAX_CONSECUTIVE_WS else set()

        if kind == "val":
            chars = set(ws_set)
            for expanded in self._expand_val(top[1], rest, 0):
                sub = self._allowed_first_chars_branch(expanded)
                if sub is None:
                    return None
                chars.update(sub)
            return chars

        if kind == "lits":
            lits, pos = top[1], top[2]
            chars = set(ws_set) if pos == 0 else set()
            for s in lits:
                if pos < len(s):
                    chars.add(s[pos])
            return chars

        if kind == "str":
            phase = top[1]
            if phase == "open":
                return ws_set | {'"'}
            if phase == "body":
                return None  # any printable char + '"' + '\\'
            if phase == "esc":
                return set(_ESCAPE_CHARS)
            if phase in ("u1", "u2", "u3", "u4"):
                return set(_HEX_DIGITS)
            return set()

        if kind == "num":
            is_float, phase, digits = top[1], top[2], top[3]
            if phase == "start":
                return ws_set | {"-", "0"} | _NONZERO_DIGITS
            if phase == "neg":
                return {"0"} | _NONZERO_DIGITS
            if phase == "zero":
                chars = set()
                if is_float:
                    chars.update({".", "e", "E"})
                parent = self._allowed_first_chars_branch((rest, 0))
                if parent is None:
                    return None
                chars.update(parent)
                return chars
            if phase == "int":
                chars = set(_DIGITS) if digits < _MAX_NUMBER_DIGITS else set()
                if is_float:
                    chars.update({".", "e", "E"})
                parent = self._allowed_first_chars_branch((rest, 0))
                if parent is None:
                    return None
                chars.update(parent)
                return chars
            if phase == "dot":
                return set(_DIGITS) if digits < _MAX_NUMBER_DIGITS else set()
            if phase == "frac":
                chars = set(_DIGITS) if digits < _MAX_NUMBER_DIGITS else set()
                chars.update({"e", "E"})
                parent = self._allowed_first_chars_branch((rest, 0))
                if parent is None:
                    return None
                chars.update(parent)
                return chars
            if phase == "exp":
                return {"+", "-"} | _DIGITS
            if phase == "exp_sign":
                return set(_DIGITS)
            if phase == "exp_dig1":
                chars = set(_DIGITS)
                parent = self._allowed_first_chars_branch((rest, 0))
                if parent is None:
                    return None
                chars.update(parent)
                return chars
            if phase == "exp_dig2":
                return self._allowed_first_chars_branch((rest, 0))
            return set()

        if kind == "obj_start":
            return ws_set | {"{"}

        if kind == "obj_key_or_end":
            schema_id, seen, must_have_key = top[1], top[2], top[3]
            obj = self._nodes[schema_id]
            assert isinstance(obj, _CompiledObject)
            chars = set(ws_set)
            if not must_have_key and obj.required_keys.issubset(seen):
                chars.add("}")
            if any(entry[0] not in seen for entry in obj.prop_ids):
                chars.add('"')
            return chars

        if kind == "obj_key_match":
            candidates, pos = top[3], top[4]
            return {c[1][pos] for c in candidates if pos < len(c[1])}

        if kind == "obj_colon":
            return ws_set | {":"}

        if kind == "obj_after_val":
            schema_id, seen = top[1], top[2]
            obj = self._nodes[schema_id]
            assert isinstance(obj, _CompiledObject)
            chars = set(ws_set)
            if obj.required_keys.issubset(seen):
                chars.add("}")
            if any(entry[0] not in seen for entry in obj.prop_ids):
                chars.add(",")
            return chars

        if kind == "arr_start":
            return ws_set | {"["}

        if kind == "arr_item_or_end":
            schema_id, count, must_have_item = top[1], top[2], top[3]
            arr = self._nodes[schema_id]
            assert isinstance(arr, _CompiledArray)
            chars = set(ws_set)
            if not must_have_item and count >= arr.min_items:
                chars.add("]")
            if arr.max_items is None or count < arr.max_items:
                sub = self._allowed_first_chars_branch(
                    ((("val", arr.item_id), ("arr_after_item", schema_id, count + 1)) + rest, 0)
                )
                if sub is None:
                    return None
                chars.update(sub)
            return chars

        if kind == "arr_after_item":
            schema_id, count = top[1], top[2]
            arr = self._nodes[schema_id]
            assert isinstance(arr, _CompiledArray)
            chars = set(ws_set)
            if count >= arr.min_items:
                chars.add("]")
            if arr.max_items is None or count < arr.max_items:
                chars.add(",")
            return chars

        return set()

    def allowed_first_chars(self, state: GrammarState) -> frozenset[str] | None:
        """Return exact set of allowed next characters, or None if any printable string-body char is valid."""
        cached = self._first_chars_cache.get(state)
        if cached is not None:
            return cached
        chars: set[str] = set()
        for branch in state.branches:
            sub = self._allowed_first_chars_branch(branch)
            if sub is None:
                return None
            chars.update(sub)
        frozen = frozenset(chars)
        if len(self._first_chars_cache) < 16384:
            self._first_chars_cache[state] = frozen
        return frozen


# ---------------------------------------------------------------------------
# T1288: Lightweight CSV / TSV / YAML structured grammar presets & parsers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DelimitedState:
    header_pos: int  # offset in required header prefix (len(header) once satisfied)
    col_idx: int
    in_quotes: bool
    after_quote: bool
    has_cell_char: bool
    row_count: int


class DelimitedTableGrammar:
    """T1288: Incremental CSV / TSV grammar enforcing column count and optional header."""

    def __init__(
        self,
        *,
        delimiter: str = ",",
        columns: list[str] | None = None,
        num_columns: int | None = None,
        require_header: bool = True,
        min_rows: int = 1,
    ) -> None:
        if delimiter not in (",", "\t"):
            raise SchemaError("delimiter must be ',' (CSV) or '\\t' (TSV)")
        if columns is not None:
            if not columns or any(not c.strip() for c in columns):
                raise SchemaError("columns must be a non-empty list of non-empty names")
            self.columns: tuple[str, ...] | None = tuple(c.strip() for c in columns)
            self.num_columns = len(self.columns)
        elif num_columns is not None and num_columns > 0:
            self.columns = None
            self.num_columns = int(num_columns)
        else:
            raise SchemaError("Specify either columns or a positive num_columns")
        if min_rows < 0:
            raise SchemaError("min_rows must be non-negative")
        self.delimiter = delimiter
        self.require_header = bool(require_header and self.columns is not None)
        self.min_rows = min_rows
        self._header_prefix = (
            delimiter.join(self.columns) + "\n" if self.require_header and self.columns else ""
        )

    def initial_state(self) -> _DelimitedState:
        return _DelimitedState(
            header_pos=0,
            col_idx=0,
            in_quotes=False,
            after_quote=False,
            has_cell_char=False,
            row_count=0,
        )

    def _step_char(self, state: _DelimitedState, ch: str) -> _DelimitedState | None:
        if ch == "\r":
            return state
        if state.header_pos < len(self._header_prefix):
            if ch != self._header_prefix[state.header_pos]:
                return None
            return _DelimitedState(
                header_pos=state.header_pos + 1,
                col_idx=0,
                in_quotes=False,
                after_quote=False,
                has_cell_char=False,
                row_count=0,
            )

        if state.in_quotes:
            if ch == '"':
                return _DelimitedState(
                    header_pos=state.header_pos,
                    col_idx=state.col_idx,
                    in_quotes=False,
                    after_quote=True,
                    has_cell_char=True,
                    row_count=state.row_count,
                )
            if ch == "\n":
                return None
            return _DelimitedState(
                header_pos=state.header_pos,
                col_idx=state.col_idx,
                in_quotes=True,
                after_quote=False,
                has_cell_char=True,
                row_count=state.row_count,
            )

        if state.after_quote:
            if ch == '"':
                # Escaped quote inside quoted CSV field
                return _DelimitedState(
                    header_pos=state.header_pos,
                    col_idx=state.col_idx,
                    in_quotes=True,
                    after_quote=False,
                    has_cell_char=True,
                    row_count=state.row_count,
                )
            if ch == self.delimiter:
                if state.col_idx + 1 >= self.num_columns:
                    return None
                return _DelimitedState(
                    header_pos=state.header_pos,
                    col_idx=state.col_idx + 1,
                    in_quotes=False,
                    after_quote=False,
                    has_cell_char=False,
                    row_count=state.row_count,
                )
            if ch == "\n":
                if state.col_idx != self.num_columns - 1:
                    return None
                return _DelimitedState(
                    header_pos=state.header_pos,
                    col_idx=0,
                    in_quotes=False,
                    after_quote=False,
                    has_cell_char=False,
                    row_count=state.row_count + 1,
                )
            return None

        if ch == '"' and not state.has_cell_char and self.delimiter == ",":
            return _DelimitedState(
                header_pos=state.header_pos,
                col_idx=state.col_idx,
                in_quotes=True,
                after_quote=False,
                has_cell_char=True,
                row_count=state.row_count,
            )

        if ch == self.delimiter:
            if state.col_idx + 1 >= self.num_columns:
                return None
            return _DelimitedState(
                header_pos=state.header_pos,
                col_idx=state.col_idx + 1,
                in_quotes=False,
                after_quote=False,
                has_cell_char=False,
                row_count=state.row_count,
            )

        if ch == "\n":
            if state.col_idx != self.num_columns - 1:
                return None
            return _DelimitedState(
                header_pos=state.header_pos,
                col_idx=0,
                in_quotes=False,
                after_quote=False,
                has_cell_char=False,
                row_count=state.row_count + 1,
            )

        if ord(ch) < 0x20:
            return None
        return _DelimitedState(
            header_pos=state.header_pos,
            col_idx=state.col_idx,
            in_quotes=False,
            after_quote=False,
            has_cell_char=True,
            row_count=state.row_count,
        )

    def step(self, state: _DelimitedState, text: str) -> _DelimitedState | None:
        cur: _DelimitedState | None = state
        for ch in text:
            if cur is None:
                return None
            cur = self._step_char(cur, ch)
        return cur

    def is_accepting(self, state: _DelimitedState) -> bool:
        if state.header_pos < len(self._header_prefix):
            return False
        if state.in_quotes:
            return False
        if state.col_idx == 0 and not state.has_cell_char:
            return state.row_count >= self.min_rows
        if state.col_idx == self.num_columns - 1:
            return (state.row_count + 1) >= self.min_rows
        return False

    def allowed_first_chars(self, state: _DelimitedState) -> frozenset[str] | None:
        if state.header_pos < len(self._header_prefix):
            return frozenset({self._header_prefix[state.header_pos]})
        if state.after_quote:
            allowed = {'"'}
            if state.col_idx + 1 < self.num_columns:
                allowed.add(self.delimiter)
            if state.col_idx == self.num_columns - 1:
                allowed.add("\n")
            return frozenset(allowed)
        return None

    def parse(self, text: str) -> list[dict[str, str]] | list[list[str]]:
        state = self.step(self.initial_state(), text)
        if state is None or not self.is_accepting(state):
            raise SchemaError("Delimited output does not satisfy grammar")
        reader = csv.reader(io.StringIO(text.strip()), delimiter=self.delimiter)
        rows = [row for row in reader if row]
        if self.require_header and self.columns is not None:
            if not rows or tuple(rows[0]) != self.columns:
                raise SchemaError("Delimited header mismatch")
            data_rows = rows[1:]
            result_dicts: list[dict[str, str]] = []
            for row in data_rows:
                if len(row) != self.num_columns:
                    raise SchemaError(f"Expected {self.num_columns} columns, got {len(row)}")
                result_dicts.append(dict(zip(self.columns, row, strict=True)))
            return result_dicts
        for row in rows:
            if len(row) != self.num_columns:
                raise SchemaError(f"Expected {self.num_columns} columns, got {len(row)}")
        return rows


_YAML_KEY_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


@dataclass(frozen=True)
class _YamlState:
    phase: str  # "line_start" | "key" | "after_colon" | "value" | "list_space" | "list_item"
    current_key: str
    seen_keys: frozenset[str]
    has_list_parent: bool


class YamlKeyValueGrammar:
    """T1288: Lightweight YAML key-value / flat list grammar with zero-dependency parser."""

    def __init__(
        self,
        *,
        allowed_keys: list[str] | None = None,
        required_keys: list[str] | None = None,
    ) -> None:
        if allowed_keys is not None:
            if not allowed_keys or any(not k or any(c not in _YAML_KEY_CHARS for c in k) for k in allowed_keys):
                raise SchemaError("allowed_keys must be non-empty valid YAML identifier keys")
            self.allowed_keys: frozenset[str] | None = frozenset(allowed_keys)
        else:
            self.allowed_keys = None
        if required_keys is not None:
            if any(not k or any(c not in _YAML_KEY_CHARS for c in k) for k in required_keys):
                raise SchemaError("required_keys must be valid YAML identifier keys")
            self.required_keys: frozenset[str] = frozenset(required_keys)
            if self.allowed_keys is not None and not self.required_keys.issubset(self.allowed_keys):
                raise SchemaError("required_keys must be a subset of allowed_keys")
        else:
            self.required_keys = frozenset()

    def initial_state(self) -> _YamlState:
        return _YamlState(
            phase="line_start",
            current_key="",
            seen_keys=frozenset(),
            has_list_parent=False,
        )

    def _is_valid_key_prefix(self, prefix: str) -> bool:
        if self.allowed_keys is None:
            return True
        return any(k.startswith(prefix) for k in self.allowed_keys)

    def _step_char(self, state: _YamlState, ch: str) -> _YamlState | None:
        if ch == "\r":
            return state
        if state.phase == "line_start":
            if ch == "\n":
                return state
            if ch == " " and state.has_list_parent:
                return _YamlState("list_space", "", state.seen_keys, True)
            if ch == "-" and state.has_list_parent:
                return _YamlState("list_item", "", state.seen_keys, True)
            if ch in _YAML_KEY_CHARS and self._is_valid_key_prefix(ch):
                return _YamlState("key", ch, state.seen_keys, state.has_list_parent)
            return None

        if state.phase == "list_space":
            if ch == " ":
                return state
            if ch == "-":
                return _YamlState("list_item", "", state.seen_keys, True)
            return None

        if state.phase == "list_item":
            if ch == "\n":
                return _YamlState("line_start", "", state.seen_keys, True)
            if ord(ch) >= 0x20:
                return state
            return None

        if state.phase == "key":
            if ch == ":":
                if self.allowed_keys is not None and state.current_key not in self.allowed_keys:
                    return None
                return _YamlState(
                    "after_colon",
                    state.current_key,
                    state.seen_keys | {state.current_key},
                    True,
                )
            if ch in _YAML_KEY_CHARS:
                nxt = state.current_key + ch
                if self._is_valid_key_prefix(nxt):
                    return _YamlState("key", nxt, state.seen_keys, state.has_list_parent)
            return None

        if state.phase == "after_colon":
            if ch == "\n":
                return _YamlState("line_start", "", state.seen_keys, True)
            if ch == " ":
                return _YamlState("value", state.current_key, state.seen_keys, False)
            return None

        if state.phase == "value":
            if ch == "\n":
                return _YamlState("line_start", "", state.seen_keys, False)
            if ord(ch) >= 0x20:
                return state
            return None

        return None

    def step(self, state: _YamlState, text: str) -> _YamlState | None:
        cur: _YamlState | None = state
        for ch in text:
            if cur is None:
                return None
            cur = self._step_char(cur, ch)
        return cur

    def is_accepting(self, state: _YamlState) -> bool:
        if state.phase not in ("line_start", "after_colon", "value", "list_item"):
            return False
        if not state.seen_keys:
            return False
        return self.required_keys.issubset(state.seen_keys)

    def allowed_first_chars(self, state: _YamlState) -> frozenset[str] | None:
        if state.phase == "after_colon":
            return frozenset({" ", "\n"})
        if state.phase == "list_space":
            return frozenset({" ", "-"})
        return None

    @staticmethod
    def _coerce_scalar(raw: str) -> Any:
        s = raw.strip()
        if not s or s.lower() in ("null", "~"):
            return None
        if s.lower() == "true":
            return True
        if s.lower() == "false":
            return False
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            return s[1:-1]
        if re.fullmatch(r"-?\d+", s):
            return int(s)
        if re.fullmatch(r"-?\d+\.\d+", s):
            return float(s)
        return s

    def parse(self, text: str) -> dict[str, Any]:
        state = self.step(self.initial_state(), text)
        if state is None or not self.is_accepting(state):
            raise SchemaError("YAML output does not satisfy grammar")
        result: dict[str, Any] = {}
        current_list_key: str | None = None
        for raw_line in text.splitlines():
            line = raw_line.rstrip()
            if not line.strip():
                continue
            stripped = line.lstrip()
            if stripped.startswith("- ") or stripped == "-":
                if current_list_key is None:
                    raise SchemaError("YAML list item without parent key")
                item_val = self._coerce_scalar(stripped[1:].strip())
                if not isinstance(result.get(current_list_key), list):
                    result[current_list_key] = []
                result[current_list_key].append(item_val)
                continue
            if ":" not in line:
                raise SchemaError(f"Malformed YAML line: {line!r}")
            key, _, val = line.partition(":")
            key = key.strip()
            val_stripped = val.strip()
            if val_stripped == "":
                result[key] = []
                current_list_key = key
            else:
                result[key] = self._coerce_scalar(val_stripped)
                current_list_key = None
        return result


@dataclass(frozen=True)
class JsonlState:
    """Immutable state of the incremental JSONL / NDJSON parser."""

    record_state: GrammarState
    completed_records: int
    phase: str  # "line_start" | "in_record" | "after_record" | "dead"
    min_lines: int = 1

    def is_complete(self) -> bool:
        if self.phase == "after_record":
            return self.completed_records >= self.min_lines
        if self.phase == "line_start":
            return self.completed_records >= self.min_lines
        if self.phase == "in_record":
            return self.record_state.is_complete() and (self.completed_records + 1) >= self.min_lines
        return False

    def is_dead(self) -> bool:
        return self.phase == "dead" or (self.phase == "in_record" and self.record_state.is_dead())


class JsonlGrammar:
    """T2845: Incremental JSONL / NDJSON grammar enforcing 1+ single-line JSON records."""

    def __init__(
        self,
        item_schema: dict[str, Any] | None = None,
        *,
        min_lines: int = 1,
        max_lines: int | None = None,
        max_string_length: int | None = None,
    ) -> None:
        if min_lines < 1:
            raise SchemaError("min_lines must be >= 1")
        if max_lines is not None and max_lines < min_lines:
            raise SchemaError("max_lines must be >= min_lines")
        self.min_lines = min_lines
        self.max_lines = max_lines
        resolved_schema = item_schema if item_schema is not None else {"type": "object"}
        self.item_grammar = JsonSchemaGrammar(resolved_schema, max_string_length=max_string_length)
        self.schema = self.item_grammar.schema
        self._dead_record = GrammarState(frozenset())
        self._dead_state = JsonlState(self._dead_record, 0, "dead", min_lines)

    def initial_state(self) -> JsonlState:
        return JsonlState(
            record_state=self.item_grammar.initial_state(),
            completed_records=0,
            phase="line_start",
            min_lines=self.min_lines,
        )

    def _is_pure_string_body(self, state: JsonlState) -> int | None:
        if state.phase != "in_record":
            return None
        return self.item_grammar._is_pure_string_body(state.record_state)

    def advance_char(self, state: JsonlState, ch: str) -> JsonlState:
        if state.is_dead() or state.phase == "after_record":
            return self._dead_state

        if state.phase == "line_start":
            if ch in ("\n", "\r"):
                return self._dead_state
            if self.max_lines is not None and state.completed_records >= self.max_lines:
                return self._dead_state
            next_rec = self.item_grammar.advance_char(self.item_grammar.initial_state(), ch)
            if next_rec.is_dead():
                return self._dead_state
            return JsonlState(
                record_state=next_rec,
                completed_records=state.completed_records,
                phase="in_record",
                min_lines=self.min_lines,
            )

        if state.phase == "in_record":
            if ch == "\n":
                if not state.record_state.is_complete():
                    return self._dead_state
                new_count = state.completed_records + 1
                if self.max_lines is not None and new_count >= self.max_lines:
                    return JsonlState(
                        record_state=self._dead_record,
                        completed_records=new_count,
                        phase="after_record",
                        min_lines=self.min_lines,
                    )
                return JsonlState(
                    record_state=self.item_grammar.initial_state(),
                    completed_records=new_count,
                    phase="line_start",
                    min_lines=self.min_lines,
                )
            if ch == "\r":
                return self._dead_state
            next_rec = self.item_grammar.advance_char(state.record_state, ch)
            if next_rec.is_dead():
                return self._dead_state
            return JsonlState(
                record_state=next_rec,
                completed_records=state.completed_records,
                phase="in_record",
                min_lines=self.min_lines,
            )

        return self._dead_state

    def advance_text(self, state: JsonlState, text: str) -> JsonlState:
        cur = state
        for ch in text:
            cur = self.advance_char(cur, ch)
            if cur.is_dead():
                return cur
        return cur

    def allowed_first_chars(self, state: JsonlState) -> frozenset[str] | None:
        if state.is_dead() or state.phase == "after_record":
            return frozenset()
        if state.phase == "line_start":
            if self.max_lines is not None and state.completed_records >= self.max_lines:
                return frozenset()
            chars = self.item_grammar.allowed_first_chars(self.item_grammar.initial_state())
            if chars is None:
                return None
            return frozenset(c for c in chars if c not in ("\n", "\r"))
        if state.phase == "in_record":
            chars = self.item_grammar.allowed_first_chars(state.record_state)
            if chars is None:
                return None
            filtered = {c for c in chars if c not in ("\n", "\r")}
            if state.record_state.is_complete():
                filtered.add("\n")
            return frozenset(filtered)
        return frozenset()

    def parse(self, text: str) -> list[Any]:
        state = self.advance_text(self.initial_state(), text)
        if state.is_dead() or not state.is_complete():
            raise SchemaError("JSONL output does not satisfy grammar")
        return [json.loads(line) for line in text.splitlines()]


def create_structured_grammar(
    preset: str,
    *,
    columns: list[str] | None = None,
    num_columns: int | None = None,
    require_header: bool = True,
    allowed_keys: list[str] | None = None,
    required_keys: list[str] | None = None,
    item_schema: dict[str, Any] | None = None,
    min_lines: int = 1,
    max_lines: int | None = None,
) -> DelimitedTableGrammar | YamlKeyValueGrammar | JsonlGrammar:
    """T1288 / T2845: Factory for structured output presets ('csv', 'tsv', 'yaml', 'jsonl', 'ndjson')."""
    kind = preset.strip().lower()
    if kind == "csv":
        return DelimitedTableGrammar(
            delimiter=",",
            columns=columns,
            num_columns=num_columns,
            require_header=require_header,
        )
    if kind == "tsv":
        return DelimitedTableGrammar(
            delimiter="\t",
            columns=columns,
            num_columns=num_columns,
            require_header=require_header,
        )
    if kind == "yaml":
        return YamlKeyValueGrammar(allowed_keys=allowed_keys, required_keys=required_keys)
    if kind in ("jsonl", "ndjson"):
        return JsonlGrammar(item_schema, min_lines=min_lines, max_lines=max_lines)
    raise SchemaError(f"Unknown structured grammar preset: {preset!r}")
