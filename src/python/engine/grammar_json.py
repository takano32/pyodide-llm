"""Compiled JSON Schema incremental state-machine parser."""
from __future__ import annotations

import copy
import json
import re
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, ClassVar, cast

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
from engine.grammar_schema import SchemaError, resolve_local_ref, validate_schema


class JsonSchemaGrammar:
    """Incremental JSON Schema state-machine parser for constrained token decoding."""

    _compiled_cache: ClassVar[OrderedDict[tuple[str, int | None], _CompiledGrammarPlan]] = OrderedDict()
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
        if not isinstance(cast(object, schema), dict):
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
            if cache_key is None:
                raise RuntimeError("Grammar cache hit occurred without a cache key")
            type(self)._compiled_cache.move_to_end(cache_key)
            type(self)._cache_hits += 1
            self.cache_hit = True
            self.schema = copy.deepcopy(cached.schema)
            self._nodes: list[_CompiledNode | None] | tuple[_CompiledNode | None, ...] = cached.nodes
            self._ref_nodes: dict[str, int] = {}
            self._root_id = cached.root_id
            self._initial_state = cached.initial_state
            self._char_cache: dict[tuple[GrammarState, str], GrammarState] = cached.char_cache
            self._first_chars_cache: dict[GrammarState, frozenset[str]] = cached.first_chars_cache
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
        if not isinstance(self._nodes, list):
            raise RuntimeError("Compiled grammar nodes are immutable and cannot be appended to")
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
            if not isinstance(self._nodes, list):
                raise RuntimeError("Compiled grammar nodes are immutable during $ref compilation")
            slot = len(self._nodes)
            self._nodes.append(None)
            self._ref_nodes[ref] = slot
            target = resolve_local_ref(ref, self.schema)
            target_id = self._compile(target)
            target_node = self._nodes[target_id]
            if target_node is None:
                raise RuntimeError(f"Compiled $ref target node {target_id} is None")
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
            props: dict[str, Any] = schema.get("properties") or {}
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
        if isinstance(cast(object, node), _CompiledArray):
            return [((("arr_start", schema_id),) + rest, ws)]
        return []

    def _step_ws(self, stack: tuple[_Frame, ...], ws: int) -> list[_Branch]:
        return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []

    def _step_val(self, stack: tuple[_Frame, ...], top: _Frame, rest: tuple[_Frame, ...], ws: int, ch: str) -> list[_Branch]:
        if ch in _WHITESPACE:
            return self._step_ws(stack, ws)
        out: list[_Branch] = []
        for expanded in self._expand_val(top[1], rest, 0):
            out.extend(self._step_branch(expanded, ch))
        return out

    def _step_lits(self, stack: tuple[_Frame, ...], top: _Frame, rest: tuple[_Frame, ...], ws: int, ch: str) -> list[_Branch]:
        lits: tuple[str, ...] = top[1]
        pos: int = top[2]
        if pos == 0 and ch in _WHITESPACE:
            return self._step_ws(stack, ws)
        matched = tuple(s for s in lits if pos < len(s) and s[pos] == ch)
        if not matched:
            return []
        next_pos = pos + 1
        out: list[_Branch] = []
        if any(len(s) == next_pos for s in matched):
            out.append((rest, 0))
        continuing = tuple(s for s in matched if len(s) > next_pos)
        if continuing:
            out.append(((("lits", continuing, next_pos),) + rest, 0))
        return out

    def _step_str(self, stack: tuple[_Frame, ...], top: _Frame, rest: tuple[_Frame, ...], ws: int, ch: str) -> list[_Branch]:
        phase: str = top[1]
        count: int = top[2]
        str_schema_id: int = top[3]
        buf: str = top[4]
        snode = self._nodes[str_schema_id]
        if not isinstance(snode, _CompiledString):
            raise RuntimeError(f"Expected _CompiledString node at {str_schema_id}, got {type(snode).__name__}")
        pat = snode.pattern
        if phase == "open":
            if ch in _WHITESPACE:
                return self._step_ws(stack, ws)
            return [((("str", "body", 0, str_schema_id, ""),) + rest, 0)] if ch == '"' else []
        if phase == "body":
            if ch == '"':
                if count < snode.min_length or (pat is not None and pat.search(buf) is None):
                    return []
                return [(rest, 0)]
            if snode.max_length is not None and count >= snode.max_length:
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
        if phase in ("u1", "u2", "u3", "u4") and ch in _HEX_DIGITS:
            nxt = {"u1": "u2", "u2": "u3", "u3": "u4", "u4": "body"}[phase]
            return [((("str", nxt, count, str_schema_id, buf),) + rest, 0)]
        return []

    def _step_num_prefix(self, stack: tuple[_Frame, ...], is_float: bool, phase: str, rest: tuple[_Frame, ...], ws: int, ch: str) -> list[_Branch]:
        if phase == "start":
            if ch in _WHITESPACE:
                return self._step_ws(stack, ws)
            if ch == "-":
                return [((("num", is_float, "neg", 0),) + rest, 0)]
        if ch == "0":
            return [((("num", is_float, "zero", 1),) + rest, 0)]
        if ch in _NONZERO_DIGITS:
            return [((("num", is_float, "int", 1),) + rest, 0)]
        return []

    def _step_num_exp(self, is_float: bool, phase: str, digits: int, rest: tuple[_Frame, ...], ch: str) -> list[_Branch]:
        if phase == "exp":
            if ch in ("+", "-"):
                return [((("num", is_float, "exp_sign", digits),) + rest, 0)]
            return [((("num", is_float, "exp_dig1", digits + 1),) + rest, 0)] if ch in _DIGITS else []
        if phase == "exp_sign":
            return [((("num", is_float, "exp_dig1", digits + 1),) + rest, 0)] if ch in _DIGITS else []
        if phase == "exp_dig1":
            out: list[_Branch] = [((("num", is_float, "exp_dig2", digits + 1),) + rest, 0)] if ch in _DIGITS else []
            out.extend(self._step_branch((rest, 0), ch))
            return out
        return self._step_branch((rest, 0), ch)

    def _step_num(self, stack: tuple[_Frame, ...], top: _Frame, rest: tuple[_Frame, ...], ws: int, ch: str) -> list[_Branch]:
        is_float: bool = top[1]
        phase: str = top[2]
        digits: int = top[3]
        if phase in ("start", "neg"):
            return self._step_num_prefix(stack, is_float, phase, rest, ws, ch)
        if phase in ("exp", "exp_sign", "exp_dig1", "exp_dig2"):
            return self._step_num_exp(is_float, phase, digits, rest, ch)
        if phase == "dot":
            return [((("num", is_float, "frac", digits + 1),) + rest, 0)] if (ch in _DIGITS and digits < _MAX_NUMBER_DIGITS) else []
        out: list[_Branch] = []
        if phase in ("int", "frac") and ch in _DIGITS and digits < _MAX_NUMBER_DIGITS:
            out.append(((("num", is_float, phase, digits + 1),) + rest, 0))
        if phase in ("zero", "int") and is_float and ch == ".":
            out.append(((("num", is_float, "dot", digits),) + rest, 0))
        if (phase == "frac" or is_float) and ch in ("e", "E"):
            out.append(((("num", is_float, "exp", digits),) + rest, 0))
        if phase in ("zero", "int", "frac"):
            out.extend(self._step_branch((rest, 0), ch))
        return out

    def _step_obj_start(self, stack: tuple[_Frame, ...], top: _Frame, rest: tuple[_Frame, ...], ws: int, ch: str) -> list[_Branch]:
        if ch in _WHITESPACE:
            return self._step_ws(stack, ws)
        return [((("obj_key_or_end", top[1], frozenset(), False),) + rest, 0)] if ch == "{" else []

    def _step_obj_key_or_end(self, stack: tuple[_Frame, ...], top: _Frame, rest: tuple[_Frame, ...], ws: int, ch: str) -> list[_Branch]:
        schema_id: int = top[1]
        seen: frozenset[str] = top[2]
        must_have_key: bool = top[3]
        if ch in _WHITESPACE:
            return self._step_ws(stack, ws)
        obj = self._nodes[schema_id]
        if not isinstance(obj, _CompiledObject):
            raise RuntimeError(f"Expected _CompiledObject node at {schema_id}, got {type(obj).__name__}")
        out: list[_Branch] = []
        if ch == "}" and not must_have_key and obj.required_keys.issubset(seen):
            out.append((rest, 0))
        if ch == '"':
            remaining = tuple(entry for entry in obj.prop_ids if entry[0] not in seen)
            if remaining:
                out.append(((("obj_key_match", schema_id, seen, remaining, 1),) + rest, 0))
        return out

    def _step_obj_key_match(self, _stack: tuple[_Frame, ...], top: _Frame, rest: tuple[_Frame, ...], _ws: int, ch: str) -> list[_Branch]:
        schema_id: int = top[1]
        seen: frozenset[str] = top[2]
        candidates: tuple[tuple[str, str, int], ...] = top[3]
        pos: int = top[4]
        matched_cands = tuple(c for c in candidates if pos < len(c[1]) and c[1][pos] == ch)
        if not matched_cands:
            return []
        next_pos = pos + 1
        out: list[_Branch] = []
        still: list[tuple[str, str, int]] = []
        for cand in matched_cands:
            if len(cand[1]) == next_pos:
                out.append(((("obj_colon", schema_id, seen | {cand[0]}, cand[2]),) + rest, 0))
            else:
                still.append(cand)
        if still:
            out.append(((("obj_key_match", schema_id, seen, tuple(still), next_pos),) + rest, 0))
        return out

    def _step_obj_colon(self, stack: tuple[_Frame, ...], top: _Frame, rest: tuple[_Frame, ...], ws: int, ch: str) -> list[_Branch]:
        if ch in _WHITESPACE:
            return self._step_ws(stack, ws)
        if ch == ":":
            schema_id, seen, child_id = top[1], top[2], top[3]
            return [((("val", child_id), ("obj_after_val", schema_id, seen)) + rest, 0)]
        return []

    def _step_obj_after_val(self, stack: tuple[_Frame, ...], top: _Frame, rest: tuple[_Frame, ...], ws: int, ch: str) -> list[_Branch]:
        if ch in _WHITESPACE:
            return self._step_ws(stack, ws)
        schema_id, seen = top[1], top[2]
        obj: object = self._nodes[int(schema_id)]
        if not isinstance(obj, _CompiledObject):
            raise RuntimeError(f"Expected _CompiledObject node at {schema_id}, got {type(obj).__name__}")
        if ch == "}" and obj.required_keys.issubset(seen):
            return [(rest, 0)]
        if ch == "," and any(entry[0] not in seen for entry in obj.prop_ids):
            return [((("obj_key_or_end", schema_id, seen, True),) + rest, 0)]
        return []

    def _step_arr_start(self, stack: tuple[_Frame, ...], top: _Frame, rest: tuple[_Frame, ...], ws: int, ch: str) -> list[_Branch]:
        if ch in _WHITESPACE:
            return self._step_ws(stack, ws)
        return [((("arr_item_or_end", top[1], 0, False),) + rest, 0)] if ch == "[" else []

    def _step_arr_item_or_end(self, stack: tuple[_Frame, ...], top: _Frame, rest: tuple[_Frame, ...], ws: int, ch: str) -> list[_Branch]:
        schema_id, count, must_have_item = top[1], top[2], top[3]
        if ch in _WHITESPACE:
            return self._step_ws(stack, ws)
        arr: object = self._nodes[int(schema_id)]
        if not isinstance(arr, _CompiledArray):
            raise RuntimeError(f"Expected _CompiledArray node at {schema_id}, got {type(arr).__name__}")
        out: list[_Branch] = []
        if ch == "]" and not must_have_item and count >= arr.min_items:
            out.append((rest, 0))
        if arr.max_items is None or count < arr.max_items:
            item_branch: _Branch = ((("val", arr.item_id), ("arr_after_item", schema_id, count + 1)) + rest, 0)
            out.extend(self._step_branch(item_branch, ch))
        return out

    def _step_arr_after_item(self, stack: tuple[_Frame, ...], top: _Frame, rest: tuple[_Frame, ...], ws: int, ch: str) -> list[_Branch]:
        schema_id, count = top[1], top[2]
        if ch in _WHITESPACE:
            return self._step_ws(stack, ws)
        arr: object = self._nodes[int(schema_id)]
        if not isinstance(arr, _CompiledArray):
            raise RuntimeError(f"Expected _CompiledArray node at {schema_id}, got {type(arr).__name__}")
        if ch == "]" and count >= arr.min_items:
            return [(rest, 0)]
        if ch == "," and (arr.max_items is None or count < arr.max_items):
            return [((("arr_item_or_end", schema_id, count, True),) + rest, 0)]
        return []

    _STEP_HANDLERS: ClassVar[
        dict[str, Callable[[JsonSchemaGrammar, tuple[_Frame, ...], _Frame, tuple[_Frame, ...], int, str], list[_Branch]]]
    ] = {
        "val": _step_val,
        "lits": _step_lits,
        "str": _step_str,
        "num": _step_num,
        "obj_start": _step_obj_start,
        "obj_key_or_end": _step_obj_key_or_end,
        "obj_key_match": _step_obj_key_match,
        "obj_colon": _step_obj_colon,
        "obj_after_val": _step_obj_after_val,
        "arr_start": _step_arr_start,
        "arr_item_or_end": _step_arr_item_or_end,
        "arr_after_item": _step_arr_after_item,
    }

    def _step_branch(self, branch: _Branch, ch: str) -> list[_Branch]:
        stack, ws = branch
        if not stack:
            return [((), ws + 1)] if (ch in _WHITESPACE and ws < _MAX_CONSECUTIVE_WS) else []
        top = stack[0]
        handler = self._STEP_HANDLERS.get(top[0])
        if handler is None:
            return []
        return handler(self, stack, top, stack[1:], ws, ch)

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

    def pure_string_body_remaining(self, state: GrammarState) -> int | None:
        """If every branch is in free-form string body with room left, return remaining max length (-1 for unbounded)."""
        if len(state.branches) != 1:
            return None
        stack, _ = next(iter(state.branches))
        if not stack or stack[0][0] != "str" or stack[0][1] != "body":
            return None
        count: int = stack[0][2]
        node_idx: int = stack[0][3]
        snode = self._nodes[node_idx]
        if not isinstance(snode, _CompiledString):
            raise RuntimeError(f"Expected _CompiledString node, got {type(snode).__name__}")
        if snode.pattern is not None:
            return None
        max_len = snode.max_length
        if max_len is None:
            return -1
        return max(0, max_len - count)

    _is_pure_string_body = pure_string_body_remaining

    def _first_chars_val(self, top: _Frame, rest: tuple[_Frame, ...], ws_set: set[str]) -> set[str] | None:
        chars = set(ws_set)
        for expanded in self._expand_val(top[1], rest, 0):
            sub = self._allowed_first_chars_branch(expanded)
            if sub is None:
                return None
            chars.update(sub)
        return chars

    def _first_chars_lits(self, top: _Frame, _rest: tuple[_Frame, ...], ws_set: set[str]) -> set[str] | None:
        lits, pos = top[1], top[2]
        chars: set[str] = set(ws_set) if pos == 0 else set()
        for s in lits:
            if pos < len(s):
                chars.add(s[pos])
        return chars

    def _first_chars_str(self, top: _Frame, _rest: tuple[_Frame, ...], ws_set: set[str]) -> set[str] | None:
        phase = top[1]
        if phase == "open":
            return ws_set | {'"'}
        if phase == "body":
            return None
        if phase == "esc":
            return set(_ESCAPE_CHARS)
        if phase in ("u1", "u2", "u3", "u4"):
            return set(_HEX_DIGITS)
        return set()

    def _first_chars_num(self, top: _Frame, rest: tuple[_Frame, ...], ws_set: set[str]) -> set[str] | None:
        is_float, phase, digits = top[1], top[2], top[3]
        if phase == "start":
            return ws_set | {"-", "0"} | _NONZERO_DIGITS
        if phase == "neg":
            return {"0"} | _NONZERO_DIGITS
        if phase == "dot":
            return set(_DIGITS) if digits < _MAX_NUMBER_DIGITS else set()
        if phase == "exp":
            return {"+", "-"} | _DIGITS
        if phase == "exp_sign":
            return set(_DIGITS)
        if phase == "exp_dig2":
            return self._allowed_first_chars_branch((rest, 0))
        if phase not in ("zero", "int", "frac", "exp_dig1"):
            return set()
        chars: set[str] = set()
        if (phase in ("int", "frac") and digits < _MAX_NUMBER_DIGITS) or phase == "exp_dig1":
            chars.update(_DIGITS)
        if phase in ("zero", "int") and is_float:
            chars.update({".", "e", "E"})
        elif phase == "frac":
            chars.update({"e", "E"})
        parent = self._allowed_first_chars_branch((rest, 0))
        if parent is None:
            return None
        chars.update(parent)
        return chars

    def _first_chars_obj_start(self, _top: _Frame, _rest: tuple[_Frame, ...], ws_set: set[str]) -> set[str] | None:
        return ws_set | {"{"}

    def _first_chars_obj_key_or_end(self, top: _Frame, _rest: tuple[_Frame, ...], ws_set: set[str]) -> set[str] | None:
        schema_id: int = top[1]
        seen, must_have_key = top[2], top[3]
        obj = self._nodes[schema_id]
        if not isinstance(obj, _CompiledObject):
            raise RuntimeError(f"Expected _CompiledObject node at {schema_id}, got {type(obj).__name__}")
        chars = set(ws_set)
        if not must_have_key and obj.required_keys.issubset(seen):
            chars.add("}")
        if any(entry[0] not in seen for entry in obj.prop_ids):
            chars.add('"')
        return chars

    def _first_chars_obj_key_match(self, top: _Frame, _rest: tuple[_Frame, ...], _ws_set: set[str]) -> set[str] | None:
        candidates, pos = top[3], top[4]
        return {c[1][pos] for c in candidates if pos < len(c[1])}

    def _first_chars_obj_colon(self, _top: _Frame, _rest: tuple[_Frame, ...], ws_set: set[str]) -> set[str] | None:
        return ws_set | {":"}

    def _first_chars_obj_after_val(self, top: _Frame, _rest: tuple[_Frame, ...], ws_set: set[str]) -> set[str] | None:
        schema_id = int(top[1])
        seen = top[2]
        obj = self._nodes[schema_id]
        if not isinstance(obj, _CompiledObject):
            raise RuntimeError(f"Expected _CompiledObject node at {schema_id}, got {type(obj).__name__}")
        chars = set(ws_set)
        if obj.required_keys.issubset(seen):
            chars.add("}")
        if any(entry[0] not in seen for entry in obj.prop_ids):
            chars.add(",")
        return chars

    def _first_chars_arr_start(self, _top: _Frame, _rest: tuple[_Frame, ...], ws_set: set[str]) -> set[str] | None:
        return ws_set | {"["}

    def _first_chars_arr_item_or_end(self, top: _Frame, rest: tuple[_Frame, ...], ws_set: set[str]) -> set[str] | None:
        schema_id = int(top[1])
        count, must_have_item = top[2], top[3]
        arr: object = self._nodes[int(schema_id)]
        if not isinstance(arr, _CompiledArray):
            raise RuntimeError(f"Expected _CompiledArray node at {schema_id}, got {type(arr).__name__}")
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

    def _first_chars_arr_after_item(self, top: _Frame, _rest: tuple[_Frame, ...], ws_set: set[str]) -> set[str] | None:
        schema_id = int(top[1])
        count = top[2]
        arr: object = self._nodes[int(schema_id)]
        if not isinstance(arr, _CompiledArray):
            raise RuntimeError(f"Expected _CompiledArray node at {schema_id}, got {type(arr).__name__}")
        chars = set(ws_set)
        if count >= arr.min_items:
            chars.add("]")
        if arr.max_items is None or count < arr.max_items:
            chars.add(",")
        return chars

    _FIRST_CHAR_HANDLERS: ClassVar[
        dict[str, Callable[[JsonSchemaGrammar, _Frame, tuple[_Frame, ...], set[str]], set[str] | None]]
    ] = {
        "val": _first_chars_val,
        "lits": _first_chars_lits,
        "str": _first_chars_str,
        "num": _first_chars_num,
        "obj_start": _first_chars_obj_start,
        "obj_key_or_end": _first_chars_obj_key_or_end,
        "obj_key_match": _first_chars_obj_key_match,
        "obj_colon": _first_chars_obj_colon,
        "obj_after_val": _first_chars_obj_after_val,
        "arr_start": _first_chars_arr_start,
        "arr_item_or_end": _first_chars_arr_item_or_end,
        "arr_after_item": _first_chars_arr_after_item,
    }

    def _allowed_first_chars_branch(self, branch: _Branch) -> set[str] | None:
        """Return set of allowed next chars, or None to signify 'any printable non-control char (string body)'."""
        stack, ws = branch
        ws_set: set[str] = set(_WHITESPACE) if ws < _MAX_CONSECUTIVE_WS else set()
        if not stack:
            return ws_set
        top = stack[0]
        handler = self._FIRST_CHAR_HANDLERS.get(top[0])
        if handler is None:
            return set()
        return handler(self, top, stack[1:], ws_set)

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
