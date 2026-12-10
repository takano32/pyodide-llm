"""T916: Lightweight incremental JSON / JSON Schema state-machine parser and logit mask generator.

Python-first implementation for constrained decoding:
- Validates JSON Schema (nested objects, arrays, enum, nullable, primitives) with explicit SchemaError.
- Tracks incremental parser states as immutable branch sets with first-character lookahead.
- Generates vocabulary logit masks with first-character bucketing and state-key caching for low ms/tok overhead.
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


class SchemaError(ValueError):
    """Raised when a JSON Schema definition is invalid or unsupported."""


_PRIMITIVE_TYPES = frozenset({"object", "array", "string", "integer", "number", "boolean", "null"})
_WHITESPACE = frozenset({" ", "\t", "\n", "\r"})
_DIGITS = frozenset("0123456789")
_NONZERO_DIGITS = frozenset("123456789")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_ESCAPE_CHARS = frozenset('"\\/bfnrtu')
_MAX_CONSECUTIVE_WS = 4
_MAX_NUMBER_DIGITS = 24


def validate_schema(schema: Any, *, path: str = "$") -> dict[str, Any]:
    """Validate a JSON Schema dict and raise SchemaError on invalid definitions."""
    if not isinstance(schema, dict):
        raise SchemaError(f"{path}: schema must be a JSON object (dict), got {type(schema).__name__}")
    if not schema:
        raise SchemaError(f"{path}: schema must not be empty")

    if "nullable" in schema and not isinstance(schema["nullable"], bool):
        raise SchemaError(f"{path}.nullable: must be a boolean")

    if "anyOf" in schema:
        branches = schema["anyOf"]
        if not isinstance(branches, list) or len(branches) == 0:
            raise SchemaError(f"{path}.anyOf: must be a non-empty list of schemas")
        for idx, sub in enumerate(branches):
            validate_schema(sub, path=f"{path}.anyOf[{idx}]")
        return schema

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or len(enum_vals) == 0:
            raise SchemaError(f"{path}.enum: must be a non-empty list")
        for idx, val in enumerate(enum_vals):
            try:
                json.dumps(val, ensure_ascii=False)
            except (TypeError, ValueError) as exc:
                raise SchemaError(f"{path}.enum[{idx}]: not JSON-serializable: {exc}") from exc
        if "type" in schema:
            _validate_type_field(schema["type"], path=path)
        return schema

    if "type" not in schema:
        raise SchemaError(f"{path}: schema must specify 'type', 'enum', or 'anyOf'")

    types = _validate_type_field(schema["type"], path=path)

    if "object" in types:
        props = schema.get("properties")
        if props is not None:
            if not isinstance(props, dict):
                raise SchemaError(f"{path}.properties: must be a dict")
            for key, prop_schema in props.items():
                if not isinstance(key, str):
                    raise SchemaError(f"{path}.properties: property name must be str, got {type(key).__name__}")
                validate_schema(prop_schema, path=f"{path}.properties.{key}")
        req = schema.get("required")
        if req is not None:
            if not isinstance(req, list) or not all(isinstance(k, str) for k in req):
                raise SchemaError(f"{path}.required: must be a list of strings")
            if props is not None:
                missing = [k for k in req if k not in props]
                if missing:
                    raise SchemaError(f"{path}.required: keys not in properties: {missing}")
        if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], bool):
            raise SchemaError(f"{path}.additionalProperties: must be a boolean")

    if "array" in types:
        items = schema.get("items")
        if items is None:
            raise SchemaError(f"{path}: array schema must define 'items'")
        validate_schema(items, path=f"{path}.items")
        for bound in ("minItems", "maxItems"):
            if bound in schema:
                val = schema[bound]
                if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                    raise SchemaError(f"{path}.{bound}: must be a non-negative integer")
        if "minItems" in schema and "maxItems" in schema and schema["minItems"] > schema["maxItems"]:
            raise SchemaError(f"{path}: minItems ({schema['minItems']}) > maxItems ({schema['maxItems']})")

    if "string" in types and "maxLength" in schema:
        ml = schema["maxLength"]
        if not isinstance(ml, int) or isinstance(ml, bool) or ml < 0:
            raise SchemaError(f"{path}.maxLength: must be a non-negative integer")

    return schema


def _validate_type_field(raw_type: Any, *, path: str) -> list[str]:
    if isinstance(raw_type, str):
        if raw_type not in _PRIMITIVE_TYPES:
            raise SchemaError(f"{path}.type: unsupported type {raw_type!r}")
        return [raw_type]
    if isinstance(raw_type, list):
        if len(raw_type) == 0:
            raise SchemaError(f"{path}.type: type list must not be empty")
        out: list[str] = []
        for idx, t in enumerate(raw_type):
            if not isinstance(t, str) or t not in _PRIMITIVE_TYPES:
                raise SchemaError(f"{path}.type[{idx}]: unsupported type {t!r}")
            out.append(t)
        return out
    raise SchemaError(f"{path}.type: must be string or list of strings, got {type(raw_type).__name__}")


def validate_json_value(value: Any, schema: dict[str, Any], *, path: str = "$") -> tuple[bool, list[str]]:
    """Validate a parsed Python JSON value against a validated JSON Schema."""
    errors: list[str] = []

    if schema.get("nullable") is True and value is None:
        return True, []

    if "anyOf" in schema:
        branch_errors: list[str] = []
        for sub in schema["anyOf"]:
            ok, errs = validate_json_value(value, sub, path=path)
            if ok:
                return True, []
            branch_errors.extend(errs)
        return False, [f"{path}: value did not match anyOf branches ({'; '.join(branch_errors[:3])})"]

    if "enum" in schema:
        matched = any(type(value) is type(opt) and value == opt for opt in schema["enum"])
        if not matched:
            return False, [f"{path}: value {value!r} not in enum {schema['enum']!r}"]
        return True, []

    raw_type = schema["type"]
    types = [raw_type] if isinstance(raw_type, str) else list(raw_type)

    if value is None:
        if "null" in types:
            return True, []
        return False, [f"{path}: expected {types}, got null"]

    if isinstance(value, bool):
        if "boolean" in types:
            return True, []
        return False, [f"{path}: expected {types}, got boolean"]

    if isinstance(value, int):
        if "integer" in types or "number" in types:
            return True, []
        return False, [f"{path}: expected {types}, got integer"]

    if isinstance(value, float):
        if "number" in types and math.isfinite(value):
            return True, []
        return False, [f"{path}: expected {types}, got number"]

    if isinstance(value, str):
        if "string" in types:
            max_len = schema.get("maxLength")
            if max_len is not None and len(value) > max_len:
                return False, [f"{path}: string length {len(value)} exceeds maxLength {max_len}"]
            return True, []
        return False, [f"{path}: expected {types}, got string"]

    if isinstance(value, list):
        if "array" not in types:
            return False, [f"{path}: expected {types}, got array"]
        min_items = schema.get("minItems", 0)
        max_items = schema.get("maxItems")
        if len(value) < min_items:
            errors.append(f"{path}: array length {len(value)} < minItems {min_items}")
        if max_items is not None and len(value) > max_items:
            errors.append(f"{path}: array length {len(value)} > maxItems {max_items}")
        item_schema = schema["items"]
        for idx, item in enumerate(value):
            ok, item_errs = validate_json_value(item, item_schema, path=f"{path}[{idx}]")
            if not ok:
                errors.extend(item_errs)
        return len(errors) == 0, errors

    if isinstance(value, dict):
        if "object" not in types:
            return False, [f"{path}: expected {types}, got object"]
        props = schema.get("properties") or {}
        req = schema.get("required") or []
        additional = schema.get("additionalProperties", False if props else True)
        errors.extend(f"{path}: missing required property {key!r}" for key in req if key not in value)
        for key, prop_val in value.items():
            if key in props:
                ok, prop_errs = validate_json_value(prop_val, props[key], path=f"{path}.{key}")
                if not ok:
                    errors.extend(prop_errs)
            elif not additional:
                errors.append(f"{path}: unexpected property {key!r}")
        return len(errors) == 0, errors

    return False, [f"{path}: unsupported Python value type {type(value).__name__}"]


def schema_from_questions(questions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Derive a strict JSON Schema object from /decide/ question definitions."""
    if not isinstance(questions, (list, tuple)) or len(questions) == 0:
        raise SchemaError("questions must be a non-empty list")
    properties: dict[str, Any] = {}
    required: list[str] = []
    for idx, q in enumerate(questions):
        if not isinstance(q, dict):
            raise SchemaError(f"questions[{idx}] must be a dict")
        name = q.get("name")
        if not isinstance(name, str) or not name.strip():
            raise SchemaError(f"questions[{idx}].name must be a non-empty string")
        q_type = str(q.get("type", "choice")).strip()
        options = q.get("options")
        if isinstance(options, list) and len(options) > 0:
            prop_schema: dict[str, Any] = {"type": "string", "enum": [str(opt) for opt in options]}
        elif q_type == "noul":
            prop_schema = {"type": "string", "enum": ["yes", "no"]}
        elif q_type == "score":
            prop_schema = {"type": "number"}
        elif q_type == "boolean":
            prop_schema = {"type": "boolean"}
        elif q_type == "integer":
            prop_schema = {"type": "integer"}
        else:
            prop_schema = {"type": "string"}
        if q.get("nullable") is True:
            prop_schema["nullable"] = True
        properties[name] = prop_schema
        required.append(name)
    schema = {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
    return validate_schema(schema)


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
    max_length: int | None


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


class JsonSchemaGrammar:
    """Incremental JSON Schema state-machine parser for constrained token decoding."""

    def __init__(self, schema: dict[str, Any], *, max_string_length: int | None = None) -> None:
        self.schema = validate_schema(schema)
        self._default_max_str = max_string_length
        self._nodes: list[_CompiledNode] = []
        self._root_id = self._compile(self.schema)
        self._initial_state = GrammarState(frozenset({((("val", self._root_id),), 0)}))
        self._char_cache: dict[tuple[GrammarState, str], GrammarState] = {}
        self._first_chars_cache: dict[GrammarState, frozenset[str]] = {}

    def _add_node(self, node: _CompiledNode) -> int:
        idx = len(self._nodes)
        self._nodes.append(node)
        return idx

    def _compile(self, schema: dict[str, Any]) -> int:
        if "anyOf" in schema:
            member_ids = [self._compile(sub) for sub in schema["anyOf"]]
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
            max_len = schema.get("maxLength", self._default_max_str)
            return self._add_node(_CompiledString(max_length=max_len))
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
        node = self._nodes[schema_id]
        if isinstance(node, _CompiledUnion):
            out: list[_Branch] = []
            for mid in node.member_ids:
                out.extend(self._expand_val(mid, rest, ws))
            return out
        if isinstance(node, _CompiledLiterals):
            return [((("lits", node.literals, 0),) + rest, ws)]
        if isinstance(node, _CompiledString):
            return [((("str", "open", 0, node.max_length),) + rest, ws)]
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
            max_len: int | None = top[3]
            if phase == "open":
                if ch in _WHITESPACE:
                    return [(stack, ws + 1)] if ws < _MAX_CONSECUTIVE_WS else []
                if ch == '"':
                    return [((("str", "body", 0, max_len),) + rest, 0)]
                return []
            if phase == "body":
                if ch == '"':
                    return [(rest, 0)]
                if max_len is not None and count >= max_len:
                    return []
                if ch == "\\":
                    return [((("str", "esc", count + 1, max_len),) + rest, 0)]
                if ord(ch) >= 0x20:
                    return [((("str", "body", count + 1, max_len),) + rest, 0)]
                return []
            if phase == "esc":
                if ch == "u":
                    return [((("str", "u1", count, max_len),) + rest, 0)]
                if ch in _ESCAPE_CHARS:
                    return [((("str", "body", count, max_len),) + rest, 0)]
                return []
            if phase in ("u1", "u2", "u3", "u4"):
                if ch in _HEX_DIGITS:
                    nxt = {"u1": "u2", "u2": "u3", "u3": "u4", "u4": "body"}[phase]
                    return [((("str", nxt, count, max_len),) + rest, 0)]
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
        max_len: int | None = stack[0][3]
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


class VocabIndex:
    """Precomputed vocabulary index for fast O(bucket) grammar logit-mask generation."""

    def __init__(self, vocab: Sequence[str], *, eos_token_id: int | None = None) -> None:
        self.vocab = tuple(vocab)
        self.size = len(self.vocab)
        self.eos_token_id = eos_token_id
        self.by_first_char: dict[str, list[tuple[int, str]]] = {}
        self.safe_string_mask = np.zeros(self.size, dtype=np.bool_)
        self.non_safe_string_tokens: list[tuple[int, str]] = []
        self.token_lengths = np.zeros(self.size, dtype=np.int32)

        for tid, text in enumerate(self.vocab):
            if not text:
                continue
            self.token_lengths[tid] = len(text)
            ch0 = text[0]
            bucket = self.by_first_char.get(ch0)
            if bucket is None:
                self.by_first_char[ch0] = [(tid, text)]
            else:
                bucket.append((tid, text))

            is_safe = True
            for ch in text:
                if ch == '"' or ch == "\\" or ord(ch) < 0x20:
                    is_safe = False
                    break
            if is_safe:
                self.safe_string_mask[tid] = True
            else:
                self.non_safe_string_tokens.append((tid, text))


def allowed_token_mask(
    grammar: JsonSchemaGrammar,
    state: GrammarState,
    vocab: VocabIndex | Sequence[str],
    *,
    eos_token_id: int | None = None,
    as_additive: bool = False,
) -> np.ndarray:
    """Build a token mask for the current grammar state.

    Returns:
      - boolean ndarray of shape (vocab_size,) where True = allowed (when as_additive=False)
      - float32 ndarray of shape (vocab_size,) with 0.0 for allowed and -inf for disallowed (when as_additive=True)
    """
    index = vocab if isinstance(vocab, VocabIndex) else VocabIndex(vocab, eos_token_id=eos_token_id)
    eos = index.eos_token_id if eos_token_id is None else eos_token_id

    mask = np.zeros(index.size, dtype=np.bool_)
    if state.is_complete() and eos is not None and 0 <= eos < index.size:
        mask[eos] = True

    remaining_str = grammar._is_pure_string_body(state)
    if remaining_str is not None:
        if remaining_str == -1:
            mask |= index.safe_string_mask
        elif remaining_str > 0:
            mask |= index.safe_string_mask & (index.token_lengths <= remaining_str)
        for tid, text in index.non_safe_string_tokens:
            if not grammar.advance_text(state, text).is_dead():
                mask[tid] = True
    else:
        first_chars = grammar.allowed_first_chars(state)
        if first_chars is None:
            for tid, text in enumerate(index.vocab):
                if text and not grammar.advance_text(state, text).is_dead():
                    mask[tid] = True
        else:
            for ch in first_chars:
                bucket = index.by_first_char.get(ch)
                if not bucket:
                    continue
                after_first = grammar.advance_char(state, ch)
                if after_first.is_dead():
                    continue
                for tid, text in bucket:
                    if len(text) == 1:
                        mask[tid] = True
                    elif not grammar.advance_text(after_first, text[1:]).is_dead():
                        mask[tid] = True

    if as_additive:
        out = np.full(index.size, -np.inf, dtype=np.float32)
        out[mask] = 0.0
        return out
    return mask
