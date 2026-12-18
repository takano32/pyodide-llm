"""T1197 & T1266: JSON Schema validation, value validation, $ref/oneOf/minLength/pattern support,
malformed/adversarial schema guards, and question-list schema builder."""
from __future__ import annotations

import datetime as _dt
import json
import math
import re
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse


class SchemaError(ValueError):
    """Raised when a JSON Schema definition is invalid or unsupported."""


_PRIMITIVE_TYPES = frozenset({"object", "array", "string", "integer", "number", "boolean", "null"})
MAX_SCHEMA_DEPTH = 32
MAX_UNION_BRANCHES = 64
MAX_PATTERN_LENGTH = 256
# Guard against catastrophic backtracking / ReDoS nested quantifiers like (a+)+, (.*)*, (\w+){2,}
_REDOS_NESTED_QUANTIFIER_RE = re.compile(r"\([^()]*[+*][^()]*\)\s*(?:[+*]|\{\d+,\d*\})")
# Unescaped Unicode property escapes (\p{L}, \P{N}, etc.) are unsupported by stdlib `re`
_UNICODE_PROPERTY_ESCAPE_RE = re.compile(r"(?<!\\)(?:\\\\)*\\[pP]\{[^}]*\}")

FORMAT_PATTERNS: dict[str, str] = {
    "date": r"^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])$",
    "date-time": (
        r"^\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])[Tt]"
        r"(?:[01]\d|2[0-3]):[0-5]\d:(?:[0-5]\d|60)(?:\.\d+)?"
        r"(?:[Zz]|[+-](?:[01]\d|2[0-3]):[0-5]\d)$"
    ),
    "email": (
        r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
        r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
        r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$"
    ),
    "uri": r"^[A-Za-z][A-Za-z0-9+.-]*:(?://[^\s/?#]+[^\s]*|[^\s/][^\s]*)$",
}
_COMPILED_FORMAT_PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(pat) for name, pat in FORMAT_PATTERNS.items()
}


def validate_string_format(value: str, fmt: str) -> bool:
    """Validate a string against a supported JSON Schema `format` preset (T2843)."""
    regex = _COMPILED_FORMAT_PATTERNS.get(fmt)
    if regex is None or regex.match(value) is None:
        return False
    if fmt == "date":
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return False
        return True
    if fmt == "date-time":
        try:
            _dt.date.fromisoformat(value[:10])
        except ValueError:
            return False
        return True
    if fmt == "email":
        if len(value) > 254:
            return False
        local, _domain = value.split("@", 1)
        return not (local.startswith(".") or local.endswith(".") or ".." in local)
    if fmt == "uri":
        parsed = urlparse(value)
        if not parsed.scheme:
            return False
        return not ("://" in value and not parsed.netloc)
    return False


def resolve_local_ref(ref: str, root: dict[str, Any], *, path: str = "$") -> dict[str, Any]:
    """Resolve a local JSON Pointer `$ref` (e.g. `#/$defs/Node`) against `root`."""
    if not isinstance(ref, str) or not ref.startswith("#"):
        raise SchemaError(f"{path}.$ref: only local '#' JSON Pointer references are supported, got {ref!r}")
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        raise SchemaError(f"{path}.$ref: invalid JSON Pointer {ref!r}")
    parts = ref[2:].split("/")
    cur: Any = root
    for raw_part in parts:
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise SchemaError(f"{path}.$ref: unresolved reference target {ref!r}")
    if not isinstance(cur, dict):
        raise SchemaError(f"{path}.$ref: target {ref!r} is not a schema object")
    return cur


def _validate_pattern_string(pattern: Any, *, path: str) -> None:
    if not isinstance(pattern, str):
        raise SchemaError(f"{path}.pattern: must be a string")
    if len(pattern) > MAX_PATTERN_LENGTH:
        raise SchemaError(f"{path}.pattern: exceeds max length {MAX_PATTERN_LENGTH}")
    if _REDOS_NESTED_QUANTIFIER_RE.search(pattern):
        raise SchemaError(f"{path}.pattern: rejected unsafe nested quantifier regex (ReDoS guard)")
    if _UNICODE_PROPERTY_ESCAPE_RE.search(pattern):
        raise SchemaError(
            f"{path}.pattern: Unicode property escapes (\\p{{...}}/\\P{{...}}) are not supported; "
            "use explicit Unicode ranges such as [\\u3040-\\u309f], [\\u30a0-\\u30ff], or [\\u4e00-\\u9fff]"
        )
    try:
        re.compile(pattern)
    except re.error as exc:
        raise SchemaError(f"{path}.pattern: invalid regular expression: {exc}") from exc


def validate_schema(
    schema: Any,
    *,
    path: str = "$",
    _root: dict[str, Any] | None = None,
    _depth: int = 0,
    _active_refs: frozenset[str] = frozenset(),
    _validated_refs: set[str] | None = None,
) -> dict[str, Any]:
    """Validate a JSON Schema dict and raise SchemaError on invalid or unsafe definitions."""
    if _depth > MAX_SCHEMA_DEPTH:
        raise SchemaError(f"{path}: schema nesting depth exceeds limit ({MAX_SCHEMA_DEPTH})")
    if not isinstance(schema, dict):
        raise SchemaError(f"{path}: schema must be a JSON object (dict), got {type(schema).__name__}")
    if not schema:
        raise SchemaError(f"{path}: schema must not be empty")

    root = schema if _root is None else _root
    validated_refs = set() if _validated_refs is None else _validated_refs

    if "nullable" in schema and not isinstance(schema["nullable"], bool):
        raise SchemaError(f"{path}.nullable: must be a boolean")

    # Validate local $defs / definitions when declared at root or sub-schema
    for defs_key in ("$defs", "definitions"):
        if defs_key in schema:
            defs = schema[defs_key]
            if not isinstance(defs, dict):
                raise SchemaError(f"{path}.{defs_key}: must be a dict")

    if "$ref" in schema:
        ref = schema["$ref"]
        target = resolve_local_ref(ref, root, path=path)
        if ref in _active_refs:
            # Direct non-productive cycle (e.g. A -> A without passing through object/array)
            raise SchemaError(f"{path}.$ref: direct circular reference cycle detected for {ref!r}")
        if ref not in validated_refs:
            validated_refs.add(ref)
            validate_schema(
                target,
                path=f"{path}({ref})",
                _root=root,
                _depth=_depth + 1,
                _active_refs=_active_refs | {ref},
                _validated_refs=validated_refs,
            )
        return schema

    for union_key in ("anyOf", "oneOf"):
        if union_key in schema:
            branches = schema[union_key]
            if not isinstance(branches, list) or len(branches) == 0:
                raise SchemaError(f"{path}.{union_key}: must be a non-empty list of schemas")
            if len(branches) > MAX_UNION_BRANCHES:
                raise SchemaError(f"{path}.{union_key}: branch count {len(branches)} exceeds limit ({MAX_UNION_BRANCHES})")
            for idx, sub in enumerate(branches):
                validate_schema(
                    sub,
                    path=f"{path}.{union_key}[{idx}]",
                    _root=root,
                    _depth=_depth + 1,
                    _active_refs=_active_refs,
                    _validated_refs=validated_refs,
                )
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
        raise SchemaError(f"{path}: schema must specify 'type', 'enum', 'anyOf', 'oneOf', or '$ref'")

    types = _validate_type_field(schema["type"], path=path)

    if "object" in types:
        props = schema.get("properties")
        if props is not None:
            if not isinstance(props, dict):
                raise SchemaError(f"{path}.properties: must be a dict")
            for key, prop_schema in props.items():
                if not isinstance(key, str):
                    raise SchemaError(f"{path}.properties: property name must be str, got {type(key).__name__}")
                # Entering a property breaks direct self-ref cycles (productive recursion allowed)
                validate_schema(
                    prop_schema,
                    path=f"{path}.properties.{key}",
                    _root=root,
                    _depth=_depth + 1,
                    _active_refs=frozenset(),
                    _validated_refs=validated_refs,
                )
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
        validate_schema(
            items,
            path=f"{path}.items",
            _root=root,
            _depth=_depth + 1,
            _active_refs=frozenset(),
            _validated_refs=validated_refs,
        )
        for bound in ("minItems", "maxItems"):
            if bound in schema:
                val = schema[bound]
                if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                    raise SchemaError(f"{path}.{bound}: must be a non-negative integer")
        if "minItems" in schema and "maxItems" in schema and schema["minItems"] > schema["maxItems"]:
            raise SchemaError(f"{path}: minItems ({schema['minItems']}) > maxItems ({schema['maxItems']})")

    if "string" in types:
        for bound in ("minLength", "maxLength"):
            if bound in schema:
                val = schema[bound]
                if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                    raise SchemaError(f"{path}.{bound}: must be a non-negative integer")
        if "minLength" in schema and "maxLength" in schema and schema["minLength"] > schema["maxLength"]:
            raise SchemaError(f"{path}: minLength ({schema['minLength']}) > maxLength ({schema['maxLength']})")
        if "pattern" in schema:
            _validate_pattern_string(schema["pattern"], path=path)
        if "format" in schema:
            fmt = schema["format"]
            if not isinstance(fmt, str) or fmt not in FORMAT_PATTERNS:
                raise SchemaError(
                    f"{path}.format: unsupported string format {fmt!r} "
                    f"(supported: {sorted(FORMAT_PATTERNS)})"
                )

    if "number" in types or "integer" in types:
        for bound in ("minimum", "maximum"):
            if bound in schema:
                val = schema[bound]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                    raise SchemaError(f"{path}.{bound}: must be a finite number")
        if "minimum" in schema and "maximum" in schema and schema["minimum"] > schema["maximum"]:
            raise SchemaError(f"{path}: minimum ({schema['minimum']}) > maximum ({schema['maximum']})")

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


def validate_json_value(
    value: Any,
    schema: dict[str, Any],
    *,
    path: str = "$",
    _root: dict[str, Any] | None = None,
    _depth: int = 0,
) -> tuple[bool, list[str]]:
    """Validate a parsed Python JSON value against a validated JSON Schema."""
    if _depth > MAX_SCHEMA_DEPTH:
        return False, [f"{path}: value nesting depth exceeds limit ({MAX_SCHEMA_DEPTH})"]

    root = schema if _root is None else _root
    errors: list[str] = []

    if schema.get("nullable") is True and value is None:
        return True, []

    if "$ref" in schema:
        target = resolve_local_ref(schema["$ref"], root, path=path)
        return validate_json_value(value, target, path=path, _root=root, _depth=_depth + 1)

    if "anyOf" in schema:
        branch_errors: list[str] = []
        for sub in schema["anyOf"]:
            ok, errs = validate_json_value(value, sub, path=path, _root=root, _depth=_depth + 1)
            if ok:
                return True, []
            branch_errors.extend(errs)
        return False, [f"{path}: value did not match anyOf branches ({'; '.join(branch_errors[:3])})"]

    if "oneOf" in schema:
        matched_count = 0
        branch_errors = []
        for sub in schema["oneOf"]:
            ok, errs = validate_json_value(value, sub, path=path, _root=root, _depth=_depth + 1)
            if ok:
                matched_count += 1
            else:
                branch_errors.extend(errs)
        if matched_count == 1:
            return True, []
        if matched_count == 0:
            return False, [f"{path}: value did not match any oneOf branch ({'; '.join(branch_errors[:3])})"]
        return False, [f"{path}: value matched {matched_count} oneOf branches (expected exactly 1)"]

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
            minimum = schema.get("minimum")
            if minimum is not None and value < minimum:
                return False, [f"{path}: value {value} < minimum {minimum}"]
            maximum = schema.get("maximum")
            if maximum is not None and value > maximum:
                return False, [f"{path}: value {value} > maximum {maximum}"]
            return True, []
        return False, [f"{path}: expected {types}, got integer"]

    if isinstance(value, float):
        if "number" in types and math.isfinite(value):
            minimum = schema.get("minimum")
            if minimum is not None and value < minimum:
                return False, [f"{path}: value {value} < minimum {minimum}"]
            maximum = schema.get("maximum")
            if maximum is not None and value > maximum:
                return False, [f"{path}: value {value} > maximum {maximum}"]
            return True, []
        return False, [f"{path}: expected {types}, got number"]

    if isinstance(value, str):
        if "string" in types:
            min_len = schema.get("minLength")
            if min_len is not None and len(value) < min_len:
                return False, [f"{path}: string length {len(value)} < minLength {min_len}"]
            max_len = schema.get("maxLength")
            if max_len is not None and len(value) > max_len:
                return False, [f"{path}: string length {len(value)} exceeds maxLength {max_len}"]
            pattern = schema.get("pattern")
            if pattern is not None and re.search(pattern, value) is None:
                return False, [f"{path}: string {value!r} does not match pattern {pattern!r}"]
            fmt = schema.get("format")
            if fmt is not None and not validate_string_format(value, fmt):
                return False, [f"{path}: string {value!r} does not match format {fmt!r}"]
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
            ok, item_errs = validate_json_value(item, item_schema, path=f"{path}[{idx}]", _root=root, _depth=_depth + 1)
            if not ok:
                errors.extend(item_errs)
        return len(errors) == 0, errors

    if isinstance(value, dict):
        if "object" not in types:
            return False, [f"{path}: expected {types}, got object"]
        props = schema.get("properties") or {}
        req = schema.get("required") or []
        additional = schema.get("additionalProperties", not props)
        errors.extend(f"{path}: missing required property {key!r}" for key in req if key not in value)
        for key, prop_val in value.items():
            if key in props:
                ok, prop_errs = validate_json_value(prop_val, props[key], path=f"{path}.{key}", _root=root, _depth=_depth + 1)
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
