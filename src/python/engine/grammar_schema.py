"""T1197: JSON Schema validation, value validation, and question-list schema builder."""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any


class SchemaError(ValueError):
    """Raised when a JSON Schema definition is invalid or unsupported."""


_PRIMITIVE_TYPES = frozenset({"object", "array", "string", "integer", "number", "boolean", "null"})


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

