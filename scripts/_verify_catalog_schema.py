"""scripts/_verify_catalog_schema.py: JSON Schema Draft 2020-12 subset validator (T3161.3.2)."""

from __future__ import annotations

import math
from typing import Any, cast


def _resolve_ref(root_schema: dict[str, Any], ref: str) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported $ref: {ref}")
    cur: Any = root_schema
    for part in ref[2:].split("/"):
        if not isinstance(cur, dict) or part not in cur:
            raise ValueError(f"Unresolved $ref: {ref}")
        cur = cast(dict[str, Any], cur)[part]
    if not isinstance(cur, dict):
        raise ValueError(f"$ref did not resolve to schema object: {ref}")
    return cast(dict[str, Any], cur)


def _type_matches(expected: str, value: Any) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return True


def validate_against_schema(
    root_schema: dict[str, Any],
    schema: dict[str, Any],
    value: Any,
    pointer: str = "$",
) -> tuple[list[str], set[str]]:
    """Validate `value` against a Draft 2020-12 subset JSON Schema (`$ref`, `oneOf`, `allOf`, `unevaluatedProperties`)."""
    errors: list[str] = []
    evaluated_props: set[str] = set()

    if "$ref" in schema:
        resolved = _resolve_ref(root_schema, schema["$ref"])
        sub_errs, sub_props = validate_against_schema(root_schema, resolved, value, pointer)
        errors.extend(sub_errs)
        evaluated_props.update(sub_props)

    if "type" in schema:
        raw_type = schema["type"]
        types: list[str] = cast(list[str], raw_type) if isinstance(raw_type, list) else [str(raw_type)]
        if not any(_type_matches(t, value) for t in types):
            got = "null" if value is None else type(value).__name__
            errors.append(f"{pointer}: expected type {schema['type']}, got {got}")
            return errors, evaluated_props

    if "const" in schema and value != schema["const"]:
        errors.append(f"{pointer}: expected const {schema['const']!r}, got {value!r}")

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{pointer}: expected one of {schema['enum']!r}, got {value!r}")

    if isinstance(value, str):
        min_len = schema.get("minLength")
        if isinstance(min_len, int) and len(value) < min_len:
            errors.append(f"{pointer}: string length {len(value)} < minLength {min_len}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{pointer}: {value} < minimum {schema['minimum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(f"{pointer}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{pointer}: {value} > maximum {schema['maximum']}")

    if isinstance(value, list):
        val_list = cast(list[Any], value)
        if "minItems" in schema and len(val_list) < schema["minItems"]:
            errors.append(f"{pointer}: array length {len(val_list)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(val_list) > schema["maxItems"]:
            errors.append(f"{pointer}: array length {len(val_list)} > maxItems {schema['maxItems']}")
        prefix_items = schema.get("prefixItems")
        if isinstance(prefix_items, list):
            prefix_list = cast(list[dict[str, Any]], prefix_items)
            for idx, item_schema in enumerate(prefix_list):
                if idx < len(val_list):
                    sub_errs, _ = validate_against_schema(root_schema, item_schema, val_list[idx], f"{pointer}[{idx}]")
                    errors.extend(sub_errs)
            if "items" in schema:
                items_schema = schema["items"]
                for idx in range(len(prefix_list), len(val_list)):
                    if items_schema is False:
                        errors.append(f"{pointer}[{idx}]: additional tuple item not allowed")
                    elif isinstance(items_schema, dict):
                        sub_errs, _ = validate_against_schema(root_schema, cast(dict[str, Any], items_schema), val_list[idx], f"{pointer}[{idx}]")
                        errors.extend(sub_errs)
        elif isinstance(schema.get("items"), dict):
            item_schema_dict = cast(dict[str, Any], schema["items"])
            for idx, item in enumerate(val_list):
                sub_errs, _ = validate_against_schema(root_schema, item_schema_dict, item, f"{pointer}[{idx}]")
                errors.extend(sub_errs)

    if isinstance(value, dict):
        val_dict = cast(dict[str, Any], value)
        if "maxProperties" in schema and len(val_dict) > schema["maxProperties"]:
            errors.append(f"{pointer}: object has {len(val_dict)} properties > maxProperties {schema['maxProperties']}")
        errors.extend(f'{pointer}: missing required property "{req}"' for req in schema.get("required", []) if req not in val_dict)
        raw_props = schema.get("properties", {})
        props: dict[str, Any] = cast(dict[str, Any], raw_props) if isinstance(raw_props, dict) else {}
        for key, prop_schema in props.items():
            if key in val_dict:
                evaluated_props.add(key)
                sub_errs, _ = validate_against_schema(root_schema, cast(dict[str, Any], prop_schema), val_dict[key], f"{pointer}.{key}")
                errors.extend(sub_errs)
        addl = schema.get("additionalProperties")
        if addl is not None:
            for key, val in val_dict.items():
                if key in props:
                    continue
                if addl is False:
                    errors.append(f"{pointer}.{key}: additional property not allowed")
                elif isinstance(addl, dict):
                    evaluated_props.add(key)
                    sub_errs, _ = validate_against_schema(root_schema, cast(dict[str, Any], addl), val, f"{pointer}.{key}")
                    errors.extend(sub_errs)

    if isinstance(schema.get("allOf"), list):
        for branch in schema["allOf"]:
            sub_errs, sub_props = validate_against_schema(root_schema, branch, value, pointer)
            errors.extend(sub_errs)
            evaluated_props.update(sub_props)

    if isinstance(schema.get("oneOf"), list):
        passing: list[set[str]] = []
        for branch in schema["oneOf"]:
            sub_errs, sub_props = validate_against_schema(root_schema, branch, value, pointer)
            if not sub_errs:
                passing.append(sub_props)
        if len(passing) != 1:
            errors.append(f"{pointer}: expected exactly 1 oneOf branch to match, matched {len(passing)}")
        else:
            evaluated_props.update(passing[0])

    if schema.get("unevaluatedProperties") is False and isinstance(value, dict):
        errors.extend(f"{pointer}.{key}: unevaluated property not allowed" for key in cast(dict[str, Any], value) if key not in evaluated_props)

    return errors, evaluated_props
