"""JSON Schema presets, validation, inference, table/CSV export, and live streaming checks (T3157.1.1)."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Final, Literal, TypeGuard, cast

__all__ = [
    "JSON_SCHEMA_PRESETS",
    "VALID_JSON_SCHEMA_TYPES",
    "escape_csv_cell",
    "format_json_schema_preset",
    "format_live_validation_badge",
    "format_structured_json_export",
    "infer_json_schema_from_sample",
    "infer_schema_from_json_value",
    "infer_schema_from_typescript",
    "line_column_from_offset",
    "structured_result_to_csv",
    "structured_result_to_table_rows",
    "validate_json_schema_text",
    "validate_streaming_json",
]

JsonSchemaPresetId = Literal["none", "table_extraction", "classification", "summary"]

VALID_JSON_SCHEMA_TYPES: Final[frozenset[str]] = frozenset(
    {
        "object",
        "array",
        "string",
        "number",
        "integer",
        "boolean",
        "null",
    }
)

JSON_SCHEMA_PRESETS: Final[dict[str, dict[str, Any]]] = {
    "none": {
        "id": "none",
        "label": "None (free-form)",
        "schema": None,
    },
    "table_extraction": {
        "id": "table_extraction",
        "label": "Table extraction (JSON)",
        "schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "columns": {"type": "array", "items": {"type": "string"}},
                "rows": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "string"}},
                },
            },
            "required": ["columns", "rows"],
            "additionalProperties": False,
        },
    },
    "classification": {
        "id": "classification",
        "label": "Classification (JSON)",
        "schema": {
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "rationale": {"type": "string"},
            },
            "required": ["label", "confidence"],
            "additionalProperties": False,
        },
    },
    "summary": {
        "id": "summary",
        "label": "Summary & action items (JSON)",
        "schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "key_points": {"type": "array", "items": {"type": "string"}},
                "action_items": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["summary", "key_points"],
            "additionalProperties": False,
        },
    },
}

_NUMBER_RE: Final[re.Pattern[str]] = re.compile(r"^-?\d+(?:\.\d+)?$")
_JSON_NUMBER_RE: Final[re.Pattern[str]] = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_IDENT_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_STR_LIT_RE: Final[re.Pattern[str]] = re.compile(r'^"(.*)"$|^\'(.*)\'$')
_ARRAY_GENERIC_RE: Final[re.Pattern[str]] = re.compile(r"^(?:Array|ReadonlyArray)<([\s\S]+)>$")
_RECORD_GENERIC_RE: Final[re.Pattern[str]] = re.compile(r"^Record<([\s\S]+)>$")
_TS_DECL_START_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:export\s+)?(?:interface|type)\s+[A-Za-z_]", re.MULTILINE
)
_IFACE_DECL_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:export\s+)?interface\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:extends\s+[^{]+)?\{"
)
_TYPE_DECL_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:export\s+)?type\s+([A-Za-z_][A-Za-z0-9_]*)\s*="
)
_LINE_COL_RE: Final[re.Pattern[str]] = re.compile(r"line\s+(\d+)\s+column\s+(\d+)", re.IGNORECASE)
_POSITION_RE: Final[re.Pattern[str]] = re.compile(r"position\s+(\d+)", re.IGNORECASE)
_SNIPPET_RE: Final[re.Pattern[str]] = re.compile(r'\.\.\."([\s\S]+)" is not valid JSON')


def _is_plain_dict(value: Any) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def _is_any_list(value: Any) -> TypeGuard[list[Any]]:
    return isinstance(value, list)


def _is_real_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def line_column_from_offset(text: str, offset: int) -> dict[str, int]:
    """Convert a character offset into 1-based line and column numbers."""
    clamped = max(0, min(offset, len(text)))
    prefix = text[:clamped]
    line = prefix.count("\n") + 1
    last_nl = prefix.rfind("\n")
    return {"line": line, "column": clamped - last_nl}


def format_json_schema_preset(preset_id: str) -> str:
    """Serialize a named JSON Schema preset to pretty-printed JSON."""
    preset = JSON_SCHEMA_PRESETS.get(preset_id)
    if preset is None or preset.get("schema") is None:
        return ""
    return json.dumps(preset["schema"], indent=2)


def _validate_schema_keywords(parsed: dict[str, Any]) -> str | None:
    if "type" in parsed and parsed["type"] is not None:
        t = parsed["type"]
        if isinstance(t, str):
            if t not in VALID_JSON_SCHEMA_TYPES:
                return f'Invalid JSON Schema type: "{t}".'
        elif _is_any_list(t):
            for item in t:
                if not isinstance(item, str) or item not in VALID_JSON_SCHEMA_TYPES:
                    return f"Invalid JSON Schema type entry: {item}."
        else:
            return 'JSON Schema "type" must be a string or array of type names.'

    if "properties" in parsed and parsed["properties"] is not None:
        if not isinstance(parsed["properties"], dict):
            return 'JSON Schema "properties" must be an object.'

    if "required" in parsed and parsed["required"] is not None:
        req = parsed["required"]
        if not _is_any_list(req) or not all(isinstance(item, str) for item in req):
            return 'JSON Schema "required" must be an array of strings.'

    return None


def _parse_json_error_location(trimmed: str, err: json.JSONDecodeError) -> dict[str, Any]:
    msg = str(err)
    line_col = _LINE_COL_RE.search(msg)
    if line_col:
        line = int(line_col.group(1))
        column = int(line_col.group(2))
        return {
            "ok": False,
            "error": f"JSON syntax error (line {line}, col {column}): {msg}",
            "line": line,
            "column": column,
        }
    pos_match = _POSITION_RE.search(msg)
    if pos_match:
        loc = line_column_from_offset(trimmed, int(pos_match.group(1)))
        return {
            "ok": False,
            "error": f"JSON syntax error (line {loc['line']}, col {loc['column']}): {msg}",
            "line": loc["line"],
            "column": loc["column"],
        }
    snippet_match = _SNIPPET_RE.search(msg)
    if snippet_match:
        idx = trimmed.find(snippet_match.group(1))
        if idx >= 0:
            loc = line_column_from_offset(trimmed, idx)
            return {
                "ok": False,
                "error": f"JSON syntax error (line {loc['line']}, col {loc['column']}): {msg}",
                "line": loc["line"],
                "column": loc["column"],
            }
    return {
        "ok": False,
        "error": f"JSON syntax error (line {err.lineno}, col {err.colno}): {err.msg}",
        "line": err.lineno,
        "column": err.colno,
    }


def validate_json_schema_text(raw: str) -> dict[str, Any]:
    """Validate JSON Schema text before send with line/column syntax reporting."""
    trimmed = raw.strip()
    if not trimmed:
        return {"ok": True, "schema": None}

    try:
        parsed: Any = json.loads(trimmed)
    except json.JSONDecodeError as err:
        return _parse_json_error_location(trimmed, err)

    if not _is_plain_dict(parsed):
        return {"ok": False, "error": "JSON Schema root must be a JSON object ({ ... })."}

    keyword_err = _validate_schema_keywords(parsed)
    if keyword_err is not None:
        return {"ok": False, "error": keyword_err}

    return {"ok": True, "schema": parsed}


def _merge_schemas(schemas: list[dict[str, Any]]) -> dict[str, Any]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for schema in schemas:
        key = json.dumps(schema, sort_keys=True, separators=(",", ":"))
        if key not in seen:
            seen.add(key)
            unique.append(schema)

    if not unique:
        return {}
    if len(unique) == 1:
        return unique[0]

    simple_types: list[str] = []
    for schema in unique:
        if len(schema) == 1 and isinstance(schema.get("type"), str):
            simple_types.append(schema["type"])
        else:
            return {"anyOf": unique}

    deduped = list(dict.fromkeys(simple_types))
    return {"type": deduped}


def infer_schema_from_json_value(value: Any) -> dict[str, Any]:
    """Infer a JSON Schema from a decoded JSON value."""
    if value is None:
        return {"type": "null"}
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "integer" if value.is_integer() else "number"}
    if isinstance(value, str):
        return {"type": "string"}
    if _is_any_list(value):
        if not value:
            return {"type": "array", "items": {}}
        if all(_is_plain_dict(item) for item in value):
            dict_items = cast(list[dict[str, Any]], value)
            merged_props: dict[str, list[dict[str, Any]]] = {}
            key_counts: dict[str, int] = {}
            for item in dict_items:
                for key, prop_val in item.items():
                    key_counts[key] = key_counts.get(key, 0) + 1
                    merged_props.setdefault(key, []).append(infer_schema_from_json_value(prop_val))
            properties: dict[str, Any] = {}
            required: list[str] = []
            for key, prop_schemas in merged_props.items():
                properties[key] = _merge_schemas(prop_schemas)
                if key_counts.get(key) == len(dict_items):
                    required.append(key)
            return {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            }
        return {
            "type": "array",
            "items": _merge_schemas([infer_schema_from_json_value(item) for item in value]),
        }
    if _is_plain_dict(value):
        properties = {str(k): infer_schema_from_json_value(v) for k, v in value.items()}
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties.keys()),
            "additionalProperties": False,
        }
    return {}


def _strip_ts_comments(text: str) -> str:
    out: list[str] = []
    i = 0
    length = len(text)
    quote: str | None = None
    while i < length:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < length else ""
        if quote is not None:
            out.append(ch)
            if ch == "\\" and nxt:
                out.append(nxt)
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in {'"', "'", "`"}:
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < length and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i < length and not (text[i] == "*" and i + 1 < length and text[i + 1] == "/"):
                i += 1
            i += 2
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _advance_depths(ch: str, depths: list[int]) -> None:
    if ch == "{":
        depths[0] += 1
    elif ch == "}":
        depths[0] = max(0, depths[0] - 1)
    elif ch == "[":
        depths[1] += 1
    elif ch == "]":
        depths[1] = max(0, depths[1] - 1)
    elif ch == "(":
        depths[2] += 1
    elif ch == ")":
        depths[2] = max(0, depths[2] - 1)
    elif ch == "<":
        depths[3] += 1
    elif ch == ">":
        depths[3] = max(0, depths[3] - 1)


def _split_top_level(text: str, delimiters: frozenset[str]) -> list[str]:
    parts: list[str] = []
    depths = [0, 0, 0, 0]
    quote: str | None = None
    start = 0
    i = 0
    length = len(text)
    while i < length:
        ch = text[i]
        if quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in {'"', "'", "`"}:
            quote = ch
            i += 1
            continue
        _advance_depths(ch, depths)
        if depths == [0, 0, 0, 0] and ch in delimiters:
            piece = text[start:i].strip()
            if piece:
                parts.append(piece)
            start = i + 1
        i += 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _find_matching_brace(text: str, open_index: int) -> int:
    depth = 0
    quote: str | None = None
    i = open_index
    length = len(text)
    while i < length:
        ch = text[i]
        if quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in {'"', "'", "`"}:
            quote = ch
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _extract_balanced_type_decl_end(text: str, start_index: int) -> int:
    depths = [0, 0, 0, 0]
    quote: str | None = None
    i = start_index
    length = len(text)
    while i < length:
        ch = text[i]
        if quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in {'"', "'", "`"}:
            quote = ch
            i += 1
            continue
        _advance_depths(ch, depths)
        if depths == [0, 0, 0, 0] and ch == ";":
            return i
        i += 1
    return length


def _strip_outer_parens(expr: str) -> str:
    if not (expr.startswith("(") and expr.endswith(")")):
        return expr
    depth = 0
    for i in range(len(expr) - 1):
        if expr[i] == "(":
            depth += 1
        elif expr[i] == ")":
            depth -= 1
        if depth == 0:
            return expr
    return expr[1:-1].strip()


def _unquote_literal(text: str) -> str | None:
    match = _STR_LIT_RE.match(text)
    if not match:
        return None
    if match.group(1) is not None:
        return match.group(1)
    return match.group(2) if match.group(2) is not None else ""


def _parse_ts_union(
    union_parts: list[str], env: dict[str, str], visiting: set[str]
) -> dict[str, Any]:
    literal_strings: list[str] = []
    literal_numbers: list[int | float] = []
    all_strings = True
    all_numbers = True
    for part in union_parts:
        unquoted = _unquote_literal(part)
        if unquoted is not None:
            literal_strings.append(unquoted)
        else:
            all_strings = False
        if _NUMBER_RE.match(part):
            num = float(part)
            literal_numbers.append(int(num) if num.is_integer() and "." not in part else num)
        else:
            all_numbers = False
    if all_strings:
        return {"type": "string", "enum": literal_strings}
    if all_numbers:
        is_int = all(isinstance(n, int) or float(n).is_integer() for n in literal_numbers)
        return {"type": "integer" if is_int else "number", "enum": literal_numbers}
    return _merge_schemas([_parse_ts_type_expr(part, env, visiting) for part in union_parts])


def _parse_ts_object_body(body: str, env: dict[str, str], visiting: set[str]) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    required: list[str] = []
    if body:
        for entry in _split_top_level(body, frozenset({";", ",", "\n"})):
            cleaned = re.sub(r"^readonly\s+", "", entry).strip()
            colon_idx = cleaned.find(":")
            if colon_idx <= 0:
                raise ValueError(f'Invalid TypeScript property declaration: "{entry}".')
            raw_key = cleaned[:colon_idx].strip()
            raw_type = cleaned[colon_idx + 1 :].strip()
            is_optional = raw_key.endswith("?")
            if is_optional:
                raw_key = raw_key[:-1].strip()
            unquoted = _unquote_literal(raw_key)
            key = unquoted if unquoted is not None else raw_key
            if not key:
                raise ValueError(f'Invalid TypeScript property name in: "{entry}".')
            properties[key] = _parse_ts_type_expr(raw_type, env, visiting)
            if not is_optional:
                required.append(key)
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


_PRIMITIVE_TS_TYPES: Final[dict[str, dict[str, Any]]] = {
    "string": {"type": "string"},
    "number": {"type": "number"},
    "integer": {"type": "integer"},
    "boolean": {"type": "boolean"},
    "null": {"type": "null"},
    "undefined": {"type": "null"},
    "Date": {"type": "string", "format": "date-time"},
    "object": {"type": "object"},
    "unknown": {},
    "any": {},
}


def _parse_ts_type_expr(raw_expr: str, env: dict[str, str], visiting: set[str]) -> dict[str, Any]:
    expr = raw_expr.strip()
    if not expr:
        raise ValueError("Empty TypeScript type expression.")
    if expr.startswith("readonly "):
        expr = expr[len("readonly ") :].strip()
    expr = _strip_outer_parens(expr)

    union_parts = _split_top_level(expr, frozenset({"|"}))
    if len(union_parts) > 1:
        return _parse_ts_union(union_parts, env, visiting)

    if expr.endswith("[]"):
        return {"type": "array", "items": _parse_ts_type_expr(expr[:-2].strip(), env, visiting)}

    array_match = _ARRAY_GENERIC_RE.match(expr)
    if array_match:
        return {"type": "array", "items": _parse_ts_type_expr(array_match.group(1), env, visiting)}

    record_match = _RECORD_GENERIC_RE.match(expr)
    if record_match:
        args = _split_top_level(record_match.group(1), frozenset({","}))
        if len(args) == 2:
            return {
                "type": "object",
                "additionalProperties": _parse_ts_type_expr(args[1], env, visiting),
            }

    if expr.startswith("{") and expr.endswith("}"):
        return _parse_ts_object_body(expr[1:-1].strip(), env, visiting)

    unquoted = _unquote_literal(expr)
    if unquoted is not None:
        return {"type": "string", "enum": [unquoted]}
    if expr in {"true", "false"}:
        return {"type": "boolean", "enum": [expr == "true"]}
    if _NUMBER_RE.match(expr):
        num = float(expr)
        val: int | float = int(num) if num.is_integer() and "." not in expr else num
        return {"type": "integer" if float(val).is_integer() else "number", "enum": [val]}

    primitive = _PRIMITIVE_TS_TYPES.get(expr)
    if primitive is not None:
        return dict(primitive)

    if _IDENT_RE.match(expr) and expr in env:
        if expr in visiting:
            return {"type": "object"}
        visiting.add(expr)
        try:
            return _parse_ts_type_expr(env[expr], env, visiting)
        finally:
            visiting.remove(expr)

    raise ValueError(f'Unsupported TypeScript type expression: "{expr}".')


def infer_schema_from_typescript(raw: str) -> dict[str, Any]:
    """Infer a JSON Schema from TypeScript interface/type declarations."""
    cleaned = _strip_ts_comments(raw).strip()
    env: dict[str, str] = {}
    root_name: str | None = None
    pos = 0
    length = len(cleaned)

    while pos < length:
        while pos < length and (cleaned[pos].isspace() or cleaned[pos] == ";"):
            pos += 1
        if pos >= length:
            break
        rest = cleaned[pos:]
        iface_match = _IFACE_DECL_RE.match(rest)
        if iface_match:
            name = iface_match.group(1)
            open_idx = pos + len(iface_match.group(0)) - 1
            close_idx = _find_matching_brace(cleaned, open_idx)
            if close_idx < 0:
                raise ValueError(f'Unclosed brace in interface "{name}".')
            env[name] = cleaned[open_idx : close_idx + 1]
            root_name = name
            pos = close_idx + 1
            continue
        type_match = _TYPE_DECL_RE.match(rest)
        if type_match:
            name = type_match.group(1)
            expr_start = pos + len(type_match.group(0))
            expr_end = _extract_balanced_type_decl_end(cleaned, expr_start)
            expr_body = cleaned[expr_start:expr_end].strip()
            if not expr_body:
                raise ValueError(f'Empty type alias "{name}".')
            env[name] = expr_body
            root_name = name
            pos = expr_end + 1
            continue
        if not env and rest.startswith("{"):
            close_idx = _find_matching_brace(cleaned, pos)
            if close_idx < 0:
                raise ValueError("Unclosed brace in object type definition.")
            return _parse_ts_type_expr(cleaned[pos : close_idx + 1], env, set())
        raise ValueError("Could not parse input as JSON or TypeScript interface/type definition.")

    if root_name is None:
        raise ValueError("No TypeScript interface or type definition found.")
    return _parse_ts_type_expr(env[root_name], env, {root_name})


def infer_json_schema_from_sample(sample: str) -> dict[str, Any]:
    """Infer a JSON Schema from a sample JSON value or TypeScript interface/type."""
    trimmed = sample.strip()
    if not trimmed:
        return {"ok": False, "error": "Provide a sample JSON snippet or TypeScript interface/type."}

    if not _TS_DECL_START_RE.search(trimmed):
        try:
            parsed: Any = json.loads(trimmed)
        except json.JSONDecodeError:
            parsed = None
            has_json = False
        else:
            has_json = True
        if has_json:
            return {
                "ok": True,
                "source": "json",
                "schema": infer_schema_from_json_value(parsed),
            }

    try:
        return {
            "ok": True,
            "source": "typescript",
            "schema": infer_schema_from_typescript(trimmed),
        }
    except ValueError as err:
        return {"ok": False, "error": str(err)}


def _format_table_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    try:
        return json.dumps(value, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(value)


def _normalize_structured_input(data: Any) -> Any:
    if not isinstance(data, str):
        return data
    trimmed = data.strip()
    if not trimmed:
        return ""
    if (
        trimmed.startswith(("{", "["))
        or trimmed in {"null", "true", "false"}
        or _JSON_NUMBER_RE.match(trimmed)
    ):
        try:
            return json.loads(trimmed)
        except json.JSONDecodeError:
            return data
    return data


def _project_table_dict(value: dict[str, Any]) -> dict[str, Any]:
    raw_cols = value.get("columns")
    raw_rows = value.get("rows")
    if (
        _is_any_list(raw_cols)
        and _is_any_list(raw_rows)
        and all(isinstance(c, str) for c in raw_cols)
    ):
        columns: list[str] = [str(c) for c in raw_cols]
        rows: list[list[str]] = []
        for row in raw_rows:
            if _is_any_list(row):
                rows.append(
                    [_format_table_cell(row[i] if i < len(row) else None) for i in range(len(columns))]
                )
            elif _is_plain_dict(row):
                rows.append([_format_table_cell(row.get(col)) for col in columns])
            else:
                rows.append(
                    [_format_table_cell(row) if i == 0 else "" for i in range(len(columns))]
                )
        result: dict[str, Any] = {"columns": columns, "rows": rows}
        if isinstance(value.get("title"), str):
            result["title"] = value["title"]
        return result

    columns = [str(k) for k in value]
    if not columns:
        return {"columns": [], "rows": []}
    return {"columns": columns, "rows": [[_format_table_cell(value[col]) for col in columns]]}


def structured_result_to_table_rows(data: Any) -> dict[str, Any]:
    """Project structured JSON output into table columns and stringified rows."""
    value = _normalize_structured_input(data)
    if _is_plain_dict(value):
        return _project_table_dict(value)

    if _is_any_list(value):
        if not value:
            return {"columns": [], "rows": []}
        if any(_is_plain_dict(item) for item in value):
            columns: list[str] = []
            seen: set[str] = set()
            for item in value:
                if _is_plain_dict(item):
                    for key in item:
                        key_str = str(key)
                        if key_str not in seen:
                            seen.add(key_str)
                            columns.append(key_str)
            rows: list[list[str]] = []
            for item in value:
                if _is_plain_dict(item):
                    rows.append([_format_table_cell(item.get(col)) for col in columns])
                else:
                    rows.append(
                        [_format_table_cell(item) if i == 0 else "" for i in range(len(columns))]
                    )
            return {"columns": columns, "rows": rows}

        if all(_is_any_list(item) for item in value):
            list_rows = cast(list[list[Any]], value)
            max_cols = max((len(row) for row in list_rows), default=0)
            columns = [f"col_{idx + 1}" for idx in range(max_cols)]
            rows = [
                [_format_table_cell(row[i] if i < len(row) else None) for i in range(max_cols)]
                for row in list_rows
            ]
            return {"columns": columns, "rows": rows}

        return {"columns": ["value"], "rows": [[_format_table_cell(item)] for item in value]}

    return {"columns": ["value"], "rows": [[_format_table_cell(value)]]}


def escape_csv_cell(cell: str) -> str:
    """Escape a single CSV cell according to RFC 4180."""
    if any(ch in cell for ch in ('"', ",", "\n", "\r")):
        return '"' + cell.replace('"', '""') + '"'
    return cell


def structured_result_to_csv(data: Any) -> str:
    """Serialize structured output to RFC 4180 CSV with CRLF line endings."""
    table = structured_result_to_table_rows(data)
    columns: list[str] = table["columns"]
    rows: list[list[str]] = table["rows"]
    if not columns and not rows:
        return ""
    lines = [",".join(escape_csv_cell(col) for col in columns)]
    lines.extend(",".join(escape_csv_cell(cell) for cell in row) for row in rows)
    return "\r\n".join(lines)


def format_structured_json_export(data: Any) -> str:
    """Format structured output as deterministic, pretty-printed JSON with trailing newline."""
    if data is None:
        return ""
    normalized = _normalize_structured_input(data)
    return json.dumps(normalized, indent=2) + "\n"


def _matches_schema_type(value: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "number":
        return _is_real_number(value) and math.isfinite(float(value))
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def _validate_value_against_schema(
    value: Any, schema: dict[str, Any], path_label: str
) -> str | None:
    enum_vals = schema.get("enum")
    if _is_any_list(enum_vals):
        if not any(type(entry) is type(value) and entry == value for entry in enum_vals):
            return f"{path_label} must match one of the allowed enum values."

    schema_type = schema.get("type")
    if isinstance(schema_type, str):
        if not _matches_schema_type(value, schema_type):
            return f'{path_label} expected type "{schema_type}".'
    elif _is_any_list(schema_type):
        if not any(isinstance(t, str) and _matches_schema_type(value, t) for t in schema_type):
            return f"{path_label} did not match any allowed type."

    if _is_real_number(value):
        minimum = schema.get("minimum")
        if _is_real_number(minimum) and float(value) < float(minimum):
            return f"{path_label} must be >= {minimum}."
        maximum = schema.get("maximum")
        if _is_real_number(maximum) and float(value) > float(maximum):
            return f"{path_label} must be <= {maximum}."

    items_schema = schema.get("items")
    if _is_any_list(value) and _is_plain_dict(items_schema):
        for idx, item in enumerate(value):
            err = _validate_value_against_schema(item, items_schema, f"{path_label}[{idx}]")
            if err is not None:
                return err

    if _is_plain_dict(value):
        required = schema.get("required")
        if _is_any_list(required):
            for req_key in required:
                if isinstance(req_key, str) and req_key not in value:
                    return f'{path_label} is missing required property "{req_key}".'
        props = schema.get("properties")
        if _is_plain_dict(props):
            for key, prop_schema in props.items():
                if key in value and _is_plain_dict(prop_schema):
                    err = _validate_value_against_schema(value[key], prop_schema, f"{path_label}.{key}")
                    if err is not None:
                        return err
            if schema.get("additionalProperties") is False:
                for key in value:
                    if key not in props:
                        return f'{path_label} contains unexpected property "{key}".'

    return None


def _estimate_streaming_percent(
    trimmed: str,
    bracket_depth: int,
    max_depth: int,
    schema: dict[str, Any] | None,
) -> int:
    if schema is not None:
        required = schema.get("required")
        if _is_any_list(required) and required:
            str_keys = [k for k in required if isinstance(k, str)]
            if str_keys:
                found = sum(1 for key in str_keys if f'"{key}"' in trimmed)
                ratio = found / len(str_keys)
                return max(10, min(95, round(15 + ratio * 75)))
    closed_ratio = (max_depth - bracket_depth) / max_depth if max_depth > 0 else 0.0
    return max(10, min(95, round(25 + closed_ratio * 65)))


def _scan_json_brackets(trimmed: str) -> tuple[int, int, bool, str | None]:
    stack: list[str] = []
    in_string = False
    escaped = False
    max_depth = 0
    for idx, ch in enumerate(trimmed):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            stack.append("}")
            max_depth = max(max_depth, len(stack))
        elif ch == "[":
            stack.append("]")
            max_depth = max(max_depth, len(stack))
        elif ch in {"}", "]"}:
            expected = stack.pop() if stack else None
            if expected != ch:
                return len(stack), max_depth, in_string, f'Unexpected closing token "{ch}" at position {idx}.'
    return len(stack), max_depth, in_string, None


def validate_streaming_json(
    chunk: str,
    schema: dict[str, Any] | None = None,
    *,
    is_complete: bool = False,
) -> dict[str, Any]:
    """Validate partial or complete streaming JSON and emit a conformance badge state."""
    trimmed = chunk.strip()
    if not trimmed:
        if is_complete:
            return {
                "state": "invalid",
                "bracketDepth": 0,
                "completePercent": 0,
                "badgeLabel": "Invalid JSON",
                "error": "Empty JSON output.",
            }
        return {
            "state": "streaming",
            "bracketDepth": 0,
            "completePercent": 0,
            "badgeLabel": "Streaming JSON (0%)",
        }

    bracket_depth, max_depth, in_string, mismatch_err = _scan_json_brackets(trimmed)
    if mismatch_err is not None:
        return {
            "state": "invalid",
            "bracketDepth": bracket_depth,
            "completePercent": 0,
            "badgeLabel": "Invalid JSON",
            "error": mismatch_err,
        }

    if bracket_depth == 0 and not in_string:
        try:
            parsed: Any = json.loads(trimmed)
        except json.JSONDecodeError as err:
            return {
                "state": "invalid",
                "bracketDepth": 0,
                "completePercent": 0,
                "badgeLabel": "Invalid JSON",
                "error": str(err),
            }
        if schema is not None:
            schema_err = _validate_value_against_schema(parsed, schema, "$")
            if schema_err is not None:
                return {
                    "state": "invalid",
                    "bracketDepth": 0,
                    "completePercent": 100,
                    "badgeLabel": "Schema mismatch",
                    "error": schema_err,
                }
            return {
                "state": "valid",
                "bracketDepth": 0,
                "completePercent": 100,
                "badgeLabel": "100% Schema Valid",
            }
        return {
            "state": "valid",
            "bracketDepth": 0,
            "completePercent": 100,
            "badgeLabel": "100% Valid JSON",
        }

    partial_pct = _estimate_streaming_percent(trimmed, bracket_depth, max_depth, schema)
    if is_complete:
        return {
            "state": "invalid",
            "bracketDepth": bracket_depth,
            "completePercent": partial_pct,
            "badgeLabel": "Incomplete JSON",
            "error": "Stream ended before JSON closed.",
        }
    return {
        "state": "streaming",
        "bracketDepth": bracket_depth,
        "completePercent": partial_pct,
        "badgeLabel": f"Streaming JSON ({partial_pct}%)",
    }


def format_live_validation_badge(result: dict[str, Any]) -> dict[str, str]:
    """Map a streaming JSON validation result to badge presentation tone and text."""
    state = result.get("state")
    label = str(result.get("badgeLabel", ""))
    if state == "valid":
        return {"text": label, "tone": "success"}
    if state == "invalid":
        return {"text": label, "tone": "error"}
    return {"text": label, "tone": "neutral"}
