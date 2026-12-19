"""Structured output grammar presets: CSV, TSV, YAML key-value, and JSONL / NDJSON."""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from typing import Any

from engine.grammar_ir import GrammarState
from engine.grammar_json import JsonSchemaGrammar
from engine.grammar_schema import SchemaError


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
        return self.item_grammar.pure_string_body_remaining(state.record_state)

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

__all__ = [
    "DelimitedTableGrammar",
    "JsonlGrammar",
    "JsonlState",
    "YamlKeyValueGrammar",
    "_DelimitedState",
    "_YAML_KEY_CHARS",
    "_YamlState",
    "create_structured_grammar",
]
