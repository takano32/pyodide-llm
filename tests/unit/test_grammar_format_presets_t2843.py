"""T2843: Unit tests for JSON Schema `date`, `date-time`, `email`, and `uri`
format presets in `src/python/engine/grammar_schema.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.grammar_schema import (
    FORMAT_PATTERNS,
    SchemaError,
    validate_json_value,
    validate_schema,
)


@pytest.mark.parametrize(
    ("fmt", "valid_samples", "invalid_samples"),
    [
        (
            "date",
            ["2026-12-13", "2024-02-29", "1970-01-01", "2000-12-31"],
            [
                "2026-02-29",  # non-leap year Feb 29
                "2026-02-30",
                "2026-04-31",
                "2026-13-01",
                "2026-00-10",
                "2026/12/13",
                "26-12-13",
                "2026-12-13T00:00:00Z",
                "",
            ],
        ),
        (
            "date-time",
            [
                "2026-12-13T23:32:05Z",
                "2026-12-13t23:32:05z",
                "2026-12-13T23:32:05.123456+09:00",
                "2024-02-29T00:00:00-08:00",
                "2026-12-31T23:59:60Z",
            ],
            [
                "2026-12-13",
                "2026-12-13 23:32:05Z",
                "2026-12-13T23:32:05",  # missing timezone offset / Z
                "2026-02-29T12:00:00Z",  # invalid calendar date
                "2026-12-13T24:00:00Z",  # hour 24 out of range
                "2026-12-13T12:60:00Z",  # minute 60 out of range
                "2026-12-13T12:00:00+25:00",  # offset out of range
                "",
            ],
        ),
        (
            "email",
            [
                "alice@example.com",
                "first.last+tag@sub.example.co.jp",
                "user_123@localhost.localdomain",
                "a@b.io",
            ],
            [
                "plainaddress",
                "@example.com",
                "alice@",
                "alice@localhost",  # missing TLD dot
                ".alice@example.com",  # leading dot in local part
                "alice.@example.com",  # trailing dot in local part
                "ali..ce@example.com",  # consecutive dots
                "alice@-example.com",  # leading hyphen in domain label
                "alice@example.com ",
                "",
            ],
        ),
        (
            "uri",
            [
                "https://example.com",
                "https://example.com/path/to/page?q=1&b=2#sec",
                "http://localhost:8080/api",
                "ftp://files.example.org/archive.tar.gz",
                "mailto:user@example.com",
                "urn:isbn:0451450523",
            ],
            [
                "example.com",
                "/relative/path",
                "https://",
                "://missing-scheme.com",
                "123://bad-scheme-start.com",
                "https://example.com/has space",
                "",
            ],
        ),
    ],
)
def test_format_presets_validate_and_match_boundaries(
    fmt: str,
    valid_samples: list[str],
    invalid_samples: list[str],
) -> None:
    assert fmt in FORMAT_PATTERNS
    schema = validate_schema({"type": "string", "format": fmt})

    for sample in valid_samples:
        ok, errs = validate_json_value(sample, schema)
        assert ok, f"expected {sample!r} to match format {fmt!r}, got {errs}"

    for sample in invalid_samples:
        ok, errs = validate_json_value(sample, schema)
        assert not ok, f"expected {sample!r} to fail format {fmt!r}"
        assert errs
        assert f"format '{fmt}'" in errs[0]


@pytest.mark.parametrize("bad_format", ["uuid-v99", "", 123, None])
def test_unsupported_or_non_string_format_raises_schema_error(bad_format: object) -> None:
    with pytest.raises(SchemaError, match="unsupported string format"):
        validate_schema({"type": "string", "format": bad_format})


def test_format_presets_compose_with_object_schema_and_nullable() -> None:
    schema = validate_schema(
        {
            "type": "object",
            "properties": {
                "created_date": {"type": "string", "format": "date"},
                "updated_at": {"type": "string", "format": "date-time", "nullable": True},
                "contact": {"type": "string", "format": "email"},
                "homepage": {"type": "string", "format": "uri"},
            },
            "required": ["created_date", "contact", "homepage"],
            "additionalProperties": False,
        }
    )

    valid_obj = {
        "created_date": "2026-12-13",
        "updated_at": None,
        "contact": "dev+bot@pyodide-llm.org",
        "homepage": "https://pyodide-llm.org/docs?lang=ja",
    }
    assert validate_json_value(valid_obj, schema) == (True, [])

    bad_obj = {
        "created_date": "2026-12-13",
        "updated_at": "not-a-datetime",
        "contact": "dev+bot@pyodide-llm.org",
        "homepage": "https://pyodide-llm.org/docs",
    }
    ok, errs = validate_json_value(bad_obj, schema)
    assert not ok
    assert any("$.updated_at" in e and "date-time" in e for e in errs)
