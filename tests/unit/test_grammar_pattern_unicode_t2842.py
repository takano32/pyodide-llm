"""T2842: Boundary tests for JSON Schema `pattern` constraints with Japanese Unicode ranges
and Unicode property escapes (`\\p{...}` / `\\P{...}`) in `src/python/engine/grammar_schema.py`."""
from __future__ import annotations

import pytest
from engine.grammar_schema import SchemaError, validate_json_value, validate_schema


@pytest.mark.parametrize(
    ("pattern", "valid_samples", "invalid_samples"),
    [
        # Hiragana range (\u3040-\u309f)
        (r"^[\u3040-\u309f]+$", ["あいうえお", "にほんご", "ぁゃゅょ"], ["アイウ", "日本語", "abc", ""]),
        # Katakana range (\u30a0-\u30ff)
        (r"^[\u30a0-\u30ff]+$", ["カタカナ", "コンピューター", "ヴァ"], ["かたかな", "漢字", "123"]),
        # CJK Unified Ideographs / Kanji range (\u4e00-\u9fff)
        (r"^[\u4e00-\u9fff]+$", ["日本語", "漢字", "東京"], ["ひらがな", "カタカナ", "Tokyo"]),
        # Combined Japanese text (Hiragana + Katakana + Kanji + iteration mark + chōonpu)
        (
            r"^[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fffー々]+$",
            ["東京タワーへ行く", "プログラミング言語", "日々"],
            ["Python言語", "123", ""],
        ),
        # Half-width Katakana range (\uff65-\uff9f)
        (r"^[\uff65-\uff9f]+$", ["ｱｲｳｴｵ", "ｶﾀｶﾅ"], ["カタカナ", "abc"]),
        # Literal Japanese character ranges (non-escaped)
        (r"^[ぁ-んァ-ヶー]+$", ["ひらがなカタカナ", "ラーメン"], ["漢字", "abc"]),
    ],
)
def test_japanese_unicode_range_patterns_validate_and_match_boundaries(
    pattern: str,
    valid_samples: list[str],
    invalid_samples: list[str],
) -> None:
    schema = validate_schema({"type": "string", "pattern": pattern})
    for sample in valid_samples:
        ok, errs = validate_json_value(sample, schema)
        assert ok, f"expected {sample!r} to match {pattern!r}, got {errs}"

    for sample in invalid_samples:
        ok, errs = validate_json_value(sample, schema)
        assert not ok, f"expected {sample!r} to fail {pattern!r}"
        assert errs


def test_astral_cjk_extension_b_unicode_range_pattern() -> None:
    schema = validate_schema({"type": "string", "pattern": r"^[\U00020000-\U0002a6df]+$"})
    assert validate_json_value("𠮷", schema)[0] is True
    assert validate_json_value("吉", schema)[0] is False


@pytest.mark.parametrize(
    "bad_pattern",
    [
        r"^\p{L}+$",
        r"^\p{N}+$",
        r"^\P{L}+$",
        r"^\p{Script=Hiragana}+$",
        r"^[\p{L}\p{N}]+$",
        r"^foo\\\p{L}+$",
    ],
)
def test_unicode_property_escapes_raise_clear_schema_error(bad_pattern: str) -> None:
    with pytest.raises(SchemaError, match="Unicode property escapes"):
        validate_schema({"type": "string", "pattern": bad_pattern})


def test_escaped_backslash_before_literal_p_brace_is_allowed() -> None:
    # `\\p{L}` is a literal backslash followed by `p{L}`, NOT a Unicode property escape.
    schema = validate_schema({"type": "string", "pattern": r"^\\p\{L\}$"})
    assert validate_json_value(r"\p{L}", schema)[0] is True
    assert validate_json_value("p{L}", schema)[0] is False


def test_reversed_unicode_range_and_redos_japanese_pattern_rejected() -> None:
    # Reversed range (\u309f > \u3040)
    with pytest.raises(SchemaError, match="invalid regular expression"):
        validate_schema({"type": "string", "pattern": r"^[\u309f-\u3040]+$"})

    # Nested quantifier ReDoS guard still applies to Unicode character classes
    with pytest.raises(SchemaError, match="ReDoS guard"):
        validate_schema({"type": "string", "pattern": r"^([\u3040-\u309f]+)+$"})


def test_japanese_pattern_combined_with_min_max_length_in_object_schema() -> None:
    schema = validate_schema(
        {
            "type": "object",
            "properties": {
                "kana_name": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 6,
                    "pattern": r"^[\u30a0-\u30ff]+$",
                }
            },
            "required": ["kana_name"],
            "additionalProperties": False,
        }
    )

    assert validate_json_value({"kana_name": "タロウ"}, schema) == (True, [])
    assert validate_json_value({"kana_name": "ア"}, schema)[0] is False
    assert validate_json_value({"kana_name": "カタカナナガイ"}, schema)[0] is False
    assert validate_json_value({"kana_name": "たろう"}, schema)[0] is False
