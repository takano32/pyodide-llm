"""Unit tests for src/python/engine/presets.py (T932.3.3)."""

from __future__ import annotations

import pytest
from engine.presets import (
    PRESET_SCHEMA_VERSION,
    PresetConfig,
    PresetError,
    decode_preset_query,
    deserialize_preset_json,
    encode_preset_query,
    serialize_preset_json,
    validate_preset,
)


def test_preset_json_and_url_roundtrip() -> None:
    preset = PresetConfig(
        name="Japanese Technical Tutor",
        model="hf-shisa-v2.1c-lfm2-350m-q4",
        system_prompt="You are a concise technical assistant.",
        temperature=0.4,
        top_p=0.85,
        top_k=32,
        max_tokens=1024,
        repeat_penalty=1.15,
        seed=42,
    )
    raw_json = serialize_preset_json(preset)
    restored_json = deserialize_preset_json(raw_json)
    assert restored_json == preset
    assert restored_json.schema_version == PRESET_SCHEMA_VERSION

    token = encode_preset_query(preset)
    assert "=" not in token
    assert "+" not in token
    assert "/" not in token
    restored_url = decode_preset_query(token)
    assert restored_url == preset


def test_preset_rejects_invalid_parameters_and_corrupted_tokens() -> None:
    with pytest.raises(PresetError):
        validate_preset({"name": "", "model": "tiny-lm"})

    with pytest.raises(PresetError):
        validate_preset({"name": "bad temp", "model": "tiny-lm", "temperature": 9.9})

    with pytest.raises(PresetError):
        validate_preset({"name": "bad top_p", "model": "tiny-lm", "top_p": 0.0})

    with pytest.raises(PresetError):
        validate_preset({"name": "bad bool", "model": "tiny-lm", "max_tokens": True})

    with pytest.raises(PresetError):
        validate_preset({"name": "unknown", "model": "tiny-lm", "evil_key": 123})

    with pytest.raises(PresetError):
        validate_preset({"name": "future", "model": "tiny-lm", "schema_version": 99})

    with pytest.raises(PresetError):
        decode_preset_query("!!!not-valid-base64!!!")

    with pytest.raises(PresetError):
        deserialize_preset_json("{not json")
