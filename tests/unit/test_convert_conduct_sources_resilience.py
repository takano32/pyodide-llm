"""Unit tests for T1506: conduct_sources.py strict guards, boundary values, and malformed-input resilience."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from convert.conduct_sources import (
    MAX_GGUF_SHARDS,
    TOKENIZERS,
    ProgressThrottle,
    candidates_of,
    integral,
    is_gguf,
    overridden,
    place_of,
    says_a_template,
    shards_of,
    split_gguf_names,
    validate_header_map,
    validate_source_entry,
    validate_source_url,
    vocabulary_of,
)


class _StepClock:
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


def test_validate_source_url_accepts_valid_and_rejects_malformed() -> None:
    assert validate_source_url("https://huggingface.co/org/model/resolve/main/model.gguf") == (
        "https://huggingface.co/org/model/resolve/main/model.gguf"
    )
    assert validate_source_url("  http://localhost:8080/weights.safetensors  ") == (
        "http://localhost:8080/weights.safetensors"
    )

    for bad in (
        None,
        123,
        "",
        "   ",
        "ftp://example.com/model.gguf",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "https:///missing-host.gguf",
        "https://example.com/a\r\nX-Injected: 1",
        "https://example.com/a\x00.gguf",
    ):
        with pytest.raises(ValueError):
            validate_source_url(bad)


def test_validate_header_map_rejects_injection_and_malformed_entries() -> None:
    assert validate_header_map(None) == {}
    assert validate_header_map({"Authorization": "Bearer tok", "X-Custom-1": "ok"}) == {
        "Authorization": "Bearer tok",
        "X-Custom-1": "ok",
    }

    for bad in (
        "not-a-mapping",
        ["Authorization"],
        {"": "v"},
        {"   ": "v"},
        {"Bad Header": "v"},
        {"X-Test\r\nInjected": "v"},
        {"X-Test": "line1\r\nline2"},
        {"X-Test": "bad\x00val"},
        {"X-Test": 42},
        {123: "v"},
    ):
        with pytest.raises(ValueError):
            validate_header_map(bad)


def test_validate_source_entry_guards_weights_urls_and_headers() -> None:
    valid = validate_source_entry(
        {
            "weights": "model.gguf",
            "url": "https://example.com/model.gguf",
            "headers": {"Accept": "application/octet-stream"},
        }
    )
    assert valid["weights"] == "model.gguf"

    valid_list = validate_source_entry({"weights": ["shard-1.gguf", Path("shard-2.gguf")]})
    assert len(valid_list["weights"]) == 2

    for bad in (
        None,
        "model.gguf",
        {},
        {"weights": ""},
        {"weights": "   "},
        {"weights": "bad\x00.gguf"},
        {"weights": []},
        {"weights": ["ok.gguf", ""]},
        {"weights": ["ok.gguf", None]},
        {"weights": "ok.gguf", "url": "javascript:void(0)"},
        {"weights": "ok.gguf", "headers": {"X-Bad": "a\nb"}},
    ):
        with pytest.raises(ValueError):
            validate_source_entry(bad)


def test_overridden_guards_boundary_values_and_corrupted_json() -> None:
    base_cfg = json.dumps({"vocab_size": 32000})

    # Valid overrides including bytes input and valid boundary values
    updated = json.loads(
        overridden(
            base_cfg.encode("utf-8"),
            {"max_position_embeddings": 1, "rope_scaling_factor": 2.5, "eos_token_id": [0, 2]},
        )
    )
    assert updated["max_position_embeddings"] == 1
    assert updated["rope_scaling_factor"] == 2.5
    assert updated["eos_token_id"] == [0, 2]

    # Empty overrides passthrough for str and UTF-8 bytes
    assert overridden(base_cfg, None) == base_cfg
    assert overridden(base_cfg.encode("utf-8"), {}) == base_cfg

    # Non-finite numbers, booleans, negative values, unknown keys, non-mapping overrides
    for bad_overrides in (
        {"rope_scaling_factor": float("inf")},
        {"rope_scaling_factor": float("-inf")},
        {"rope_scaling_factor": float("nan")},
        {"rope_scaling_factor": 0},
        {"rope_scaling_factor": True},
        {"max_position_embeddings": 0},
        {"max_position_embeddings": True},
        {"eos_token_id": -1},
        {"eos_token_id": []},
        {"eos_token_id": [1, False]},
        {"unknown_key": 1},
        ["not", "a", "mapping"],
    ):
        with pytest.raises(ValueError):
            overridden(base_cfg, bad_overrides)  # type: ignore[arg-type]

    # Corrupted / non-JSON / non-UTF8 / non-dict / NaN-constant config.json
    for bad_config in (
        None,
        123,
        b"\xff\xfe",
        "{broken json",
        "[1, 2, 3]",
        '{"rope_scaling_factor": NaN}',
    ):
        with pytest.raises(ValueError):
            overridden(bad_config, {"max_position_embeddings": 1024})  # type: ignore[arg-type]


def test_is_gguf_and_split_gguf_names_boundary_and_malformed_inputs() -> None:
    assert is_gguf({"weights": "model.GGUF"}) is True
    assert is_gguf({"weights": [Path("a.gguf"), "b.gguf"]}) is True
    assert is_gguf(None) is False
    assert is_gguf({}) is False
    assert is_gguf({"weights": None}) is False
    assert is_gguf({"weights": ".gguf"}) is False
    assert is_gguf({"weights": "/dir/.gguf"}) is False
    assert is_gguf({"weights": "model.gguf\x00"}) is False
    assert is_gguf({"weights": []}) is False
    assert is_gguf({"weights": ["a.gguf", ".gguf"]}) is False

    assert split_gguf_names("model-00001-of-00003.gguf") == [
        "model-00001-of-00003.gguf",
        "model-00002-of-00003.gguf",
        "model-00003-of-00003.gguf",
    ]
    assert split_gguf_names(["a.gguf", "b.gguf"]) == ["a.gguf", "b.gguf"]

    # Boundary & malformed shard indices / counts / lists
    assert split_gguf_names(None) is None
    assert split_gguf_names("model-00001-of-00001.gguf") is None
    assert split_gguf_names("model-00000-of-00003.gguf") is None
    assert split_gguf_names("model-00004-of-00003.gguf") is None
    assert split_gguf_names(f"model-00001-of-{MAX_GGUF_SHARDS + 1:05d}.gguf") is None
    assert split_gguf_names("   -00001-of-00002.gguf") is None
    assert split_gguf_names("model-00001-of-00002.gguf\n") is None
    assert split_gguf_names(["only-one.gguf"]) is None
    assert split_gguf_names(["a.gguf", ""]) is None
    assert split_gguf_names(["a.gguf", "b\x00.gguf"]) is None


def test_shards_of_filters_corrupted_and_unsafe_paths() -> None:
    payload = json.dumps(
        {
            "weight_map": {
                "w1": "model-00002-of-00002.safetensors",
                "w2": "model-00001-of-00002.safetensors",
                "bad_traversal": "../secret.safetensors",
                "bad_abs": "/etc/passwd",
                "bad_empty": "   ",
                "bad_nul": "a\x00b.safetensors",
                "bad_type": 123,
            }
        }
    )
    assert shards_of(payload) == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]

    for bad_index in (
        None,
        123,
        b"\xff\xfe",
        "{not json",
        "[]",
        '{"weight_map": null}',
        '{"weight_map": ["a.safetensors"]}',
        '{"weight_map": {"a": NaN}}',
    ):
        assert shards_of(bad_index) == []  # type: ignore[arg-type]


def test_says_a_template_vocabulary_place_and_candidates_resilience() -> None:
    assert says_a_template('{"chat_template": "{% for m in messages %}{% endfor %}"}') is True
    assert says_a_template(b'{"chat_template": "ok"}') is True
    for falsy_or_corrupt in (
        None,
        123,
        b"\xff\xfe",
        "{corrupt",
        "[]",
        '{"chat_template": ""}',
        '{"chat_template": false}',
        '{"chat_template": 0}',
        '{"chat_template": null}',
        '{"chat_template": NaN}',
    ):
        assert says_a_template(falsy_or_corrupt) is False  # type: ignore[arg-type]

    assert vocabulary_of(None) is None
    assert vocabulary_of({"vocabulary": "   "}) is None
    assert place_of(None) == "weights"
    assert place_of({"vocabulary": {"repo": "org/tok"}}) == "vocabulary"

    # Malformed hf / vocabulary / tokenizer fields recover cleanly to TOKENIZERS
    assert candidates_of(None) == list(TOKENIZERS)
    assert candidates_of({"vocabulary": "not-a-dict"}) == list(TOKENIZERS)
    assert candidates_of({"tokenizer": "   "}) == list(TOKENIZERS)
    assert candidates_of({"tokenizer": "bad\ntok.json"}) == list(TOKENIZERS)
    assert candidates_of({"tokenizer": 12345}) == list(TOKENIZERS)
    assert candidates_of({"tokenizer": ["", "  ", 42, "custom.json"]}) == ["custom.json"]
    assert candidates_of({"vocabulary": {"tokenizer": " vocab_tok.json "}}) == ["vocab_tok.json"]
    assert integral(5) is True
    assert integral(True) is False


def test_progress_throttle_guards_non_finite_progress_clock_and_callbacks() -> None:
    with pytest.raises(TypeError):
        ProgressThrottle(clock="not-callable")  # type: ignore[arg-type]

    clock = _StepClock(1.0)
    throttle = ProgressThrottle(min_interval_s=0.1, clock=clock)

    for bad_progress in (float("nan"), float("inf"), float("-inf"), True, "0.5"):
        with pytest.raises(ValueError):
            throttle.should_emit(bad_progress)  # type: ignore[arg-type]

    # Non-callable callback fails before mutating throttle counts
    before_emitted = throttle.emitted_count
    with pytest.raises(TypeError):
        throttle.call("not-callable", progress=0.5)  # type: ignore[arg-type]
    assert throttle.emitted_count == before_emitted

    # Non-finite clock output raises ValueError
    bad_clock_throttle = ProgressThrottle(clock=lambda: float("nan"))
    with pytest.raises(ValueError):
        bad_clock_throttle.should_emit(0.5)

    # Clock moving backwards does not crash and suppresses within interval
    seen: list[Any] = []
    assert throttle.call(seen.append, "first", progress=0.1) is True
    clock.value = 0.5  # moved backwards relative to 1.0
    assert throttle.call(seen.append, "backwards", progress=0.2) is False
    assert throttle.call(seen.append, "done", progress=1.0) is True
    assert seen == ["first", "done"]
