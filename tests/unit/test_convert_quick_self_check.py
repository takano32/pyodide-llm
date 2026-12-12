"""T1596: Deterministic unit tests for opt-in post-conversion 1-token forward quick self-check."""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np
import pytest
from conftest import synthetic_weights
from convert import conversion as conversion_mod
from convert.conversion import Conversion, QuickSelfCheckResult, run_quick_self_check
from made_up import hugging_face, safetensors_file


def _tiny_tokenizer_json(vocab_size: int) -> bytes:
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4, "ab": 5}
    for i in range(6, vocab_size):
        vocab[f"w{i}"] = i
    payload = {
        "version": "1.0",
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"]]},
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": True},
            {"id": 1, "content": "<s>", "special": True},
            {"id": 2, "content": "</s>", "special": True},
        ],
    }
    return json.dumps(payload).encode("utf-8")


def _make_tiny_safetensors(
    dtype: str = "F32",
    *,
    corrupt_value: float | None = None,
) -> tuple[str, int, str, bytes, bytes]:
    config, weights = synthetic_weights(n_kv_heads=2)
    tensors, published = hugging_face(config, weights, True)
    if corrupt_value is not None:
        # Inject NaN/Inf into the token embedding row for token 0 and 1 so 1-token forward propagates it
        emb = np.array(tensors["model.embed_tokens.weight"], dtype=np.float32, copy=True)
        emb[0, 0] = corrupt_value
        emb[1, 0] = corrupt_value
        tensors["model.embed_tokens.weight"] = emb
    raw = safetensors_file(tensors, dtype)
    header_len = int.from_bytes(raw[:8], "little")
    base = 8 + header_len
    header_text = raw[8:base].decode("utf-8")
    tok_bytes = _tiny_tokenizer_json(published["vocab_size"])
    return header_text, base, json.dumps(published), tok_bytes, raw[base:]


def _deterministic_clock(step_s: float = 0.0025) -> Any:
    now = [0.0]

    def tick() -> float:
        now[0] += step_s
        return now[0]

    return tick


@pytest.mark.parametrize("out_dtype", ["float32", "int8"])
def test_healthy_converted_model_passes_quick_self_check(out_dtype: str) -> None:
    header, base, config_text, tok_bytes, body = _make_tiny_safetensors()
    conv = Conversion(header, base, config_text, tok_bytes, "tokenizer.json", dtype=out_dtype, start=base, self_check=True)
    conv.feed(body)
    conv.finish()

    result = conv.self_check_result
    assert isinstance(result, QuickSelfCheckResult)
    assert result.ok is True
    assert result.nan_count == 0
    assert result.inf_count == 0
    assert result.vocab_size > 0
    assert result.min_logit is not None and result.max_logit is not None
    assert result.min_logit <= result.max_logit
    assert result.error is None
    assert result.skipped_reason is None
    assert result.elapsed_ms >= 0.0

    as_dict = result.to_dict()
    assert as_dict["ok"] is True
    assert as_dict["nan_count"] == 0
    assert as_dict["inf_count"] == 0


def test_injected_nan_weight_is_caught_and_reported() -> None:
    header, base, config_text, tok_bytes, body = _make_tiny_safetensors(corrupt_value=float("nan"))
    conv = Conversion(header, base, config_text, tok_bytes, "tokenizer.json", dtype="float32", start=base, self_check=True)
    conv.feed(body)
    conv.finish()

    result = conv.self_check_result
    assert result is not None
    assert result.ok is False
    assert result.nan_count > 0
    assert result.error is not None
    assert "non-finite logits" in result.error


def test_injected_inf_weight_caught_and_strict_mode_raises() -> None:
    header, base, config_text, tok_bytes, body = _make_tiny_safetensors()
    conv = Conversion(header, base, config_text, tok_bytes, "tokenizer.json", dtype="float32", start=base)
    conv.feed(body)
    conv.finish()
    assert conv.checkpoint is not None

    # Corrupt embedding element 0 in the converted float32 checkpoint (right after 28-byte header) with +inf
    corrupted = bytearray(conv.checkpoint)
    struct.pack_into("<f", corrupted, 28, float("inf"))

    result = run_quick_self_check(corrupted, conv.tokenizer, conv.options, token_id=0, clock=_deterministic_clock())
    assert result.ok is False
    assert (result.nan_count + result.inf_count) > 0
    assert result.error is not None
    assert "non-finite logits" in result.error
    assert result.elapsed_ms == pytest.approx(2.5)

    # Strict mode on Conversion raises ValueError on finish() when NaN/Inf is present
    bad_header, bad_base, bad_cfg, bad_tok, bad_body = _make_tiny_safetensors(corrupt_value=float("inf"))
    strict_conv = Conversion(
        bad_header,
        bad_base,
        bad_cfg,
        bad_tok,
        "tokenizer.json",
        dtype="float32",
        start=bad_base,
        self_check=True,
        self_check_strict=True,
    )
    strict_conv.feed(bad_body)
    with pytest.raises(ValueError, match="quick self-check failed"):
        strict_conv.finish()


def test_disabled_default_path_has_zero_overhead(monkeypatch: pytest.MonkeyPatch) -> None:
    def _must_not_run(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("run_quick_self_check must not be called when self_check=False")

    monkeypatch.setattr(conversion_mod, "run_quick_self_check", _must_not_run)

    header, base, config_text, tok_bytes, body = _make_tiny_safetensors()
    conv = Conversion(header, base, config_text, tok_bytes, "tokenizer.json", dtype="int8", start=base)
    conv.feed(body)
    conv.finish()
    assert conv.self_check_result is None


def test_sink_mode_corrupted_bytes_and_argument_guards() -> None:
    # External sink mode (checkpoint=None) returns clean skipped diagnostic
    skipped = run_quick_self_check(None, b"", {}, clock=_deterministic_clock())
    assert skipped.ok is False
    assert skipped.skipped_reason is not None and "sink" in skipped.skipped_reason
    assert skipped.error is None
    assert skipped.elapsed_ms == pytest.approx(2.5)

    # Corrupted checkpoint bytes return structured error without crashing
    bad_ckpt = run_quick_self_check(b"\x00" * 16, b"", {})
    assert bad_ckpt.ok is False
    assert bad_ckpt.error is not None

    # Out-of-range token_id returns structured error
    header, base, config_text, tok_bytes, body = _make_tiny_safetensors()
    conv = Conversion(header, base, config_text, tok_bytes, "tokenizer.json", dtype="float32", start=base)
    conv.feed(body)
    conv.finish()
    oob = conv.quick_self_check(token_id=999999)
    assert oob.ok is False
    assert oob.error is not None and "out of range" in oob.error

    # Invalid argument types raise immediately
    for bad_token in (-1, True, "0"):
        with pytest.raises(ValueError, match="token_id"):
            run_quick_self_check(conv.checkpoint, conv.tokenizer, conv.options, token_id=bad_token)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="clock must be callable"):
        run_quick_self_check(conv.checkpoint, conv.tokenizer, conv.options, clock="bad")  # type: ignore[arg-type]
