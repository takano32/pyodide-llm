# tests/unit/test_tokenizer_control_sanitize.py (T1378)
from __future__ import annotations

from convert.tokenizer import tokenizer_bin
from engine.tokenizer import Tokenizer, sanitize_decoded_text, sanitize_for_log


def _build_bpe_tokenizer() -> Tokenizer:
    pieces = (
        [("<unk>", 0.0, False), ("<s>", 0.0, False), ("</s>", 0.0, False)]
        + [(f"<0x{b:02X}>", -1.0, True) for b in range(256)]
        + [("▁", -0.5, True), ("▁hello", -0.5, True)]
    )
    data = tokenizer_bin(pieces, len(pieces))
    return Tokenizer(data, len(pieces), kind="bpe")


def test_decode_safe_strips_nul_ansi_and_c0_c1_controls():
    tok = _build_bpe_tokenizer()
    raw = "hello\x00world\x1b[31mRED\x1b[0m\x07\x7f\x85\nline2\t日本語🚀"
    ids = tok.encode(raw)
    # decode_batch preserves raw bytes, while decode_safe strips unsafe controls
    assert "\x00" in tok.decode_batch(ids)
    safe = tok.decode_safe(ids)
    assert safe == "helloworldRED\nline2\t日本語🚀"
    assert "\x00" not in safe
    assert "\x1b" not in safe
    assert "\x07" not in safe
    assert "\x7f" not in safe

    strict = tok.decode_safe(ids, keep_whitespace=False)
    assert strict == "helloworldREDline2日本語🚀"


def test_sanitize_for_log_escapes_control_and_truncates():
    payload = "ok\x00\x1b[2J\r\nforged-log-line"
    logged = sanitize_for_log(payload, max_chars=128)
    assert "\\x00" in logged
    assert "\\x1b[2J" in logged
    assert "\\x0d\\x0a" in logged
    assert "\n" not in logged
    assert "\x00" not in logged

    clipped = sanitize_for_log("a" * 100, max_chars=20)
    assert len(clipped) == 20
    assert clipped.endswith("...")
    assert sanitize_decoded_text("plain text") == "plain text"
