"""T1680: Resilience, type-guard, and boundary tests for engine.translating."""
from __future__ import annotations

import math
import struct
from collections.abc import Iterator
from typing import Any

import engine.translating as translating
import numpy as np
import pytest
from engine.translating import (
    PIECES,
    STEPS,
    Translation,
    clear_vocabulary_cache,
    translation,
    vocabulary,
    vocabulary_cache_info,
    whole,
)


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _field_bytes(field_no: int, payload: bytes) -> bytes:
    return _varint((field_no << 3) | 2) + _varint(len(payload)) + payload


def _field_varint(field_no: int, value: int) -> bytes:
    return _varint((field_no << 3) | 0) + _varint(value)


def _field_float(field_no: int, value: float) -> bytes:
    return _varint((field_no << 3) | 5) + struct.pack("<f", value)


def _synthetic_spm(tag: str = "hello") -> bytes:
    pieces = [
        _field_bytes(1, b"<unk>") + _field_float(2, 0.0) + _field_varint(3, 2),
        _field_bytes(1, b"</s>") + _field_float(2, 0.0) + _field_varint(3, 3),
        _field_bytes(1, f"▁{tag}".encode()) + _field_float(2, -1.0) + _field_varint(3, 1),
    ]
    trainer_spec = _field_varint(3, 1)  # UNIGRAM
    return b"".join(_field_bytes(1, p) for p in pieces) + _field_bytes(2, trainer_spec)


class _FakeJsProxy:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def to_py(self) -> Any:
        return self._payload


class _FakeSource:
    def encode(self, text: str) -> list[int]:
        return [ord(ch) % 10 + 1 for ch in text]


class _FakeTranslator:
    """Minimal deterministic Translator double for edge-case & failure-mode testing."""

    def __init__(
        self,
        step_logits: list[np.ndarray],
        pieces: dict[int, bytes] | None = None,
        eos: tuple[int, int] = (0, 0),
    ) -> None:
        self.source = _FakeSource()
        self.eos = eos
        self._step_logits = step_logits
        self._pieces = pieces or {1: b" hi", 2: b" world"}

    def context(self, ids: list[int]) -> list[int]:
        return ids

    def steps(self, ids: list[int], context: Any = None) -> Iterator[np.ndarray]:
        yield from self._step_logits

    def piece(self, token: int) -> bytes:
        return self._pieces.get(token, b"?")


class TestVocabularyGuards:
    def setup_method(self) -> None:
        clear_vocabulary_cache()

    def test_accepts_bytes_bytearray_memoryview_and_jsproxy(self) -> None:
        spm = _synthetic_spm("alpha")
        t1 = vocabulary(spm)
        t2 = vocabulary(bytearray(spm))
        t3 = vocabulary(memoryview(spm))
        t4 = vocabulary(_FakeJsProxy(spm))  # type: ignore[arg-type]
        assert t1 is t2 is t3 is t4
        info = vocabulary_cache_info()
        assert info["size"] == 1
        assert info["misses"] == 1
        assert info["hits"] == 3

    @pytest.mark.parametrize("bad", [None, 1024, "spm", ["a"], {"a": 1}, 3.14])
    def test_rejects_non_bytes_inputs(self, bad: Any) -> None:
        with pytest.raises(TypeError, match="bytes-like"):
            vocabulary(bad)

    def test_rejects_empty_and_oversized_spm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            vocabulary(b"")
        monkeypatch.setattr(translating, "MAX_SPM_BYTES", 16)
        with pytest.raises(ValueError, match="exceeds limit"):
            vocabulary(_synthetic_spm("too-big"))

    def test_rejects_corrupted_empty_pieces_protobuf(self) -> None:
        # Valid protobuf wire format (trainer_spec only) but zero SentencePiece pieces
        only_trainer = _field_bytes(2, _field_varint(3, 1))
        with pytest.raises(ValueError, match="no pieces"):
            vocabulary(only_trainer)

    def test_zero_cache_capacity_disables_caching(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(translating, "MAX_VOCAB_CACHE", 0)
        spm = _synthetic_spm("nocache")
        t1 = vocabulary(spm)
        t2 = vocabulary(spm)
        assert t1 is not t2
        assert vocabulary_cache_info()["size"] == 0


class TestWholeAndTranslationGuards:
    def test_whole_valid_and_invalid(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert whole("hello") == ["hello"]
        assert whole("") == [""]
        with pytest.raises(TypeError, match="must be a str"):
            whole(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="must be a str"):
            whole(b"hello")  # type: ignore[arg-type]
        monkeypatch.setattr(translating, "MAX_PROMPT_CHARS", 5)
        with pytest.raises(ValueError, match="MAX_PROMPT_CHARS"):
            whole("123456")

    def test_translation_argument_validation(self) -> None:
        spm = _synthetic_spm("x")
        with pytest.raises(TypeError, match="language must be a str"):
            translation(b"m", spm, spm, 123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="No translation into 'de'"):
            translation(b"m", spm, spm, "de")
        with pytest.raises(TypeError, match="sentences must be callable"):
            translation(b"m", spm, spm, "en", sentences="not-callable")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="kernels must be a path"):
            translation(b"m", spm, spm, "en", kernels=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="disable must be an iterable"):
            translation(b"m", spm, spm, "en", disable="kernels")
        with pytest.raises(TypeError, match=r"disable\[1\] must be a str"):
            translation(b"m", spm, spm, "en", disable=["kernels", 99])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="model must not be empty"):
            translation(b"", spm, spm, "en")
        with pytest.raises(TypeError, match="model must be a byte buffer"):
            translation("not-bytes", spm, spm, "en")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="source must not be empty"):
            translation(b"m", b"", spm, "en")
        with pytest.raises(ValueError, match="target must not be empty"):
            translation(b"m", spm, b"", "en")
        with pytest.raises(ValueError, match="shortlist must not be empty"):
            translation(b"m", spm, spm, "en", shortlist=b"")


class TestTranslationClassResilience:
    def _ok_translator(self) -> _FakeTranslator:
        # Yields token 1 (" hi"), token 2 (" world"), then eos (0)
        return _FakeTranslator(
            [
                np.array([-np.inf, 5.0, 1.0], dtype=np.float32),
                np.array([-np.inf, 0.0, 4.0], dtype=np.float32),
                np.array([9.0, 0.0, 0.0], dtype=np.float32),
            ]
        )

    def test_constructor_guards(self) -> None:
        tr = self._ok_translator()
        with pytest.raises(TypeError, match="must not be None"):
            Translation(None, "int8, NumPy")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="missing required attribute"):
            Translation(object(), "int8, NumPy")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="backend must be a str"):
            Translation(tr, 123)  # type: ignore[arg-type,arg-type]
        with pytest.raises(ValueError, match="non-empty"):
            Translation(tr, "   ")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="sentences must be callable"):
            Translation(tr, "int8, NumPy", sentences=42)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="space must be a str"):
            Translation(tr, "int8, NumPy", space=None)  # type: ignore[arg-type]

        # Empty space string (Japanese) is valid
        inst = Translation(tr, "int8, NumPy", space="")  # type: ignore[arg-type]
        assert inst.space == ""

    def test_stretches_exact_boundaries_and_guards(self, monkeypatch: pytest.MonkeyPatch) -> None:
        inst = Translation(self._ok_translator(), "int8, NumPy")  # type: ignore[arg-type]
        assert inst.stretches("") == []
        exact = inst.stretches("a" * PIECES)
        assert len(exact) == 1 and len(exact[0]) == PIECES + 1 and exact[0][-1] == 0
        over = inst.stretches("a" * (PIECES + 1))
        assert [len(s) for s in over] == [PIECES + 1, 2]

        with pytest.raises(TypeError, match="must be a str"):
            inst.stretches(None)  # type: ignore[arg-type]
        monkeypatch.setattr(translating, "MAX_PROMPT_CHARS", 10)
        with pytest.raises(ValueError, match="MAX_PROMPT_CHARS"):
            inst.stretches("a" * 11)

    def test_generate_allows_neginf_masked_logits_and_flushes_utf8(self) -> None:
        # Masked -inf logits are valid (shortlist masking) and incomplete UTF-8 flushes with U+FFFD
        tr = _FakeTranslator(
            [
                np.array([-np.inf, 3.0, -np.inf], dtype=np.float32),
                np.array([1.0, -np.inf, -np.inf], dtype=np.float32),
            ],
            pieces={1: b"\xe3\x81"},  # truncated 3-byte UTF-8 sequence
        )
        inst = Translation(tr, "int8, NumPy")  # type: ignore[arg-type]
        out = "".join(inst.generate("abc"))
        assert out == "\ufffd"
        assert all(
            math.isfinite(v) for v in inst.stats.values() if isinstance(v, (int, float))
        )

    def test_generate_eager_prompt_and_splitter_guards(self, monkeypatch: pytest.MonkeyPatch) -> None:
        inst = Translation(self._ok_translator(), "int8, NumPy")  # type: ignore[arg-type]
        # Eager validation before iteration starts
        with pytest.raises(TypeError, match="must be a str"):
            inst.generate(None)  # type: ignore[arg-type]

        monkeypatch.setattr(translating, "MAX_PROMPT_CHARS", 4)
        with pytest.raises(ValueError, match="MAX_PROMPT_CHARS"):
            inst.generate("12345")

        monkeypatch.setattr(translating, "MAX_PROMPT_CHARS", 1000)
        bad_splitter_str = Translation(
            self._ok_translator(), "int8, NumPy", sentences=lambda s: s  # type: ignore[arg-type]
        )
        with pytest.raises(TypeError, match="iterable of strings"):
            list(bad_splitter_str.generate("hi"))

        bad_splitter_item = Translation(
            self._ok_translator(), "int8, NumPy", sentences=lambda _s: ["ok", 123]  # type: ignore[arg-type,list-item]
        )
        with pytest.raises(TypeError, match="non-str segment"):
            list(bad_splitter_item.generate("hi"))

        monkeypatch.setattr(translating, "MAX_SENTENCES", 2)
        many = Translation(
            self._ok_translator(), "int8, NumPy", sentences=lambda _s: ["a", "b", "c"]  # type: ignore[arg-type]
        )
        with pytest.raises(ValueError, match="MAX_SENTENCES"):
            list(many.generate("abc"))

    def test_generate_rejects_nan_empty_and_runaway_logits(self) -> None:
        nan_tr = _FakeTranslator([np.array([0.0, float("nan"), 1.0], dtype=np.float32)])
        with pytest.raises(ValueError, match="NaN logits"):
            list(Translation(nan_tr, "int8, NumPy").generate("a"))  # type: ignore[arg-type]

        empty_tr = _FakeTranslator([np.array([], dtype=np.float32)])
        with pytest.raises(ValueError, match="empty logits"):
            list(Translation(empty_tr, "int8, NumPy").generate("a"))  # type: ignore[arg-type]

        runaway_tr = _FakeTranslator([np.array([0.0, 1.0], dtype=np.float32)] * (STEPS + 1))
        with pytest.raises(ValueError, match="maximum step bound"):
            list(Translation(runaway_tr, "int8, NumPy").generate("a"))  # type: ignore[arg-type]

    def test_whitespace_only_prompt_yields_empty_with_finite_stats(self) -> None:
        inst = Translation(self._ok_translator(), "int8, NumPy")  # type: ignore[arg-type]
        assert list(inst.generate("   \n\t  ")) == []
        assert inst.stats["tokens"] == 0
        assert inst.stats["sampled"] == 0
        assert inst.stats["first_token_seconds"] == 0.0
        assert inst.stats["tokens_per_second"] == 0.0
