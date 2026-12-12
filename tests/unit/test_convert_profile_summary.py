"""T1585: Unit and integration tests for conversion profiling and JSON summary output."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from conftest import synthetic_weights
from convert.conversion import Conversion
from convert.profile import PROFILE_SCHEMA_VERSION, ConversionProfiler, TensorProfile
from made_up import hugging_face, safetensors_file


def _tiny_tokenizer_json(vocab_size: int) -> bytes:
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for i in range(3, vocab_size):
        vocab[f"w{i}"] = i
    payload = {
        "version": "1.0",
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "use_regex": True},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": True},
            {"id": 1, "content": "<s>", "special": True},
            {"id": 2, "content": "</s>", "special": True},
        ],
    }
    return json.dumps(payload).encode("utf-8")


def _make_tiny_safetensors(dtype: str = "F32") -> tuple[str, int, str, bytes, bytes]:
    config, weights = synthetic_weights(n_kv_heads=2)
    tensors, published = hugging_face(config, weights, True)
    raw = safetensors_file(tensors, dtype)
    header_len = int.from_bytes(raw[:8], "little")
    base = 8 + header_len
    header_text = raw[8:base].decode("utf-8")
    tok_bytes = _tiny_tokenizer_json(published["vocab_size"])
    return header_text, base, json.dumps(published), tok_bytes, raw[base:]


def _deterministic_clock(step_s: float = 0.001):
    now = [0.0]

    def tick() -> float:
        now[0] += step_s
        return now[0]

    return tick


class TestConversionProfilerUnit:
    def test_schema_totals_and_slowest_ordering(self) -> None:
        profiler = ConversionProfiler(top_k=2)
        profiler.record("layer.0.wq", read_ms=1.5, quantize_ms=2.5, convert_ms=5.0, dtype="BF16", elements=1024, chunks=1)
        profiler.record("layer.0.wq", read_ms=0.5, quantize_ms=1.5, convert_ms=3.0, dtype="BF16", elements=1024, chunks=1)
        profiler.record("layer.0.wk", read_ms=0.2, quantize_ms=0.3, convert_ms=1.0, dtype="BF16", elements=512, chunks=1)
        profiler.record("embed.weight", read_ms=3.0, quantize_ms=4.0, convert_ms=10.0, dtype="F32", elements=4096, chunks=2)

        summary = profiler.summary(model_dtype="int8")
        assert summary["schema_version"] == PROFILE_SCHEMA_VERSION
        assert summary["dtype"] == "int8"
        assert summary["tensor_count"] == 3

        totals = summary["totals"]
        tensors = summary["tensors"]
        assert totals["read_ms"] == pytest.approx(sum(t["read_ms"] for t in tensors))
        assert totals["quantize_ms"] == pytest.approx(sum(t["quantize_ms"] for t in tensors))
        assert totals["convert_ms"] == pytest.approx(sum(t["convert_ms"] for t in tensors))
        assert totals["total_ms"] == totals["convert_ms"]
        assert totals["other_ms"] == pytest.approx(totals["convert_ms"] - totals["read_ms"] - totals["quantize_ms"])
        assert totals["elements"] == 1024 * 2 + 512 + 4096
        assert totals["chunks"] == 5

        for item in tensors:
            assert item["read_ms"] >= 0.0
            assert item["quantize_ms"] >= 0.0
            assert item["other_ms"] >= 0.0
            assert item["convert_ms"] >= item["read_ms"] + item["quantize_ms"]
            assert item["total_ms"] == item["convert_ms"]

        slowest = summary["slowest_tensors"]
        assert [t["name"] for t in slowest] == ["embed.weight", "layer.0.wq"]

    def test_convert_ms_clamped_to_at_least_read_plus_quantize(self) -> None:
        profiler = ConversionProfiler()
        profiler.record("t0", read_ms=2.0, quantize_ms=3.0, convert_ms=4.0)
        entry = profiler.summary()["tensors"][0]
        assert entry["convert_ms"] == 5.0
        assert entry["other_ms"] == 0.0

    def test_to_json_and_write_json_file_and_stream(self, tmp_path: Path) -> None:
        profiler = ConversionProfiler()
        profiler.record("w0", read_ms=1.0, quantize_ms=2.0, convert_ms=3.5, dtype="F32", elements=64)

        raw_json = profiler.to_json(model_dtype="int8")
        parsed = json.loads(raw_json)
        assert parsed == profiler.summary(model_dtype="int8")

        out_file = tmp_path / "nested" / "profile.json"
        written = profiler.write_json(out_file, model_dtype="int8")
        assert out_file.exists()
        assert json.loads(out_file.read_text(encoding="utf-8")) == written

        buf = io.StringIO()
        stream_written = profiler.write_json(buf, model_dtype="int8")
        assert json.loads(buf.getvalue()) == stream_written

    def test_validation_guards(self) -> None:
        with pytest.raises(TypeError, match="clock must be callable"):
            ConversionProfiler(clock="not-callable")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="top_k"):
            ConversionProfiler(top_k=-1)
        profiler = ConversionProfiler()
        with pytest.raises(ValueError, match="non-empty string"):
            profiler.record("")
        for bad in (-0.1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="read_ms"):
                profiler.record("w", read_ms=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="elements"):
            profiler.record("w", elements=-1)
        with pytest.raises(ValueError, match="chunks"):
            profiler.record("w", chunks=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="destination"):
            profiler.write_json(123)  # type: ignore[arg-type]
        assert TensorProfile("x", read_ms=1.0, quantize_ms=2.0, convert_ms=4.0).other_ms == 1.0


class TestConversionProfilingIntegration:
    def test_disabled_by_default_has_no_profiler_and_matches_profiled_checkpoint(self) -> None:
        header, base, cfg, tok, payload = _make_tiny_safetensors("F32")

        plain_conv = Conversion(header, base, cfg, tok, "tokenizer.json", dtype="int8", start=base)
        assert plain_conv.profiler is None
        assert plain_conv.profile_summary() is None
        assert plain_conv.profile_json() is None
        plain_conv.feed(payload)
        plain_conv.finish()

        prof_conv = Conversion(
            header,
            base,
            cfg,
            tok,
            "tokenizer.json",
            dtype="int8",
            start=base,
            profile=True,
            profile_clock=_deterministic_clock(0.002),
        )
        assert prof_conv.profiler is not None
        prof_conv.feed(payload)
        prof_conv.finish()

        assert bytes(prof_conv.checkpoint) == bytes(plain_conv.checkpoint)
        summary = prof_conv.profile_summary()
        assert summary is not None
        assert summary["schema_version"] == PROFILE_SCHEMA_VERSION
        assert summary["dtype"] == "int8"
        assert summary["tensor_count"] > 0

        totals = summary["totals"]
        tensors = summary["tensors"]
        assert totals["read_ms"] > 0.0
        assert totals["quantize_ms"] > 0.0
        assert totals["convert_ms"] >= totals["read_ms"] + totals["quantize_ms"]
        assert totals["read_ms"] == pytest.approx(sum(t["read_ms"] for t in tensors))
        assert totals["quantize_ms"] == pytest.approx(sum(t["quantize_ms"] for t in tensors))
        assert totals["convert_ms"] == pytest.approx(sum(t["convert_ms"] for t in tensors))
        assert totals["total_ms"] == totals["convert_ms"]
        assert totals["elements"] == sum(t["elements"] for t in tensors)

        # JSON output parses cleanly and matches summary dict
        json_text = prof_conv.profile_json()
        assert json_text is not None
        assert json.loads(json_text) == summary

    def test_profile_out_writes_json_file_on_finish(self, tmp_path: Path) -> None:
        header, base, cfg, tok, payload = _make_tiny_safetensors("F32")
        out_path = tmp_path / "reports" / "convert-profile.json"
        conv = Conversion(
            header,
            base,
            cfg,
            tok,
            "tokenizer.json",
            dtype="int8",
            start=base,
            profile_out=out_path,
            profile_clock=_deterministic_clock(0.001),
        )
        conv.feed(payload)
        assert not out_path.exists()
        conv.finish()

        assert out_path.exists()
        on_disk: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
        assert on_disk == conv.profile_summary()
        assert on_disk["tensor_count"] > 0
        assert len(on_disk["slowest_tensors"]) > 0

    def test_profiling_preserves_widened_numpy_reporting_for_bf16(self) -> None:
        header, base, cfg, tok, payload = _make_tiny_safetensors("BF16")
        conv = Conversion(
            header,
            base,
            cfg,
            tok,
            "tokenizer.json",
            dtype="int8",
            start=base,
            profile=True,
            profile_clock=_deterministic_clock(0.001),
        )
        conv.feed(payload)
        conv.finish()
        assert conv.widened.get("BF16") == "NumPy"
        summary = conv.profile_summary()
        assert summary is not None
        assert any(t["dtype"] == "BF16" for t in summary["tensors"])
