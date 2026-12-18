"""tests/unit/test_t3149_catalog_deep_invariants.py (T3149.2.3):
Deep catalog, split-artifact, pre-tokenizer, and sharded Safetensors/GGUF consistency audit:
  1. All 2,121+ models in `catalog/models.json` have unique ID/slug, valid non-empty URL/repo
     formats, valid size/parameter metadata, and lossless round-trip parity with
     `catalog/generated/index.json` and `catalog/generated/recipes.json`.
  2. Declarative pre-tokenizer registry (`PRETOKENIZER_REGISTRY`) covers all declared patterns
     with zero regex compilation errors and safe handling of CJK, emoji, combining marks,
     and null bytes.
  3. Three-shard Safetensors resume boundary continuity and GGUF header/offset consistency.
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pytest
from convert.conduct import Weights, conduct, several
from convert.gguf_mapping import gguf_model
from engine.pretokenize import (
    MIXED_STAGES,
    PATTERNS,
    PRETOKENIZER_REGISTRY,
    STAGED,
    STAGES,
    SUPPORTED_PRETOKENIZERS,
    pretokenize,
)

from scripts.build_catalog_split import (
    CATALOG_PATH,
    INDEX_PATH,
    RECIPES_PATH,
    derive_device_class,
    derive_tags,
    reconstruct_catalog,
    split_catalog,
)

SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


@pytest.fixture(scope="module")
def catalog_data() -> dict[str, Any]:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def index_data() -> dict[str, Any]:
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def recipes_data() -> dict[str, Any]:
    return json.loads(RECIPES_PATH.read_text(encoding="utf-8"))


def _is_positive_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _is_positive_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0


def _is_clean_relpath(val: Any) -> bool:
    return (
        isinstance(val, str)
        and bool(val)
        and val == val.strip()
        and not val.startswith("/")
        and ".." not in Path(val).parts
        and not any(ch.isspace() for ch in val)
    )


def _is_valid_https_url(val: Any) -> bool:
    if not isinstance(val, str) or not val or any(ch.isspace() for ch in val):
        return False
    parsed = urlparse(val)
    return parsed.scheme == "https" and bool(parsed.netloc) and bool(parsed.path)


# ---------------------------------------------------------------------------
# 1. Full 2,121+ catalog model invariants: unique IDs/slugs, URLs/repos, sizes
# ---------------------------------------------------------------------------


def test_all_2121_models_unique_id_and_slug_invariants(catalog_data: dict[str, Any]) -> None:
    """Every catalog model must have a unique, well-formed slug ID and valid cross-references."""
    models = catalog_data["models"]
    assert len(models) >= 2121, f"expected >= 2121 catalog models, got {len(models)}"

    by_id: dict[str, dict[str, Any]] = {}
    seen_lower: set[str] = set()
    for entry in models:
        mid = entry["id"]
        assert isinstance(mid, str) and SLUG_RE.match(mid), f"invalid slug id: {mid!r}"
        assert ".." not in mid, f"path traversal sequence in id: {mid!r}"
        assert mid not in by_id, f"duplicate model id: {mid!r}"
        lower = mid.lower()
        assert lower not in seen_lower, f"case-insensitive duplicate model id: {mid!r}"
        by_id[mid] = entry
        seen_lower.add(lower)

    assert catalog_data["defaultModel"] in by_id, "defaultModel missing from catalog models"

    for old_id, target_id in catalog_data["formerIds"].items():
        assert isinstance(old_id, str) and SLUG_RE.match(old_id), f"invalid formerId key: {old_id!r}"
        assert old_id not in by_id, f"formerId {old_id!r} collides with active model id"
        assert target_id in by_id, f"formerId {old_id!r} points to unknown target {target_id!r}"

    for entry in models:
        mid = entry["id"]
        shares = entry.get("shares")
        if shares is not None:
            assert isinstance(shares, list) and len(shares) >= 2, f"{mid}: shares must have >= 2 members"
            share_set = set(shares)
            assert len(share_set) == len(shares), f"{mid}: duplicate entries in shares"
            assert mid in share_set, f"{mid}: shares group must include own id"
            for ref in shares:
                assert ref in by_id, f"{mid}: shares references unknown id {ref!r}"
                peer_shares = by_id[ref].get("shares")
                assert isinstance(peer_shares, list) and set(peer_shares) == share_set, (
                    f"{mid}: asymmetric shares group with {ref!r}"
                )


def test_all_2121_models_valid_url_and_repo_formats(catalog_data: dict[str, Any]) -> None:
    """Every catalog model must declare valid, non-empty repo/URL/file source fields."""
    for entry in catalog_data["models"]:
        mid = entry["id"]

        if "source" in entry:
            assert REPO_RE.match(entry["source"]), f"{mid}: invalid source repo {entry['source']!r}"
        if "original" in entry:
            assert REPO_RE.match(entry["original"]), f"{mid}: invalid original repo {entry['original']!r}"

        if "hf" in entry:
            hf = entry["hf"]
            assert REPO_RE.match(hf["repo"]), f"{mid}: invalid hf.repo {hf['repo']!r}"
            rev = hf["revision"]
            assert isinstance(rev, str) and rev and rev == rev.strip() and not any(c.isspace() for c in rev), (
                f"{mid}: invalid hf.revision {rev!r}"
            )
            assert _is_clean_relpath(hf["weights"]), f"{mid}: invalid hf.weights {hf['weights']!r}"
            for opt_path_key in ("config", "tokenizer"):
                if opt_path_key in hf:
                    assert _is_clean_relpath(hf[opt_path_key]), (
                        f"{mid}: invalid hf.{opt_path_key} {hf[opt_path_key]!r}"
                    )
            if "vocabulary" in hf:
                vocab = hf["vocabulary"]
                assert REPO_RE.match(vocab["repo"]), f"{mid}: invalid hf.vocabulary.repo {vocab['repo']!r}"
                vrev = vocab["revision"]
                assert isinstance(vrev, str) and vrev and vrev == vrev.strip(), (
                    f"{mid}: invalid hf.vocabulary.revision {vrev!r}"
                )
            if "mmproj" in hf:
                mmproj = hf["mmproj"]
                assert REPO_RE.match(mmproj["repo"]), f"{mid}: invalid hf.mmproj.repo {mmproj['repo']!r}"
                assert isinstance(mmproj["revision"], str) and mmproj["revision"].strip(), (
                    f"{mid}: invalid hf.mmproj.revision {mmproj['revision']!r}"
                )
                assert _is_clean_relpath(mmproj["file"]), f"{mid}: invalid hf.mmproj.file {mmproj['file']!r}"
        elif "url" in entry:
            url_obj = entry["url"]
            assert _is_valid_https_url(url_obj["checkpoint"]), (
                f"{mid}: invalid url.checkpoint {url_obj['checkpoint']!r}"
            )
            tok_ref = url_obj["tokenizer"]
            assert _is_valid_https_url(tok_ref) or _is_clean_relpath(tok_ref), (
                f"{mid}: invalid url.tokenizer {tok_ref!r}"
            )
        elif "translation" in entry:
            tr = entry["translation"]
            for key in ("folder", "model", "source", "target", "from", "to"):
                assert _is_clean_relpath(tr[key]), f"{mid}: invalid translation.{key} {tr[key]!r}"
            if "shortlist" in tr:
                assert _is_clean_relpath(tr["shortlist"]["file"]), (
                    f"{mid}: invalid translation.shortlist.file {tr['shortlist']['file']!r}"
                )
        else:
            assert _is_clean_relpath(entry["checkpoint"]), f"{mid}: invalid site checkpoint {entry.get('checkpoint')!r}"
            assert _is_clean_relpath(entry["tokenizer"]), f"{mid}: invalid site tokenizer {entry.get('tokenizer')!r}"


def test_all_2121_models_valid_size_and_parameter_metadata(catalog_data: dict[str, Any]) -> None:
    """Every catalog model must have valid, positive, finite parameter count and byte-size metadata."""
    for entry in catalog_data["models"]:
        mid = entry["id"]

        params_b = entry["params_b"]
        assert _is_positive_finite_number(params_b) and params_b < 10_000, (
            f"{mid}: invalid params_b={params_b!r}"
        )

        ctx = entry["context_length"]
        assert _is_positive_int(ctx) and ctx >= 128, f"{mid}: invalid context_length={ctx!r}"

        if "hf" in entry:
            assert _is_positive_int(entry["download"]), f"{mid}: invalid download={entry.get('download')!r}"
            if "mmproj" in entry["hf"]:
                assert _is_positive_int(entry["hf"]["mmproj"]["bytes"]), (
                    f"{mid}: invalid hf.mmproj.bytes={entry['hf']['mmproj'].get('bytes')!r}"
                )
        else:
            assert _is_positive_int(entry["bytes"]), f"{mid}: invalid bytes={entry.get('bytes')!r}"
            if "translation" in entry and "shortlist" in entry["translation"]:
                assert _is_positive_int(entry["translation"]["shortlist"]["bytes"]), (
                    f"{mid}: invalid translation.shortlist.bytes"
                )

        for int_size_key in ("converted", "loaded", "table"):
            if int_size_key in entry:
                assert _is_positive_int(entry[int_size_key]), (
                    f"{mid}: invalid {int_size_key}={entry[int_size_key]!r}"
                )
        if "needs" in entry:
            assert _is_positive_finite_number(entry["needs"]), f"{mid}: invalid needs={entry['needs']!r}"

        gen = entry["generation"]
        steps = gen["steps"]
        temp = gen["temperature"]
        assert isinstance(steps, int) and not isinstance(steps, bool) and steps >= 0, (
            f"{mid}: invalid generation.steps={steps!r}"
        )
        assert isinstance(temp, (int, float)) and not isinstance(temp, bool) and math.isfinite(temp) and temp >= 0, (
            f"{mid}: invalid generation.temperature={temp!r}"
        )


def test_catalog_split_index_and_recipes_lossless_roundtrip(
    catalog_data: dict[str, Any],
    index_data: dict[str, Any],
    recipes_data: dict[str, Any],
) -> None:
    """Split artifacts `index.json` + `recipes.json` must round-trip losslessly to `catalog/models.json`."""
    models = catalog_data["models"]
    assert len(index_data["models"]) == len(models) >= 2121
    assert len(recipes_data["recipes"]) == len(models)

    expected_index, expected_recipes = split_catalog(catalog_data)
    assert index_data == expected_index, "catalog/generated/index.json drifted from split_catalog()"
    assert recipes_data == expected_recipes, "catalog/generated/recipes.json drifted from split_catalog()"

    reconstructed = reconstruct_catalog(
        index_data,
        recipes_data,
        catalog_data.get("$schema", "./schema.json"),
    )
    assert reconstructed == catalog_data, "reconstruct_catalog(index, recipes) did not match catalog/models.json"

    # Per-model derived index metadata invariants
    by_id = {m["id"]: m for m in models}
    for item in index_data["models"]:
        mid = item["id"]
        orig = by_id[mid]
        assert item["deviceClass"] == derive_device_class(item["download"]), f"{mid}: deviceClass drift"
        assert item["tags"] == derive_tags(orig), f"{mid}: tags drift"
        assert mid in recipes_data["recipes"], f"{mid}: missing from recipes.json"

    # Size budget: index.json < 50% of minified catalog/models.json
    minified_bytes = len(json.dumps(catalog_data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    index_bytes = INDEX_PATH.stat().st_size
    assert index_bytes < minified_bytes * 0.5, (
        f"index.json ({index_bytes} B) must be < 50% of minified catalog ({minified_bytes} B)"
    )


# ---------------------------------------------------------------------------
# 2. Pre-tokenizer registry: zero regex compilation errors & Unicode/NUL safety
# ---------------------------------------------------------------------------


def test_pretokenizer_registry_zero_regex_errors_and_complete_coverage() -> None:
    """All declared pre-tokenizer patterns must be compiled regexes with zero compilation errors."""
    expected_names = (
        frozenset(("none", "whitespace", "bert"))
        | frozenset(PATTERNS)
        | frozenset(STAGED)
        | frozenset(STAGES)
        | frozenset(MIXED_STAGES)
    )
    assert frozenset(PRETOKENIZER_REGISTRY) == expected_names
    assert SUPPORTED_PRETOKENIZERS == expected_names

    compiled_patterns: list[tuple[str, re.Pattern[str]]] = []
    for name, pat in PATTERNS.items():
        compiled_patterns.append((f"PATTERNS[{name}]", pat))
    for name, (first, then) in STAGED.items():
        compiled_patterns.append((f"STAGED[{name}].first", first))
        compiled_patterns.append((f"STAGED[{name}].then", then))
    for name, (_table, stage_tuple) in STAGES.items():
        for idx, pat in enumerate(stage_tuple):
            compiled_patterns.append((f"STAGES[{name}][{idx}]", pat))
    for name, mixed_tuple in MIXED_STAGES.items():
        for idx, (_table, pat) in enumerate(mixed_tuple):
            compiled_patterns.append((f"MIXED_STAGES[{name}][{idx}]", pat))

    assert len(compiled_patterns) >= 20
    for label, pat in compiled_patterns:
        assert isinstance(pat, re.Pattern), f"{label} is not a compiled re.Pattern"
        recompiled = re.compile(pat.pattern, pat.flags)
        assert recompiled.pattern == pat.pattern


@pytest.mark.parametrize("name", sorted(PRETOKENIZER_REGISTRY))
def test_pretokenizer_safe_cjk_emoji_combining_marks_and_null_bytes(name: str) -> None:
    """Every registered pre-tokenizer must safely handle CJK, emoji, combining marks, and NUL bytes."""
    payloads = [
        "日本語のテスト。漢字・ひらがな・カタカナ、中文测试，한국어 테스트！",
        "Hello 👨‍👩‍👧‍👦 🇯🇵 👍🏽 🚀✨ 1️⃣",
        "cafe\u0301 na\u0308ive a\u0300\u0323\u0302 \u304b\u3099",
        "\x00",
        "alpha\x00beta\x00\x00gamma",
        "日本語\x00👨‍👩‍👧‍👦\x00cafe\u0301\t123456\r\n's're'll",
    ]

    assert pretokenize("", name) == []

    for text in payloads:
        pieces = pretokenize(text, name)
        assert isinstance(pieces, list), f"{name}: expected list, got {type(pieces).__name__}"
        assert all(isinstance(p, str) and len(p) > 0 for p in pieces), (
            f"{name}: emitted empty or non-str piece for {text!r}: {pieces!r}"
        )
        # Determinism
        assert pretokenize(text, name) == pieces, f"{name}: non-deterministic output for {text!r}"

        if name not in ("whitespace", "bert"):
            assert "".join(pieces) == text, f"{name}: lossy pretokenization for {text!r}"
        else:
            # Whitespace-dropping pretokenizers still preserve NUL and non-whitespace characters
            joined = "".join(pieces)
            if "\x00" in text:
                assert "\x00" in joined, f"{name}: unexpectedly dropped NUL byte for {text!r}"
            assert joined == "".join(ch for ch in text if not ch.isspace()), (
                f"{name}: lost non-whitespace character for {text!r}"
            )


# ---------------------------------------------------------------------------
# 3. Three-shard Safetensors resume continuity & GGUF header/offset invariants
# ---------------------------------------------------------------------------


def _build_three_shard_safetensors() -> tuple[dict[str, bytes], bytes]:
    """Build three valid safetensors shards and return (files_by_name, concatenated_payload)."""
    t0 = np.arange(0, 20, dtype=np.float32).tobytes()  # 80 B
    t1 = np.arange(20, 45, dtype=np.float32).tobytes()  # 100 B
    t2 = np.arange(45, 75, dtype=np.float32).tobytes()  # 120 B
    shards: dict[str, bytes] = {}
    for idx, (tensor_name, payload) in enumerate((("w0", t0), ("w1", t1), ("w2", t2))):
        hdr = json.dumps(
            {tensor_name: {"dtype": "F32", "shape": [len(payload) // 4], "data_offsets": [0, len(payload)]}}
        ).encode("utf-8")
        shards[f"part{idx}.safetensors"] = struct.pack("<Q", len(hdr)) + hdr + payload
    return shards, t0 + t1 + t2


def _drive_several(files: dict[str, bytes], prefetch_extra: dict[str, int]) -> Weights:
    gen = several(list(files.keys()))
    sent: Any = None
    while True:
        try:
            req = gen.send(sent)
        except StopIteration as stop:
            assert isinstance(stop.value, Weights)
            return stop.value
        assert req[0] == "range"
        _, _place, name, start, _stop = req
        blob = files[name]
        header_len = int.from_bytes(blob[:8], "little")
        take = min(len(blob), 8 + header_len + prefetch_extra.get(name, 0))
        sent = (blob[start:take], len(blob))


@pytest.mark.parametrize("resume_begin", [0, 16, 24, 79, 80, 96, 179, 180, 212, 299, 300])
def test_three_shard_safetensors_resume_continuity(resume_begin: int) -> None:
    """Verify 3-shard Safetensors `several()` + `conduct()` resume preserves exact suffix bytes."""
    from convert import conduct as conduct_mod

    files, full_payload = _build_three_shard_safetensors()
    prefetch_extra = {"part0.safetensors": 24, "part1.safetensors": 32, "part2.safetensors": 40}
    weights = _drive_several(files, prefetch_extra)

    assert len(weights.ahead) == 24
    assert [len(a) for a in weights.stream_aheads] == [0, 32, 40]
    assert weights.before == 96
    assert weights.total == len(full_payload) == 300

    class _Collector:
        def __init__(self) -> None:
            self.buf = bytearray()

        def feed(self, part: bytes | bytearray | memoryview) -> float:
            self.buf.extend(part)
            return len(self.buf) / len(full_payload)

        def finish(self) -> None:
            pass

    collector = _Collector()
    wrapped = Weights(
        weights.header,
        weights.base,
        weights.streams,
        weights.before,
        weights.total,
        collector,
        weights.ahead,
        weights.stream_aheads,
    )

    orig_sources = conduct_mod.SOURCES
    try:

        class _FakeSource:
            alone = True

            @staticmethod
            def takes(_hf: Any) -> bool:
                return True

            @staticmethod
            def opened(_hf: Any, _cfg: Any, _make: Any) -> Any:
                if False:
                    yield
                return wrapped

        conduct_mod.SOURCES = (_FakeSource(),)  # type: ignore[assignment]
        gen = conduct({"weights": "model.safetensors"}, resume={"begin": resume_begin})
        req = next(gen)
        while True:
            if req[0] == "stream":
                _, _place, name, begin, end, _before, _total, feed_fn = req
                feed_fn(files[name][begin:end])
                req = gen.send(None)
            elif req[0] == "done":
                break
            else:
                raise AssertionError(f"Unexpected request: {req!r}")
    finally:
        conduct_mod.SOURCES = orig_sources

    assert bytes(collector.buf) == full_payload[resume_begin:]


def test_gguf_header_tensor_mapping_and_offset_consistency() -> None:
    """Verify `gguf_model()` produces consistent tensor names, shapes, and non-overlapping offsets."""
    meta: dict[str, Any] = {
        "general.architecture": "llama",
        "llama.block_count": 2,
        "llama.embedding_length": 64,
        "llama.feed_forward_length": 128,
        "llama.attention.head_count": 4,
        "llama.attention.head_count_kv": 2,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "llama.context_length": 2048,
        "llama.rope.freq_base": 10000.0,
    }
    tensors: dict[str, dict[str, Any]] = {
        "token_embd.weight": {"type": 0, "shape": [256, 64], "offset": 0},
        "output_norm.weight": {"type": 0, "shape": [64], "offset": 65536},
        "blk.0.attn_norm.weight": {"type": 0, "shape": [64], "offset": 65792},
        "blk.0.attn_q.weight": {"type": 0, "shape": [64, 64], "offset": 66048},
        "blk.1.attn_norm.weight": {"type": 0, "shape": [64], "offset": 82432},
        "blk.1.attn_q.weight": {"type": 0, "shape": [64, 64], "offset": 82688},
    }
    header, cfg = gguf_model(meta, tensors, base=1024)
    assert cfg["num_hidden_layers"] == 2
    assert cfg["hidden_size"] == 64
    assert cfg["num_attention_heads"] == 4
    assert cfg["num_key_value_heads"] == 2
    assert "model.embed_tokens.weight" in header
    assert "model.layers.0.self_attn.q_proj.weight" in header
    assert "model.layers.1.self_attn.q_proj.weight" in header

    # Offsets must be strictly increasing and non-overlapping
    spans = sorted(
        (entry["data_offsets"][0], entry["data_offsets"][1], name)
        for name, entry in header.items()
        if isinstance(entry, dict) and "data_offsets" in entry
    )
    assert len(spans) == len(tensors)
    for idx, (start, end, name) in enumerate(spans):
        assert end > start, f"empty tensor span for {name}"
        if idx > 0:
            prev_end = spans[idx - 1][1]
            assert start >= prev_end, f"overlapping GGUF tensor spans: {spans[idx - 1]} vs {(start, end, name)}"
