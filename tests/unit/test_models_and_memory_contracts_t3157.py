"""In-process Python SSOT contract tests for T3157.4.1.

Consolidates pure catalog, schema, license, memory-math, note-policy, and static
worker-message contracts extracted from:
- ``tests/contracts/models-check-more.ts``
- ``tests/runtime/memory-check.ts``
- ``tests/worker/worker-memory-check.ts``

Zero ``subprocess`` calls: reads repository JSON/TS sources directly.
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = ROOT / "catalog" / "models.json"
MEMORY_TS_PATH = ROOT / "src" / "models" / "memory.ts"
BYTES_FACTS_PATH = ROOT / "src" / "runtime" / "built" / "facts" / "bytes.ts"
WEIGHTS_FACTS_PATH = ROOT / "src" / "runtime" / "built" / "facts" / "weights.ts"

# Canonical memory policy constants mirrored from src/models/memory.ts
UNASKED_BYTES = 500_000_000
PAGE_MEMORY = 300_000_000
DEVICE_MEMORY_CAP = 8
MOBILE_MAX_BUFFER_BYTES = 683 * 1024 * 1024
GIB = 2**30

DEVICES_SUFFIX_RE = re.compile(
    r"( · desktop only(?: \(needs \d+ GB of memory\))?)?( · Chrome and Firefox)?$"
)
DEVICES_SPLIT_RE = re.compile(
    r" · desktop only(?: \(needs \d+ GB of memory\))?| · Chrome and Firefox"
)


def _load_catalog() -> dict[str, Any]:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def _read_python_bytes_facts() -> dict[str, int]:
    text = BYTES_FACTS_PATH.read_text(encoding="utf-8")
    pairs = re.findall(r'"(int8|int6|ternary|binary)"\s*:\s*(\d+)', text)
    facts = {k: int(v) for k, v in pairs}
    assert set(facts) == {"int8", "int6", "ternary", "binary"}
    return facts


def _model_bytes(entry: dict[str, Any], facts: dict[str, int]) -> float | None:
    if entry.get("bytes"):
        opts = entry.get("options") or {}
        return float(entry["bytes"] * 3 if opts.get("dtype") == "float16" else entry["bytes"])
    if entry.get("loaded"):
        return float(entry["loaded"])
    said = entry.get("converted")
    if not said:
        return None
    asked = (entry.get("conversion") or {}).get("dtype")
    weights = entry.get("weights")
    if weights and (not asked or asked not in ("int8", "int6")):
        return float(said)
    six_of_eight = facts["int6"] / facts["int8"]
    ternary_of_eight = facts["ternary"] / facts["int8"]
    binary_of_eight = facts["binary"] / facts["int8"]
    int8_bytes = (
        said / ternary_of_eight
        if weights == "ternary"
        else said / binary_of_eight
        if weights == "binary"
        else float(said)
    )
    return int8_bytes * six_of_eight if asked == "int6" else int8_bytes


def _fits(entry: dict[str, Any], device_memory: int | None, facts: dict[str, int]) -> bool:
    size = _model_bytes(entry, facts)
    if not device_memory or not size:
        return True
    divisor = 1 if device_memory >= DEVICE_MEMORY_CAP else 2
    return size + PAGE_MEMORY <= device_memory * GIB / divisor


def _required_memory_gb(entry: dict[str, Any], facts: dict[str, int]) -> int:
    needs = entry.get("needs")
    if needs is not None:
        if needs >= 16:
            return 16
        if needs >= 8:
            return 8
        return 4
    size = _model_bytes(entry, facts)
    if size is None:
        return 4
    if size + PAGE_MEMORY > 8 * GIB:
        return 16
    if not _fits(entry, 4, facts):
        return 8
    return 4


def _exceeds_max_buffer(
    entry: dict[str, Any], max_buffer_size: int | None, facts: dict[str, int]
) -> bool:
    if max_buffer_size is None or max_buffer_size <= 0:
        return False
    size = _model_bytes(entry, facts)
    return size is not None and size > max_buffer_size


def _half_to_float(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def _kv_bytes_for_mode(
    n_layers: int, n_kv_heads: int, head_size: int, seq_len: int, mode: str
) -> int:
    elems = n_layers * 2 * seq_len * n_kv_heads * head_size
    if mode == "fp32":
        return elems * 4
    if mode == "fp16":
        return elems * 2
    if mode == "q8_0":
        blocks = math.ceil(elems / 32)
        return blocks * 34
    raise ValueError(f"Unsupported mode: {mode}")


def test_memory_ts_constants_match_python_ssot() -> None:
    src = MEMORY_TS_PATH.read_text(encoding="utf-8")
    assert "export const UNASKED_BYTES = 500e6;" in src
    assert "export const PAGE_MEMORY = 300e6;" in src
    assert "export const DEVICE_MEMORY_CAP = 8;" in src
    assert "export const MOBILE_MAX_BUFFER_BYTES = 683 * 1024 * 1024;" in src

    facts = _read_python_bytes_facts()
    assert facts["int8"] > facts["int6"] > facts["ternary"] > facts["binary"] > 0
    weights_text = WEIGHTS_FACTS_PATH.read_text(encoding="utf-8")
    m = re.search(r"PYTHON_WEIGHTS\s*=\s*(\d+)", weights_text)
    assert m is not None and int(m.group(1)) == 1152


def test_asks_before_threshold_contract() -> None:
    samples = [
        ({}, False),
        ({"download": 0}, False),
        ({"download": UNASKED_BYTES}, False),
        ({"download": UNASKED_BYTES + 1}, True),
        ({"download": 9_000_000_000}, True),
    ]
    for entry, expected in samples:
        assert (entry.get("download", 0) > UNASKED_BYTES) is expected


def test_catalog_order_default_and_unique_ids() -> None:
    cat = _load_catalog()
    facts = _read_python_bytes_facts()
    models: list[dict[str, Any]] = cat["models"]
    groups = list(cat["groups"].keys())

    assert models[0]["id"] == "tiny-lm"
    ids = [m["id"] for m in models]
    assert len(set(ids)) == len(ids), "duplicate model id in catalog/models.json"

    default_id = cat["defaultModel"]
    assert default_id == "hf-shisa-v2.1c-lfm2-350m"
    default_entry = next(m for m in models if m["id"] == default_id)
    assert default_entry.get("download", default_entry.get("bytes", 0)) <= UNASKED_BYTES

    sized = [m for m in models if _model_bytes(m, facts) is not None]
    assert len(sized) >= 2000
    for i in range(1, len(sized)):
        prev_m, curr_m = sized[i - 1], sized[i]
        prev_key = (
            groups.index(prev_m.get("group", "site")),
            0 if prev_m.get("japanese") else 1,
            _model_bytes(prev_m, facts) or 0.0,
        )
        curr_key = (
            groups.index(curr_m.get("group", "site")),
            0 if curr_m.get("japanese") else 1,
            _model_bytes(curr_m, facts) or 0.0,
        )
        assert prev_key <= curr_key, (
            f"{prev_m['id']} ({prev_key}) comes before {curr_m['id']} ({curr_key}), out of T128 order"
        )


def test_gguf_and_t302_license_contracts() -> None:
    cat = _load_catalog()
    facts = _read_python_bytes_facts()
    licenses: dict[str, str] = cat["licenses"]
    models: list[dict[str, Any]] = cat["models"]

    for entry in models:
        hf = entry.get("hf") or {}
        if not str(hf.get("weights") or "").endswith(".gguf"):
            continue
        original = entry.get("original")
        if _model_bytes(entry, facts) is not None:
            assert original, f"{entry['id']}: sized GGUF entry without original"
        if original:
            assert licenses.get(hf["repo"]) == licenses.get(original), (
                f"{entry['id']}: GGUF license mismatch vs {original}"
            )

    # T302 policy: two license names intentionally differing from model cards
    assert licenses["openai-community/gpt2"] == licenses["openai-community/gpt2-xl"]
    assert licenses["openai-community/gpt2"] == "Modified MIT License"
    assert (
        licenses["NousResearch/Hermes-3-Llama-3.2-3B"]
        == licenses["meta-llama/Llama-3.2-1B-Instruct"]
    )


def test_japanese_note_rules_for_spark_and_smollm3() -> None:
    cat = _load_catalog()
    by_id = {m["id"]: m for m in cat["models"]}

    for mid in (
        "hf-spark-x2.5-1.7b-thinking",
        "hf-spark-x2.5-1.7b",
        "hf-spark-x2.5-4b-thinking",
        "hf-spark-x2.5-4b",
    ):
        entry = by_id[mid]
        assert entry.get("japanese") is True
        assert re.match(
            r"^(thinks before it answers|answers at once) · 日本語 / English / 中文 · fetches ",
            entry["note"],
        ), mid

    for mid in ("hf-smollm3-3b-thinking", "hf-smollm3-3b"):
        entry = by_id[mid]
        assert entry.get("japanese") is True
        assert re.match(
            r"^(thinks before it answers|answers at once) · 日本語 / English · fetches ",
            entry["note"],
        ), mid


def test_wide_needs_devices_notes_and_memory_tiers() -> None:
    cat = _load_catalog()
    facts = _read_python_bytes_facts()
    models: list[dict[str, Any]] = cat["models"]
    by_id = {m["id"]: m for m in models}

    # T634.2: exact entries flagged wide by their forward pass
    assert [m["id"] for m in models if m.get("wide")] == [
        "hf-bonsai-27b-thinking",
        "hf-bonsai-27b",
    ]

    # T289 + T920.3.1: invariant-based check on `needs` (replaces 559-line hardcoded list)
    needs_entries = [m for m in models if "needs" in m]
    assert len(needs_entries) >= 550
    for entry in needs_entries:
        needs = entry["needs"]
        assert isinstance(needs, int) and not isinstance(needs, bool) and needs in (8, 12, 16), (
            f"{entry['id']}: unexpected needs={needs!r}"
        )
        assert f"desktop only (needs {needs} GB of memory)" in entry["note"], (
            f"{entry['id']}: note missing needs phrase"
        )
        if needs >= 16:
            assert _required_memory_gb(entry, facts) == 16

    # T511.4: note device suffixes match memory rules on every sized model, once each
    for entry in models:
        note = entry["note"]
        match = DEVICES_SUFFIX_RE.search(note)
        assert match is not None, f"{entry['id']}: note does not match DEVICES suffix regex"
        desktop, browsers = match.groups()
        size = _model_bytes(entry, facts)
        if size is not None:
            assert bool(desktop) is (not _fits(entry, 4, facts)), (
                f"{entry['id']}: desktop only mismatch"
            )
            assert bool(browsers) is (bool(entry.get("wide")) or size > 2**32), (
                f"{entry['id']}: Chrome and Firefox mismatch"
            )
        parts = DEVICES_SPLIT_RE.split(note)
        assert len(parts) == 1 + (1 if desktop else 0) + (1 if browsers else 0), (
            f"{entry['id']}: repeated device rule in note"
        )

        # T920.3.1: unified 4/8/16 GB tier invariant
        tier = _required_memory_gb(entry, facts)
        assert tier in (4, 8, 16)
        if size is not None:
            assert (tier == 4) is _fits(entry, 4, facts), (
                f"{entry['id']}: 4 GB tier must match fits(4)"
            )

    # Boundary spot checks (T511.4 / T289)
    def _said(mid: str) -> tuple[bool, bool]:
        m = DEVICES_SUFFIX_RE.search(by_id[mid]["note"])
        assert m is not None
        return (bool(m.group(1)), bool(m.group(2)))

    assert _said("hf-gpt2-xl") == (False, False)
    assert _said("hf-japanese-large-lm-1.7b") == (True, False)
    assert _said("stories42M") == (False, False)
    assert _said("hf-granite-4.2-3b") == (True, False)
    assert _said("hf-llm-jp-3-3.7b-instruct3") == (True, True)
    assert by_id["hf-ternary-bonsai-2-27b"]["note"].endswith(
        " · desktop only (needs 16 GB of memory) · Chrome and Firefox"
    )

    # Mobile WebGPU maxBufferSize sentinel checks
    assert _exceeds_max_buffer(by_id["tiny-lm"], MOBILE_MAX_BUFFER_BYTES, facts) is False
    assert (
        _exceeds_max_buffer(by_id["hf-ternary-bonsai-2-27b"], MOBILE_MAX_BUFFER_BYTES, facts)
        is True
    )


def test_conversion_longest_and_hf_context_cap() -> None:
    cat = _load_catalog()
    models: list[dict[str, Any]] = cat["models"]

    longest = sorted(
        f"{m['id']} {m['conversion']['longest']}"
        for m in models
        if (m.get("conversion") or {}).get("longest")
    )
    assert longest == [
        f"{mid} 262144"
        for mid in (
            "hf-bonsai-27b",
            "hf-bonsai-27b-thinking",
            "hf-qwen3.5-27b-iq2",
            "hf-qwen3.5-35b-a3b-iq2",
            "hf-qwen4-35b-a3b-iq2",
            "hf-ternary-bonsai-2-27b",
            "hf-ternary-bonsai-2-27b-thinking",
            "hf-underdog-saluki-27b",
            "hf-underdog-saluki-27b-thinking",
        )
    ]

    hf_over_4096 = [
        m["id"]
        for m in models
        if m.get("hf") and ((m.get("conversion") or {}).get("context") or 4096) > 4096
    ]
    assert hf_over_4096 == []


def test_ieee754_half_to_float_and_kv_bytes_math_contracts() -> None:
    assert _half_to_float(0x0000) == 0.0
    neg_zero = _half_to_float(0x8000)
    assert neg_zero == 0.0 and math.copysign(1.0, neg_zero) == -1.0
    assert _half_to_float(0x3C00) == 1.0
    assert math.isinf(_half_to_float(0x7C00)) and _half_to_float(0x7C00) > 0
    assert math.isinf(_half_to_float(0xFC00)) and _half_to_float(0xFC00) < 0
    assert math.isnan(_half_to_float(0x7E00))
    # Smallest positive subnormal: 2^-24
    assert _half_to_float(0x0001) == 2**-24

    fp32 = _kv_bytes_for_mode(2, 4, 64, 512, "fp32")
    fp16 = _kv_bytes_for_mode(2, 4, 64, 512, "fp16")
    q8 = _kv_bytes_for_mode(2, 4, 64, 512, "q8_0")
    assert fp32 == 2 * fp16
    assert q8 < fp16
    with pytest.raises(ValueError):
        _kv_bytes_for_mode(1, 1, 32, 32, "unknown")


def test_worker_load_and_init_messages_include_root() -> None:
    # Extracted from tests/worker/worker-memory-check.ts (T367.3.2):
    # each page/benchmark entry point sends `root` in its init/load postMessage.
    for rel in ("src/page/first.ts", "src/page/choose.ts", "src/benchmark/model.ts"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        found = re.findall(r'\{ type: "(?:init|load)",[^}]*', text)
        assert len(found) == 1 and re.search(r"\broot\b", found[0]) is not None, (
            f"{rel}: expected single init/load postMessage with root, got {found!r}"
        )
