"""tests/test_catalog_tokenizer_convert_audit.py (T3148.2.2):
Contract and integration audit suite covering:
  1. `UNCONVERTIBLE` single-source-of-truth enforcement across `src/`, `scripts/`, and `tests/`.
  2. Full 2,121 `catalog/models.json` + `catalog/generated/recipes.json` automated diff audit
     (`<think>`, BOS, license, family/layout validity, and split-catalog parity).
  3. Declarative pre-tokenizer registry (`PRETOKENIZER_REGISTRY`), `Tokenizer.cut()` KeyError
     and empty/surrogate guards, and UTF-8 surrogate / emoji / Jinja round-trip safety.
  4. Sharded Safetensors resume (`shard_ahead` / `total_ahead`) byte-continuity invariants and
     GGUF MLA / Pure-MoE / YaRN metadata invariants.
"""

from __future__ import annotations

import ast
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "tests" / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import format_check
from convert.conduct import Weights, conduct, several
from convert.config import check_config, yarn_attention, yarn_contexts
from convert.families import FAMILIES, normalize_model_type
from convert.families.deepseek_mla import (
    convert_deepseek_v3_layer_weights,
    convert_mla_weights,
    extract_deepseek_v3_config,
    extract_mla_config,
)
from convert.families.moe import moe_from_config, moe_gguf_config
from convert.gguf_mapping import gguf_model
from convert.gguf_validate import attn_factor_taken
from convert.template import rendered, validate_template_source
from engine.layout import LAYOUTS
from engine.pretokenize import (
    MIXED_STAGES,
    PATTERNS,
    PRETOKENIZER_REGISTRY,
    STAGED,
    STAGES,
    SUPPORTED_PRETOKENIZERS,
    pretokenize,
)
from engine.tokenizer import Tokenizer

from scripts.build_catalog_split import RECIPES_PATH, reconstruct_catalog, split_catalog
from scripts.verify_catalog import CATALOG_PATH, verify_catalog

CATALOG_ARCH_ALIASES: dict[str, str] = {
    "minicpm": "llama",
    "qwen4": "qwen4exp_text",
}


def _resolve_catalog_arch(arch: str) -> str | None:
    return normalize_model_type(CATALOG_ARCH_ALIASES.get(arch, arch))


def _make_tokenizer_bin(pieces: list[tuple[str | bytes, float]]) -> bytes:
    """Build a minimal valid llama2.c tokenizer.bin buffer for unit testing."""
    encoded = [
        (p.encode("utf-8") if isinstance(p, str) else p, float(score))
        for p, score in pieces
    ]
    max_len = max((len(b) for b, _ in encoded), default=0)
    out = bytearray(struct.pack("<I", max_len))
    for piece_bytes, score in encoded:
        out.extend(struct.pack("<fi", score, len(piece_bytes)))
        out.extend(piece_bytes)
    return bytes(out)


def _make_bpe_tokenizer(extra_pieces: list[tuple[str | bytes, float]] | None = None) -> Tokenizer:
    """Create a small byte-fallback BPE tokenizer covering ASCII + raw byte tokens."""
    pieces: list[tuple[str | bytes, float]] = [
        ("<unk>", -1e9),
        ("<s>", -1e9),
        ("</s>", -1e9),
    ]
    pieces.extend((f"<0x{b:02X}>", -1e9) for b in range(256))
    pieces.extend(
        (ch, -1.0)
        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 <>/-_.:!?"
    )
    pieces.extend([("the", -0.5), ("dog", -0.5), ("<think>", -1e9), ("</think>", -1e9)])
    if extra_pieces:
        pieces.extend(extra_pieces)
    blob = _make_tokenizer_bin(pieces)
    return Tokenizer(blob, len(pieces), kind="bpe")


@pytest.fixture(scope="module")
def catalog_data() -> dict[str, Any]:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def recipes_data() -> dict[str, Any]:
    return json.loads(RECIPES_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. UNCONVERTIBLE Single Source of Truth (SSOT) contract
# ---------------------------------------------------------------------------


def test_unconvertible_single_source_of_truth(
    catalog_data: dict[str, Any],
    recipes_data: dict[str, Any],
) -> None:
    """Enforce that `UNCONVERTIBLE` is defined ONLY in `tests/eval/format_check.py`."""
    definers: list[Path] = []
    for base in (ROOT / "src", ROOT / "scripts", ROOT / "tests"):
        if not base.exists():
            continue
        for py_file in sorted(base.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in tree.body:
                targets: list[ast.expr] = []
                if isinstance(node, ast.Assign):
                    targets = list(node.targets)
                elif isinstance(node, ast.AnnAssign):
                    targets = [node.target]
                definers.extend(
                    py_file.relative_to(ROOT)
                    for target in targets
                    if isinstance(target, ast.Name) and target.id == "UNCONVERTIBLE"
                )
    assert definers == [Path("tests/eval/format_check.py")], (
        f"UNCONVERTIBLE must be single-sourced in tests/eval/format_check.py, found: {definers}"
    )

    by_id = {m["id"]: m for m in catalog_data["models"]}
    recipes = recipes_data["recipes"]
    assert isinstance(format_check.UNCONVERTIBLE, dict) and format_check.UNCONVERTIBLE
    for mid, reason in format_check.UNCONVERTIBLE.items():
        assert mid in by_id, f"UNCONVERTIBLE entry {mid!r} missing from catalog/models.json"
        assert mid in recipes, f"UNCONVERTIBLE entry {mid!r} missing from catalog/generated/recipes.json"
        assert isinstance(reason, str) and reason.strip(), f"empty UNCONVERTIBLE reason for {mid!r}"
        assert mid not in format_check.LENIENT, f"{mid!r} must not be in both UNCONVERTIBLE and LENIENT"
        assert mid not in format_check.UNMEASURED, f"{mid!r} must not be in both UNCONVERTIBLE and UNMEASURED"


# ---------------------------------------------------------------------------
# 2. Full 2,121 catalog/models.json + recipes.json automated diff audit
# ---------------------------------------------------------------------------


def test_full_catalog_and_recipes_automated_diff_audit(
    catalog_data: dict[str, Any],
    recipes_data: dict[str, Any],
) -> None:
    """Audit all 2,121+ models across `catalog/models.json` and `catalog/generated/recipes.json`."""
    models = catalog_data["models"]
    assert len(models) >= 2121, f"expected >= 2121 models, got {len(models)}"

    by_id = {m["id"]: m for m in models}
    assert len(by_id) == len(models), "duplicate model IDs in catalog/models.json"

    # Exact 1-to-1 parity with catalog/generated/recipes.json and split_catalog()
    recipes = recipes_data["recipes"]
    assert set(recipes.keys()) == set(by_id.keys()), "model ID drift between models.json and recipes.json"
    assert recipes_data["version"] == catalog_data["version"]
    assert recipes_data["licenses"] == catalog_data["licenses"]

    index_obj, generated_recipes = split_catalog(catalog_data)
    assert generated_recipes == recipes_data, "catalog/generated/recipes.json is out of sync with split_catalog()"
    reconstructed = reconstruct_catalog(index_obj, recipes_data)
    assert len(reconstructed["models"]) == len(models)

    licenses = catalog_data["licenses"]
    think_models = 0
    for entry in models:
        mid = entry["id"]
        recipe = recipes[mid]

        # Family / architecture / layout validity
        arch = entry["architecture"]
        assert recipe["architecture"] == arch, f"{mid}: recipe architecture mismatch"
        norm = _resolve_catalog_arch(arch)
        assert norm is not None and norm in FAMILIES, f"{mid}: architecture {arch!r} missing from FAMILIES"
        assert FAMILIES[norm].arch in LAYOUTS, f"{mid}: layout {FAMILIES[norm].arch!r} missing from LAYOUTS"

        # BOS validity
        opts = entry.get("options") or {}
        if "bos" in opts:
            bos = opts["bos"]
            assert isinstance(bos, int) and not isinstance(bos, bool) and bos >= 0, (
                f"{mid}: invalid options.bos={bos!r}"
            )
            assert (recipe.get("options") or {}).get("bos") == bos, f"{mid}: recipe bos mismatch"

        # <think> consistency
        tpl = entry.get("template") or ""
        thinking = entry.get("thinking")
        if "<think>" in tpl or (isinstance(thinking, dict) and "<think>" in json.dumps(thinking)):
            think_models += 1
            assert isinstance(tpl, str) and tpl.strip(), f"{mid}: <think> model has empty template"
            assert recipe.get("template") == entry.get("template"), f"{mid}: recipe <think> template drift"

        # License coverage for all referenced repos
        for repo in (
            entry.get("source"),
            entry.get("original"),
            (entry.get("hf") or {}).get("repo"),
            ((entry.get("hf") or {}).get("vocabulary") or {}).get("repo"),
            ((entry.get("hf") or {}).get("mmproj") or {}).get("repo"),
        ):
            if isinstance(repo, str) and "/" in repo:
                assert repo in licenses, f"{mid}: missing license entry for repo {repo!r}"

    assert think_models >= 50, f"expected >= 50 <think>-enabled models, found {think_models}"

    # Every BOS_PIECES entry in format_check must exist and declare options.bos
    for mid, piece in format_check.BOS_PIECES.items():
        assert mid in by_id, f"stale BOS_PIECES id {mid!r}"
        assert isinstance(piece, str) and piece, f"empty BOS piece for {mid!r}"
        assert "bos" in (by_id[mid].get("options") or {}), f"BOS_PIECES entry {mid!r} missing options.bos"

    # Zero-error verify_catalog() compliance
    report = verify_catalog()
    assert report["totalModels"] >= 2121
    assert report.get("errors", []) == [], f"verify_catalog() reported errors: {report.get('errors')}"


# ---------------------------------------------------------------------------
# 3. Declarative pre-tokenizer registry, cut() KeyError guard, UTF-8/Jinja safety
# ---------------------------------------------------------------------------


def test_declarative_pretokenizer_registry_completeness_and_dispatch() -> None:
    """Verify `PRETOKENIZER_REGISTRY` is the SSOT for `SUPPORTED_PRETOKENIZERS` and all modes run cleanly."""
    expected_keys = (
        frozenset(("none", "whitespace", "bert"))
        | frozenset(PATTERNS)
        | frozenset(STAGED)
        | frozenset(STAGES)
        | frozenset(MIXED_STAGES)
    )
    assert frozenset(PRETOKENIZER_REGISTRY) == expected_keys
    assert SUPPORTED_PRETOKENIZERS == frozenset(PRETOKENIZER_REGISTRY)

    sample = "Hello, world! 12345 日本語 café\u0301 👨‍👩‍👧‍👦\n\t's"
    for name in sorted(PRETOKENIZER_REGISTRY):
        pieces = pretokenize(sample, name)
        assert isinstance(pieces, list) and all(isinstance(p, str) for p in pieces)
        assert pretokenize("", name) == []
        if name not in ("whitespace", "bert"):
            assert "".join(pieces) == sample, f"lossy split in pretokenizer {name!r}"

    # Unknown pattern falls back deterministically to gpt2
    assert pretokenize(sample, "__unknown_pretokenizer__") == pretokenize(sample, "gpt2")


def test_tokenizer_cut_keyerror_guard_and_utf8_emoji_jinja_roundtrip() -> None:
    """Verify `cut()` KeyError contract, empty/surrogate guards, emoji round-trip, and Jinja template safety."""
    tok = _make_bpe_tokenizer()

    # Known specials cut leftmost-longest and round-trip cleanly
    known = ("<think>", "</think>", "<s>", "</s>")
    ids = tok.encode("<s>the<think>dog</think></s>", specials=known)
    assert ids[0] == tok.index[b"<s>"]
    assert tok.index[b"<think>"] in ids
    assert tok.index[b"</think>"] in ids
    assert ids[-1] == tok.index[b"</s>"]

    # KeyError guard: unknown special present in text raises KeyError (used by generation.mark_of)
    with pytest.raises(KeyError):
        tok.encode("the<missing_special>dog", specials=("<missing_special>",))
    # Absent unknown special does not raise
    assert tok.encode("the dog", specials=("<missing_special>",)) == tok.encode("the dog")

    # Empty specials must not compile zero-width regex "()"
    pat_empty, pieces_empty = tok.cut(("",))
    assert pat_empty is None and pieces_empty == {}
    assert tok.encode("the dog", specials=("",)) == tok.encode("the dog")

    # Lone UTF-8 surrogates in text and specials are safely sanitized to U+FFFD without UnicodeEncodeError
    surrogate_text = "hi\ud800there\udfff"
    surrogate_ids = tok.encode(surrogate_text)
    decoded_surrogate = b"".join(tok.vocab[i] for i in surrogate_ids)
    assert b"<0xEF><0xBF><0xBD>" in decoded_surrogate
    pat_surr, pieces_surr = tok.cut(("\ud800",))
    assert pat_surr is not None
    assert "\ufffd" in pieces_surr

    # Cache eviction cap (<= 16 entries)
    for idx in range(25):
        tok.cut((f"<cap_{idx}>",))
    assert len(tok.cuts) <= 16

    # Multi-codepoint emoji (ZWJ family + flag + skin tone) UTF-8 byte-fallback round-trip
    emoji_text = "Hello 👨‍👩‍👧‍👦 🇯🇵 👍🏽!"
    emoji_ids = tok.encode(emoji_text)
    decoded_emoji = b"".join(
        tok.decode(1 if idx == 0 else emoji_ids[idx - 1], tid)
        for idx, tid in enumerate(emoji_ids)
    )
    assert decoded_emoji.decode("utf-8") == emoji_text

    # Jinja template round-trip with emoji & <think> tags + sandbox guard
    chat_tpl = (
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|><think>{% endif %}"
    )
    validate_template_source(chat_tpl)
    out = rendered(
        chat_tpl,
        {
            "messages": [{"role": "user", "content": emoji_text}],
            "add_generation_prompt": True,
        },
    )
    assert out == f"<|user|>{emoji_text}<|end|><|assistant|><think>"

    with pytest.raises(ValueError, match="forbidden attribute"):
        validate_template_source("{{ ''.__class__.__mro__ }}")


# ---------------------------------------------------------------------------
# 4. Sharded Safetensors resume (shard_ahead / total_ahead) & GGUF MLA/Pure-MoE/YaRN
# ---------------------------------------------------------------------------


def _build_two_shard_safetensors() -> tuple[dict[str, bytes], bytes]:
    """Build two valid safetensors shards and return (files_by_name, concatenated_payload)."""
    t0_bytes = np.arange(25, dtype=np.float32).tobytes()  # 100 bytes
    t1_bytes = np.arange(25, 50, dtype=np.float32).tobytes()  # 100 bytes
    h0 = json.dumps({"a": {"dtype": "F32", "shape": [25], "data_offsets": [0, len(t0_bytes)]}}).encode("utf-8")
    h1 = json.dumps({"b": {"dtype": "F32", "shape": [25], "data_offsets": [0, len(t1_bytes)]}}).encode("utf-8")
    shard0 = struct.pack("<Q", len(h0)) + h0 + t0_bytes
    shard1 = struct.pack("<Q", len(h1)) + h1 + t1_bytes
    return {"s0.safetensors": shard0, "s1.safetensors": shard1}, t0_bytes + t1_bytes


def _drive_generator(gen: Any, files: dict[str, bytes], prefetch_extra: dict[str, int]) -> Any:
    """Drive a `conduct.several` / `_open_weights` / `conduct` generator with mock head/stream I/O."""
    sent: Any = None
    while True:
        try:
            req = gen.send(sent)
        except StopIteration as stop:
            return stop.value
        kind = req[0]
        if kind == "range":
            _, _place, name, start, _stop = req
            blob = files[name]
            # Simulate range fetch returning header + exact prefetched tensor bytes
            header_len = int.from_bytes(blob[:8], "little")
            take = min(len(blob), 8 + header_len + prefetch_extra.get(name, 0))
            sent = (blob[start:take], len(blob))
        else:
            raise AssertionError(f"Unexpected generator request: {req!r}")


@pytest.mark.parametrize("resume_begin", [0, 12, 30, 65, 100, 120, 160, 200])
def test_sharded_safetensors_resume_shard_ahead_and_total_ahead(resume_begin: int) -> None:
    """Verify `several()` + `_open_weights()` + `conduct()` preserve exact bytes across all resume boundaries."""
    files, full_payload = _build_two_shard_safetensors()
    prefetch_extra = {"s0.safetensors": 30, "s1.safetensors": 40}

    # 1. Verify `several()` builds exact shard_ahead / total_ahead metadata
    weights = _drive_generator(several(["s0.safetensors", "s1.safetensors"]), files, prefetch_extra)
    assert isinstance(weights, Weights)
    assert len(weights.ahead) == 30
    assert len(weights.stream_aheads) == 2
    assert len(weights.stream_aheads[0]) == 0
    assert len(weights.stream_aheads[1]) == 40
    assert weights.before == 70  # total_ahead = 30 + 40
    assert weights.total == len(full_payload) == 200

    # 2. Verify `_open_weights()` resume trimming produces exact suffix `full_payload[resume_begin:]`
    class _DummyConversion:
        def __init__(self) -> None:
            self.fed = bytearray()

        def feed(self, part: bytes | bytearray | memoryview) -> float:
            self.fed.extend(part)
            return len(self.fed) / len(full_payload)

        def finish(self) -> None:
            pass

    dummy = _DummyConversion()
    resumed_weights = Weights(
        weights.header,
        weights.base,
        weights.streams,
        weights.before,
        weights.total,
        dummy,
        weights.ahead,
        weights.stream_aheads,
    )

    def _run_open(resume_val: int) -> tuple[bytes, int, int]:
        from convert import conduct as conduct_mod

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
                    return resumed_weights

            conduct_mod.SOURCES = (_FakeSource(),)  # type: ignore[assignment]
            gen = conduct({"weights": "model.safetensors"}, resume={"begin": resume_val})
            streamed_before = 0
            streamed_total = 0
            req = next(gen)
            while True:
                if req[0] == "stream":
                    _, _place, name, begin, end, before, total, feed_fn = req
                    streamed_before = before + (end - begin)
                    streamed_total = total
                    chunk = files[name][begin:end]
                    feed_fn(chunk)
                    req = gen.send(None)
                elif req[0] == "done":
                    break
                else:
                    raise AssertionError(f"Unexpected request {req!r}")
            return bytes(dummy.fed), streamed_before, streamed_total
        finally:
            conduct_mod.SOURCES = orig_sources

    fed_bytes, final_before, final_total = _run_open(resume_begin)
    assert fed_bytes == full_payload[resume_begin:], (
        f"resume_begin={resume_begin}: fed {len(fed_bytes)} bytes != expected {len(full_payload) - resume_begin}"
    )
    if resume_begin < len(full_payload):
        assert final_before == final_total == len(full_payload)


def test_gguf_mla_pure_moe_and_yarn_metadata_invariants() -> None:
    """Verify GGUF metadata invariants for DeepSeek MLA, Pure-MoE (Qwen3-MoE/Mixtral), and YaRN."""
    # --- A. DeepSeek MLA & V3 config + weight conversion + MTP skip ---
    mla_cfg = extract_mla_config({
        "hidden_size": 32,
        "num_attention_heads": 4,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 4,
        "v_head_dim": 4,
        "q_lora_rank": 12,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096,
    })
    assert mla_cfg["kv_lora_rank"] == 16 and mla_cfg["q_lora_rank"] == 12

    v3_cfg = extract_deepseek_v3_config({
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 4,
        "v_head_dim": 4,
        "q_lora_rank": 12,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "n_group": 2,
        "topk_group": 1,
        "scoring_func": "sigmoid",
        "num_nextn_predict_layers": 1,
    })
    assert v3_cfg["n_routed_experts"] == 4 and v3_cfg["scoring_func"] == "sigmoid"
    # Trailing MTP layer (layer_idx >= n_layers) returns None safely
    assert convert_deepseek_v3_layer_weights({}, v3_cfg, layer_idx=2) is None

    rng = np.random.default_rng(0)
    mla_tensors = {
        "blk.0.attn_kv_a_mqa.weight": rng.standard_normal((16 + 4, 32)).astype(np.float32),
        "blk.0.attn_kv_a_norm.weight": np.ones((16,), dtype=np.float32),
        "blk.0.attn_kv_b.weight": rng.standard_normal((4 * (4 + 4), 16)).astype(np.float32),
        "blk.0.attn_output.weight": rng.standard_normal((32, 4 * 4)).astype(np.float32),
        "blk.0.attn_q_a.weight": rng.standard_normal((12, 32)).astype(np.float32),
        "blk.0.attn_q_a_norm.weight": np.ones((12,), dtype=np.float32),
        "blk.0.attn_q_b.weight": rng.standard_normal((4 * 8, 12)).astype(np.float32),
    }
    converted_mla = convert_mla_weights(mla_tensors, mla_cfg, layer_idx=0)
    assert converted_mla["w_uk"].shape == (4, 4, 16)
    assert converted_mla["w_uv"].shape == (4, 4, 16)
    assert converted_mla["w_dq"].shape == (12, 32)
    assert converted_mla["w_uq"].shape == (32, 12)

    with pytest.raises(ValueError, match="positive"):
        extract_mla_config({"hidden_size": 32, "num_attention_heads": 4, "kv_lora_rank": 0})

    # --- B. Pure-MoE GGUF mapping (shared == 0, fused 3D experts) ---
    moe_meta: dict[str, Any] = {
        "general.architecture": "qwen3moe",
        "qwen3moe.block_count": 1,
        "qwen3moe.embedding_length": 64,
        "qwen3moe.attention.head_count": 4,
        "qwen3moe.attention.head_count_kv": 2,
        "qwen3moe.attention.key_length": 16,
        "qwen3moe.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen3moe.context_length": 2048,
        "qwen3moe.rope.freq_base": 1_000_000.0,
        "qwen3moe.expert_count": 8,
        "qwen3moe.expert_used_count": 2,
        "qwen3moe.expert_feed_forward_length": 128,
        "qwen3moe.expert_weights_norm": True,
    }
    moe_tensors: dict[str, dict[str, Any]] = {
        "token_embd.weight": {"type": 0, "shape": [256, 64], "offset": 0},
        "blk.0.ffn_gate_inp.weight": {"type": 0, "shape": [8, 64], "offset": 65536},
        "blk.0.ffn_gate_exps.weight": {"type": 0, "shape": [8, 128, 64], "offset": 67584},
        "blk.0.ffn_up_exps.weight": {"type": 0, "shape": [8, 128, 64], "offset": 329728},
        "blk.0.ffn_down_exps.weight": {"type": 0, "shape": [8, 64, 128], "offset": 591872},
    }
    header, cfg = gguf_model(moe_meta, moe_tensors, base=0)
    form_moe = moe_from_config(cfg)
    assert form_moe["experts"] == 8
    assert form_moe["top_k"] == 2
    assert form_moe["shared"] == 0
    assert form_moe["shared_dim"] == 0
    assert form_moe["expert_dim"] == 128
    assert "model.layers.0.mlp.experts.gate_proj.weight" in header
    assert "model.layers.0.mlp.shared_expert.gate_proj.weight" not in header

    with pytest.raises(ValueError, match="num_experts_per_tok"):
        moe_from_config({"num_experts": 4, "num_experts_per_tok": 5, "moe_intermediate_size": 64})
    assert moe_gguf_config(lambda k, d=None: moe_meta.get(f"qwen3moe.{k}", d), moe_tensors)["num_experts"] == 8

    # --- C. YaRN RoPE scaling invariants (yarn_contexts, yarn_attention, attn_factor_taken, check_config) ---
    base_yarn_cfg: dict[str, Any] = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 256,
        "max_position_embeddings": 131072,
        "rope_theta": 1_000_000.0,
        "rms_norm_eps": 1e-6,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 32768,
            "attn_factor": 0.878,
        },
    }
    ctx_cfg = yarn_contexts(base_yarn_cfg)
    assert ctx_cfg["rope_scaling"]["original_max_position_embeddings"] == 32768
    attn_cfg = yarn_attention(ctx_cfg)
    expected_mag = 0.878 * (0.1 * math.log(4.0) + 1.0)
    assert "attn_factor" not in attn_cfg["rope_scaling"]
    assert math.isclose(attn_cfg["rope_scaling"]["attention_factor"], expected_mag, rel_tol=1e-6)
    check_config(attn_cfg)

    # DeepSeek-V2 yarn_log_multiplier (= 0.1 * mscale_all_dim) reconciliation in attn_factor_taken()
    gguf_yarn = {
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 40.0,
            "original_max_position_embeddings": 4096,
            "yarn_log_multiplier": 0.0707,
        }
    }
    orig_yarn = {
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 40.0,
            "original_max_position_embeddings": 4096,
            "mscale_all_dim": 0.707,
            "mscale": 0.707,
            "beta_fast": 32,
            "beta_slow": 1,
        }
    }
    reconciled = attn_factor_taken(gguf_yarn, orig_yarn)
    assert "yarn_log_multiplier" not in reconciled["rope_scaling"]
    assert reconciled["rope_scaling"]["mscale_all_dim"] == 0.707
    assert reconciled["rope_scaling"]["beta_fast"] == 32

    # Unsupported YaRN key must be refused by check_config()
    bad_yarn = {
        **attn_cfg,
        "rope_scaling": {**attn_cfg["rope_scaling"], "unknown_yarn_param": 123},
    }
    with pytest.raises(ValueError, match="unknown_yarn_param"):
        check_config(bad_yarn)
