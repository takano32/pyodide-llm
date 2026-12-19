"""T3148.2.3: Cross-cutting inference parity and regression audit.

Verifies:
1. All 178 families in `_FAMILY_CATEGORY_MAP` map cleanly to valid converter
   `Family` objects and `engine.layouts.LAYOUTS` entries with zero orphans.
2. `classic_ops.py` / `tests/smoke/kernels.ts` unification and finite-domain
   numerical sanity across `relu2`, `xielu`, `quick_gelu`, `alibi_slopes`, and `alibi_bias`.
3. NoPE (Llama 4 iRoPE), SSM/recurrent (`mamba2`, `lightning_attn`, `rwkv7`), and
   4K/8K long-context RoPE/ALiBi numerical drift bounds.
4. WebKit `GPUDevice` release/cleanup invariants and Wasm64 memory / OPFS guardrails.
5. Cross-cutting generation controls (JSON Schema, tool calling, DRY, XTC), RAG,
   multimodal projectors (`mmproj`), translation (`Affine`), and KV snapshot round-trip.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/python"))

from convert import families
from engine import (
    classic_ops,
    ergo_ops,
    grammar_schema,
    kv_snapshot,
    layers,
    lightning_attn,
    mamba2,
    mmproj,
    ops,
    rag,
    rwkv7,
    sampler_processors,
    support_report,
    tool_calling,
    translation,
)
from engine.layouts import LAYOUTS
from gpu import placement_plan
from ui import opfs_plan

# ---------------------------------------------------------------------------
# 1. All 178 families in _FAMILY_CATEGORY_MAP -> valid forward/config specs
# ---------------------------------------------------------------------------


def test_all_178_families_map_to_valid_specs_with_no_orphans() -> None:
    fmap = support_report._FAMILY_CATEGORY_MAP
    assert len(fmap) == 178, f"Expected 178 families in _FAMILY_CATEGORY_MAP, got {len(fmap)}"

    resolved_arches: set[str] = set()
    for family_key, category in fmap.items():
        assert category in support_report.FAMILY_CATEGORIES, (
            f"Family {family_key!r} has invalid category {category!r}"
        )
        fam = families.family_of({"model_type": family_key})
        assert fam is not None, f"family_of failed to resolve {family_key!r}"
        assert isinstance(fam.title, str) and fam.title.strip(), (
            f"Family {family_key!r} resolved to empty title"
        )
        assert isinstance(fam.arch, str) and fam.arch in LAYOUTS, (
            f"Family {family_key!r} arch {fam.arch!r} missing from engine.layouts.LAYOUTS"
        )
        assert callable(fam.sources), f"Family {family_key!r} sources is not callable"
        assert callable(fam.check), f"Family {family_key!r} check is not callable"
        assert callable(fam.found), f"Family {family_key!r} found is not callable"
        assert callable(fam.options), f"Family {family_key!r} options is not callable"
        resolved_arches.add(fam.arch)

        desc = support_report.describe_model_family(family_key)
        assert desc["category"] == category
        assert isinstance(desc["capability_badges"], list) and len(desc["capability_badges"]) >= 1

    # No orphaned converter families missing from _FAMILY_CATEGORY_MAP
    unmapped_converter = [
        mt for mt in families.FAMILIES if support_report.classify_model_family(mt) == "unknown"
    ]
    assert unmapped_converter == [], f"Unmapped convert.families.FAMILIES keys: {unmapped_converter}"

    # No orphaned engine layouts unreferenced by _FAMILY_CATEGORY_MAP
    orphan_layouts = sorted(set(LAYOUTS) - resolved_arches)
    assert orphan_layouts == [], f"Orphaned engine.layouts.LAYOUTS entries: {orphan_layouts}"


# ---------------------------------------------------------------------------
# 2. classic_ops.py / smoke/kernels.ts unification & finite-domain parity
# ---------------------------------------------------------------------------


def test_classic_ops_exports_and_smoke_kernels_unification() -> None:
    for fn_name in ("alibi_slopes", "alibi_bias", "relu2", "xielu", "quick_gelu"):
        classic_fn = getattr(classic_ops, fn_name)
        assert getattr(layers, fn_name) is classic_fn, f"layers.{fn_name} != classic_ops.{fn_name}"
        if hasattr(ops, fn_name):
            assert getattr(ops, fn_name) is classic_fn, f"ops.{fn_name} != classic_ops.{fn_name}"

    # Verify ergo_ops.relu2 matches classic_ops.relu2 bit-for-bit on finite domain
    sample = np.array([-10.0, -0.5, -0.0, 0.0, 0.25, 1.5, 128.0, 1e6], dtype=np.float32)
    np.testing.assert_array_equal(
        classic_ops.relu2(sample).view(np.uint32),
        ergo_ops.relu2(sample).view(np.uint32),
    )

    # Verify tests/smoke/kernels.ts uses engine.layers.relu2 and guards finite inputs
    smoke_kernels_src = (ROOT / "tests/smoke/kernels.ts").read_text(encoding="utf-8")
    assert "from engine.layers import relu2 as numpy_relu2" in smoke_kernels_src
    assert "np.isfinite(inputs)" in smoke_kernels_src
    assert "numpy_relu2(inputs[squared_finite])" in smoke_kernels_src


def test_classic_ops_activations_finite_domain_sanity_and_guards() -> None:
    x = np.array([-20.0, -3.5, -1e-6, -0.0, 0.0, 1e-6, 0.5, 2.25, 12.0, 1e4], dtype=np.float32)

    # relu2
    r2 = classic_ops.relu2(x)
    assert r2.dtype == np.float32
    assert np.all(np.isfinite(r2))
    expected_r2 = np.maximum(x, np.float32(0.0)) ** 2
    np.testing.assert_allclose(r2, expected_r2, rtol=0.0, atol=0.0)
    assert np.all(r2[x <= 0.0] == 0.0)

    # quick_gelu: x * sigmoid(1.702 * x)
    qg = classic_ops.quick_gelu(x)
    assert qg.dtype == np.float32
    assert np.all(np.isfinite(qg))
    x64 = x.astype(np.float64)
    expected_qg = (x64 / (1.0 + np.exp(np.clip(-1.702 * x64, -80.0, 80.0)))).astype(np.float32)
    np.testing.assert_allclose(qg, expected_qg, rtol=1e-6, atol=1e-7)

    # xielu
    xi = classic_ops.xielu(x)
    assert xi.dtype == np.float32
    assert np.all(np.isfinite(xi))
    ap = float(np.logaddexp(0.0, classic_ops.DEFAULT_XIELU_ALPHA_P))
    an = float(np.logaddexp(0.0, classic_ops.DEFAULT_XIELU_ALPHA_N))
    b = classic_ops.DEFAULT_XIELU_BETA
    e = classic_ops.DEFAULT_XIELU_EPS
    pos_ref = ap * x64 * x64 + b * x64
    neg_ref = an * (np.exp(np.clip(np.minimum(x64, e), -80.0, 80.0)) - 1.0 - x64) + b * x64
    expected_xi = np.where(x64 > 0.0, pos_ref, neg_ref).astype(np.float32)
    np.testing.assert_allclose(xi, expected_xi, rtol=1e-6, atol=1e-6)

    # Non-finite and overflow guards
    for fn in (classic_ops.relu2, classic_ops.quick_gelu, classic_ops.xielu):
        with pytest.raises(ValueError, match="non-finite"):
            fn(np.array([0.0, np.nan], dtype=np.float32))
        with pytest.raises(ValueError, match="non-finite"):
            fn(np.array([0.0, np.inf], dtype=np.float32))
        with pytest.raises(TypeError, match="numeric dtype"):
            fn(np.array([True, False]))

    with pytest.raises(ValueError, match="overflowed float32"):
        classic_ops.relu2(np.array([1e20], dtype=np.float32))


# ---------------------------------------------------------------------------
# 3. NoPE / SSM / 4K & 8K long-context drift parity
# ---------------------------------------------------------------------------


def test_nope_irope_and_4k_8k_long_context_drift_bounds() -> None:
    # Llama 4 iRoPE: NoPE layers bypass rotation bit-for-bit
    rng = np.random.default_rng(3148)
    vec = rng.standard_normal((4, 16)).astype(np.float32)
    cos = np.cos(np.linspace(0.0, 3.0, 8, dtype=np.float32))
    sin = np.sin(np.linspace(0.0, 3.0, 8, dtype=np.float32))

    nope_out = layers.apply_irope(vec, cos, sin, is_nope=True)
    np.testing.assert_array_equal(nope_out.view(np.uint32), vec.view(np.uint32))
    rope_out = layers.apply_irope(vec, cos, sin, is_nope=False)
    assert not np.array_equal(rope_out, vec)
    np.testing.assert_allclose(
        np.linalg.norm(rope_out, axis=-1),
        np.linalg.norm(vec, axis=-1),
        rtol=1e-5,
        atol=1e-5,
    )

    # NoPE long-context query temperature scaling across 0, 4K, 8K, 16K
    positions = (0, 4095, 4096, 8191, 8192, 16384)
    scales = [layers.nope_temperature_scale(p, floor_scale=8192.0, attn_scale=0.1) for p in positions]
    assert all(math.isfinite(s) and s >= 1.0 for s in scales)
    assert scales == sorted(scales), f"Expected monotonic temperature scales, got {scales}"
    assert scales[0] == pytest.approx(1.0)
    assert scales[4] == pytest.approx(1.0 + 0.1 * math.log(2.0), rel=1e-6)

    # 4K / 8K RoPE unit-circle drift check across scaling modes
    scalings: tuple[dict[str, Any] | None, ...] = (
        None,
        {"rope_type": "linear", "factor": 2.0},
        {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
        {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        },
    )
    for scaling in scalings:
        freqs = layers.rope_frequencies(64, 500000.0, scaling).astype(np.float64)
        assert np.all(np.isfinite(freqs)) and np.all(freqs > 0.0)
        for pos in (4096, 8192):
            angles = float(pos) * freqs
            c = np.cos(angles).astype(np.float32)
            s = np.sin(angles).astype(np.float32)
            norm_sq = c * c + s * s
            assert np.all(np.isfinite(norm_sq))
            assert float(np.max(np.abs(norm_sq - 1.0))) < 1e-5

    # ALiBi long-context causal bias at 4K / 8K offsets
    for offset in (4096, 8192):
        bias = classic_ops.alibi_bias(8, 32, causal=True, offset=offset)
        assert bias.shape == (8, 32, 32)
        assert not np.any(np.isnan(bias))
        assert np.all(np.isfinite(bias))
        assert np.all(bias <= 0.0)


def test_ssm_and_recurrent_step_prefill_parity() -> None:
    rng = np.random.default_rng(31482)

    # 1. Mamba2 prefill vs step parity + snapshot/restore round-trip
    cfg = mamba2.Mamba2Config(
        d_model=16,
        n_heads=2,
        head_dim=4,
        state_size=4,
        n_groups=1,
        conv_kernel=3,
        n_layers=1,
    )
    d_inner = cfg.d_inner
    conv_dim = cfg.conv_dim
    in_proj_dim = d_inner + conv_dim + cfg.n_heads
    weights = {
        "in_proj": (rng.standard_normal((in_proj_dim, cfg.d_model)) * 0.1).astype(np.float32),
        "conv1d_weight": (rng.standard_normal((conv_dim, cfg.conv_kernel)) * 0.1).astype(np.float32),
        "conv1d_bias": (rng.standard_normal((conv_dim,)) * 0.05).astype(np.float32),
        "dt_bias": np.zeros((cfg.n_heads,), dtype=np.float32),
        "A_log": np.full((cfg.n_heads,), -1.0, dtype=np.float32),
        "D": np.ones((cfg.n_heads,), dtype=np.float32),
        "norm_weight": np.ones((d_inner,), dtype=np.float32),
        "out_proj": (rng.standard_normal((cfg.d_model, d_inner)) * 0.1).astype(np.float32),
    }
    x_seq = (rng.standard_normal((6, cfg.d_model)) * 0.2).astype(np.float32)

    st_step = mamba2.Mamba2State(cfg)
    y_steps = np.stack(
        [mamba2.mamba2_step(x_seq[t], weights, cfg, st_step, layer_idx=0) for t in range(x_seq.shape[0])],
        axis=0,
    )
    st_prefill = mamba2.Mamba2State(cfg)
    y_prefill = mamba2.mamba2_prefill(x_seq, weights, cfg, st_prefill, layer_idx=0)
    assert np.all(np.isfinite(y_steps)) and np.all(np.isfinite(y_prefill))
    np.testing.assert_allclose(y_steps, y_prefill, rtol=1e-4, atol=1e-4)

    snap = st_step.snapshot()
    st_step.reset()
    st_step.restore(snap)
    y_after = mamba2.mamba2_step(x_seq[0], weights, cfg, st_step, layer_idx=0)
    y_ref_after = mamba2.mamba2_step(x_seq[0], weights, cfg, st_prefill, layer_idx=0)
    np.testing.assert_allclose(y_after, y_ref_after, rtol=1e-4, atol=1e-4)

    # 2. Lightning Attention prefill vs step parity
    n_heads, head_dim, seq_len = 4, 8, 10
    slopes = lightning_attn.compute_lightning_decay_slopes(n_heads)
    q = (rng.standard_normal((seq_len, n_heads, head_dim)) * 0.2).astype(np.float32)
    k = (rng.standard_normal((seq_len, n_heads, head_dim)) * 0.2).astype(np.float32)
    v = (rng.standard_normal((seq_len, n_heads, head_dim)) * 0.2).astype(np.float32)

    la_state = None
    la_steps = []
    for t in range(seq_len):
        yt, la_state = lightning_attn.lightning_attn_step(q[t], k[t], v[t], la_state, slopes)
        la_steps.append(yt)
    la_steps_arr = np.stack(la_steps, axis=0)
    la_prefill_arr, _ = lightning_attn.lightning_attn_prefill(q, k, v, slopes, chunk_size=4)
    assert np.all(np.isfinite(la_steps_arr)) and np.all(np.isfinite(la_prefill_arr))
    np.testing.assert_allclose(la_steps_arr, la_prefill_arr, rtol=1e-4, atol=1e-4)

    # 3. RWKV7 state allocation & reset/snapshot contract
    rcfg = rwkv7.Rwkv7Config(
        dim=8, n_layers=1, n_heads=2, head_dim=4, vocab_size=12, ffn_dim=16, decay_lora=4, a_lora=4, g_lora=4
    )
    assert rcfg.n_heads * rcfg.head_dim == rcfg.dim
    rstate = rwkv7.Rwkv7State(rcfg.n_layers, rcfg.dim, rcfg.n_heads, rcfg.head_dim)
    assert rstate.memory_bytes > 0
    assert rstate.kv_cache_bytes == 0
    rsnap = rstate.snapshot()
    rstate.reset()
    rstate.restore(rsnap)


# ---------------------------------------------------------------------------
# 4. WebKit GPUDevice release/cleanup & Wasm64 memory / OPFS guardrails
# ---------------------------------------------------------------------------


def test_webkit_gpudevice_cleanup_and_wasm64_opfs_invariants() -> None:
    device_ts = (ROOT / "src/runtime/gpu/device.ts").read_text(encoding="utf-8")
    pipeline_cache_ts = (ROOT / "src/runtime/gpu/pipeline-cache.ts").read_text(encoding="utf-8")
    memory_ts = (
        (ROOT / "src/runtime/forward/memory.ts").read_text(encoding="utf-8")
        + "\n"
        + (ROOT / "src/runtime/forward/memory-policy.ts").read_text(encoding="utf-8")
    )
    opfs_ts = (
        (ROOT / "src/runtime/kept/opfs.ts").read_text(encoding="utf-8")
        + "\n"
        + (ROOT / "src/runtime/kept/opfs-plan.ts").read_text(encoding="utf-8")
    )

    # GPUDevice cleanup & intentional destroy guard
    for token in (
        "detachUncapturedError?.()",
        "bindGroupCacheFor(model.device).clear()",
        "stagingPoolFor(model.device).destroyAll()",
        "model.device.destroy()",
        'info.reason !== "destroyed"',
        'postMessage({ type: "ended" }',
        "self.close()",
    ):
        assert token in device_ts, f"Missing GPUDevice cleanup invariant in device.ts: {token}"

    # WebKit-specific WebGPU teardown crash guard
    for token in (
        "function isWebKitEngine()",
        "if (!onError && isWebKitEngine()) return () => {};",
        "isWebKitEngine() ? await create() : await withGpuErrorScope",
    ):
        assert token in pipeline_cache_ts, f"Missing WebKit guard in pipeline-cache.ts: {token}"

    # Wasm64 memory pressure & OPFS fault-tolerance exports
    for token in (
        "export const WASM64_HEAP_LIMIT",
        "export const WASM64_RAM_WARN_RATIO",
        "export const WASM64_RAM_CRITICAL_RATIO",
        "export const WASM64_MIN_OS_RESERVE",
        "export function checkWasm64MemoryPressure",
    ):
        assert token in memory_ts, f"Missing Wasm64 guardrail in memory.ts: {token}"

    for token in (
        "export function isQuotaExceededError",
        "export function isSyncAccessLockContentionError",
        "export async function rollbackOnQuotaExceeded",
    ):
        assert token in opfs_ts, f"Missing OPFS resilience helper in opfs.ts: {token}"

    # Python-side Wasm64 page ceiling & OPFS storage/eviction/retry guardrails
    gib = 1024**3
    p32 = placement_plan.wasm_pages_for_bytes(5 * gib, memory64=False)
    p64 = placement_plan.wasm_pages_for_bytes(5 * gib, memory64=True)
    p64_over = placement_plan.wasm_pages_for_bytes(17 * gib, memory64=True)
    assert p32["fits"] is False
    assert p64["fits"] is True and p64["memory64"] is True
    assert p64_over["fits"] is False

    eviction = opfs_plan.plan_opfs_eviction(
        [
            {"id": "old-model", "bytes": 2 * gib, "last_used_ms": 1000},
            {"id": "pinned-model", "bytes": 2 * gib, "last_used_ms": 500},
        ],
        required_bytes=1 * gib,
        quota_bytes=5 * gib,
        reserve_ratio=0.1,
        pinned_ids=("pinned-model",),
    )
    assert eviction["fits"] is True
    assert eviction["evict_ids"] == ["old-model"]
    assert "pinned-model" not in eviction["evict_ids"]

    for non_retryable in opfs_plan.NON_RETRYABLE_FAILURES:
        res = opfs_plan.plan_worker_rpc_retry(1, error_kind=non_retryable)
        assert res["retry"] is False
    retry_transient = opfs_plan.plan_worker_rpc_retry(1, error_kind="NetworkError")
    assert retry_transient["retry"] is True and retry_transient["delay_ms"] > 0


# ---------------------------------------------------------------------------
# 5. Generation controls / RAG / Multimodal / Translation / KV Snapshot
# ---------------------------------------------------------------------------


def test_generation_controls_rag_multimodal_translation_kv_snapshot_parity() -> None:
    # 5a. JSON Schema validation
    schema = grammar_schema.validate_schema(
        {
            "type": "object",
            "properties": {
                "city": {"type": "string", "minLength": 1},
                "temp_c": {"type": "number"},
            },
            "required": ["city", "temp_c"],
            "additionalProperties": False,
        }
    )
    ok, errs = grammar_schema.validate_json_value({"city": "Tokyo", "temp_c": 18.5}, schema)
    assert ok and errs == []
    bad_ok, bad_errs = grammar_schema.validate_json_value({"city": "Tokyo"}, schema)
    assert not bad_ok and len(bad_errs) >= 1

    # 5b. Tool calling prompt & registry
    registry = tool_calling.default_tool_registry()
    defs = registry.list_tools()
    assert len(defs) >= 1
    prompt_str = tool_calling.format_tools_prompt(defs, family="qwen")
    assert isinstance(prompt_str, str) and len(prompt_str) > 0

    # 5c. DRY & XTC sampler processors
    dry_pen = sampler_processors.dry_penalties(
        [10, 20, 30, 10, 20],
        breaking=frozenset(),
        multiplier=0.8,
        base=1.75,
        allowed=2,
    )
    assert 30 in dry_pen and dry_pen[30] > 0.0

    probs = np.array([0.55, 0.35, 0.10], dtype=np.float32)
    xtc_cands, xtc_probs = sampler_processors.apply_xtc(
        np.array([1, 2, 3], dtype=np.int32),
        probs.copy(),
        xtc_probability=1.0,
        xtc_threshold=0.2,
        rng=np.random.default_rng(0),
    )
    assert len(xtc_cands) == len(xtc_probs) >= 1
    assert np.all(np.isfinite(xtc_probs))
    assert float(xtc_probs.sum()) == pytest.approx(1.0, abs=1e-5)

    # 5d. RAG chunking, indexing, search & prompt assembly
    chunks = rag.chunk_text(
        "WebGPU runs compute shaders in the browser. OPFS stores model checkpoints locally.",
        chunk_size=48,
        overlap=8,
        doc_id="doc1",
        filename="notes.txt",
    )
    assert len(chunks) >= 1
    index = rag.VectorIndex(dim=64)
    index.add_document(
        "WebGPU runs compute shaders in the browser. OPFS stores model checkpoints locally.",
        doc_id="doc1",
        filename="notes.txt",
        chunk_size=48,
        overlap=8,
    )
    hits = index.search("WebGPU compute shaders", top_k=2)
    assert len(hits) >= 1
    rag_prompt = rag.build_rag_prompt("How does WebGPU work?", hits)
    assert "WebGPU" in rag_prompt.prompt

    # 5e. Multimodal projector registry & GGUF types
    assert len(mmproj.SUPPORTED_PROJECTORS) >= 1
    assert set(mmproj.SUPPORTED_PROJECTORS) == set(mmproj.PROJECTOR_REGISTRY)
    assert mmproj.GGUF_Q4_K in mmproj.SUPPORTED_GGUF_TYPES
    assert mmproj.GGUF_Q8_0 in mmproj.SUPPORTED_GGUF_TYPES

    # 5f. Translation Affine numerical sanity
    w_rows = np.array([[10, -20, 30, -40], [5, 15, -25, 35]], dtype=np.int8)
    weight = SimpleNamespace(values=w_rows, quant_mult=np.float32(64.0))
    bias = np.array([0.25, -0.5], dtype=np.float32)
    affine = translation.Affine(weight, np.float32(4.0), bias)
    tx_out = affine(np.array([[1.0, -2.0, 0.5, 0.25]], dtype=np.float32))
    assert tx_out.shape == (1, 2) and tx_out.dtype == np.float32
    assert np.all(np.isfinite(tx_out))

    # 5g. KV snapshot prefix hash & fp16/q8_0 serialize-deserialize round-trip
    tokens = [1, 42, 99, 108]
    h1 = kv_snapshot.compute_prefix_hash(tokens)
    h2 = kv_snapshot.compute_prefix_hash(tokens)
    assert h1 == h2 and len(h1) == 64

    rng = np.random.default_rng(77)
    k_cache = [rng.standard_normal((2, 4, 32)).astype(np.float32)]
    v_cache = [rng.standard_normal((2, 4, 32)).astype(np.float32)]
    for mode in ("fp16", "q8_0"):
        blob = kv_snapshot.serialize_kv_snapshot(
            k_cache,
            v_cache,
            tokens,
            model_version="t3148-test",
            tokenizer_hash="tok-hash-1",
            mode=mode,
        )
        meta, k_back, v_back = kv_snapshot.deserialize_kv_snapshot(
            blob,
            expected_model_version="t3148-test",
            expected_tokenizer_hash="tok-hash-1",
            expected_prefix_hash=h1,
        )
        assert meta["mode"] == mode
        assert k_back[0] is not None and v_back[0] is not None
        tol = 5e-3 if mode == "fp16" else 8e-2
        np.testing.assert_allclose(k_back[0], k_cache[0], rtol=tol, atol=tol)
        np.testing.assert_allclose(v_back[0], v_cache[0], rtol=tol, atol=tol)
