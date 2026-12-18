"""T3073: Unit & contract tests for expanded Vision mmproj projectors and quantized mmproj loading."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/python"))

from convert.grids import IQ4NL
from convert.superblocks import pack_q5_k, pack_q6_k, pack_six_bit_scales
from engine.mmproj import (
    GGUF_BF16,
    GGUF_F16,
    GGUF_F32,
    GGUF_IQ4_NL,
    GGUF_IQ4_XS,
    GGUF_Q4_0,
    GGUF_Q4_1,
    GGUF_Q4_K,
    GGUF_Q5_0,
    GGUF_Q5_1,
    GGUF_Q5_K,
    GGUF_Q6_K,
    GGUF_Q8_0,
    PROJECTOR_REGISTRY,
    SUPPORTED_GGUF_TYPES,
    SUPPORTED_PROJECTORS,
    BaseVisionEncoder,
    Qwen3VLVision,
    load_mmproj,
    validate_vision_capability,
)
from engine.mmproj_vision import (
    GemmaVision,
    InternVLVision,
    LFMVision,
    Llama4Vision,
    MLPVision,
    Phi4Vision,
    PixtralVision,
    ResamplerVision,
    _read_tensor,
)

# ---------------------------------------------------------------------------
# GGUF binary packing & quantizer helpers
# ---------------------------------------------------------------------------


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_str(k: str, v: str) -> bytes:
    return _pack_string(k) + struct.pack("<I", 8) + _pack_string(v)


def _pack_kv_u32(k: str, v: int) -> bytes:
    return _pack_string(k) + struct.pack("<I", 4) + struct.pack("<I", v)


def _pack_kv_f32(k: str, v: float) -> bytes:
    return _pack_string(k) + struct.pack("<I", 6) + struct.pack("<f", v)


def _pack_kv_bool(k: str, v: bool) -> bytes:
    return _pack_string(k) + struct.pack("<I", 7) + struct.pack("<B", 1 if v else 0)


def _pack_kv_f32_array(k: str, vals: list[float]) -> bytes:
    return _pack_string(k) + struct.pack("<IIQ", 9, 6, len(vals)) + struct.pack(f"<{len(vals)}f", *vals)


def _pack_q4_0(arr: np.ndarray) -> bytes:
    blks = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for blk in blks:
        amax = float(np.max(np.abs(blk)))
        d = np.float16(amax / 7.0 if amax > 0 else 0.0)
        df = float(d)
        q = np.clip(np.round(blk / df) + 8, 0, 15).astype(np.uint8) if df > 0 else np.full(32, 8, dtype=np.uint8)
        qs = (q[:16] | (q[16:] << 4)).astype(np.uint8)
        out.extend(d.tobytes())
        out.extend(qs.tobytes())
    return bytes(out)


def _pack_q4_1(arr: np.ndarray) -> bytes:
    blks = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for blk in blks:
        lo = float(np.min(blk))
        hi = float(np.max(blk))
        d = np.float16((hi - lo) / 15.0 if hi > lo else 0.0)
        m = np.float16(lo)
        df = float(d)
        q = np.clip(np.round((blk - float(m)) / df), 0, 15).astype(np.uint8) if df > 0 else np.zeros(32, dtype=np.uint8)
        qs = (q[:16] | (q[16:] << 4)).astype(np.uint8)
        out.extend(d.tobytes())
        out.extend(m.tobytes())
        out.extend(qs.tobytes())
    return bytes(out)


def _pack_q5_0(arr: np.ndarray) -> bytes:
    blks = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for blk in blks:
        amax = float(np.max(np.abs(blk)))
        d = np.float16(amax / 15.0 if amax > 0 else 0.0)
        df = float(d)
        q = np.clip(np.round(blk / df) + 16, 0, 31).astype(np.uint8) if df > 0 else np.full(32, 16, dtype=np.uint8)
        low = q & 15
        qs = (low[:16] | (low[16:] << 4)).astype(np.uint8)
        qh = np.packbits((q >> 4) & 1, bitorder="little").astype(np.uint8)
        out.extend(d.tobytes())
        out.extend(qh.tobytes())
        out.extend(qs.tobytes())
    return bytes(out)


def _pack_q5_1(arr: np.ndarray) -> bytes:
    blks = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for blk in blks:
        lo = float(np.min(blk))
        hi = float(np.max(blk))
        d = np.float16((hi - lo) / 31.0 if hi > lo else 0.0)
        m = np.float16(lo)
        df = float(d)
        q = np.clip(np.round((blk - float(m)) / df), 0, 31).astype(np.uint8) if df > 0 else np.zeros(32, dtype=np.uint8)
        low = q & 15
        qs = (low[:16] | (low[16:] << 4)).astype(np.uint8)
        qh = np.packbits((q >> 4) & 1, bitorder="little").astype(np.uint8)
        out.extend(d.tobytes())
        out.extend(m.tobytes())
        out.extend(qh.tobytes())
        out.extend(qs.tobytes())
    return bytes(out)


def _pack_q4_k(arr: np.ndarray) -> bytes:
    """Pack float32 values (multiple of 256) into llama.cpp Q4_K blocks (144 B/block)."""
    vals = np.asarray(arr, dtype=np.float32)
    n_blocks = vals.size // 256
    groups = vals.reshape(n_blocks, 8, 32)
    g_min = np.minimum(np.min(groups, axis=2), 0.0)
    g_max = np.max(groups, axis=2)
    g_scales = (g_max - g_min) / np.float32(15.0)
    g_mins = -g_min

    d_f16 = np.clip(np.max(g_scales, axis=1) / np.float32(63.0), 0.0, 65504.0).astype(np.float16)
    dmin_f16 = np.clip(np.max(g_mins, axis=1) / np.float32(63.0), 0.0, 65504.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)[:, None]
    dmin_f32 = dmin_f16.astype(np.float32)[:, None]

    sc = np.where(d_f32 > 0, np.clip(np.rint(g_scales / np.where(d_f32 > 0, d_f32, 1.0)), 0, 63), 0).astype(np.uint8)
    m = np.where(dmin_f32 > 0, np.clip(np.rint(g_mins / np.where(dmin_f32 > 0, dmin_f32, 1.0)), 0, 63), 0).astype(np.uint8)

    eff_scale = (d_f32 * sc.astype(np.float32))[:, :, None]
    eff_min = (dmin_f32 * m.astype(np.float32))[:, :, None]
    q = np.where(
        eff_scale > 0,
        np.clip(np.rint((groups + eff_min) / np.where(eff_scale > 0, eff_scale, 1.0)), 0, 15),
        0,
    ).astype(np.uint8)
    q_pairs = q.reshape(n_blocks, 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << 4)).reshape(n_blocks, 128)

    out = np.empty((n_blocks, 144), dtype=np.uint8)
    out[:, 0:2] = np.ascontiguousarray(d_f16).view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:4] = np.ascontiguousarray(dmin_f16).view(np.uint8).reshape(n_blocks, 2)
    out[:, 4:16] = pack_six_bit_scales(sc, m)
    out[:, 16:144] = qs
    return out.tobytes()


def _pack_iq4_nl(arr: np.ndarray) -> bytes:
    blks = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    grid = IQ4NL.astype(np.float32)
    out = bytearray()
    for blk in blks:
        amax = float(np.max(np.abs(blk)))
        d = np.float16(amax / 127.0 if amax > 0 else 0.0)
        df = float(d)
        if df > 0:
            scaled = blk / df
            idx = np.argmin(np.abs(scaled[:, None] - grid[None, :]), axis=1).astype(np.uint8)
        else:
            idx = np.full(32, 8, dtype=np.uint8)
        qs = (idx[:16] | (idx[16:] << 4)).astype(np.uint8)
        out.extend(d.tobytes())
        out.extend(qs.tobytes())
    return bytes(out)


def _pack_iq4_xs(arr: np.ndarray) -> bytes:
    """Pack float32 values (multiple of 256) into llama.cpp IQ4_XS blocks (136 B/block)."""
    vals = np.asarray(arr, dtype=np.float32)
    n_blocks = vals.size // 256
    groups = vals.reshape(n_blocks, 8, 32)
    grid = IQ4NL.astype(np.float32)
    out = np.zeros((n_blocks, 136), dtype=np.uint8)
    for bi in range(n_blocks):
        g_scales = np.max(np.abs(groups[bi]), axis=1) / np.float32(127.0)
        d_f16 = np.float16(np.max(g_scales) / 31.0 if np.max(g_scales) > 0 else 0.0)
        df = float(d_f16)
        ls = np.clip(np.rint(g_scales / df) + 32, 0, 63).astype(np.uint8) if df > 0 else np.full(8, 32, dtype=np.uint8)
        scales_l = np.array([(ls[2 * j] & 15) | ((ls[2 * j + 1] & 15) << 4) for j in range(4)], dtype=np.uint8)
        scales_h = 0
        for j in range(8):
            scales_h |= (int(ls[j] >> 4) & 3) << (2 * j)
        qs_blk = np.empty((8, 16), dtype=np.uint8)
        for j in range(8):
            dl = df * (int(ls[j]) - 32)
            if abs(dl) > 0:
                scaled = groups[bi, j] / dl
                idx = np.argmin(np.abs(scaled[:, None] - grid[None, :]), axis=1).astype(np.uint8)
            else:
                idx = np.full(32, 8, dtype=np.uint8)
            qs_blk[j] = idx[:16] | (idx[16:] << 4)
        out[bi, 0:2] = np.frombuffer(d_f16.tobytes(), dtype=np.uint8)
        out[bi, 2:4] = np.frombuffer(struct.pack("<H", scales_h), dtype=np.uint8)
        out[bi, 4:8] = scales_l
        out[bi, 8:136] = qs_blk.reshape(128)
    return out.tobytes()


def _encode_tensor(arr: np.ndarray, ttype: int) -> bytes:
    data = np.asarray(arr, dtype=np.float32)
    if ttype == GGUF_F32:
        return data.tobytes()
    if ttype == GGUF_F16:
        return data.astype(np.float16).tobytes()
    if ttype == GGUF_BF16:
        return (data.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    if ttype == GGUF_Q4_0:
        return _pack_q4_0(data)
    if ttype == GGUF_Q4_1:
        return _pack_q4_1(data)
    if ttype == GGUF_Q5_0:
        return _pack_q5_0(data)
    if ttype == GGUF_Q5_1:
        return _pack_q5_1(data)
    if ttype == GGUF_Q4_K:
        return _pack_q4_k(data)
    if ttype == GGUF_Q5_K:
        return pack_q5_k(data.reshape(-1)).tobytes()
    if ttype == GGUF_Q6_K:
        return pack_q6_k(data.reshape(-1)).tobytes()
    if ttype == GGUF_IQ4_NL:
        return _pack_iq4_nl(data)
    if ttype == GGUF_IQ4_XS:
        return _pack_iq4_xs(data)
    raise AssertionError(f"Unsupported test encoder type {ttype}")


def _build_gguf(kvs: list[bytes], tensors: list[tuple[str, tuple[int, ...], int, bytes]]) -> bytes:
    header = bytearray()
    header.extend(b"GGUF")
    header.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for kv in kvs:
        header.extend(kv)

    offset = 0
    blob = bytearray()
    for name, shape, ttype, raw in tensors:
        ne = list(reversed(shape))
        header.extend(_pack_string(name))
        header.extend(struct.pack("<I", len(ne)))
        header.extend(struct.pack(f"<{len(ne)}Q", *ne))
        header.extend(struct.pack("<IQ", ttype, offset))
        blob.extend(raw)
        pad = (-len(blob)) % 32
        blob.extend(b"\x00" * pad)
        offset = len(blob)

    pad_hdr = (-len(header)) % 32
    header.extend(b"\x00" * pad_hdr)
    return bytes(header) + bytes(blob)


def _make_projector_gguf(
    projector_type: str,
    *,
    weight_ttype: int = GGUF_F32,
    n_layers: int = 2,
    embed_dim: int = 32,
    n_heads: int = 4,
    ffn_dim: int = 64,
    patch_size: int = 4,
    merge_size: int = 2,
    proj_dim: int = 16,
    base_grid: int = 4,
    num_queries: int = 6,
    seed: int = 3073,
) -> bytes:
    rng = np.random.default_rng(seed)
    kvs = [
        _pack_kv_str("general.architecture", "clip"),
        _pack_kv_str("general.type", "mmproj"),
        _pack_kv_str("clip.projector_type", projector_type),
        _pack_kv_bool("clip.has_vision_encoder", True),
        _pack_kv_bool("clip.use_gelu", True),
        _pack_kv_u32("clip.vision.block_count", n_layers),
        _pack_kv_u32("clip.vision.embedding_length", embed_dim),
        _pack_kv_u32("clip.vision.attention.head_count", n_heads),
        _pack_kv_u32("clip.vision.feed_forward_length", ffn_dim),
        _pack_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6),
        _pack_kv_u32("clip.vision.patch_size", patch_size),
        _pack_kv_u32("clip.vision.spatial_merge_size", merge_size),
        _pack_kv_u32("clip.vision.projection_dim", proj_dim),
        _pack_kv_u32("clip.vision.image_size", base_grid * patch_size),
        _pack_kv_f32_array("clip.vision.image_mean", [0.5, 0.5, 0.5]),
        _pack_kv_f32_array("clip.vision.image_std", [0.5, 0.5, 0.5]),
    ]

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add(name: str, shape: tuple[int, ...], ttype: int = GGUF_F32, arr: np.ndarray | None = None):
        data = rng.standard_normal(shape, dtype=np.float32) * 0.05 if arr is None else arr.astype(np.float32)
        tensors.append((name, shape, ttype, _encode_tensor(data, ttype)))

    # Patch embedding
    add("v.patch_embd.weight", (embed_dim, 3, patch_size, patch_size), GGUF_F32)
    if projector_type != "pixtral":
        add("v.patch_embd.bias", (embed_dim,), GGUF_F32)

    # Optional CLS token & position embeddings
    has_cls = projector_type in ("mlp", "internvl", "llama4")
    if has_cls:
        add("v.class_embd", (embed_dim,), GGUF_F32)

    if projector_type not in ("qwen2vl_merger", "qwen2.5vl_merger", "pixtral"):
        pos_len = base_grid * base_grid + (1 if has_cls else 0)
        add("v.position_embd.weight", (pos_len, embed_dim), GGUF_F32)

    if projector_type in ("mlp", "pixtral"):
        add("v.pre_ln.weight", (embed_dim,), GGUF_F32, np.ones(embed_dim))
        if projector_type == "mlp":
            add("v.pre_ln.bias", (embed_dim,), GGUF_F32, np.zeros(embed_dim))

    # Vision transformer blocks
    rms_blocks = projector_type in ("qwen2.5vl_merger", "pixtral")
    gated_ffn = projector_type in ("qwen2.5vl_merger", "pixtral")
    split_qkv = projector_type in ("mlp", "gemma3", "gemma4", "pixtral")
    for i in range(n_layers):
        p = f"v.blk.{i}"
        add(f"{p}.ln1.weight", (embed_dim,), GGUF_F32, np.ones(embed_dim))
        if not rms_blocks:
            add(f"{p}.ln1.bias", (embed_dim,), GGUF_F32, np.zeros(embed_dim))
        if split_qkv:
            add(f"{p}.attn_q.weight", (embed_dim, embed_dim), weight_ttype)
            add(f"{p}.attn_k.weight", (embed_dim, embed_dim), weight_ttype)
            add(f"{p}.attn_v.weight", (embed_dim, embed_dim), weight_ttype)
            if not rms_blocks:
                add(f"{p}.attn_q.bias", (embed_dim,), GGUF_F32)
                add(f"{p}.attn_k.bias", (embed_dim,), GGUF_F32)
                add(f"{p}.attn_v.bias", (embed_dim,), GGUF_F32)
        else:
            add(f"{p}.attn_qkv.weight", (3 * embed_dim, embed_dim), weight_ttype)
            add(f"{p}.attn_qkv.bias", (3 * embed_dim,), GGUF_F32)
        add(f"{p}.attn_out.weight", (embed_dim, embed_dim), weight_ttype)
        if not rms_blocks:
            add(f"{p}.attn_out.bias", (embed_dim,), GGUF_F32)
        if projector_type == "internvl":
            add(f"{p}.ls1", (embed_dim,), GGUF_F32, np.ones(embed_dim))

        add(f"{p}.ln2.weight", (embed_dim,), GGUF_F32, np.ones(embed_dim))
        if not rms_blocks:
            add(f"{p}.ln2.bias", (embed_dim,), GGUF_F32, np.zeros(embed_dim))
        if gated_ffn:
            add(f"{p}.ffn_gate.weight", (ffn_dim, embed_dim), weight_ttype)
        add(f"{p}.ffn_up.weight", (ffn_dim, embed_dim), weight_ttype)
        if not rms_blocks:
            add(f"{p}.ffn_up.bias", (ffn_dim,), GGUF_F32)
        add(f"{p}.ffn_down.weight", (embed_dim, ffn_dim), weight_ttype)
        if not rms_blocks:
            add(f"{p}.ffn_down.bias", (embed_dim,), GGUF_F32)
        if projector_type == "internvl":
            add(f"{p}.ls2", (embed_dim,), GGUF_F32, np.ones(embed_dim))

    add("v.post_ln.weight", (embed_dim,), GGUF_F32, np.ones(embed_dim))
    if not rms_blocks:
        add("v.post_ln.bias", (embed_dim,), GGUF_F32, np.zeros(embed_dim))

    # Projector-specific tensors
    merged_dim = merge_size * merge_size * embed_dim
    if projector_type in (
        "qwen3vl_merger",
        "qwen35vl_merger",
        "qwen4vl_merger",
        "qwen4exp_merger",
        "qwen2vl_merger",
        "qwen2.5vl_merger",
        "phi4",
    ):
        add("mm.0.weight", (merged_dim, merged_dim), weight_ttype)
        add("mm.0.bias", (merged_dim,), GGUF_F32)
        add("mm.2.weight", (proj_dim, merged_dim), weight_ttype)
        add("mm.2.bias", (proj_dim,), GGUF_F32)
    elif projector_type == "mlp":
        in_dim = merged_dim if merge_size > 1 else embed_dim
        add("mm.0.weight", (ffn_dim, in_dim), weight_ttype)
        add("mm.0.bias", (ffn_dim,), GGUF_F32)
        add("mm.2.weight", (proj_dim, ffn_dim), weight_ttype)
        add("mm.2.bias", (proj_dim,), GGUF_F32)
    elif projector_type in ("gemma3", "gemma4"):
        add("mm.soft_emb_norm.weight", (embed_dim,), GGUF_F32, np.ones(embed_dim))
        add("mm.input_projection.weight", (proj_dim, embed_dim), weight_ttype)
    elif projector_type == "pixtral":
        add("mm.input_norm.weight", (embed_dim,), GGUF_F32, np.ones(embed_dim))
        add("mm.patch_merger.weight", (embed_dim, merged_dim), weight_ttype)
        add("mm.1.weight", (ffn_dim, embed_dim), weight_ttype)
        add("mm.1.bias", (ffn_dim,), GGUF_F32)
        add("mm.3.weight", (proj_dim, ffn_dim), weight_ttype)
        add("mm.3.bias", (proj_dim,), GGUF_F32)
    elif projector_type in ("lfm2", "lfm3", "internvl"):
        add("mm.0.weight", (merged_dim,), GGUF_F32, np.ones(merged_dim))
        add("mm.0.bias", (merged_dim,), GGUF_F32, np.zeros(merged_dim))
        add("mm.1.weight", (ffn_dim, merged_dim), weight_ttype)
        add("mm.1.bias", (ffn_dim,), GGUF_F32)
        add("mm.3.weight", (proj_dim, ffn_dim), weight_ttype)
        add("mm.3.bias", (proj_dim,), GGUF_F32)
    elif projector_type == "llama4":
        add("mm.0.weight", (ffn_dim, merged_dim), weight_ttype)
        add("mm.0.bias", (ffn_dim,), GGUF_F32)
        add("mm.2.weight", (embed_dim, ffn_dim), weight_ttype)
        add("mm.2.bias", (embed_dim,), GGUF_F32)
        add("mm.model.weight", (proj_dim, embed_dim), weight_ttype)
    elif projector_type == "resampler":
        add("mm.query", (num_queries, embed_dim), GGUF_F32)
        add("mm.kv_proj.weight", (embed_dim, embed_dim), weight_ttype)
        add("mm.ln_q.weight", (embed_dim,), GGUF_F32, np.ones(embed_dim))
        add("mm.ln_q.bias", (embed_dim,), GGUF_F32, np.zeros(embed_dim))
        add("mm.ln_kv.weight", (embed_dim,), GGUF_F32, np.ones(embed_dim))
        add("mm.ln_kv.bias", (embed_dim,), GGUF_F32, np.zeros(embed_dim))
        add("mm.attn_q.weight", (embed_dim, embed_dim), weight_ttype)
        add("mm.attn_k.weight", (embed_dim, embed_dim), weight_ttype)
        add("mm.attn_v.weight", (embed_dim, embed_dim), weight_ttype)
        add("mm.attn_out.weight", (embed_dim, embed_dim), weight_ttype)
        add("mm.ln_post.weight", (embed_dim,), GGUF_F32, np.ones(embed_dim))
        add("mm.ln_post.bias", (embed_dim,), GGUF_F32, np.zeros(embed_dim))
        add("mm.proj.weight", (proj_dim, embed_dim), weight_ttype)
    else:
        raise AssertionError(f"Unhandled projector_type={projector_type}")

    return _build_gguf(kvs, tensors)


# ---------------------------------------------------------------------------
# 1. Registry & contract tests
# ---------------------------------------------------------------------------


EXPECTED_PROJECTORS = {
    "qwen3vl_merger": Qwen3VLVision,
    "qwen35vl_merger": Qwen3VLVision,
    "qwen4vl_merger": Qwen3VLVision,
    "qwen4exp_merger": Qwen3VLVision,
    "qwen2vl_merger": Qwen3VLVision,
    "qwen2.5vl_merger": Qwen3VLVision,
    "mlp": MLPVision,
    "gemma3": GemmaVision,
    "gemma4": GemmaVision,
    "pixtral": PixtralVision,
    "lfm2": LFMVision,
    "lfm3": LFMVision,
    "internvl": InternVLVision,
    "llama4": Llama4Vision,
    "phi4": Phi4Vision,
    "resampler": ResamplerVision,
}


def test_supported_projectors_registry_contract():
    assert set(EXPECTED_PROJECTORS.keys()).issubset(SUPPORTED_PROJECTORS)
    for name, expected_cls in EXPECTED_PROJECTORS.items():
        assert PROJECTOR_REGISTRY[name] is expected_cls
        assert issubclass(expected_cls, BaseVisionEncoder)

    class _DummyModel:
        def forward_embeddings(self, *_a, **_kw):
            return None

    for name in EXPECTED_PROJECTORS:
        cap = validate_vision_capability(_DummyModel(), mmproj_bytes=b"ok", projector_type=name)
        assert cap["supported"] is True

    bad = validate_vision_capability(_DummyModel(), mmproj_bytes=b"ok", projector_type="nonexistent_proj")
    assert bad["supported"] is False
    assert bad["reason"] == "unsupported_projector_type"


def test_supported_gguf_types_include_quantized_variants():
    for tid in (
        GGUF_F32,
        GGUF_F16,
        GGUF_BF16,
        GGUF_Q8_0,
        GGUF_Q4_0,
        GGUF_Q4_1,
        GGUF_Q5_0,
        GGUF_Q5_1,
        GGUF_Q4_K,
        GGUF_Q5_K,
        GGUF_Q6_K,
        GGUF_IQ4_NL,
        GGUF_IQ4_XS,
    ):
        assert tid in SUPPORTED_GGUF_TYPES


def test_load_mmproj_rejects_unknown_projector():
    gguf_bytes = _build_gguf(
        [
            _pack_kv_str("general.architecture", "clip"),
            _pack_kv_str("clip.projector_type", "unknown_future_projector"),
        ],
        [],
    )
    with pytest.raises(ValueError, match="Unsupported clip.projector_type"):
        load_mmproj(gguf_bytes)


# ---------------------------------------------------------------------------
# 2. Projector family loading + forward pass tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("projector", "merge_size", "expected_cls", "expected_tokens"),
    [
        ("qwen2vl_merger", 2, Qwen3VLVision, 4),
        ("qwen2.5vl_merger", 2, Qwen3VLVision, 4),
        ("qwen3vl_merger", 2, Qwen3VLVision, 4),
        ("qwen35vl_merger", 2, Qwen3VLVision, 4),
        ("qwen4vl_merger", 2, Qwen3VLVision, 4),
        ("qwen4exp_merger", 2, Qwen3VLVision, 4),
        ("mlp", 1, MLPVision, 16),
        ("gemma3", 2, GemmaVision, 4),
        ("gemma4", 2, GemmaVision, 4),
        ("pixtral", 2, PixtralVision, 4),
        ("lfm2", 2, LFMVision, 4),
        ("lfm3", 2, LFMVision, 4),
        ("internvl", 2, InternVLVision, 4),
        ("llama4", 2, Llama4Vision, 4),
        ("phi4", 2, Phi4Vision, 4),
        ("resampler", 1, ResamplerVision, 6),
    ],
)
def test_projector_gguf_load_and_encode(
    projector: str,
    merge_size: int,
    expected_cls: type[BaseVisionEncoder],
    expected_tokens: int,
):
    gguf_bytes = _make_projector_gguf(
        projector,
        merge_size=merge_size,
        patch_size=4,
        base_grid=4,
        proj_dim=16,
        num_queries=6,
    )
    vision = load_mmproj(gguf_bytes)
    assert isinstance(vision, expected_cls)
    assert vision.projector_type == projector
    assert vision.projection_dim == 16

    img_a = np.zeros((16, 16, 3), dtype=np.uint8)
    img_b = np.full((16, 16, 3), 255, dtype=np.uint8)
    progress: list[tuple[int, int]] = []
    emb_a = vision.encode(img_a, on_progress=lambda done, total: progress.append((done, total)))
    emb_b = vision.encode(img_b)

    assert emb_a.shape == (expected_tokens, 16)
    assert emb_a.dtype == np.float32
    assert np.all(np.isfinite(emb_a))
    assert emb_b.shape == (expected_tokens, 16)
    assert np.all(np.isfinite(emb_b))
    assert not np.allclose(emb_a, emb_b)
    assert progress == [(1, 2), (2, 2)]

    for key in ("preprocess_ms", "patch_embed_ms", "rope_ms", "attention_ms", "ffn_ms", "merger_ms", "total_ms"):
        assert key in vision.last_profile and vision.last_profile[key] >= 0.0


def test_resampler_output_tokens_independent_of_image_resolution():
    gguf_bytes = _make_projector_gguf("resampler", merge_size=1, patch_size=4, base_grid=4, proj_dim=16, num_queries=5)
    vision = load_mmproj(gguf_bytes)
    emb_small = vision.encode(np.full((8, 8, 3), 64, dtype=np.uint8), max_size=32)
    emb_large = vision.encode(np.full((24, 16, 3), 192, dtype=np.uint8), max_size=32)
    assert emb_small.shape == (5, 16)
    assert emb_large.shape == (5, 16)
    assert np.all(np.isfinite(emb_small)) and np.all(np.isfinite(emb_large))


def test_new_projector_cancellation():
    gguf_bytes = _make_projector_gguf("gemma3", merge_size=2, n_layers=3)
    vision = load_mmproj(gguf_bytes)
    seen: list[int] = []
    with pytest.raises(InterruptedError, match="cancelled"):
        vision.encode(
            np.full((16, 16, 3), 128, dtype=np.uint8),
            on_progress=lambda done, _total: seen.append(done),
            should_cancel=lambda: len(seen) >= 1,
        )
    assert seen == [1]


# ---------------------------------------------------------------------------
# 3. Quantized mmproj GGUF tensor decoding & end-to-end forward tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ttype", "atol"),
    [
        (GGUF_Q4_0, 0.25),
        (GGUF_Q4_1, 0.25),
        (GGUF_Q5_0, 0.15),
        (GGUF_Q5_1, 0.15),
        (GGUF_Q4_K, 0.25),
        (GGUF_Q5_K, 0.15),
        (GGUF_Q6_K, 0.08),
        (GGUF_IQ4_NL, 0.25),
        (GGUF_IQ4_XS, 0.30),
    ],
)
def test_read_tensor_quantized_roundtrip(ttype: int, atol: float):
    rng = np.random.default_rng(100 + ttype)
    orig = (rng.standard_normal((16, 32), dtype=np.float32) * 0.5).astype(np.float32)
    raw = _encode_tensor(orig, ttype)
    info = {"type": ttype, "shape": [16, 32], "offset": 0}
    decoded = _read_tensor(memoryview(raw), 0, info)
    assert decoded.shape == orig.shape
    assert decoded.dtype == np.float32
    assert np.all(np.isfinite(decoded))
    max_err = float(np.max(np.abs(decoded - orig)))
    assert max_err < atol, f"ttype={ttype} max_err={max_err:.4f} >= {atol}"


def test_read_tensor_error_handling():
    with pytest.raises(ValueError, match="Unsupported mmproj GGUF tensor type"):
        _read_tensor(memoryview(b"\x00" * 64), 0, {"type": 9999, "shape": [32], "offset": 0})
    with pytest.raises(ValueError, match="multiple of 256"):
        _read_tensor(memoryview(b"\x00" * 512), 0, {"type": GGUF_Q4_K, "shape": [100], "offset": 0})
    with pytest.raises(ValueError, match="Truncated mmproj tensor"):
        _read_tensor(memoryview(b"\x00" * 10), 0, {"type": GGUF_Q4_0, "shape": [32], "offset": 0})


@pytest.mark.parametrize("weight_ttype", [GGUF_Q4_0, GGUF_Q4_K, GGUF_Q6_K])
@pytest.mark.parametrize("projector", ["qwen3vl_merger", "gemma3", "pixtral", "lfm2", "mlp"])
def test_quantized_mmproj_end_to_end_forward(projector: str, weight_ttype: int):
    merge_size = 1 if projector == "mlp" else 2
    ref_bytes = _make_projector_gguf(
        projector,
        weight_ttype=GGUF_F32,
        merge_size=merge_size,
        embed_dim=32,
        ffn_dim=64,
        proj_dim=16,
        seed=777,
    )
    q_bytes = _make_projector_gguf(
        projector,
        weight_ttype=weight_ttype,
        merge_size=merge_size,
        embed_dim=32,
        ffn_dim=64,
        proj_dim=16,
        seed=777,
    )
    v_ref = load_mmproj(ref_bytes)
    v_q = load_mmproj(q_bytes)

    img = np.linspace(0, 255, 16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    emb_ref = v_ref.encode(img)
    emb_q = v_q.encode(img)

    assert emb_q.shape == emb_ref.shape
    assert emb_q.dtype == np.float32
    assert np.all(np.isfinite(emb_q))
    # Quantized output should remain correlated with the F32 reference
    cos_sim = float(
        np.dot(emb_ref.ravel(), emb_q.ravel())
        / (np.linalg.norm(emb_ref.ravel()) * np.linalg.norm(emb_q.ravel()) + 1e-8)
    )
    assert cos_sim > 0.85, f"projector={projector} ttype={weight_ttype} cos_sim={cos_sim:.4f}"


# ---------------------------------------------------------------------------
# 4. T3138.2.1: abc.ABC _project() contract & image_tiling / smart resize wiring
# ---------------------------------------------------------------------------


def test_base_vision_encoder_is_abc_with_abstract_project():
    from abc import ABC

    assert issubclass(BaseVisionEncoder, ABC)
    assert "_project" in BaseVisionEncoder.__abstractmethods__

    with pytest.raises(TypeError, match="abstract"):
        BaseVisionEncoder({}, {})  # type: ignore[abstract]

    class _IncompleteVision(BaseVisionEncoder):
        pass

    with pytest.raises(TypeError, match="abstract"):
        _IncompleteVision({}, {})  # type: ignore[abstract]

    for name, cls in PROJECTOR_REGISTRY.items():
        assert not getattr(cls, "__abstractmethods__", set()), f"{name} ({cls.__name__}) has unimplemented abstract methods"
        assert callable(getattr(cls, "_project", None))


@pytest.mark.parametrize("projector", sorted(EXPECTED_PROJECTORS.keys()))
def test_all_registered_projectors_implement_concrete_project_method(projector: str):
    merge_size = 1 if projector in ("mlp", "resampler") else 2
    gguf_bytes = _make_projector_gguf(
        projector,
        merge_size=merge_size,
        patch_size=4,
        base_grid=4,
        embed_dim=32,
        proj_dim=16,
        num_queries=6,
    )
    vision = load_mmproj(gguf_bytes)
    rng = np.random.default_rng(3138)
    x = rng.standard_normal((16, 32)).astype(np.float32) * 0.1
    projected = vision._project(x, 4, 4)
    assert projected.ndim == 2
    assert projected.shape[1] == 16
    assert projected.dtype == np.float32
    assert np.all(np.isfinite(projected))


def test_qwen_vision_smart_resize_respects_pixel_bounds():
    gguf_bytes = _make_projector_gguf(
        "qwen2vl_merger",
        merge_size=2,
        patch_size=4,
        base_grid=4,
        proj_dim=16,
    )
    vision = load_mmproj(gguf_bytes)
    assert isinstance(vision, Qwen3VLVision)

    # Wide image: 32x64 (2048 px) constrained to max_pixels=512 -> smart resize preserves 1:2 aspect
    wide = np.linspace(0, 255, 32 * 64 * 3, dtype=np.uint8).reshape(32, 64, 3)
    patches, gh, gw = vision.preprocess(wide, min_pixels=64, max_pixels=512)
    assert gh * gw * (4 * 4) <= 512
    assert gw > gh
    assert patches.shape == (gh * gw, 3 * 4 * 4)

    emb = vision.encode(wide, min_pixels=64, max_pixels=512)
    assert emb.shape == ((gh // 2) * (gw // 2), 16)
    assert np.all(np.isfinite(emb))


@pytest.mark.parametrize(
    ("projector", "merge_size", "img_shape", "tiling_kwargs", "min_tiles"),
    [
        ("internvl", 2, (16, 32, 3), {"min_num": 1, "max_num": 4, "use_thumbnail": True}, 3),
        ("mlp", 1, (16, 32, 3), {"include_base": True}, 3),
        ("gemma3", 2, (16, 48, 3), {"min_crop_size": 16, "max_num_crops": 3, "min_ratio_to_crop": 1.5, "include_global": True}, 4),
        ("phi4", 2, (16, 32, 3), {"dynamic_hd": 4, "include_global": True}, 3),
    ],
)
def test_dynamic_tiling_wired_into_vision_encoders(
    projector: str,
    merge_size: int,
    img_shape: tuple[int, int, int],
    tiling_kwargs: dict[str, object],
    min_tiles: int,
):
    gguf_bytes = _make_projector_gguf(
        projector,
        merge_size=merge_size,
        patch_size=4,
        base_grid=4,
        proj_dim=16,
    )
    vision = load_mmproj(gguf_bytes)
    img = np.linspace(0, 255, int(np.prod(img_shape)), dtype=np.uint8).reshape(img_shape)

    single_emb = vision.encode(img)
    assert vision.last_tiling is None

    progress: list[tuple[int, int]] = []
    tiled_emb = vision.encode(
        img,
        dynamic_tiling=True,
        tiling_kwargs=tiling_kwargs,
        on_progress=lambda done, total: progress.append((done, total)),
    )
    assert vision.last_tiling is not None
    num_tiles = vision.last_tiling["num_tiles"]
    assert num_tiles >= min_tiles
    tokens_per_square_tile = (4 // merge_size) ** 2
    assert tiled_emb.shape == (tokens_per_square_tile * num_tiles, 16)
    assert tiled_emb.shape[0] > single_emb.shape[0]
    assert tiled_emb.dtype == np.float32
    assert np.all(np.isfinite(tiled_emb))
    assert progress[-1] == (num_tiles * vision.n_layers, num_tiles * vision.n_layers)


def test_dynamic_tiling_cancellation_and_missing_default_strategy():
    gguf_bytes = _make_projector_gguf("pixtral", merge_size=2, patch_size=4, base_grid=4, proj_dim=16)
    vision = load_mmproj(gguf_bytes)
    img = np.full((16, 32, 3), 120, dtype=np.uint8)

    with pytest.raises(ValueError, match="No default tiling strategy"):
        vision.encode(img, dynamic_tiling=True)

    # Explicit tiling_strategy works even on encoders without a default strategy
    emb = vision.encode(img, tiling_strategy="internvl", tiling_kwargs={"max_num": 4, "use_thumbnail": False})
    assert vision.last_tiling is not None
    assert vision.last_tiling["num_tiles"] == 2
    assert emb.shape == (8, 16)

    # Cancellation during tiled encoding raises InterruptedError
    seen: list[int] = []
    with pytest.raises(InterruptedError, match="cancelled"):
        vision.encode(
            img,
            tiling_strategy="internvl",
            tiling_kwargs={"max_num": 4, "use_thumbnail": True},
            on_progress=lambda done, _tot: seen.append(done),
            should_cancel=lambda: len(seen) >= 1,
        )


def test_mmproj_prepare_vision_inputs_and_generate_with_image_tiling_wiring():
    from engine.mmproj import (
        generate_with_image,
        prepare_vision_inputs,
        qwen2_vl_smart_resize,
        tile_image_for_projector,
    )

    assert callable(qwen2_vl_smart_resize)
    assert callable(tile_image_for_projector)

    gguf_bytes = _make_projector_gguf(
        "qwen3vl_merger",
        merge_size=2,
        patch_size=4,
        base_grid=4,
        proj_dim=16,
    )
    rgba = np.full((16, 32, 4), 128, dtype=np.uint8)
    raw_rgba = rgba.tobytes()

    packed = prepare_vision_inputs(
        raw_rgba,
        32,
        16,
        gguf_bytes,
        tiling_strategy="internvl",
        tiling_kwargs={"max_num": 4, "use_thumbnail": True},
    )
    assert "tiling" in packed
    assert packed["tiling"]["numTiles"] == 3
    assert packed["tiling"]["hasGlobal"] is True
    assert len(packed["tilePatches"]) == 3

    class _StubTokenizer:
        def encode(self, text: str, _specials=None):
            return [1, 2] if text else []

        def decode(self, _prev: int, tok: int, _bos: int) -> bytes:
            return f"t{tok}".encode()

    class _StubSampler:
        def drawing(self, _sampling, _rng, _breakers=None):
            return lambda _logits, _hist, _written: 3

    class _StubModel:
        seq_len = 64
        bos = 1
        eos = 99
        stop_tokens = ()
        specials = ()
        tokenizer = _StubTokenizer()
        sampler = _StubSampler()

        def __init__(self) -> None:
            self.seen_vis_shape: tuple[int, ...] | None = None
            self.stats: dict[str, object] = {}

        def forward(self, _tok: int, _pos: int, need_logits: bool = False):
            return np.zeros(8, dtype=np.float32) if need_logits else None

        def forward_embeddings(self, vis_embs: np.ndarray, pos: int = 0, need_logits: bool = False):
            self.seen_vis_shape = vis_embs.shape
            return np.zeros(8, dtype=np.float32) if need_logits else None

    model = _StubModel()
    out = "".join(
        generate_with_image(
            model,
            "Describe image",
            raw_rgba,
            32,
            16,
            gguf_bytes,
            steps=1,
            tiling_strategy="internvl",
            tiling_kwargs={"max_num": 4, "use_thumbnail": True},
        )
    )
    assert out == "t3"
    assert model.seen_vis_shape == (12, 16)
