"""T3167: Unit & numerical-parity tests for Meta Muse Glimmer 1.5 Vision mmproj."""
from __future__ import annotations

import math
import struct
from typing import Any

import numpy as np
import pytest
from engine.mmproj import (
    PROJECTOR_REGISTRY,
    SUPPORTED_PROJECTORS,
    MuseGlimmerVision,
    generate_with_image,
    load_mmproj,
    validate_vision_capability,
)
from engine.mmproj_vision_base import (
    GGUF_BF16,
    GGUF_F32,
    GGUF_Q4_1,
    GGUF_Q8_0,
    gelu_erf,
    resolve_projector_type,
)

# Minimal GGUF writer helpers matching tests/test_mmproj_projectors.py
_GGUF_MAGIC = b"GGUF"
_GGUF_VERSION = 3
_TYPE_UINT32 = 4
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7
_TYPE_STRING = 8
_TYPE_ARRAY = 9


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_str(k: str, v: str) -> bytes:
    return _pack_str(k) + struct.pack("<I", _TYPE_STRING) + _pack_str(v)


def _pack_kv_u32(k: str, v: int) -> bytes:
    return _pack_str(k) + struct.pack("<II", _TYPE_UINT32, v)


def _pack_kv_f32(k: str, v: float) -> bytes:
    return _pack_str(k) + struct.pack("<If", _TYPE_FLOAT32, v)


def _pack_kv_bool(k: str, v: bool) -> bytes:
    return _pack_str(k) + struct.pack("<IB", _TYPE_BOOL, 1 if v else 0)


def _pack_kv_f32_arr(k: str, vals: list[float]) -> bytes:
    body = b"".join(struct.pack("<f", v) for v in vals)
    return _pack_str(k) + struct.pack("<IIQ", _TYPE_ARRAY, _TYPE_FLOAT32, len(vals)) + body


def _encode_bf16(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    bf16 = ((f32 >> 16) & 0xFFFF).astype("<u2")
    return bf16.tobytes()


def _encode_q8_0(arr: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for row in flat:
        amax = float(np.max(np.abs(row)))
        scale = amax / 127.0 if amax > 0 else 0.0
        out.extend(np.float16(scale).tobytes())
        if scale > 0:
            q = np.clip(np.round(row / scale), -127, 127).astype(np.int8)
        else:
            q = np.zeros(32, dtype=np.int8)
        out.extend(q.tobytes())
    return bytes(out)


def _encode_q4_1(arr: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for row in flat:
        lo = float(np.min(row))
        hi = float(np.max(row))
        scale = (hi - lo) / 15.0 if hi > lo else 0.0
        out.extend(np.float16(scale).tobytes())
        out.extend(np.float16(lo).tobytes())
        if scale > 0:
            q = np.clip(np.round((row - lo) / scale), 0, 15).astype(np.uint8)
        else:
            q = np.zeros(32, dtype=np.uint8)
        packed = (q[:16] | (q[16:] << 4)).astype(np.uint8)
        out.extend(packed.tobytes())
    return bytes(out)


def _build_gguf(kvs: list[bytes], tensors: list[tuple[str, tuple[int, ...], int, bytes]]) -> bytes:
    alignment = 32
    header = bytearray()
    header.extend(_GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", _GGUF_VERSION, len(tensors), len(kvs)))
    for kv in kvs:
        header.extend(kv)
    data = bytearray()
    for name, shape, ttype, raw in tensors:
        pad = (-len(data)) % alignment
        if pad:
            data.extend(b"\x00" * pad)
        offset = len(data)
        data.extend(raw)
        header.extend(_pack_str(name))
        header.extend(struct.pack("<I", len(shape)))
        for d in reversed(shape):
            header.extend(struct.pack("<Q", d))
        header.extend(struct.pack("<IQ", ttype, offset))
    hpad = (-len(header)) % alignment
    if hpad:
        header.extend(b"\x00" * hpad)
    return bytes(header) + bytes(data)


def _make_muse_glimmer_mmproj(
    *,
    projector_type: str = "muse-glimmer-1.5",
    use_vision_key: bool = True,
    n_layers: int = 5,
    embed_dim: int = 32,
    ffn_dim: int = 64,
    n_heads: int = 4,
    patch_size: int = 4,
    merge_size: int = 2,
    pos_side: int = 2,
    adapter_dim: int = 32,
    proj_dim: int = 40,
    quantized: bool = False,
    seed: int = 3167,
) -> bytes:
    rng = np.random.default_rng(seed)

    def _f32(shape: tuple[int, ...], scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def _pack(name: str, arr: np.ndarray, ttype: int = GGUF_F32) -> tuple[str, tuple[int, ...], int, bytes]:
        if ttype == GGUF_BF16:
            return (name, arr.shape, ttype, _encode_bf16(arr))
        if ttype == GGUF_Q8_0:
            return (name, arr.shape, ttype, _encode_q8_0(arr))
        if ttype == GGUF_Q4_1:
            return (name, arr.shape, ttype, _encode_q4_1(arr))
        return (name, arr.shape, GGUF_F32, np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    proj_key = "clip.vision.projector_type" if use_vision_key else "clip.projector_type"
    kvs = [
        _pack_kv_str("general.architecture", "clip"),
        _pack_kv_str("general.type", "mmproj"),
        _pack_kv_bool("clip.has_vision_encoder", True),
        _pack_kv_bool("clip.use_gelu", True),
        _pack_kv_str(proj_key, projector_type),
        _pack_kv_u32("clip.vision.block_count", n_layers),
        _pack_kv_u32("clip.vision.embedding_length", embed_dim),
        _pack_kv_u32("clip.vision.feed_forward_length", ffn_dim),
        _pack_kv_u32("clip.vision.attention.head_count", n_heads),
        _pack_kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5),
        _pack_kv_u32("clip.vision.patch_size", patch_size),
        _pack_kv_u32("clip.vision.spatial_merge_size", merge_size),
        _pack_kv_u32("clip.vision.image_size", patch_size * pos_side * 2),
        _pack_kv_f32_arr("clip.vision.image_mean", [0.5, 0.5, 0.5]),
        _pack_kv_f32_arr("clip.vision.image_std", [0.5, 0.5, 0.5]),
        _pack_kv_u32("clip.vision.projection_dim", proj_dim),
    ]

    q_attn = GGUF_Q4_1 if quantized else GGUF_F32
    q_v = GGUF_Q8_0 if quantized else GGUF_F32
    q_mm = GGUF_BF16 if quantized else GGUF_F32

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        _pack("v.patch_embd.weight", _f32((embed_dim, 3, patch_size, patch_size))),
        _pack("v.patch_embd.weight.1", _f32((embed_dim, 3, patch_size, patch_size))),
        _pack("v.position_embd.weight", _f32((pos_side * pos_side, embed_dim))),
        _pack("v.pre_ln.weight", np.ones((embed_dim,), dtype=np.float32)),
        _pack("v.pre_ln.bias", np.zeros((embed_dim,), dtype=np.float32)),
        _pack("v.post_ln.weight", np.ones((embed_dim,), dtype=np.float32)),
        _pack("v.post_ln.bias", np.zeros((embed_dim,), dtype=np.float32)),
    ]
    for i in range(n_layers):
        p = f"v.blk.{i}"
        tensors.extend(
            [
                _pack(f"{p}.ln1.weight", np.ones((embed_dim,), dtype=np.float32)),
                _pack(f"{p}.ln1.bias", np.zeros((embed_dim,), dtype=np.float32)),
                _pack(f"{p}.attn_q.weight", _f32((embed_dim, embed_dim)), q_attn),
                _pack(f"{p}.attn_q.bias", _f32((embed_dim,), 0.01)),
                _pack(f"{p}.attn_k.weight", _f32((embed_dim, embed_dim)), q_attn),
                _pack(f"{p}.attn_k.bias", _f32((embed_dim,), 0.01)),
                _pack(f"{p}.attn_v.weight", _f32((embed_dim, embed_dim)), q_v),
                _pack(f"{p}.attn_v.bias", _f32((embed_dim,), 0.01)),
                _pack(f"{p}.attn_out.weight", _f32((embed_dim, embed_dim)), q_attn),
                _pack(f"{p}.attn_out.bias", _f32((embed_dim,), 0.01)),
                _pack(f"{p}.ln2.weight", np.ones((embed_dim,), dtype=np.float32)),
                _pack(f"{p}.ln2.bias", np.zeros((embed_dim,), dtype=np.float32)),
                _pack(f"{p}.ffn_up.weight", _f32((ffn_dim, embed_dim)), q_attn),
                _pack(f"{p}.ffn_up.bias", _f32((ffn_dim,), 0.01)),
                _pack(f"{p}.ffn_down.weight", _f32((embed_dim, ffn_dim)), q_v),
                _pack(f"{p}.ffn_down.bias", _f32((embed_dim,), 0.01)),
            ]
        )
    merged_dim = embed_dim * merge_size * merge_size
    tensors.extend(
        [
            _pack("mm.0.weight", _f32((adapter_dim, merged_dim)), q_mm),
            _pack("mm.1.weight", _f32((adapter_dim, adapter_dim)), q_mm),
            _pack("mm.2.weight", _f32((proj_dim, adapter_dim)), q_mm),
        ]
    )
    return _build_gguf(kvs, tensors)


def test_muse_glimmer_projector_registry_and_metadata_fallback() -> None:
    assert "muse-glimmer" in SUPPORTED_PROJECTORS
    assert "muse-glimmer-1.5" in SUPPORTED_PROJECTORS
    assert PROJECTOR_REGISTRY["muse-glimmer"] is MuseGlimmerVision
    assert PROJECTOR_REGISTRY["muse-glimmer-1.5"] is MuseGlimmerVision

    assert resolve_projector_type({"clip.vision.projector_type": "muse-glimmer-1.5"}) == "muse-glimmer-1.5"
    assert (
        resolve_projector_type(
            {"clip.projector_type": "mlp", "clip.vision.projector_type": "muse-glimmer-1.5"}
        )
        == "mlp"
    )

    class _DummyModel:
        def forward_embeddings(self, *_a: Any, **_kw: Any) -> None:
            return None

    for proj in ("muse-glimmer", "muse-glimmer-1.5"):
        cap = validate_vision_capability(_DummyModel(), mmproj_bytes=b"ok", projector_type=proj)
        assert cap["supported"] is True


def test_gelu_erf_matches_math_erf() -> None:
    xs = np.linspace(-8.0, 8.0, 1025, dtype=np.float32)
    got = gelu_erf(xs)
    ref = np.array([0.5 * float(x) * (1.0 + math.erf(float(x) / math.sqrt(2.0))) for x in xs], dtype=np.float32)
    assert np.allclose(got, ref, atol=2e-6, rtol=1e-6)


@pytest.mark.parametrize("projector_type", ["muse-glimmer-1.5", "muse-glimmer"])
def test_muse_glimmer_mmproj_roundtrip_and_window_attention(projector_type: str) -> None:
    gguf = _make_muse_glimmer_mmproj(
        projector_type=projector_type,
        use_vision_key=True,
        n_layers=5,
        embed_dim=32,
        ffn_dim=64,
        n_heads=4,
        patch_size=4,
        merge_size=2,
        pos_side=2,  # window size = 2x2 patches, so 4x4 grid has 4 windows (2x2)
        adapter_dim=32,
        proj_dim=40,
    )
    vision = load_mmproj(gguf)
    assert isinstance(vision, MuseGlimmerVision)
    assert vision.projector_type == projector_type

    # 16x16 image -> gh=4, gw=4 (16 patches, 4 windows of 4 patches each) -> 2x2 = 4 output tokens
    rgb = np.linspace(0, 255, 16 * 16 * 3, dtype=np.float32).reshape(16, 16, 3)
    embs = vision.encode(rgb)
    assert embs.shape == (4, 40)
    assert embs.dtype == np.float32
    assert np.all(np.isfinite(embs))
    assert vision.last_profile["total_ms"] >= 0.0

    # Verify window schedule produces exact block-diagonal mask and 1-indexed RoPE positions
    sp_perm, inv_perm, pos_w, pos_h, sp_mask = vision._window_schedule(4, 4, 2)
    assert len(sp_perm) == 16
    assert np.array_equal(sp_perm[inv_perm], np.arange(16))
    assert pos_w.min() == 1 and pos_w.max() == 4
    assert pos_h.min() == 1 and pos_h.max() == 4
    # 4 blocks of 4x4 = 64 finite entries (0.0), rest -inf
    assert int(np.sum(np.isfinite(sp_mask))) == 4 * 4 * 4


def test_muse_glimmer_quantized_mmproj_q4_1_q8_0_bf16_parity() -> None:
    ref_bytes = _make_muse_glimmer_mmproj(quantized=False, seed=42)
    q_bytes = _make_muse_glimmer_mmproj(quantized=True, seed=42)
    v_ref = load_mmproj(ref_bytes)
    v_q = load_mmproj(q_bytes)
    rgb = np.linspace(0, 255, 16 * 16 * 3, dtype=np.float32).reshape(16, 16, 3)
    out_ref = v_ref.encode(rgb)
    out_q = v_q.encode(rgb)
    assert out_q.shape == out_ref.shape == (4, 40)
    assert np.all(np.isfinite(out_q))
    cos_sim = float(np.dot(out_ref.ravel(), out_q.ravel())) / (
        float(np.linalg.norm(out_ref.ravel())) * float(np.linalg.norm(out_q.ravel())) + 1e-12
    )
    assert cos_sim > 0.90


def test_muse_glimmer_channel_outer_pixel_shuffle_exact_layout() -> None:
    gguf = _make_muse_glimmer_mmproj(embed_dim=8, n_heads=2, ffn_dim=16, adapter_dim=32, proj_dim=32)
    vision = load_mmproj(gguf)
    assert isinstance(vision, MuseGlimmerVision)
    # Replace mm.0, mm.1, mm.2 with identity-like linear maps to inspect pixel-shuffle layout directly
    vision.tensors["mm.0.weight"] = np.eye(32, dtype=np.float32)
    vision.tensors["mm.1.weight"] = np.eye(32, dtype=np.float32)
    vision.tensors["mm.2.weight"] = np.eye(32, dtype=np.float32)
    vision._wt_cache.clear()

    # gh=2, gw=2, c=8 -> 1 output token of dim 32; out[0, c*4 + s] = x[s, c]
    x = np.arange(4 * 8, dtype=np.float32).reshape(4, 8)
    expected_shuffle = np.zeros((1, 32), dtype=np.float32)
    for c in range(8):
        for s in range(4):
            expected_shuffle[0, c * 4 + s] = x[s, c]
    expected = gelu_erf(gelu_erf(expected_shuffle))
    got = vision._project(x, 2, 2)
    assert np.allclose(got, expected, atol=1e-6)


def test_generate_with_image_uses_image_start_end_tokens() -> None:
    gguf = _make_muse_glimmer_mmproj(proj_dim=16)

    class _Tok:
        def encode(self, text: str, specials: tuple[str, ...] = ()) -> list[int]:
            mapping = {
                "<|image_start|>": [200090],
                "<|image_end|>": [200091],
                "Describe": [10],
            }
            if text in mapping:
                return mapping[text]
            # Vision start/end absent -> multi-token fallback
            return [1, 2]

        def decode(self, _prev: int, tok: int, _bos: int = 1) -> bytes:
            return f"t{tok}".encode()

    class _Sampler:
        def drawing(self, _sampling: Any, _rng: Any, _breakers: Any = ()) -> Any:
            return lambda _logits, _h, _w: 99

    class _Model:
        seq_len = 64
        bos = 200000
        eos = 99
        stop_tokens = (99,)
        specials = ("<|image_start|>", "<|image_end|>")
        tokenizer = _Tok()
        sampler = _Sampler()
        seen_tokens: list[int]
        seen_embs: list[tuple[int, int]]

        def __init__(self) -> None:
            self.seen_tokens = []
            self.seen_embs = []
            self.stats: dict[str, Any] = {}

        def forward(self, tok: int, _pos: int, need_logits: bool = True) -> np.ndarray:
            self.seen_tokens.append(tok)
            return np.zeros((100,), dtype=np.float32)

        def forward_embeddings(self, embs: np.ndarray, pos: int = 0, need_logits: bool = True) -> np.ndarray:
            self.seen_embs.append(embs.shape)
            return np.zeros((100,), dtype=np.float32)

    model = _Model()
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    list(generate_with_image(model, "Describe", rgba.tobytes(), 16, 16, gguf, steps=2))
    assert 200090 in model.seen_tokens
    assert 200091 in model.seen_tokens
    assert model.seen_embs == [(4, 16)]
