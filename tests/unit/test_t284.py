"""T284: Tests for Bonsai 2 27B mmproj GGUF vision encoder (qwen3vl_merger) and Llama.forward_embeddings."""
import struct

import numpy as np
from conftest import pack_checkpoint, pack_tokenizer, synthetic_weights, tiny_vocab
from engine.mmproj import GGUF_BF16, GGUF_F16, GGUF_F32, GGUF_Q8_0, generate_with_image, load_mmproj
from llm import Llama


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


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    flat = arr.astype(np.float32).reshape(-1, 32)
    out = bytearray()
    for block in flat:
        amax = float(np.max(np.abs(block)))
        scale = np.float16(amax / 127.0 if amax > 0 else 1.0)
        q = np.clip(np.round(block / float(scale)), -127, 127).astype(np.int8)
        out.extend(scale.tobytes())
        out.extend(q.tobytes())
    return bytes(out)


def _encode_bf16(arr: np.ndarray) -> bytes:
    u32 = arr.astype(np.float32).view(np.uint32)
    return (u32 >> 16).astype(np.uint16).tobytes()


def _make_mmproj_gguf(
    *,
    n_layers: int = 2,
    embed_dim: int = 32,
    n_heads: int = 4,
    ffn_dim: int = 64,
    patch_size: int = 4,
    merge_size: int = 2,
    proj_dim: int = 16,
    base_grid: int = 4,
    projector_type: str = "qwen3vl_merger",
) -> bytes:
    rng = np.random.default_rng(284)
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

    def add(name: str, shape: tuple[int, ...], ttype: int, arr: np.ndarray | None = None):
        data = rng.standard_normal(shape, dtype=np.float32) * 0.05 if arr is None else arr.astype(np.float32)
        if ttype == GGUF_F32:
            raw = data.tobytes()
        elif ttype == GGUF_F16:
            raw = data.astype(np.float16).tobytes()
        elif ttype == GGUF_BF16:
            raw = _encode_bf16(data)
        elif ttype == GGUF_Q8_0:
            raw = _quantize_q8_0(data)
        else:
            raise AssertionError(ttype)
        tensors.append((name, shape, ttype, raw))

    add("v.patch_embd.weight", (embed_dim, 3, patch_size, patch_size), GGUF_F32)
    add("v.patch_embd.weight.1", (embed_dim, 3, patch_size, patch_size), GGUF_BF16)
    add("v.patch_embd.bias", (embed_dim,), GGUF_F32)
    add("v.position_embd.weight", (base_grid * base_grid, embed_dim), GGUF_F32)
    for i in range(n_layers):
        p = f"v.blk.{i}"
        add(f"{p}.ln1.weight", (embed_dim,), GGUF_F32, np.ones(embed_dim))
        add(f"{p}.ln1.bias", (embed_dim,), GGUF_F32, np.zeros(embed_dim))
        add(f"{p}.attn_qkv.weight", (3 * embed_dim, embed_dim), GGUF_Q8_0)
        add(f"{p}.attn_qkv.bias", (3 * embed_dim,), GGUF_F32)
        add(f"{p}.attn_out.weight", (embed_dim, embed_dim), GGUF_Q8_0)
        add(f"{p}.attn_out.bias", (embed_dim,), GGUF_F32)
        add(f"{p}.ln2.weight", (embed_dim,), GGUF_F32, np.ones(embed_dim))
        add(f"{p}.ln2.bias", (embed_dim,), GGUF_F32, np.zeros(embed_dim))
        add(f"{p}.ffn_up.weight", (ffn_dim, embed_dim), GGUF_Q8_0)
        add(f"{p}.ffn_up.bias", (ffn_dim,), GGUF_F32)
        add(f"{p}.ffn_down.weight", (embed_dim, ffn_dim), GGUF_F16)
        add(f"{p}.ffn_down.bias", (embed_dim,), GGUF_F32)
    add("v.post_ln.weight", (embed_dim,), GGUF_F32, np.ones(embed_dim))
    add("v.post_ln.bias", (embed_dim,), GGUF_F32, np.zeros(embed_dim))
    merged = merge_size * merge_size * embed_dim
    add("mm.0.weight", (merged, merged), GGUF_Q8_0)
    add("mm.0.bias", (merged,), GGUF_F32)
    add("mm.2.weight", (proj_dim, merged), GGUF_Q8_0)
    add("mm.2.bias", (proj_dim,), GGUF_F32)

    header = bytearray()
    header.extend(b"GGUF")
    header.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for kv in kvs:
        header.extend(kv)

    offset = 0
    blob = bytearray()
    for name, shape, ttype, raw in tensors:
        # GGUF stores dimensions in reverse (ne0 fastest)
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


def test_mmproj_qwen3vl_encode_and_dtypes():
    gguf_bytes = _make_mmproj_gguf(proj_dim=16)
    vision = load_mmproj(gguf_bytes)
    assert vision.projector_type == "qwen3vl_merger"
    assert vision.projection_dim == 16
    assert vision.n_layers == 2

    img_a = np.zeros((16, 16, 3), dtype=np.uint8)
    img_b = np.full((16, 16, 3), 255, dtype=np.uint8)
    emb_a = vision.encode(img_a)
    emb_b = vision.encode(img_b)
    # 16x16 image with patch=4 -> 4x4=16 patches -> 2x2 merge -> 4 vision tokens
    assert emb_a.shape == (4, 16)
    assert emb_a.dtype == np.float32
    assert np.all(np.isfinite(emb_a))
    assert not np.allclose(emb_a, emb_b)

    # Rectangular image (20x12 -> snaps to 16x8 with factor=8 -> 4x2=8 patches -> 2 vision tokens)
    rect = np.linspace(0.0, 1.0, 20 * 10 * 3, dtype=np.float32).reshape(20, 10, 3)
    emb_rect = vision.encode(rect, max_size=32)
    assert emb_rect.shape == (2, 16)
    assert np.all(np.isfinite(emb_rect))


def test_llama_forward_embeddings_interleaved_with_tokens():
    dim = 16
    config, weights = synthetic_weights(dim=dim, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=32, vocab_size=320, seq_len=32)
    model = Llama(pack_checkpoint(config, weights), pack_tokenizer(tiny_vocab(config['vocab_size'])))
    vision = load_mmproj(_make_mmproj_gguf(proj_dim=dim))
    img = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    vis_embs = vision.encode(img)
    assert vis_embs.shape == (4, dim)

    # Interleave text token -> vision embeddings -> text token
    model.forward(1, 0, need_logits=False)
    logits_mid = model.forward_embeddings(vis_embs, pos=1, need_logits=True)
    assert logits_mid.shape == (320,)
    assert np.all(np.isfinite(logits_mid))

    logits_after = model.forward(2, 1 + len(vis_embs), need_logits=True)
    assert logits_after.shape == (320,)
    assert np.all(np.isfinite(logits_after))

    # Passing a token's own embedding matches standard token forward bit-for-bit
    ref = model.forward(3, 0, need_logits=True)
    emb_row = model.embedding(3)
    got = model.forward(0, 0, need_logits=True, embedding=emb_row)
    np.testing.assert_allclose(got, ref, rtol=0, atol=0)


def test_generate_with_image_streams_and_sets_stats():
    dim = 16
    config, weights = synthetic_weights(dim=dim, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=32, vocab_size=320, seq_len=32)
    model = Llama(pack_checkpoint(config, weights), pack_tokenizer(tiny_vocab(config['vocab_size'])))
    gguf_bytes = _make_mmproj_gguf(proj_dim=dim)
    rgba = np.full((16, 16, 4), 128, dtype=np.uint8).tobytes()
    pieces = list(generate_with_image(model, "hello", rgba, 16, 16, gguf_bytes, steps=4, temperature=0.0))
    assert isinstance(pieces, list)
    assert model.stats["prompt_tokens"] >= 5  # bos + prompt + 4 vision tokens
    assert model.stats["sampled"] <= 4
    assert model.stats["tokens"] == model.stats["prompt_tokens"] + model.stats["sampled"]
