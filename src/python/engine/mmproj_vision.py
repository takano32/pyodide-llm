"""T284 / T3073: Vision encoders (mmproj GGUF) for multimodal models.

Reads standalone mmproj GGUF files (F32, F16, BF16, Q8_0, and quantized GGUF types such as
Q4_0, Q4_1, Q5_0, Q5_1, Q2_K..Q6_K, IQ4_NL, IQ4_XS via ``convert.readers``), preprocesses
RGB images, runs pure-NumPy ViT/SigLIP + projector forward passes, and returns float32
vision embeddings ready to feed into ``Llama.forward_embeddings()``.
"""
from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from convert.gguf import gguf_read
from convert.readers import GGUF_TENSORS, SOURCES

from engine.image_tiling import (
    TiledImage,
    bilinear_resize,
    qwen2_vl_smart_resize,
    tile_image_for_projector,
)

# GGUF tensor type IDs commonly used in mmproj files
GGUF_F32 = 0
GGUF_F16 = 1
GGUF_Q4_0 = 2
GGUF_Q4_1 = 3
GGUF_Q5_0 = 6
GGUF_Q5_1 = 7
GGUF_Q8_0 = 8
GGUF_Q2_K = 10
GGUF_Q3_K = 11
GGUF_Q4_K = 12
GGUF_Q5_K = 13
GGUF_Q6_K = 14
GGUF_IQ4_NL = 20
GGUF_IQ4_XS = 23
GGUF_BF16 = 30

SUPPORTED_GGUF_TYPES = frozenset(GGUF_TENSORS.keys())


def _dequantize_q8_0(raw: memoryview, n_elements: int) -> np.ndarray:
    """Dequantize GGUF Q8_0 bytes into a 1D float32 array (kept for backward compatibility)."""
    if n_elements % 32 != 0:
        raise ValueError(f"Q8_0 element count must be a multiple of 32, got {n_elements}")
    return np.asarray(SOURCES["Q8_0"].read(raw[: (n_elements // 32) * 34]), dtype=np.float32)


def _read_tensor(buf: memoryview, data_offset: int, info: dict) -> np.ndarray:
    """Decode a GGUF tensor from ``buf`` to a contiguous float32 ndarray via ``convert.readers``."""
    ttype = int(info["type"])
    type_name = GGUF_TENSORS.get(ttype)
    if type_name is None:
        raise ValueError(f"Unsupported mmproj GGUF tensor type {ttype}")
    source = SOURCES[type_name]
    shape = tuple(int(d) for d in info["shape"])
    n_elements = int(math.prod(shape))
    if n_elements % source.values != 0:
        raise ValueError(
            f"{type_name} element count must be a multiple of {source.values}, got {n_elements}"
        )
    n_bytes = source.bytes(n_elements)
    start = data_offset + int(info["offset"])
    end = start + n_bytes
    if end > len(buf):
        raise ValueError(
            f"Truncated mmproj tensor ({type_name}): need {end} bytes, buffer has {len(buf)}"
        )
    raw = buf[start:end]
    arr = source.read(raw)
    if ttype == GGUF_F32:
        arr = np.array(arr, dtype=np.float32, copy=True)
    else:
        arr = np.asarray(arr, dtype=np.float32)
    return arr.reshape(shape)


def _layer_norm(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None,
    eps: float,
) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    out = ((x - mean) / np.sqrt(var + np.float32(eps))) * weight
    if bias is not None:
        out = out + bias
    return out


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    rms = np.sqrt((x * x).mean(axis=-1, keepdims=True) + np.float32(eps))
    return (x / rms) * weight


def _gelu(x: np.ndarray) -> np.ndarray:
    c = np.float32(math.sqrt(2.0 / math.pi))
    return np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c * (x + np.float32(0.044715) * (x * x * x))))


def _quick_gelu(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1.0) + np.exp(-np.clip(np.float32(1.702) * x, -80.0, 80.0)))


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1.0) + np.exp(-np.clip(x, -80.0, 80.0)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


_bilinear_resize = bilinear_resize


def _rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate((-x[..., half:], x[..., :half]), axis=-1)


def _pixel_unshuffle(x: np.ndarray, gh: int, gw: int, scale: int) -> np.ndarray:
    """Downsample spatial tokens (gh*gw, C) by ``scale`` via pixel unshuffle -> ((gh//s)*(gw//s), s*s*C)."""
    if scale <= 1:
        return x
    if gh % scale != 0 or gw % scale != 0:
        raise ValueError(f"Grid ({gh}, {gw}) must be divisible by scale={scale}")
    c = x.shape[-1]
    return (
        x.reshape(gh // scale, scale, gw // scale, scale, c)
        .transpose(0, 2, 1, 3, 4)
        .reshape((gh // scale) * (gw // scale), scale * scale * c)
    )


def _avg_pool_2d(x: np.ndarray, gh: int, gw: int, pool: int) -> np.ndarray:
    """2D average pooling on raster spatial tokens (gh*gw, C) -> ((gh//pool)*(gw//pool), C)."""
    if pool <= 1:
        return x
    if gh % pool != 0 or gw % pool != 0:
        raise ValueError(f"Grid ({gh}, {gw}) must be divisible by pool={pool}")
    c = x.shape[-1]
    return (
        x.reshape(gh // pool, pool, gw // pool, pool, c)
        .mean(axis=(1, 3))
        .reshape((gh // pool) * (gw // pool), c)
    )


class BaseVisionEncoder(ABC):
    """Abstract pure-NumPy ViT / SigLIP vision encoder + multimodal projector."""

    default_merge_size: int = 1
    default_image_size: int = 384
    default_rms_norm: bool = False
    default_tiling_strategy: str | None = None

    def __init__(self, meta: dict, tensors: dict[str, np.ndarray]):
        self.meta = meta
        self.tensors = tensors
        self.projector_type = str(meta.get("clip.projector_type", "qwen3vl_merger"))
        if self.projector_type not in SUPPORTED_PROJECTORS:
            raise ValueError(f"Unsupported clip.projector_type: {self.projector_type}")
        self.n_layers = int(meta["clip.vision.block_count"])
        self.embed_dim = int(meta["clip.vision.embedding_length"])
        self.n_heads = int(meta["clip.vision.attention.head_count"])
        self.head_dim = self.embed_dim // self.n_heads
        self.eps = float(meta.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
        self.patch_size = int(meta.get("clip.vision.patch_size", 16))
        self.merge_size = int(meta.get("clip.vision.spatial_merge_size", self.default_merge_size))
        self.projection_dim = int(meta["clip.vision.projection_dim"])
        self.image_size = int(meta.get("clip.vision.image_size", self.default_image_size))
        self.image_mean = np.asarray(meta.get("clip.vision.image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
        self.image_std = np.asarray(meta.get("clip.vision.image_std", [0.5, 0.5, 0.5]), dtype=np.float32)
        self.use_gelu = bool(meta.get("clip.use_gelu", True))
        self.use_silu = bool(meta.get("clip.use_silu", False))
        self.rope_theta = float(meta.get("clip.vision.rope.freq_base", 10000.0))
        self.min_pixels: int | None = (
            int(meta["clip.vision.min_pixels"]) if "clip.vision.min_pixels" in meta else None
        )
        self.max_pixels: int | None = (
            int(meta["clip.vision.max_pixels"]) if "clip.vision.max_pixels" in meta else None
        )
        self.last_profile: dict[str, float] = {}
        self.last_tiling: dict[str, Any] | None = None
        self._wt_cache: dict[str, np.ndarray] = {}

    def _wt(self, name: str) -> np.ndarray:
        """Return cached C-contiguous transposed 2D weight matrix to avoid per-call transpose copies."""
        cached = self._wt_cache.get(name)
        if cached is None:
            cached = np.ascontiguousarray(self.tensors[name].T)
            self._wt_cache[name] = cached
        return cached

    def _linear(self, x: np.ndarray, weight_key: str, bias_key: str | None = None) -> np.ndarray:
        y = x @ self._wt(weight_key)
        if bias_key is not None and bias_key in self.tensors:
            y = y + self.tensors[bias_key]
        return y

    def _norm(self, x: np.ndarray, prefix: str, *, rms: bool | None = None) -> np.ndarray:
        w_key = f"{prefix}.weight"
        if w_key not in self.tensors:
            return x
        b_key = f"{prefix}.bias"
        use_rms = self.default_rms_norm if rms is None else rms
        if use_rms or b_key not in self.tensors:
            if use_rms:
                return _rms_norm(x, self.tensors[w_key], self.eps)
            return _layer_norm(x, self.tensors[w_key], None, self.eps)
        return _layer_norm(x, self.tensors[w_key], self.tensors[b_key], self.eps)

    def _activation(self, x: np.ndarray) -> np.ndarray:
        if self.use_silu:
            return _silu(x)
        if self.use_gelu:
            return _gelu(x)
        return _quick_gelu(x)

    def _resize_and_normalize(self, rgb: np.ndarray, factor: int, max_size: int | None = None) -> tuple[np.ndarray, int, int]:
        arr = np.asarray(rgb, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected RGB image of shape (H, W, 3), got {arr.shape}")
        if arr.max() > 1.0:
            arr = arr / np.float32(255.0)
        limit = self.image_size if max_size is None else int(max_size)
        h, w = arr.shape[:2]
        if max(h, w) > limit:
            scale = limit / float(max(h, w))
            h, w = max(factor, int(round(h * scale))), max(factor, int(round(w * scale)))
        new_h = max(factor, int(round(h / factor)) * factor)
        new_w = max(factor, int(round(w / factor)) * factor)
        resized = _bilinear_resize(arr, new_h, new_w)
        normed = (resized - self.image_mean) / self.image_std
        return normed.transpose(2, 0, 1), new_h, new_w

    def preprocess(self, rgb: np.ndarray, max_size: int | None = None) -> tuple[np.ndarray, int, int]:
        """Resize RGB (H, W, 3) to multiples of patch_size * merge_size and extract raster-order patches."""
        factor = self.patch_size * max(1, self.merge_size)
        chw, new_h, new_w = self._resize_and_normalize(rgb, factor, max_size=max_size)
        p = self.patch_size
        gh, gw = new_h // p, new_w // p
        patches = (
            chw.reshape(3, gh, p, gw, p)
            .transpose(1, 3, 0, 2, 4)
            .reshape(gh * gw, 3 * p * p)
        )
        return patches.astype(np.float32, copy=False), gh, gw

    def _patch_embed(self, patches: np.ndarray) -> np.ndarray:
        t = self.tensors
        pw_t = self._wt_cache.get("__patch_embd__")
        if pw_t is None:
            pw = t["v.patch_embd.weight"]
            if "v.patch_embd.weight.1" in t:
                pw = pw + t["v.patch_embd.weight.1"]
            pw_t = np.ascontiguousarray(pw.reshape(self.embed_dim, -1).T)
            self._wt_cache["__patch_embd__"] = pw_t
        x = patches @ pw_t
        if "v.patch_embd.bias" in t:
            x = x + t["v.patch_embd.bias"]
        return x

    def _interpolate_pos_embed(self, gh: int, gw: int) -> np.ndarray:
        return self._interpolate_pos_embed_raster(gh, gw, has_cls="v.class_embd" in self.tensors)

    def _interpolate_pos_embed_raster(self, gh: int, gw: int, *, has_cls: bool = False) -> np.ndarray:
        pos_w = self.tensors["v.position_embd.weight"]
        cls_pos: np.ndarray | None = None
        spatial_pos = pos_w
        if has_cls and pos_w.shape[0] > 1:
            base_cand = int(round(math.sqrt(pos_w.shape[0] - 1)))
            if base_cand * base_cand == pos_w.shape[0] - 1:
                cls_pos = pos_w[:1]
                spatial_pos = pos_w[1:]
        base = int(round(math.sqrt(spatial_pos.shape[0])))
        grid = spatial_pos.reshape(base, base, self.embed_dim)
        interp = _bilinear_resize(grid, gh, gw).reshape(gh * gw, self.embed_dim)
        if cls_pos is not None:
            return np.concatenate([cls_pos, interp], axis=0)
        if has_cls:
            return np.concatenate([np.zeros((1, self.embed_dim), dtype=np.float32), interp], axis=0)
        return interp

    def _rope_2d_raster(self, gh: int, gw: int, *, has_cls: bool = False) -> tuple[np.ndarray, np.ndarray]:
        rows = np.arange(gh, dtype=np.float32)[:, None]
        cols = np.arange(gw, dtype=np.float32)[None, :]
        row_ids = np.broadcast_to(rows, (gh, gw)).reshape(-1)
        col_ids = np.broadcast_to(cols, (gh, gw)).reshape(-1)
        rot_dim = self.head_dim // 2
        inv_freq = np.float32(1.0) / (
            np.float32(self.rope_theta) ** (np.arange(0, rot_dim, 2, dtype=np.float32) / np.float32(rot_dim))
        )
        freqs = np.concatenate([np.outer(row_ids, inv_freq), np.outer(col_ids, inv_freq)], axis=-1)
        emb = np.concatenate([freqs, freqs], axis=-1).astype(np.float32)
        cos = np.cos(emb)
        sin = np.sin(emb)
        if has_cls:
            cos = np.concatenate([np.ones((1, self.head_dim), dtype=np.float32), cos], axis=0)
            sin = np.concatenate([np.zeros((1, self.head_dim), dtype=np.float32), sin], axis=0)
        return cos, sin

    def _vit_attention(
        self,
        h: np.ndarray,
        p: str,
        cos: np.ndarray | None = None,
        sin: np.ndarray | None = None,
    ) -> np.ndarray:
        n = h.shape[0]
        scale = np.float32(1.0 / math.sqrt(self.head_dim))
        t = self.tensors
        if f"{p}.attn_qkv.weight" in t:
            qkv = self._linear(h, f"{p}.attn_qkv.weight", f"{p}.attn_qkv.bias")
            qkv = qkv.reshape(n, 3, self.n_heads, self.head_dim).transpose(1, 2, 0, 3)
            q, k, v = qkv[0], qkv[1], qkv[2]
        else:
            q = self._linear(h, f"{p}.attn_q.weight", f"{p}.attn_q.bias").reshape(n, self.n_heads, self.head_dim).transpose(1, 0, 2)
            k = self._linear(h, f"{p}.attn_k.weight", f"{p}.attn_k.bias").reshape(n, self.n_heads, self.head_dim).transpose(1, 0, 2)
            v = self._linear(h, f"{p}.attn_v.weight", f"{p}.attn_v.bias").reshape(n, self.n_heads, self.head_dim).transpose(1, 0, 2)
        if cos is not None and sin is not None:
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
        att = _softmax((q @ k.transpose(0, 2, 1)) * scale, axis=-1)
        out = (att @ v).transpose(1, 0, 2).reshape(n, self.embed_dim)
        return self._linear(out, f"{p}.attn_out.weight", f"{p}.attn_out.bias")

    def _vit_ffn(self, h: np.ndarray, p: str) -> np.ndarray:
        t = self.tensors
        if f"{p}.ffn_gate.weight" in t:
            gate = _silu(self._linear(h, f"{p}.ffn_gate.weight", f"{p}.ffn_gate.bias"))
            up = self._linear(h, f"{p}.ffn_up.weight", f"{p}.ffn_up.bias")
            return self._linear(gate * up, f"{p}.ffn_down.weight", f"{p}.ffn_down.bias")
        ffn = self._activation(self._linear(h, f"{p}.ffn_up.weight", f"{p}.ffn_up.bias"))
        return self._linear(ffn, f"{p}.ffn_down.weight", f"{p}.ffn_down.bias")

    def _run_vit_blocks(
        self,
        x: np.ndarray,
        *,
        cos: np.ndarray | None = None,
        sin: np.ndarray | None = None,
        rms_norm: bool | None = None,
        on_progress=None,
        should_cancel=None,
    ) -> tuple[np.ndarray, float, float]:
        attn_sec = 0.0
        ffn_sec = 0.0
        t = self.tensors
        for i in range(self.n_layers):
            if should_cancel is not None and should_cancel():
                raise InterruptedError("Vision encoding cancelled.")
            p = f"v.blk.{i}"
            ta0 = time.perf_counter()
            h = self._norm(x, f"{p}.ln1", rms=rms_norm)
            attn_out = self._vit_attention(h, p, cos=cos, sin=sin)
            if f"{p}.ls1" in t:
                attn_out = attn_out * t[f"{p}.ls1"]
            x = x + attn_out
            ta1 = time.perf_counter()
            attn_sec += ta1 - ta0

            h2 = self._norm(x, f"{p}.ln2", rms=rms_norm)
            ffn_out = self._vit_ffn(h2, p)
            if f"{p}.ls2" in t:
                ffn_out = ffn_out * t[f"{p}.ls2"]
            x = x + ffn_out
            ffn_sec += time.perf_counter() - ta1
            if on_progress is not None:
                on_progress(i + 1, self.n_layers)
        return x, attn_sec, ffn_sec

    def _run_mlp_projector(self, x: np.ndarray) -> np.ndarray:
        """Run a 1- or 2-layer projector MLP supporting both (mm.0, mm.2) and (LN mm.0, mm.1, mm.3) layouts."""
        t = self.tensors
        if "mm.input_norm.weight" in t:
            x = self._norm(x, "mm.input_norm")
        if "mm.0.weight" in t and t["mm.0.weight"].ndim == 1:
            x = self._norm(x, "mm.0")
            if "mm.3.weight" in t:
                hidden = _gelu(self._linear(x, "mm.1.weight", "mm.1.bias"))
                return self._linear(hidden, "mm.3.weight", "mm.3.bias").astype(np.float32, copy=False)
            return self._linear(x, "mm.1.weight", "mm.1.bias").astype(np.float32, copy=False)
        if "mm.0.weight" in t and "mm.2.weight" in t:
            hidden = _gelu(self._linear(x, "mm.0.weight", "mm.0.bias"))
            return self._linear(hidden, "mm.2.weight", "mm.2.bias").astype(np.float32, copy=False)
        if "mm.1.weight" in t and "mm.3.weight" in t:
            hidden = _gelu(self._linear(x, "mm.1.weight", "mm.1.bias"))
            return self._linear(hidden, "mm.3.weight", "mm.3.bias").astype(np.float32, copy=False)
        if "mm.0.weight" in t:
            return self._linear(x, "mm.0.weight", "mm.0.bias").astype(np.float32, copy=False)
        raise ValueError(f"Missing projector weights for projector_type={self.projector_type!r}")

    @abstractmethod
    def _project(self, x: np.ndarray, gh: int, gw: int) -> np.ndarray:
        """Project post-ViT spatial tokens ``(gh * gw, embed_dim)`` into LM embedding space."""

    def _uses_rope(self) -> bool:
        return False

    def tile_image(
        self,
        rgb: np.ndarray,
        *,
        strategy: str | None = None,
        tile_size: int | None = None,
        **tiling_kwargs: Any,
    ) -> TiledImage:
        """Dynamically tile an RGB/RGBA image using ``engine.image_tiling``."""
        eff_strategy = self.default_tiling_strategy if strategy is None else strategy
        if eff_strategy is None:
            raise ValueError(
                f"No default tiling strategy for projector_type={self.projector_type!r}; "
                "pass tiling_strategy explicitly."
            )
        eff_tile_size = self.image_size if tile_size is None else int(tile_size)
        return tile_image_for_projector(rgb, eff_strategy, tile_size=eff_tile_size, **tiling_kwargs)

    def _encode_single(
        self,
        rgb: np.ndarray,
        max_size: int | None = None,
        *,
        on_progress=None,
        should_cancel=None,
    ) -> np.ndarray:
        t_start = time.perf_counter()
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Vision encoding cancelled.")
        patches, gh, gw = self.preprocess(rgb, max_size=max_size)
        t_pre = time.perf_counter()

        x = self._patch_embed(patches)
        has_cls = "v.class_embd" in self.tensors
        if has_cls:
            cls = self.tensors["v.class_embd"].reshape(1, self.embed_dim)
            x = np.concatenate([cls, x], axis=0)
        if "v.position_embd.weight" in self.tensors:
            x = x + self._interpolate_pos_embed_raster(gh, gw, has_cls=has_cls)
        if "v.pre_ln.weight" in self.tensors:
            x = self._norm(x, "v.pre_ln")
        t_patch = time.perf_counter()

        cos = sin = None
        if self._uses_rope():
            cos_2d, sin_2d = self._rope_2d_raster(gh, gw, has_cls=has_cls)
            cos = cos_2d[None, :, :]
            sin = sin_2d[None, :, :]
        t_rope = time.perf_counter()

        x, attn_sec, ffn_sec = self._run_vit_blocks(
            x,
            cos=cos,
            sin=sin,
            on_progress=on_progress,
            should_cancel=should_cancel,
        )

        tm0 = time.perf_counter()
        if "v.post_ln.weight" in self.tensors:
            x = self._norm(x, "v.post_ln")
        if has_cls:
            x = x[1:]
        result = self._project(x, gh, gw).astype(np.float32, copy=False)
        t_end = time.perf_counter()
        self.last_profile = {
            "preprocess_ms": (t_pre - t_start) * 1000.0,
            "patch_embed_ms": (t_patch - t_pre) * 1000.0,
            "rope_ms": (t_rope - t_patch) * 1000.0,
            "attention_ms": attn_sec * 1000.0,
            "ffn_ms": ffn_sec * 1000.0,
            "merger_ms": (t_end - tm0) * 1000.0,
            "total_ms": (t_end - t_start) * 1000.0,
        }
        return result

    def _encode_tiled(
        self,
        rgb: np.ndarray,
        *,
        max_size: int | None = None,
        tiling_strategy: str | None = None,
        tiling_kwargs: dict[str, Any] | None = None,
        on_progress=None,
        should_cancel=None,
    ) -> np.ndarray:
        t_start = time.perf_counter()
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Vision encoding cancelled.")
        eff_strategy = self.default_tiling_strategy if tiling_strategy is None else tiling_strategy
        eff_tile_size = self.image_size if max_size is None else int(max_size)
        tiled = self.tile_image(
            rgb,
            strategy=eff_strategy,
            tile_size=eff_tile_size,
            **(tiling_kwargs or {}),
        )
        n_tiles = int(tiled.tiles.shape[0])
        total_steps = n_tiles * self.n_layers
        tile_embs: list[np.ndarray] = []
        token_counts: list[int] = []
        agg_profile: dict[str, float] = {
            "preprocess_ms": 0.0,
            "patch_embed_ms": 0.0,
            "rope_ms": 0.0,
            "attention_ms": 0.0,
            "ffn_ms": 0.0,
            "merger_ms": 0.0,
            "total_ms": 0.0,
        }

        for idx in range(n_tiles):
            if should_cancel is not None and should_cancel():
                raise InterruptedError("Vision encoding cancelled.")
            tile_rgb = tiled.tiles[idx][..., :3]
            tile_progress = (
                (lambda done, _tot, base=idx * self.n_layers: on_progress(base + done, total_steps))
                if on_progress is not None
                else None
            )
            emb = self._encode_single(
                tile_rgb,
                max_size=eff_tile_size,
                on_progress=tile_progress,
                should_cancel=should_cancel,
            )
            tile_embs.append(emb)
            token_counts.append(int(emb.shape[0]))
            for k in agg_profile:
                agg_profile[k] += self.last_profile.get(k, 0.0)

        agg_profile["total_ms"] = (time.perf_counter() - t_start) * 1000.0
        self.last_profile = agg_profile
        self.last_tiling = {
            "strategy": eff_strategy,
            "grid": tiled.grid,
            "num_tiles": n_tiles,
            "has_global": tiled.has_global,
            "tokens_per_tile": token_counts,
        }
        return np.ascontiguousarray(np.concatenate(tile_embs, axis=0), dtype=np.float32)

    def encode(
        self,
        rgb: np.ndarray,
        max_size: int | None = None,
        *,
        on_progress=None,
        should_cancel=None,
        dynamic_tiling: bool = False,
        tiling_strategy: str | None = None,
        tiling_kwargs: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Encode an RGB image (H, W, 3) into projected vision embeddings of shape (num_tokens, projection_dim)."""
        if dynamic_tiling or tiling_strategy is not None:
            return self._encode_tiled(
                rgb,
                max_size=max_size,
                tiling_strategy=tiling_strategy,
                tiling_kwargs=tiling_kwargs,
                on_progress=on_progress,
                should_cancel=should_cancel,
            )
        self.last_tiling = None
        return self._encode_single(
            rgb,
            max_size=max_size,
            on_progress=on_progress,
            should_cancel=should_cancel,
        )


class Qwen3VLVision(BaseVisionEncoder):
    """NumPy implementation of the Qwen2-VL / Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL / Qwen4-VL vision tower."""

    default_merge_size: int = 2
    default_image_size: int = 768

    def _resize_and_normalize(
        self,
        rgb: np.ndarray,
        factor: int,
        max_size: int | None = None,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
    ) -> tuple[np.ndarray, int, int]:
        arr = np.asarray(rgb, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected RGB image of shape (H, W, 3), got {arr.shape}")
        if arr.max() > 1.0:
            arr = arr / np.float32(255.0)
        limit = self.image_size if max_size is None else int(max_size)
        eff_min_px = (
            int(min_pixels)
            if min_pixels is not None
            else (self.min_pixels if self.min_pixels is not None else factor * factor)
        )
        eff_max_px = (
            int(max_pixels)
            if max_pixels is not None
            else (self.max_pixels if self.max_pixels is not None else max(eff_min_px, limit * limit))
        )
        new_h, new_w = qwen2_vl_smart_resize(
            arr.shape[0],
            arr.shape[1],
            factor=factor,
            min_pixels=eff_min_px,
            max_pixels=eff_max_px,
        )
        resized = bilinear_resize(arr, new_h, new_w)
        normed = (resized - self.image_mean) / self.image_std
        return normed.transpose(2, 0, 1), new_h, new_w

    def preprocess(
        self,
        rgb: np.ndarray,
        max_size: int | None = None,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
    ) -> tuple[np.ndarray, int, int]:
        """Smart-resize RGB (H, W, 3) to multiples of patch_size * merge_size and extract merged-order patches.

        Returns (patches[N, 3 * patch_size * patch_size], grid_h, grid_w).
        """
        factor = self.patch_size * self.merge_size
        chw, new_h, new_w = self._resize_and_normalize(
            rgb,
            factor,
            max_size=max_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        p, m = self.patch_size, self.merge_size
        gh, gw = new_h // p, new_w // p
        # Spatial 2x2 merged ordering: (gh//m, gw//m, m, m, 3, p, p) -> (gh*gw, 3*p*p)
        patches = (
            chw.reshape(3, gh // m, m, p, gw // m, m, p)
            .transpose(1, 4, 2, 5, 0, 3, 6)
            .reshape(gh * gw, 3 * p * p)
        )
        return patches.astype(np.float32, copy=False), gh, gw

    def _project(self, x: np.ndarray, gh: int, gw: int) -> np.ndarray:
        n = x.shape[0]
        merged = x.reshape(n // (self.merge_size * self.merge_size), -1)
        return self._run_mlp_projector(merged)

    def _interpolate_pos_embed(self, gh: int, gw: int) -> np.ndarray:
        pos_w = self.tensors["v.position_embd.weight"]  # (base*base, embed_dim)
        base = int(round(math.sqrt(pos_w.shape[0])))
        grid = pos_w.reshape(base, base, self.embed_dim)
        interp = _bilinear_resize(grid, gh, gw)  # (gh, gw, embed_dim)
        m = self.merge_size
        return (
            interp.reshape(gh // m, m, gw // m, m, self.embed_dim)
            .transpose(0, 2, 1, 3, 4)
            .reshape(gh * gw, self.embed_dim)
        )

    def _rope_2d(self, gh: int, gw: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
        m = self.merge_size
        rows = np.arange(gh, dtype=np.float32)[:, None]
        cols = np.arange(gw, dtype=np.float32)[None, :]
        row_grid = np.broadcast_to(rows, (gh, gw))
        col_grid = np.broadcast_to(cols, (gh, gw))
        row_ids = row_grid.reshape(gh // m, m, gw // m, m).transpose(0, 2, 1, 3).reshape(-1)
        col_ids = col_grid.reshape(gh // m, m, gw // m, m).transpose(0, 2, 1, 3).reshape(-1)
        rot_dim = self.head_dim // 2
        inv_freq = np.float32(1.0) / (
            np.float32(theta) ** (np.arange(0, rot_dim, 2, dtype=np.float32) / np.float32(rot_dim))
        )
        freqs = np.concatenate([np.outer(row_ids, inv_freq), np.outer(col_ids, inv_freq)], axis=-1)
        emb = np.concatenate([freqs, freqs], axis=-1).astype(np.float32)
        return np.cos(emb), np.sin(emb)

    def _encode_single(
        self,
        rgb: np.ndarray,
        max_size: int | None = None,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        on_progress=None,
        should_cancel=None,
    ) -> np.ndarray:
        t_start = time.perf_counter()
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Vision encoding cancelled.")
        patches, gh, gw = self.preprocess(
            rgb,
            max_size=max_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        t_pre = time.perf_counter()

        x = self._patch_embed(patches)
        if "v.position_embd.weight" in self.tensors:
            x = x + self._interpolate_pos_embed(gh, gw)
        t_patch = time.perf_counter()

        cos, sin = self._rope_2d(gh, gw, theta=self.rope_theta)
        cos = cos[None, :, :]  # (1, N, head_dim)
        sin = sin[None, :, :]
        t_rope = time.perf_counter()

        use_rms = self.projector_type == "qwen2.5vl_merger" and "v.blk.0.ln1.bias" not in self.tensors
        x, attn_sec, ffn_sec = self._run_vit_blocks(
            x,
            cos=cos,
            sin=sin,
            rms_norm=use_rms,
            on_progress=on_progress,
            should_cancel=should_cancel,
        )

        tm0 = time.perf_counter()
        x = self._norm(x, "v.post_ln", rms=use_rms)
        result = self._project(x, gh, gw).astype(np.float32, copy=False)
        t_end = time.perf_counter()
        self.last_profile = {
            "preprocess_ms": (t_pre - t_start) * 1000.0,
            "patch_embed_ms": (t_patch - t_pre) * 1000.0,
            "rope_ms": (t_rope - t_patch) * 1000.0,
            "attention_ms": attn_sec * 1000.0,
            "ffn_ms": ffn_sec * 1000.0,
            "merger_ms": (t_end - tm0) * 1000.0,
            "total_ms": (t_end - t_start) * 1000.0,
        }
        return result

    def encode(
        self,
        rgb: np.ndarray,
        max_size: int | None = None,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        on_progress=None,
        should_cancel=None,
        dynamic_tiling: bool = False,
        tiling_strategy: str | None = None,
        tiling_kwargs: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Encode an RGB image (H, W, 3) into projected vision embeddings of shape (num_tokens, projection_dim)."""
        if dynamic_tiling or tiling_strategy is not None:
            return self._encode_tiled(
                rgb,
                max_size=max_size,
                tiling_strategy=tiling_strategy,
                tiling_kwargs=tiling_kwargs,
                on_progress=on_progress,
                should_cancel=should_cancel,
            )
        self.last_tiling = None
        return self._encode_single(
            rgb,
            max_size=max_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            on_progress=on_progress,
            should_cancel=should_cancel,
        )


class MLPVision(BaseVisionEncoder):
    """Standard ViT / CLIP / Granite Vision encoder with 1- or 2-layer MLP projector."""

    default_merge_size: int = 1
    default_image_size: int = 336
    default_tiling_strategy: str | None = "llava_next"

    def _project(self, x: np.ndarray, gh: int, gw: int) -> np.ndarray:
        if self.merge_size > 1:
            x = _pixel_unshuffle(x, gh, gw, self.merge_size)
        return self._run_mlp_projector(x)


class GemmaVision(BaseVisionEncoder):
    """Gemma 3 / Gemma 4 SigLIP vision tower with 2D AvgPool + soft-token RMSNorm + linear projection."""

    default_merge_size: int = 4
    default_image_size: int = 896
    default_tiling_strategy: str | None = "gemma3"

    def _project(self, x: np.ndarray, gh: int, gw: int) -> np.ndarray:
        pooled = _avg_pool_2d(x, gh, gw, self.merge_size)
        t = self.tensors
        if "mm.soft_emb_norm.weight" in t:
            pooled = _rms_norm(pooled, t["mm.soft_emb_norm.weight"], self.eps)
        if "mm.input_projection.weight" in t:
            return self._linear(pooled, "mm.input_projection.weight", "mm.input_projection.bias")
        return self._run_mlp_projector(pooled)


class PixtralVision(BaseVisionEncoder):
    """Mistral / Pixtral 2D-RoPE ViT with optional spatial patch merger and GELU MLP."""

    default_merge_size: int = 2
    default_image_size: int = 1024
    default_rms_norm: bool = True

    def _uses_rope(self) -> bool:
        return True

    def _project(self, x: np.ndarray, gh: int, gw: int) -> np.ndarray:
        t = self.tensors
        if "mm.input_norm.weight" in t:
            x = _rms_norm(x, t["mm.input_norm.weight"], self.eps)
        if self.merge_size > 1:
            x = _pixel_unshuffle(x, gh, gw, self.merge_size)
        if "mm.patch_merger.weight" in t:
            x = self._linear(x, "mm.patch_merger.weight", "mm.patch_merger.bias")
        return self._run_mlp_projector(x)


class LFMVision(BaseVisionEncoder):
    """LFM2-VL / LFM3-VL SigLIP vision tower with pixel-unshuffle + LayerNorm + MLP projector."""

    default_merge_size: int = 2
    default_image_size: int = 512

    def _project(self, x: np.ndarray, gh: int, gw: int) -> np.ndarray:
        unshuffled = _pixel_unshuffle(x, gh, gw, self.merge_size)
        return self._run_mlp_projector(unshuffled)


class InternVLVision(BaseVisionEncoder):
    """InternVL ViT vision tower with pixel-unshuffle + LayerNorm + GELU MLP projector."""

    default_merge_size: int = 2
    default_image_size: int = 448
    default_tiling_strategy: str | None = "internvl"

    def _project(self, x: np.ndarray, gh: int, gw: int) -> np.ndarray:
        unshuffled = _pixel_unshuffle(x, gh, gw, self.merge_size)
        return self._run_mlp_projector(unshuffled)


class Llama4Vision(BaseVisionEncoder):
    """Llama 4 2D-RoPE ViT with pixel-unshuffle + adapter MLP + multimodal projection."""

    default_merge_size: int = 2
    default_image_size: int = 336

    def _uses_rope(self) -> bool:
        return True

    def _project(self, x: np.ndarray, gh: int, gw: int) -> np.ndarray:
        t = self.tensors
        unshuffled = _pixel_unshuffle(x, gh, gw, self.merge_size)
        out = self._run_mlp_projector(unshuffled)
        if "mm.model.weight" in t:
            out = self._linear(out, "mm.model.weight", "mm.model.bias")
        elif "mm.proj.weight" in t:
            out = self._linear(out, "mm.proj.weight", "mm.proj.bias")
        return out


class Phi4Vision(BaseVisionEncoder):
    """Phi-4 Multimodal SigLIP vision tower with 2x2 spatial concatenation + 2-layer GELU MLP."""

    default_merge_size: int = 2
    default_image_size: int = 448
    default_tiling_strategy: str | None = "phi4_multimodal"

    def _project(self, x: np.ndarray, gh: int, gw: int) -> np.ndarray:
        merged = _pixel_unshuffle(x, gh, gw, self.merge_size)
        return self._run_mlp_projector(merged)


class ResamplerVision(BaseVisionEncoder):
    """ViT vision tower with Perceiver / cross-attention resampler projector."""

    default_merge_size: int = 1
    default_image_size: int = 448

    def _project(self, x: np.ndarray, gh: int, gw: int) -> np.ndarray:
        t = self.tensors
        if "mm.query" not in t:
            raise ValueError("Resampler projector requires 'mm.query' tensor")
        queries = t["mm.query"]
        if queries.ndim == 3:
            queries = queries.reshape(-1, queries.shape[-1])
        q_dim = queries.shape[-1]
        n_queries = queries.shape[0]
        kv = self._linear(x, "mm.kv_proj.weight", "mm.kv_proj.bias") if "mm.kv_proj.weight" in t else x
        q_in = self._norm(queries, "mm.ln_q")
        kv_in = self._norm(kv, "mm.ln_kv")

        r_heads = int(self.meta.get("clip.vision.resampler.head_count", self.n_heads))
        r_head_dim = q_dim // r_heads
        scale = np.float32(1.0 / math.sqrt(r_head_dim))

        q_proj = self._linear(q_in, "mm.attn_q.weight", "mm.attn_q.bias") if "mm.attn_q.weight" in t else q_in
        k_proj = self._linear(kv_in, "mm.attn_k.weight", "mm.attn_k.bias") if "mm.attn_k.weight" in t else kv_in
        v_proj = self._linear(kv_in, "mm.attn_v.weight", "mm.attn_v.bias") if "mm.attn_v.weight" in t else kv_in

        q = q_proj.reshape(n_queries, r_heads, r_head_dim).transpose(1, 0, 2)
        k = k_proj.reshape(kv_in.shape[0], r_heads, r_head_dim).transpose(1, 0, 2)
        v = v_proj.reshape(kv_in.shape[0], r_heads, r_head_dim).transpose(1, 0, 2)

        att = _softmax((q @ k.transpose(0, 2, 1)) * scale, axis=-1)
        out = (att @ v).transpose(1, 0, 2).reshape(n_queries, q_dim)
        if "mm.attn_out.weight" in t:
            out = self._linear(out, "mm.attn_out.weight", "mm.attn_out.bias")
        out = self._norm(out, "mm.ln_post")
        if "mm.proj.weight" in t:
            out = self._linear(out, "mm.proj.weight", "mm.proj.bias")
        elif "mm.0.weight" in t:
            out = self._run_mlp_projector(out)
        return out


PROJECTOR_REGISTRY: dict[str, type[BaseVisionEncoder]] = {
    # Existing Qwen-VL spatial merger family
    "qwen3vl_merger": Qwen3VLVision,
    "qwen35vl_merger": Qwen3VLVision,
    "qwen4vl_merger": Qwen3VLVision,
    "qwen4exp_merger": Qwen3VLVision,
    # Qwen2-VL / Qwen2.5-VL spatial merger family
    "qwen2vl_merger": Qwen3VLVision,
    "qwen2.5vl_merger": Qwen3VLVision,
    # LLaVA / CLIP / Granite Vision MLP
    "mlp": MLPVision,
    # Gemma 3 / Gemma 4 SigLIP + AvgPool / soft-tokens
    "gemma3": GemmaVision,
    "gemma4": GemmaVision,
    # Mistral / Pixtral patch merger
    "pixtral": PixtralVision,
    # LFM-VL pixel-unshuffle + MLP
    "lfm2": LFMVision,
    "lfm3": LFMVision,
    # InternVL pixel-unshuffle + LN + MLP
    "internvl": InternVLVision,
    # Llama 4 ViT + pixel-unshuffle + adapter MLP
    "llama4": Llama4Vision,
    # Phi-4 Multimodal SigLIP + spatial merge + MLP
    "phi4": Phi4Vision,
    # Perceiver / cross-attention resampler
    "resampler": ResamplerVision,
}

SUPPORTED_PROJECTORS = frozenset(PROJECTOR_REGISTRY.keys())


def load_mmproj(source: str | Path | bytes | bytearray | memoryview) -> BaseVisionEncoder:
    """Load an mmproj GGUF file from a path or raw bytes and dispatch via PROJECTOR_REGISTRY."""
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    view = memoryview(raw)
    meta, tensor_infos, data_offset = gguf_read(raw)
    projector_type = str(meta.get("clip.projector_type", "qwen3vl_merger"))
    cls = PROJECTOR_REGISTRY.get(projector_type)
    if cls is None:
        raise ValueError(f"Unsupported clip.projector_type: {projector_type}")
    tensors = {name: _read_tensor(view, data_offset, info) for name, info in tensor_infos.items()}
    return cls(meta, tensors)


_VISION_CACHE: tuple[tuple[int, bytes, bytes], BaseVisionEncoder] | None = None


def clear_vision_cache() -> None:
    """Drop the cached vision encoder so its weights can be reclaimed."""
    global _VISION_CACHE
    _VISION_CACHE = None


def _cached_mmproj(mmproj_bytes: bytes | bytearray | memoryview) -> BaseVisionEncoder:
    global _VISION_CACHE
    view = memoryview(mmproj_bytes)
    key = (len(view), bytes(view[:64]), bytes(view[-64:]))
    if _VISION_CACHE is not None and _VISION_CACHE[0] == key:
        return _VISION_CACHE[1]
    vision = load_mmproj(view)
    _VISION_CACHE = (key, vision)
    return vision


def format_multi_image_batch(
    images: Sequence[np.ndarray],
    *,
    max_images: int = 8,
    allow_rgba: bool = True,
) -> list[np.ndarray]:
    """Validate and normalize a batch of RGB/RGBA images into contiguous float32 (H, W, 3) arrays."""
    if isinstance(images, (str, bytes, bytearray)) or not isinstance(images, Sequence):
        raise TypeError(f"images must be a sequence of image arrays, got {type(images).__name__}")
    if not images:
        raise ValueError("Expected at least one image in batch")
    if isinstance(max_images, bool) or not isinstance(max_images, int) or max_images < 1:
        raise ValueError(f"max_images must be a positive int, got {max_images!r}")
    if len(images) > max_images:
        raise ValueError(f"Image batch size {len(images)} exceeds max_images ({max_images})")

    formatted: list[np.ndarray] = []
    allowed_channels = (3, 4) if allow_rgba else (3,)
    for idx, img in enumerate(images):
        arr = np.asarray(img)
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
            raise TypeError(f"images[{idx}] must be a numeric array, got dtype {arr.dtype}")
        if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] not in allowed_channels:
            expected_c = "3|4" if allow_rgba else "3"
            raise ValueError(
                f"images[{idx}] must have shape (H, W, {expected_c}) with positive H, W; got {arr.shape}"
            )
        rgb = arr[..., :3].astype(np.float32, copy=False)
        if not np.all(np.isfinite(rgb)):
            raise ValueError(f"images[{idx}] contains non-finite values (NaN or Inf)")
        formatted.append(np.ascontiguousarray(rgb, dtype=np.float32))
    return formatted


def encode_multi_image_batch(
    vision: Any,
    images: Sequence[np.ndarray],
    *,
    max_images: int = 8,
    max_size: int | None = None,
    allow_rgba: bool = True,
    on_progress: Callable[[int, int], Any] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Encode a batch of images via ``vision.encode`` and return concatenated embeddings + per-image offsets."""
    if not callable(getattr(vision, "encode", None)):
        raise TypeError("vision must provide a callable encode() method")
    if max_size is not None and (isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1):
        raise ValueError(f"max_size must be a positive int or None, got {max_size!r}")
    if on_progress is not None and not callable(on_progress):
        raise TypeError(f"on_progress must be callable or None, got {type(on_progress).__name__}")
    if should_cancel is not None and not callable(should_cancel):
        raise TypeError(f"should_cancel must be callable or None, got {type(should_cancel).__name__}")

    if should_cancel is not None and should_cancel():
        raise InterruptedError("Multi-image vision encoding cancelled.")

    batch = format_multi_image_batch(images, max_images=max_images, allow_rgba=allow_rgba)
    total = len(batch)
    embs: list[np.ndarray] = []
    token_counts: list[int] = []
    offsets: list[int] = []
    cursor = 0
    projection_dim: int | None = None

    for idx, rgb in enumerate(batch):
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Multi-image vision encoding cancelled.")
        if should_cancel is not None:
            try:
                raw_emb = vision.encode(rgb, max_size=max_size, should_cancel=should_cancel)
            except TypeError:
                raw_emb = vision.encode(rgb, max_size=max_size)
        else:
            raw_emb = vision.encode(rgb, max_size=max_size)

        emb = np.asarray(raw_emb, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] == 0 or emb.shape[1] == 0:
            raise ValueError(
                f"vision.encode() must return non-empty 2D embeddings for images[{idx}], got shape {emb.shape}"
            )
        if not np.all(np.isfinite(emb)):
            raise ValueError(f"vision.encode() returned non-finite embeddings for images[{idx}]")
        if projection_dim is None:
            projection_dim = int(emb.shape[1])
        elif int(emb.shape[1]) != projection_dim:
            raise ValueError(
                f"Inconsistent projection_dim across images: expected {projection_dim}, got {emb.shape[1]} at images[{idx}]"
            )

        count = int(emb.shape[0])
        offsets.append(cursor)
        token_counts.append(count)
        cursor += count
        embs.append(np.ascontiguousarray(emb, dtype=np.float32))
        if on_progress is not None:
            on_progress(idx + 1, total)

    assert projection_dim is not None
    return {
        "embeddings": np.concatenate(embs, axis=0),
        "token_counts": token_counts,
        "offsets": offsets,
        "image_count": total,
        "projection_dim": projection_dim,
    }
