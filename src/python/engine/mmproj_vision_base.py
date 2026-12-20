"""GGUF tensor decoding, math helpers, and BaseVisionEncoder for mmproj vision towers.

Split from ``engine.mmproj_vision`` to keep module responsibilities focused
and file sizes maintainable (T3161.1.2).
"""
from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
from convert.readers import GGUF_TENSORS, SOURCES
from numpy.typing import NDArray

from engine.image_tiling import (
    TiledImage,
    bilinear_resize,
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

SUPPORTED_PROJECTORS: frozenset[str] = frozenset(
    {
        "qwen3vl_merger",
        "qwen35vl_merger",
        "qwen4vl_merger",
        "qwen4exp_merger",
        "qwen2vl_merger",
        "qwen2.5vl_merger",
        "mlp",
        "gemma3",
        "gemma4",
        "pixtral",
        "lfm2",
        "lfm3",
        "internvl",
        "llama4",
        "phi4",
        "resampler",
        "muse-glimmer",
        "muse-glimmer-1.5",
    }
)


def resolve_projector_type(meta: dict[str, Any]) -> str:
    """Resolve mmproj projector type from clip.projector_type or clip.vision.projector_type."""
    raw = meta.get("clip.projector_type")
    if raw is None or str(raw) == "":
        raw = meta.get("clip.vision.projector_type")
    return str(raw) if raw is not None and str(raw) != "" else "qwen3vl_merger"


def dequantize_q8_0(raw: memoryview, n_elements: int) -> NDArray[Any]:
    """Dequantize GGUF Q8_0 bytes into a 1D float32 array (kept for backward compatibility)."""
    if n_elements % 32 != 0:
        raise ValueError(f"Q8_0 element count must be a multiple of 32, got {n_elements}")
    src: Any = SOURCES["Q8_0"]
    return np.asarray(src.read(raw[: (n_elements // 32) * 34]), dtype=np.float32)


_dequantize_q8_0 = dequantize_q8_0


def read_tensor(buf: memoryview, data_offset: int, info: dict[str, Any]) -> NDArray[Any]:
    """Decode a GGUF tensor from ``buf`` to a contiguous float32 ndarray via ``convert.readers``."""
    ttype = int(info["type"])
    type_name = GGUF_TENSORS.get(ttype)
    if type_name is None:
        raise ValueError(f"Unsupported mmproj GGUF tensor type {ttype}")
    source: Any = SOURCES[type_name]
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


def layer_norm(
    x: NDArray[Any],
    weight: NDArray[Any],
    bias: NDArray[Any] | None,
    eps: float,
) -> NDArray[Any]:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    out = ((x - mean) / np.sqrt(var + np.float32(eps))) * weight
    if bias is not None:
        out = out + bias
    return out


def rms_norm(x: NDArray[Any], weight: NDArray[Any], eps: float) -> NDArray[Any]:
    rms = np.sqrt((x * x).mean(axis=-1, keepdims=True) + np.float32(eps))
    return (x / rms) * weight


def gelu(x: NDArray[Any]) -> NDArray[Any]:
    c = np.float32(math.sqrt(2.0 / math.pi))
    return np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c * (x + np.float32(0.044715) * (x * x * x))))


def gelu_erf(x: NDArray[Any]) -> NDArray[Any]:
    """Exact erf-based GELU (Abramowitz & Stegun 7.1.26, <1.5e-7 max error in float32)."""
    z = x * np.float32(0.7071067811865475)
    az = np.abs(z)
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(0.3275911) * az)
    poly = (
        ((((np.float32(1.061405429) * t - np.float32(1.453152027)) * t) + np.float32(1.421413741)) * t
        - np.float32(0.284496736)) * t + np.float32(0.254829592)
    ) * t
    erf_val = np.sign(z) * (np.float32(1.0) - poly * np.exp(-(az * az)))
    return (np.float32(0.5) * x * (np.float32(1.0) + erf_val)).astype(np.float32, copy=False)


def quick_gelu(x: NDArray[Any]) -> NDArray[Any]:
    return x / (np.float32(1.0) + np.exp(-np.clip(np.float32(1.702) * x, -80.0, 80.0)))


def silu(x: NDArray[Any]) -> NDArray[Any]:
    return x / (np.float32(1.0) + np.exp(-np.clip(x, -80.0, 80.0)))


def softmax(x: NDArray[Any], axis: int = -1) -> NDArray[Any]:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def rotate_half(x: NDArray[Any]) -> NDArray[Any]:
    half = x.shape[-1] // 2
    return np.concatenate((-x[..., half:], x[..., :half]), axis=-1)


def pixel_unshuffle(x: NDArray[Any], gh: int, gw: int, scale: int) -> NDArray[Any]:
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


def avg_pool_2d(x: NDArray[Any], gh: int, gw: int, pool: int) -> NDArray[Any]:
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


_read_tensor = read_tensor
_layer_norm = layer_norm
_rms_norm = rms_norm
_gelu = gelu
_gelu_erf = gelu_erf
_quick_gelu = quick_gelu
_silu = silu
_softmax = softmax
_bilinear_resize = bilinear_resize
_rotate_half = rotate_half
_pixel_unshuffle = pixel_unshuffle
_avg_pool_2d = avg_pool_2d


class BaseVisionEncoder(ABC):
    """Abstract pure-NumPy ViT / SigLIP vision encoder + multimodal projector."""

    default_merge_size: int = 1
    default_image_size: int = 384
    default_rms_norm: bool = False
    default_gelu_erf: bool = False
    default_tiling_strategy: str | None = None

    def __init__(self, meta: dict[str, Any], tensors: dict[str, NDArray[Any]]) -> None:
        self.meta = meta
        self.tensors = tensors
        self.projector_type = resolve_projector_type(meta)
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
        self._wt_cache: dict[str, NDArray[Any]] = {}

    def _wt(self, name: str) -> NDArray[Any]:
        """Return cached C-contiguous transposed 2D weight matrix to avoid per-call transpose copies."""
        cached = self._wt_cache.get(name)
        if cached is None:
            cached = np.ascontiguousarray(self.tensors[name].T)
            self._wt_cache[name] = cached
        return cached

    def _linear(self, x: NDArray[Any], weight_key: str, bias_key: str | None = None) -> NDArray[Any]:
        y = x @ self._wt(weight_key)
        if bias_key is not None and bias_key in self.tensors:
            y = y + self.tensors[bias_key]
        return y

    def _norm(self, x: NDArray[Any], prefix: str, *, rms: bool | None = None) -> NDArray[Any]:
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

    def _activation(self, x: NDArray[Any]) -> NDArray[Any]:
        if self.use_silu:
            return _silu(x)
        if self.default_gelu_erf:
            return _gelu_erf(x)
        if self.use_gelu:
            return _gelu(x)
        return _quick_gelu(x)

    def _resize_and_normalize(self, rgb: NDArray[Any], factor: int, max_size: int | None = None) -> tuple[NDArray[Any], int, int]:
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

    def preprocess(self, rgb: NDArray[Any], max_size: int | None = None) -> tuple[NDArray[Any], int, int]:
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

    def _patch_embed(self, patches: NDArray[Any]) -> NDArray[Any]:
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

    def interpolate_pos_embed(self, gh: int, gw: int) -> NDArray[Any]:
        return self._interpolate_pos_embed_raster(gh, gw, has_cls="v.class_embd" in self.tensors)

    def _interpolate_pos_embed_raster(self, gh: int, gw: int, *, has_cls: bool = False) -> NDArray[Any]:
        pos_w = self.tensors["v.position_embd.weight"]
        cls_pos: NDArray[Any] | None = None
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

    def _rope_2d_raster(self, gh: int, gw: int, *, has_cls: bool = False) -> tuple[NDArray[Any], NDArray[Any]]:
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
        h: NDArray[Any],
        p: str,
        cos: NDArray[Any] | None = None,
        sin: NDArray[Any] | None = None,
        attn_mask: NDArray[Any] | None = None,
        rope_fn: Callable[[NDArray[Any], NDArray[Any]], tuple[NDArray[Any], NDArray[Any]]] | None = None,
    ) -> NDArray[Any]:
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
        if rope_fn is not None:
            q, k = rope_fn(q, k)
        elif cos is not None and sin is not None:
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
        scores = (q @ k.transpose(0, 2, 1)) * scale
        if attn_mask is not None:
            scores = scores + attn_mask
        att = _softmax(scores, axis=-1)
        out = (att @ v).transpose(1, 0, 2).reshape(n, self.embed_dim)
        return self._linear(out, f"{p}.attn_out.weight", f"{p}.attn_out.bias")

    def _vit_ffn(self, h: NDArray[Any], p: str) -> NDArray[Any]:
        t = self.tensors
        if f"{p}.ffn_gate.weight" in t:
            gate = _silu(self._linear(h, f"{p}.ffn_gate.weight", f"{p}.ffn_gate.bias"))
            up = self._linear(h, f"{p}.ffn_up.weight", f"{p}.ffn_up.bias")
            return self._linear(gate * up, f"{p}.ffn_down.weight", f"{p}.ffn_down.bias")
        ffn = self._activation(self._linear(h, f"{p}.ffn_up.weight", f"{p}.ffn_up.bias"))
        return self._linear(ffn, f"{p}.ffn_down.weight", f"{p}.ffn_down.bias")

    def _run_vit_blocks(
        self,
        x: NDArray[Any],
        *,
        cos: NDArray[Any] | None = None,
        sin: NDArray[Any] | None = None,
        rms_norm: bool | None = None,
        attn_mask_for_layer: Callable[[int], NDArray[Any] | None] | None = None,
        rope_fn: Callable[[NDArray[Any], NDArray[Any]], tuple[NDArray[Any], NDArray[Any]]] | None = None,
        on_progress: Callable[[int, int], Any] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> tuple[NDArray[Any], float, float]:
        attn_sec = 0.0
        ffn_sec = 0.0
        t = self.tensors
        for i in range(self.n_layers):
            if should_cancel is not None and should_cancel():
                raise InterruptedError("Vision encoding cancelled.")
            p = f"v.blk.{i}"
            ta0 = time.perf_counter()
            h = self._norm(x, f"{p}.ln1", rms=rms_norm)
            layer_mask = attn_mask_for_layer(i) if attn_mask_for_layer is not None else None
            attn_out = self._vit_attention(h, p, cos=cos, sin=sin, attn_mask=layer_mask, rope_fn=rope_fn)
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

    def _run_mlp_projector(self, x: NDArray[Any]) -> NDArray[Any]:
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
    def _project(self, x: NDArray[Any], gh: int, gw: int) -> NDArray[Any]:
        """Project post-ViT spatial tokens ``(gh * gw, embed_dim)`` into LM embedding space."""

    def _uses_rope(self) -> bool:
        return False

    def tile_image(
        self,
        rgb: NDArray[Any],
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
        rgb: NDArray[Any],
        max_size: int | None = None,
        *,
        on_progress: Callable[[int, int], Any] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> NDArray[Any]:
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
        rgb: NDArray[Any],
        *,
        max_size: int | None = None,
        tiling_strategy: str | None = None,
        tiling_kwargs: dict[str, Any] | None = None,
        on_progress: Callable[[int, int], Any] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> NDArray[Any]:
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
        tile_embs: list[NDArray[Any]] = []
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
            tile_progress: Callable[[int, int], Any] | None = None
            if on_progress is not None:
                _cb = on_progress
                _base = idx * self.n_layers

                def _tile_progress(done: int, _tot: int, cb: Callable[[int, int], Any] = _cb, base: int = _base) -> Any:
                    return cb(base + done, total_steps)

                tile_progress = _tile_progress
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
        rgb: NDArray[Any],
        max_size: int | None = None,
        *,
        on_progress: Callable[[int, int], Any] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        dynamic_tiling: bool = False,
        tiling_strategy: str | None = None,
        tiling_kwargs: dict[str, Any] | None = None,
    ) -> NDArray[Any]:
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
