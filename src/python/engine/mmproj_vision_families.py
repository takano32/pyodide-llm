"""Concrete vision encoder family implementations for mmproj GGUF projectors.

Split from ``engine.mmproj_vision`` to keep module responsibilities focused
and file sizes maintainable (T3161.1.2).
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from engine.image_tiling import bilinear_resize, qwen2_vl_smart_resize
from engine.mmproj_vision_base import (
    BaseVisionEncoder,
    avg_pool_2d,
    gelu_erf,
    pixel_unshuffle,
    rms_norm,
    softmax,
)

_avg_pool_2d = avg_pool_2d
_bilinear_resize = bilinear_resize
_gelu_erf = gelu_erf
_pixel_unshuffle = pixel_unshuffle
_rms_norm = rms_norm
_softmax = softmax


class Qwen3VLVision(BaseVisionEncoder):
    """NumPy implementation of the Qwen2-VL / Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL / Qwen4-VL vision tower."""

    default_merge_size: int = 2
    default_image_size: int = 768

    def _resize_and_normalize(
        self,
        rgb: NDArray[Any],
        factor: int,
        max_size: int | None = None,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
    ) -> tuple[NDArray[Any], int, int]:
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
        rgb: NDArray[Any],
        max_size: int | None = None,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
    ) -> tuple[NDArray[Any], int, int]:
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

    def _project(self, x: NDArray[Any], gh: int, gw: int) -> NDArray[Any]:
        n = x.shape[0]
        merged = x.reshape(n // (self.merge_size * self.merge_size), -1)
        return self._run_mlp_projector(merged)

    def _interpolate_pos_embed(self, gh: int, gw: int) -> NDArray[Any]:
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

    def _rope_2d(self, gh: int, gw: int, theta: float = 10000.0) -> tuple[NDArray[Any], NDArray[Any]]:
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
        rgb: NDArray[Any],
        max_size: int | None = None,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        on_progress: Callable[[int, int], Any] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> NDArray[Any]:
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
            x = x + self.interpolate_pos_embed(gh, gw)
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
        rgb: NDArray[Any],
        max_size: int | None = None,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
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

    def _project(self, x: NDArray[Any], gh: int, gw: int) -> NDArray[Any]:
        if self.merge_size > 1:
            x = _pixel_unshuffle(x, gh, gw, self.merge_size)
        return self._run_mlp_projector(x)


class GemmaVision(BaseVisionEncoder):
    """Gemma 3 / Gemma 4 SigLIP vision tower with 2D AvgPool + soft-token RMSNorm + linear projection."""

    default_merge_size: int = 4
    default_image_size: int = 896
    default_tiling_strategy: str | None = "gemma3"

    def _project(self, x: NDArray[Any], gh: int, gw: int) -> NDArray[Any]:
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

    def _project(self, x: NDArray[Any], gh: int, gw: int) -> NDArray[Any]:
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

    def _project(self, x: NDArray[Any], gh: int, gw: int) -> NDArray[Any]:
        unshuffled = _pixel_unshuffle(x, gh, gw, self.merge_size)
        return self._run_mlp_projector(unshuffled)


class InternVLVision(BaseVisionEncoder):
    """InternVL ViT vision tower with pixel-unshuffle + LayerNorm + GELU MLP projector."""

    default_merge_size: int = 2
    default_image_size: int = 448
    default_tiling_strategy: str | None = "internvl"

    def _project(self, x: NDArray[Any], gh: int, gw: int) -> NDArray[Any]:
        unshuffled = _pixel_unshuffle(x, gh, gw, self.merge_size)
        return self._run_mlp_projector(unshuffled)


class Llama4Vision(BaseVisionEncoder):
    """Llama 4 2D-RoPE ViT with pixel-unshuffle + adapter MLP + multimodal projection."""

    default_merge_size: int = 2
    default_image_size: int = 336

    def _uses_rope(self) -> bool:
        return True

    def _project(self, x: NDArray[Any], gh: int, gw: int) -> NDArray[Any]:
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

    def _project(self, x: NDArray[Any], gh: int, gw: int) -> NDArray[Any]:
        merged = _pixel_unshuffle(x, gh, gw, self.merge_size)
        return self._run_mlp_projector(merged)


class ResamplerVision(BaseVisionEncoder):
    """ViT vision tower with Perceiver / cross-attention resampler projector."""

    default_merge_size: int = 1
    default_image_size: int = 448

    def _project(self, x: NDArray[Any], gh: int, gw: int) -> NDArray[Any]:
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


class MuseGlimmerVision(BaseVisionEncoder):
    """Meta Muse Glimmer / 1.5 ViT with 2D RoPE, sparse window attention, pixel-shuffle, and 3-layer GELU-erf MLP."""

    default_merge_size: int = 2
    default_image_size: int = 896
    default_gelu_erf: bool = True

    def __init__(self, meta: dict[str, Any], tensors: dict[str, NDArray[Any]]) -> None:
        super().__init__(meta, tensors)
        self.sparse_factor: int = int(meta.get("clip.vision.muse_glimmer.sparse_factor", 4))

    def _window_schedule(
        self, gh: int, gw: int, win: int
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
        n_tok = gh * gw
        nwin_h = (gh + win - 1) // win
        nwin_w = (gw + win - 1) // win
        sp_perm_list: list[int] = []
        sp_slens: list[int] = []
        for wy in range(nwin_h):
            for wx in range(nwin_w):
                cnt = 0
                for hh in range(win):
                    gy = wy * win + hh
                    if gy >= gh:
                        continue
                    for ww in range(win):
                        gx = wx * win + ww
                        if gx < gw:
                            sp_perm_list.append(gy * gw + gx)
                            cnt += 1
                if cnt > 0:
                    sp_slens.append(cnt)
        sp_perm = np.asarray(sp_perm_list, dtype=np.int64)
        inv_perm = np.empty(n_tok, dtype=np.int64)
        inv_perm[sp_perm] = np.arange(n_tok, dtype=np.int64)
        pos_w = (sp_perm % gw) + 1
        pos_h = (sp_perm // gw) + 1
        sp_mask = np.full((n_tok, n_tok), -np.inf, dtype=np.float32)
        off = 0
        for slen in sp_slens:
            sp_mask[off : off + slen, off : off + slen] = np.float32(0.0)
            off += slen
        return sp_perm, inv_perm, pos_w, pos_h, sp_mask

    def _make_rope_2d_normal_fn(
        self, pos_w: NDArray[Any], pos_h: NDArray[Any]
    ) -> Callable[[NDArray[Any], NDArray[Any]], tuple[NDArray[Any], NDArray[Any]]]:
        half = self.head_dim // 2
        n_pairs = half // 2
        inv_freq = np.float32(1.0) / (
            np.float32(self.rope_theta) ** (np.arange(0, half, 2, dtype=np.float32) / np.float32(half))
        )
        ang_w = np.outer(pos_w.astype(np.float32), inv_freq)
        ang_h = np.outer(pos_h.astype(np.float32), inv_freq)
        cos_w = np.cos(ang_w, dtype=np.float32)[None, :, :]
        sin_w = np.sin(ang_w, dtype=np.float32)[None, :, :]
        cos_h = np.cos(ang_h, dtype=np.float32)[None, :, :]
        sin_h = np.sin(ang_h, dtype=np.float32)[None, :, :]

        def _rot_half(arr: NDArray[Any], cos: NDArray[Any], sin: NDArray[Any]) -> NDArray[Any]:
            x0 = arr[..., 0::2]
            x1 = arr[..., 1::2]
            out = np.empty_like(arr)
            out[..., 0::2] = x0 * cos - x1 * sin
            out[..., 1::2] = x0 * sin + x1 * cos
            return out

        def _apply(q: NDArray[Any], k: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
            if n_pairs == 0:
                return q, k
            q_out = np.concatenate(
                [_rot_half(q[..., :half], cos_w, sin_w), _rot_half(q[..., half:], cos_h, sin_h)],
                axis=-1,
            )
            k_out = np.concatenate(
                [_rot_half(k[..., :half], cos_w, sin_w), _rot_half(k[..., half:], cos_h, sin_h)],
                axis=-1,
            )
            return q_out, k_out

        return _apply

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
        pos_w_tensor = self.tensors.get("v.position_embd.weight")
        if pos_w_tensor is not None:
            n_per_side = int(round(math.sqrt(pos_w_tensor.shape[0])))
            grid = pos_w_tensor.reshape(n_per_side, n_per_side, self.embed_dim)
            if self.projector_type == "muse-glimmer":
                pos_embd = _bilinear_resize(grid, gw, gh).reshape(gh * gw, self.embed_dim)
            else:
                pos_embd = _bilinear_resize(grid, gh, gw).reshape(gh * gw, self.embed_dim)
            x = x + pos_embd
        else:
            n_per_side = max(gh, gw)

        sp_perm, inv_perm, pos_w, pos_h, sp_mask = self._window_schedule(gh, gw, n_per_side)
        x = x[sp_perm]
        if "v.pre_ln.weight" in self.tensors:
            x = self._norm(x, "v.pre_ln")
        t_patch = time.perf_counter()

        rope_fn = self._make_rope_2d_normal_fn(pos_w, pos_h)
        t_rope = time.perf_counter()

        sf = max(1, self.sparse_factor)
        n_layers = self.n_layers

        def _layer_mask(il: int) -> NDArray[Any] | None:
            if il == n_layers - 1 or (il + 1) % sf == 0:
                return None
            return sp_mask

        x, attn_sec, ffn_sec = self._run_vit_blocks(
            x,
            attn_mask_for_layer=_layer_mask,
            rope_fn=rope_fn,
            on_progress=on_progress,
            should_cancel=should_cancel,
        )

        tm0 = time.perf_counter()
        if "v.post_ln.weight" in self.tensors:
            x = self._norm(x, "v.post_ln")
        x = x[inv_perm]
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

    def _project(self, x: NDArray[Any], gh: int, gw: int) -> NDArray[Any]:
        ds = self.merge_size
        if ds > 1:
            if gh % ds != 0 or gw % ds != 0:
                raise ValueError(f"Grid ({gh}, {gw}) must be divisible by merge_size={ds}")
            c = x.shape[-1]
            # Channel-outer pixel-shuffle matching llama.cpp muse-glimmer.cpp:
            # out[o, c*(ds*ds) + s] = x_gathered[o*(ds*ds) + s, c]
            x = (
                x.reshape(gh // ds, ds, gw // ds, ds, c)
                .transpose(0, 2, 4, 1, 3)
                .reshape((gh // ds) * (gw // ds), c * ds * ds)
            )
        t = self.tensors
        if "mm.0.weight" in t and "mm.1.weight" in t and "mm.2.weight" in t:
            x = _gelu_erf(self._linear(x, "mm.0.weight", "mm.0.bias"))
            x = _gelu_erf(self._linear(x, "mm.1.weight", "mm.1.bias"))
            return self._linear(x, "mm.2.weight", "mm.2.bias").astype(np.float32, copy=False)
        return self._run_mlp_projector(x)
