"""T121: Autoregressive image generation (CFG sampling + VQ-16 Conv2D decoder) for Janus-Pro-1B and LlamaGen-B."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

MAX_DECODE_PIXELS: Final[int] = 4096 * 4096
MAX_IM2COL_ELEMENTS: Final[int] = 256 * 1024 * 1024

__all__ = [
    "MAX_DECODE_PIXELS",
    "MAX_IM2COL_ELEMENTS",
    "VQ16Decoder",
    "cfg_logits",
    "conv2d_im2col",
    "generate_image_tokens",
    "group_norm",
    "silu",
    "upsample_2x",
]


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strict_min: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    fval = float(cast(Any, value))
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    if strict_min is not None and fval <= strict_min:
        raise ValueError(f"{name} must be > {strict_min}, got {fval}")
    return fval


def _as_finite_f32(value: Any, name: str, *, allow_empty: bool = False) -> NDArray[Any]:
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must be a numeric array, got dtype {arr.dtype}")
    arr_f32 = arr.astype(np.float32, copy=False)
    if not allow_empty and arr_f32.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return arr_f32


def _require_pair(value: Any, name: str) -> tuple[Any, Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a 2-element (weight, bias) pair")
    seq = cast(Sequence[Any], value)
    if len(seq) != 2:
        raise ValueError(f"{name} must be a 2-element (weight, bias) pair")
    return seq[0], seq[1]


def cfg_logits(cond: NDArray[Any], uncond: NDArray[Any], scale: float = 5.0) -> NDArray[Any]:
    """Classifier-Free Guidance: uncond + scale * (cond - uncond)."""
    s = _require_finite_float(scale, "scale")
    c = _as_finite_f32(cond, "cond")
    u = _as_finite_f32(uncond, "uncond")
    if c.shape != u.shape:
        raise ValueError(f"Shape mismatch between cond {c.shape} and uncond {u.shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        out = (u + np.float32(s) * (c - u)).astype(np.float32, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError("cfg_logits overflowed to non-finite values")
    return out


def silu(x: NDArray[Any]) -> NDArray[Any]:
    """Numerically stable SiLU activation: x * sigmoid(x)."""
    arr = _as_finite_f32(x, "x", allow_empty=True)
    if arr.size == 0:
        return arr.copy()
    pos = arr >= np.float32(0.0)
    out = np.empty_like(arr, dtype=np.float32)
    out[pos] = arr[pos] / (np.float32(1.0) + np.exp(-arr[pos]))
    neg = arr[~pos]
    ex = np.exp(neg)
    out[~pos] = neg * ex / (np.float32(1.0) + ex)
    return out


def group_norm(
    x: NDArray[Any],
    weight: NDArray[Any],
    bias: NDArray[Any],
    *,
    num_groups: int = 32,
    eps: float = 1e-6,
) -> NDArray[Any]:
    """GroupNorm for (C, H, W) float32 tensor."""
    arr = _as_finite_f32(x, "x")
    if arr.ndim != 3:
        raise ValueError(f"group_norm expects 3D tensor (C, H, W), got shape {arr.shape}")
    c, h, w = arr.shape
    w_arr = _as_finite_f32(weight, "weight")
    b_arr = _as_finite_f32(bias, "bias")
    if w_arr.shape != (c,):
        raise ValueError(f"group_norm weight shape {w_arr.shape} must match channels ({c},)")
    if b_arr.shape != (c,):
        raise ValueError(f"group_norm bias shape {b_arr.shape} must match channels ({c},)")

    groups = _require_int(num_groups, "num_groups", min_value=1)
    eps_val = _require_finite_float(eps, "eps", strict_min=0.0)

    g = min(groups, c)
    while c % g != 0:
        g -= 1
    xg = arr.reshape(g, c // g, h, w)
    mean = xg.mean(axis=(1, 2, 3), keepdims=True)
    var = ((xg - mean) ** 2).mean(axis=(1, 2, 3), keepdims=True)
    normed = ((xg - mean) / np.sqrt(var + np.float32(eps_val))).reshape(c, h, w)
    return (normed * w_arr[:, None, None] + b_arr[:, None, None]).astype(np.float32, copy=False)


def upsample_2x(x: NDArray[Any]) -> NDArray[Any]:
    """Nearest-neighbor 2x spatial upsampling for (C, H, W)."""
    arr = np.asarray(x)
    if arr.ndim != 3 or any(d <= 0 for d in arr.shape):
        raise ValueError(f"upsample_2x expects non-empty 3D tensor (C, H, W), got shape {arr.shape}")
    out_pixels = (arr.shape[1] * 2) * (arr.shape[2] * 2)
    if out_pixels > MAX_DECODE_PIXELS:
        raise ValueError(
            f"upsample_2x output spatial area {out_pixels} exceeds MAX_DECODE_PIXELS ({MAX_DECODE_PIXELS})"
        )
    return np.repeat(np.repeat(arr, 2, axis=1), 2, axis=2)


def conv2d_im2col(
    x: NDArray[Any],
    weight: NDArray[Any],
    bias: NDArray[Any] | None = None,
    *,
    stride: int = 1,
    padding: int = 1,
) -> NDArray[Any]:
    """Vectorized 2D convolution via im2col + GEMM for (C_in, H, W) and weight (C_out, C_in, kH, kW)."""
    x_arr = _as_finite_f32(x, "x")
    w_arr = _as_finite_f32(weight, "weight")
    if x_arr.ndim != 3:
        raise ValueError(f"conv2d_im2col expects 3D input (C_in, H, W), got shape {x_arr.shape}")
    if w_arr.ndim != 4:
        raise ValueError(f"conv2d_im2col expects 4D weight (C_out, C_in, kH, kW), got shape {w_arr.shape}")

    stride_i = _require_int(stride, "stride", min_value=1)
    padding_i = _require_int(padding, "padding", min_value=0)

    c_in, _h, _w = x_arr.shape
    c_out, w_in, kh, kw = w_arr.shape
    if c_in != w_in:
        raise ValueError(f"Channel mismatch: input {c_in} vs weight {w_in}")

    b_arr: NDArray[Any] | None = None
    if bias is not None:
        b_arr = _as_finite_f32(bias, "bias")
        if b_arr.shape != (c_out,):
            raise ValueError(f"conv2d_im2col bias shape {b_arr.shape} must match C_out ({c_out},)")

    x_pad = np.pad(x_arr, ((0, 0), (padding_i, padding_i), (padding_i, padding_i)), mode="constant") if padding_i > 0 else x_arr
    hp, wp = x_pad.shape[1], x_pad.shape[2]
    if hp < kh or wp < kw:
        raise ValueError(
            f"Kernel size ({kh}, {kw}) exceeds padded input size ({hp}, {wp})"
        )
    out_h = (hp - kh) // stride_i + 1
    out_w = (wp - kw) // stride_i + 1

    im2col_elems = c_in * kh * kw * out_h * out_w
    if im2col_elems > MAX_IM2COL_ELEMENTS:
        raise ValueError(
            f"im2col workspace size ({im2col_elems} elements) exceeds MAX_IM2COL_ELEMENTS ({MAX_IM2COL_ELEMENTS})"
        )

    s_c, s_h, s_w = x_pad.strides
    cols = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(c_in, kh, kw, out_h, out_w),
        strides=(s_c, s_h, s_w, s_h * stride_i, s_w * stride_i),
    ).reshape(c_in * kh * kw, out_h * out_w)
    out = (w_arr.reshape(c_out, -1) @ cols).reshape(c_out, out_h, out_w)
    if b_arr is not None:
        out = out + b_arr[:, None, None]
    return out.astype(np.float32, copy=False)


class VQ16Decoder:
    """Pure-NumPy VQ-16 image decoder (codebook -> ResBlocks + 2x Upsample stages -> RGBA uint8).

    Compatible with both deepseek-ai/Janus-Pro-1B (24x24 -> 384x384, codebook 16384, n_embed 8)
    and LlamaGen-B (16x16 -> 256x256, codebook 16384, n_embed 8).
    """

    def __init__(
        self,
        codebook: NDArray[Any],
        stages: Sequence[Mapping[str, Any]],
        out_norm: tuple[NDArray[Any], NDArray[Any]],
        out_conv: tuple[NDArray[Any], NDArray[Any]],
        *,
        num_groups: int = 32,
        max_output_pixels: int = MAX_DECODE_PIXELS,
    ) -> None:
        cb = _as_finite_f32(codebook, "codebook")
        if cb.ndim != 2:
            raise ValueError(f"codebook must be 2D (vocab, n_embed), got shape {cb.shape}")
        raw_stages: object = cast(object, stages)
        if isinstance(raw_stages, (str, bytes, bytearray)) or not isinstance(raw_stages, Sequence):
            raise TypeError(f"stages must be a sequence of stage dicts, got {type(stages).__name__}")
        for idx, stage in enumerate(stages):
            raw_stage: object = cast(object, stage)
            if not isinstance(raw_stage, Mapping):
                raise TypeError(f"stages[{idx}] must be a mapping, got {type(stage).__name__}")

        out_norm_w, out_norm_b = _require_pair(out_norm, "out_norm")
        out_conv_w, out_conv_b = _require_pair(out_conv, "out_conv")
        out_conv_w_arr = _as_finite_f32(out_conv_w, "out_conv[0]")
        if out_conv_w_arr.ndim != 4 or out_conv_w_arr.shape[0] != 3:
            raise ValueError(f"out_conv weight must have shape (3, C_in, kH, kW), got {out_conv_w_arr.shape}")

        self.codebook: NDArray[Any] = cb  # (vocab, n_embed)
        self.stages: list[Mapping[str, Any]] = list(stages)
        self.out_norm: tuple[NDArray[Any], NDArray[Any]] = (
            _as_finite_f32(out_norm_w, "out_norm[0]"),
            _as_finite_f32(out_norm_b, "out_norm[1]"),
        )
        self.out_conv: tuple[NDArray[Any], NDArray[Any]] = (
            out_conv_w_arr,
            _as_finite_f32(out_conv_b, "out_conv[1]"),
        )
        self.num_groups: int = _require_int(num_groups, "num_groups", min_value=1)
        self.max_output_pixels: int = _require_int(max_output_pixels, "max_output_pixels", min_value=1)

    def decode(self, token_ids: NDArray[Any] | Sequence[int], grid_h: int, grid_w: int) -> NDArray[Any]:
        """Decode (grid_h * grid_w) VQ token IDs into an RGBA uint8 image of shape (H_out, W_out, 4)."""
        gh = _require_int(grid_h, "grid_h", min_value=1)
        gw = _require_int(grid_w, "grid_w", min_value=1)

        upsample_stages = sum(1 for stage in self.stages if stage.get("upsample"))
        projected_h = gh << upsample_stages
        projected_w = gw << upsample_stages
        if projected_h * projected_w > self.max_output_pixels:
            raise ValueError(
                f"Projected output image {projected_h}x{projected_w} ({projected_h * projected_w} pixels) "
                f"exceeds max_output_pixels ({self.max_output_pixels})"
            )

        raw_ids = np.asarray(token_ids)
        if raw_ids.dtype == np.bool_ or not np.issubdtype(raw_ids.dtype, np.integer):
            raise TypeError(f"token_ids must contain integer IDs, got dtype {raw_ids.dtype}")
        expected_count = gh * gw
        if raw_ids.size != expected_count:
            raise ValueError(f"Expected {expected_count} token IDs for grid ({gh}, {gw}), got {raw_ids.size}")

        ids = raw_ids.astype(np.int64, copy=False).reshape(gh, gw)
        vocab = self.codebook.shape[0]
        if int(ids.min()) < 0 or int(ids.max()) >= vocab:
            raise ValueError(
                f"token_ids out of codebook range [0, {vocab}): min={int(ids.min())}, max={int(ids.max())}"
            )

        # Lookup codebook -> (H, W, n_embed) -> (n_embed, H, W)
        x = self.codebook[ids].transpose(2, 0, 1).astype(np.float32, copy=False)
        for stage in self.stages:
            if "conv_in" in stage:
                w, b = _require_pair(stage["conv_in"], "stage['conv_in']")
                w_arr = _as_finite_f32(w, "stage['conv_in'][0]")
                x = conv2d_im2col(x, w_arr, b, padding=w_arr.shape[2] // 2)
            for block in stage.get("blocks", ()):
                if not isinstance(block, Mapping):
                    raise TypeError(f"ResBlock entry must be a mapping, got {type(block).__name__}")
                for req_key in ("norm1", "conv1", "norm2", "conv2"):
                    if req_key not in block:
                        raise ValueError(f"ResBlock missing required key {req_key!r}")
                h = silu(group_norm(x, *_require_pair(block["norm1"], "block['norm1']"), num_groups=self.num_groups))
                c1_w, c1_b = _require_pair(block["conv1"], "block['conv1']")
                c1_w_arr = _as_finite_f32(c1_w, "block['conv1'][0]")
                h = conv2d_im2col(h, c1_w_arr, c1_b, padding=c1_w_arr.shape[2] // 2)
                h = silu(group_norm(h, *_require_pair(block["norm2"], "block['norm2']"), num_groups=self.num_groups))
                c2_w, c2_b = _require_pair(block["conv2"], "block['conv2']")
                c2_w_arr = _as_finite_f32(c2_w, "block['conv2'][0]")
                h = conv2d_im2col(h, c2_w_arr, c2_b, padding=c2_w_arr.shape[2] // 2)
                skip = conv2d_im2col(x, *_require_pair(block["skip"], "block['skip']"), padding=0) if "skip" in block else x
                if skip.shape != h.shape:
                    raise ValueError(f"ResBlock skip shape {skip.shape} does not match residual shape {h.shape}")
                x = skip + h
            if stage.get("upsample"):
                x = upsample_2x(x)
                if "up_conv" in stage:
                    w, b = _require_pair(stage["up_conv"], "stage['up_conv']")
                    w_arr = _as_finite_f32(w, "stage['up_conv'][0]")
                    x = conv2d_im2col(x, w_arr, b, padding=w_arr.shape[2] // 2)

        x = silu(group_norm(x, *self.out_norm, num_groups=self.num_groups))
        rgb = conv2d_im2col(x, *self.out_conv, padding=self.out_conv[0].shape[2] // 2)  # (3, H, W)
        if not np.all(np.isfinite(rgb)):
            raise ValueError("VQ16Decoder produced non-finite RGB output")
        # Map [-1, 1] -> [0, 255] uint8 RGBA
        rgb_u8 = np.clip(np.round((rgb.transpose(1, 2, 0) + 1.0) * 127.5), 0, 255).astype(np.uint8)
        alpha = np.full((*rgb_u8.shape[:2], 1), 255, dtype=np.uint8)
        return np.concatenate([rgb_u8, alpha], axis=-1)


def generate_image_tokens(
    step_fn: Callable[[int, int], tuple[NDArray[Any], NDArray[Any]]],
    num_tokens: int,
    *,
    cfg_scale: float = 5.0,
    temperature: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
) -> list[int]:
    """Autoregressively sample `num_tokens` image codebook IDs with Classifier-Free Guidance.

    `step_fn(prev_token, index)` returns `(cond_logits, uncond_logits)`.
    """
    if not callable(step_fn):
        raise TypeError(f"step_fn must be callable, got {type(step_fn).__name__}")
    count = _require_int(num_tokens, "num_tokens", min_value=0)
    scale_val = _require_finite_float(cfg_scale, "cfg_scale")
    temp_val = _require_finite_float(temperature, "temperature", min_value=0.0)
    top_k_val = _require_int(top_k, "top_k", min_value=0)
    if seed is not None:
        _require_int(seed, "seed")

    if count == 0:
        return []

    rng = np.random.default_rng(seed)
    tokens: list[int] = []
    prev = -1
    for i in range(count):
        step_out = step_fn(prev, i)
        cond, uncond = _require_pair(step_out, f"step_fn({prev}, {i})")
        logits = cfg_logits(cond, uncond, scale=scale_val)
        if logits.ndim != 1 or logits.size == 0:
            raise ValueError(f"step_fn({prev}, {i}) must return 1D non-empty logits, got shape {logits.shape}")
        if temp_val <= 0.0:
            tok = int(np.argmax(logits))
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                scaled = logits.astype(np.float64) / temp_val
            if not np.all(np.isfinite(scaled)):
                raise ValueError(f"Scaled logits overflowed at step {i} (temperature={temp_val})")
            if 0 < top_k_val < len(scaled):
                idx = np.argpartition(scaled, -top_k_val)[-top_k_val:]
                vals = scaled[idx]
                vals = vals - vals.max()
                probs = np.exp(vals)
                probs /= probs.sum()
                tok = int(rng.choice(idx, p=probs))
            else:
                vals = scaled - scaled.max()
                probs = np.exp(vals)
                probs /= probs.sum()
                tok = int(rng.choice(len(probs), p=probs))
        tokens.append(tok)
        prev = tok
    return tokens
