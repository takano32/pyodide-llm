"""T121: Autoregressive image generation (CFG sampling + VQ-16 Conv2D decoder) for Janus-Pro-1B and LlamaGen-B."""
from __future__ import annotations

import numpy as np


def cfg_logits(cond: np.ndarray, uncond: np.ndarray, scale: float = 5.0) -> np.ndarray:
    """Classifier-Free Guidance: uncond + scale * (cond - uncond)."""
    c = np.asarray(cond, dtype=np.float32)
    u = np.asarray(uncond, dtype=np.float32)
    return (u + np.float32(scale) * (c - u)).astype(np.float32, copy=False)


def silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x / (np.float32(1.0) + np.exp(-x))).astype(np.float32, copy=False)


def group_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, *, num_groups: int = 32, eps: float = 1e-6) -> np.ndarray:
    """GroupNorm for (C, H, W) float32 tensor."""
    c, h, w = x.shape
    g = min(num_groups, c)
    while c % g != 0:
        g -= 1
    xg = x.reshape(g, c // g, h, w)
    mean = xg.mean(axis=(1, 2, 3), keepdims=True)
    var = ((xg - mean) ** 2).mean(axis=(1, 2, 3), keepdims=True)
    normed = ((xg - mean) / np.sqrt(var + np.float32(eps))).reshape(c, h, w)
    return (normed * weight[:, None, None] + bias[:, None, None]).astype(np.float32, copy=False)


def upsample_2x(x: np.ndarray) -> np.ndarray:
    """Nearest-neighbor 2x spatial upsampling for (C, H, W)."""
    return np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)


def conv2d_im2col(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    stride: int = 1,
    padding: int = 1,
) -> np.ndarray:
    """Vectorized 2D convolution via im2col + GEMM for (C_in, H, W) and weight (C_out, C_in, kH, kW)."""
    c_in, h, w = x.shape
    c_out, w_in, kh, kw = weight.shape
    if c_in != w_in:
        raise ValueError(f"Channel mismatch: input {c_in} vs weight {w_in}")
    if padding > 0:
        x_pad = np.pad(x, ((0, 0), (padding, padding), (padding, padding)), mode="constant")
    else:
        x_pad = x
    hp, wp = x_pad.shape[1], x_pad.shape[2]
    out_h = (hp - kh) // stride + 1
    out_w = (wp - kw) // stride + 1
    s_c, s_h, s_w = x_pad.strides
    cols = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(c_in, kh, kw, out_h, out_w),
        strides=(s_c, s_h, s_w, s_h * stride, s_w * stride),
    ).reshape(c_in * kh * kw, out_h * out_w)
    out = (weight.reshape(c_out, -1) @ cols).reshape(c_out, out_h, out_w)
    if bias is not None:
        out = out + bias[:, None, None]
    return out.astype(np.float32, copy=False)


class VQ16Decoder:
    """Pure-NumPy VQ-16 image decoder (codebook -> ResBlocks + 2x Upsample stages -> RGBA uint8).

    Compatible with both deepseek-ai/Janus-Pro-1B (24x24 -> 384x384, codebook 16384, n_embed 8)
    and LlamaGen-B (16x16 -> 256x256, codebook 16384, n_embed 8).
    """

    def __init__(self, codebook: np.ndarray, stages: list[dict], out_norm: tuple[np.ndarray, np.ndarray], out_conv: tuple[np.ndarray, np.ndarray], *, num_groups: int = 32):
        self.codebook = np.asarray(codebook, dtype=np.float32)  # (vocab, n_embed)
        self.stages = stages
        self.out_norm = out_norm
        self.out_conv = out_conv
        self.num_groups = num_groups

    def decode(self, token_ids: np.ndarray | list[int], grid_h: int, grid_w: int) -> np.ndarray:
        """Decode (grid_h * grid_w) VQ token IDs into an RGBA uint8 image of shape (H_out, W_out, 4)."""
        ids = np.asarray(token_ids, dtype=np.int64).reshape(grid_h, grid_w)
        # Lookup codebook -> (H, W, n_embed) -> (n_embed, H, W)
        x = self.codebook[ids].transpose(2, 0, 1).astype(np.float32, copy=False)
        for stage in self.stages:
            if "conv_in" in stage:
                w, b = stage["conv_in"]
                x = conv2d_im2col(x, w, b, padding=w.shape[2] // 2)
            for block in stage.get("blocks", ()):
                h = silu(group_norm(x, *block["norm1"], num_groups=self.num_groups))
                h = conv2d_im2col(h, *block["conv1"], padding=block["conv1"][0].shape[2] // 2)
                h = silu(group_norm(h, *block["norm2"], num_groups=self.num_groups))
                h = conv2d_im2col(h, *block["conv2"], padding=block["conv2"][0].shape[2] // 2)
                skip = conv2d_im2col(x, *block["skip"], padding=0) if "skip" in block else x
                x = skip + h
            if stage.get("upsample"):
                x = upsample_2x(x)
                if "up_conv" in stage:
                    w, b = stage["up_conv"]
                    x = conv2d_im2col(x, w, b, padding=w.shape[2] // 2)
        x = silu(group_norm(x, *self.out_norm, num_groups=self.num_groups))
        rgb = conv2d_im2col(x, *self.out_conv, padding=self.out_conv[0].shape[2] // 2)  # (3, H, W)
        # Map [-1, 1] -> [0, 255] uint8 RGBA
        rgb_u8 = np.clip(np.round((rgb.transpose(1, 2, 0) + 1.0) * 127.5), 0, 255).astype(np.uint8)
        alpha = np.full((*rgb_u8.shape[:2], 1), 255, dtype=np.uint8)
        return np.concatenate([rgb_u8, alpha], axis=-1)


def generate_image_tokens(
    step_fn,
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
    rng = np.random.default_rng(seed)
    tokens: list[int] = []
    prev = -1
    for i in range(num_tokens):
        cond, uncond = step_fn(prev, i)
        logits = cfg_logits(cond, uncond, scale=cfg_scale)
        if temperature <= 0.0:
            tok = int(np.argmax(logits))
        else:
            scaled = logits / np.float32(temperature)
            if top_k > 0 and top_k < len(scaled):
                idx = np.argpartition(scaled, -top_k)[-top_k:]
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
