"""Pure-NumPy reference implementations matching extended WGSL shader templates."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "pack_bitnet_ternary_2bit",
    "ref_bidirectional_attn_mask",
    "ref_bitnet_ternary_dequant_dot",
    "ref_depthwise_causal_conv1d",
    "ref_mla_compressed_kv_proj",
    "ref_moe_sigmoid_group_topk",
    "ref_vit_patch_embed_proj",
    "ref_wkv7_step",
]


def _sigmoid_f32(x: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-x, np.float32(-80.0), np.float32(80.0))))


def _silu_f32(x: NDArray[np.float32]) -> NDArray[np.float32]:
    return (x * _sigmoid_f32(x)).astype(np.float32)


def ref_depthwise_causal_conv1d(
    x: ArrayLike,
    weight: ArrayLike,
    bias: ArrayLike | None = None,
    *,
    apply_silu: bool = False,
) -> NDArray[np.float32]:
    """Reference 1D depthwise causal convolution matching `depthwise_causal_conv1d` WGSL."""
    xf = np.asarray(x, dtype=np.float32)
    wf = np.asarray(weight, dtype=np.float32)
    if xf.ndim != 2 or wf.ndim != 2:
        raise ValueError(f"Expected 2D x and weight, got {xf.shape} and {wf.shape}.")
    seq_len, channels = xf.shape
    if wf.shape[0] != channels:
        raise ValueError(f"Channel mismatch: x has {channels}, weight has {wf.shape[0]}.")
    kernel_size = wf.shape[1]
    bf = np.asarray(bias, dtype=np.float32) if bias is not None else None
    if bf is not None and bf.shape != (channels,):
        raise ValueError(f"Bias shape mismatch: expected ({channels},), got {bf.shape}.")

    padded = np.pad(xf, ((kernel_size - 1, 0), (0, 0)), mode="constant")
    out = np.zeros((seq_len, channels), dtype=np.float32)
    for t in range(seq_len):
        window = padded[t : t + kernel_size, :]  # (kernel_size, channels)
        acc = np.sum(window * wf.T, axis=0, dtype=np.float32)
        if bf is not None:
            acc = acc + bf
        out[t] = acc
    if apply_silu:
        out = _silu_f32(out)
    return out


def ref_wkv7_step(
    state: ArrayLike,
    w: ArrayLike,
    kk: ArrayLike,
    a_vec: ArrayLike,
    v: ArrayLike,
    k_tilde: ArrayLike,
    r: ArrayLike,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Reference RWKV-7 WKV7 recurrence step matching `wkv7_step` WGSL.

    Args:
        state: `(n_heads, head_dim, head_dim)` recurrent state matrix.
        w, kk, a_vec, v, k_tilde, r: `(n_heads, head_dim)` step vectors.
    """
    s = np.asarray(state, dtype=np.float32)
    if s.ndim != 3 or s.shape[1] != s.shape[2]:
        raise ValueError(f"state must have shape (n_heads, head_dim, head_dim), got {s.shape}.")
    expected = (s.shape[0], s.shape[1])
    wf = np.asarray(w, dtype=np.float32)
    kkf = np.asarray(kk, dtype=np.float32)
    af = np.asarray(a_vec, dtype=np.float32)
    vf = np.asarray(v, dtype=np.float32)
    ktf = np.asarray(k_tilde, dtype=np.float32)
    rf = np.asarray(r, dtype=np.float32)
    for name, arr in (("w", wf), ("kk", kkf), ("a_vec", af), ("v", vf), ("k_tilde", ktf), ("r", rf)):
        if arr.shape != expected:
            raise ValueError(f"{name} must have shape {expected}, got {arr.shape}.")

    einsum: Callable[..., NDArray[Any]] = cast(Any, np).einsum
    s_dot_kk = einsum("hij,hj->hi", s, kkf)
    new_state = (
        s * wf[:, None, :]
        - s_dot_kk[:, :, None] * (kkf * af)[:, None, :]
        + vf[:, :, None] * ktf[:, None, :]
    ).astype(np.float32)
    y = einsum("hij,hj->hi", new_state, rf).astype(np.float32)
    return new_state, y


def ref_mla_compressed_kv_proj(
    x: ArrayLike,
    w_dkv: ArrayLike,
    w_kr: ArrayLike,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Reference MLA compressed KV & RoPE key projection matching `mla_compressed_kv_proj` WGSL."""
    xf = np.asarray(x, dtype=np.float32)
    dkv = np.asarray(w_dkv, dtype=np.float32)
    kr = np.asarray(w_kr, dtype=np.float32)
    if xf.ndim != 1 or dkv.ndim != 2 or kr.ndim != 2:
        raise ValueError("Expected 1D x and 2D projection matrices w_dkv, w_kr.")
    if dkv.shape[1] != xf.shape[0] or kr.shape[1] != xf.shape[0]:
        raise ValueError(f"Input dim mismatch: x={xf.shape}, w_dkv={dkv.shape}, w_kr={kr.shape}.")
    c_kv = np.asarray(dkv @ xf, dtype=np.float32)
    k_rope = np.asarray(kr @ xf, dtype=np.float32)
    return c_kv, k_rope


def ref_moe_sigmoid_group_topk(
    logits: ArrayLike,
    bias: ArrayLike,
    *,
    n_groups: int,
    topk_groups: int,
    top_k: int,
    routed_scaling: float = 1.0,
) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
    """Reference sigmoid + bias group-limited Top-K MoE router matching `moe_sigmoid_group_topk` WGSL."""
    lf = np.asarray(logits, dtype=np.float32)
    bf = np.asarray(bias, dtype=np.float32)
    if lf.ndim != 1 or bf.shape != lf.shape:
        raise ValueError(f"logits and bias must be matching 1D arrays, got {lf.shape} and {bf.shape}.")
    n_experts = lf.shape[0]
    if n_groups <= 0 or n_experts % n_groups != 0:
        raise ValueError(f"n_experts ({n_experts}) must be divisible by positive n_groups ({n_groups}).")
    if topk_groups <= 0 or topk_groups > n_groups:
        raise ValueError(f"topk_groups ({topk_groups}) must be in [1, {n_groups}].")
    group_size = n_experts // n_groups
    if top_k <= 0 or top_k > topk_groups * group_size:
        raise ValueError(f"top_k ({top_k}) exceeds active expert pool {topk_groups * group_size}.")

    scores = _sigmoid_f32(lf)
    biased = scores + bf
    grouped_biased = biased.reshape(n_groups, group_size)
    if group_size > 1:
        top2 = np.partition(grouped_biased, -2, axis=1)[:, -2:]
        group_scores = np.sum(top2, axis=1)
    else:
        group_scores = grouped_biased[:, 0]

    # Deterministic tie-breaking by ascending group index matching WGSL scan.
    used_groups: set[int] = set()
    active_mask = np.zeros(n_experts, dtype=bool)
    for _ in range(topk_groups):
        best_g = -1
        best_val = -np.inf
        for g in range(n_groups):
            if g not in used_groups and float(group_scores[g]) > best_val:
                best_val = float(group_scores[g])
                best_g = g
        used_groups.add(best_g)
        active_mask[best_g * group_size : (best_g + 1) * group_size] = True

    picked_indices = np.empty(top_k, dtype=np.int32)
    picked_weights = np.empty(top_k, dtype=np.float32)
    available = active_mask.copy()
    for k in range(top_k):
        best_e = -1
        best_b = -np.inf
        for i in range(n_experts):
            if available[i] and float(biased[i]) > best_b:
                best_b = float(biased[i])
                best_e = i
        available[best_e] = False
        picked_indices[k] = best_e
        picked_weights[k] = scores[best_e]

    total_w = float(np.sum(picked_weights))
    if total_w > 0.0:
        picked_weights = (picked_weights * np.float32(routed_scaling / total_w)).astype(np.float32)
    else:
        picked_weights.fill(0.0)
    return picked_indices, picked_weights


def ref_bidirectional_attn_mask(
    scores: ArrayLike,
    padding_mask: ArrayLike,
    *,
    mask_value: float = -1e9,
) -> NDArray[np.float32]:
    """Reference non-causal bidirectional attention mask matching `bidirectional_attn_mask` WGSL."""
    sf = np.array(scores, dtype=np.float32, copy=True)
    pm = np.asarray(padding_mask, dtype=np.uint32)
    if sf.ndim != 3 or sf.shape[1] != sf.shape[2]:
        raise ValueError(f"scores must have shape (n_heads, seq_len, seq_len), got {sf.shape}.")
    if pm.shape != (sf.shape[1],):
        raise ValueError(f"padding_mask must have shape ({sf.shape[1]},), got {pm.shape}.")
    invalid_keys = pm == 0
    sf[:, :, invalid_keys] = np.float32(mask_value)
    return sf


def ref_vit_patch_embed_proj(
    patches: ArrayLike,
    weight: ArrayLike,
    bias: ArrayLike | None = None,
) -> NDArray[np.float32]:
    """Reference ViT patch embedding linear projection matching `vit_patch_embed_proj` WGSL."""
    pf = np.asarray(patches, dtype=np.float32)
    wf = np.asarray(weight, dtype=np.float32)
    if pf.ndim != 2 or wf.ndim != 2:
        raise ValueError(f"Expected 2D patches and weight, got {pf.shape} and {wf.shape}.")
    if pf.shape[1] != wf.shape[1]:
        raise ValueError(f"Patch dim mismatch: patches={pf.shape}, weight={wf.shape}.")
    out = np.asarray(pf @ wf.T, dtype=np.float32)
    if bias is not None:
        bf = np.asarray(bias, dtype=np.float32)
        if bf.shape != (wf.shape[0],):
            raise ValueError(f"Bias shape mismatch: expected ({wf.shape[0]},), got {bf.shape}.")
        out = (out + bf[None, :]).astype(np.float32)
    return out


def pack_bitnet_ternary_2bit(values: ArrayLike) -> NDArray[np.uint32]:
    """Pack ternary weights in {-1, 0, +1} into uint32 words (16 values per word, 2 bits each)."""
    arr = np.asarray(values, dtype=np.int32).reshape(-1)
    if np.any(~np.isin(arr, (-1, 0, 1))):
        raise ValueError("Ternary weights must contain only -1, 0, or +1.")
    n_words = math.ceil(arr.size / 16) if arr.size > 0 else 0
    words = np.zeros(n_words, dtype=np.uint32)
    for i, v in enumerate(arr):
        code = 0 if v == -1 else (2 if v == 1 else 1)
        words[i // 16] |= np.uint32(code << ((i % 16) * 2))
    return words


def ref_bitnet_ternary_dequant_dot(
    packed_codes: ArrayLike,
    x: ArrayLike,
    *,
    scale: float,
    num_elems: int | None = None,
) -> float:
    """Reference BitNet ternary dequant-dot matching `bitnet_ternary_dequant_dot` WGSL."""
    words = np.asarray(packed_codes, dtype=np.uint32).reshape(-1)
    xf = np.asarray(x, dtype=np.float32).reshape(-1)
    n = xf.size if num_elems is None else int(num_elems)
    if n < 0 or n > xf.size:
        raise ValueError(f"num_elems ({n}) must be in [0, {xf.size}].")
    if n > words.size * 16:
        raise ValueError(f"packed_codes holds {words.size * 16} values, fewer than num_elems={n}.")
    total = np.float32(0.0)
    for i in range(n):
        code = int((int(words[i // 16]) >> ((i % 16) * 2)) & 0x3)
        w = np.float32(-1.0) if code == 0 else (np.float32(1.0) if code == 2 else np.float32(0.0))
        total = np.float32(total + w * xf[i])
    return float(total * np.float32(scale))
