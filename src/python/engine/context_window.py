"""Attention Sink sliding-window KV compression and middle-turn summary fallback (T936.1)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class AttentionSinkPlan:
    total_len: int
    max_seq_len: int
    sink_tokens: int
    dropped_tokens: int
    new_len: int
    needs_compression: bool


def compute_sink_window(
    total_len: int,
    max_seq_len: int,
    *,
    sink_tokens: int = 4,
    reserve_tokens: int = 0,
) -> AttentionSinkPlan:
    """Compute Attention Sink + sliding window boundaries when context exceeds max_seq_len."""
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
    if total_len < 0:
        raise ValueError(f"total_len must be non-negative, got {total_len}")
    if sink_tokens < 0:
        raise ValueError(f"sink_tokens must be non-negative, got {sink_tokens}")
    if reserve_tokens < 0 or reserve_tokens >= max_seq_len:
        raise ValueError(f"reserve_tokens must be in [0, {max_seq_len}), got {reserve_tokens}")

    target_len = max_seq_len - reserve_tokens
    effective_sink = min(sink_tokens, target_len - 1, total_len) if target_len > 1 else 0
    if total_len <= target_len:
        return AttentionSinkPlan(
            total_len=total_len,
            max_seq_len=max_seq_len,
            sink_tokens=effective_sink,
            dropped_tokens=0,
            new_len=total_len,
            needs_compression=False,
        )

    dropped = total_len - target_len
    return AttentionSinkPlan(
        total_len=total_len,
        max_seq_len=max_seq_len,
        sink_tokens=effective_sink,
        dropped_tokens=dropped,
        new_len=target_len,
        needs_compression=True,
    )


def apply_rope_phase_shift(
    keys: NDArray[Any],
    pos_delta: int,
    *,
    head_dim: int | None = None,
    rope_theta: float = 10000.0,
) -> NDArray[Any]:
    """Apply a uniform RoPE relative position shift `pos_delta` to cached key vectors.

    `keys` has shape `(..., seq_len, kv_dim)`. When `pos_delta` is negative (e.g. `-dropped`),
    each rotated pair `(k_even, k_odd)` is rotated back by `pos_delta * inv_freq` so keys
    shifted earlier in the cache retain exact relative RoPE phase.
    """
    arr = np.asarray(keys, dtype=np.float32)
    if pos_delta == 0 or arr.size == 0:
        return arr.copy()
    kv_dim = arr.shape[-1]
    hdim = head_dim if head_dim is not None else kv_dim
    if hdim <= 0 or hdim % 2 != 0 or kv_dim % hdim != 0:
        raise ValueError(f"Invalid head_dim={hdim} for kv_dim={kv_dim}")

    n_heads = kv_dim // hdim
    half = hdim // 2
    freqs = 1.0 / (rope_theta ** (np.arange(0, hdim, 2, dtype=np.float64) / hdim))
    angles = np.float64(pos_delta) * freqs
    cos_a = np.cos(angles).astype(np.float32)
    sin_a = np.sin(angles).astype(np.float32)

    reshaped = arr.reshape(*arr.shape[:-1], n_heads, half, 2)
    x0 = reshaped[..., 0]
    x1 = reshaped[..., 1]
    out0 = x0 * cos_a - x1 * sin_a
    out1 = x0 * sin_a + x1 * cos_a
    out = np.stack([out0, out1], axis=-1).reshape(arr.shape)
    return np.ascontiguousarray(out, dtype=np.float32)


def slide_kv_cache(
    k_cache: NDArray[Any],
    v_cache: NDArray[Any],
    *,
    max_seq_len: int,
    sink_tokens: int = 4,
    reserve_tokens: int = 0,
    head_dim: int | None = None,
    rope_theta: float = 10000.0,
) -> tuple[NDArray[Any], NDArray[Any], AttentionSinkPlan]:
    """Compact `(K, V)` caches along axis `-2` keeping `[0:sink]` + shifted recent tail."""
    k_arr = np.asarray(k_cache, dtype=np.float32)
    v_arr = np.asarray(v_cache, dtype=np.float32)
    if k_arr.shape != v_arr.shape or k_arr.ndim < 2:
        raise ValueError(f"k_cache and v_cache must have matching >=2D shapes, got {k_arr.shape} vs {v_arr.shape}")

    total_len = k_arr.shape[-2]
    plan = compute_sink_window(
        total_len,
        max_seq_len,
        sink_tokens=sink_tokens,
        reserve_tokens=reserve_tokens,
    )
    if not plan.needs_compression:
        return k_arr.copy(), v_arr.copy(), plan

    sink = plan.sink_tokens
    tail_start = sink + plan.dropped_tokens

    k_sink = k_arr[..., :sink, :]
    v_sink = v_arr[..., :sink, :]
    k_tail = k_arr[..., tail_start:, :]
    v_tail = v_arr[..., tail_start:, :]

    # Shift RoPE phase of the retained tail by -dropped_tokens so its positions match [sink .. new_len-1]
    k_tail_shifted: NDArray[Any] = apply_rope_phase_shift(
        k_tail,
        -plan.dropped_tokens,
        head_dim=head_dim,
        rope_theta=rope_theta,
    )

    new_k = np.concatenate([k_sink, k_tail_shifted], axis=-2)
    new_v = np.concatenate([v_sink, v_tail], axis=-2)
    return np.ascontiguousarray(new_k, dtype=np.float32), np.ascontiguousarray(new_v, dtype=np.float32), plan


def _default_token_count(text: str) -> int:
    # Lightweight deterministic token estimator (~4 chars per token, minimum 1 for non-empty)
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _default_summarizer(dropped: Sequence[dict[str, str]]) -> str:
    snippets: list[str] = []
    for msg in dropped:
        role = msg.get("role", "user")
        content = " ".join(msg.get("content", "").split())
        if len(content) > 60:
            content = content[:57] + "..."
        snippets.append(f"{role}: {content}")
    return "[Earlier turns compacted] " + " | ".join(snippets)


def compress_middle_turns(
    messages: Sequence[dict[str, str]],
    *,
    max_tokens: int,
    keep_recent: int = 2,
    token_counter: Callable[[str], int] | None = None,
    summarizer: Callable[[Sequence[dict[str, str]]], str] | None = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Fallback compression for non-sliding models: preserve system prompt(s) and recent turns,
    summarizing middle turns when total estimated tokens exceed `max_tokens`.
    """
    counter = token_counter or _default_token_count
    summarize = summarizer or _default_summarizer

    msg_list = [dict(m) for m in messages]
    total_before = sum(counter(m.get("content", "")) for m in msg_list)
    if total_before <= max_tokens:
        return msg_list, {
            "compressed": False,
            "tokens_before": total_before,
            "tokens_after": total_before,
            "dropped_turns": 0,
            "dropped_tokens": 0,
        }

    # Separate leading system messages (immutable) from conversation turns
    sys_end = 0
    while sys_end < len(msg_list) and msg_list[sys_end].get("role") == "system":
        sys_end += 1
    system_msgs = msg_list[:sys_end]
    conv_msgs = msg_list[sys_end:]

    if len(conv_msgs) <= keep_recent:
        return msg_list, {
            "compressed": False,
            "tokens_before": total_before,
            "tokens_after": total_before,
            "dropped_turns": 0,
            "dropped_tokens": 0,
        }

    middle = conv_msgs[:-keep_recent] if keep_recent > 0 else conv_msgs
    recent = conv_msgs[-keep_recent:] if keep_recent > 0 else []
    summary_text = summarize(middle)
    summary_msg = {"role": "system", "content": summary_text}

    compacted = [*system_msgs, summary_msg, *recent]
    total_after = sum(counter(m.get("content", "")) for m in compacted)
    return compacted, {
        "compressed": True,
        "tokens_before": total_before,
        "tokens_after": total_after,
        "dropped_turns": len(middle),
        "dropped_tokens": max(0, total_before - total_after),
    }
