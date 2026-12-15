"""T957.1.1 / T1511: DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (MLA) family definition and weight conversion."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

from convert.families.family import refuse
from convert.families.llama import LLAMA

DEEPSEEK_MLA = LLAMA._replace(
    title="DeepSeek MLA",
    gguf="deepseek2",
)


class MlaConfigDict(TypedDict):
    """Canonical DeepSeek MLA configuration extracted from `config.json`."""

    dim: int
    n_heads: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    q_lora_rank: int | None
    rope_theta: float
    rms_norm_eps: float
    max_seq_len: int


def _parse_int(value: object, field: str, *, use_refuse: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"DeepSeek MLA {field} must be an integer, got {value!r}"
        if use_refuse:
            refuse(msg)
        raise ValueError(msg)
    return int(value)


def _parse_positive_int(value: object, field: str, *, use_refuse: bool = False) -> int:
    parsed = _parse_int(value, field, use_refuse=use_refuse)
    if parsed <= 0:
        msg = f"DeepSeek MLA {field} must be positive, got {parsed}"
        if use_refuse:
            refuse(msg)
        raise ValueError(msg)
    return parsed


def _parse_positive_float(value: object, field: str, *, use_refuse: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        msg = f"DeepSeek MLA {field} must be a finite positive number, got {value!r}"
        if use_refuse:
            refuse(msg)
        raise ValueError(msg)
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        msg = f"DeepSeek MLA {field} must be a finite positive number, got {value!r}"
        if use_refuse:
            refuse(msg)
        raise ValueError(msg)
    return parsed


def _validate_mla_dimensions(
    *,
    dim: int,
    n_heads: int,
    kv_lora_rank: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    q_lora_rank: int | None,
    use_refuse: bool = False,
) -> None:
    def _fail(msg: str) -> None:
        if use_refuse:
            refuse(msg)
        raise ValueError(msg)

    if dim <= 0 or n_heads <= 0:
        _fail("DeepSeek MLA requires positive hidden_size and num_attention_heads")
    if kv_lora_rank <= 0 or qk_nope_head_dim <= 0 or qk_rope_head_dim <= 0 or v_head_dim <= 0:
        _fail(
            "DeepSeek MLA requires positive kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, and v_head_dim"
        )
    if qk_rope_head_dim % 2 != 0:
        _fail("DeepSeek MLA requires even qk_rope_head_dim for decoupled RoPE")
    if q_lora_rank is not None and q_lora_rank <= 0:
        _fail("DeepSeek MLA q_lora_rank must be positive when specified")


def extract_mla_config(config: Mapping[str, Any]) -> MlaConfigDict:
    """Extract and validate DeepSeek MLA dimensions from a Hugging Face `config.json`."""
    if not isinstance(config, Mapping):
        refuse("DeepSeek MLA config must be a mapping")

    dim = _parse_int(config.get("hidden_size", 0), "hidden_size", use_refuse=True)
    n_heads = _parse_int(config.get("num_attention_heads", 0), "num_attention_heads", use_refuse=True)
    kv_lora_rank = _parse_int(config.get("kv_lora_rank", 0), "kv_lora_rank", use_refuse=True)
    qk_nope_head_dim = _parse_int(config.get("qk_nope_head_dim", 0), "qk_nope_head_dim", use_refuse=True)
    qk_rope_head_dim = _parse_int(config.get("qk_rope_head_dim", 0), "qk_rope_head_dim", use_refuse=True)
    v_head_dim = _parse_int(config.get("v_head_dim", 0), "v_head_dim", use_refuse=True)
    q_lora_rank_raw = config.get("q_lora_rank")
    q_lora_rank: int | None = (
        _parse_int(q_lora_rank_raw, "q_lora_rank", use_refuse=True) if q_lora_rank_raw is not None else None
    )

    _validate_mla_dimensions(
        dim=dim,
        n_heads=n_heads,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=qk_nope_head_dim,
        qk_rope_head_dim=qk_rope_head_dim,
        v_head_dim=v_head_dim,
        q_lora_rank=q_lora_rank,
        use_refuse=True,
    )

    rope_theta = _parse_positive_float(config.get("rope_theta", 10000.0), "rope_theta", use_refuse=True)
    rms_norm_eps = _parse_positive_float(config.get("rms_norm_eps", 1e-6), "rms_norm_eps", use_refuse=True)
    max_seq_len = _parse_positive_int(
        config.get("max_position_embeddings", 4096), "max_position_embeddings", use_refuse=True
    )

    return {
        "dim": dim,
        "n_heads": n_heads,
        "kv_lora_rank": kv_lora_rank,
        "qk_nope_head_dim": qk_nope_head_dim,
        "qk_rope_head_dim": qk_rope_head_dim,
        "v_head_dim": v_head_dim,
        "q_lora_rank": q_lora_rank,
        "rope_theta": rope_theta,
        "rms_norm_eps": rms_norm_eps,
        "max_seq_len": max_seq_len,
    }


def _pick_tensor(tensors: Mapping[str, ArrayLike], candidates: tuple[str, ...]) -> NDArray[np.float32] | None:
    for name in candidates:
        if name in tensors:
            raw = tensors[name]
            if raw is None:
                raise ValueError(f"Tensor {name!r} is None")
            try:
                arr = np.asarray(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid tensor data for {name!r}: {exc}") from exc
            if arr.dtype == np.bool_ or not (
                np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
            ):
                raise ValueError(f"Tensor {name!r} has non-numeric dtype {arr.dtype}")
            with np.errstate(over="ignore", invalid="ignore"):
                f32: NDArray[np.float32] = np.asarray(arr, dtype=np.float32)
            if not np.all(np.isfinite(f32)):
                raise ValueError(f"Tensor {name!r} contains non-finite values (NaN or Inf)")
            return f32
    return None


def convert_mla_weights(
    tensors: Mapping[str, ArrayLike],
    mla_cfg: Mapping[str, Any],
    *,
    layer_idx: int = 0,
) -> dict[str, NDArray[np.float32]]:
    """Convert Hugging Face or GGUF DeepSeek MLA layer weights into canonical engine tensors.

    Handles:
    - `kv_a_proj_with_mqa` -> split into `w_dkv` `(kv_lora_rank, dim)` and `w_kr` `(qk_rope_head_dim, dim)`
    - `kv_a_layernorm` -> `kv_a_norm` `(kv_lora_rank,)`
    - `kv_b_proj` -> split per head into `w_uk` `(n_heads, qk_nope_head_dim, kv_lora_rank)` and
      `w_uv` `(n_heads, v_head_dim, kv_lora_rank)`
    - `q_proj` (direct) OR `q_a_proj` + `q_a_layernorm` + `q_b_proj` (low-rank Q)
    - `o_proj` -> `w_o` `(dim, n_heads * v_head_dim)`
    """
    if not isinstance(tensors, Mapping):
        raise TypeError("tensors must be a mapping")
    if not isinstance(mla_cfg, Mapping):
        raise TypeError("mla_cfg must be a mapping")

    layer_idx_int = _parse_int(layer_idx, "layer_idx")
    if layer_idx_int < 0:
        raise ValueError(f"layer_idx must be non-negative, got {layer_idx_int}")

    required_keys = ("dim", "n_heads", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
    for key in required_keys:
        if key not in mla_cfg:
            raise KeyError(f"Missing required MLA config key: {key!r}")

    dim = _parse_int(mla_cfg["dim"], "dim")
    n_heads = _parse_int(mla_cfg["n_heads"], "n_heads")
    kv_lora_rank = _parse_int(mla_cfg["kv_lora_rank"], "kv_lora_rank")
    d_nope = _parse_int(mla_cfg["qk_nope_head_dim"], "qk_nope_head_dim")
    d_rope = _parse_int(mla_cfg["qk_rope_head_dim"], "qk_rope_head_dim")
    d_v = _parse_int(mla_cfg["v_head_dim"], "v_head_dim")
    q_lora_rank_raw = mla_cfg.get("q_lora_rank")
    q_lora_rank: int | None = _parse_int(q_lora_rank_raw, "q_lora_rank") if q_lora_rank_raw is not None else None

    _validate_mla_dimensions(
        dim=dim,
        n_heads=n_heads,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=d_nope,
        qk_rope_head_dim=d_rope,
        v_head_dim=d_v,
        q_lora_rank=q_lora_rank,
    )

    hf = f"model.layers.{layer_idx_int}.self_attn."
    gguf = f"blk.{layer_idx_int}."

    kv_a = _pick_tensor(
        tensors,
        (
            f"{hf}kv_a_proj_with_mqa.weight",
            f"{gguf}attn_kv_a_mqa.weight",
            "kv_a_proj_with_mqa.weight",
        ),
    )
    if kv_a is None:
        raise KeyError(f"Missing kv_a_proj_with_mqa weight for layer {layer_idx_int}")
    expected_kv_a = (kv_lora_rank + d_rope, dim)
    if kv_a.shape != expected_kv_a:
        raise ValueError(f"kv_a_proj_with_mqa shape {kv_a.shape} != expected {expected_kv_a}")

    kv_a_norm = _pick_tensor(
        tensors,
        (
            f"{hf}kv_a_layernorm.weight",
            f"{gguf}attn_kv_a_norm.weight",
            "kv_a_layernorm.weight",
        ),
    )
    if kv_a_norm is None:
        kv_a_norm = np.ones((kv_lora_rank,), dtype=np.float32)
    elif kv_a_norm.shape != (kv_lora_rank,):
        raise ValueError(f"kv_a_layernorm shape {kv_a_norm.shape} != ({kv_lora_rank},)")

    kv_b = _pick_tensor(
        tensors,
        (
            f"{hf}kv_b_proj.weight",
            f"{gguf}attn_kv_b.weight",
            "kv_b_proj.weight",
        ),
    )
    if kv_b is None:
        raise KeyError(f"Missing kv_b_proj weight for layer {layer_idx_int}")
    expected_kv_b = (n_heads * (d_nope + d_v), kv_lora_rank)
    if kv_b.shape != expected_kv_b:
        raise ValueError(f"kv_b_proj shape {kv_b.shape} != expected {expected_kv_b}")

    kv_b_heads = kv_b.reshape(n_heads, d_nope + d_v, kv_lora_rank)
    w_uk: NDArray[np.float32] = np.ascontiguousarray(kv_b_heads[:, :d_nope, :], dtype=np.float32)
    w_uv: NDArray[np.float32] = np.ascontiguousarray(kv_b_heads[:, d_nope:, :], dtype=np.float32)

    w_o = _pick_tensor(
        tensors,
        (
            f"{hf}o_proj.weight",
            f"{gguf}attn_output.weight",
            "o_proj.weight",
        ),
    )
    if w_o is None:
        raise KeyError(f"Missing o_proj weight for layer {layer_idx_int}")
    expected_wo = (dim, n_heads * d_v)
    if w_o.shape != expected_wo:
        raise ValueError(f"o_proj shape {w_o.shape} != expected {expected_wo}")

    out: dict[str, NDArray[np.float32]] = {
        "w_dkv": np.ascontiguousarray(kv_a[:kv_lora_rank, :], dtype=np.float32),
        "w_kr": np.ascontiguousarray(kv_a[kv_lora_rank:, :], dtype=np.float32),
        "kv_a_norm": np.ascontiguousarray(kv_a_norm, dtype=np.float32),
        "kv_b_proj": np.ascontiguousarray(kv_b, dtype=np.float32),
        "w_uk": w_uk,
        "w_uv": w_uv,
        "w_o": np.ascontiguousarray(w_o, dtype=np.float32),
    }

    q_head_dim = d_nope + d_rope
    if q_lora_rank is not None:
        q_a = _pick_tensor(tensors, (f"{hf}q_a_proj.weight", f"{gguf}attn_q_a.weight", "q_a_proj.weight"))
        q_b = _pick_tensor(tensors, (f"{hf}q_b_proj.weight", f"{gguf}attn_q_b.weight", "q_b_proj.weight"))
        q_norm = _pick_tensor(
            tensors, (f"{hf}q_a_layernorm.weight", f"{gguf}attn_q_a_norm.weight", "q_a_layernorm.weight")
        )
        if q_a is None or q_b is None:
            raise KeyError(f"Missing q_a_proj or q_b_proj weight for low-rank Q layer {layer_idx_int}")
        if q_a.shape != (q_lora_rank, dim):
            raise ValueError(f"q_a_proj shape {q_a.shape} != ({q_lora_rank}, {dim})")
        if q_b.shape != (n_heads * q_head_dim, q_lora_rank):
            raise ValueError(f"q_b_proj shape {q_b.shape} != ({n_heads * q_head_dim}, {q_lora_rank})")
        if q_norm is None:
            q_norm = np.ones((q_lora_rank,), dtype=np.float32)
        elif q_norm.shape != (q_lora_rank,):
            raise ValueError(f"q_a_layernorm shape {q_norm.shape} != ({q_lora_rank},)")
        out["w_dq"] = np.ascontiguousarray(q_a, dtype=np.float32)
        out["q_a_norm"] = np.ascontiguousarray(q_norm, dtype=np.float32)
        out["w_uq"] = np.ascontiguousarray(q_b, dtype=np.float32)
    else:
        q_proj = _pick_tensor(tensors, (f"{hf}q_proj.weight", f"{gguf}attn_q.weight", "q_proj.weight"))
        if q_proj is None:
            raise KeyError(f"Missing q_proj weight for layer {layer_idx_int}")
        if q_proj.shape != (n_heads * q_head_dim, dim):
            raise ValueError(f"q_proj shape {q_proj.shape} != ({n_heads * q_head_dim}, {dim})")
        out["w_q"] = np.ascontiguousarray(q_proj, dtype=np.float32)

    return out
