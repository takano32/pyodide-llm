"""T618, T1526: Qwen v1 (`qwen`: QWenLMHeadModel, e.g. rinna/nekomata-7b) converter family.

Uses the "llama" layout with bias=True (q/k/v biases from fused attn.c_attn.bias), RMSNorm (ln_1, ln_2, ln_f), and
SwiGLU where mlp.w2 is the SiLU gate, mlp.w1 is the up projection, and mlp.c_proj is the down projection (each
intermediate_size // 2 wide in config.json).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, cast

from convert.families.family import Family, refuse
from convert.families.llama import check, gguf_config


class _Qwen1Dims(Protocol):
    q_dim: int
    kv_dim: int
    n_heads: int
    n_kv_heads: int


def _require_mapping(config: object, *, caller: str) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        raise TypeError(f"{caller}: expected a mapping for config, got {type(config).__name__}")
    return cast(Mapping[str, Any], config)


def _parse_bool(value: object, *, field: str, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{field}: expected boolean, got {type(value).__name__}")


def _parse_positive_int(value: object, *, field: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{field}: boolean value is not a valid integer")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field}: empty string is not a valid integer")
        try:
            parsed = int(stripped, 10)
        except ValueError as exc:
            raise ValueError(f"{field}: invalid integer {value!r}") from exc
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{field}: non-integral float {value!r}")
        parsed = int(value)
    else:
        raise ValueError(f"{field}: expected integer, got {type(value).__name__}")
    if parsed <= 0:
        raise ValueError(f"{field}: must be positive, got {parsed}")
    return parsed


def _parse_finite_float(value: object, *, field: str, default: float, positive: bool = False) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{field}: boolean value is not a valid float")
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field}: empty string is not a valid float")
        try:
            parsed = float(stripped)
        except ValueError as exc:
            raise ValueError(f"{field}: invalid float {value!r}") from exc
    else:
        raise ValueError(f"{field}: expected float, got {type(value).__name__}")
    if not math.isfinite(parsed):
        raise ValueError(f"{field}: must be finite, got {parsed!r}")
    if positive and parsed <= 0.0:
        raise ValueError(f"{field}: must be positive, got {parsed!r}")
    return parsed


def _parse_eos_token_id(value: object, *, default: int = 151643) -> int | list[int]:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError("eos_token_id: boolean value is not a valid token id")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"eos_token_id: must be non-negative, got {value}")
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        seq = cast(Sequence[Any], value)
        if len(seq) == 0:
            raise ValueError("eos_token_id: sequence must not be empty")
        ids: list[int] = []
        for idx, item in enumerate(seq):
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ValueError(f"eos_token_id[{idx}]: must be a non-negative integer, got {item!r}")
            ids.append(item)
        return ids
    raise ValueError(f"eos_token_id: expected non-negative int or sequence of ints, got {type(value).__name__}")


def _require_dim_int(d: object, attr: str) -> int:
    if not hasattr(d, attr):
        raise TypeError(f"qwen1_sources: dims object missing required attribute {attr!r}")
    val = getattr(d, attr)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"qwen1_sources: dims.{attr} must be a positive integer, got {val!r}")
    return val


def qwen1_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """T618: normalize Qwen v1 config.json keys to standard Llama converter keys. Twice is once."""
    cfg = _require_mapping(config, caller="qwen1_config")
    half_ffn = _parse_bool(cfg.get("qwen1_half_ffn"), field="qwen1_half_ffn", default=True)

    inter_raw = cfg.get("intermediate_size")
    inter: int | None
    if inter_raw is None:
        inter = None
    else:
        inter = _parse_positive_int(inter_raw, field="intermediate_size", default=0)
        if half_ffn:
            if inter < 2:
                raise ValueError(f"intermediate_size: must be >= 2 before halving, got {inter}")
            inter = inter // 2

    n_heads_raw = cfg.get("num_attention_heads")
    n_heads = _parse_positive_int(n_heads_raw, field="num_attention_heads", default=0) if n_heads_raw is not None else None
    n_kv_raw = cfg.get("num_key_value_heads", n_heads)
    n_kv = _parse_positive_int(n_kv_raw, field="num_key_value_heads", default=0) if n_kv_raw is not None else None

    raw_eps = cfg["layer_norm_epsilon"] if cfg.get("layer_norm_epsilon") is not None else cfg.get("rms_norm_eps")
    rms_norm_eps = _parse_finite_float(raw_eps, field="rms_norm_eps", default=1e-6, positive=True)

    raw_theta = cfg["rotary_emb_base"] if cfg.get("rotary_emb_base") is not None else cfg.get("rope_theta")
    rope_theta = _parse_finite_float(raw_theta, field="rope_theta", default=10000.0, positive=True)

    raw_seq = cfg["seq_length"] if cfg.get("seq_length") is not None else cfg.get("max_position_embeddings")
    max_position_embeddings = _parse_positive_int(raw_seq, field="max_position_embeddings", default=8192)

    tie_word_embeddings = _parse_bool(cfg.get("tie_word_embeddings"), field="tie_word_embeddings", default=False)
    eos_token_id = _parse_eos_token_id(cfg.get("eos_token_id"), default=151643)

    return {
        **cfg,
        "intermediate_size": inter,
        "qwen1_half_ffn": False,
        "num_key_value_heads": n_kv,
        "rms_norm_eps": rms_norm_eps,
        "rope_theta": rope_theta,
        "max_position_embeddings": max_position_embeddings,
        "tie_word_embeddings": tie_word_embeddings,
        "eos_token_id": eos_token_id,
    }


def qwen1_check(config: Mapping[str, Any]) -> None:
    """T618: check Qwen v1 config constraints supported by the engine."""
    cfg = _require_mapping(config, caller="qwen1_check")
    check(cfg)
    no_bias = _parse_bool(cfg.get("no_bias"), field="no_bias", default=True)
    if not no_bias:
        refuse("its output and MLP projections have biases")
    rotary_pct = _parse_finite_float(cfg.get("rotary_pct"), field="rotary_pct", default=1.0)
    if rotary_pct != 1.0:
        refuse("it turns only part of each head by RoPE")


def qwen1_sources(d: _Qwen1Dims, prefix: str, rotary: Any) -> dict[str, tuple[str, Any]]:
    """T618: QWenLMHeadModel tensor names. c_attn is fused [Q, K, V] with bias; mlp.w2 is the SiLU gate and mlp.w1 is up."""
    q_dim = _require_dim_int(d, "q_dim")
    kv_dim = _require_dim_int(d, "kv_dim")
    n_heads = _require_dim_int(d, "n_heads")
    n_kv_heads = _require_dim_int(d, "n_kv_heads")

    def layer(name: str, transform: Any = None) -> tuple[str, Any]:
        return ("transformer.h.{}." + name, transform)

    rows = q_dim + 2 * kv_dim
    return {
        "token_embedding_table": ("transformer.wte.weight", None),
        "rms_att_weight": layer("ln_1.weight"),
        "wq": layer("attn.c_attn.weight", (("rows", 0, q_dim, rows), ("permute", n_heads))),
        "wk": layer("attn.c_attn.weight", (("rows", q_dim, q_dim + kv_dim, rows), ("permute", n_kv_heads))),
        "wv": layer("attn.c_attn.weight", ("rows", q_dim + kv_dim, rows, rows)),
        "bq": layer("attn.c_attn.bias", (("rows", 0, q_dim, rows), ("permute", n_heads))),
        "bk": layer("attn.c_attn.bias", (("rows", q_dim, q_dim + kv_dim, rows), ("permute", n_kv_heads))),
        "bv": layer("attn.c_attn.bias", ("rows", q_dim + kv_dim, rows, rows)),
        "wo": layer("attn.c_proj.weight"),
        "rms_ffn_weight": layer("ln_2.weight"),
        "w1": layer("mlp.w2.weight"),
        "w2": layer("mlp.c_proj.weight"),
        "w3": layer("mlp.w1.weight"),
        "rms_final_weight": ("transformer.ln_f.weight", None),
        "wcls": ("lm_head.weight", None),
    }


def qwen1_gguf_config(key: Callable[..., Any], tensors: Any) -> dict[str, Any]:
    """T618: llama.cpp GGUF metadata for Qwen v1 (feed_forward_length is already the halved width)."""
    if not callable(key):
        raise TypeError(f"qwen1_gguf_config: key lookup must be callable, got {type(key).__name__}")
    config = gguf_config(key, tensors)
    if not isinstance(cast(object, config), dict):
        raise TypeError(f"qwen1_gguf_config: expected dict from gguf_config, got {type(config).__name__}")
    config.update(qwen1_half_ffn=False, no_bias=True, rotary_pct=1.0)
    return config


def _qwen1_has_bias(_config: Mapping[str, Any]) -> bool:
    return True


QWEN1 = Family(
    "Qwen",
    "llama",
    qwen1_sources,
    qwen1_check,
    before=qwen1_config,
    form={"bias": _qwen1_has_bias},
    gguf="qwen",
    gguf_config=qwen1_gguf_config,
    gguf_names=(
        {
            "token_embd.weight": "transformer.wte.weight",
            "output_norm.weight": "transformer.ln_f.weight",
            "output.weight": "lm_head.weight",
        },
        "transformer.h.{}.",
        {
            "attn_norm": "ln_1",
            "ffn_norm": "ln_2",
            "attn_qkv": "attn.c_attn",
            "attn_output": "attn.c_proj",
            "ffn_gate": "mlp.w2",
            "ffn_up": "mlp.w1",
            "ffn_down": "mlp.c_proj",
        },
    ),
)
