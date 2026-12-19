"""InternLM2 (`internlm2`) and InternLM3 (`internlm3`) family definitions (T3066).

Shanghai AI Laboratory's InternLM families:
- `internlm2` (InternLM2 / InternLM2.5): Uses grouped interleaved QKV projection
  `model.layers.{}.attention.wqkv.weight` with shape
  `[n_kv_heads * (n_rep + 2) * head_dim, hidden]` (logically
  `[n_kv_heads, n_rep + 2, head_dim, hidden]`), split cleanly into `wq` (slots `:n_rep`),
  `wk` (slot `n_rep`), and `wv` (slot `n_rep + 1`), along with `attention.wo`,
  `feed_forward.{w1,w2,w3}`, `attention_norm`, `ffn_norm`, `model.tok_embeddings`,
  `model.norm`, and `output.weight`. Optional QKV bias (`wqkv.bias`) is supported.
  GGUF mapping uses `general.architecture == "internlm2"` with split `attn_q`/`attn_k`/`attn_v`.
- `internlm3` (InternLM3): Uses standard Llama-style naming (`model.layers.{}.self_attn.*`,
  `mlp.*`, `model.embed_tokens`, `lm_head.weight`), executing on the `llama` layout with
  `internlm3` aliased to `llama` for GGUF.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, cast

from convert.families.family import Family, refuse
from convert.families.llama import LLAMA, check, gguf_config, gguf_turned

_UNFUSED_PREFIX: Final[str] = "unfused:"


def _require_mapping(config: Any, label: str = "config.json") -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        refuse(f"its {label} is not a mapping")
    return cast(Mapping[str, Any], config)


def internlm2_prefix(source: Any) -> str:
    """Detect unfused GGUF-mapped InternLM2 sources (`attention.q_proj.weight` without `attention.wqkv.weight`)."""
    if (
        "model.layers.0.attention.q_proj.weight" in source
        and "model.layers.0.attention.wqkv.weight" not in source
    ):
        return _UNFUSED_PREFIX
    return ""


def internlm2_has_bias(source: Any) -> bool:
    """Whether this InternLM2 checkpoint includes QKV attention bias."""
    return (
        "model.layers.0.attention.wqkv.bias" in source
        or "model.layers.0.attention.q_proj.bias" in source
    )


def internlm2_found(source: Any) -> dict[str, bool]:
    """InternLM2 supports optional QKV bias, and never has QK-Norm."""
    return {"bias": internlm2_has_bias(source), "qk_norm": False}


def internlm2_check(config: Mapping[str, Any]) -> None:
    """Validate InternLM2 configuration: SiLU activation, optional attention bias, no MLP bias/sliding window."""
    cfg = _require_mapping(config)
    for bias_key in ("bias", "attention_bias"):
        bias = cfg.get(bias_key)
        if bias is not None and not isinstance(bias, bool):
            refuse(f"its {bias_key} is {bias!r}, not a boolean")
    mlp_bias = cfg.get("mlp_bias")
    if mlp_bias is not None and (not isinstance(mlp_bias, bool) or mlp_bias):
        refuse("its layers have biases")
    check(cfg, biased=True)


def internlm2_sources(d: Any, prefix: str, rotary: Any) -> dict[str, tuple[str, Any]]:
    """InternLM2 safetensors (grouped interleaved `wqkv`) or GGUF-mapped unfused `q_proj`/`k_proj`/`v_proj`."""
    layer = "model.layers.{}."
    raw_prefix = cast(object, prefix)
    unfused = isinstance(raw_prefix, str) and raw_prefix.startswith(_UNFUSED_PREFIX)
    if unfused:
        qkv_sources: dict[str, tuple[str, Any]] = {
            "wq": (layer + "attention.q_proj.weight", ("permute", d.n_heads)),
            "wk": (layer + "attention.k_proj.weight", ("permute", d.n_kv_heads)),
            "wv": (layer + "attention.v_proj.weight", None),
            "bq": (layer + "attention.q_proj.bias", ("permute", d.n_heads)),
            "bk": (layer + "attention.k_proj.bias", ("permute", d.n_kv_heads)),
            "bv": (layer + "attention.v_proj.bias", None),
        }
    else:
        qkv_sources = {
            "wq": (
                layer + "attention.wqkv.weight",
                (("group_qkv", "q", d.n_heads, d.n_kv_heads), ("permute", d.n_heads)),
            ),
            "wk": (
                layer + "attention.wqkv.weight",
                (("group_qkv", "k", d.n_heads, d.n_kv_heads), ("permute", d.n_kv_heads)),
            ),
            "wv": (
                layer + "attention.wqkv.weight",
                ("group_qkv", "v", d.n_heads, d.n_kv_heads),
            ),
            "bq": (
                layer + "attention.wqkv.bias",
                (("group_qkv", "q", d.n_heads, d.n_kv_heads), ("permute", d.n_heads)),
            ),
            "bk": (
                layer + "attention.wqkv.bias",
                (("group_qkv", "k", d.n_heads, d.n_kv_heads), ("permute", d.n_kv_heads)),
            ),
            "bv": (
                layer + "attention.wqkv.bias",
                ("group_qkv", "v", d.n_heads, d.n_kv_heads),
            ),
        }
    return {
        "token_embedding_table": ("model.tok_embeddings.weight", None),
        "rms_att_weight": (layer + "attention_norm.weight", None),
        **qkv_sources,
        "wo": (layer + "attention.wo.weight", None),
        "rms_ffn_weight": (layer + "ffn_norm.weight", None),
        "w1": (layer + "feed_forward.w1.weight", None),
        "w2": (layer + "feed_forward.w2.weight", None),
        "w3": (layer + "feed_forward.w3.weight", None),
        "rms_final_weight": ("model.norm.weight", None),
        "wcls": ("output.weight", None),
    }


INTERNLM2_GGUF_NAMES: dict[str, str] = {
    "token_embd.weight": "model.tok_embeddings.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "output.weight",
}

INTERNLM2_GGUF_LAYER: dict[str, str] = {
    "attn_norm": "attention_norm",
    "ffn_norm": "ffn_norm",
    "attn_q": "attention.q_proj",
    "attn_k": "attention.k_proj",
    "attn_v": "attention.v_proj",
    "attn_output": "attention.wo",
    "ffn_gate": "feed_forward.w1",
    "ffn_down": "feed_forward.w2",
    "ffn_up": "feed_forward.w3",
}

INTERNLM2: Family = Family(
    "InternLM2",
    "internlm2",
    internlm2_sources,
    internlm2_check,
    found=internlm2_found,
    prefix=internlm2_prefix,
    classifier="output.weight",
    free_heads=True,
    scaled=True,
    gguf="internlm2",
    gguf_names=(INTERNLM2_GGUF_NAMES, "model.layers.{}.", INTERNLM2_GGUF_LAYER),
    gguf_config=gguf_config,
    gguf_marks=gguf_turned,
)

# InternLM3 shares Llama's safetensors naming, layout, and GGUF mapping (aliased via GGUF_ARCH_ALIASES).
INTERNLM3: Family = LLAMA._replace(title="InternLM3", arch="internlm3", gguf=None)

__all__ = [
    "INTERNLM2",
    "INTERNLM2_GGUF_LAYER",
    "INTERNLM2_GGUF_NAMES",
    "INTERNLM3",
    "internlm2_check",
    "internlm2_found",
    "internlm2_has_bias",
    "internlm2_prefix",
    "internlm2_sources",
]
