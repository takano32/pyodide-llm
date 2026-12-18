"""T3099: Standalone SSM / Recurrent converter family definitions and config normalization.

Covers:
- `mamba` (`MambaForCausalLM`, GGUF `"mamba"`)
- `mamba2` (`Mamba2ForCausalLM`, GGUF `"mamba2"`)
- `falcon_mamba` (`FalconMambaForCausalLM`, GGUF `"falcon_mamba"`)
- `zamba` (`ZambaForCausalLM`, GGUF `"zamba"`)
- `zamba2` (`Zamba2ForCausalLM`, GGUF `"zamba2"`)
- `recurrent_gemma` (`RecurrentGemmaForCausalLM`, GGUF `"recurrent_gemma"`)
- `rwkv6` (`Rwkv6ForCausalLM`, GGUF `"rwkv6"`)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from convert.families.family import Family, refuse
from convert.families.gpt2 import GPT2
from convert.families.llama import LLAMA

DEFAULT_MAMBA1_STATE_SIZE: Final[int] = 16
DEFAULT_MAMBA2_STATE_SIZE: Final[int] = 128
DEFAULT_ZAMBA2_STATE_SIZE: Final[int] = 64
DEFAULT_CONV_KERNEL: Final[int] = 4
DEFAULT_EXPAND: Final[int] = 2
DEFAULT_MAMBA2_HEAD_DIM: Final[int] = 64
DEFAULT_MAMBA2_N_GROUPS: Final[int] = 1
DEFAULT_MAMBA2_CHUNK_SIZE: Final[int] = 256
DEFAULT_RWKV6_HEAD_SIZE: Final[int] = 64
DEFAULT_NORM_EPS: Final[float] = 1e-5
DEFAULT_RECURRENT_GEMMA_NORM_EPS: Final[float] = 1e-6
DEFAULT_ATTENTION_WINDOW_SIZE: Final[int] = 2048


@dataclass(frozen=True)
class SSMRecurrentSpec:
    """Safetensors and GGUF mapping specification for a standalone SSM / Recurrent architecture."""

    model_type: str
    title: str
    hf_architecture: str
    gguf_arch: str
    kind: str  # "mamba1" | "mamba2" | "rg_lru" | "rwkv6"
    layer_prefix: str
    hf_tensors: Mapping[str, str]
    gguf_tensors: Mapping[str, str]
    default_state_size: int = DEFAULT_MAMBA1_STATE_SIZE
    default_conv_kernel: int = DEFAULT_CONV_KERNEL
    default_norm_eps: float = DEFAULT_NORM_EPS
    norm_before_gate: bool = False
    shared_attn: bool = False
    has_mixer_rms: bool = False


def _mamba1_hf_map(module_name: str, *, prefix: str = "backbone.layers.{i}.") -> dict[str, str]:
    base = f"{prefix}{module_name}"
    return {
        "embed_tokens": "backbone.embeddings.weight",
        "norm": f"{prefix}norm.weight",
        "in_proj": f"{base}.in_proj.weight",
        "x_proj": f"{base}.x_proj.weight",
        "dt_proj": f"{base}.dt_proj.weight",
        "dt_bias": f"{base}.dt_proj.bias",
        "conv1d_weight": f"{base}.conv1d.weight",
        "conv1d_bias": f"{base}.conv1d.bias",
        "A_log": f"{base}.A_log",
        "D": f"{base}.D",
        "out_proj": f"{base}.out_proj.weight",
        "output_norm": "backbone.norm_f.weight",
        "lm_head": "lm_head.weight",
    }


def _mamba1_gguf_map() -> dict[str, str]:
    return {
        "embed_tokens": "token_embd.weight",
        "norm": "blk.{i}.attn_norm.weight",
        "in_proj": "blk.{i}.ssm_in.weight",
        "x_proj": "blk.{i}.ssm_x.weight",
        "dt_proj": "blk.{i}.ssm_dt.weight",
        "dt_bias": "blk.{i}.ssm_dt.bias",
        "conv1d_weight": "blk.{i}.ssm_conv1d.weight",
        "conv1d_bias": "blk.{i}.ssm_conv1d.bias",
        "A_log": "blk.{i}.ssm_a",
        "D": "blk.{i}.ssm_d",
        "out_proj": "blk.{i}.ssm_out.weight",
        "output_norm": "output_norm.weight",
        "lm_head": "output.weight",
    }


def _mamba2_hf_map(
    module_name: str,
    *,
    prefix: str = "backbone.layers.{i}.",
    embed_key: str = "backbone.embeddings.weight",
    output_norm_key: str = "backbone.norm_f.weight",
) -> dict[str, str]:
    base = f"{prefix}{module_name}"
    return {
        "embed_tokens": embed_key,
        "norm": f"{prefix}norm.weight",
        "in_proj": f"{base}.in_proj.weight",
        "conv1d_weight": f"{base}.conv1d.weight",
        "conv1d_bias": f"{base}.conv1d.bias",
        "dt_bias": f"{base}.dt_bias",
        "A_log": f"{base}.A_log",
        "D": f"{base}.D",
        "norm_weight": f"{base}.norm.weight",
        "out_proj": f"{base}.out_proj.weight",
        "output_norm": output_norm_key,
        "lm_head": "lm_head.weight",
    }


def _mamba2_gguf_map() -> dict[str, str]:
    return {
        "embed_tokens": "token_embd.weight",
        "norm": "blk.{i}.attn_norm.weight",
        "in_proj": "blk.{i}.ssm_in.weight",
        "conv1d_weight": "blk.{i}.ssm_conv1d.weight",
        "conv1d_bias": "blk.{i}.ssm_conv1d.bias",
        "dt_bias": "blk.{i}.ssm_dt.bias",
        "A_log": "blk.{i}.ssm_a",
        "D": "blk.{i}.ssm_d",
        "norm_weight": "blk.{i}.ssm_norm.weight",
        "out_proj": "blk.{i}.ssm_out.weight",
        "output_norm": "output_norm.weight",
        "lm_head": "output.weight",
    }


SSM_RECURRENT_SPECS: Final[dict[str, SSMRecurrentSpec]] = {
    "mamba": SSMRecurrentSpec(
        model_type="mamba",
        title="Mamba",
        hf_architecture="MambaForCausalLM",
        gguf_arch="mamba",
        kind="mamba1",
        layer_prefix="backbone.layers.{i}.",
        hf_tensors=_mamba1_hf_map("mixer"),
        gguf_tensors=_mamba1_gguf_map(),
        default_state_size=DEFAULT_MAMBA1_STATE_SIZE,
    ),
    "mamba2": SSMRecurrentSpec(
        model_type="mamba2",
        title="Mamba-2",
        hf_architecture="Mamba2ForCausalLM",
        gguf_arch="mamba2",
        kind="mamba2",
        layer_prefix="backbone.layers.{i}.",
        hf_tensors=_mamba2_hf_map("mixer"),
        gguf_tensors=_mamba2_gguf_map(),
        default_state_size=DEFAULT_MAMBA2_STATE_SIZE,
    ),
    "falcon_mamba": SSMRecurrentSpec(
        model_type="falcon_mamba",
        title="Falcon-Mamba",
        hf_architecture="FalconMambaForCausalLM",
        gguf_arch="falcon_mamba",
        kind="mamba1",
        layer_prefix="backbone.layers.{i}.",
        hf_tensors=_mamba1_hf_map("mixer"),
        gguf_tensors=_mamba1_gguf_map(),
        default_state_size=DEFAULT_MAMBA1_STATE_SIZE,
        has_mixer_rms=True,
    ),
    "zamba": SSMRecurrentSpec(
        model_type="zamba",
        title="Zamba",
        hf_architecture="ZambaForCausalLM",
        gguf_arch="zamba",
        kind="mamba1",
        layer_prefix="model.layers.{i}.",
        hf_tensors={
            **_mamba1_hf_map("mamba", prefix="model.layers.{i}."),
            "embed_tokens": "model.embed_tokens.weight",
            "output_norm": "model.final_layernorm.weight",
        },
        gguf_tensors=_mamba1_gguf_map(),
        default_state_size=DEFAULT_MAMBA1_STATE_SIZE,
        shared_attn=True,
    ),
    "zamba2": SSMRecurrentSpec(
        model_type="zamba2",
        title="Zamba2",
        hf_architecture="Zamba2ForCausalLM",
        gguf_arch="zamba2",
        kind="mamba2",
        layer_prefix="model.layers.{i}.",
        hf_tensors=_mamba2_hf_map(
            "mamba",
            prefix="model.layers.{i}.",
            embed_key="model.embed_tokens.weight",
            output_norm_key="model.final_layernorm.weight",
        ),
        gguf_tensors=_mamba2_gguf_map(),
        default_state_size=DEFAULT_ZAMBA2_STATE_SIZE,
        shared_attn=True,
    ),
    "recurrent_gemma": SSMRecurrentSpec(
        model_type="recurrent_gemma",
        title="RecurrentGemma",
        hf_architecture="RecurrentGemmaForCausalLM",
        gguf_arch="recurrent_gemma",
        kind="rg_lru",
        layer_prefix="model.layers.{i}.",
        hf_tensors={
            "embed_tokens": "model.embed_tokens.weight",
            "temporal_pre_norm": "model.layers.{i}.temporal_pre_norm.weight",
            "linear_x": "model.layers.{i}.temporal_block.linear_x.weight",
            "linear_y": "model.layers.{i}.temporal_block.linear_y.weight",
            "linear_out": "model.layers.{i}.temporal_block.linear_out.weight",
            "conv1d_weight": "model.layers.{i}.temporal_block.conv_1d.weight",
            "conv1d_bias": "model.layers.{i}.temporal_block.conv_1d.bias",
            "input_gate": "model.layers.{i}.temporal_block.rg_lru.input_gate.weight",
            "recurrent_gate": "model.layers.{i}.temporal_block.rg_lru.recurrent_gate.weight",
            "recurrent_param": "model.layers.{i}.temporal_block.rg_lru.recurrent_param",
            "channel_pre_norm": "model.layers.{i}.channel_pre_norm.weight",
            "gate_proj": "model.layers.{i}.mlp_block.gate_proj.weight",
            "up_proj": "model.layers.{i}.mlp_block.up_proj.weight",
            "down_proj": "model.layers.{i}.mlp_block.down_proj.weight",
            "output_norm": "model.final_norm.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors={
            "embed_tokens": "token_embd.weight",
            "temporal_pre_norm": "blk.{i}.attn_norm.weight",
            "linear_x": "blk.{i}.ssm_x.weight",
            "linear_y": "blk.{i}.ssm_y.weight",
            "linear_out": "blk.{i}.ssm_out.weight",
            "conv1d_weight": "blk.{i}.ssm_conv1d.weight",
            "conv1d_bias": "blk.{i}.ssm_conv1d.bias",
            "input_gate": "blk.{i}.rg_lru_input_gate.weight",
            "recurrent_gate": "blk.{i}.rg_lru_recurrent_gate.weight",
            "recurrent_param": "blk.{i}.rg_lru_a",
            "channel_pre_norm": "blk.{i}.ffn_norm.weight",
            "gate_proj": "blk.{i}.ffn_gate.weight",
            "up_proj": "blk.{i}.ffn_up.weight",
            "down_proj": "blk.{i}.ffn_down.weight",
            "output_norm": "output_norm.weight",
            "lm_head": "output.weight",
        },
        default_state_size=DEFAULT_MAMBA1_STATE_SIZE,
        default_conv_kernel=DEFAULT_CONV_KERNEL,
        default_norm_eps=DEFAULT_RECURRENT_GEMMA_NORM_EPS,
    ),
    "rwkv6": SSMRecurrentSpec(
        model_type="rwkv6",
        title="RWKV-6",
        hf_architecture="Rwkv6ForCausalLM",
        gguf_arch="rwkv6",
        kind="rwkv6",
        layer_prefix="rwkv.blocks.{i}.",
        hf_tensors={
            "embed_tokens": "rwkv.embeddings.weight",
            "attn_norm": "rwkv.blocks.{i}.ln1.weight",
            "ffn_norm": "rwkv.blocks.{i}.ln2.weight",
            "time_maa_x": "rwkv.blocks.{i}.attention.time_maa_x",
            "time_maa_w": "rwkv.blocks.{i}.attention.time_maa_w",
            "time_maa_k": "rwkv.blocks.{i}.attention.time_maa_k",
            "time_maa_v": "rwkv.blocks.{i}.attention.time_maa_v",
            "time_maa_r": "rwkv.blocks.{i}.attention.time_maa_r",
            "time_maa_g": "rwkv.blocks.{i}.attention.time_maa_g",
            "time_maa_w1": "rwkv.blocks.{i}.attention.time_maa_w1",
            "time_maa_w2": "rwkv.blocks.{i}.attention.time_maa_w2",
            "time_decay": "rwkv.blocks.{i}.attention.time_decay",
            "time_decay_w1": "rwkv.blocks.{i}.attention.time_decay_w1",
            "time_decay_w2": "rwkv.blocks.{i}.attention.time_decay_w2",
            "time_faaaa": "rwkv.blocks.{i}.attention.time_faaaa",
            "receptance": "rwkv.blocks.{i}.attention.receptance.weight",
            "key": "rwkv.blocks.{i}.attention.key.weight",
            "value": "rwkv.blocks.{i}.attention.value.weight",
            "gate": "rwkv.blocks.{i}.attention.gate.weight",
            "output": "rwkv.blocks.{i}.attention.output.weight",
            "ln_x": "rwkv.blocks.{i}.attention.ln_x.weight",
            "ffn_key": "rwkv.blocks.{i}.feed_forward.key.weight",
            "ffn_value": "rwkv.blocks.{i}.feed_forward.value.weight",
            "ffn_receptance": "rwkv.blocks.{i}.feed_forward.receptance.weight",
            "output_norm": "rwkv.ln_out.weight",
            "lm_head": "head.weight",
        },
        gguf_tensors={
            "embed_tokens": "token_embd.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "ffn_norm": "blk.{i}.ffn_norm.weight",
            "time_maa_x": "blk.{i}.time_mix_lerp_x",
            "time_maa_w": "blk.{i}.time_mix_lerp_w",
            "time_maa_k": "blk.{i}.time_mix_lerp_k",
            "time_maa_v": "blk.{i}.time_mix_lerp_v",
            "time_maa_r": "blk.{i}.time_mix_lerp_r",
            "time_maa_g": "blk.{i}.time_mix_lerp_g",
            "time_maa_w1": "blk.{i}.time_mix_w1",
            "time_maa_w2": "blk.{i}.time_mix_w2",
            "time_decay": "blk.{i}.time_mix_decay",
            "time_decay_w1": "blk.{i}.time_mix_decay_w1",
            "time_decay_w2": "blk.{i}.time_mix_decay_w2",
            "time_faaaa": "blk.{i}.time_mix_first",
            "receptance": "blk.{i}.time_mix_receptance.weight",
            "key": "blk.{i}.time_mix_key.weight",
            "value": "blk.{i}.time_mix_value.weight",
            "gate": "blk.{i}.time_mix_gate.weight",
            "output": "blk.{i}.time_mix_output.weight",
            "ln_x": "blk.{i}.time_mix_ln.weight",
            "ffn_key": "blk.{i}.channel_mix_key.weight",
            "ffn_value": "blk.{i}.channel_mix_value.weight",
            "ffn_receptance": "blk.{i}.channel_mix_receptance.weight",
            "output_norm": "output_norm.weight",
            "lm_head": "output.weight",
        },
        default_state_size=DEFAULT_RWKV6_HEAD_SIZE,
        default_conv_kernel=1,
    ),
}

MAMBA: Final[Family] = LLAMA._replace(title="Mamba", arch="mamba", gguf="mamba")
MAMBA2: Final[Family] = LLAMA._replace(title="Mamba-2", arch="mamba2", gguf="mamba2")
FALCON_MAMBA: Final[Family] = LLAMA._replace(title="Falcon-Mamba", arch="falcon_mamba", gguf="falcon_mamba")
ZAMBA: Final[Family] = LLAMA._replace(title="Zamba", arch="zamba", gguf="zamba")
ZAMBA2: Final[Family] = LLAMA._replace(title="Zamba2", arch="zamba2", gguf="zamba2")
RECURRENT_GEMMA: Final[Family] = LLAMA._replace(
    title="RecurrentGemma", arch="recurrent_gemma", gguf="recurrent_gemma"
)
RWKV6: Final[Family] = LLAMA._replace(
    title="RWKV-6",
    arch="rwkv6",
    sources=GPT2.sources,
    found=GPT2.found,
    prefix=GPT2.prefix,
    gguf="rwkv6",
    gguf_names=GPT2.gguf_names,
    gguf_config=GPT2.gguf_config,
    gguf_marks=GPT2.gguf_marks,
)


def _lookup_first(config: Mapping[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in config and config[key] is not None:
            return config[key]
    return default


def _require_pos_int(value: Any, name: str, model_type: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        refuse(f"{model_type} requires positive integer {name}, got {value!r}")
    return value


def _derive_layer_types(spec: SSMRecurrentSpec, config: Mapping[str, Any], n_layers: int) -> list[str]:
    explicit = config.get("layers_block_type") or config.get("layer_types") or config.get("block_types")
    if isinstance(explicit, (list, tuple)) and len(explicit) == n_layers:
        return [str(kind) for kind in explicit]
    if spec.kind == "rg_lru":
        return ["attention" if (i + 1) % 3 == 0 else "recurrent" for i in range(n_layers)]
    if spec.kind == "rwkv6":
        return ["rwkv6"] * n_layers
    return [spec.kind] * n_layers


def normalize_ssm_recurrent_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a standalone SSM / Recurrent HF `config.json` into canonical fields."""
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    model_type = str(config.get("model_type", "")).strip()
    if model_type not in SSM_RECURRENT_SPECS:
        refuse(f"unknown SSM/recurrent model_type {model_type!r}; expected one of {sorted(SSM_RECURRENT_SPECS)}")
    spec = SSM_RECURRENT_SPECS[model_type]

    d_model = _require_pos_int(
        _lookup_first(config, ("hidden_size", "d_model")),
        "hidden_size",
        model_type,
    )
    n_layers = _require_pos_int(
        _lookup_first(config, ("num_hidden_layers", "n_layer", "num_layers")),
        "num_hidden_layers",
        model_type,
    )
    norm_eps = float(
        _lookup_first(
            config,
            ("rms_norm_eps", "layer_norm_epsilon", "layer_norm_eps", "norm_eps"),
            spec.default_norm_eps,
        )
    )
    layer_types = _derive_layer_types(spec, config, n_layers)

    result: dict[str, Any] = {
        "model_type": model_type,
        "title": spec.title,
        "hf_architecture": spec.hf_architecture,
        "gguf_arch": spec.gguf_arch,
        "kind": spec.kind,
        "d_model": d_model,
        "n_layers": n_layers,
        "norm_eps": norm_eps,
        "shared_attn": spec.shared_attn,
        "layer_types": layer_types,
        "hf_tensors": dict(spec.hf_tensors),
        "gguf_tensors": dict(spec.gguf_tensors),
    }

    if spec.kind == "mamba1":
        expand = _require_pos_int(_lookup_first(config, ("expand",), DEFAULT_EXPAND), "expand", model_type)
        d_inner_raw = _lookup_first(config, ("intermediate_size", "mamba_d_inner", "d_inner"))
        d_inner = d_model * expand if d_inner_raw is None else _require_pos_int(d_inner_raw, "intermediate_size", model_type)
        state_size = _require_pos_int(
            _lookup_first(config, ("state_size", "mamba_d_state", "d_state"), spec.default_state_size),
            "state_size",
            model_type,
        )
        conv_kernel = _require_pos_int(
            _lookup_first(config, ("conv_kernel", "mamba_d_conv", "d_conv"), spec.default_conv_kernel),
            "conv_kernel",
            model_type,
        )
        dt_rank_raw = _lookup_first(config, ("time_step_rank", "dt_rank"), "auto")
        if dt_rank_raw == "auto":
            time_step_rank = max(1, (d_model + 15) // 16)
        else:
            time_step_rank = _require_pos_int(dt_rank_raw, "time_step_rank", model_type)
        result.update(
            {
                "expand": expand,
                "d_inner": d_inner,
                "state_size": state_size,
                "conv_kernel": conv_kernel,
                "time_step_rank": time_step_rank,
                "use_conv_bias": bool(config.get("use_conv_bias", True)),
                "use_bias": bool(config.get("use_bias", False)),
                "has_mixer_rms": spec.has_mixer_rms,
                "state_bytes_per_layer": (max(0, conv_kernel - 1) * d_inner + d_inner * state_size) * 4,
            }
        )
    elif spec.kind == "mamba2":
        expand = _require_pos_int(_lookup_first(config, ("expand",), DEFAULT_EXPAND), "expand", model_type)
        n_heads_raw = _lookup_first(config, ("num_heads", "mamba_n_heads", "mamba_num_heads", "n_heads"))
        head_dim = _require_pos_int(
            _lookup_first(config, ("head_dim", "mamba_d_head", "mamba_head_dim"), DEFAULT_MAMBA2_HEAD_DIM),
            "head_dim",
            model_type,
        )
        if n_heads_raw is None:
            d_inner_raw = _lookup_first(config, ("intermediate_size", "mamba_d_inner", "d_inner"), d_model * expand)
            d_inner = _require_pos_int(d_inner_raw, "intermediate_size", model_type)
            if d_inner % head_dim != 0:
                refuse(f"{model_type} requires intermediate_size ({d_inner}) divisible by head_dim ({head_dim})")
            n_heads = d_inner // head_dim
        else:
            n_heads = _require_pos_int(n_heads_raw, "num_heads", model_type)
            d_inner = n_heads * head_dim
        state_size = _require_pos_int(
            _lookup_first(config, ("state_size", "mamba_d_state", "d_state"), spec.default_state_size),
            "state_size",
            model_type,
        )
        n_groups = _require_pos_int(
            _lookup_first(config, ("n_groups", "mamba_n_groups", "num_groups"), DEFAULT_MAMBA2_N_GROUPS),
            "n_groups",
            model_type,
        )
        if n_heads % n_groups != 0:
            refuse(f"{model_type} requires num_heads ({n_heads}) divisible by n_groups ({n_groups})")
        conv_kernel = _require_pos_int(
            _lookup_first(config, ("conv_kernel", "mamba_d_conv", "d_conv"), spec.default_conv_kernel),
            "conv_kernel",
            model_type,
        )
        chunk_size = _require_pos_int(
            _lookup_first(config, ("chunk_size", "mamba_chunk_size"), DEFAULT_MAMBA2_CHUNK_SIZE),
            "chunk_size",
            model_type,
        )
        conv_dim = d_inner + 2 * n_groups * state_size
        result.update(
            {
                "expand": expand,
                "n_heads": n_heads,
                "head_dim": head_dim,
                "d_inner": d_inner,
                "state_size": state_size,
                "n_groups": n_groups,
                "conv_kernel": conv_kernel,
                "conv_dim": conv_dim,
                "chunk_size": chunk_size,
                "norm_before_gate": bool(config.get("norm_before_gate", spec.norm_before_gate)),
                "state_bytes_per_layer": (max(0, conv_kernel - 1) * conv_dim + n_heads * head_dim * state_size) * 4,
            }
        )
        if model_type == "zamba2":
            num_mem_blocks = config.get("num_mem_blocks", 1)
            if isinstance(num_mem_blocks, bool) or not isinstance(num_mem_blocks, int) or num_mem_blocks < 0:
                refuse(f"zamba2 requires non-negative integer num_mem_blocks, got {num_mem_blocks!r}")
            result["num_mem_blocks"] = num_mem_blocks
    elif spec.kind == "rg_lru":
        rnn_width = _require_pos_int(
            _lookup_first(config, ("rnn_hidden_size", "hidden_size"), d_model),
            "rnn_hidden_size",
            model_type,
        )
        conv_kernel = _require_pos_int(
            _lookup_first(config, ("conv1d_width", "conv_kernel"), spec.default_conv_kernel),
            "conv1d_width",
            model_type,
        )
        window_size = _require_pos_int(
            _lookup_first(config, ("attention_window_size", "sliding_window"), DEFAULT_ATTENTION_WINDOW_SIZE),
            "attention_window_size",
            model_type,
        )
        n_heads = _require_pos_int(
            _lookup_first(config, ("num_attention_heads",), 1),
            "num_attention_heads",
            model_type,
        )
        if d_model % n_heads != 0:
            refuse(f"{model_type} requires hidden_size ({d_model}) divisible by num_attention_heads ({n_heads})")
        result.update(
            {
                "rnn_hidden_size": rnn_width,
                "conv_kernel": conv_kernel,
                "attention_window_size": window_size,
                "num_attention_heads": n_heads,
                "head_dim": d_model // n_heads,
                "n_recurrent_layers": sum(1 for t in layer_types if t == "recurrent"),
                "n_attn_layers": sum(1 for t in layer_types if t == "attention"),
                "state_bytes_per_layer": (max(0, conv_kernel - 1) * rnn_width + rnn_width) * 4,
            }
        )
    else:  # rwkv6
        head_size = _require_pos_int(
            _lookup_first(config, ("head_size", "head_size_a", "head_dim"), DEFAULT_RWKV6_HEAD_SIZE),
            "head_size",
            model_type,
        )
        if d_model % head_size != 0:
            refuse(f"{model_type} requires hidden_size ({d_model}) divisible by head_size ({head_size})")
        n_heads = d_model // head_size
        intermediate_size = _require_pos_int(
            _lookup_first(config, ("intermediate_size", "dim_ffn"), int(d_model * 3.5)),
            "intermediate_size",
            model_type,
        )
        result.update(
            {
                "head_size": head_size,
                "n_heads": n_heads,
                "intermediate_size": intermediate_size,
                "tie_word_embeddings": bool(config.get("tie_word_embeddings", False)),
                "state_bytes_per_layer": (n_heads * head_size * head_size + 2 * d_model) * 4,
            }
        )

    return result


def ssm_recurrent_tensor_map(model_type: str, layer_idx: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(hf_tensors, gguf_tensors)` formatted for layer `layer_idx`."""
    if model_type not in SSM_RECURRENT_SPECS:
        refuse(f"unknown SSM/recurrent model_type {model_type!r}; expected one of {sorted(SSM_RECURRENT_SPECS)}")
    if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    spec = SSM_RECURRENT_SPECS[model_type]
    hf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.hf_tensors.items()}
    gguf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.gguf_tensors.items()}
    return hf, gguf


__all__ = [
    "DEFAULT_ATTENTION_WINDOW_SIZE",
    "DEFAULT_CONV_KERNEL",
    "DEFAULT_EXPAND",
    "DEFAULT_MAMBA1_STATE_SIZE",
    "DEFAULT_MAMBA2_CHUNK_SIZE",
    "DEFAULT_MAMBA2_HEAD_DIM",
    "DEFAULT_MAMBA2_N_GROUPS",
    "DEFAULT_MAMBA2_STATE_SIZE",
    "DEFAULT_NORM_EPS",
    "DEFAULT_RECURRENT_GEMMA_NORM_EPS",
    "DEFAULT_RWKV6_HEAD_SIZE",
    "DEFAULT_ZAMBA2_STATE_SIZE",
    "FALCON_MAMBA",
    "MAMBA",
    "MAMBA2",
    "RECURRENT_GEMMA",
    "RWKV6",
    "SSM_RECURRENT_SPECS",
    "SSMRecurrentSpec",
    "ZAMBA",
    "ZAMBA2",
    "normalize_ssm_recurrent_config",
    "ssm_recurrent_tensor_map",
]
