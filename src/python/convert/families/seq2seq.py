"""T3109: Encoder-Decoder (Seq2Seq) conversion family definitions.

Covers:
- `t5` (T5 / Flan-T5, `T5ForConditionalGeneration`, GGUF `"t5"`)
- `mt5` (mT5, `MT5ForConditionalGeneration`, GGUF `"mt5"`)
- `umt5` (UMT5, `UMT5ForConditionalGeneration`, GGUF `"umt5"`)
- `byt5` (ByT5, `T5ForConditionalGeneration`, GGUF `"byt5"`)
- `t5gemma` (T5Gemma, `T5GemmaForConditionalGeneration`, GGUF `"t5gemma"`)
- `bart` (BART, `BartForConditionalGeneration`, GGUF `"bart"`)
- `mbart` (mBART, `MBartForConditionalGeneration`, GGUF `"mbart"`)
- `nllb` (NLLB, `M2M100ForConditionalGeneration`, GGUF `"nllb"`)
- `m2m_100` (M2M-100, `M2M100ForConditionalGeneration`, GGUF `"m2m_100"`)
- `marian` (Marian, `MarianMTModel`, GGUF `"marian"`)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from convert.families.family import Family, refuse
from convert.families.llama import LLAMA

DEFAULT_RMS_NORM_EPS: Final[float] = 1e-6
DEFAULT_LAYER_NORM_EPS: Final[float] = 1e-5
DEFAULT_REL_ATTN_BUCKETS: Final[int] = 32
DEFAULT_REL_ATTN_MAX_DISTANCE: Final[int] = 128


@dataclass(frozen=True)
class Seq2SeqFamilySpec:
    """Safetensors/GGUF mapping specification for an Encoder-Decoder (Seq2Seq) family."""

    model_type: str
    title: str
    hf_architecture: str
    gguf_arch: str
    pos_encoding: str  # "relative_bias" | "rope" | "learned" | "sinusoidal"
    activation: str  # "relu" | "gelu" | "gelu_pytorch_tanh" | "gelu_new" | "silu" | "swish"
    norm_kind: str  # "rmsnorm" | "layernorm"
    hf_tensors: Mapping[str, str]
    gguf_tensors: Mapping[str, str]
    is_gated_act: bool = False
    normalize_before: bool = False
    scale_embedding: bool = False
    default_tie_word_embeddings: bool = True
    default_bias: bool = False
    default_norm_eps: float = DEFAULT_RMS_NORM_EPS
    default_decoder_start_token_id: int = 0
    default_forced_bos_token_id: int | None = None
    uses_relative_position_bias: bool = False
    has_cross_attention: bool = True
    supports_lang_codes: bool = False
    byte_level: bool = False
    relative_attention_num_buckets: int = DEFAULT_REL_ATTN_BUCKETS
    relative_attention_max_distance: int = DEFAULT_REL_ATTN_MAX_DISTANCE


def _t5_hf_map(*, gated: bool = False) -> dict[str, str]:
    enc_ffn = (
        {
            "enc_ffn_wi_0": "encoder.block.{i}.layer.1.DenseReluDense.wi_0.weight",
            "enc_ffn_wi_1": "encoder.block.{i}.layer.1.DenseReluDense.wi_1.weight",
            "enc_ffn_wo": "encoder.block.{i}.layer.1.DenseReluDense.wo.weight",
        }
        if gated
        else {
            "enc_ffn_wi_0": "encoder.block.{i}.layer.1.DenseReluDense.wi.weight",
            "enc_ffn_wo": "encoder.block.{i}.layer.1.DenseReluDense.wo.weight",
        }
    )
    dec_ffn = (
        {
            "dec_ffn_wi_0": "decoder.block.{i}.layer.2.DenseReluDense.wi_0.weight",
            "dec_ffn_wi_1": "decoder.block.{i}.layer.2.DenseReluDense.wi_1.weight",
            "dec_ffn_wo": "decoder.block.{i}.layer.2.DenseReluDense.wo.weight",
        }
        if gated
        else {
            "dec_ffn_wi_0": "decoder.block.{i}.layer.2.DenseReluDense.wi.weight",
            "dec_ffn_wo": "decoder.block.{i}.layer.2.DenseReluDense.wo.weight",
        }
    )
    return {
        "shared_embed": "shared.weight",
        "enc_attn_norm": "encoder.block.{i}.layer.0.layer_norm.weight",
        "enc_q_proj": "encoder.block.{i}.layer.0.SelfAttention.q.weight",
        "enc_k_proj": "encoder.block.{i}.layer.0.SelfAttention.k.weight",
        "enc_v_proj": "encoder.block.{i}.layer.0.SelfAttention.v.weight",
        "enc_o_proj": "encoder.block.{i}.layer.0.SelfAttention.o.weight",
        "enc_rel_attn_bias": "encoder.block.{i}.layer.0.SelfAttention.relative_attention_bias.weight",
        "enc_ffn_norm": "encoder.block.{i}.layer.1.layer_norm.weight",
        **enc_ffn,
        "enc_output_norm": "encoder.final_layer_norm.weight",
        "dec_attn_norm": "decoder.block.{i}.layer.0.layer_norm.weight",
        "dec_q_proj": "decoder.block.{i}.layer.0.SelfAttention.q.weight",
        "dec_k_proj": "decoder.block.{i}.layer.0.SelfAttention.k.weight",
        "dec_v_proj": "decoder.block.{i}.layer.0.SelfAttention.v.weight",
        "dec_o_proj": "decoder.block.{i}.layer.0.SelfAttention.o.weight",
        "dec_rel_attn_bias": "decoder.block.{i}.layer.0.SelfAttention.relative_attention_bias.weight",
        "dec_cross_norm": "decoder.block.{i}.layer.1.layer_norm.weight",
        "dec_cross_q_proj": "decoder.block.{i}.layer.1.EncDecAttention.q.weight",
        "dec_cross_k_proj": "decoder.block.{i}.layer.1.EncDecAttention.k.weight",
        "dec_cross_v_proj": "decoder.block.{i}.layer.1.EncDecAttention.v.weight",
        "dec_cross_o_proj": "decoder.block.{i}.layer.1.EncDecAttention.o.weight",
        "dec_ffn_norm": "decoder.block.{i}.layer.2.layer_norm.weight",
        **dec_ffn,
        "dec_output_norm": "decoder.final_layer_norm.weight",
        "lm_head": "lm_head.weight",
    }


def _t5_gguf_map(*, gated: bool = False) -> dict[str, str]:
    enc_ffn = (
        {
            "enc_ffn_wi_0": "enc.blk.{i}.ffn_gate.weight",
            "enc_ffn_wi_1": "enc.blk.{i}.ffn_up.weight",
            "enc_ffn_wo": "enc.blk.{i}.ffn_down.weight",
        }
        if gated
        else {
            "enc_ffn_wi_0": "enc.blk.{i}.ffn_up.weight",
            "enc_ffn_wo": "enc.blk.{i}.ffn_down.weight",
        }
    )
    dec_ffn = (
        {
            "dec_ffn_wi_0": "dec.blk.{i}.ffn_gate.weight",
            "dec_ffn_wi_1": "dec.blk.{i}.ffn_up.weight",
            "dec_ffn_wo": "dec.blk.{i}.ffn_down.weight",
        }
        if gated
        else {
            "dec_ffn_wi_0": "dec.blk.{i}.ffn_up.weight",
            "dec_ffn_wo": "dec.blk.{i}.ffn_down.weight",
        }
    )
    return {
        "shared_embed": "token_embd.weight",
        "enc_attn_norm": "enc.blk.{i}.attn_norm.weight",
        "enc_q_proj": "enc.blk.{i}.attn_q.weight",
        "enc_k_proj": "enc.blk.{i}.attn_k.weight",
        "enc_v_proj": "enc.blk.{i}.attn_v.weight",
        "enc_o_proj": "enc.blk.{i}.attn_o.weight",
        "enc_rel_attn_bias": "enc.blk.{i}.attn_rel_b.weight",
        "enc_ffn_norm": "enc.blk.{i}.ffn_norm.weight",
        **enc_ffn,
        "enc_output_norm": "enc.output_norm.weight",
        "dec_attn_norm": "dec.blk.{i}.attn_norm.weight",
        "dec_q_proj": "dec.blk.{i}.attn_q.weight",
        "dec_k_proj": "dec.blk.{i}.attn_k.weight",
        "dec_v_proj": "dec.blk.{i}.attn_v.weight",
        "dec_o_proj": "dec.blk.{i}.attn_o.weight",
        "dec_rel_attn_bias": "dec.blk.{i}.attn_rel_b.weight",
        "dec_cross_norm": "dec.blk.{i}.cross_attn_norm.weight",
        "dec_cross_q_proj": "dec.blk.{i}.cross_attn_q.weight",
        "dec_cross_k_proj": "dec.blk.{i}.cross_attn_k.weight",
        "dec_cross_v_proj": "dec.blk.{i}.cross_attn_v.weight",
        "dec_cross_o_proj": "dec.blk.{i}.cross_attn_o.weight",
        "dec_ffn_norm": "dec.blk.{i}.ffn_norm.weight",
        **dec_ffn,
        "dec_output_norm": "dec.output_norm.weight",
        "lm_head": "output.weight",
    }


def _bart_hf_map(*, has_final_norm: bool = False) -> dict[str, str]:
    tensors = {
        "shared_embed": "model.shared.weight",
        "enc_pos_embed": "model.encoder.embed_positions.weight",
        "enc_attn_norm": "model.encoder.layers.{i}.self_attn_layer_norm.weight",
        "enc_q_proj": "model.encoder.layers.{i}.self_attn.q_proj.weight",
        "enc_k_proj": "model.encoder.layers.{i}.self_attn.k_proj.weight",
        "enc_v_proj": "model.encoder.layers.{i}.self_attn.v_proj.weight",
        "enc_o_proj": "model.encoder.layers.{i}.self_attn.out_proj.weight",
        "enc_ffn_norm": "model.encoder.layers.{i}.final_layer_norm.weight",
        "enc_fc1": "model.encoder.layers.{i}.fc1.weight",
        "enc_fc2": "model.encoder.layers.{i}.fc2.weight",
        "dec_pos_embed": "model.decoder.embed_positions.weight",
        "dec_attn_norm": "model.decoder.layers.{i}.self_attn_layer_norm.weight",
        "dec_q_proj": "model.decoder.layers.{i}.self_attn.q_proj.weight",
        "dec_k_proj": "model.decoder.layers.{i}.self_attn.k_proj.weight",
        "dec_v_proj": "model.decoder.layers.{i}.self_attn.v_proj.weight",
        "dec_o_proj": "model.decoder.layers.{i}.self_attn.out_proj.weight",
        "dec_cross_norm": "model.decoder.layers.{i}.encoder_attn_layer_norm.weight",
        "dec_cross_q_proj": "model.decoder.layers.{i}.encoder_attn.q_proj.weight",
        "dec_cross_k_proj": "model.decoder.layers.{i}.encoder_attn.k_proj.weight",
        "dec_cross_v_proj": "model.decoder.layers.{i}.encoder_attn.v_proj.weight",
        "dec_cross_o_proj": "model.decoder.layers.{i}.encoder_attn.out_proj.weight",
        "dec_ffn_norm": "model.decoder.layers.{i}.final_layer_norm.weight",
        "dec_fc1": "model.decoder.layers.{i}.fc1.weight",
        "dec_fc2": "model.decoder.layers.{i}.fc2.weight",
        "lm_head": "lm_head.weight",
        "final_logits_bias": "final_logits_bias",
    }
    if has_final_norm:
        tensors["enc_output_norm"] = "model.encoder.layer_norm.weight"
        tensors["dec_output_norm"] = "model.decoder.layer_norm.weight"
    return tensors


def _bart_gguf_map(*, has_final_norm: bool = False) -> dict[str, str]:
    tensors = {
        "shared_embed": "token_embd.weight",
        "enc_pos_embed": "enc.position_embd.weight",
        "enc_attn_norm": "enc.blk.{i}.attn_norm.weight",
        "enc_q_proj": "enc.blk.{i}.attn_q.weight",
        "enc_k_proj": "enc.blk.{i}.attn_k.weight",
        "enc_v_proj": "enc.blk.{i}.attn_v.weight",
        "enc_o_proj": "enc.blk.{i}.attn_o.weight",
        "enc_ffn_norm": "enc.blk.{i}.ffn_norm.weight",
        "enc_fc1": "enc.blk.{i}.ffn_up.weight",
        "enc_fc2": "enc.blk.{i}.ffn_down.weight",
        "dec_pos_embed": "dec.position_embd.weight",
        "dec_attn_norm": "dec.blk.{i}.attn_norm.weight",
        "dec_q_proj": "dec.blk.{i}.attn_q.weight",
        "dec_k_proj": "dec.blk.{i}.attn_k.weight",
        "dec_v_proj": "dec.blk.{i}.attn_v.weight",
        "dec_o_proj": "dec.blk.{i}.attn_o.weight",
        "dec_cross_norm": "dec.blk.{i}.cross_attn_norm.weight",
        "dec_cross_q_proj": "dec.blk.{i}.cross_attn_q.weight",
        "dec_cross_k_proj": "dec.blk.{i}.cross_attn_k.weight",
        "dec_cross_v_proj": "dec.blk.{i}.cross_attn_v.weight",
        "dec_cross_o_proj": "dec.blk.{i}.cross_attn_o.weight",
        "dec_ffn_norm": "dec.blk.{i}.ffn_norm.weight",
        "dec_fc1": "dec.blk.{i}.ffn_up.weight",
        "dec_fc2": "dec.blk.{i}.ffn_down.weight",
        "lm_head": "output.weight",
        "final_logits_bias": "output.bias",
    }
    if has_final_norm:
        tensors["enc_output_norm"] = "enc.output_norm.weight"
        tensors["dec_output_norm"] = "dec.output_norm.weight"
    return tensors


SEQ2SEQ_FAMILY_SPECS: Final[dict[str, Seq2SeqFamilySpec]] = {
    "t5": Seq2SeqFamilySpec(
        model_type="t5",
        title="T5",
        hf_architecture="T5ForConditionalGeneration",
        gguf_arch="t5",
        pos_encoding="relative_bias",
        activation="relu",
        norm_kind="rmsnorm",
        hf_tensors=_t5_hf_map(gated=False),
        gguf_tensors=_t5_gguf_map(gated=False),
        is_gated_act=False,
        normalize_before=True,
        default_tie_word_embeddings=True,
        default_bias=False,
        default_norm_eps=DEFAULT_RMS_NORM_EPS,
        default_decoder_start_token_id=0,
        uses_relative_position_bias=True,
    ),
    "mt5": Seq2SeqFamilySpec(
        model_type="mt5",
        title="mT5",
        hf_architecture="MT5ForConditionalGeneration",
        gguf_arch="mt5",
        pos_encoding="relative_bias",
        activation="gelu_pytorch_tanh",
        norm_kind="rmsnorm",
        hf_tensors=_t5_hf_map(gated=True),
        gguf_tensors=_t5_gguf_map(gated=True),
        is_gated_act=True,
        normalize_before=True,
        default_tie_word_embeddings=False,
        default_bias=False,
        default_norm_eps=DEFAULT_RMS_NORM_EPS,
        default_decoder_start_token_id=0,
        uses_relative_position_bias=True,
    ),
    "umt5": Seq2SeqFamilySpec(
        model_type="umt5",
        title="UMT5",
        hf_architecture="UMT5ForConditionalGeneration",
        gguf_arch="umt5",
        pos_encoding="relative_bias",
        activation="gelu_pytorch_tanh",
        norm_kind="rmsnorm",
        hf_tensors=_t5_hf_map(gated=True),
        gguf_tensors=_t5_gguf_map(gated=True),
        is_gated_act=True,
        normalize_before=True,
        default_tie_word_embeddings=False,
        default_bias=False,
        default_norm_eps=DEFAULT_RMS_NORM_EPS,
        default_decoder_start_token_id=0,
        uses_relative_position_bias=True,
    ),
    "byt5": Seq2SeqFamilySpec(
        model_type="byt5",
        title="ByT5",
        hf_architecture="T5ForConditionalGeneration",
        gguf_arch="byt5",
        pos_encoding="relative_bias",
        activation="gelu_pytorch_tanh",
        norm_kind="rmsnorm",
        hf_tensors=_t5_hf_map(gated=True),
        gguf_tensors=_t5_gguf_map(gated=True),
        is_gated_act=True,
        normalize_before=True,
        default_tie_word_embeddings=False,
        default_bias=False,
        default_norm_eps=DEFAULT_RMS_NORM_EPS,
        default_decoder_start_token_id=0,
        uses_relative_position_bias=True,
        byte_level=True,
    ),
    "t5gemma": Seq2SeqFamilySpec(
        model_type="t5gemma",
        title="T5Gemma",
        hf_architecture="T5GemmaForConditionalGeneration",
        gguf_arch="t5gemma",
        pos_encoding="rope",
        activation="gelu_pytorch_tanh",
        norm_kind="rmsnorm",
        hf_tensors={
            "shared_embed": "encoder.embed_tokens.weight",
            "enc_attn_norm": "encoder.layers.{i}.pre_self_attn_layernorm.weight",
            "enc_q_proj": "encoder.layers.{i}.self_attn.q_proj.weight",
            "enc_k_proj": "encoder.layers.{i}.self_attn.k_proj.weight",
            "enc_v_proj": "encoder.layers.{i}.self_attn.v_proj.weight",
            "enc_o_proj": "encoder.layers.{i}.self_attn.o_proj.weight",
            "enc_post_attn_norm": "encoder.layers.{i}.post_self_attn_layernorm.weight",
            "enc_ffn_norm": "encoder.layers.{i}.pre_feedforward_layernorm.weight",
            "enc_ffn_wi_0": "encoder.layers.{i}.mlp.gate_proj.weight",
            "enc_ffn_wi_1": "encoder.layers.{i}.mlp.up_proj.weight",
            "enc_ffn_wo": "encoder.layers.{i}.mlp.down_proj.weight",
            "enc_post_ffn_norm": "encoder.layers.{i}.post_feedforward_layernorm.weight",
            "enc_output_norm": "encoder.norm.weight",
            "dec_attn_norm": "decoder.layers.{i}.pre_self_attn_layernorm.weight",
            "dec_q_proj": "decoder.layers.{i}.self_attn.q_proj.weight",
            "dec_k_proj": "decoder.layers.{i}.self_attn.k_proj.weight",
            "dec_v_proj": "decoder.layers.{i}.self_attn.v_proj.weight",
            "dec_o_proj": "decoder.layers.{i}.self_attn.o_proj.weight",
            "dec_post_attn_norm": "decoder.layers.{i}.post_self_attn_layernorm.weight",
            "dec_cross_norm": "decoder.layers.{i}.pre_cross_attn_layernorm.weight",
            "dec_cross_q_proj": "decoder.layers.{i}.cross_attn.q_proj.weight",
            "dec_cross_k_proj": "decoder.layers.{i}.cross_attn.k_proj.weight",
            "dec_cross_v_proj": "decoder.layers.{i}.cross_attn.v_proj.weight",
            "dec_cross_o_proj": "decoder.layers.{i}.cross_attn.o_proj.weight",
            "dec_post_cross_norm": "decoder.layers.{i}.post_cross_attn_layernorm.weight",
            "dec_ffn_norm": "decoder.layers.{i}.pre_feedforward_layernorm.weight",
            "dec_ffn_wi_0": "decoder.layers.{i}.mlp.gate_proj.weight",
            "dec_ffn_wi_1": "decoder.layers.{i}.mlp.up_proj.weight",
            "dec_ffn_wo": "decoder.layers.{i}.mlp.down_proj.weight",
            "dec_post_ffn_norm": "decoder.layers.{i}.post_feedforward_layernorm.weight",
            "dec_output_norm": "decoder.norm.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors={
            "shared_embed": "token_embd.weight",
            "enc_attn_norm": "enc.blk.{i}.attn_norm.weight",
            "enc_q_proj": "enc.blk.{i}.attn_q.weight",
            "enc_k_proj": "enc.blk.{i}.attn_k.weight",
            "enc_v_proj": "enc.blk.{i}.attn_v.weight",
            "enc_o_proj": "enc.blk.{i}.attn_o.weight",
            "enc_post_attn_norm": "enc.blk.{i}.post_attention_norm.weight",
            "enc_ffn_norm": "enc.blk.{i}.ffn_norm.weight",
            "enc_ffn_wi_0": "enc.blk.{i}.ffn_gate.weight",
            "enc_ffn_wi_1": "enc.blk.{i}.ffn_up.weight",
            "enc_ffn_wo": "enc.blk.{i}.ffn_down.weight",
            "enc_post_ffn_norm": "enc.blk.{i}.post_ffw_norm.weight",
            "enc_output_norm": "enc.output_norm.weight",
            "dec_attn_norm": "dec.blk.{i}.attn_norm.weight",
            "dec_q_proj": "dec.blk.{i}.attn_q.weight",
            "dec_k_proj": "dec.blk.{i}.attn_k.weight",
            "dec_v_proj": "dec.blk.{i}.attn_v.weight",
            "dec_o_proj": "dec.blk.{i}.attn_o.weight",
            "dec_post_attn_norm": "dec.blk.{i}.post_attention_norm.weight",
            "dec_cross_norm": "dec.blk.{i}.cross_attn_norm.weight",
            "dec_cross_q_proj": "dec.blk.{i}.cross_attn_q.weight",
            "dec_cross_k_proj": "dec.blk.{i}.cross_attn_k.weight",
            "dec_cross_v_proj": "dec.blk.{i}.cross_attn_v.weight",
            "dec_cross_o_proj": "dec.blk.{i}.cross_attn_o.weight",
            "dec_post_cross_norm": "dec.blk.{i}.post_cross_attn_norm.weight",
            "dec_ffn_norm": "dec.blk.{i}.ffn_norm.weight",
            "dec_ffn_wi_0": "dec.blk.{i}.ffn_gate.weight",
            "dec_ffn_wi_1": "dec.blk.{i}.ffn_up.weight",
            "dec_ffn_wo": "dec.blk.{i}.ffn_down.weight",
            "dec_post_ffn_norm": "dec.blk.{i}.post_ffw_norm.weight",
            "dec_output_norm": "dec.output_norm.weight",
            "lm_head": "output.weight",
        },
        is_gated_act=True,
        normalize_before=True,
        scale_embedding=True,
        default_tie_word_embeddings=True,
        default_bias=False,
        default_norm_eps=DEFAULT_RMS_NORM_EPS,
        default_decoder_start_token_id=2,
        uses_relative_position_bias=False,
    ),
    "bart": Seq2SeqFamilySpec(
        model_type="bart",
        title="BART",
        hf_architecture="BartForConditionalGeneration",
        gguf_arch="bart",
        pos_encoding="learned",
        activation="gelu",
        norm_kind="layernorm",
        hf_tensors=_bart_hf_map(has_final_norm=False),
        gguf_tensors=_bart_gguf_map(has_final_norm=False),
        normalize_before=False,
        scale_embedding=False,
        default_tie_word_embeddings=True,
        default_bias=True,
        default_norm_eps=DEFAULT_LAYER_NORM_EPS,
        default_decoder_start_token_id=2,
        default_forced_bos_token_id=0,
    ),
    "mbart": Seq2SeqFamilySpec(
        model_type="mbart",
        title="mBART",
        hf_architecture="MBartForConditionalGeneration",
        gguf_arch="mbart",
        pos_encoding="learned",
        activation="gelu",
        norm_kind="layernorm",
        hf_tensors=_bart_hf_map(has_final_norm=True),
        gguf_tensors=_bart_gguf_map(has_final_norm=True),
        normalize_before=True,
        scale_embedding=True,
        default_tie_word_embeddings=True,
        default_bias=True,
        default_norm_eps=DEFAULT_LAYER_NORM_EPS,
        default_decoder_start_token_id=2,
        supports_lang_codes=True,
    ),
    "nllb": Seq2SeqFamilySpec(
        model_type="nllb",
        title="NLLB",
        hf_architecture="M2M100ForConditionalGeneration",
        gguf_arch="nllb",
        pos_encoding="sinusoidal",
        activation="relu",
        norm_kind="layernorm",
        hf_tensors=_bart_hf_map(has_final_norm=True),
        gguf_tensors=_bart_gguf_map(has_final_norm=True),
        normalize_before=True,
        scale_embedding=True,
        default_tie_word_embeddings=True,
        default_bias=True,
        default_norm_eps=DEFAULT_LAYER_NORM_EPS,
        default_decoder_start_token_id=2,
        supports_lang_codes=True,
    ),
    "m2m_100": Seq2SeqFamilySpec(
        model_type="m2m_100",
        title="M2M-100",
        hf_architecture="M2M100ForConditionalGeneration",
        gguf_arch="m2m_100",
        pos_encoding="sinusoidal",
        activation="relu",
        norm_kind="layernorm",
        hf_tensors=_bart_hf_map(has_final_norm=True),
        gguf_tensors=_bart_gguf_map(has_final_norm=True),
        normalize_before=True,
        scale_embedding=True,
        default_tie_word_embeddings=True,
        default_bias=True,
        default_norm_eps=DEFAULT_LAYER_NORM_EPS,
        default_decoder_start_token_id=2,
        supports_lang_codes=True,
    ),
    "marian": Seq2SeqFamilySpec(
        model_type="marian",
        title="Marian",
        hf_architecture="MarianMTModel",
        gguf_arch="marian",
        pos_encoding="sinusoidal",
        activation="swish",
        norm_kind="layernorm",
        hf_tensors=_bart_hf_map(has_final_norm=False),
        gguf_tensors=_bart_gguf_map(has_final_norm=False),
        normalize_before=False,
        scale_embedding=True,
        default_tie_word_embeddings=True,
        default_bias=True,
        default_norm_eps=DEFAULT_LAYER_NORM_EPS,
        default_decoder_start_token_id=0,
    ),
}

T5: Final[Family] = LLAMA._replace(title="T5", gguf="t5")
MT5: Final[Family] = LLAMA._replace(title="mT5", gguf="mt5")
UMT5: Final[Family] = LLAMA._replace(title="UMT5", gguf="umt5")
BYT5: Final[Family] = LLAMA._replace(title="ByT5", gguf="byt5")
T5GEMMA: Final[Family] = LLAMA._replace(title="T5Gemma", gguf="t5gemma")
BART: Final[Family] = LLAMA._replace(title="BART", gguf="bart")
MBART: Final[Family] = LLAMA._replace(title="mBART", gguf="mbart")
NLLB: Final[Family] = LLAMA._replace(title="NLLB", gguf="nllb")
M2M_100: Final[Family] = LLAMA._replace(title="M2M-100", gguf="m2m_100")
MARIAN: Final[Family] = LLAMA._replace(title="Marian", gguf="marian")


def _lookup_first(config: Mapping[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in config and config[key] is not None:
            return config[key]
    return default


def _require_pos_int(value: Any, name: str, model_type: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        refuse(f"{model_type} requires positive integer {name}, got {value!r}")
    return value


def _require_non_neg_int(value: Any, name: str, model_type: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        refuse(f"{model_type} requires non-negative integer {name}, got {value!r}")
    return value


def normalize_seq2seq_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize an Encoder-Decoder (Seq2Seq) HF `config.json` into canonical fields."""
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    model_type = str(config.get("model_type", "")).strip()
    if model_type not in SEQ2SEQ_FAMILY_SPECS:
        refuse(f"unknown seq2seq model_type {model_type!r}; expected one of {sorted(SEQ2SEQ_FAMILY_SPECS)}")
    spec = SEQ2SEQ_FAMILY_SPECS[model_type]

    raw_enc_cfg = config.get("encoder")
    enc_cfg: Mapping[str, Any] = raw_enc_cfg if isinstance(raw_enc_cfg, Mapping) else {}
    raw_dec_cfg = config.get("decoder")
    dec_cfg: Mapping[str, Any] = raw_dec_cfg if isinstance(raw_dec_cfg, Mapping) else {}

    vocab_raw = _lookup_first(config, ("vocab_size",))
    if vocab_raw is None:
        vocab_raw = _lookup_first(enc_cfg, ("vocab_size",)) or _lookup_first(dec_cfg, ("vocab_size",))
    vocab_size = _require_pos_int(vocab_raw, "vocab_size", model_type)

    d_model_raw = _lookup_first(config, ("d_model", "hidden_size"))
    if d_model_raw is None:
        d_model_raw = _lookup_first(enc_cfg, ("hidden_size", "d_model"))
    d_model = _require_pos_int(d_model_raw, "d_model", model_type)

    enc_layers_raw = _lookup_first(config, ("encoder_layers", "num_layers", "num_hidden_layers"))
    if enc_layers_raw is None:
        enc_layers_raw = _lookup_first(enc_cfg, ("num_hidden_layers", "num_layers"))
    encoder_layers = _require_pos_int(enc_layers_raw, "encoder_layers", model_type)

    dec_layers_raw = _lookup_first(config, ("decoder_layers", "num_decoder_layers"))
    if dec_layers_raw is None:
        dec_layers_raw = _lookup_first(dec_cfg, ("num_hidden_layers", "num_layers"), encoder_layers)
    decoder_layers = _require_pos_int(dec_layers_raw, "decoder_layers", model_type)

    enc_heads_raw = _lookup_first(config, ("encoder_attention_heads", "num_heads", "num_attention_heads"))
    if enc_heads_raw is None:
        enc_heads_raw = _lookup_first(enc_cfg, ("num_attention_heads", "num_heads"))
    encoder_attention_heads = _require_pos_int(enc_heads_raw, "encoder_attention_heads", model_type)

    dec_heads_raw = _lookup_first(config, ("decoder_attention_heads",))
    if dec_heads_raw is None:
        dec_heads_raw = _lookup_first(dec_cfg, ("num_attention_heads", "num_heads"), encoder_attention_heads)
    decoder_attention_heads = _require_pos_int(dec_heads_raw, "decoder_attention_heads", model_type)

    d_kv_raw = _lookup_first(config, ("d_kv", "head_dim"))
    if d_kv_raw is None:
        d_kv_raw = _lookup_first(enc_cfg, ("head_dim",))
    if d_kv_raw is not None:
        d_kv = _require_pos_int(d_kv_raw, "d_kv", model_type)
    else:
        if d_model % encoder_attention_heads != 0:
            refuse(
                f"{model_type} d_model ({d_model}) must be divisible by "
                f"encoder_attention_heads ({encoder_attention_heads})"
            )
        d_kv = d_model // encoder_attention_heads

    enc_ffn_raw = _lookup_first(config, ("encoder_ffn_dim", "d_ff", "intermediate_size"))
    if enc_ffn_raw is None:
        enc_ffn_raw = _lookup_first(enc_cfg, ("intermediate_size", "d_ff"))
    encoder_ffn_dim = _require_pos_int(enc_ffn_raw, "encoder_ffn_dim", model_type)

    dec_ffn_raw = _lookup_first(config, ("decoder_ffn_dim",))
    if dec_ffn_raw is None:
        dec_ffn_raw = _lookup_first(dec_cfg, ("intermediate_size", "d_ff"), encoder_ffn_dim)
    decoder_ffn_dim = _require_pos_int(dec_ffn_raw, "decoder_ffn_dim", model_type)

    max_pos_raw = _lookup_first(config, ("max_position_embeddings", "n_positions"), 1024)
    max_position_embeddings = _require_pos_int(max_pos_raw, "max_position_embeddings", model_type)

    norm_eps_raw = _lookup_first(
        config,
        ("layer_norm_epsilon", "rms_norm_eps", "layer_norm_eps"),
        spec.default_norm_eps,
    )
    if isinstance(norm_eps_raw, bool) or not isinstance(norm_eps_raw, (int, float)) or float(norm_eps_raw) <= 0.0:
        refuse(f"{model_type} requires positive norm_eps, got {norm_eps_raw!r}")
    norm_eps = float(norm_eps_raw)

    # Activation & gating (T5 `feed_forward_proj` like "gated-gelu" or "relu")
    is_gated_act = bool(config.get("is_gated_act", spec.is_gated_act))
    ff_proj = config.get("feed_forward_proj")
    if isinstance(ff_proj, str) and ff_proj.strip():
        ff_proj_norm = ff_proj.strip().lower()
        if ff_proj_norm.startswith("gated-"):
            is_gated_act = True
            activation = ff_proj_norm.removeprefix("gated-")
        else:
            activation = ff_proj_norm
    else:
        activation = str(
            _lookup_first(
                config,
                ("activation_function", "hidden_activation", "hidden_act", "dense_act_fn"),
                spec.activation,
            )
        )

    rel_buckets = spec.relative_attention_num_buckets
    rel_max_dist = spec.relative_attention_max_distance
    if spec.uses_relative_position_bias:
        rel_buckets = _require_pos_int(
            config.get("relative_attention_num_buckets", spec.relative_attention_num_buckets),
            "relative_attention_num_buckets",
            model_type,
        )
        rel_max_dist = _require_pos_int(
            config.get("relative_attention_max_distance", spec.relative_attention_max_distance),
            "relative_attention_max_distance",
            model_type,
        )

    decoder_start_raw = _lookup_first(
        config,
        ("decoder_start_token_id",),
        spec.default_decoder_start_token_id,
    )
    decoder_start_token_id = _require_non_neg_int(decoder_start_raw, "decoder_start_token_id", model_type)

    forced_bos_raw = config.get("forced_bos_token_id", spec.default_forced_bos_token_id)
    forced_bos_token_id: int | None
    if forced_bos_raw is None:
        forced_bos_token_id = None
    else:
        forced_bos_token_id = _require_non_neg_int(forced_bos_raw, "forced_bos_token_id", model_type)

    lang_code_raw = config.get("lang_code_to_id")
    lang_code_to_id: dict[str, int] = {}
    if lang_code_raw is not None:
        if not isinstance(lang_code_raw, Mapping):
            refuse(f"{model_type} lang_code_to_id must be a mapping, got {type(lang_code_raw).__name__}")
        for lang_code, tok_id in lang_code_raw.items():
            if not isinstance(lang_code, str) or not lang_code.strip():
                refuse(f"{model_type} lang_code_to_id keys must be non-empty strings, got {lang_code!r}")
            lang_code_to_id[lang_code] = _require_non_neg_int(
                tok_id, f"lang_code_to_id[{lang_code!r}]", model_type
            )

    return {
        "model_type": model_type,
        "title": spec.title,
        "hf_architecture": spec.hf_architecture,
        "gguf_arch": spec.gguf_arch,
        "pos_encoding": spec.pos_encoding,
        "norm_kind": spec.norm_kind,
        "vocab_size": vocab_size,
        "d_model": d_model,
        "d_kv": d_kv,
        "encoder_layers": encoder_layers,
        "decoder_layers": decoder_layers,
        "encoder_attention_heads": encoder_attention_heads,
        "decoder_attention_heads": decoder_attention_heads,
        "encoder_ffn_dim": encoder_ffn_dim,
        "decoder_ffn_dim": decoder_ffn_dim,
        "max_position_embeddings": max_position_embeddings,
        "norm_eps": norm_eps,
        "activation": activation,
        "is_gated_act": is_gated_act,
        "normalize_before": bool(config.get("normalize_before", spec.normalize_before)),
        "scale_embedding": bool(config.get("scale_embedding", spec.scale_embedding)),
        "tie_word_embeddings": bool(config.get("tie_word_embeddings", spec.default_tie_word_embeddings)),
        "has_bias": bool(_lookup_first(config, ("use_bias", "attention_bias", "bias"), spec.default_bias)),
        "uses_relative_position_bias": spec.uses_relative_position_bias,
        "relative_attention_num_buckets": rel_buckets,
        "relative_attention_max_distance": rel_max_dist,
        "has_cross_attention": spec.has_cross_attention,
        "supports_lang_codes": spec.supports_lang_codes,
        "byte_level": spec.byte_level,
        "decoder_start_token_id": decoder_start_token_id,
        "forced_bos_token_id": forced_bos_token_id,
        "eos_token_id": config.get("eos_token_id"),
        "bos_token_id": config.get("bos_token_id"),
        "pad_token_id": config.get("pad_token_id"),
        "lang_code_to_id": lang_code_to_id,
        "hf_tensors": dict(spec.hf_tensors),
        "gguf_tensors": dict(spec.gguf_tensors),
    }


def seq2seq_tensor_map(model_type: str, layer_idx: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(hf_tensors, gguf_tensors)` formatted for encoder/decoder layer `layer_idx`."""
    if model_type not in SEQ2SEQ_FAMILY_SPECS:
        refuse(f"unknown seq2seq model_type {model_type!r}; expected one of {sorted(SEQ2SEQ_FAMILY_SPECS)}")
    if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    spec = SEQ2SEQ_FAMILY_SPECS[model_type]
    hf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.hf_tensors.items()}
    gguf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.gguf_tensors.items()}
    return hf, gguf


__all__ = [
    "BART",
    "BYT5",
    "DEFAULT_LAYER_NORM_EPS",
    "DEFAULT_REL_ATTN_BUCKETS",
    "DEFAULT_REL_ATTN_MAX_DISTANCE",
    "DEFAULT_RMS_NORM_EPS",
    "M2M_100",
    "MARIAN",
    "MBART",
    "MT5",
    "NLLB",
    "SEQ2SEQ_FAMILY_SPECS",
    "Seq2SeqFamilySpec",
    "T5",
    "T5GEMMA",
    "UMT5",
    "normalize_seq2seq_config",
    "seq2seq_tensor_map",
]
