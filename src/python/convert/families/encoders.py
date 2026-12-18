"""T3108: Bidirectional encoder conversion family definitions.

Covers 11 bidirectional encoder architectures:
- `bert` (BERT, `BertModel`, GGUF `"bert"`)
- `nomic_bert` (Nomic-BERT, `NomicBertModel`, GGUF `"nomic-bert"`)
- `modernbert` (ModernBERT, `ModernBertModel`, GGUF `"modernbert"`)
- `roberta` (RoBERTa, `RobertaModel`, GGUF `"roberta"`)
- `xlm_roberta` (XLM-RoBERTa, `XLMRobertaModel`, GGUF `"xlm-roberta"`)
- `deberta_v2` (DeBERTa-v2/v3, `DebertaV2Model`, GGUF `"deberta-v2"`)
- `bge_m3` (BGE-M3, `BgeM3Model`, GGUF `"bge-m3"`)
- `mpnet` (MPNet, `MPNetModel`, GGUF `"mpnet"`)
- `distilbert` (DistilBERT, `DistilBertModel`, GGUF `"distilbert"`)
- `albert` (ALBERT, `AlbertModel`, GGUF `"albert"`)
- `electra` (ELECTRA, `ElectraModel`, GGUF `"electra"`)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from convert.families.family import Family, finite, refuse
from convert.families.llama import LLAMA

DEFAULT_ENCODER_NORM_EPS: Final[float] = 1e-12
DEFAULT_ROBERTA_NORM_EPS: Final[float] = 1e-5
DEFAULT_DEBERTA_NORM_EPS: Final[float] = 1e-7
DEFAULT_ROPE_THETA: Final[float] = 10000.0
DEFAULT_MODERNBERT_ROPE_THETA: Final[float] = 160000.0
DEFAULT_NOMIC_ROPE_THETA: Final[float] = 1000.0

SUPPORTED_POOLING_TYPES: Final[tuple[str, ...]] = ("cls", "mean", "last_token")
SUPPORTED_POS_ENCODINGS: Final[tuple[str, ...]] = (
    "learned",
    "learned_offset",
    "rope",
    "relative_disentangled",
    "relative_bucket",
)


@dataclass(frozen=True)
class EncoderFamilySpec:
    """Safetensors/GGUF mapping specification for a bidirectional encoder family."""

    model_type: str
    title: str
    hf_architecture: str
    gguf_arch: str
    encoder_arch: str
    pos_encoding: str
    activation: str
    norm_kind: str
    pre_norm: bool
    has_token_type_embeddings: bool
    has_bias: bool
    has_fused_qkv: bool
    has_relative_position_bias: bool
    has_pooler: bool
    default_pooling: str
    default_norm_eps: float
    default_rope_theta: float | None
    default_padding_idx: int
    default_type_vocab_size: int
    layer_prefix: str
    hf_tensors: Mapping[str, str]
    gguf_tensors: Mapping[str, str]
    uses_weight_sharing: bool = False
    local_attention_window: int | None = None
    global_attn_every_n_layers: int | None = None
    gguf_metadata_keys: Mapping[str, Any] = field(default_factory=dict)


def _bert_like_hf_map(
    prefix: str = "encoder.layer.{i}.",
    *,
    has_token_type: bool = True,
    has_pooler: bool = True,
    has_bias: bool = True,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    mapping: dict[str, str] = {
        "word_embeddings": "embeddings.word_embeddings.weight",
        "position_embeddings": "embeddings.position_embeddings.weight",
        "emb_norm_weight": "embeddings.LayerNorm.weight",
        "emb_norm_bias": "embeddings.LayerNorm.bias",
        "q_proj": f"{prefix}attention.self.query.weight",
        "k_proj": f"{prefix}attention.self.key.weight",
        "v_proj": f"{prefix}attention.self.value.weight",
        "o_proj": f"{prefix}attention.output.dense.weight",
        "norm1_weight": f"{prefix}attention.output.LayerNorm.weight",
        "norm1_bias": f"{prefix}attention.output.LayerNorm.bias",
        "up_proj": f"{prefix}intermediate.dense.weight",
        "down_proj": f"{prefix}output.dense.weight",
        "norm2_weight": f"{prefix}output.LayerNorm.weight",
        "norm2_bias": f"{prefix}output.LayerNorm.bias",
    }
    if has_token_type:
        mapping["token_type_embeddings"] = "embeddings.token_type_embeddings.weight"
    if has_bias:
        mapping.update(
            {
                "q_bias": f"{prefix}attention.self.query.bias",
                "k_bias": f"{prefix}attention.self.key.bias",
                "v_bias": f"{prefix}attention.self.value.bias",
                "o_bias": f"{prefix}attention.output.dense.bias",
                "up_bias": f"{prefix}intermediate.dense.bias",
                "down_bias": f"{prefix}output.dense.bias",
            }
        )
    if has_pooler:
        mapping["pooler_weight"] = "pooler.dense.weight"
        mapping["pooler_bias"] = "pooler.dense.bias"
    if extra:
        mapping.update(extra)
    return mapping


def _bert_like_gguf_map(
    *,
    has_token_type: bool = True,
    has_pooler: bool = True,
    has_bias: bool = True,
    has_position_embeddings: bool = True,
    has_fused_qkv: bool = False,
    has_gate_proj: bool = False,
    has_final_norm: bool = False,
    norm_has_bias: bool = True,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    mapping: dict[str, str] = {
        "word_embeddings": "token_embd.weight",
        "emb_norm_weight": "token_embd_norm.weight",
        "o_proj": "blk.{i}.attn_output.weight",
        "norm1_weight": "blk.{i}.attn_output_norm.weight",
        "up_proj": "blk.{i}.ffn_up.weight",
        "down_proj": "blk.{i}.ffn_down.weight",
        "norm2_weight": "blk.{i}.layer_output_norm.weight",
    }
    if norm_has_bias:
        mapping["emb_norm_bias"] = "token_embd_norm.bias"
        mapping["norm1_bias"] = "blk.{i}.attn_output_norm.bias"
        mapping["norm2_bias"] = "blk.{i}.layer_output_norm.bias"
    if has_position_embeddings:
        mapping["position_embeddings"] = "position_embd.weight"
    if has_token_type:
        mapping["token_type_embeddings"] = "token_types.weight"
    if has_fused_qkv:
        mapping["qkv_proj"] = "blk.{i}.attn_qkv.weight"
    else:
        mapping["q_proj"] = "blk.{i}.attn_q.weight"
        mapping["k_proj"] = "blk.{i}.attn_k.weight"
        mapping["v_proj"] = "blk.{i}.attn_v.weight"
    if has_bias:
        if has_fused_qkv:
            mapping["qkv_bias"] = "blk.{i}.attn_qkv.bias"
        else:
            mapping["q_bias"] = "blk.{i}.attn_q.bias"
            mapping["k_bias"] = "blk.{i}.attn_k.bias"
            mapping["v_bias"] = "blk.{i}.attn_v.bias"
        mapping["o_bias"] = "blk.{i}.attn_output.bias"
        mapping["up_bias"] = "blk.{i}.ffn_up.bias"
        mapping["down_bias"] = "blk.{i}.ffn_down.bias"
    if has_gate_proj:
        mapping["gate_proj"] = "blk.{i}.ffn_gate.weight"
    if has_final_norm:
        mapping["final_norm_weight"] = "output_norm.weight"
        if norm_has_bias:
            mapping["final_norm_bias"] = "output_norm.bias"
    if has_pooler:
        mapping["pooler_weight"] = "pooler.dense.weight"
        mapping["pooler_bias"] = "pooler.dense.bias"
    if extra:
        mapping.update(extra)
    return mapping


def _pooling_id(pooling: str) -> int:
    return {"none": 0, "mean": 1, "cls": 2, "last_token": 3}.get(pooling, 1)


ENCODER_FAMILY_SPECS: Final[dict[str, EncoderFamilySpec]] = {
    "bert": EncoderFamilySpec(
        model_type="bert",
        title="BERT",
        hf_architecture="BertModel",
        gguf_arch="bert",
        encoder_arch="bert",
        pos_encoding="learned",
        activation="gelu",
        norm_kind="layernorm",
        pre_norm=False,
        has_token_type_embeddings=True,
        has_bias=True,
        has_fused_qkv=False,
        has_relative_position_bias=False,
        has_pooler=True,
        default_pooling="cls",
        default_norm_eps=DEFAULT_ENCODER_NORM_EPS,
        default_rope_theta=None,
        default_padding_idx=0,
        default_type_vocab_size=2,
        layer_prefix="encoder.layer.{i}.",
        hf_tensors=_bert_like_hf_map(),
        gguf_tensors=_bert_like_gguf_map(),
        gguf_metadata_keys={
            "pooling_type": "bert.pooling_type",
            "qkv_layout": "separate",
            "relative_position_bias": False,
        },
    ),
    "nomic_bert": EncoderFamilySpec(
        model_type="nomic_bert",
        title="Nomic-BERT",
        hf_architecture="NomicBertModel",
        gguf_arch="nomic-bert",
        encoder_arch="nomic-bert",
        pos_encoding="rope",
        activation="swiglu",
        norm_kind="layernorm",
        pre_norm=True,
        has_token_type_embeddings=True,
        has_bias=False,
        has_fused_qkv=True,
        has_relative_position_bias=False,
        has_pooler=False,
        default_pooling="mean",
        default_norm_eps=DEFAULT_ENCODER_NORM_EPS,
        default_rope_theta=DEFAULT_NOMIC_ROPE_THETA,
        default_padding_idx=0,
        default_type_vocab_size=2,
        layer_prefix="encoder.layers.{i}.",
        hf_tensors={
            "word_embeddings": "embeddings.word_embeddings.weight",
            "token_type_embeddings": "embeddings.token_type_embeddings.weight",
            "emb_norm_weight": "emb_ln.weight",
            "emb_norm_bias": "emb_ln.bias",
            "qkv_proj": "encoder.layers.{i}.attn.Wqkv.weight",
            "o_proj": "encoder.layers.{i}.attn.out_proj.weight",
            "norm1_weight": "encoder.layers.{i}.norm1.weight",
            "norm1_bias": "encoder.layers.{i}.norm1.bias",
            "gate_proj": "encoder.layers.{i}.mlp.fc12.weight",
            "up_proj": "encoder.layers.{i}.mlp.fc11.weight",
            "down_proj": "encoder.layers.{i}.mlp.fc2.weight",
            "norm2_weight": "encoder.layers.{i}.norm2.weight",
            "norm2_bias": "encoder.layers.{i}.norm2.bias",
            "final_norm_weight": "emb_ln.weight",
            "final_norm_bias": "emb_ln.bias",
        },
        gguf_tensors=_bert_like_gguf_map(
            has_token_type=True,
            has_pooler=False,
            has_bias=False,
            has_position_embeddings=False,
            has_fused_qkv=True,
            has_gate_proj=True,
            has_final_norm=True,
            norm_has_bias=True,
        ),
        gguf_metadata_keys={
            "pooling_type": "nomic-bert.pooling_type",
            "rope_freq_base": "nomic-bert.rope.freq_base",
            "qkv_layout": "fused",
            "relative_position_bias": False,
        },
    ),
    "modernbert": EncoderFamilySpec(
        model_type="modernbert",
        title="ModernBERT",
        hf_architecture="ModernBertModel",
        gguf_arch="modernbert",
        encoder_arch="modernbert",
        pos_encoding="rope",
        activation="geglu",
        norm_kind="rmsnorm",
        pre_norm=True,
        has_token_type_embeddings=False,
        has_bias=False,
        has_fused_qkv=True,
        has_relative_position_bias=False,
        has_pooler=False,
        default_pooling="mean",
        default_norm_eps=DEFAULT_ROBERTA_NORM_EPS,
        default_rope_theta=DEFAULT_MODERNBERT_ROPE_THETA,
        default_padding_idx=0,
        default_type_vocab_size=0,
        layer_prefix="layers.{i}.",
        hf_tensors={
            "word_embeddings": "embeddings.tok_embeddings.weight",
            "emb_norm_weight": "embeddings.norm.weight",
            "qkv_proj": "layers.{i}.attn.Wqkv.weight",
            "o_proj": "layers.{i}.attn.Wo.weight",
            "norm1_weight": "layers.{i}.attn_norm.weight",
            "up_proj": "layers.{i}.mlp.Wi.weight",
            "down_proj": "layers.{i}.mlp.Wo.weight",
            "norm2_weight": "layers.{i}.mlp_norm.weight",
            "final_norm_weight": "final_norm.weight",
        },
        gguf_tensors=_bert_like_gguf_map(
            has_token_type=False,
            has_pooler=False,
            has_bias=False,
            has_position_embeddings=False,
            has_fused_qkv=True,
            has_gate_proj=True,
            has_final_norm=True,
            norm_has_bias=False,
        ),
        local_attention_window=128,
        global_attn_every_n_layers=3,
        gguf_metadata_keys={
            "pooling_type": "modernbert.pooling_type",
            "rope_freq_base": "modernbert.rope.freq_base",
            "local_attention_window": "modernbert.attention.sliding_window",
            "global_attn_every_n_layers": "modernbert.attention.global_every_n",
            "qkv_layout": "fused",
            "relative_position_bias": False,
        },
    ),
    "roberta": EncoderFamilySpec(
        model_type="roberta",
        title="RoBERTa",
        hf_architecture="RobertaModel",
        gguf_arch="roberta",
        encoder_arch="xlm-roberta",
        pos_encoding="learned_offset",
        activation="gelu",
        norm_kind="layernorm",
        pre_norm=False,
        has_token_type_embeddings=True,
        has_bias=True,
        has_fused_qkv=False,
        has_relative_position_bias=False,
        has_pooler=True,
        default_pooling="mean",
        default_norm_eps=DEFAULT_ROBERTA_NORM_EPS,
        default_rope_theta=None,
        default_padding_idx=1,
        default_type_vocab_size=1,
        layer_prefix="encoder.layer.{i}.",
        hf_tensors=_bert_like_hf_map(),
        gguf_tensors=_bert_like_gguf_map(),
        gguf_metadata_keys={
            "pooling_type": "roberta.pooling_type",
            "qkv_layout": "separate",
            "relative_position_bias": False,
        },
    ),
    "xlm_roberta": EncoderFamilySpec(
        model_type="xlm_roberta",
        title="XLM-RoBERTa",
        hf_architecture="XLMRobertaModel",
        gguf_arch="xlm-roberta",
        encoder_arch="xlm-roberta",
        pos_encoding="learned_offset",
        activation="gelu",
        norm_kind="layernorm",
        pre_norm=False,
        has_token_type_embeddings=True,
        has_bias=True,
        has_fused_qkv=False,
        has_relative_position_bias=False,
        has_pooler=True,
        default_pooling="mean",
        default_norm_eps=DEFAULT_ROBERTA_NORM_EPS,
        default_rope_theta=None,
        default_padding_idx=1,
        default_type_vocab_size=1,
        layer_prefix="encoder.layer.{i}.",
        hf_tensors=_bert_like_hf_map(),
        gguf_tensors=_bert_like_gguf_map(),
        gguf_metadata_keys={
            "pooling_type": "xlm-roberta.pooling_type",
            "qkv_layout": "separate",
            "relative_position_bias": False,
        },
    ),
    "deberta_v2": EncoderFamilySpec(
        model_type="deberta_v2",
        title="DeBERTa-v2",
        hf_architecture="DebertaV2Model",
        gguf_arch="deberta-v2",
        encoder_arch="bert",
        pos_encoding="relative_disentangled",
        activation="gelu",
        norm_kind="layernorm",
        pre_norm=False,
        has_token_type_embeddings=False,
        has_bias=True,
        has_fused_qkv=False,
        has_relative_position_bias=True,
        has_pooler=False,
        default_pooling="mean",
        default_norm_eps=DEFAULT_DEBERTA_NORM_EPS,
        default_rope_theta=None,
        default_padding_idx=0,
        default_type_vocab_size=0,
        layer_prefix="encoder.layer.{i}.",
        hf_tensors={
            "word_embeddings": "embeddings.word_embeddings.weight",
            "emb_norm_weight": "embeddings.LayerNorm.weight",
            "emb_norm_bias": "embeddings.LayerNorm.bias",
            "q_proj": "encoder.layer.{i}.attention.self.query_proj.weight",
            "k_proj": "encoder.layer.{i}.attention.self.key_proj.weight",
            "v_proj": "encoder.layer.{i}.attention.self.value_proj.weight",
            "q_bias": "encoder.layer.{i}.attention.self.query_proj.bias",
            "k_bias": "encoder.layer.{i}.attention.self.key_proj.bias",
            "v_bias": "encoder.layer.{i}.attention.self.value_proj.bias",
            "o_proj": "encoder.layer.{i}.attention.output.dense.weight",
            "o_bias": "encoder.layer.{i}.attention.output.dense.bias",
            "norm1_weight": "encoder.layer.{i}.attention.output.LayerNorm.weight",
            "norm1_bias": "encoder.layer.{i}.attention.output.LayerNorm.bias",
            "up_proj": "encoder.layer.{i}.intermediate.dense.weight",
            "up_bias": "encoder.layer.{i}.intermediate.dense.bias",
            "down_proj": "encoder.layer.{i}.output.dense.weight",
            "down_bias": "encoder.layer.{i}.output.dense.bias",
            "norm2_weight": "encoder.layer.{i}.output.LayerNorm.weight",
            "norm2_bias": "encoder.layer.{i}.output.LayerNorm.bias",
            "rel_embeddings": "encoder.rel_embeddings.weight",
            "rel_norm_weight": "encoder.LayerNorm.weight",
            "rel_norm_bias": "encoder.LayerNorm.bias",
        },
        gguf_tensors=_bert_like_gguf_map(
            has_token_type=False,
            has_pooler=False,
            has_bias=True,
            has_position_embeddings=False,
            extra={
                "rel_embeddings": "token_rel_embd.weight",
                "rel_norm_weight": "rel_embd_norm.weight",
                "rel_norm_bias": "rel_embd_norm.bias",
            },
        ),
        gguf_metadata_keys={
            "pooling_type": "deberta-v2.pooling_type",
            "qkv_layout": "separate",
            "relative_position_bias": True,
            "relative_position_kind": "disentangled",
        },
    ),
    "bge_m3": EncoderFamilySpec(
        model_type="bge_m3",
        title="BGE-M3",
        hf_architecture="BgeM3Model",
        gguf_arch="bge-m3",
        encoder_arch="xlm-roberta",
        pos_encoding="learned_offset",
        activation="gelu",
        norm_kind="layernorm",
        pre_norm=False,
        has_token_type_embeddings=True,
        has_bias=True,
        has_fused_qkv=False,
        has_relative_position_bias=False,
        has_pooler=True,
        default_pooling="cls",
        default_norm_eps=DEFAULT_ROBERTA_NORM_EPS,
        default_rope_theta=None,
        default_padding_idx=1,
        default_type_vocab_size=1,
        layer_prefix="encoder.layer.{i}.",
        hf_tensors=_bert_like_hf_map(),
        gguf_tensors=_bert_like_gguf_map(),
        gguf_metadata_keys={
            "pooling_type": "bge-m3.pooling_type",
            "qkv_layout": "separate",
            "relative_position_bias": False,
        },
    ),
    "mpnet": EncoderFamilySpec(
        model_type="mpnet",
        title="MPNet",
        hf_architecture="MPNetModel",
        gguf_arch="mpnet",
        encoder_arch="bert",
        pos_encoding="relative_bucket",
        activation="gelu",
        norm_kind="layernorm",
        pre_norm=False,
        has_token_type_embeddings=False,
        has_bias=True,
        has_fused_qkv=False,
        has_relative_position_bias=True,
        has_pooler=True,
        default_pooling="mean",
        default_norm_eps=DEFAULT_ROBERTA_NORM_EPS,
        default_rope_theta=None,
        default_padding_idx=1,
        default_type_vocab_size=0,
        layer_prefix="encoder.layer.{i}.",
        hf_tensors={
            "word_embeddings": "embeddings.word_embeddings.weight",
            "position_embeddings": "embeddings.position_embeddings.weight",
            "emb_norm_weight": "embeddings.LayerNorm.weight",
            "emb_norm_bias": "embeddings.LayerNorm.bias",
            "q_proj": "encoder.layer.{i}.attention.attn.q.weight",
            "k_proj": "encoder.layer.{i}.attention.attn.k.weight",
            "v_proj": "encoder.layer.{i}.attention.attn.v.weight",
            "q_bias": "encoder.layer.{i}.attention.attn.q.bias",
            "k_bias": "encoder.layer.{i}.attention.attn.k.bias",
            "v_bias": "encoder.layer.{i}.attention.attn.v.bias",
            "o_proj": "encoder.layer.{i}.attention.attn.o.weight",
            "o_bias": "encoder.layer.{i}.attention.attn.o.bias",
            "norm1_weight": "encoder.layer.{i}.attention.LayerNorm.weight",
            "norm1_bias": "encoder.layer.{i}.attention.LayerNorm.bias",
            "up_proj": "encoder.layer.{i}.intermediate.dense.weight",
            "up_bias": "encoder.layer.{i}.intermediate.dense.bias",
            "down_proj": "encoder.layer.{i}.output.dense.weight",
            "down_bias": "encoder.layer.{i}.output.dense.bias",
            "norm2_weight": "encoder.layer.{i}.output.LayerNorm.weight",
            "norm2_bias": "encoder.layer.{i}.output.LayerNorm.bias",
            "relative_attention_bias": "encoder.relative_attention_bias.weight",
            "pooler_weight": "pooler.dense.weight",
            "pooler_bias": "pooler.dense.bias",
        },
        gguf_tensors=_bert_like_gguf_map(
            has_token_type=False,
            has_pooler=True,
            has_bias=True,
            has_position_embeddings=True,
            extra={"relative_attention_bias": "attn_rel_b.weight"},
        ),
        gguf_metadata_keys={
            "pooling_type": "mpnet.pooling_type",
            "qkv_layout": "separate",
            "relative_position_bias": True,
            "relative_position_kind": "bucket",
        },
    ),
    "distilbert": EncoderFamilySpec(
        model_type="distilbert",
        title="DistilBERT",
        hf_architecture="DistilBertModel",
        gguf_arch="distilbert",
        encoder_arch="bert",
        pos_encoding="learned",
        activation="gelu",
        norm_kind="layernorm",
        pre_norm=False,
        has_token_type_embeddings=False,
        has_bias=True,
        has_fused_qkv=False,
        has_relative_position_bias=False,
        has_pooler=False,
        default_pooling="mean",
        default_norm_eps=DEFAULT_ENCODER_NORM_EPS,
        default_rope_theta=None,
        default_padding_idx=0,
        default_type_vocab_size=0,
        layer_prefix="transformer.layer.{i}.",
        hf_tensors={
            "word_embeddings": "embeddings.word_embeddings.weight",
            "position_embeddings": "embeddings.position_embeddings.weight",
            "emb_norm_weight": "embeddings.LayerNorm.weight",
            "emb_norm_bias": "embeddings.LayerNorm.bias",
            "q_proj": "transformer.layer.{i}.attention.q_lin.weight",
            "k_proj": "transformer.layer.{i}.attention.k_lin.weight",
            "v_proj": "transformer.layer.{i}.attention.v_lin.weight",
            "q_bias": "transformer.layer.{i}.attention.q_lin.bias",
            "k_bias": "transformer.layer.{i}.attention.k_lin.bias",
            "v_bias": "transformer.layer.{i}.attention.v_lin.bias",
            "o_proj": "transformer.layer.{i}.attention.out_lin.weight",
            "o_bias": "transformer.layer.{i}.attention.out_lin.bias",
            "norm1_weight": "transformer.layer.{i}.sa_layer_norm.weight",
            "norm1_bias": "transformer.layer.{i}.sa_layer_norm.bias",
            "up_proj": "transformer.layer.{i}.ffn.lin1.weight",
            "up_bias": "transformer.layer.{i}.ffn.lin1.bias",
            "down_proj": "transformer.layer.{i}.ffn.lin2.weight",
            "down_bias": "transformer.layer.{i}.ffn.lin2.bias",
            "norm2_weight": "transformer.layer.{i}.output_layer_norm.weight",
            "norm2_bias": "transformer.layer.{i}.output_layer_norm.bias",
        },
        gguf_tensors=_bert_like_gguf_map(
            has_token_type=False,
            has_pooler=False,
            has_bias=True,
            has_position_embeddings=True,
        ),
        gguf_metadata_keys={
            "pooling_type": "distilbert.pooling_type",
            "qkv_layout": "separate",
            "relative_position_bias": False,
        },
    ),
    "albert": EncoderFamilySpec(
        model_type="albert",
        title="ALBERT",
        hf_architecture="AlbertModel",
        gguf_arch="albert",
        encoder_arch="bert",
        pos_encoding="learned",
        activation="gelu",
        norm_kind="layernorm",
        pre_norm=False,
        has_token_type_embeddings=True,
        has_bias=True,
        has_fused_qkv=False,
        has_relative_position_bias=False,
        has_pooler=True,
        default_pooling="cls",
        default_norm_eps=DEFAULT_ENCODER_NORM_EPS,
        default_rope_theta=None,
        default_padding_idx=0,
        default_type_vocab_size=2,
        layer_prefix="encoder.albert_layer_groups.0.albert_layers.0.",
        hf_tensors={
            "word_embeddings": "embeddings.word_embeddings.weight",
            "position_embeddings": "embeddings.position_embeddings.weight",
            "token_type_embeddings": "embeddings.token_type_embeddings.weight",
            "emb_norm_weight": "embeddings.LayerNorm.weight",
            "emb_norm_bias": "embeddings.LayerNorm.bias",
            "embedding_hidden_mapping_in": "encoder.embedding_hidden_mapping_in.weight",
            "q_proj": "encoder.albert_layer_groups.0.albert_layers.0.attention.query.weight",
            "k_proj": "encoder.albert_layer_groups.0.albert_layers.0.attention.key.weight",
            "v_proj": "encoder.albert_layer_groups.0.albert_layers.0.attention.value.weight",
            "q_bias": "encoder.albert_layer_groups.0.albert_layers.0.attention.query.bias",
            "k_bias": "encoder.albert_layer_groups.0.albert_layers.0.attention.key.bias",
            "v_bias": "encoder.albert_layer_groups.0.albert_layers.0.attention.value.bias",
            "o_proj": "encoder.albert_layer_groups.0.albert_layers.0.attention.dense.weight",
            "o_bias": "encoder.albert_layer_groups.0.albert_layers.0.attention.dense.bias",
            "norm1_weight": "encoder.albert_layer_groups.0.albert_layers.0.attention.LayerNorm.weight",
            "norm1_bias": "encoder.albert_layer_groups.0.albert_layers.0.attention.LayerNorm.bias",
            "up_proj": "encoder.albert_layer_groups.0.albert_layers.0.ffn.weight",
            "up_bias": "encoder.albert_layer_groups.0.albert_layers.0.ffn.bias",
            "down_proj": "encoder.albert_layer_groups.0.albert_layers.0.ffn_output.weight",
            "down_bias": "encoder.albert_layer_groups.0.albert_layers.0.ffn_output.bias",
            "norm2_weight": "encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.weight",
            "norm2_bias": "encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.bias",
            "pooler_weight": "pooler.weight",
            "pooler_bias": "pooler.bias",
        },
        gguf_tensors=_bert_like_gguf_map(
            has_token_type=True,
            has_pooler=True,
            has_bias=True,
            has_position_embeddings=True,
            extra={"embedding_hidden_mapping_in": "token_embd_proj.weight"},
        ),
        uses_weight_sharing=True,
        gguf_metadata_keys={
            "pooling_type": "albert.pooling_type",
            "qkv_layout": "separate",
            "relative_position_bias": False,
            "weight_sharing": True,
        },
    ),
    "electra": EncoderFamilySpec(
        model_type="electra",
        title="ELECTRA",
        hf_architecture="ElectraModel",
        gguf_arch="electra",
        encoder_arch="bert",
        pos_encoding="learned",
        activation="gelu",
        norm_kind="layernorm",
        pre_norm=False,
        has_token_type_embeddings=True,
        has_bias=True,
        has_fused_qkv=False,
        has_relative_position_bias=False,
        has_pooler=False,
        default_pooling="cls",
        default_norm_eps=DEFAULT_ENCODER_NORM_EPS,
        default_rope_theta=None,
        default_padding_idx=0,
        default_type_vocab_size=2,
        layer_prefix="encoder.layer.{i}.",
        hf_tensors=_bert_like_hf_map(has_pooler=False),
        gguf_tensors=_bert_like_gguf_map(has_pooler=False),
        gguf_metadata_keys={
            "pooling_type": "electra.pooling_type",
            "qkv_layout": "separate",
            "relative_position_bias": False,
        },
    ),
}

BERT: Final[Family] = LLAMA._replace(title="BERT", gguf="bert")
NOMIC_BERT: Final[Family] = LLAMA._replace(title="Nomic-BERT", gguf="nomic-bert")
MODERNBERT: Final[Family] = LLAMA._replace(title="ModernBERT", gguf="modernbert")
ROBERTA: Final[Family] = LLAMA._replace(title="RoBERTa", gguf="roberta")
XLM_ROBERTA: Final[Family] = LLAMA._replace(title="XLM-RoBERTa", gguf="xlm-roberta")
DEBERTA_V2: Final[Family] = LLAMA._replace(title="DeBERTa-v2", gguf="deberta-v2")
BGE_M3: Final[Family] = LLAMA._replace(title="BGE-M3", gguf="bge-m3")
MPNET: Final[Family] = LLAMA._replace(title="MPNet", gguf="mpnet")
DISTILBERT: Final[Family] = LLAMA._replace(title="DistilBERT", gguf="distilbert")
ALBERT: Final[Family] = LLAMA._replace(title="ALBERT", gguf="albert")
ELECTRA: Final[Family] = LLAMA._replace(title="ELECTRA", gguf="electra")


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


def normalize_encoder_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a bidirectional encoder HF `config.json` into canonical fields."""
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw_type = config.get("model_type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        refuse(f"encoder config requires string model_type, got {raw_type!r}")
    model_type = raw_type.strip().lower().replace("-", "_")
    if model_type == "deberta_v3":
        model_type = "deberta_v2"
    if model_type not in ENCODER_FAMILY_SPECS:
        refuse(f"unknown encoder model_type {raw_type.strip()!r}; expected one of {sorted(ENCODER_FAMILY_SPECS)}")
    spec = ENCODER_FAMILY_SPECS[model_type]

    vocab_size = _require_pos_int(_lookup_first(config, ("vocab_size",)), "vocab_size", model_type)
    hidden_size = _require_pos_int(
        _lookup_first(config, ("hidden_size", "dim", "d_model", "n_embd")),
        "hidden_size",
        model_type,
    )
    num_layers = _require_pos_int(
        _lookup_first(config, ("num_hidden_layers", "n_layers", "n_layer")),
        "num_hidden_layers",
        model_type,
    )
    num_heads = _require_pos_int(
        _lookup_first(config, ("num_attention_heads", "n_heads", "n_head")),
        "num_attention_heads",
        model_type,
    )
    if hidden_size % num_heads != 0:
        refuse(
            f"{model_type} hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_heads})"
        )
    head_dim = hidden_size // num_heads
    if spec.pos_encoding == "rope" and head_dim % 2 != 0:
        refuse(f"{model_type} head_dim ({head_dim}) must be even for RoPE")

    inter_raw = _lookup_first(config, ("intermediate_size", "hidden_dim", "n_inner"))
    intermediate_size = (
        4 * hidden_size
        if inter_raw is None
        else _require_pos_int(inter_raw, "intermediate_size", model_type)
    )

    max_pos_raw = _lookup_first(
        config,
        ("max_position_embeddings", "n_positions", "max_seq_len", "max_seq_length"),
        512,
    )
    max_position_embeddings = _require_pos_int(max_pos_raw, "max_position_embeddings", model_type)

    eps_raw = _lookup_first(
        config,
        ("layer_norm_eps", "norm_eps", "rms_norm_eps", "layer_norm_epsilon"),
        spec.default_norm_eps,
    )
    if not finite(eps_raw) or float(eps_raw) <= 0.0:
        refuse(f"{model_type} layer_norm_eps must be a positive finite number, got {eps_raw!r}")
    layer_norm_eps = float(eps_raw)

    rope_theta: float | None = spec.default_rope_theta
    if spec.pos_encoding == "rope":
        theta_raw = _lookup_first(
            config,
            ("rope_theta", "global_rope_theta", "rotary_emb_base"),
            spec.default_rope_theta or DEFAULT_ROPE_THETA,
        )
        if not finite(theta_raw) or float(theta_raw) <= 0.0:
            refuse(f"{model_type} rope_theta must be a positive finite number, got {theta_raw!r}")
        rope_theta = float(theta_raw)

    pooling_raw = _lookup_first(config, ("pooling", "pooling_mode"), spec.default_pooling)
    if not isinstance(pooling_raw, str) or pooling_raw not in SUPPORTED_POOLING_TYPES:
        refuse(
            f"{model_type} unsupported pooling {pooling_raw!r}; expected one of {SUPPORTED_POOLING_TYPES}"
        )

    padding_idx_raw = _lookup_first(config, ("pad_token_id", "padding_idx"), spec.default_padding_idx)
    padding_idx = _require_non_neg_int(padding_idx_raw, "padding_idx", model_type)

    type_vocab_raw = _lookup_first(config, ("type_vocab_size",), spec.default_type_vocab_size)
    type_vocab_size = _require_non_neg_int(type_vocab_raw, "type_vocab_size", model_type)

    local_window: int | None = spec.local_attention_window
    global_every_n: int | None = spec.global_attn_every_n_layers
    if model_type == "modernbert":
        lw_raw = _lookup_first(config, ("local_attention", "local_attention_window"), spec.local_attention_window)
        if lw_raw is not None:
            local_window = _require_pos_int(lw_raw, "local_attention_window", model_type)
        ge_raw = _lookup_first(config, ("global_attn_every_n_layers",), spec.global_attn_every_n_layers)
        if ge_raw is not None:
            global_every_n = _require_pos_int(ge_raw, "global_attn_every_n_layers", model_type)

    embedding_size_raw = _lookup_first(config, ("embedding_size",), hidden_size)
    embedding_size = _require_pos_int(embedding_size_raw, "embedding_size", model_type)

    metadata: dict[str, Any] = {
        "qkv_layout": "fused" if spec.has_fused_qkv else "separate",
        "has_fused_qkv": spec.has_fused_qkv,
        "has_pooler": spec.has_pooler,
        "pooling": pooling_raw,
        "pooling_type_id": _pooling_id(pooling_raw),
        "has_relative_position_bias": spec.has_relative_position_bias,
        "relative_position_kind": spec.gguf_metadata_keys.get("relative_position_kind"),
        "uses_weight_sharing": spec.uses_weight_sharing,
        "gguf_metadata_keys": dict(spec.gguf_metadata_keys),
    }

    return {
        "model_type": model_type,
        "title": spec.title,
        "hf_architecture": spec.hf_architecture,
        "gguf_arch": spec.gguf_arch,
        "encoder_arch": spec.encoder_arch,
        "pos_encoding": spec.pos_encoding,
        "activation": spec.activation,
        "norm_kind": spec.norm_kind,
        "pre_norm": spec.pre_norm,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "embedding_size": embedding_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "max_position_embeddings": max_position_embeddings,
        "layer_norm_eps": layer_norm_eps,
        "rope_theta": rope_theta,
        "local_attention_window": local_window,
        "global_attn_every_n_layers": global_every_n,
        "pooling": pooling_raw,
        "padding_idx": padding_idx,
        "type_vocab_size": type_vocab_size,
        "has_token_type_embeddings": spec.has_token_type_embeddings,
        "has_bias": spec.has_bias,
        "has_fused_qkv": spec.has_fused_qkv,
        "has_relative_position_bias": spec.has_relative_position_bias,
        "has_pooler": spec.has_pooler,
        "uses_weight_sharing": spec.uses_weight_sharing,
        "metadata": metadata,
        "hf_tensors": dict(spec.hf_tensors),
        "gguf_tensors": dict(spec.gguf_tensors),
    }


def encoder_tensor_map(model_type: str, layer_idx: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(hf_tensors, gguf_tensors)` formatted for layer `layer_idx`."""
    canonical = model_type.strip().lower().replace("-", "_") if isinstance(model_type, str) else model_type
    if canonical == "deberta_v3":
        canonical = "deberta_v2"
    if canonical not in ENCODER_FAMILY_SPECS:
        refuse(f"unknown encoder model_type {model_type!r}; expected one of {sorted(ENCODER_FAMILY_SPECS)}")
    model_type = canonical
    if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    spec = ENCODER_FAMILY_SPECS[model_type]
    # Weight-shared architectures (ALBERT) reuse layer 0 in HF safetensors while GGUF stores blk.{i}.
    hf = {role: tmpl.format(i=0 if spec.uses_weight_sharing else layer_idx) for role, tmpl in spec.hf_tensors.items()}
    gguf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.gguf_tensors.items()}
    return hf, gguf


def encoder_gguf_metadata(model_type: str, *, pooling: str | None = None) -> dict[str, Any]:
    """Return GGUF conversion metadata hints (QKV layout, pooling, relative position bias)."""
    canonical = model_type.strip().lower().replace("-", "_") if isinstance(model_type, str) else model_type
    if canonical == "deberta_v3":
        canonical = "deberta_v2"
    if canonical not in ENCODER_FAMILY_SPECS:
        refuse(f"unknown encoder model_type {model_type!r}; expected one of {sorted(ENCODER_FAMILY_SPECS)}")
    model_type = canonical
    spec = ENCODER_FAMILY_SPECS[model_type]
    chosen_pooling = spec.default_pooling if pooling is None else pooling
    if chosen_pooling not in SUPPORTED_POOLING_TYPES:
        refuse(
            f"{model_type} unsupported pooling {chosen_pooling!r}; expected one of {SUPPORTED_POOLING_TYPES}"
        )
    return {
        "general.architecture": spec.gguf_arch,
        f"{spec.gguf_arch}.pooling_type": _pooling_id(chosen_pooling),
        "qkv_layout": "fused" if spec.has_fused_qkv else "separate",
        "has_fused_qkv": spec.has_fused_qkv,
        "has_pooler": spec.has_pooler,
        "has_relative_position_bias": spec.has_relative_position_bias,
        "relative_position_kind": spec.gguf_metadata_keys.get("relative_position_kind"),
        "uses_weight_sharing": spec.uses_weight_sharing,
        "pos_encoding": spec.pos_encoding,
    }


__all__ = [
    "ALBERT",
    "BERT",
    "BGE_M3",
    "DEBERTA_V2",
    "DEFAULT_DEBERTA_NORM_EPS",
    "DEFAULT_ENCODER_NORM_EPS",
    "DEFAULT_MODERNBERT_ROPE_THETA",
    "DEFAULT_NOMIC_ROPE_THETA",
    "DEFAULT_ROBERTA_NORM_EPS",
    "DEFAULT_ROPE_THETA",
    "DISTILBERT",
    "ELECTRA",
    "ENCODER_FAMILY_SPECS",
    "MODERNBERT",
    "MPNET",
    "NOMIC_BERT",
    "ROBERTA",
    "SUPPORTED_POOLING_TYPES",
    "SUPPORTED_POS_ENCODINGS",
    "XLM_ROBERTA",
    "EncoderFamilySpec",
    "encoder_gguf_metadata",
    "encoder_tensor_map",
    "normalize_encoder_config",
]
