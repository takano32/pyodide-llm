"""T3137.1.3: Layout-resolution audit across all FAMILIES + dedicated tests for yuan2, telechat, map_neo."""

from __future__ import annotations

import numpy as np
import pytest
from convert.config import check_config, normalize
from convert.families import (
    FAMILIES,
    GGUF,
    GGUF_ARCH_ALIASES,
    KNOWN_ARCHITECTURES,
    MODEL_TYPE_ALIASES,
    family_of,
    of_layout,
    resolve_gguf_arch,
)
from convert.families.family import Family
from convert.families.regional import (
    MAP_NEO,
    REGIONAL_FAMILY_SPECS,
    TELECHAT,
    YUAN2,
    normalize_regional_config,
    regional_tensor_map,
    split_telechat_kv,
)
from convert.gguf_mapping import gguf_model
from engine.layouts import LAYOUTS, Layout, layout_of

# Every family whose `family.arch != model_type` must be explicitly documented here with its target
# engine layout and rationale. Adding a new family that silently aliases an engine layout without
# either giving it a dedicated LAYOUTS entry or documenting the alias here will fail the audit.
EXPLICIT_LAYOUT_ALIASES: dict[str, tuple[str, str]] = {
    # Llama-layout decoder variants (shared RMSNorm + SwiGLU + RoPE tensor rows)
    "mistral": ("llama", "Mistral decoder normalizes directly to llama layout"),
    "granite": ("llama", "Granite dense decoder uses llama layout with custom attention scale"),
    "smollm3": ("llama", "SmolLM3 uses llama layout with NoPE unturned layer mask"),
    "qwen": ("llama", "Qwen v1 uses llama layout with fused QKV bias"),
    "qwen2": ("llama", "Qwen2 uses llama layout with QKV attention biases"),
    "qwen3": ("llama", "Qwen3 uses llama layout with QK RMSNorm"),
    "qwen3_moe": ("llama", "Qwen3 MoE uses llama layout with MoE form"),
    "ergo": ("llama", "Ergo uses llama layout with MoE + unturned/local options"),
    "mixtral": ("llama", "Mixtral MoE uses llama layout with MoE form"),
    # Renamed / composite wrappers of dedicated engine layouts
    "qwen3_5_text": ("qwen35", "Canonical text config for qwen35 layout"),
    "qwen3_5": ("qwen35", "Multimodal wrapper unwrapping to qwen3_5_text (qwen35 layout)"),
    "qwen3_5_moe_text": ("qwen35", "MoE text config sharing qwen35 linear-attention layout"),
    "qwen3_5_moe": ("qwen35", "Multimodal MoE wrapper unwrapping to qwen3_5_moe_text (qwen35 layout)"),
    "qwen4exp_text": ("qwen35", "Qwen4 experimental text config sharing qwen35 layout"),
    "qwen4exp": ("qwen35", "Qwen4 experimental multimodal wrapper (qwen35 layout)"),
    "qwen4_moe_text": ("qwen35", "Qwen4 MoE text config sharing qwen35 layout"),
    "qwen4_moe": ("qwen35", "Qwen4 MoE multimodal wrapper (qwen35 layout)"),
    "gemma3_text": ("gemma3", "Text-only config for gemma3 layout"),
    "gemma3n": ("gemma3", "Gemma 3n multimodal wrapper using gemma3 text layout"),
    "gemma4_text": ("gemma4", "Text-only config for gemma4 layout"),
    "gemma4_unified_text": ("gemma4", "Unified text config for gemma4 layout"),
    "gemma4_unified": ("gemma4", "Unified multimodal wrapper for gemma4 layout"),
    "muse_glimmer_text": ("muse_glimmer", "Text-only config for muse_glimmer layout"),
    "spark2_5": ("spark", "Spark-X2.5 uses dedicated spark layout"),
    "gpt_neox": ("neox", "GPT-NeoX uses dedicated neox layout"),
    "chatglm": ("glm4", "Legacy ChatGLM wrapper normalizes to glm4 layout"),
    "paligemma": ("gemma", "PaliGemma VLM wrapper uses gemma text decoder layout"),
    # Multimodal / VLM wrappers (unwrap text_config/llm_config to underlying decoder)
    "qwen2_vl": ("llama", "VLM wrapper unwrapping text decoder to llama-compatible layout"),
    "qwen2_5_vl": ("llama", "VLM wrapper unwrapping text decoder to llama-compatible layout"),
    "qwen3_vl": ("llama", "VLM wrapper unwrapping text decoder to llama-compatible layout"),
    "mllama": ("llama", "Llama 3.2 Vision wrapper unwrapping to llama layout"),
    "pixtral": ("llama", "Pixtral VLM wrapper unwrapping to llama layout"),
    "mistral3": ("llama", "Mistral 3 VLM wrapper unwrapping to llama layout"),
    "llava": ("llama", "LLaVA VLM wrapper unwrapping to llama layout"),
    "llava_next": ("llama", "LLaVA-NeXT VLM wrapper unwrapping to llama layout"),
    "internvl": ("llama", "InternVL VLM wrapper unwrapping to llama-compatible decoder"),
    "smolvlm": ("llama", "SmolVLM wrapper unwrapping to llama layout"),
    "idefics3": ("llama", "Idefics3 VLM wrapper unwrapping to llama layout"),
    "aya_vision": ("llama", "Aya Vision VLM wrapper unwrapping to text decoder"),
    "molmo": ("llama", "Molmo VLM wrapper unwrapping to llama layout"),
    "florence2": ("llama", "Florence-2 VLM wrapper"),
    "janus": ("llama", "Janus unified VLM wrapper"),
    "chameleon": ("llama", "Chameleon multimodal wrapper"),
    "emu3": ("llama", "Emu3 multimodal wrapper"),
    # Vision encoders (dedicated vision runtime, llama placeholder arch in converter table)
    "siglip": ("llama", "Vision encoder uses dedicated vision runtime"),
    "siglip2": ("llama", "Vision encoder uses dedicated vision runtime"),
    "dinov2": ("llama", "Vision encoder uses dedicated vision runtime"),
    # Encoder-only / BERT-family (dedicated encoder runtime)
    "bert": ("llama", "Encoder-only family uses dedicated encoder runtime"),
    "nomic_bert": ("llama", "Encoder-only family uses dedicated encoder runtime"),
    "modernbert": ("llama", "Encoder-only family uses dedicated encoder runtime"),
    "roberta": ("llama", "Encoder-only family uses dedicated encoder runtime"),
    "xlm_roberta": ("llama", "Encoder-only family uses dedicated encoder runtime"),
    "deberta_v2": ("llama", "Encoder-only family uses dedicated encoder runtime"),
    "bge_m3": ("llama", "Encoder-only family uses dedicated encoder runtime"),
    "mpnet": ("llama", "Encoder-only family uses dedicated encoder runtime"),
    "distilbert": ("llama", "Encoder-only family uses dedicated encoder runtime"),
    "albert": ("llama", "Encoder-only family uses dedicated encoder runtime"),
    "electra": ("llama", "Encoder-only family uses dedicated encoder runtime"),
    # Encoder-decoder / Seq2Seq (dedicated seq2seq runtime)
    "t5": ("llama", "Seq2Seq family uses dedicated encoder-decoder runtime"),
    "mt5": ("llama", "Seq2Seq family uses dedicated encoder-decoder runtime"),
    "umt5": ("llama", "Seq2Seq family uses dedicated encoder-decoder runtime"),
    "byt5": ("llama", "Seq2Seq family uses dedicated encoder-decoder runtime"),
    "t5gemma": ("llama", "Seq2Seq family uses dedicated encoder-decoder runtime"),
    "bart": ("llama", "Seq2Seq family uses dedicated encoder-decoder runtime"),
    "mbart": ("llama", "Seq2Seq family uses dedicated encoder-decoder runtime"),
    "nllb": ("llama", "Seq2Seq family uses dedicated encoder-decoder runtime"),
    "m2m_100": ("llama", "Seq2Seq family uses dedicated encoder-decoder runtime"),
    "marian": ("llama", "Seq2Seq family uses dedicated encoder-decoder runtime"),
    # TTS / speech synthesis (dedicated audio/TTS runtime)
    "kokoro": ("llama", "TTS family uses dedicated speech synthesis runtime"),
    "orpheus": ("llama", "TTS family uses Llama-backbone audio token decoder"),
    "chatterbox": ("llama", "TTS family uses Llama-backbone speech decoder"),
    "bark": ("llama", "TTS family uses dedicated audio codec runtime"),
    "f5_tts": ("llama", "TTS family uses dedicated flow-matching runtime"),
    # Audio / ASR / Omni (dedicated audio/omni runtime)
    "whisper": ("llama", "ASR family uses dedicated audio encoder-decoder runtime"),
    "wav2vec2": ("llama", "Audio encoder uses dedicated speech encoder runtime"),
    "hubert": ("llama", "Audio encoder uses dedicated speech encoder runtime"),
    "parakeet": ("llama", "ASR family uses dedicated Conformer/TDT runtime"),
    "voxtral": ("llama", "Audio-LLM uses Llama-compatible decoder backbone"),
    "moshi": ("llama", "Full-duplex speech LLM uses Llama-compatible decoder"),
    "qwen2_5_omni": ("llama", "Omni thinker uses Qwen2/Llama-compatible decoder"),
    "qwen3_omni": ("llama", "Omni thinker uses Qwen3/Llama-compatible decoder"),
    # Regional dedicated conversion families (T3137.1.3) using Llama-compatible engine layout
    "yuan2": ("llama", "Yuan 2.0 uses llama layout with LFA conv metadata/hooks"),
    "telechat": ("llama", "TeleChat uses llama layout after splitting fused KV projections"),
    "map_neo": ("llama", "MAP-Neo uses llama layout with custom norm eps and optional biases"),
}


# ---------------------------------------------------------------------------
# T3137.1.3 Layout-resolution audit across all 155+ FAMILIES
# ---------------------------------------------------------------------------


def test_every_family_resolves_to_valid_layout_dedicated_or_documented_alias() -> None:
    assert len(FAMILIES) >= 155
    undocumented: list[tuple[str, str]] = []
    mismatched: list[tuple[str, str, str]] = []

    for model_type, family in FAMILIES.items():
        assert isinstance(family, Family)
        assert family.arch in LAYOUTS, f"{model_type!r} points to unknown layout {family.arch!r}"
        layout = layout_of(family.arch)
        assert isinstance(layout, Layout)
        assert isinstance(of_layout(family.arch), Family)

        if family.arch == model_type:
            assert model_type not in EXPLICIT_LAYOUT_ALIASES, (
                f"{model_type!r} has a dedicated layout and should not be listed in EXPLICIT_LAYOUT_ALIASES"
            )
        else:
            if model_type not in EXPLICIT_LAYOUT_ALIASES:
                undocumented.append((model_type, family.arch))
            else:
                expected_arch, rationale = EXPLICIT_LAYOUT_ALIASES[model_type]
                assert rationale.strip(), f"Empty rationale for alias {model_type!r}"
                if family.arch != expected_arch:
                    mismatched.append((model_type, family.arch, expected_arch))

    assert not undocumented, f"Undocumented layout aliases: {undocumented}"
    assert not mismatched, f"Mismatched layout aliases (model_type, actual, expected): {mismatched}"


def test_no_stale_entries_in_explicit_layout_aliases() -> None:
    stale = [k for k in EXPLICIT_LAYOUT_ALIASES if k not in FAMILIES]
    assert not stale, f"Stale entries in EXPLICIT_LAYOUT_ALIASES: {stale}"


def test_no_dangling_engine_layouts() -> None:
    referenced = {family.arch for family in FAMILIES.values()}
    dangling = sorted(set(LAYOUTS) - referenced)
    assert not dangling, f"Engine LAYOUTS not referenced by any family: {dangling}"


# ---------------------------------------------------------------------------
# T3137.1.3 Dedicated regional conversion families: yuan2, telechat, map_neo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", ("yuan2", "telechat", "map_neo"))
def test_regional_family_registered_in_all_tables(model_type: str) -> None:
    assert model_type in REGIONAL_FAMILY_SPECS
    spec = REGIONAL_FAMILY_SPECS[model_type]
    fam = FAMILIES[model_type]
    assert family_of({"model_type": model_type}) is fam
    assert fam.title == spec.title
    assert fam.gguf == spec.gguf_arch
    assert GGUF[spec.gguf_arch] == (model_type, fam)
    assert KNOWN_ARCHITECTURES[spec.hf_architecture] == model_type
    assert resolve_gguf_arch(spec.gguf_arch) == spec.gguf_arch


def test_regional_family_aliases_and_objects() -> None:
    assert FAMILIES["yuan2"] is YUAN2
    assert FAMILIES["telechat"] is TELECHAT
    assert FAMILIES["map_neo"] is MAP_NEO
    assert MODEL_TYPE_ALIASES["yuan"] == "yuan2"
    assert MODEL_TYPE_ALIASES["telechat2"] == "telechat"
    assert GGUF_ARCH_ALIASES["yuan"] == "yuan2"
    assert GGUF_ARCH_ALIASES["telechat2"] == "telechat"
    assert GGUF_ARCH_ALIASES["map-neo"] == "map_neo"
    assert KNOWN_ARCHITECTURES["TeleChat2ForCausalLM"] == "telechat"


@pytest.mark.parametrize("model_type", ("yuan2", "telechat", "map_neo"))
def test_regional_tensor_map_formats_layer_indices(model_type: str) -> None:
    hf, gguf = regional_tensor_map(model_type, 3)
    assert set(hf) == set(REGIONAL_FAMILY_SPECS[model_type].hf_tensors)
    assert set(gguf) == set(REGIONAL_FAMILY_SPECS[model_type].gguf_tensors)
    for val in (*hf.values(), *gguf.values()):
        assert "{i}" not in val
    assert any(".3." in val for val in hf.values())
    assert any(val.startswith("blk.3.") for val in gguf.values())


def test_regional_tensor_map_specific_tensors() -> None:
    hf_y, gguf_y = regional_tensor_map("yuan2", 1)
    assert hf_y["lfa_conv1"] == "model.layers.1.self_attn.lf_gate.conv1.weight"
    assert hf_y["lfa_conv2"] == "model.layers.1.self_attn.lf_gate.conv2.weight"
    assert gguf_y["lfa_conv1"] == "blk.1.attn_lfa_conv1.weight"

    hf_t, gguf_t = regional_tensor_map("telechat", 2)
    assert hf_t["q_proj"] == "transformer.h.2.self_attention.query.weight"
    assert hf_t["kv_proj"] == "transformer.h.2.self_attention.key_value.weight"
    assert hf_t["o_bias"] == "transformer.h.2.self_attention.dense.bias"
    assert hf_t["down_bias"] == "transformer.h.2.mlp.down_proj.bias"
    assert gguf_t["o_bias"] == "blk.2.attn_output.bias"

    hf_m, gguf_m = regional_tensor_map("map_neo", 0)
    assert hf_m["q_proj"] == "model.layers.0.self_attn.q_proj.weight"
    assert gguf_m["q_proj"] == "blk.0.attn_q.weight"


def test_split_telechat_kv_deinterleaves_heads() -> None:
    n_kv_heads, head_dim, hidden = 2, 4, 8
    raw = np.arange(n_kv_heads * 2 * head_dim * hidden, dtype=np.float32).reshape(
        n_kv_heads * 2 * head_dim, hidden
    )
    k, v = split_telechat_kv(raw, n_kv_heads=n_kv_heads, head_dim=head_dim)
    assert k.shape == (n_kv_heads * head_dim, hidden)
    assert v.shape == (n_kv_heads * head_dim, hidden)
    # Head 0 K is rows 0..3, Head 0 V is rows 4..7, Head 1 K is rows 8..11, Head 1 V is rows 12..15
    np.testing.assert_array_equal(k[:head_dim], raw[0:4])
    np.testing.assert_array_equal(v[:head_dim], raw[4:8])
    np.testing.assert_array_equal(k[head_dim:], raw[8:12])
    np.testing.assert_array_equal(v[head_dim:], raw[12:16])

    with pytest.raises(ValueError, match="Expected 2D fused KV weight"):
        split_telechat_kv(raw[:6], n_kv_heads=n_kv_heads, head_dim=head_dim)


def test_normalize_regional_configs_and_converter_pipeline() -> None:
    yuan = normalize_regional_config(
        {
            "model_type": "yuan2",
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "num_hidden_layers": 24,
            "num_attention_heads": 32,
            "vocab_size": 135040,
        }
    )
    assert yuan["use_lf_gate"] is True
    assert yuan["rms_norm_eps"] == pytest.approx(1e-6)
    norm_yuan = normalize(
        {
            "model_type": "yuan2",
            "hidden_size": 256,
            "intermediate_size": 768,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "vocab_size": 2048,
            "max_position_embeddings": 4096,
        }
    )
    check_config(norm_yuan)

    # TeleChat native keys (n_embed, n_layer, n_head, ffn_hidden_size, layer_norm_epsilon, seq_length)
    tele = normalize_regional_config(
        {
            "model_type": "telechat",
            "n_embed": 4096,
            "n_layer": 30,
            "n_head": 32,
            "ffn_hidden_size": 12288,
            "layer_norm_epsilon": 1e-5,
            "seq_length": 8192,
            "vocab_size": 160256,
        }
    )
    assert tele["hidden_size"] == 4096
    assert tele["num_hidden_layers"] == 30
    assert tele["num_attention_heads"] == 32
    assert tele["intermediate_size"] == 12288
    assert tele["max_position_embeddings"] == 8192
    assert tele["fused_kv"] is True

    norm_tele = normalize(
        {
            "model_type": "telechat",
            "n_embed": 256,
            "n_layer": 4,
            "n_head": 8,
            "ffn_hidden_size": 768,
            "seq_length": 4096,
            "vocab_size": 2048,
        }
    )
    assert norm_tele["hidden_size"] == 256
    assert norm_tele["num_hidden_layers"] == 4
    check_config(norm_tele)

    # MAP-Neo with optional attention/mlp biases
    neo = normalize_regional_config(
        {
            "model_type": "map_neo",
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "attention_bias": True,
        }
    )
    assert neo["rms_norm_eps"] == pytest.approx(1e-5)
    assert neo["attention_bias"] is True

    norm_neo = normalize(
        {
            "model_type": "map_neo",
            "hidden_size": 256,
            "intermediate_size": 768,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "vocab_size": 2048,
            "max_position_embeddings": 4096,
            "attention_bias": True,
        }
    )
    check_config(norm_neo)


@pytest.mark.parametrize("arch", ("yuan2", "telechat", "map_neo"))
def test_regional_gguf_synthetic_header_mapping(arch: str) -> None:
    dim, ffn, vocab, n_heads, n_kv, head_dim = 64, 128, 256, 4, 2, 16
    metadata = {
        "general.architecture": arch,
        f"{arch}.block_count": 2,
        f"{arch}.embedding_length": dim,
        f"{arch}.feed_forward_length": ffn,
        f"{arch}.attention.head_count": n_heads,
        f"{arch}.attention.head_count_kv": n_kv,
        f"{arch}.attention.key_length": head_dim,
        f"{arch}.context_length": 128,
        f"{arch}.rope.freq_base": 10000.0,
        f"{arch}.attention.layer_norm_rms_epsilon": 1e-5,
    }
    f32 = lambda shape: {"type": 0, "shape": shape, "offset": 0}
    tensors = {
        "token_embd.weight": f32([vocab, dim]),
        "output_norm.weight": f32([dim]),
        "blk.0.attn_norm.weight": f32([dim]),
        "blk.0.ffn_norm.weight": f32([dim]),
        "blk.0.attn_q.weight": f32([n_heads * head_dim, dim]),
        "blk.0.attn_k.weight": f32([n_kv * head_dim, dim]),
        "blk.0.attn_v.weight": f32([n_kv * head_dim, dim]),
        "blk.0.attn_output.weight": f32([dim, n_heads * head_dim]),
        "blk.0.ffn_gate.weight": f32([ffn, dim]),
        "blk.0.ffn_up.weight": f32([ffn, dim]),
        "blk.0.ffn_down.weight": f32([dim, ffn]),
    }
    header, config = gguf_model(metadata, tensors, 0)
    assert config["model_type"] == arch
    assert "model.embed_tokens.weight" in header
    assert header["model.layers.0.self_attn.q_proj.weight"]["turned"] == n_heads
    assert header["model.layers.0.self_attn.k_proj.weight"]["turned"] == n_kv
