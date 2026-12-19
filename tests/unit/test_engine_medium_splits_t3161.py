"""T3161.1.3: Verify line-count ceilings, re-export preservation, and archive placement for medium engine splits."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = ROOT / "src" / "python" / "engine"
SCRIPTS_DIR = ROOT / "scripts"

LINE_CEILING = 650

SPLIT_MODULES: dict[str, tuple[str, ...]] = {
    "gpu_extended_shaders.py": (
        "gpu_extended_shaders.py",
        "gpu_extended_shaders_defs.py",
        "gpu_extended_shaders_refs.py",
    ),
    "asr.py": (
        "asr.py",
        "asr_postprocess.py",
    ),
    "seq2seq.py": (
        "seq2seq.py",
        "seq2seq_core.py",
        "seq2seq_t5.py",
        "seq2seq_bart.py",
    ),
    "tokenizer.py": (
        "tokenizer.py",
        "tokenizer_algorithms.py",
    ),
}

EXPECTED_EXPORTS: dict[str, tuple[str, ...]] = {
    "engine.gpu_extended_shaders": (
        "EXTENDED_SHADERS_BY_NAME",
        "EXTENDED_SHADER_CATALOG",
        "ExtendedShaderSpec",
        "extended_shader_registry_json",
        "pack_bitnet_ternary_2bit",
        "ref_bidirectional_attn_mask",
        "ref_bitnet_ternary_dequant_dot",
        "ref_depthwise_causal_conv1d",
        "ref_mla_compressed_kv_proj",
        "ref_moe_sigmoid_group_topk",
        "ref_vit_patch_embed_proj",
        "ref_wkv7_step",
        "validate_wgsl_structure",
    ),
    "engine.asr": (
        "AsrConfig",
        "AsrModel",
        "AsrSegment",
        "AsrTranscript",
        "DEFAULT_CHUNK_OVERLAP_SECONDS",
        "DEFAULT_COMPRESSION_RATIO_THRESHOLD",
        "DEFAULT_NOISE_CV_THRESHOLD",
        "DEFAULT_NOISE_FLATNESS_THRESHOLD",
        "DEFAULT_SILENCE_RMS_THRESHOLD",
        "MAX_CHUNK_SECONDS",
        "chunk_audio_samples",
        "concat_audio_with_text_embeddings",
        "decode_timestamp_segments",
        "deduplicate_overlap_segments",
        "detect_token_repetition_loop",
        "format_srt",
        "format_vtt",
        "handoff_to_structured_translation",
        "is_silent_or_noise",
        "postprocess_asr_segments",
        "postprocess_asr_text",
        "restore_asr_punctuation",
        "strip_asr_fillers",
        "suppress_hallucinated_text",
        "text_compression_ratio",
        "validate_subtitles",
    ),
    "engine.seq2seq": (
        "BartAttentionWeights",
        "BartDecoderLayerWeights",
        "BartEncoderLayerWeights",
        "BartModel",
        "CrossAttentionKVCache",
        "EPS_LN",
        "EPS_RMS",
        "F",
        "LinearWeights",
        "NormWeights",
        "SUPPORTED_ARCHITECTURES",
        "SelfAttentionKVCache",
        "Seq2SeqConfig",
        "T5AttentionWeights",
        "T5Config",
        "T5DecoderLayerWeights",
        "T5EncoderLayerWeights",
        "T5FFNWeights",
        "T5Model",
        "gelu",
        "layer_norm",
        "normalize_architecture",
        "relu",
        "resolve_forced_bos_token_id",
        "rms_norm",
        "silu",
        "sinusoidal_position_embeddings",
        "softmax",
        "t5_relative_position_bias",
        "t5_relative_position_bucket",
    ),
    "engine.tokenizer": (
        "Kind",
        "SUPPORTED_PRETOKENIZERS",
        "TOKENIZER_KINDS",
        "Tokenizer",
        "UNMATCHABLE_WRITE_SCORE",
        "normalize_piece_spaces",
        "sanitize_decoded_text",
        "sanitize_for_log",
    ),
}


def test_split_modules_under_line_ceiling() -> None:
    for entry, group in SPLIT_MODULES.items():
        for filename in group:
            path = ENGINE_DIR / filename
            if not path.is_file():
                raise AssertionError(f"Missing split module for {entry}: {path}")
            line_count = len(path.read_text(encoding="utf-8").splitlines())
            if line_count >= LINE_CEILING:
                raise AssertionError(f"{filename} has {line_count} lines (ceiling < {LINE_CEILING})")


def test_reexports_preserved() -> None:
    for mod_name, symbols in EXPECTED_EXPORTS.items():
        mod = importlib.import_module(mod_name)
        for sym in symbols:
            if not hasattr(mod, sym):
                raise AssertionError(f"{mod_name} missing re-export: {sym}")


def test_no_suppressions_in_split_modules() -> None:
    forbidden = ("# noqa", "# type: ignore", "# pyright: ignore")
    for group in SPLIT_MODULES.values():
        for filename in group:
            text = (ENGINE_DIR / filename).read_text(encoding="utf-8")
            for marker in forbidden:
                if marker in text:
                    raise AssertionError(f"Forbidden suppression {marker!r} found in {filename}")


def test_gpu_extended_shaders_archive_placement() -> None:
    """Verify 5-way feature bucket classification places all gpu_extended_shaders modules in gpu.zip."""
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    python_archive = importlib.import_module("python_archive")

    for filename in SPLIT_MODULES["gpu_extended_shaders.py"]:
        rel = f"engine/{filename}"
        bucket = python_archive.classify_feature_bucket(rel)
        if bucket != "gpu":
            raise AssertionError(f"Expected {rel} in 'gpu' bucket (gpu.zip), got {bucket!r}")
