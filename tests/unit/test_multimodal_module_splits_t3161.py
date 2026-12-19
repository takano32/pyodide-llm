"""T3161.1.2: Verify line-count ceilings, re-exports, and acyclic imports for multimodal splits."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = ROOT / "src" / "python" / "engine"

LINE_CEILING = 750

SPLIT_MODULES: dict[str, tuple[str, ...]] = {
    "audio_projectors.py": (
        "audio_projectors.py",
        "audio_projectors_core.py",
        "audio_projectors_codecs.py",
    ),
    "mmproj_vision.py": (
        "mmproj_vision.py",
        "mmproj_vision_base.py",
        "mmproj_vision_families.py",
    ),
}

EXPECTED_EXPORTS: dict[str, tuple[str, ...]] = {
    "engine.audio_projectors": (
        "AUDIO_CODECS",
        "AUDIO_PROJECTOR_REGISTRY",
        "SUPPORTED_SAMPLE_RATES",
        "AudioCodecSpec",
        "AudioFrontendParams",
        "AudioProjectorConfig",
        "AudioProjectorSpec",
        "BaseAudioProjector",
        "ConformerAudioProjector",
        "DiscreteAudioCodecProjector",
        "LfmAudioProjector",
        "OmniAudioDecodeResult",
        "OmniAudioDecoderHook",
        "Phi4AudioProjector",
        "Qwen25OmniAudioProjector",
        "UltravoxAudioProjector",
        "WhisperStyleAudioProjector",
        "align_multiscale_tokens",
        "concat_audio_text_embeddings",
        "create_audio_codec_projector",
        "create_audio_projector",
        "decode_omni_audio_tokens",
        "decode_rvq_tokens",
        "expected_projected_frames",
        "extract_audio_tokens",
        "init_projector_weights",
        "init_synthetic_codebooks",
        "list_audio_codecs",
        "list_audio_projectors",
        "preprocess_audio_features",
        "register_audio_projector",
        "resolve_audio_codec_spec",
        "resolve_audio_projector_spec",
        "upsample_snac_tokens",
        "write_wav_pcm16",
    ),
    "engine.mmproj_vision": (
        "GGUF_BF16",
        "GGUF_F16",
        "GGUF_F32",
        "GGUF_IQ4_NL",
        "GGUF_IQ4_XS",
        "GGUF_Q2_K",
        "GGUF_Q3_K",
        "GGUF_Q4_0",
        "GGUF_Q4_1",
        "GGUF_Q4_K",
        "GGUF_Q5_0",
        "GGUF_Q5_1",
        "GGUF_Q5_K",
        "GGUF_Q6_K",
        "GGUF_Q8_0",
        "PROJECTOR_REGISTRY",
        "SUPPORTED_GGUF_TYPES",
        "SUPPORTED_PROJECTORS",
        "BaseVisionEncoder",
        "GemmaVision",
        "InternVLVision",
        "LFMVision",
        "Llama4Vision",
        "MLPVision",
        "Phi4Vision",
        "PixtralVision",
        "Qwen3VLVision",
        "ResamplerVision",
        "_avg_pool_2d",
        "_bilinear_resize",
        "_cached_mmproj",
        "_dequantize_q8_0",
        "_gelu",
        "_layer_norm",
        "_pixel_unshuffle",
        "_quick_gelu",
        "_read_tensor",
        "_rms_norm",
        "_rotate_half",
        "_silu",
        "_softmax",
        "cached_mmproj",
        "clear_vision_cache",
        "dequantize_q8_0",
        "encode_multi_image_batch",
        "format_multi_image_batch",
        "load_mmproj",
    ),
}


def _collect_local_imports(path: Path, known_modules: set[str]) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module.startswith("engine."):
                short = node.module.split(".", 1)[1].split(".", 1)[0]
                if short in known_modules:
                    deps.add(short)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("engine."):
                    short = alias.name.split(".", 1)[1].split(".", 1)[0]
                    if short in known_modules:
                        deps.add(short)
    return deps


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


def test_supported_projectors_match_registry() -> None:
    mmproj_vision = importlib.import_module("engine.mmproj_vision")
    mmproj_vision_base = importlib.import_module("engine.mmproj_vision_base")
    registry_keys = frozenset(mmproj_vision.PROJECTOR_REGISTRY.keys())
    if mmproj_vision.SUPPORTED_PROJECTORS != registry_keys:
        raise AssertionError("mmproj_vision.SUPPORTED_PROJECTORS out of sync with PROJECTOR_REGISTRY")
    if mmproj_vision_base.SUPPORTED_PROJECTORS != registry_keys:
        raise AssertionError("mmproj_vision_base.SUPPORTED_PROJECTORS out of sync with PROJECTOR_REGISTRY")


def test_no_suppressions_or_runtime_asserts() -> None:
    forbidden = ("# noqa", "# type: ignore", "# pyright: ignore")
    for group in SPLIT_MODULES.values():
        for filename in group:
            path = ENGINE_DIR / filename
            text = path.read_text(encoding="utf-8")
            for marker in forbidden:
                if marker in text:
                    raise AssertionError(f"Forbidden suppression {marker!r} found in {filename}")
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    raise AssertionError(f"Runtime assert found in {filename}:{node.lineno}")


def _check_acyclic(
    node: str,
    graph: dict[str, set[str]],
    visiting: set[str],
    visited: set[str],
) -> None:
    if node in visiting:
        raise AssertionError(f"Circular import detected involving engine.{node}")
    if node in visited:
        return
    visiting.add(node)
    for dep in sorted(graph.get(node, ())):
        _check_acyclic(dep, graph, visiting, visited)
    visiting.remove(node)
    visited.add(node)


def test_zero_circular_imports_in_split_groups() -> None:
    for group in SPLIT_MODULES.values():
        known = {Path(f).stem for f in group}
        graph: dict[str, set[str]] = {
            Path(f).stem: _collect_local_imports(ENGINE_DIR / f, known) for f in group
        }
        visiting: set[str] = set()
        visited: set[str] = set()
        for mod_stem in sorted(known):
            _check_acyclic(mod_stem, graph, visiting, visited)
