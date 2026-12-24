"""The parts of the engine (T348). ``src/python/llm.py`` is the window: import from there.

Provides strict lazy submodule resolution and input validation for the ``engine`` package (T1601).
"""

from __future__ import annotations

import importlib
import keyword
from types import ModuleType
from typing import Final

MAX_SUBMODULE_NAME_LEN: Final[int] = 64

SUBMODULES: Final[frozenset[str]] = frozenset(
    {
        "arch_setup",
        "asr",
        "asr_postprocess",
        "audio",
        "audio_codecs",
        "audio_projectors",
        "audio_projectors_codecs",
        "audio_projectors_core",
        "benchmark_check",
        "benchmark_report",
        "benchmark_tables",
        "branches",
        "cache_health",
        "checkpoint",
        "classic_ops",
        "compare",
        "context_window",
        "cpu_ffn_plan",
        "decide",
        "dflash",
        "diagnostics",
        "document",
        "document_chunker",
        "dtypes",
        "embed_protocol",
        "embeddings",
        "encoder",
        "ergo_ops",
        "expert_index",
        "external",
        "ffi_bridge",
        "forward_plan",
        "gated_residual",
        "generation",
        "gpu_extended_shaders",
        "gpu_extended_shaders_defs",
        "gpu_extended_shaders_refs",
        "gpu_layouts",
        "gpu_load_plan",
        "gpu_placement",
        "gpu_plan",
        "gpu_shaders",
        "gpu_tape",
        "gpufit",
        "grammar",
        "grammar_formats",
        "grammar_ir",
        "grammar_json",
        "grammar_mask",
        "grammar_schema",
        "history",
        "image_gen",
        "image_tiling",
        "inkling2_loop",
        "joint_head",
        "kernels",
        "kv_cache",
        "kv_q4",
        "kv_q8",
        "kv_snapshot",
        "layers",
        "layout",
        "layout_core",
        "layout_defs",
        "layouts",
        "lightning_attn",
        "llama4",
        "mamba2",
        "marian",
        "mcp_client",
        "mcp_protocol",
        "mcp_server",
        "memory_opfs_plan",
        "mla",
        "mmproj",
        "mmproj_budget",
        "mmproj_vision",
        "mmproj_vision_base",
        "mmproj_vision_families",
        "model",
        "modelforward",
        "modelforward_stateful",
        "modelsetup",
        "moe",
        "moe_offload",
        "multitab",
        "ngram_ple",
        "ngram_speculative",
        "openai_compat",
        "ops",
        "packing",
        "pfml",
        "plan",
        "pointer_head",
        "presets",
        "pretokenize",
        "proxy",
        "rag",
        "rag_hybrid",
        "rag_hybrid_post",
        "rag_hybrid_text",
        "repetition",
        "reranker",
        "rwkv7",
        "sampler",
        "sampler_cpu",
        "sampler_processors",
        "schema_record",
        "sentence_stream",
        "seq2seq",
        "seq2seq_bart",
        "seq2seq_core",
        "seq2seq_t5",
        "sparse_attn",
        "speculative",
        "stateful_runtime",
        "storage_plan",
        "structured_doc",
        "structured_doc_glossary",
        "structured_doc_parsers",
        "structured_doc_tables",
        "structured_doc_types",
        "support_report",
        "tensors",
        "thermal",
        "tokenizer",
        "tokenizer_algorithms",
        "tool_calling",
        "tools",
        "tools_sandbox",
        "translating",
        "translation",
        "tts",
        "ui_opfs_plan",
        "ui_panels",
        "video",
        "worker_load_plan",
        "worker_rpc",
        "worker_rpc_handlers",
        "worker_rpc_validation",
        "worker_state",
    }
)

__all__: Final[tuple[str, ...]] = (
    "MAX_SUBMODULE_NAME_LEN",
    "SUBMODULES",
    "available_submodules",
    "load_submodule",
    "validate_submodule_name",
)


def validate_submodule_name(name: str) -> str:
    """Validate that ``name`` is a safe, well-formed public ``engine`` submodule identifier."""
    if not isinstance(name, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"engine submodule name must be str, got {type(name).__name__}")
    if not name or not name.strip():
        raise ValueError("engine submodule name must not be empty")
    if len(name) > MAX_SUBMODULE_NAME_LEN:
        raise ValueError(
            f"engine submodule name exceeds maximum length ({len(name)} > {MAX_SUBMODULE_NAME_LEN})"
        )
    if name != name.strip():
        raise ValueError(f"engine submodule name must not have leading or trailing whitespace: {name!r}")
    if "\x00" in name:
        raise ValueError("engine submodule name must not contain NUL bytes")
    if "/" in name or "\\" in name or "." in name:
        raise ValueError(f"engine submodule name must be a single module identifier, not a path: {name!r}")
    if name.startswith("_"):
        raise ValueError(f"engine submodule name must not be private or dunder: {name!r}")
    if not name.isascii() or not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError(f"engine submodule name is not a valid ASCII Python identifier: {name!r}")
    return name


def available_submodules() -> tuple[str, ...]:
    """Return the sorted tuple of registered ``engine`` submodule names."""
    return tuple(sorted(SUBMODULES))


def load_submodule(name: str) -> ModuleType:
    """Validate and lazily import a registered ``engine`` submodule by name."""
    validated = validate_submodule_name(name)
    if validated not in SUBMODULES:
        raise ModuleNotFoundError(
            f"unknown engine submodule {validated!r}",
            name=f"{__name__}.{validated}",
        )
    return importlib.import_module(f"{__name__}.{validated}")


def __getattr__(name: str) -> ModuleType:
    """Lazily resolve registered ``engine`` submodules on attribute access (PEP 562)."""
    if not isinstance(name, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"attribute name must be str, got {type(name).__name__}")
    if name in SUBMODULES:
        return load_submodule(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose both package-level helpers and registered submodules for introspection."""
    return sorted(set(globals()) | set(SUBMODULES))
