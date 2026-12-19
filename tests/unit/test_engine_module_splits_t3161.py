"""T3161.1.1: Verify line-count ceilings and re-export preservation for split engine modules."""

from __future__ import annotations

import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = ROOT / "src" / "python" / "engine"

LINE_CEILING = 750

SPLIT_MODULES: dict[str, tuple[str, ...]] = {
    "grammar.py": (
        "grammar.py",
        "grammar_ir.py",
        "grammar_json.py",
        "grammar_formats.py",
    ),
    "modelforward.py": (
        "modelforward.py",
        "modelforward_stateful.py",
    ),
    "worker_rpc.py": (
        "worker_rpc.py",
        "worker_rpc_validation.py",
        "worker_rpc_handlers.py",
    ),
    "rag_hybrid.py": (
        "rag_hybrid.py",
        "rag_hybrid_text.py",
        "rag_hybrid_post.py",
    ),
}

EXPECTED_EXPORTS: dict[str, tuple[str, ...]] = {
    "engine.grammar": (
        "DelimitedTableGrammar",
        "GrammarState",
        "JsonSchemaGrammar",
        "JsonlGrammar",
        "JsonlState",
        "SchemaError",
        "VocabIndex",
        "YamlKeyValueGrammar",
        "_CompiledLiterals",
        "allowed_token_mask",
        "create_structured_grammar",
        "schema_from_questions",
        "validate_json_value",
        "validate_schema",
    ),
    "engine.modelforward": (
        "LlamaForwardMixin",
        "_LlamaForwardMixin",
        "_apply_norm",
    ),
    "engine.worker_rpc": (
        "ALLOWED_AUDIO_CODEC_ACTIONS",
        "ALLOWED_COMMANDS",
        "ALLOWED_POOLING_MODES",
        "ALLOWED_RERANK_MODES",
        "MAX_EMBED_BATCH",
        "MAX_ERROR_TEXT_LEN",
        "MAX_MESSAGE_KEYS",
        "MAX_MODEL_ID_LEN",
        "MAX_RERANK_CANDIDATES",
        "MAX_THREADS",
        "RpcHandler",
        "RpcResponse",
        "WorkerRpcController",
    ),
    "engine.rag_hybrid": (
        "BM25Index",
        "CrossEncoderReranker",
        "HybridRagRetriever",
        "RagSearchMode",
        "deduplicate_near_duplicate_hits",
        "default_encoder_tokenize",
        "default_pair_tokenize",
        "evaluate_mmr_diversity",
        "evaluate_rrf_weights",
        "expand_followup_query",
        "extract_code_symbols",
        "extract_proper_terms",
        "extract_query_symbol_candidates",
        "make_encoder_embed_fn",
        "make_neural_reranker",
        "normalize_rag_text",
        "pad_token_id_batch",
        "reciprocal_rank_fusion",
        "select_mmr_hits",
        "split_identifier_parts",
        "tokenize_hybrid",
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


def test_modelforward_inherits_stateful_helpers() -> None:
    from engine.modelforward import LlamaForwardMixin
    from engine.modelforward_stateful import StatefulForwardMixin

    if not issubclass(LlamaForwardMixin, StatefulForwardMixin):
        raise AssertionError("LlamaForwardMixin must inherit from StatefulForwardMixin")
    for method in (
        "linear_attention",
        "lightning_attention",
        "mamba2_layer",
        "mla_attention",
        "llama4_layer",
        "rwkv7_layer",
        "reset_stateful_runtime",
        "stateful_runtime_bytes",
        "check_pos0_invariants",
    ):
        if not hasattr(LlamaForwardMixin, method):
            raise AssertionError(f"LlamaForwardMixin missing inherited method: {method}")


def test_worker_rpc_inherits_media_handlers() -> None:
    from engine.worker_rpc import WorkerRpcController
    from engine.worker_rpc_handlers import WorkerRpcMediaMixin

    if not issubclass(WorkerRpcController, WorkerRpcMediaMixin):
        raise AssertionError("WorkerRpcController must inherit from WorkerRpcMediaMixin")
    for method in ("_handle_audio_codec", "_handle_embed", "_handle_rerank"):
        if not hasattr(WorkerRpcController, method):
            raise AssertionError(f"WorkerRpcController missing handler method: {method}")


def test_no_suppressions_in_extracted_submodules() -> None:
    forbidden = ("# noqa", "# type: ignore", "# pyright: ignore")
    for entry, group in SPLIT_MODULES.items():
        for filename in group:
            if filename == entry:
                continue
            text = (ENGINE_DIR / filename).read_text(encoding="utf-8")
            for marker in forbidden:
                if marker in text:
                    raise AssertionError(f"Forbidden suppression {marker!r} found in {filename}")
