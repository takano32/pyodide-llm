"""T2828: Unit tests for source-code function/class symbolic index boosting in Hybrid RAG."""
from __future__ import annotations

from engine.rag import DocumentChunk
from engine.rag_hybrid import (
    BM25Index,
    CrossEncoderReranker,
    HybridRagRetriever,
    extract_code_symbols,
    extract_query_symbol_candidates,
    split_identifier_parts,
    tokenize_hybrid,
)


def _chunk(doc_id: str, filename: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        doc_id=doc_id,
        filename=filename,
        chunk_index=0,
        text=text,
        start_char=0,
        end_char=len(text),
    )


def test_extract_code_symbols_supports_python_ts_and_rust() -> None:
    py_code = """
class TokenStreamCache:
    def __init__(self) -> None:
        pass

async def hydrate_kv_cache(layer_id: int) -> None:
    return None
"""
    ts_code = """
export interface InferenceConfig { maxTokens: number; }
export type QuantMode = "int8" | "int6";
export class WebGpuRunner {}
export async function compileShaderPipeline(name: string) {}
export const resolveAdapterLimits = (adapter: unknown) => adapter;
"""
    rust_code = """
pub struct TensorBuffer { len: usize }
pub trait QuantizedKernel {}
impl QuantizedKernel for TensorBuffer {}
pub async fn dispatch_matmul_kernel(m: usize, n: usize) {}
"""
    py_syms = extract_code_symbols(py_code)
    assert {"tokenstreamcache", "hydrate_kv_cache"}.issubset(py_syms)

    ts_syms = extract_code_symbols(ts_code)
    assert {
        "inferenceconfig",
        "quantmode",
        "webgpurunner",
        "compileshaderpipeline",
        "resolveadapterlimits",
    }.issubset(ts_syms)

    rust_syms = extract_code_symbols(rust_code)
    assert {"tensorbuffer", "quantizedkernel", "dispatch_matmul_kernel"}.issubset(rust_syms)


def test_identifier_splitting_and_hybrid_tokenization_for_camel_and_snake_case() -> None:
    assert split_identifier_parts("parseUserProfile") == ["parse", "user", "profile"]
    assert split_identifier_parts("parse_user_profile") == ["parse", "user", "profile"]
    assert split_identifier_parts("HTTPSServerConfig") == ["https", "server", "config"]

    camel_toks = tokenize_hybrid("compileShaderPipeline")
    assert "compileshaderpipeline" in camel_toks
    assert "compile" in camel_toks
    assert "shader" in camel_toks
    assert "pipeline" in camel_toks

    snake_toks = tokenize_hybrid("hydrate_kv_cache")
    assert "hydrate_kv_cache" in snake_toks
    assert "hydrate" in snake_toks
    assert "kv" in snake_toks
    assert "cache" in snake_toks

    q_syms = extract_query_symbol_candidates("Where is compileShaderPipeline defined?")
    assert "compileshaderpipeline" in q_syms
    assert "where" not in q_syms


def test_bm25_symbol_boost_ranks_definition_above_call_sites_and_comments() -> None:
    # Call-site / doc chunk mentions the symbol repeatedly, whereas definition chunk declares it once.
    call_chunk = _chunk(
        "calls",
        "main.py",
        "# Note: hydrate_kv_cache must run before inference.\n"
        "hydrate_kv_cache(0)\nhydrate_kv_cache(1)\nhydrate_kv_cache(2)\n",
    )
    def_chunk = _chunk(
        "def",
        "kv_cache.py",
        "def hydrate_kv_cache(layer_idx: int) -> None:\n"
        "    allocate_pages(layer_idx)\n",
    )
    noise_chunk = _chunk(
        "noise",
        "readme.md",
        "Standard KV allocation notes for browser inference.",
    )

    bm25 = BM25Index()
    bm25.add_chunks([call_chunk, noise_chunk, def_chunk])

    boosted = bm25.search("hydrate_kv_cache", top_k=3, symbol_boost=1.8)
    assert boosted[0].chunk.doc_id == "def"

    # When symbol_boost is disabled (1.0), pure TF frequency favors the repeated call-site chunk.
    unboosted = bm25.search("hydrate_kv_cache", top_k=3, symbol_boost=1.0)
    assert unboosted[0].chunk.doc_id == "calls"
    assert boosted[0].score > unboosted[1].score


def test_symbol_boost_improves_camel_case_and_snake_case_natural_language_recall() -> None:
    chunks = [
        _chunk(
            "ts-def",
            "adapter.ts",
            "export const resolveAdapterLimits = (device: GPUDevice) => device.limits;\n",
        ),
        _chunk(
            "py-def",
            "loader.py",
            "def parse_user_profile(raw_json: str) -> dict:\n    return {}\n",
        ),
        _chunk(
            "rust-def",
            "kernel.rs",
            "pub fn dispatch_matmul_kernel(rows: usize) {\n    // launch\n}\n",
        ),
        _chunk(
            "other",
            "utils.ts",
            "export const noopHelper = () => null;\n",
        ),
    ]

    retriever = HybridRagRetriever()
    retriever.add_chunks(chunks)

    hits_ts = retriever.search("resolve adapter limits", top_k=2, mode="hybrid")
    assert hits_ts[0].chunk.doc_id == "ts-def"

    hits_py = retriever.search("parse user profile", top_k=2, mode="hybrid")
    assert hits_py[0].chunk.doc_id == "py-def"

    hits_rust = retriever.search("dispatch_matmul_kernel", top_k=2, mode="hybrid_rerank")
    assert hits_rust[0].chunk.doc_id == "rust-def"


def test_cross_encoder_reranker_prefers_symbol_definition_over_mention() -> None:
    reranker = CrossEncoderReranker()
    query = "TokenStreamCache"
    mention_score = reranker.score_pair(
        query,
        "We pass TokenStreamCache into the worker initialization step.",
    )
    def_score = reranker.score_pair(
        query,
        "class TokenStreamCache:\n    def reset(self) -> None:\n        pass\n",
    )
    assert def_score > mention_score
