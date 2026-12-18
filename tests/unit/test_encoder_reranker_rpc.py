"""T3092: Synthetic unit & contract tests for encoder/reranker worker RPC & RAG hybrid integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from engine.encoder import (
    SUPPORTED_ENCODER_ARCHS,
    SUPPORTED_POOLING_MODES,
    BidirectionalEncoder,
    EncoderArch,
    EncoderConfig,
    PoolingMode,
)
from engine.rag import DocumentChunk
from engine.rag_hybrid import (
    CrossEncoderReranker as HybridLexicalReranker,
)
from engine.rag_hybrid import (
    HybridRagRetriever,
    default_encoder_tokenize,
    default_pair_tokenize,
    make_encoder_embed_fn,
    make_neural_reranker,
    pad_token_id_batch,
)
from engine.reranker import (
    CrossEncoderReranker as NeuralCrossEncoderReranker,
)
from engine.reranker import (
    Qwen3Reranker,
    sigmoid,
)
from engine.worker_rpc import (
    ALLOWED_COMMANDS,
    ALLOWED_POOLING_MODES,
    ALLOWED_RERANK_MODES,
    MAX_EMBED_BATCH,
    MAX_RERANK_CANDIDATES,
    WorkerRpcController,
)
from engine.worker_state import LoadLifecycle

REPO_ROOT = Path(__file__).resolve().parents[2]


def _tiny_encoder(
    arch: EncoderArch = "bert",
    *,
    pooling: PoolingMode = "mean",
    normalize: bool = True,
    seed: int = 7,
) -> BidirectionalEncoder:
    cfg = EncoderConfig(
        arch=arch,
        vocab_size=128,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        pooling=pooling,
        normalize=normalize,
    )
    return BidirectionalEncoder.from_random(cfg, seed=seed)


def _signal_cross_encoder() -> NeuralCrossEncoderReranker:
    """Build a deterministic 0-layer cross-encoder where token ID 42 yields a high positive logit."""
    cfg = EncoderConfig(
        arch="bert",
        vocab_size=64,
        hidden_size=8,
        num_layers=0,
        num_heads=2,
        intermediate_size=16,
        max_position_embeddings=32,
        pooling="mean",
        normalize=False,
    )
    enc = BidirectionalEncoder.from_random(cfg, seed=11)
    enc.weights.word_embeddings[:] = 0.0
    if enc.weights.position_embeddings is not None:
        enc.weights.position_embeddings[:] = 0.0
    if enc.weights.token_type_embeddings is not None:
        enc.weights.token_type_embeddings[:] = 0.0
    enc.weights.emb_norm_weight = None
    enc.weights.emb_norm_bias = None
    # Token 42 -> strong positive signal on channel 0; token 41 -> mild; token 40 -> negative
    enc.weights.word_embeddings[42, 0] = 6.0
    enc.weights.word_embeddings[41, 0] = 1.5
    enc.weights.word_embeddings[40, 0] = -4.0
    head_w = np.zeros((8,), dtype=np.float32)
    head_w[0] = 1.0
    return NeuralCrossEncoderReranker(enc, head_w, head_bias=0.0)


class TestEmbedRpc:
    @pytest.mark.parametrize("arch", SUPPORTED_ENCODER_ARCHS)
    def test_embed_all_architectures_from_input_ids_and_texts(self, arch: EncoderArch) -> None:
        rpc = WorkerRpcController(lifecycle=LoadLifecycle(epoch=3, state="ready"))
        enc = _tiny_encoder(arch=arch)
        rpc.attach_encoder(enc)

        # 2D rectangular token IDs
        res_ids = rpc.dispatch(
            {
                "type": "embed",
                "request_id": f"req-{arch}",
                "input_ids": [[1, 10, 20, 2], [1, 30, 40, 2]],
            }
        )
        assert res_ids["type"] == "embeddings"
        assert res_ids["epoch"] == 3
        assert res_ids["request_id"] == f"req-{arch}"
        assert res_ids["count"] == 2
        assert res_ids["dim"] == 16
        assert res_ids["normalized"] is True
        mat = np.asarray(res_ids["embeddings"], dtype=np.float32)
        assert mat.shape == (2, 16)
        assert np.all(np.isfinite(mat))
        norms = np.linalg.norm(mat, axis=1)
        np.testing.assert_allclose(norms, np.ones(2, dtype=np.float32), atol=1e-5)

        # Text batch via fallback tokenizer
        res_txt = rpc.dispatch(
            {
                "type": "embed",
                "texts": ["WebGPU subgroup matvec", "日本語ハイブリッド検索テスト"],
            }
        )
        assert res_txt["type"] == "embeddings"
        assert res_txt["count"] == 2
        assert res_txt["dim"] == 16

    def test_embed_1d_and_ragged_2d_and_pooling_modes(self) -> None:
        rpc = WorkerRpcController(lifecycle=LoadLifecycle(epoch=1, state="ready"))
        enc = _tiny_encoder(arch="nomic-bert")
        rpc.attach_encoder(enc)

        # 1D input_ids wraps into a 1-row batch
        res_1d = rpc.dispatch({"type": "embed", "input_ids": [1, 5, 9, 2]})
        assert res_1d["type"] == "embeddings"
        assert res_1d["count"] == 1
        assert len(res_1d["embeddings"]) == 1

        # Ragged 2D input_ids auto-pads with attention mask
        res_ragged = rpc.dispatch({"type": "embed", "input_ids": [[1, 5, 2], [1, 5, 9, 12, 2]]})
        assert res_ragged["type"] == "embeddings"
        assert res_ragged["count"] == 2
        assert res_ragged["dim"] == 16

        for mode in SUPPORTED_POOLING_MODES:
            res_mode = rpc.dispatch(
                {
                    "type": "embed",
                    "input_ids": [[1, 4, 8, 2]],
                    "pooling": mode,
                    "normalize": False,
                }
            )
            assert res_mode["type"] == "embeddings"
            assert res_mode["pooling"] == mode
            assert res_mode["normalized"] is False

    def test_embed_custom_handler_override(self) -> None:
        rpc = WorkerRpcController()
        rpc.register(
            "embed",
            lambda msg, ep: {
                "type": "embeddings",
                "epoch": ep,
                "embeddings": [[0.5, 0.5]],
                "dim": 2,
                "count": 1,
                "custom": msg.get("request_id"),
            },
        )
        res = rpc.dispatch({"type": "embed", "texts": ["hello"], "request_id": "custom-1"})
        assert res["type"] == "embeddings"
        assert res["custom"] == "custom-1"


class TestRerankRpc:
    def test_cross_encoder_rerank_ordering_and_top_k(self) -> None:
        rpc = WorkerRpcController(lifecycle=LoadLifecycle(epoch=2, state="ready"))
        ce = _signal_cross_encoder()

        def pair_tok(query: str, doc: str) -> list[int]:
            if "exact" in doc:
                return [1, 42, 42, 2]
            if "partial" in doc:
                return [1, 41, 2]
            return [1, 40, 40, 2]

        rpc.attach_reranker(ce, pair_tokenize_fn=pair_tok)

        docs = [
            "unrelated weather report",
            "partial WebGPU mention",
            "exact WebGPU Q4_K kernel answer",
        ]
        res = rpc.dispatch(
            {
                "type": "rerank",
                "request_id": 101,
                "query": "WebGPU Q4_K kernel",
                "documents": docs,
                "top_k": 2,
            }
        )
        assert res["type"] == "rerank_results"
        assert res["epoch"] == 2
        assert res["request_id"] == 101
        assert res["count"] == 2
        results = res["results"]
        assert [r["index"] for r in results] == [2, 1]
        assert results[0]["score"] > results[1]["score"]
        assert 0.5 < results[0]["score"] < 1.0
        assert results[0]["text"] == docs[2]
        assert results[0]["logit"] > results[1]["logit"]

        # Ragged pair_input_ids directly with apply_sigmoid=False
        res_raw = rpc.dispatch(
            {
                "type": "rerank",
                "pair_input_ids": [[40, 40], [42, 42, 42], [41]],
                "apply_sigmoid": False,
            }
        )
        assert res_raw["type"] == "rerank_results"
        assert [r["index"] for r in res_raw["results"]] == [1, 2, 0]
        assert res_raw["results"][0]["score"] == pytest.approx(res_raw["results"][0]["logit"], abs=1e-5)

    def test_qwen3_rerank_from_logits_and_logit_fn(self) -> None:
        yes_id, no_id = 9, 4

        def fake_logit_fn(ids: Any) -> np.ndarray:
            row = np.zeros((16,), dtype=np.float32)
            # Higher token sum => higher yes logit
            row[yes_id] = float(sum(ids)) * 0.25
            row[no_id] = 1.0
            return row

        qwen = Qwen3Reranker(yes_token_id=yes_id, no_token_id=no_id, logit_fn=fake_logit_fn)
        rpc = WorkerRpcController(lifecycle=LoadLifecycle(epoch=4, state="ready"))
        rpc.attach_reranker(qwen)

        logits = np.zeros((3, 16), dtype=np.float32)
        logits[0, yes_id], logits[0, no_id] = 0.0, 2.0  # diff = -2.0
        logits[1, yes_id], logits[1, no_id] = 3.5, 0.5  # diff = +3.0
        logits[2, yes_id], logits[2, no_id] = 1.0, 1.0  # diff = 0.0

        res = rpc.dispatch(
            {
                "type": "rerank",
                "logits": logits.tolist(),
                "documents": ["low", "high", "mid"],
            }
        )
        assert res["type"] == "rerank_results"
        assert [r["index"] for r in res["results"]] == [1, 2, 0]
        assert res["results"][0]["score"] == pytest.approx(float(sigmoid(np.asarray(3.0))), abs=1e-5)
        assert res["results"][1]["score"] == pytest.approx(0.5, abs=1e-5)
        assert res["results"][2]["score"] < 0.5

        res_pairs = rpc.dispatch(
            {
                "type": "rerank",
                "pair_input_ids": [[1, 1], [10, 10], [3, 3]],
                "top_k": 2,
            }
        )
        assert res_pairs["type"] == "rerank_results"
        assert [r["index"] for r in res_pairs["results"]] == [1, 2]

    def test_cosine_and_lexical_rerank_modes(self) -> None:
        rpc = WorkerRpcController()
        res_cos = rpc.dispatch(
            {
                "type": "rerank",
                "mode": "cosine",
                "query_embedding": [1.0, 0.0, 0.0],
                "document_embeddings": [[0.0, 1.0, 0.0], [0.9, 0.1, 0.0], [-1.0, 0.0, 0.0]],
                "documents": ["ortho", "aligned", "opposite"],
            }
        )
        assert res_cos["type"] == "rerank_results"
        assert [r["index"] for r in res_cos["results"]] == [1, 0, 2]
        assert res_cos["results"][0]["text"] == "aligned"

        res_lex = rpc.dispatch(
            {
                "type": "rerank",
                "mode": "lexical",
                "query": "WebGPU maxBufferSize 683 MiB",
                "documents": [
                    "Sunny weather forecast for tomorrow.",
                    "Mobile Safari enforces WebGPU maxBufferSize 683 MiB limit.",
                ],
            }
        )
        assert res_lex["type"] == "rerank_results"
        assert res_lex["results"][0]["index"] == 1
        assert res_lex["results"][0]["score"] > res_lex["results"][1]["score"]

        # Attached HybridLexicalReranker works under default auto mode too
        rpc.attach_reranker(HybridLexicalReranker())
        res_auto_lex = rpc.dispatch(
            {
                "type": "rerank",
                "query": "OPFS snapshot",
                "documents": ["unrelated text", "OPFS snapshot persistence"],
            }
        )
        assert res_auto_lex["type"] == "rerank_results"
        assert res_auto_lex["results"][0]["index"] == 1


class TestRpcErrorHandlingAndBoundaries:
    def test_missing_attached_models_return_structured_errors(self) -> None:
        rpc = WorkerRpcController()
        res_emb = rpc.dispatch({"type": "embed", "texts": ["hello"], "request_id": "e1"})
        assert res_emb["type"] == "error"
        assert "no encoder attached" in res_emb["message"]
        assert res_emb["request_id"] == "e1"

        res_rr = rpc.dispatch({"type": "rerank", "query": "q", "documents": ["d"], "request_id": "r1"})
        assert res_rr["type"] == "error"
        assert "no reranker attached" in res_rr["message"]
        assert res_rr["request_id"] == "r1"

    @pytest.mark.parametrize(
        ("payload", "match"),
        [
            ({"type": "embed"}, "requires 'input_ids' or 'texts'"),
            ({"type": "embed", "texts": "not-a-list"}, "invalid texts"),
            ({"type": "embed", "texts": []}, "must be non-empty"),
            ({"type": "embed", "texts": [123]}, "must be strings"),
            ({"type": "embed", "input_ids": [True, False]}, "must be integers"),
            ({"type": "embed", "input_ids": [[]]}, "non-empty"),
            ({"type": "embed", "texts": ["ok"], "pooling": "max"}, "invalid pooling"),
            ({"type": "embed", "texts": ["ok"], "normalize": "true"}, "invalid normalize"),
            ({"type": "embed", "texts": ["ok"], "request_id": True}, "invalid request_id"),
            ({"type": "rerank"}, "rerank requires"),
            ({"type": "rerank", "query": "q", "documents": ["a"], "top_k": -1}, "invalid top_k"),
            ({"type": "rerank", "query": "q", "documents": ["a"], "top_k": True}, "invalid top_k"),
            ({"type": "rerank", "query": "q", "documents": ["a"], "mode": "magic"}, "invalid rerank mode"),
            ({"type": "rerank", "query": "q", "documents": ["a"], "apply_sigmoid": 1}, "invalid apply_sigmoid"),
            ({"type": "rerank", "query": 42, "documents": ["a"]}, "invalid query"),
            ({"type": "rerank", "query": "q", "documents": "not-a-list"}, "invalid documents"),
        ],
    )
    def test_malformed_embed_and_rerank_payloads(self, payload: dict[str, Any], match: str) -> None:
        rpc = WorkerRpcController()
        rpc.attach_encoder(_tiny_encoder())
        rpc.attach_reranker(_signal_cross_encoder())
        res = rpc.dispatch(payload)
        assert res["type"] == "error"
        assert match in res["message"]

    def test_out_of_range_token_ids_and_nan_logits_return_error(self) -> None:
        rpc = WorkerRpcController()
        rpc.attach_encoder(_tiny_encoder())
        res_oob = rpc.dispatch({"type": "embed", "input_ids": [[1, 9999, 2]]})
        assert res_oob["type"] == "error"
        assert "out-of-range" in res_oob["message"]

        qwen = Qwen3Reranker(yes_token_id=1, no_token_id=0)
        rpc.attach_reranker(qwen)
        res_nan = rpc.dispatch({"type": "rerank", "logits": [[0.0, float("nan")]]})
        assert res_nan["type"] == "error"
        assert "non-finite" in res_nan["message"]

    def test_batch_size_caps_and_empty_documents(self) -> None:
        rpc = WorkerRpcController()
        rpc.attach_encoder(_tiny_encoder())
        rpc.attach_reranker(_signal_cross_encoder())

        res_big_emb = rpc.dispatch({"type": "embed", "texts": ["x"] * (MAX_EMBED_BATCH + 1)})
        assert res_big_emb["type"] == "error"
        assert "exceeds limit" in res_big_emb["message"]

        res_big_rr = rpc.dispatch(
            {"type": "rerank", "query": "q", "documents": ["x"] * (MAX_RERANK_CANDIDATES + 1)}
        )
        assert res_big_rr["type"] == "error"
        assert "exceeds limit" in res_big_rr["message"]

        res_empty = rpc.dispatch({"type": "rerank", "query": "q", "documents": []})
        assert res_empty["type"] == "rerank_results"
        assert res_empty["results"] == []
        assert res_empty["count"] == 0


class TestRagHybridPipelineIntegration:
    def test_worker_rpc_controller_builds_end_to_end_hybrid_rag_pipeline(self) -> None:
        enc = _tiny_encoder(arch="modernbert", seed=13)
        ce = _signal_cross_encoder()

        def pair_tok(query: str, doc: str) -> list[int]:
            if "ZX-9420" in doc:
                return [1, 42, 42, 2]
            if "audio" in doc.lower():
                return [1, 41, 2]
            return [1, 40, 40, 2]

        rpc = WorkerRpcController(lifecycle=LoadLifecycle(epoch=1, state="ready"))
        rpc.attach_encoder(enc)
        rpc.attach_reranker(ce, pair_tokenize_fn=pair_tok)

        retriever = rpc.build_hybrid_rag_retriever()
        assert isinstance(retriever, HybridRagRetriever)
        assert retriever.vector_index.dim == enc.config.hidden_size

        chunks = [
            DocumentChunk("doc-0", "f0.md", 0, "CSS grid layout and responsive breakpoints.", 0, 41),
            DocumentChunk("doc-1", "f1.md", 0, "Standard audio cable specifications and connectors.", 0, 51),
            DocumentChunk(
                "doc-2",
                "f2.md",
                0,
                "Model ZX-9420 supports 48 kHz audio input and 16 kHz log-Mel features.",
                0,
                70,
            ),
        ]
        retriever.add_chunks(chunks)

        vec_hits = retriever.search("ZX-9420 audio", top_k=3, mode="vector")
        hyb_hits = retriever.search("ZX-9420 audio", top_k=3, mode="hybrid")
        rer_hits = retriever.search("ZX-9420 audio", top_k=3, mode="hybrid_rerank")

        assert len(vec_hits) == 3
        assert len(hyb_hits) == 3
        assert len(rer_hits) == 3
        # Neural cross-encoder reranker promotes doc-2 to rank 1
        assert rer_hits[0].chunk.doc_id == "doc-2"
        assert rer_hits[0].score > rer_hits[1].score

        # Verify RPC embed + rerank produce consistent dimensions and top-1 ordering
        emb_res = rpc.dispatch({"type": "embed", "texts": [c.text for c in chunks]})
        assert emb_res["type"] == "embeddings"
        assert emb_res["dim"] == retriever.vector_index.dim

        rr_res = rpc.dispatch(
            {
                "type": "rerank",
                "query": "ZX-9420 audio",
                "documents": [c.text for c in chunks],
            }
        )
        assert rr_res["type"] == "rerank_results"
        assert rr_res["results"][0]["index"] == 2

    def test_qwen3_reranker_integrates_with_hybrid_rag_retriever(self) -> None:
        yes_id, no_id = 7, 3

        def logit_fn(ids: Any) -> np.ndarray:
            vec = np.zeros((16,), dtype=np.float32)
            # Token 12 signals target document
            vec[yes_id] = 4.0 if 12 in ids else -2.0
            vec[no_id] = 0.0
            return vec

        qwen = Qwen3Reranker(yes_token_id=yes_id, no_token_id=no_id, logit_fn=logit_fn)
        retriever = HybridRagRetriever.from_encoder_and_reranker(
            encoder=_tiny_encoder(arch="xlm-roberta"),
            reranker=qwen,
            pair_tokenize_fn=lambda _q, d: [1, 12, 2] if "OPFS" in d else [1, 5, 2],
        )
        retriever.add_chunks(
            [
                DocumentChunk("d0", "a.md", 0, "General browser notes without storage.", 0, 38),
                DocumentChunk("d1", "b.md", 0, "OPFS persistent checkpoint cache for browser models.", 0, 52),
            ]
        )
        hits = retriever.search("browser checkpoint", top_k=2, mode="hybrid_rerank")
        assert hits[0].chunk.doc_id == "d1"
        assert hits[0].score > 0.9

    def test_adapter_helpers_and_ts_contract_alignment(self) -> None:
        enc = _tiny_encoder(arch="bert")
        embed_fn = make_encoder_embed_fn(enc)
        v = embed_fn("hello world")
        assert v.shape == (enc.config.hidden_size,)
        assert np.all(np.isfinite(v))

        ids_a = default_encoder_tokenize("WebGPU kernel", vocab_size=128, max_length=16)
        ids_b = default_pair_tokenize("WebGPU", "kernel test", vocab_size=128, max_length=16)
        padded, mask = pad_token_id_batch([ids_a, ids_b], pad_token_id=0)
        assert padded.shape[0] == 2
        assert mask.shape == padded.shape
        assert int(mask[0].sum()) == len(ids_a)
        assert int(mask[1].sum()) == len(ids_b)

        with pytest.raises(TypeError, match="CrossEncoderReranker or Qwen3Reranker"):
            make_neural_reranker(object())

        # Contract parity check against src/runtime/worker/encoder-reranker.ts
        ts_path = REPO_ROOT / "src/runtime/worker/encoder-reranker.ts"
        assert ts_path.exists()
        ts_src = ts_path.read_text(encoding="utf-8")
        assert "embed" in ALLOWED_COMMANDS and "rerank" in ALLOWED_COMMANDS
        for cmd in ("embed", "rerank"):
            assert f'"{cmd}"' in ts_src
        for pool in ALLOWED_POOLING_MODES:
            assert f'"{pool}"' in ts_src
        for mode in ALLOWED_RERANK_MODES:
            assert f'"{mode}"' in ts_src
