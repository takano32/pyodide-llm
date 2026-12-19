"""Audio codec, embedding, and rerank RPC handler mixin for WorkerRpcController."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from engine.worker_rpc_validation import (
    RpcResponse,
    _error_response,
    _extract_request_id,
    _is_int_token,
)


class WorkerRpcMediaMixin:
    """Specialized media/embedding/rerank command handlers mixed into WorkerRpcController."""

    if TYPE_CHECKING:
        audio_codec_projector: Any | None
        encoder: Any | None
        encoder_tokenize_fn: Callable[[str], Sequence[int]] | None
        reranker: Any | None
        reranker_tokenize_fn: Callable[[str, str], Sequence[int]] | None

    def _handle_audio_codec(self, message: Mapping[str, Any], epoch: int) -> RpcResponse:
        from engine.audio_codecs import (
            align_multiscale_tokens,
            decode_rvq_tokens,
            list_audio_codecs,
            resolve_audio_codec_spec,
            upsample_snac_tokens,
        )

        request_id, _ = _extract_request_id(message)
        raw_action = message.get("action")
        action = ("decode" if message.get("tokens") is not None else "list") if raw_action is None else str(raw_action)
        codec_name_arg = message.get("codec")

        try:
            if action == "list":
                res: RpcResponse = {
                    "type": "audio_codec_result",
                    "epoch": epoch,
                    "action": "list",
                    "codecs": list(list_audio_codecs()),
                }
                if request_id is not None:
                    res["request_id"] = request_id
                return res

            if action == "spec":
                spec = resolve_audio_codec_spec(str(codec_name_arg))
                res = {
                    "type": "audio_codec_result",
                    "epoch": epoch,
                    "action": "spec",
                    "codec": {
                        "name": spec.name,
                        "sample_rate": spec.sample_rate,
                        "frame_rate": spec.frame_rate,
                        "num_codebooks": spec.num_codebooks,
                        "codebook_size": spec.codebook_size,
                        "codebook_dim": spec.codebook_dim,
                        "scale_ratios": list(spec.scale_ratios),
                        "hierarchical": spec.hierarchical,
                        "hop_length": spec.hop_length,
                    },
                }
                if request_id is not None:
                    res["request_id"] = request_id
                return res

            if action == "align":
                tokens = message["tokens"]
                scale_ratios = message.get("scale_ratios")
                if codec_name_arg is not None:
                    spec = resolve_audio_codec_spec(str(codec_name_arg))
                    if spec.name == "snac" and scale_ratios is None:
                        aligned = upsample_snac_tokens(tokens, codebook_size=spec.codebook_size)
                    else:
                        eff_ratios = tuple(scale_ratios) if scale_ratios is not None else spec.scale_ratios[: len(tokens)]
                        aligned = align_multiscale_tokens(
                            tokens,
                            scale_ratios=eff_ratios,
                            codebook_size=spec.codebook_size,
                        )
                    resolved_name: str | None = spec.name
                elif self.audio_codec_projector is not None:
                    aligned = self.audio_codec_projector.align_tokens(tokens, scale_ratios=scale_ratios)
                    resolved_name = self.audio_codec_projector.spec.name
                else:
                    if scale_ratios is None:
                        return _error_response(
                            "audio_codec align requires 'codec', 'scale_ratios', or an attached audio_codec_projector",
                            request_id=request_id,
                        )
                    aligned = align_multiscale_tokens(tokens, scale_ratios=scale_ratios)
                    resolved_name = None
                res = {
                    "type": "audio_codec_result",
                    "epoch": epoch,
                    "action": "align",
                    "codec": resolved_name,
                    "tokens": aligned.tolist(),
                    "shape": [int(aligned.shape[0]), int(aligned.shape[1])],
                }
                if request_id is not None:
                    res["request_id"] = request_id
                return res

            # action == "decode"
            tokens = message["tokens"]
            codebooks = message.get("codebooks")
            weights = message.get("weights")
            scale_ratios = message.get("scale_ratios")
            output_proj = message.get("output_proj")
            output_bias = message.get("output_bias")

            if codebooks is not None:
                spec_arg = resolve_audio_codec_spec(str(codec_name_arg)) if codec_name_arg is not None else None
                arr = decode_rvq_tokens(
                    tokens,
                    codebooks,
                    spec=spec_arg,
                    weights=weights,
                    scale_ratios=scale_ratios,
                    output_proj=output_proj,
                    output_bias=output_bias,
                )
                resolved_name = spec_arg.name if spec_arg is not None else None
            elif self.audio_codec_projector is not None:
                if output_proj is not None or output_bias is not None:
                    arr = decode_rvq_tokens(
                        tokens,
                        self.audio_codec_projector.codebooks,
                        spec=self.audio_codec_projector.spec,
                        weights=weights if weights is not None else self.audio_codec_projector.quantizer_weights,
                        scale_ratios=scale_ratios,
                        output_proj=output_proj,
                        output_bias=output_bias,
                    )
                else:
                    arr = self.audio_codec_projector.encode_tokens(
                        tokens,
                        weights=weights,
                        scale_ratios=scale_ratios,
                    )
                resolved_name = self.audio_codec_projector.spec.name
            else:
                return _error_response(
                    "audio_codec decode requires 'codebooks' or an attached audio_codec_projector",
                    request_id=request_id,
                )

            res = {
                "type": "audio_codec_result",
                "epoch": epoch,
                "action": "decode",
                "codec": resolved_name,
                "embeddings": arr.tolist(),
                "frames": int(arr.shape[0]),
                "dim": int(arr.shape[1]),
            }
            if request_id is not None:
                res["request_id"] = request_id
            return res
        except (ValueError, TypeError, KeyError) as exc:
            return _error_response(str(exc), request_id=request_id)

    def _handle_embed(self, message: Mapping[str, Any], epoch: int) -> RpcResponse:
        request_id, _ = _extract_request_id(message)
        if self.encoder is None:
            return _error_response("no encoder attached for embed command", request_id=request_id)

        pooling = message.get("pooling")
        normalize = message.get("normalize")

        try:
            if message.get("input_ids") is not None:
                raw_ids = message["input_ids"]
                attention_mask = message.get("attention_mask")
                token_type_ids = message.get("token_type_ids")
                # Pad ragged 2D Python lists automatically when no explicit attention_mask is given.
                if not isinstance(raw_ids, np.ndarray) and isinstance(raw_ids, Sequence):
                    raw_ids_seq = cast(Sequence[Any], raw_ids)
                    if (
                        len(raw_ids_seq) > 0
                        and not _is_int_token(raw_ids_seq[0])
                        and attention_mask is None
                        and len({len(row) for row in raw_ids_seq}) > 1
                    ):
                        from engine.rag_hybrid import pad_token_id_batch

                        pad_id = int(getattr(getattr(self.encoder, "config", None), "padding_idx", 0))
                        raw_ids, attention_mask = pad_token_id_batch(raw_ids_seq, pad_token_id=pad_id)

                mat = self.encoder.encode(
                    raw_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    pooling=pooling,
                    normalize=normalize,
                )
                arr = np.asarray(mat, dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr[None, :]
            else:
                from engine.rag_hybrid import make_encoder_embed_fn

                texts: Sequence[str] = message["texts"]
                embed_fn = make_encoder_embed_fn(
                    self.encoder,
                    tokenize_fn=self.encoder_tokenize_fn,
                    pooling=pooling,
                    normalize=normalize,
                )
                rows = [embed_fn(text) for text in texts]
                arr = np.stack(rows, axis=0).astype(np.float32)
        except (ValueError, TypeError) as exc:
            return _error_response(str(exc), request_id=request_id)

        cfg = getattr(self.encoder, "config", None)
        eff_pooling = pooling if pooling is not None else getattr(cfg, "pooling", "mean")
        eff_normalize = normalize if normalize is not None else bool(getattr(cfg, "normalize", True))
        embeddings: list[list[float]] = arr.tolist()
        dim = int(arr.shape[1]) if arr.ndim == 2 else 0

        res: RpcResponse = {
            "type": "embeddings",
            "epoch": epoch,
            "embeddings": embeddings,
            "dim": dim,
            "count": len(embeddings),
            "pooling": eff_pooling,
            "normalized": eff_normalize,
        }
        if request_id is not None:
            res["request_id"] = request_id
        return res

    def _handle_rerank(self, message: Mapping[str, Any], epoch: int) -> RpcResponse:
        from engine.rag_hybrid import (
            CrossEncoderReranker as HybridLexicalReranker,
        )
        from engine.rag_hybrid import (
            default_pair_tokenize,
            pad_token_id_batch,
        )
        from engine.reranker import (
            CrossEncoderReranker as NeuralCrossEncoderReranker,
        )
        from engine.reranker import (
            Qwen3Reranker,
            RankedDocument,
            rerank_by_cosine,
        )

        request_id, _ = _extract_request_id(message)
        mode: str = message.get("mode") or "auto"
        top_k: int | None = message.get("top_k")
        apply_sigmoid: bool = bool(message.get("apply_sigmoid", True))
        documents: Sequence[str] | None = message.get("documents", message.get("texts"))
        query: str | None = message.get("query")

        try:
            ranked: list[RankedDocument]
            if mode == "cosine" or (
                mode == "auto"
                and message.get("query_embedding") is not None
                and message.get("document_embeddings") is not None
            ):
                if message.get("query_embedding") is None or message.get("document_embeddings") is None:
                    return _error_response(
                        "cosine rerank requires 'query_embedding' and 'document_embeddings'",
                        request_id=request_id,
                    )
                q_emb = np.asarray(message["query_embedding"], dtype=np.float32)
                d_emb = np.asarray(message["document_embeddings"], dtype=np.float32)
                if d_emb.ndim == 2 and d_emb.shape[0] == 0:
                    ranked = []
                else:
                    ranked = rerank_by_cosine(q_emb, d_emb, texts=documents, top_k=top_k)

            elif mode == "lexical" or isinstance(self.reranker, HybridLexicalReranker):
                if query is None or documents is None:
                    return _error_response(
                        "lexical rerank requires 'query' and 'documents'",
                        request_id=request_id,
                    )
                lexical = self.reranker if isinstance(self.reranker, HybridLexicalReranker) else HybridLexicalReranker()
                scored_pairs = [
                    (float(lexical.score_pair(query, doc)), idx, doc)
                    for idx, doc in enumerate(documents)
                ]
                scored_pairs.sort(key=lambda item: (-item[0], item[1]))
                if top_k is not None:
                    scored_pairs = scored_pairs[:top_k]
                ranked = [
                    RankedDocument(index=idx, score=score, text=doc)
                    for score, idx, doc in scored_pairs
                ]

            elif self.reranker is None:
                return _error_response("no reranker attached for rerank command", request_id=request_id)

            elif isinstance(self.reranker, Qwen3Reranker):
                if message.get("logits") is not None:
                    ranked = self.reranker.rerank_logits(
                        np.asarray(message["logits"], dtype=np.float32),
                        texts=documents,
                        top_k=top_k,
                    )
                elif message.get("pair_input_ids") is not None:
                    ranked = self.reranker.rerank(
                        message["pair_input_ids"],
                        texts=documents,
                        top_k=top_k,
                    )
                elif query is not None and documents is not None:
                    if len(documents) == 0:
                        ranked = []
                    else:
                        fallback_vocab = max(self.reranker.yes_token_id, self.reranker.no_token_id, 64) + 1
                        pairs = [
                            list(self.reranker_tokenize_fn(query, doc))
                            if self.reranker_tokenize_fn is not None
                            else default_pair_tokenize(query, doc, vocab_size=fallback_vocab)
                            for doc in documents
                        ]
                        ranked = self.reranker.rerank(pairs, texts=documents, top_k=top_k)
                else:
                    return _error_response(
                        "qwen3 rerank requires 'logits', 'pair_input_ids', or ('query' and 'documents')",
                        request_id=request_id,
                    )

            elif isinstance(self.reranker, NeuralCrossEncoderReranker):
                attention_mask = message.get("attention_mask")
                token_type_ids = message.get("token_type_ids")
                if message.get("pair_input_ids") is not None:
                    raw_pairs = message["pair_input_ids"]
                    if not isinstance(raw_pairs, np.ndarray) and isinstance(raw_pairs, Sequence):
                        raw_pairs_seq = cast(Sequence[Any], raw_pairs)
                        if (
                            len(raw_pairs_seq) > 0
                            and not _is_int_token(raw_pairs_seq[0])
                            and attention_mask is None
                            and len({len(row) for row in raw_pairs_seq}) > 1
                        ):
                            pad_id = int(self.reranker.encoder.config.padding_idx)
                            raw_pairs, attention_mask = pad_token_id_batch(raw_pairs_seq, pad_token_id=pad_id)
                    raw_pairs = cast(Any, raw_pairs)
                    ranked = self.reranker.rerank(
                        raw_pairs,
                        texts=documents,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids,
                        top_k=top_k,
                        apply_sigmoid=apply_sigmoid,
                    )
                elif query is not None and documents is not None:
                    if len(documents) == 0:
                        ranked = []
                    else:
                        cfg = self.reranker.encoder.config
                        safe_max_len = max(
                            1,
                            cfg.max_position_embeddings
                            - (cfg.padding_idx + 1 if cfg.arch == "xlm-roberta" else 0),
                        )
                        raw_pairs_list = [
                            (
                                list(self.reranker_tokenize_fn(query, doc))[:safe_max_len] or [0]
                                if self.reranker_tokenize_fn is not None
                                else default_pair_tokenize(
                                    query,
                                    doc,
                                    vocab_size=cfg.vocab_size,
                                    max_length=safe_max_len,
                                )
                            )
                            for doc in documents
                        ]
                        pad_id = int(cfg.padding_idx)
                        padded_ids, padded_mask = pad_token_id_batch(raw_pairs_list, pad_token_id=pad_id)
                        ranked = self.reranker.rerank(
                            padded_ids,
                            texts=documents,
                            attention_mask=padded_mask,
                            top_k=top_k,
                            apply_sigmoid=apply_sigmoid,
                        )
                else:
                    return _error_response(
                        "cross_encoder rerank requires 'pair_input_ids' or ('query' and 'documents')",
                        request_id=request_id,
                    )
            else:
                return _error_response(
                    f"unsupported reranker type: {type(self.reranker).__name__}",
                    request_id=request_id,
                )
        except (ValueError, TypeError) as exc:
            return _error_response(str(exc), request_id=request_id)

        results: list[dict[str, Any]] = []
        for item in ranked:
            entry: dict[str, Any] = {"index": item.index, "score": float(item.score)}
            if item.text is not None:
                entry["text"] = item.text
            if item.logit is not None:
                entry["logit"] = float(item.logit)
            results.append(entry)

        res: RpcResponse = {
            "type": "rerank_results",
            "epoch": epoch,
            "results": results,
            "count": len(results),
        }
        if request_id is not None:
            res["request_id"] = request_id
        return res
