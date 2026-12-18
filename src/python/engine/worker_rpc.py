"""T971.3, T1685, T3092: Canonical Python RPC controller for src/runtime/worker.ts.

Routes incoming ToWorker messages, validates command shapes, enforces
load/generation epoch guards, dispatches encoder embedding and reranker
requests, and emits structured FromWorker response plans.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from engine.worker_state import LoadLifecycle

ALLOWED_COMMANDS: Final[frozenset[str]] = frozenset(
    {
        "load",
        "generate",
        "stop",
        "reset",
        "threads",
        "switches",
        "benchmark",
        "embed",
        "rerank",
        "audio_codec",
    }
)
ALLOWED_AUDIO_CODEC_ACTIONS: Final[frozenset[str]] = frozenset(
    {"list", "spec", "align", "decode"}
)
ALLOWED_POOLING_MODES: Final[frozenset[str]] = frozenset({"cls", "mean", "last_token"})
ALLOWED_RERANK_MODES: Final[frozenset[str]] = frozenset(
    {"auto", "cross_encoder", "qwen3", "cosine", "lexical"}
)
MAX_MODEL_ID_LEN: Final[int] = 256
MAX_MESSAGE_KEYS: Final[int] = 128
MAX_ERROR_TEXT_LEN: Final[int] = 256
MAX_THREADS: Final[int] = 1024
MAX_EMBED_BATCH: Final[int] = 1024
MAX_RERANK_CANDIDATES: Final[int] = 1024

RpcResponse = dict[str, Any]
RpcHandler = Callable[[Mapping[str, Any], int], RpcResponse]

__all__: Final[tuple[str, ...]] = (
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
)


def _error_response(message: str, *, request_id: str | int | None = None) -> RpcResponse:
    res: RpcResponse = {"type": "error", "message": message[:MAX_ERROR_TEXT_LEN]}
    if request_id is not None:
        res["request_id"] = request_id
    return res


def _extract_request_id(message: Mapping[str, Any]) -> tuple[str | int | None, str | None]:
    if "request_id" not in message or message["request_id"] is None:
        return None, None
    raw = message["request_id"]
    if isinstance(raw, bool) or not isinstance(raw, (str, int)):
        return None, f"invalid request_id: {raw!r}"
    return raw, None


def _sanitize_model_id(model: object) -> str:
    if not isinstance(model, Mapping):
        return "unknown"
    raw_id = model.get("id")
    if raw_id is None or isinstance(raw_id, bool):
        return "unknown"
    text = str(raw_id).replace("\x00", "").strip()
    if not text:
        return "unknown"
    return text[:MAX_MODEL_ID_LEN]


def _validate_optional_generate_params(message: Mapping[str, Any]) -> str | None:
    if "max_tokens" in message and message["max_tokens"] is not None:
        raw_max = message["max_tokens"]
        if isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max < 0:
            return f"invalid max_tokens: {raw_max!r}"
    if "temperature" in message and message["temperature"] is not None:
        raw_temp = message["temperature"]
        if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
            return f"invalid temperature: {raw_temp!r}"
        temp = float(raw_temp)
        if not math.isfinite(temp) or temp < 0.0:
            return f"invalid temperature: {raw_temp!r}"
    if "top_p" in message and message["top_p"] is not None:
        raw_top_p = message["top_p"]
        if isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)):
            return f"invalid top_p: {raw_top_p!r}"
        top_p = float(raw_top_p)
        if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
            return f"invalid top_p: {raw_top_p!r}"
    if "forced_bos_token_id" in message and message["forced_bos_token_id"] is not None:
        raw_bos = message["forced_bos_token_id"]
        if isinstance(raw_bos, bool) or not isinstance(raw_bos, int) or raw_bos < 0:
            return f"invalid forced_bos_token_id: {raw_bos!r}"
    for lang_key in ("lang", "target_lang"):
        if lang_key in message and message[lang_key] is not None:
            raw_lang = message[lang_key]
            if not isinstance(raw_lang, str) or not raw_lang.strip():
                return f"invalid {lang_key}: {raw_lang!r}"
    return None


def _validate_optional_threads_param(message: Mapping[str, Any]) -> str | None:
    if "threads" in message and message["threads"] is not None:
        raw_threads = message["threads"]
        if isinstance(raw_threads, bool) or not isinstance(raw_threads, int) or raw_threads < 1 or raw_threads > MAX_THREADS:
            return f"invalid threads count: {raw_threads!r}"
    return None


def _is_int_token(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_token_id_matrix(raw: object, *, label: str, max_batch: int) -> str | None:
    if isinstance(raw, np.ndarray):
        if raw.ndim not in (1, 2):
            return f"invalid {label}: expected 1D or 2D array, got ndim={raw.ndim}"
        if raw.size == 0:
            return f"invalid {label}: must be non-empty"
        if raw.ndim == 2 and raw.shape[0] > max_batch:
            return f"invalid {label}: batch size {raw.shape[0]} exceeds limit {max_batch}"
        if not np.issubdtype(raw.dtype, np.integer):
            return f"invalid {label}: expected integer token IDs"
        return None

    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return f"invalid {label}: expected sequence of token IDs"
    if len(raw) == 0:
        return f"invalid {label}: must be non-empty"
    first = raw[0]
    if isinstance(first, bool):
        return f"invalid {label}: all token IDs must be integers"
    if _is_int_token(first):
        if not all(_is_int_token(v) for v in raw):
            return f"invalid {label}: all token IDs must be integers"
        return None
    if len(raw) > max_batch:
        return f"invalid {label}: batch size {len(raw)} exceeds limit {max_batch}"
    for row in raw:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) == 0:
            return f"invalid {label}: each sequence must be a non-empty list of integers"
        if not all(_is_int_token(v) for v in row):
            return f"invalid {label}: all token IDs must be integers"
    return None


def _validate_string_sequence(raw: object, *, label: str, max_items: int, allow_empty: bool = False) -> str | None:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return f"invalid {label}: expected sequence of strings"
    if not allow_empty and len(raw) == 0:
        return f"invalid {label}: must be non-empty"
    if len(raw) > max_items:
        return f"invalid {label}: length {len(raw)} exceeds limit {max_items}"
    if not all(isinstance(item, str) for item in raw):
        return f"invalid {label}: all items must be strings"
    return None


def _validate_embed_params(message: Mapping[str, Any]) -> str | None:
    _, req_err = _extract_request_id(message)
    if req_err is not None:
        return req_err

    has_ids = "input_ids" in message and message["input_ids"] is not None
    has_texts = "texts" in message and message["texts"] is not None
    if not has_ids and not has_texts:
        return "embed requires 'input_ids' or 'texts'"

    if has_ids:
        err = _validate_token_id_matrix(message["input_ids"], label="input_ids", max_batch=MAX_EMBED_BATCH)
        if err is not None:
            return err

    if has_texts:
        err = _validate_string_sequence(message["texts"], label="texts", max_items=MAX_EMBED_BATCH)
        if err is not None:
            return err

    if "pooling" in message and message["pooling"] is not None:
        raw_pooling = message["pooling"]
        if not isinstance(raw_pooling, str) or raw_pooling not in ALLOWED_POOLING_MODES:
            return f"invalid pooling: {raw_pooling!r}"

    if "normalize" in message and message["normalize"] is not None:
        if not isinstance(message["normalize"], bool):
            return f"invalid normalize: {message['normalize']!r}"

    return None


def _validate_rerank_params(message: Mapping[str, Any]) -> str | None:
    _, req_err = _extract_request_id(message)
    if req_err is not None:
        return req_err

    if "top_k" in message and message["top_k"] is not None:
        raw_top_k = message["top_k"]
        if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or raw_top_k < 0:
            return f"invalid top_k: {raw_top_k!r}"

    if "apply_sigmoid" in message and message["apply_sigmoid"] is not None:
        if not isinstance(message["apply_sigmoid"], bool):
            return f"invalid apply_sigmoid: {message['apply_sigmoid']!r}"

    if "mode" in message and message["mode"] is not None:
        raw_mode = message["mode"]
        if not isinstance(raw_mode, str) or raw_mode not in ALLOWED_RERANK_MODES:
            return f"invalid rerank mode: {raw_mode!r}"

    if "query" in message and message["query"] is not None:
        if not isinstance(message["query"], str):
            return f"invalid query: expected str, got {type(message['query']).__name__}"

    docs = message.get("documents", message.get("texts"))
    if docs is not None:
        err = _validate_string_sequence(docs, label="documents", max_items=MAX_RERANK_CANDIDATES, allow_empty=True)
        if err is not None:
            return err

    if "pair_input_ids" in message and message["pair_input_ids"] is not None:
        err = _validate_token_id_matrix(
            message["pair_input_ids"], label="pair_input_ids", max_batch=MAX_RERANK_CANDIDATES
        )
        if err is not None:
            return err

    has_any_input = any(
        message.get(key) is not None
        for key in ("pair_input_ids", "logits", "query_embedding", "documents", "texts")
    )
    if not has_any_input:
        return "rerank requires 'documents', 'pair_input_ids', 'logits', or 'query_embedding'"

    return None


def _validate_audio_codec_params(message: Mapping[str, Any]) -> str | None:
    _, req_err = _extract_request_id(message)
    if req_err is not None:
        return req_err

    raw_action = message.get("action")
    if raw_action is None:
        action = "decode" if message.get("tokens") is not None else "list"
    else:
        if not isinstance(raw_action, str) or raw_action not in ALLOWED_AUDIO_CODEC_ACTIONS:
            return f"invalid audio_codec action: {raw_action!r}"
        action = raw_action

    if "codec" in message and message["codec"] is not None:
        raw_codec = message["codec"]
        if not isinstance(raw_codec, str) or not raw_codec.strip():
            return f"invalid codec: {raw_codec!r}"

    if action == "spec" and message.get("codec") is None:
        return "audio_codec spec requires 'codec'"

    if action in ("align", "decode") and message.get("tokens") is None:
        return f"audio_codec {action} requires 'tokens'"

    if "scale_ratios" in message and message["scale_ratios"] is not None:
        raw_ratios = message["scale_ratios"]
        if isinstance(raw_ratios, (str, bytes)) or not isinstance(raw_ratios, Sequence) or len(raw_ratios) == 0:
            return f"invalid scale_ratios: {raw_ratios!r}"
        if not all(_is_int_token(r) and int(r) > 0 for r in raw_ratios):
            return f"invalid scale_ratios: {raw_ratios!r}"

    if "weights" in message and message["weights"] is not None:
        raw_weights = message["weights"]
        if isinstance(raw_weights, (str, bytes)) or not isinstance(raw_weights, (Sequence, np.ndarray)):
            return f"invalid weights: {raw_weights!r}"

    return None


def _validate_handler_response(response: object, command: str) -> RpcResponse:
    if not isinstance(response, dict):
        raise TypeError(f"worker RPC handler for {command!r} must return dict, got {type(response).__name__}")
    return response


@dataclass
class WorkerRpcController:
    """Deterministic Worker RPC dispatcher backed by LoadLifecycle."""

    lifecycle: LoadLifecycle = field(default_factory=LoadLifecycle)
    handlers: dict[str, RpcHandler] = field(default_factory=dict)
    audio_projector: Any | None = None
    audio_codec_projector: Any | None = None
    omni_decoder_hook: Any | None = None
    seq2seq_model: Any | None = None
    seq2seq_cross_cache: Any | None = None
    seq2seq_self_cache: Any | None = None
    seq2seq_encoder_hidden: Any | None = None
    encoder: Any | None = None
    encoder_tokenize_fn: Callable[[str], Sequence[int]] | None = None
    reranker: Any | None = None
    reranker_tokenize_fn: Callable[[str, str], Sequence[int]] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.lifecycle, LoadLifecycle):
            raise TypeError(f"lifecycle must be LoadLifecycle, got {type(self.lifecycle).__name__}")
        if not isinstance(self.handlers, dict):
            raise TypeError(f"handlers must be dict, got {type(self.handlers).__name__}")
        for cmd, handler in self.handlers.items():
            if not isinstance(cmd, str) or cmd not in ALLOWED_COMMANDS:
                raise ValueError(f"Unsupported worker RPC command: {cmd!r}")
            if not callable(handler):
                raise TypeError(f"worker RPC handler for {cmd!r} must be callable")

    def register(self, command: str, handler: RpcHandler) -> None:
        if not isinstance(command, str):
            raise TypeError(f"worker RPC command must be str, got {type(command).__name__}")
        if command not in ALLOWED_COMMANDS:
            raise ValueError(f"Unsupported worker RPC command: {command}")
        if not callable(handler):
            raise TypeError(f"worker RPC handler for {command!r} must be callable")
        self.handlers[command] = handler

    def attach_audio_projector(self, projector: Any | None) -> None:
        """Attach or clear an ``engine.audio_projectors`` projector for multimodal generate calls."""
        self.audio_projector = projector

    def attach_audio_codec(self, codec_projector: Any | None) -> None:
        """Attach or clear a ``DiscreteAudioCodecProjector`` for discrete RVQ audio token RPC calls."""
        self.audio_codec_projector = codec_projector

    def attach_omni_decoder(self, hook: Any | None) -> None:
        """Attach or clear an ``OmniAudioDecoderHook`` for Omni audio token decoding."""
        self.omni_decoder_hook = hook

    def attach_seq2seq_model(self, model: Any | None) -> None:
        """T3085: Attach or clear an ``engine.seq2seq`` Encoder-Decoder model and reset caches."""
        self.seq2seq_model = model
        self.reset_seq2seq_caches()

    def reset_seq2seq_caches(self) -> None:
        """T3085: Reset Cross-Attention and Self-Attention KV caches for the attached Seq2Seq model."""
        from engine.modelsetup import reset_seq2seq_caches as _reset_caches

        if self.seq2seq_cross_cache is not None:
            _reset_caches(self.seq2seq_cross_cache)
        if self.seq2seq_self_cache is not None:
            _reset_caches(self.seq2seq_self_cache)
        self.seq2seq_encoder_hidden = None

    def encode_seq2seq(self, input_ids: Sequence[int] | np.ndarray) -> tuple[np.ndarray, Any]:
        """T3085: Encode source tokens and allocate fresh Cross-Attention / Self-Attention KV caches."""
        if self.seq2seq_model is None:
            raise RuntimeError("No seq2seq model attached to WorkerRpcController.")
        from engine.seq2seq import SelfAttentionKVCache

        self.reset_seq2seq_caches()
        encoder_hidden = self.seq2seq_model.encode(input_ids)
        self.seq2seq_cross_cache = self.seq2seq_model.build_cross_cache(encoder_hidden)
        self.seq2seq_self_cache = SelfAttentionKVCache()
        self.seq2seq_encoder_hidden = encoder_hidden
        return encoder_hidden, self.seq2seq_cross_cache

    def generate_seq2seq(
        self,
        input_ids: Sequence[int] | np.ndarray | None = None,
        *,
        max_tokens: int = 32,
        lang: str | None = None,
        forced_bos_token_id: int | None = None,
        reuse_cross_cache: bool = False,
    ) -> dict[str, Any]:
        """T3085: Run Seq2Seq encode->decode loop with Cross-Attention KV cache & forced BOS control."""
        if self.seq2seq_model is None:
            raise RuntimeError("No seq2seq model attached to WorkerRpcController.")
        from engine.modelsetup import seq2seq_forced_bos_token_id
        from engine.seq2seq import SelfAttentionKVCache

        cfg = self.seq2seq_model.config
        forced_bos = seq2seq_forced_bos_token_id(cfg, lang=lang, forced_bos_token_id=forced_bos_token_id)

        reused = False
        if (
            reuse_cross_cache
            and input_ids is None
            and self.seq2seq_cross_cache is not None
            and len(self.seq2seq_cross_cache) > 0
        ):
            self.seq2seq_self_cache = SelfAttentionKVCache()
            reused = True
        else:
            if input_ids is None:
                raise ValueError("seq2seq generate requires 'input_ids' when cross-attention cache is empty.")
            self.encode_seq2seq(input_ids)

        token = int(cfg.decoder_start_token_id)
        eos_id = int(cfg.eos_token_id)
        generated: list[int] = []
        for pos in range(max_tokens):
            logits, _ = self.seq2seq_model.decode_step(
                token,
                pos,
                self.seq2seq_cross_cache,
                self.seq2seq_self_cache,
                encoder_hidden=self.seq2seq_encoder_hidden,
            )
            next_token = forced_bos if (pos == 0 and forced_bos is not None) else int(np.argmax(logits))
            if next_token == eos_id:
                break
            generated.append(next_token)
            token = next_token

        return {
            "token_ids": generated,
            "forced_bos_token_id": forced_bos,
            "cross_cache_layers": len(self.seq2seq_cross_cache) if self.seq2seq_cross_cache is not None else 0,
            "reused_cross_cache": reused,
        }
    def attach_encoder(
        self,
        encoder: Any | None,
        *,
        tokenize_fn: Callable[[str], Sequence[int]] | None = None,
    ) -> None:
        """T3092: Attach or clear an ``engine.encoder.BidirectionalEncoder`` for ``embed`` RPC calls."""
        self.encoder = encoder
        self.encoder_tokenize_fn = tokenize_fn

    def attach_reranker(
        self,
        reranker: Any | None,
        *,
        pair_tokenize_fn: Callable[[str, str], Sequence[int]] | None = None,
    ) -> None:
        """T3092: Attach or clear a reranker (CrossEncoderReranker, Qwen3Reranker, or rag_hybrid reranker)."""
        self.reranker = reranker
        self.reranker_tokenize_fn = pair_tokenize_fn

    def build_hybrid_rag_retriever(
        self,
        *,
        max_chunks: int | None = None,
        max_index_bytes: int | None = None,
    ) -> Any:
        """T3092: Build a ``HybridRagRetriever`` wired to the currently attached encoder & reranker."""
        from engine.rag import DEFAULT_MAX_CHUNKS, DEFAULT_MAX_INDEX_BYTES
        from engine.rag_hybrid import HybridRagRetriever

        return HybridRagRetriever.from_encoder_and_reranker(
            encoder=self.encoder,
            reranker=self.reranker,
            tokenize_fn=self.encoder_tokenize_fn,
            pair_tokenize_fn=self.reranker_tokenize_fn,
            max_chunks=DEFAULT_MAX_CHUNKS if max_chunks is None else max_chunks,
            max_index_bytes=DEFAULT_MAX_INDEX_BYTES if max_index_bytes is None else max_index_bytes,
        )

    def project_audio_for_generate(
        self,
        audio_input: Any,
        *,
        text_embeds: Any | None = None,
        insert_index: int | None = None,
        src_sample_rate: int | None = None,
    ) -> Any | None:
        """Project audio features/PCM and optionally concatenate with ``text_embeds``."""
        if self.audio_projector is None:
            return None
        if src_sample_rate is not None:
            audio_embeds = self.audio_projector.encode_pcm(audio_input, src_sample_rate)
        else:
            audio_embeds = self.audio_projector.encode_features(audio_input)
        if text_embeds is None:
            return audio_embeds
        from engine.audio_projectors import concat_audio_text_embeddings

        return concat_audio_text_embeddings(text_embeds, audio_embeds, insert_index=insert_index)

    def project_audio_codec_tokens(
        self,
        audio_tokens: Any,
        *,
        text_embeds: Any | None = None,
        insert_index: int | None = None,
        weights: Sequence[float] | np.ndarray | None = None,
        scale_ratios: Sequence[int] | None = None,
    ) -> Any | None:
        """Project discrete RVQ audio codec tokens via ``audio_codec_projector`` and optionally concat with ``text_embeds``."""
        if self.audio_codec_projector is None:
            return None
        audio_embeds = self.audio_codec_projector.encode_tokens(
            audio_tokens,
            weights=weights,
            scale_ratios=scale_ratios,
        )
        if text_embeds is None:
            return audio_embeds
        from engine.audio_projectors import concat_audio_text_embeddings

        return concat_audio_text_embeddings(text_embeds, audio_embeds, insert_index=insert_index)

    def decode_omni_output(
        self,
        token_ids: Any,
        *,
        return_wav: bool = False,
    ) -> Any | None:
        """Decode Omni LLM output token IDs via the attached ``omni_decoder_hook``."""
        if self.omni_decoder_hook is None:
            return None
        return self.omni_decoder_hook.decode_tokens(token_ids, return_wav=return_wav)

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
                if (
                    not isinstance(raw_ids, np.ndarray)
                    and isinstance(raw_ids, Sequence)
                    and len(raw_ids) > 0
                    and not _is_int_token(raw_ids[0])
                    and attention_mask is None
                    and len({len(row) for row in raw_ids}) > 1
                ):
                    from engine.rag_hybrid import pad_token_id_batch

                    pad_id = int(getattr(getattr(self.encoder, "config", None), "padding_idx", 0))
                    raw_ids, attention_mask = pad_token_id_batch(raw_ids, pad_token_id=pad_id)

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
                    if (
                        not isinstance(raw_pairs, np.ndarray)
                        and isinstance(raw_pairs, Sequence)
                        and len(raw_pairs) > 0
                        and not _is_int_token(raw_pairs[0])
                        and attention_mask is None
                        and len({len(row) for row in raw_pairs}) > 1
                    ):
                        pad_id = int(self.reranker.encoder.config.padding_idx)
                        raw_pairs, attention_mask = pad_token_id_batch(raw_pairs, pad_token_id=pad_id)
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

    def dispatch(self, message: Mapping[str, Any]) -> RpcResponse:
        if not isinstance(message, Mapping):
            return _error_response(f"invalid worker message: expected mapping, got {type(message).__name__}")
        if len(message) > MAX_MESSAGE_KEYS:
            return _error_response(f"worker message exceeds MAX_MESSAGE_KEYS ({MAX_MESSAGE_KEYS})")

        cmd = message.get("type")
        if not isinstance(cmd, str) or cmd not in ALLOWED_COMMANDS:
            snippet = str(cmd)[:MAX_ERROR_TEXT_LEN]
            return _error_response(f"unknown worker command: {snippet!r}")

        if cmd == "stop":
            epoch = self.lifecycle.cancel()
            return {"type": "stopped", "epoch": epoch}

        if cmd == "load":
            if self.seq2seq_cross_cache is not None or self.seq2seq_self_cache is not None:
                self.reset_seq2seq_caches()
            model_id = _sanitize_model_id(message.get("model"))
            epoch = self.lifecycle.begin_load(model_id)
            handler = self.handlers.get("load")
            if handler is None:
                return {"type": "status", "load": epoch, "text": f"queued load {model_id}"}
            return _validate_handler_response(handler(message, epoch), cmd)

        if cmd == "reset":
            if (
                self.seq2seq_model is not None
                or self.seq2seq_cross_cache is not None
                or self.seq2seq_self_cache is not None
            ):
                self.reset_seq2seq_caches()

        if cmd == "generate":
            if self.lifecycle.state != "ready":
                return _error_response(f"cannot generate in state {self.lifecycle.state}")
            param_err = _validate_optional_generate_params(message)
            if param_err is not None:
                return _error_response(param_err)
            epoch = self.lifecycle.epoch
            self.lifecycle.mark_generating(epoch)
            handler = self.handlers.get("generate")
            if handler is None:
                if self.seq2seq_model is not None:
                    try:
                        raw_max = message.get("max_tokens")
                        max_tokens = 32 if raw_max is None else int(raw_max)
                        lang = message.get("lang") if message.get("lang") is not None else message.get("target_lang")
                        result = self.generate_seq2seq(
                            message.get("input_ids"),
                            max_tokens=max_tokens,
                            lang=lang,
                            forced_bos_token_id=message.get("forced_bos_token_id"),
                            reuse_cross_cache=bool(message.get("reuse_cross_cache", False)),
                        )
                        return {"type": "done", "epoch": epoch, **result}
                    except (ValueError, TypeError) as exc:
                        return _error_response(str(exc))
                    finally:
                        self.lifecycle.finish_generating(epoch)
                self.lifecycle.finish_generating(epoch)
                return {"type": "done", "epoch": epoch}
            eff_message: Mapping[str, Any] = message
            if self.seq2seq_model is not None:
                from engine.modelsetup import seq2seq_forced_bos_token_id
                from engine.seq2seq import SelfAttentionKVCache

                try:
                    lang = message.get("lang") if message.get("lang") is not None else message.get("target_lang")
                    resolved_bos = seq2seq_forced_bos_token_id(
                        self.seq2seq_model.config,
                        lang=lang,
                        forced_bos_token_id=message.get("forced_bos_token_id"),
                    )
                    if "input_ids" in message and message["input_ids"] is not None:
                        self.encode_seq2seq(message["input_ids"])
                    elif (
                        message.get("reuse_cross_cache")
                        and self.seq2seq_cross_cache is not None
                        and len(self.seq2seq_cross_cache) > 0
                    ):
                        self.seq2seq_self_cache = SelfAttentionKVCache()
                except (ValueError, TypeError) as exc:
                    self.lifecycle.finish_generating(epoch)
                    return _error_response(str(exc))
                eff_message = {
                    **eff_message,
                    "seq2seq_cross_cache": self.seq2seq_cross_cache,
                    "seq2seq_self_cache": self.seq2seq_self_cache,
                    "forced_bos_token_id": resolved_bos,
                }
            if "audio_embeddings" not in message:
                if "audio_tokens" in message and message["audio_tokens"] is not None:
                    if self.audio_codec_projector is None:
                        self.lifecycle.finish_generating(epoch)
                        return _error_response("no audio codec attached for audio_tokens")
                    try:
                        projected = self.project_audio_codec_tokens(
                            message["audio_tokens"],
                            text_embeds=message.get("text_embeds"),
                            insert_index=message.get("audio_insert_index"),
                            weights=message.get("audio_codec_weights"),
                            scale_ratios=message.get("audio_scale_ratios"),
                        )
                    except (ValueError, TypeError, KeyError) as exc:
                        self.lifecycle.finish_generating(epoch)
                        return _error_response(str(exc))
                    eff_message = {**eff_message, "audio_embeddings": projected}
                elif self.audio_projector is not None:
                    if "audio_pcm" in message and message["audio_pcm"] is not None:
                        sr = message.get("audio_sample_rate")
                        if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
                            self.lifecycle.finish_generating(epoch)
                            return _error_response(f"invalid audio_sample_rate: {sr!r}")
                        projected = self.project_audio_for_generate(
                            message["audio_pcm"],
                            text_embeds=message.get("text_embeds"),
                            insert_index=message.get("audio_insert_index"),
                            src_sample_rate=sr,
                        )
                        eff_message = {**eff_message, "audio_embeddings": projected}
                    elif "audio_features" in message and message["audio_features"] is not None:
                        projected = self.project_audio_for_generate(
                            message["audio_features"],
                            text_embeds=message.get("text_embeds"),
                            insert_index=message.get("audio_insert_index"),
                        )
                        eff_message = {**eff_message, "audio_embeddings": projected}
            try:
                response = _validate_handler_response(handler(eff_message, epoch), cmd)
                if message.get("return_audio") and "omni_audio" not in response:
                    if "audio_codec_tokens" in response:
                        if (
                            self.omni_decoder_hook is not None
                            and getattr(self.omni_decoder_hook, "rvq_codebooks", None) is not None
                        ):
                            response["omni_audio"] = self.omni_decoder_hook.decode_rvq_tokens(
                                response["audio_codec_tokens"],
                                return_wav=bool(message.get("return_wav", False)),
                            )
                        elif self.audio_codec_projector is not None:
                            from engine.audio_projectors import OmniAudioDecodeResult

                            rvq_tokens = response["audio_codec_tokens"]
                            rvq_embs = self.audio_codec_projector.decode_to_embeddings(rvq_tokens)
                            flat_toks = (
                                tuple(int(v) for v in rvq_tokens.ravel())
                                if isinstance(rvq_tokens, np.ndarray)
                                else tuple(int(v) for lvl in rvq_tokens for v in np.asarray(lvl).ravel())
                            )
                            response["omni_audio"] = OmniAudioDecodeResult(
                                codec_tokens=flat_toks,
                                sample_rate=self.audio_codec_projector.spec.sample_rate,
                                waveform=None,
                                wav_bytes=None,
                                backend="engine.audio_codecs",
                                rvq_embeddings=rvq_embs,
                                codec_name=self.audio_codec_projector.spec.name,
                            )
                    elif self.omni_decoder_hook is not None and "token_ids" in response:
                        response["omni_audio"] = self.decode_omni_output(
                            response["token_ids"],
                            return_wav=bool(message.get("return_wav", False)),
                        )
                return response
            finally:
                self.lifecycle.finish_generating(epoch)

        if cmd == "embed":
            embed_err = _validate_embed_params(message)
            if embed_err is not None:
                req_id, _ = _extract_request_id(message)
                return _error_response(embed_err, request_id=req_id)
            handler = self.handlers.get("embed")
            if handler is not None:
                return _validate_handler_response(handler(message, self.lifecycle.epoch), cmd)
            return self._handle_embed(message, self.lifecycle.epoch)

        if cmd == "rerank":
            rerank_err = _validate_rerank_params(message)
            if rerank_err is not None:
                req_id, _ = _extract_request_id(message)
                return _error_response(rerank_err, request_id=req_id)
            handler = self.handlers.get("rerank")
            if handler is not None:
                return _validate_handler_response(handler(message, self.lifecycle.epoch), cmd)
            return self._handle_rerank(message, self.lifecycle.epoch)

        if cmd == "audio_codec":
            ac_err = _validate_audio_codec_params(message)
            if ac_err is not None:
                req_id, _ = _extract_request_id(message)
                return _error_response(ac_err, request_id=req_id)
            handler = self.handlers.get("audio_codec")
            if handler is not None:
                return _validate_handler_response(handler(message, self.lifecycle.epoch), cmd)
            return self._handle_audio_codec(message, self.lifecycle.epoch)

        if cmd == "threads":
            threads_err = _validate_optional_threads_param(message)
            if threads_err is not None:
                return _error_response(threads_err)

        handler = self.handlers.get(cmd)
        if handler is None:
            return {"type": "ack", "command": cmd, "epoch": self.lifecycle.epoch}
        return _validate_handler_response(handler(message, self.lifecycle.epoch), cmd)
