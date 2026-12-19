"""T971.3, T1685, T3092: Canonical Python RPC controller for src/runtime/worker.ts.

Routes incoming ToWorker messages, validates command shapes, enforces
load/generation epoch guards, dispatches encoder embedding and reranker
requests, and emits structured FromWorker response plans.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from engine.worker_rpc_handlers import WorkerRpcMediaMixin
from engine.worker_rpc_validation import (
    ALLOWED_AUDIO_CODEC_ACTIONS,
    ALLOWED_COMMANDS,
    ALLOWED_POOLING_MODES,
    ALLOWED_RERANK_MODES,
    MAX_EMBED_BATCH,
    MAX_ERROR_TEXT_LEN,
    MAX_MESSAGE_KEYS,
    MAX_MODEL_ID_LEN,
    MAX_RERANK_CANDIDATES,
    MAX_THREADS,
    RpcHandler,
    RpcResponse,
    empty_handlers,
    error_response,
    extract_request_id,
    sanitize_model_id,
    validate_audio_codec_params,
    validate_embed_params,
    validate_handler_response,
    validate_optional_generate_params,
    validate_optional_threads_param,
    validate_rerank_params,
)
from engine.worker_state import LoadLifecycle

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


@dataclass
class WorkerRpcController(WorkerRpcMediaMixin):
    """Deterministic Worker RPC dispatcher backed by LoadLifecycle."""

    lifecycle: LoadLifecycle = field(default_factory=LoadLifecycle)
    handlers: dict[str, RpcHandler] = field(default_factory=empty_handlers)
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
        lifecycle_obj = cast(object, self.lifecycle)
        if not isinstance(lifecycle_obj, LoadLifecycle):
            raise TypeError(f"lifecycle must be LoadLifecycle, got {type(self.lifecycle).__name__}")
        handlers_obj = cast(object, self.handlers)
        if not isinstance(handlers_obj, dict):
            raise TypeError(f"handlers must be dict, got {type(self.handlers).__name__}")
        for cmd, handler in self.handlers.items():
            cmd_obj = cast(object, cmd)
            if not isinstance(cmd_obj, str) or cmd not in ALLOWED_COMMANDS:
                raise ValueError(f"Unsupported worker RPC command: {cmd!r}")
            if not callable(handler):
                raise TypeError(f"worker RPC handler for {cmd!r} must be callable")

    def register(self, command: str, handler: RpcHandler) -> None:
        cmd_obj = cast(object, command)
        if not isinstance(cmd_obj, str):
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

    def encode_seq2seq(self, input_ids: Sequence[int] | NDArray[Any]) -> tuple[NDArray[Any], Any]:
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
        input_ids: Sequence[int] | NDArray[Any] | None = None,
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
        weights: Sequence[float] | NDArray[Any] | None = None,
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

    def _prepare_generate_seq2seq(
        self,
        message: Mapping[str, Any],
        eff_message: Mapping[str, Any],
    ) -> tuple[Mapping[str, Any], str | None]:
        if self.seq2seq_model is None:
            return eff_message, None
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
            return eff_message, str(exc)
        return {
            **eff_message,
            "seq2seq_cross_cache": self.seq2seq_cross_cache,
            "seq2seq_self_cache": self.seq2seq_self_cache,
            "forced_bos_token_id": resolved_bos,
        }, None

    def _prepare_generate_audio(
        self,
        message: Mapping[str, Any],
        eff_message: Mapping[str, Any],
    ) -> tuple[Mapping[str, Any], str | None]:
        if "audio_embeddings" in message:
            return eff_message, None
        if "audio_tokens" in message and message["audio_tokens"] is not None:
            if self.audio_codec_projector is None:
                return eff_message, "no audio codec attached for audio_tokens"
            try:
                projected = self.project_audio_codec_tokens(
                    message["audio_tokens"],
                    text_embeds=message.get("text_embeds"),
                    insert_index=message.get("audio_insert_index"),
                    weights=message.get("audio_codec_weights"),
                    scale_ratios=message.get("audio_scale_ratios"),
                )
            except (ValueError, TypeError, KeyError) as exc:
                return eff_message, str(exc)
            return {**eff_message, "audio_embeddings": projected}, None
        if self.audio_projector is None:
            return eff_message, None
        if "audio_pcm" in message and message["audio_pcm"] is not None:
            sr = message.get("audio_sample_rate")
            if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
                return eff_message, f"invalid audio_sample_rate: {sr!r}"
            projected = self.project_audio_for_generate(
                message["audio_pcm"],
                text_embeds=message.get("text_embeds"),
                insert_index=message.get("audio_insert_index"),
                src_sample_rate=sr,
            )
            return {**eff_message, "audio_embeddings": projected}, None
        if "audio_features" in message and message["audio_features"] is not None:
            projected = self.project_audio_for_generate(
                message["audio_features"],
                text_embeds=message.get("text_embeds"),
                insert_index=message.get("audio_insert_index"),
            )
            return {**eff_message, "audio_embeddings": projected}, None
        return eff_message, None

    def _attach_generate_omni_audio(self, message: Mapping[str, Any], response: RpcResponse) -> None:
        if not message.get("return_audio") or "omni_audio" in response:
            return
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

                rvq_tokens: Any = response["audio_codec_tokens"]
                rvq_embs = self.audio_codec_projector.decode_to_embeddings(rvq_tokens)
                if hasattr(rvq_tokens, "ravel"):
                    flat_raw: list[Any] = rvq_tokens.ravel().tolist()
                    flat_toks: tuple[int, ...] = tuple(int(v) for v in flat_raw)
                else:
                    flat_toks = tuple(int(v) for lvl in rvq_tokens for v in np.asarray(lvl).ravel().tolist())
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

    def _dispatch_generate(self, message: Mapping[str, Any]) -> RpcResponse:
        if self.lifecycle.state != "ready":
            return error_response(f"cannot generate in state {self.lifecycle.state}")
        param_err = validate_optional_generate_params(message)
        if param_err is not None:
            return error_response(param_err)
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
                    return error_response(str(exc))
                finally:
                    self.lifecycle.finish_generating(epoch)
            self.lifecycle.finish_generating(epoch)
            return {"type": "done", "epoch": epoch}

        eff_message, prep_err = self._prepare_generate_seq2seq(message, message)
        if prep_err is not None:
            self.lifecycle.finish_generating(epoch)
            return error_response(prep_err)
        eff_message, audio_err = self._prepare_generate_audio(message, eff_message)
        if audio_err is not None:
            self.lifecycle.finish_generating(epoch)
            return error_response(audio_err)
        try:
            response = validate_handler_response(handler(eff_message, epoch), "generate")
            self._attach_generate_omni_audio(message, response)
            return response
        finally:
            self.lifecycle.finish_generating(epoch)

    def _dispatch_validated_command(
        self,
        cmd: str,
        message: Mapping[str, Any],
        validator: Callable[[Mapping[str, Any]], str | None],
        fallback: Callable[[Mapping[str, Any], int], RpcResponse],
    ) -> RpcResponse:
        err = validator(message)
        if err is not None:
            req_id, _ = extract_request_id(message)
            return error_response(err, request_id=req_id)
        handler = self.handlers.get(cmd)
        if handler is not None:
            return validate_handler_response(handler(message, self.lifecycle.epoch), cmd)
        return fallback(message, self.lifecycle.epoch)

    def dispatch(self, message: Mapping[str, Any]) -> RpcResponse:
        msg_obj = cast(object, message)
        if not isinstance(msg_obj, Mapping):
            return error_response(f"invalid worker message: expected mapping, got {type(message).__name__}")
        if len(message) > MAX_MESSAGE_KEYS:
            return error_response(f"worker message exceeds MAX_MESSAGE_KEYS ({MAX_MESSAGE_KEYS})")

        cmd = message.get("type")
        if not isinstance(cmd, str) or cmd not in ALLOWED_COMMANDS:
            snippet = str(cmd)[:MAX_ERROR_TEXT_LEN]
            return error_response(f"unknown worker command: {snippet!r}")

        if cmd == "stop":
            return {"type": "stopped", "epoch": self.lifecycle.cancel()}

        if cmd == "load":
            if self.seq2seq_cross_cache is not None or self.seq2seq_self_cache is not None:
                self.reset_seq2seq_caches()
            model_id = sanitize_model_id(message.get("model"))
            epoch = self.lifecycle.begin_load(model_id)
            handler = self.handlers.get("load")
            if handler is None:
                return {"type": "status", "load": epoch, "text": f"queued load {model_id}"}
            return validate_handler_response(handler(message, epoch), cmd)

        if cmd == "reset" and (
            self.seq2seq_model is not None
            or self.seq2seq_cross_cache is not None
            or self.seq2seq_self_cache is not None
        ):
            self.reset_seq2seq_caches()

        if cmd == "generate":
            return self._dispatch_generate(message)

        validated_cmds: dict[str, tuple[Callable[[Mapping[str, Any]], str | None], Callable[[Mapping[str, Any], int], RpcResponse]]] = {
            "embed": (validate_embed_params, self._handle_embed),
            "rerank": (validate_rerank_params, self._handle_rerank),
            "audio_codec": (validate_audio_codec_params, self._handle_audio_codec),
        }
        if cmd in validated_cmds:
            validator, fallback = validated_cmds[cmd]
            return self._dispatch_validated_command(cmd, message, validator, fallback)

        if cmd == "threads":
            threads_err = validate_optional_threads_param(message)
            if threads_err is not None:
                return error_response(threads_err)

        handler = self.handlers.get(cmd)
        if handler is None:
            return {"type": "ack", "command": cmd, "epoch": self.lifecycle.epoch}
        return validate_handler_response(handler(message, self.lifecycle.epoch), cmd)
