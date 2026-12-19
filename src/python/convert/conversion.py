# The conversion as the page and the build drive it: config.json, the tokenizer and the stream of weights together.
from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Self, cast

import numpy as np
from engine.dtypes import QUANTIZED, dtype_of
from engine.proxy import plain
from numpy.typing import NDArray

from convert.beginning import beginning_and_stops, options_of
from convert.config import check_config, normalize, yarn_attention
from convert.families import family_of
from convert.gguf import gguf_model, gguf_read, rope_freqs_values
from convert.profile import ConversionProfiler
from convert.stream import PIECE, Kept, Stream
from convert.vocabulary import gguf_vocabulary, vocabulary_of


@dataclass(frozen=True)
class QuickSelfCheckResult:
    """T1596: Structured diagnostic result of a post-conversion 1-token forward self-check."""

    ok: bool
    token_id: int
    vocab_size: int
    nan_count: int
    inf_count: int
    min_logit: float | None
    max_logit: float | None
    elapsed_ms: float
    error: str | None = None
    skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "token_id": self.token_id,
            "vocab_size": self.vocab_size,
            "nan_count": self.nan_count,
            "inf_count": self.inf_count,
            "min_logit": self.min_logit,
            "max_logit": self.max_logit,
            "elapsed_ms": self.elapsed_ms,
            "error": self.error,
            "skipped_reason": self.skipped_reason,
        }


def run_quick_self_check(
    checkpoint: bytes | bytearray | memoryview[Any] | None,
    tokenizer: bytes | bytearray | memoryview[Any],
    options: Mapping[str, Any] | None = None,
    *,
    token_id: int | None = None,
    clock: Callable[[], float] | None = None,
) -> QuickSelfCheckResult:
    """T1596: Run a lightweight 1-token forward pass on a converted checkpoint to verify finite logits.

    Returns a structured `QuickSelfCheckResult` reporting NaN/Inf counts, logit range, and timing.
    """
    if token_id is not None and (isinstance(cast(object, token_id), bool) or not isinstance(cast(object, token_id), int) or token_id < 0):
        raise ValueError(f"token_id must be a non-negative integer or None, got {token_id!r}")
    if clock is not None and not callable(clock):
        raise TypeError(f"clock must be callable, got {type(clock).__name__}")

    timer = clock or time.perf_counter
    t0 = timer()

    if checkpoint is None:
        return QuickSelfCheckResult(
            ok=False,
            token_id=0 if token_id is None else token_id,
            vocab_size=0,
            nan_count=0,
            inf_count=0,
            min_logit=None,
            max_logit=None,
            elapsed_ms=max(0.0, (timer() - t0) * 1000.0),
            error=None,
            skipped_reason="checkpoint buffer unavailable (external sink mode)",
        )

    opts: dict[str, Any] = dict(options) if options is not None else {}
    bos_candidate = opts.get("bos")
    llama_options: dict[str, Any] = {key: value for key, value in opts.items() if key != "template"}
    llama_options.setdefault("kernels", None)

    effective_token = 0 if token_id is None else token_id
    vocab_size = 0
    try:
        import engine.model as _model_mod

        _model_m: Any = _model_mod
        model: Any = _model_m.Llama(bytes(checkpoint), bytes(tokenizer), **llama_options)
        vocab_size = int(getattr(model, "vocab_size", 0))
        if token_id is None:
            if (
                isinstance(bos_candidate, int)
                and not isinstance(bos_candidate, bool)
                and 0 <= bos_candidate < vocab_size
            ):
                effective_token = bos_candidate
            else:
                effective_token = 0
        elif vocab_size > 0 and token_id >= vocab_size:
            return QuickSelfCheckResult(
                ok=False,
                token_id=token_id,
                vocab_size=vocab_size,
                nan_count=0,
                inf_count=0,
                min_logit=None,
                max_logit=None,
                elapsed_ms=max(0.0, (timer() - t0) * 1000.0),
                error=f"token_id {token_id} out of range for vocab_size={vocab_size}",
            )

        try:
            logits = np.asarray(model.forward(effective_token, 0), dtype=np.float64).reshape(-1)
        except ValueError as forward_exc:
            if "non-finite" not in str(forward_exc).lower():
                raise
            nan_count = 0
            inf_count = 0
            emb_table = getattr(model, "token_embedding_table", None)
            if isinstance(emb_table, np.ndarray):
                emb_arr = cast(NDArray[Any], emb_table)
                if emb_arr.ndim >= 1 and 0 <= effective_token < emb_arr.shape[0]:
                    emb_row = np.asarray(emb_arr[effective_token], dtype=np.float64).reshape(-1)
                    nan_count = int(np.isnan(emb_row).sum())
                    inf_count = int(np.isinf(emb_row).sum())
            if nan_count == 0 and inf_count == 0:
                if "inf" in str(forward_exc).lower() and "nan" not in str(forward_exc).lower():
                    inf_count = 1
                else:
                    nan_count = 1
            return QuickSelfCheckResult(
                ok=False,
                token_id=effective_token,
                vocab_size=vocab_size,
                nan_count=nan_count,
                inf_count=inf_count,
                min_logit=None,
                max_logit=None,
                elapsed_ms=max(0.0, (timer() - t0) * 1000.0),
                error=f"non-finite logits detected in 1-token forward (nan={nan_count}, inf={inf_count}): {forward_exc}",
            )
        if vocab_size <= 0:
            vocab_size = int(logits.size)
        nan_count = int(np.isnan(logits).sum())
        inf_count = int(np.isinf(logits).sum())
        finite_mask = np.isfinite(logits)
        min_logit = float(logits[finite_mask].min()) if bool(finite_mask.any()) else None
        max_logit = float(logits[finite_mask].max()) if bool(finite_mask.any()) else None

        error: str | None = None
        if logits.size == 0:
            error = "1-token forward returned empty logits"
        elif nan_count > 0 or inf_count > 0:
            error = f"non-finite logits detected in 1-token forward (nan={nan_count}, inf={inf_count})"

        return QuickSelfCheckResult(
            ok=error is None,
            token_id=effective_token,
            vocab_size=vocab_size,
            nan_count=nan_count,
            inf_count=inf_count,
            min_logit=min_logit,
            max_logit=max_logit,
            elapsed_ms=max(0.0, (timer() - t0) * 1000.0),
            error=error,
        )
    except Exception as exc:
        return QuickSelfCheckResult(
            ok=False,
            token_id=effective_token,
            vocab_size=vocab_size,
            nan_count=0,
            inf_count=0,
            min_logit=None,
            max_logit=None,
            elapsed_ms=max(0.0, (timer() - t0) * 1000.0),
            error=f"{type(exc).__name__}: {exc}",
        )


class Conversion:
    base: int
    """A Hugging Face model converted inside the page, from the visitor's disk or from huggingface.co.

    header: the JSON at the beginning of model.safetensors (text), base: where its tensors begin, config: the text of
    config.json, tokenizer: the bytes of tokenizer.json or of a sentencepiece model. Then feed() the bytes of the
    file in order, beginning at start, and finish(). checkpoint, tokenizer and options are what Llama() takes.
    blocks (T363.3): the tensors a GGUF holds in llama.cpp's blocks stay the bytes they are (convert/stream.py's Kept),
    and dtype is how the others are stored.
    last (T257): no other tokenizer of the model is left to try. Without it a tokenizer.json that writes out a
    sentencepiece model with its dummy prefix is put off (convert.tokenizer's Later), for the model's own file to be
    read where there is one. piece: see Stream (a test's smaller pieces, T640.11).
    profile / profile_out (T1585): optional per-tensor conversion profiler (zero overhead when disabled) and optional
    JSON summary output path or writable text stream populated on finish().
    self_check / self_check_token_id / self_check_strict (T1596): optional post-conversion 1-token forward sanity
    check verifying zero NaN/Inf logits (zero overhead when disabled).
    """

    def __init__(self, header: str, base: int, config: str, tokenizer: Any, tokenizer_name: str, dtype: Any = "int8", max_seq_len: int = 4096, start: int = 0,
                 tokenizer_config: Any = None, sink: Any = None, quantize_rows: Any = None, chat_template: str | None = None, readers: Mapping[str, Any] | None = None, blocks: bool = False,
                 last: bool = True, piece: int = PIECE, resume: Mapping[str, Any] | None = None, profile: bool | ConversionProfiler = False, profile_out: Any = None, profile_clock: Callable[[], float] | None = None,
                 self_check: bool = False, self_check_token_id: int | None = None, self_check_strict: bool = False) -> None:
        try:
            loaded_cfg = json.loads(config)
        except ValueError:
            raise ValueError("config.json is not JSON.") from None
        if not isinstance(loaded_cfg, dict):
            raise ValueError("config.json is not the configuration of a model.")
        # GPT-2 spells its config differently: from here on it has the names the rest of the file uses
        self.config: dict[str, Any] = normalize(cast(dict[str, Any], loaded_cfg))
        check_config(self.config)
        if not callable(dtype):
            dtype_of(dtype)
        try:
            parsed_header: dict[str, Any] = json.loads(header)
        except ValueError:
            raise ValueError("This is not a safetensors file.") from None
        tok_bytes = bytes(plain(tokenizer))
        vocabulary = vocabulary_of(tok_bytes, tokenizer_name, self.config["vocab_size"], tokenizer_config, last)
        self.start(parsed_header, base, vocabulary, dtype, max_seq_len, start, sink, quantize_rows, chat_template, readers,
                   blocks, piece=piece, resume=resume, profile=profile, profile_out=profile_out,
                   profile_clock=profile_clock, self_check=self_check, self_check_token_id=self_check_token_id,
                   self_check_strict=self_check_strict)

    @classmethod
    def from_gguf(cls, head: Any, dtype: Any = "int8", max_seq_len: int = 4096, sink: Any = None, quantize_rows: Any = None, readers: Mapping[str, Any] | None = None, blocks: bool = False,
                  piece: int = PIECE, resume: Mapping[str, Any] | None = None, profile: bool | ConversionProfiler = False, profile_out: Any = None, profile_clock: Callable[[], float] | None = None,
                  self_check: bool = False, self_check_token_id: int | None = None, self_check_strict: bool = False) -> Self:
        """The same from a GGUF file (T74): head is its beginning, as far as the tensors' data (Incomplete when it
        is not). Then feed() the file from self.base on. No config.json and no tokenizer: the GGUF has both."""
        metadata, tensors, base = gguf_read(head)
        table = rope_freqs_values(head, tensors, base, metadata)
        return cls.from_gguf_parts(metadata, tensors, base, dtype=dtype, max_seq_len=max_seq_len, sink=sink,
                                   quantize_rows=quantize_rows, readers=readers, blocks=blocks, piece=piece,
                                   resume=resume, table=table, profile=profile, profile_out=profile_out,
                                   profile_clock=profile_clock, self_check=self_check,
                                   self_check_token_id=self_check_token_id, self_check_strict=self_check_strict)

    @classmethod
    def from_gguf_parts(cls, metadata: Mapping[str, Any], tensors: Mapping[str, Any], base: int, dtype: Any = "int8", max_seq_len: int = 4096, sink: Any = None, quantize_rows: Any = None,
                        readers: Mapping[str, Any] | None = None, blocks: bool = False, piece: int = PIECE, resume: Mapping[str, Any] | None = None, table: Any = None, profile: bool | ConversionProfiler = False,
                        profile_out: Any = None, profile_clock: Callable[[], float] | None = None, self_check: bool = False, self_check_token_id: int | None = None,
                        self_check_strict: bool = False) -> Self:
        """T841.2: construct a GGUF Conversion from parsed (metadata, tensors, base), supporting split GGUF shards."""
        header, config = gguf_model(metadata, tensors, base, table=table)
        # T259: a yarn's attn_factor (llama.cpp's rope.scaling.attn_factor) made the attention_factor the engine reads:
        # the rest of this config stays as the GGUF spells it, which the options carry. One config, not a copy: the
        # BOS nobody named is taken out of it below (the review of T259: a copy kept the guessed 1 as a stop token)
        config = yarn_attention(config)
        self = cls.__new__(cls)
        self.config = config
        check_config(normalize(config))  # a GPT-2's is in config.json's own spelling (T136's third stage)
        # the review of T203: every text begins with the BOS, and the answer stops at it and at the EOS
        # (beginning_and_stops()). A GGUF that names none would have tokens 1 and 2 there, '"' and '#' of a byte-level
        # BPE vocabulary: unsloth's Qwen3 GGUFs name no BOS, and every answer ended at its first lone '"'. The list
        # takes those with their original's config.json (gguf_weights), whose BOS is the original's
        nameless = "This GGUF names no {} token, which the engine needs: open it with its original's vocabulary and config.json."
        if not isinstance(metadata.get("tokenizer.ggml.eos_token_id"), int):
            raise ValueError(nameless.format("EOS"))
        # T505.2: a GGUF that names no BOS is one whose texts llama.cpp begins with none (unsloth's Qwen3.5: no
        # bos_token_id, no add_bos_token), and every text of its chat template begins with the template's own token.
        # Where the template is read and begins with a token, that token is what the engine begins with
        # (convert/beginning.py's turn_head(), T264) and the BOS nobody named is neither written nor stopped at;
        # anywhere else it is refused as it was
        named = isinstance(metadata.get("tokenizer.ggml.bos_token_id"), int)
        if not named:
            del config["bos_token_id"]
        if not callable(dtype):
            dtype_of(dtype)
        vocabulary = gguf_vocabulary(metadata, config["vocab_size"])
        self.base = base
        self.start(header, base, vocabulary, dtype, max_seq_len, base, sink, quantize_rows, readers=readers,
                   blocks=blocks, headless=None if named else nameless.format("BOS"), piece=piece, resume=resume,
                   profile=profile, profile_out=profile_out, profile_clock=profile_clock, self_check=self_check,
                   self_check_token_id=self_check_token_id, self_check_strict=self_check_strict)
        return self

    def start(self, header: Mapping[str, Any], base: int, vocabulary: Any, dtype: Any, max_seq_len: int, start: int, sink: Any = None, quantize_rows: Any = None,
              chat_template: str | None = None, readers: Mapping[str, Any] | None = None, blocks: bool = False, headless: str | None = None, piece: int = PIECE, resume: Mapping[str, Any] | None = None,
              profile: bool | ConversionProfiler = False, profile_out: Any = None, profile_clock: Callable[[], float] | None = None, self_check: bool = False, self_check_token_id: int | None = None,
              self_check_strict: bool = False) -> None:
        """vocabulary: convert/vocabulary.py's Vocabulary. sink and quantize_rows: see Writer, readers: see Stream.
        checkpoint is None with a sink: the bytes went there. chat_template: the text of chat_template.jinja, where
        there is one (T127). headless (T505.2): what to refuse a model with whose template begins with no token of
        its own (a GGUF that names no BOS: nothing else says what its texts begin with)."""
        self.tokenizer: bytes = vocabulary.tokenizer
        # how a text begins and where an answer stops, before the weights' memory is asked for: what is refused there
        # is refused before the sink is opened (T505.2, T509)
        beginning = beginning_and_stops(self.config, vocabulary, chat_template, headless)
        # a context longer than max_seq_len is cut: the RoPE tables and the scratch of the attention grow with it
        self.stream: Stream = (Kept if blocks else Stream)(header, int(base), self.config, dtype, int(max_seq_len),
                                                   start=int(start), sink=sink, quantize_rows=quantize_rows,
                                                   readers=readers, piece=piece, stops=beginning.stop_tokens)
        self.profiler: ConversionProfiler | None = None
        self._profile_out = profile_out
        if profile or profile_out is not None:
            self.profiler = (
                profile
                if isinstance(profile, ConversionProfiler)
                else ConversionProfiler(clock=profile_clock or time.perf_counter)
            )
            self.profiler.attach(self.stream)
        self._self_check = bool(self_check)
        self._self_check_token_id = self_check_token_id
        self._self_check_strict = bool(self_check_strict)
        self.self_check_result: QuickSelfCheckResult | None = None
        if resume is not None:
            self.stream.resume(
                resume["step"],
                resume["begin"],
                resume["done"],
                total=resume.get("total"),
                bytes=resume.get("bytes"),
            )
        self.options: dict[str, Any] = options_of(self.stream.form, self.stream.dtype, self.config, vocabulary, beginning)
        self.checkpoint: Any = self.stream.out

    def profile_summary(self, *, top_k: int | None = None) -> dict[str, Any] | None:
        """T1585: per-tensor conversion profiling summary dict, or None when profiling is disabled."""
        if self.profiler is None:
            return None
        return self.profiler.summary(top_k=top_k, model_dtype=str(self.stream.dtype))

    def profile_json(self, *, indent: int = 2, top_k: int | None = None) -> str | None:
        """T1585: per-tensor conversion profiling summary as formatted JSON, or None when disabled."""
        if self.profiler is None:
            return None
        return self.profiler.to_json(indent=indent, top_k=top_k, model_dtype=str(self.stream.dtype))

    def quick_self_check(
        self,
        *,
        token_id: int | None = None,
        clock: Callable[[], float] | None = None,
    ) -> QuickSelfCheckResult:
        """T1596: Execute a 1-token forward sanity check against the converted checkpoint."""
        result = run_quick_self_check(
            self.checkpoint,
            self.tokenizer,
            self.options,
            token_id=self._self_check_token_id if token_id is None else token_id,
            clock=clock,
        )
        self.self_check_result = result
        return result

    @property
    def longest(self) -> int:
        """T326: the longest context the checkpoint may be read at with nothing of it changed but its header's seq_len
        (the worker keeps this beside the file it keeps, src/runtime/kept.ts, and sets the header to the context a load
        asks for): the model's own (max_position_embeddings, as the converter cuts it), where no row of the file is as
        long as the context; the header's own where one is: a float32 or float16 file's RoPE tables, a table of
        learned positions (a quantized file leaves the RoPE tables out, the engine makes them of the header)."""
        if self.stream.dtype not in QUANTIZED or family_of(self.stream.config).fixed_context:
            return self.stream.header[6]
        return int(self.stream.config["max_position_embeddings"])

    @property
    def widened(self) -> dict[str, str]:
        """T385: the stored types that have a kernel's reader, each as it was read so far ("kernel" or "NumPy")"""
        return dict(self.stream.widened)

    @property
    def state(self) -> dict[str, int]:
        """T137: last completed tensor boundary for conversion resume."""
        return self.stream.state

    def feed(self, data: Any) -> float:
        done, total = self.stream.feed(data)
        return done / total

    def finish(self) -> None:
        self.stream.finish()
        if self.profiler is not None and self._profile_out is not None:
            self.profiler.write_json(self._profile_out, model_dtype=str(self.stream.dtype))
        if self._self_check:
            result = self.quick_self_check(token_id=self._self_check_token_id)
            if self._self_check_strict and not result.ok:
                reason = result.error or result.skipped_reason or "unknown self-check failure"
                raise ValueError(f"Post-conversion quick self-check failed: {reason}")
