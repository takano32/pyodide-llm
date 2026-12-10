"""Public Python API facade for pyodide-llm (T917).

Designed for clean 3-line usage in CPython, Pyodide, and JupyterLite:
    import pyodide_llm
    model = pyodide_llm.load("model.bin", "tokenizer.bin")
    print(model.generate("Once upon a time", max_tokens=32))
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from engine.decide import evaluate_decision
from engine.generation import generate as _engine_generate
from engine.grammar import JsonSchemaGrammar, SchemaError, VocabIndex, allowed_token_mask
from engine.marian import read_marian, read_shortlist
from engine.model import Llama
from engine.sampler import NumpySampler, Sampling
from engine.tokenizer import Tokenizer
from engine.translation import Translator as _EngineTranslator

BytesLike = bytes | bytearray | memoryview
PathOrBytes = str | os.PathLike[str] | BytesLike


def _read_bytes(source: PathOrBytes, *, label: str) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, memoryview):
        return source.tobytes()
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"{label} file not found: {path}")
        return path.read_bytes()
    raise TypeError(f"{label} must be a file path or bytes-like object, got {type(source).__name__}")


class Model:
    """High-level wrapper around an engine Llama (or compatible) model."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @property
    def inner(self) -> Any:
        """Return the underlying engine model object."""
        return self._inner

    @property
    def tokenizer(self) -> Any:
        """Return the underlying model tokenizer."""
        return getattr(self._inner, "tokenizer", None)

    @classmethod
    def load(
        cls,
        checkpoint: PathOrBytes | Any,
        tokenizer: PathOrBytes | None = None,
        **options: Any,
    ) -> Model:
        """Load a model from checkpoint/tokenizer paths or bytes, or wrap an existing model object."""
        if isinstance(checkpoint, cls):
            return checkpoint
        if not isinstance(checkpoint, (str, os.PathLike, bytes, bytearray, memoryview)):
            if hasattr(checkpoint, "forward") or hasattr(checkpoint, "generate"):
                return cls(checkpoint)
            raise TypeError(
                f"checkpoint must be a path, bytes-like object, or model instance, got {type(checkpoint).__name__}"
            )
        if tokenizer is None:
            raise ValueError("tokenizer path or bytes must be provided when loading a checkpoint")
        ckpt_bytes = _read_bytes(checkpoint, label="checkpoint")
        tok_bytes = _read_bytes(tokenizer, label="tokenizer")
        return cls(Llama(ckpt_bytes, tok_bytes, **options))

    def stream(
        self,
        prompt: str = "",
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        topp: float = 0.9,
        repetition_penalty: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        seed: int | None = None,
        echo: bool = False,
        json_schema: dict[str, Any] | None = None,
        **extra: Any,
    ) -> Iterator[str]:
        """Yield generated text chunks token-by-token.

        When json_schema is provided, applies JSON Schema constrained logit masking
        via engine.grammar + engine.sampler and yields the constrained JSON chunks.
        """
        if json_schema is not None:
            result = evaluate_decision(
                self._inner,
                {"state": prompt, "questions": []},
                head_kind="grammar",
                enforce_schema=True,
                json_schema=json_schema,
                sampling=Sampling(
                    temperature=temperature,
                    topp=topp,
                    repetition_penalty=repetition_penalty,
                    top_k=top_k,
                    min_p=min_p,
                    presence_penalty=presence_penalty,
                ),
                max_tokens=max_tokens,
            )
            text = str(result.get("text", ""))
            if text:
                yield text
            return

        gen = _engine_generate(
            self._inner,
            prompt,
            steps=max_tokens,
            seed=seed,
            echo=echo,
            temperature=temperature,
            topp=topp,
            repetition_penalty=repetition_penalty,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            **extra,
        )
        for chunk in gen:
            yield str(chunk)

    def generate(
        self,
        prompt: str = "",
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        topp: float = 0.9,
        repetition_penalty: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        seed: int | None = None,
        echo: bool = False,
        json_schema: dict[str, Any] | None = None,
        **extra: Any,
    ) -> str:
        """Generate a complete string response for prompt."""
        return "".join(
            self.stream(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                topp=topp,
                repetition_penalty=repetition_penalty,
                top_k=top_k,
                min_p=min_p,
                presence_penalty=presence_penalty,
                seed=seed,
                echo=echo,
                json_schema=json_schema,
                **extra,
            )
        )

    def decide(
        self,
        record: dict[str, Any],
        *,
        head_kind: str = "grammar",
        enforce_schema: bool = True,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        fallback_unconstrained: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run structured decision evaluation on record (grammar constrained, joint, or pointer head)."""
        return evaluate_decision(
            self._inner,
            record,
            head_kind=head_kind,
            temperature=temperature,
            enforce_schema=enforce_schema,
            json_schema=json_schema,
            max_tokens=max_tokens,
            fallback_unconstrained=fallback_unconstrained,
            **kwargs,
        )


class TranslatorSession:
    """High-level wrapper around engine.translation.Translator."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @property
    def inner(self) -> Any:
        return self._inner

    @classmethod
    def load(
        cls,
        model_data: PathOrBytes | Any,
        source_vocab: PathOrBytes | Tokenizer | None = None,
        target_vocab: PathOrBytes | Tokenizer | None = None,
        *,
        shortlist: PathOrBytes | None = None,
        kernels: Any = None,
    ) -> TranslatorSession:
        """Load a Marian translation model or wrap an existing Translator instance."""
        if isinstance(model_data, cls):
            return model_data
        if callable(getattr(model_data, "translate", None)):
            return cls(model_data)
        if source_vocab is None or target_vocab is None:
            raise ValueError("source_vocab and target_vocab are required when loading Marian bytes")
        marian = read_marian(_read_bytes(model_data, label="model_data"))
        dims = marian.config.get("dim-vocabs") if isinstance(marian.config, dict) else None
        src_size = int(dims[0]) if isinstance(dims, list) and len(dims) >= 1 else 32000
        tgt_size = int(dims[1]) if isinstance(dims, list) and len(dims) >= 2 else src_size
        src_tok = (
            source_vocab
            if isinstance(source_vocab, Tokenizer)
            else Tokenizer(_read_bytes(source_vocab, label="source_vocab"), src_size)
        )
        tgt_tok = (
            target_vocab
            if isinstance(target_vocab, Tokenizer)
            else Tokenizer(_read_bytes(target_vocab, label="target_vocab"), tgt_size)
        )
        sl = read_shortlist(_read_bytes(shortlist, label="shortlist")) if shortlist is not None else None
        return cls(_EngineTranslator(marian, src_tok, tgt_tok, kernels=kernels, shortlist=sl))

    def translate(self, text: str, **kwargs: Any) -> str:
        """Translate text using the underlying translator."""
        return str(self._inner.translate(text, **kwargs) if kwargs else self._inner.translate(text))


def load(
    checkpoint: PathOrBytes | Any,
    tokenizer: PathOrBytes | None = None,
    **options: Any,
) -> Model:
    """Load a pyodide-llm Model from paths, bytes, or an existing engine model."""
    return Model.load(checkpoint, tokenizer, **options)


def load_translator(
    model_data: PathOrBytes | Any,
    source_vocab: PathOrBytes | Tokenizer | None = None,
    target_vocab: PathOrBytes | Tokenizer | None = None,
    *,
    shortlist: PathOrBytes | None = None,
    kernels: Any = None,
) -> TranslatorSession:
    """Load a TranslatorSession from Marian bytes/paths or wrap an existing Translator."""
    return TranslatorSession.load(
        model_data,
        source_vocab,
        target_vocab,
        shortlist=shortlist,
        kernels=kernels,
    )


def stream(model: Model | Any, prompt: str = "", **kwargs: Any) -> Iterator[str]:
    """Stream generated text chunks from a Model or compatible engine model."""
    wrapped = model if isinstance(model, Model) else Model(model)
    return wrapped.stream(prompt, **kwargs)


def generate(model: Model | Any, prompt: str = "", **kwargs: Any) -> str:
    """Generate text from a Model or compatible engine model."""
    wrapped = model if isinstance(model, Model) else Model(model)
    return wrapped.generate(prompt, **kwargs)


def translate(translator: TranslatorSession | Any, text: str) -> str:
    """Translate text using a TranslatorSession or compatible translator."""
    wrapped = translator if isinstance(translator, TranslatorSession) else TranslatorSession.load(translator)
    return wrapped.translate(text)


def decide(model: Model | Any, record: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Evaluate a structured decision record using a Model or compatible engine model."""
    wrapped = model if isinstance(model, Model) else Model(model)
    return wrapped.decide(record, **kwargs)


__all__ = [
    "JsonSchemaGrammar",
    "Model",
    "NumpySampler",
    "Sampling",
    "SchemaError",
    "TranslatorSession",
    "VocabIndex",
    "allowed_token_mask",
    "decide",
    "generate",
    "load",
    "load_translator",
    "stream",
    "translate",
]
