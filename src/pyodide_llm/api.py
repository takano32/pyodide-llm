"""Public Python API facade for pyodide-llm (T917).

Designed for clean 3-line usage in CPython, Pyodide, and JupyterLite:
    import pyodide_llm
    model = pyodide_llm.load("model.bin", "tokenizer.bin")
    print(model.generate("Once upon a time", max_tokens=32))
"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, cast

from engine import decide as _engine_decide
from engine import embeddings as _engine_embeddings
from engine import generation as _engine_generation
from engine import grammar as _engine_grammar
from engine import marian as _engine_marian
from engine import reranker as _engine_reranker
from engine.grammar import JsonSchemaGrammar, SchemaError, VocabIndex
from engine.model import Llama
from engine.sampler import NumpySampler, Sampling
from engine.tokenizer import Tokenizer
from engine.translation import Translator as _EngineTranslator

_evaluate_decision: Callable[..., dict[str, Any]] = cast(
    Callable[..., dict[str, Any]],
    cast(Any, _engine_decide).evaluate_decision,
)
_extract_model_embedding: Callable[..., Any] = cast(
    Callable[..., Any],
    cast(Any, _engine_embeddings).extract_model_embedding,
)
_hash_embed: Callable[..., Any] = cast(
    Callable[..., Any],
    cast(Any, _engine_embeddings).hash_embed,
)
_engine_generate: Callable[..., Iterator[Any]] = cast(
    Callable[..., Iterator[Any]],
    cast(Any, _engine_generation).generate,
)
allowed_token_mask: Callable[..., Any] = cast(
    Callable[..., Any],
    cast(Any, _engine_grammar).allowed_token_mask,
)
_read_marian: Callable[[bytes], Any] = cast(
    Callable[[bytes], Any],
    cast(Any, _engine_marian).read_marian,
)
_read_shortlist: Callable[[bytes], Any] = cast(
    Callable[[bytes], Any],
    cast(Any, _engine_marian).read_shortlist,
)
_rerank_by_cosine: Callable[..., list[Any]] = cast(
    Callable[..., list[Any]],
    cast(Any, _engine_reranker).rerank_by_cosine,
)

BytesLike = bytes | bytearray | memoryview
PathOrBytes = str | os.PathLike[str] | BytesLike


def _read_bytes(source: object, *, label: str) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, memoryview):
        return source.tobytes()
    if isinstance(source, (str, os.PathLike)):
        path = Path(cast(str | os.PathLike[str], source))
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
        ckpt_bytes = _read_bytes(cast(object, checkpoint), label="checkpoint")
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
            result = _evaluate_decision(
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
        return _evaluate_decision(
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

    def embed(
        self,
        texts: str | Sequence[str],
        *,
        dim: int = 256,
        normalize: bool = True,
    ) -> list[list[float]]:
        """Compute embeddings for one or more texts using this model (or hash fallback)."""
        return embed(texts, model=self, dim=dim, normalize=normalize)

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int | None = None,
        dim: int = 256,
    ) -> list[dict[str, Any]]:
        """Rerank candidate documents against query using this model."""
        return rerank(query, documents, model=self, top_k=top_k, dim=dim)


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
        marian: Any = _read_marian(_read_bytes(model_data, label="model_data"))
        marian_cfg: Any = marian.config
        dims: Any = cast(dict[str, Any], marian_cfg).get("dim-vocabs") if isinstance(marian_cfg, dict) else None
        dims_list: list[Any] | None = cast(list[Any], dims) if isinstance(dims, list) else None
        src_size = int(dims_list[0]) if dims_list is not None and len(dims_list) >= 1 else 32000
        tgt_size = int(dims_list[1]) if dims_list is not None and len(dims_list) >= 2 else src_size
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
        sl = _read_shortlist(_read_bytes(shortlist, label="shortlist")) if shortlist is not None else None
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


def embed(
    texts: str | Sequence[str],
    *,
    model: Model | Any | None = None,
    dim: int = 256,
    normalize: bool = True,
) -> list[list[float]]:
    """Compute local L2-normalized text embeddings using a model, encoder, or offline hash fallback."""
    if dim <= 0:
        raise ValueError("dim must be a positive integer")
    raw_texts: object = cast(object, texts)
    if isinstance(raw_texts, str):
        batch = [raw_texts]
    elif isinstance(raw_texts, Sequence):
        text_seq = cast(Sequence[object], raw_texts)
        if not all(isinstance(item, str) for item in text_seq):
            raise TypeError("texts must be a string or sequence of strings")
        batch = [item for item in text_seq if isinstance(item, str)]
    else:
        raise TypeError(f"texts must be a string or sequence of strings, got {type(raw_texts).__name__}")

    inner = getattr(model, "inner", model) if model is not None else None
    tokenizer = getattr(model, "tokenizer", None) if model is not None else None
    if tokenizer is None and inner is not None:
        tokenizer = getattr(inner, "tokenizer", None)

    vectors: list[list[float]] = []
    for item in batch:
        if (
            inner is not None
            and tokenizer is not None
            and callable(getattr(tokenizer, "encode", None))
            and (
                hasattr(inner, "encode_hidden")
                or hasattr(inner, "hidden_states")
                or hasattr(inner, "embed_tokens")
            )
        ):
            ids = tokenizer.encode(item)
            vec = _extract_model_embedding(inner, ids, normalize=normalize)
            vectors.append([float(v) for v in vec.tolist()])
        elif inner is not None and callable(encode_fn := getattr(inner, "encode", None)) and tokenizer is not None:
            ids = tokenizer.encode(item)
            encoded: Any = encode_fn(ids)
            arr: list[Any] = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
            if arr and isinstance(arr[0], list):
                first_row = cast(list[Any], arr[0])
                vectors.append([float(v) for v in first_row])
            else:
                vectors.append([float(v) for v in arr])
        else:
            vec = _hash_embed(item, dim=dim)
            vectors.append([float(v) for v in vec.tolist()])
    return vectors


def rerank(
    query: str,
    documents: Sequence[str],
    *,
    model: Model | Any | None = None,
    top_k: int | None = None,
    dim: int = 256,
) -> list[dict[str, Any]]:
    """Rank candidate documents by relevance to query.

    Uses a CrossEncoderReranker/Qwen3Reranker if passed as `model`, otherwise embeds
    query and documents via `embed()` and ranks them by cosine similarity.
    """
    raw_query: object = cast(object, query)
    raw_documents: object = cast(object, documents)
    if not isinstance(raw_query, str):
        raise TypeError(f"query must be a string, got {type(raw_query).__name__}")
    if isinstance(raw_documents, (str, bytes, bytearray)) or not isinstance(raw_documents, Sequence):
        raise TypeError(f"documents must be a sequence of strings, got {type(raw_documents).__name__}")
    doc_seq = cast(Sequence[object], raw_documents)
    if not all(isinstance(doc, str) for doc in doc_seq):
        raise TypeError("all documents must be strings")
    doc_list = [doc for doc in doc_seq if isinstance(doc, str)]
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be a positive integer or None")
    if not doc_list:
        return []

    inner = getattr(model, "inner", model) if model is not None else None
    if inner is not None and callable(getattr(inner, "rerank", None)) and not isinstance(model, Model):
        ranked = inner.rerank(raw_query, doc_list, top_k=top_k)
        return [
            {
                "index": int(getattr(item, "index", i)),
                "score": float(getattr(item, "score", 0.0)),
                "document": str(getattr(item, "text", doc_list[int(getattr(item, "index", i))])),
            }
            for i, item in enumerate(ranked)
        ]

    import numpy as np

    query_vec = np.asarray(embed(raw_query, model=model, dim=dim, normalize=True)[0], dtype=np.float32)
    doc_vecs = np.asarray(embed(doc_list, model=model, dim=dim, normalize=True), dtype=np.float32)
    ranked = _rerank_by_cosine(query_vec, doc_vecs, texts=doc_list, top_k=top_k)
    return [
        {
            "index": int(item.index),
            "score": float(item.score),
            "document": item.text if item.text is not None else doc_list[int(item.index)],
        }
        for item in ranked
    ]


def seq2seq(
    model: Any,
    source: str | Sequence[int],
    *,
    max_new_tokens: int = 64,
    forced_bos_token_id: int | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Run encoder-decoder (T5, BART, NLLB, Marian) generation locally.

    Accepts either a text string (with a TranslatorSession or a Seq2Seq model + tokenizer)
    or a sequence of encoder token IDs for `T5Model` / `BartModel`.
    """
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if model is None:
        raise ValueError("model must be a Seq2Seq model (T5Model, BartModel, or TranslatorSession)")

    raw_source: object = cast(object, source)
    if isinstance(model, TranslatorSession) or callable(getattr(model, "translate", None)):
        if not isinstance(raw_source, str):
            raise TypeError("TranslatorSession requires a string source")
        translated = translate(model, raw_source)
        return {"text": translated, "token_ids": []}

    inner = getattr(model, "inner", model)
    tok = tokenizer if tokenizer is not None else getattr(model, "tokenizer", getattr(inner, "tokenizer", None))

    if isinstance(raw_source, str):
        if tok is None or not callable(getattr(tok, "encode", None)):
            raise ValueError(
                "A tokenizer with .encode() is required when passing text to seq2seq(); "
                "pass token IDs or supply tokenizer=..."
            )
        encoder_ids = [int(t) for t in tok.encode(raw_source)]
    elif isinstance(raw_source, Sequence):
        encoder_ids = [int(t) for t in cast(Sequence[Any], raw_source)]
    else:
        raise TypeError(f"source must be a str or sequence of token IDs, got {type(raw_source).__name__}")

    if not callable(getattr(inner, "greedy_decode", None)):
        raise TypeError(
            f"model must implement greedy_decode() or translate(), got {type(inner).__name__}"
        )

    decode_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
    if forced_bos_token_id is not None:
        decode_kwargs["forced_bos_token_id"] = forced_bos_token_id
    out_ids = [int(t) for t in inner.greedy_decode(encoder_ids, **decode_kwargs)]
    decoded_text: str | None = None
    if tok is not None and callable(getattr(tok, "decode", None)):
        decoded_text = str(tok.decode(out_ids))
    return {"token_ids": out_ids, "text": decoded_text}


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
    "embed",
    "generate",
    "load",
    "load_translator",
    "rerank",
    "seq2seq",
    "stream",
    "translate",
]
