"""pyodide-llm: Pure-Python LLM inference, translation, and structured decision engine (T1687)."""

from __future__ import annotations

from typing import Final

from pyodide_llm.api import (
    JsonSchemaGrammar,
    Model,
    NumpySampler,
    Sampling,
    SchemaError,
    TranslatorSession,
    VocabIndex,
    allowed_token_mask,
    decide,
    embed,
    generate,
    load,
    load_translator,
    rerank,
    seq2seq,
    stream,
    translate,
)

__version__: Final[str] = "0.1.0"

__all__: list[str] = [
    "JsonSchemaGrammar",
    "Model",
    "NumpySampler",
    "Sampling",
    "SchemaError",
    "TranslatorSession",
    "VocabIndex",
    "__version__",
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


def __dir__() -> list[str]:
    return sorted(__all__)


def __getattr__(name: str) -> object:
    if not isinstance(name, str):
        raise TypeError(f"module attribute name must be str, got {type(name).__name__}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
