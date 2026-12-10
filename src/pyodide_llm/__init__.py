"""pyodide-llm: Pure-Python LLM inference, translation, and structured decision engine."""
from __future__ import annotations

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
    generate,
    load,
    load_translator,
    stream,
    translate,
)

__version__ = "0.1.0"

__all__ = [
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
    "generate",
    "load",
    "load_translator",
    "stream",
    "translate",
]
