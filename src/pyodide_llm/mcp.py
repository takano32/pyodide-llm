"""Module entry point for `python -m pyodide_llm.mcp` (T964.1, T1691, T3148.3.1).

Starts a local Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio exposing
`generate`, `translate`, `embed`, `decide`, `rerank`, and `seq2seq` tools.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any

from engine.mcp_server import (
    ERR_MODEL_NOT_LOADED,
    ERR_TOOL_VALIDATION,
    CancelToken,
    McpError,
    McpServer,
    McpTool,
)

from pyodide_llm.api import load, load_translator, rerank, seq2seq
from pyodide_llm.cli import detect_simdkernel, resolve_model_paths

MAX_ARGV_LENGTH: int = 256
MAX_PATH_LENGTH: int = 4096


def _validate_optional_path(raw: object, flag: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, (str, Path)):
        raise TypeError(f"{flag} must be a path string or None, got {type(raw).__name__}")
    text = str(raw)
    if not text.strip():
        raise ValueError(f"{flag} must not be empty")
    if "\x00" in text:
        raise ValueError(f"{flag} contains invalid NUL byte")
    if len(text) > MAX_PATH_LENGTH:
        raise ValueError(f"{flag} exceeds maximum path length ({MAX_PATH_LENGTH})")
    return text


def _require_existing_file(path: Path, flag: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{flag} file not found: {path}")
    if not path.is_file():
        raise ValueError(f"{flag} must be a regular file, not a directory: {path}")
    return path


def build_mcp_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pyodide_llm.mcp",
        description="Run pyodide-llm as a local MCP (Model Context Protocol) JSON-RPC 2.0 stdio server.",
    )
    parser.add_argument("--model", "-m", default=None, help="Optional LLM checkpoint (.bin) for generate/decide/embed")
    parser.add_argument("--tokenizer", "-t", default=None, help="Optional tokenizer (.bin) for --model")
    parser.add_argument("--translator-model", default=None, help="Optional Marian translation model binary for translate")
    parser.add_argument("--src-vocab", default=None, help="Source SentencePiece vocab for --translator-model")
    parser.add_argument("--tgt-vocab", default=None, help="Target SentencePiece vocab (defaults to --src-vocab)")
    parser.add_argument("--shortlist", default=None, help="Optional lexical shortlist binary for --translator-model")
    parser.add_argument("--kernel", default=None, help="Explicit path to simdkernel.so")
    parser.add_argument("--no-kernel", action="store_true", help="Force pure-NumPy backend (skip simdkernel.so)")
    return parser


RERANK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Search query string."},
        "documents": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Candidate documents to rank.",
        },
        "top_k": {"type": "integer", "minimum": 1, "description": "Optional maximum results to return."},
        "dim": {"type": "integer", "minimum": 1, "default": 256, "description": "Embedding dimension for cosine fallback."},
    },
    "required": ["query", "documents"],
    "additionalProperties": False,
}

SEQ2SEQ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "description": "Source text to transform/translate."},
        "token_ids": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "Optional raw encoder token IDs.",
        },
        "max_new_tokens": {"type": "integer", "minimum": 1, "default": 64},
        "forced_bos_token_id": {"type": "integer"},
    },
    "additionalProperties": False,
}


def register_extended_tools(
    server: McpServer,
    *,
    model: Any | None = None,
    translator: Any | None = None,
    seq2seq_model: Any | None = None,
) -> McpServer:
    """Register `rerank` and `seq2seq` tools on an McpServer instance (T3144.1.1)."""

    def _tool_rerank(
        *,
        query: str | None = None,
        documents: list[str] | None = None,
        top_k: int | None = None,
        dim: int = 256,
        cancel_token: CancelToken | None = None,
    ) -> dict[str, Any]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if (
            not isinstance(query, str)
            or documents is None
            or not isinstance(documents, list)
            or not all(isinstance(doc, str) for doc in documents)
        ):
            raise McpError(
                ERR_TOOL_VALIDATION,
                "Both 'query' (string) and 'documents' (list of strings) are required for rerank.",
                error_type="TOOL_VALIDATION_ERROR",
                data={"tool": "rerank"},
            )
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
            raise McpError(
                ERR_TOOL_VALIDATION,
                "'top_k' must be a positive integer for rerank.",
                error_type="TOOL_VALIDATION_ERROR",
                data={"tool": "rerank"},
            )
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise McpError(
                ERR_TOOL_VALIDATION,
                "'dim' must be a positive integer for rerank.",
                error_type="TOOL_VALIDATION_ERROR",
                data={"tool": "rerank"},
            )
        results = rerank(query, documents, model=model, top_k=top_k, dim=dim)
        return {"results": results, "count": len(results)}

    def _tool_seq2seq(
        *,
        text: str | None = None,
        token_ids: list[int] | None = None,
        max_new_tokens: int = 64,
        forced_bos_token_id: int | None = None,
        cancel_token: CancelToken | None = None,
    ) -> dict[str, Any]:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if text is None and token_ids is None:
            raise McpError(
                ERR_TOOL_VALIDATION,
                "Either 'text' or 'token_ids' must be provided for seq2seq.",
                error_type="TOOL_VALIDATION_ERROR",
                data={"tool": "seq2seq"},
            )
        if text is not None and not isinstance(text, str):
            raise McpError(
                ERR_TOOL_VALIDATION,
                "'text' must be a string for seq2seq.",
                error_type="TOOL_VALIDATION_ERROR",
                data={"tool": "seq2seq"},
            )
        if token_ids is not None and (
            not isinstance(token_ids, list)
            or any(isinstance(tok, bool) or not isinstance(tok, int) for tok in token_ids)
        ):
            raise McpError(
                ERR_TOOL_VALIDATION,
                "'token_ids' must be a list of integers for seq2seq.",
                error_type="TOOL_VALIDATION_ERROR",
                data={"tool": "seq2seq"},
            )
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise McpError(
                ERR_TOOL_VALIDATION,
                "'max_new_tokens' must be a positive integer for seq2seq.",
                error_type="TOOL_VALIDATION_ERROR",
                data={"tool": "seq2seq"},
            )
        if forced_bos_token_id is not None and (
            isinstance(forced_bos_token_id, bool) or not isinstance(forced_bos_token_id, int)
        ):
            raise McpError(
                ERR_TOOL_VALIDATION,
                "'forced_bos_token_id' must be an integer for seq2seq.",
                error_type="TOOL_VALIDATION_ERROR",
                data={"tool": "seq2seq"},
            )
        target_model = seq2seq_model if seq2seq_model is not None else translator
        if target_model is None:
            raise McpError(
                ERR_MODEL_NOT_LOADED,
                "No seq2seq or translator model is loaded on this MCP server (pass --translator-model).",
                error_type="MODEL_NOT_LOADED",
                data={"tool": "seq2seq"},
            )
        source: str | list[int] = token_ids if token_ids is not None else str(text)
        return seq2seq(
            target_model,
            source,
            max_new_tokens=max_new_tokens,
            forced_bos_token_id=forced_bos_token_id,
        )

    server.register_tool(
        McpTool(
            name="rerank",
            description="Rerank candidate documents against a query locally.",
            input_schema=RERANK_SCHEMA,
            handler=_tool_rerank,
        )
    )
    server.register_tool(
        McpTool(
            name="seq2seq",
            description="Run local encoder-decoder (T5/BART/Marian) sequence-to-sequence generation.",
            input_schema=SEQ2SEQ_SCHEMA,
            handler=_tool_seq2seq,
        )
    )
    return server


def create_server_from_args(args: argparse.Namespace) -> McpServer:
    if args is None or not hasattr(args, "model") or not hasattr(args, "translator_model"):
        raise TypeError(f"args must be an argparse.Namespace, got {type(args).__name__}")

    no_kernel = getattr(args, "no_kernel", False)
    if not isinstance(no_kernel, bool):
        raise TypeError(f"no_kernel must be a bool, got {type(no_kernel).__name__}")

    kernel = _validate_optional_path(getattr(args, "kernel", None), "--kernel")
    model_arg = _validate_optional_path(getattr(args, "model", None), "--model")
    tokenizer_arg = _validate_optional_path(getattr(args, "tokenizer", None), "--tokenizer")
    translator_arg = _validate_optional_path(getattr(args, "translator_model", None), "--translator-model")
    src_vocab_arg = _validate_optional_path(getattr(args, "src_vocab", None), "--src-vocab")
    tgt_vocab_arg = _validate_optional_path(getattr(args, "tgt_vocab", None), "--tgt-vocab")
    shortlist_arg = _validate_optional_path(getattr(args, "shortlist", None), "--shortlist")

    if tokenizer_arg is not None and model_arg is None:
        raise ValueError("--tokenizer requires --model")
    if translator_arg is None and (src_vocab_arg is not None or tgt_vocab_arg is not None or shortlist_arg is not None):
        raise ValueError("--src-vocab, --tgt-vocab, and --shortlist require --translator-model")

    detect_simdkernel(kernel, disable=no_kernel)
    model = None
    if model_arg is not None:
        model_path, tok_path = resolve_model_paths(model_arg, tokenizer_arg)
        model = load(model_path, tok_path)

    translator = None
    if translator_arg is not None:
        if src_vocab_arg is None:
            raise ValueError("--src-vocab is required when --translator-model is provided")
        translator_path = _require_existing_file(Path(translator_arg), "--translator-model")
        src_vocab = _require_existing_file(Path(src_vocab_arg), "--src-vocab")
        tgt_vocab = _require_existing_file(Path(tgt_vocab_arg), "--tgt-vocab") if tgt_vocab_arg else src_vocab
        shortlist = _require_existing_file(Path(shortlist_arg), "--shortlist") if shortlist_arg else None
        translator = load_translator(translator_path, src_vocab, tgt_vocab, shortlist=shortlist)

    server = McpServer(model=model, translator=translator)
    return register_extended_tools(server, model=model, translator=translator)


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
) -> int:
    if stderr is not None and not callable(getattr(stderr, "write", None)):
        raise TypeError("stderr must be a writable text stream or None")
    if stdout is not None and not callable(getattr(stdout, "write", None)):
        raise TypeError("stdout must be a writable text stream or None")
    if stdin is not None and not (callable(getattr(stdin, "readline", None)) or hasattr(stdin, "__iter__")):
        raise TypeError("stdin must be a readable text stream or None")

    err_stream = sys.stderr if stderr is None else stderr
    if argv is not None:
        if isinstance(argv, (str, bytes, bytearray)) or not isinstance(argv, Sequence):
            raise TypeError(f"argv must be a sequence of strings or None, got {type(argv).__name__}")
        if len(argv) > MAX_ARGV_LENGTH:
            err_stream.write(f"error: argv length ({len(argv)}) exceeds limit ({MAX_ARGV_LENGTH})\n")
            return 2
        if not all(isinstance(item, str) for item in argv):
            err_stream.write("error: all argv entries must be strings\n")
            return 2
        if any("\x00" in item for item in argv):
            err_stream.write("error: argv contains invalid NUL byte\n")
            return 2

    parser = build_mcp_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        server = create_server_from_args(args)
        return server.serve_stdio(stdin=stdin, stdout=stdout)
    except FileNotFoundError as exc:
        err_stream.write(f"error: {exc}\n")
        return 3
    except (ValueError, TypeError) as exc:
        err_stream.write(f"error: {exc}\n")
        return 2
    except OSError as exc:
        err_stream.write(f"error: {exc}\n")
        return 3
    except KeyboardInterrupt:
        return 0


__all__ = [
    "MAX_ARGV_LENGTH",
    "MAX_PATH_LENGTH",
    "McpServer",
    "RERANK_SCHEMA",
    "SEQ2SEQ_SCHEMA",
    "build_mcp_parser",
    "create_server_from_args",
    "main",
    "register_extended_tools",
]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
