"""Module entry point for `python -m pyodide_llm.mcp` (T964.1).

Starts a local Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio exposing
`generate`, `translate`, `embed`, and `decide` tools.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import IO

from engine.mcp_server import McpServer

from pyodide_llm.api import load, load_translator
from pyodide_llm.cli import detect_simdkernel, resolve_model_paths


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


def create_server_from_args(args: argparse.Namespace) -> McpServer:
    detect_simdkernel(args.kernel, disable=args.no_kernel)
    model = None
    if args.model is not None:
        model_path, tok_path = resolve_model_paths(args.model, args.tokenizer)
        model = load(model_path, tok_path)

    translator = None
    if args.translator_model is not None:
        if not args.src_vocab:
            raise ValueError("--src-vocab is required when --translator-model is provided")
        src_vocab = Path(args.src_vocab)
        tgt_vocab = Path(args.tgt_vocab) if args.tgt_vocab else src_vocab
        shortlist = Path(args.shortlist) if args.shortlist else None
        translator = load_translator(Path(args.translator_model), src_vocab, tgt_vocab, shortlist=shortlist)

    return McpServer(model=model, translator=translator)


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
) -> int:
    err_stream = sys.stderr if stderr is None else stderr
    parser = build_mcp_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        server = create_server_from_args(args)
        return server.serve_stdio(stdin=stdin, stdout=stdout)
    except FileNotFoundError as exc:
        err_stream.write(f"error: {exc}\n")
        return 3
    except ValueError as exc:
        err_stream.write(f"error: {exc}\n")
        return 2
    except KeyboardInterrupt:
        return 0


__all__ = ["McpServer", "build_mcp_parser", "create_server_from_args", "main"]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
