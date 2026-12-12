"""Unified CLI for pyodide-llm (`python -m pyodide_llm`) (T935, split in T1481, UX in T1491).

Dispatches subcommands to focused modules under `pyodide_llm.commands`:
- chat / translate (`commands.chat`)
- convert (`commands.convert`)
- eval (`commands.eval_cmd`)
- mcp (`commands.mcp_cmd`)
- catalog (`commands.catalog_cmd`)
"""
from __future__ import annotations

import argparse
import contextlib
import math
import sys
from collections.abc import Callable, Sequence
from typing import IO

from engine.decide import evaluate_decision

from pyodide_llm.api import Model, TranslatorSession, load, load_translator
from pyodide_llm.commands import (
    EXIT_NOT_FOUND,
    EXIT_OK,
    EXIT_RUNTIME_ERROR,
    EXIT_USAGE_ERROR,
    add_common_flags,
    detect_simdkernel,
    resolve_model_paths,
    validate_gguf_file,
)
from pyodide_llm.commands import (
    emit_json as _emit_json,
)
from pyodide_llm.commands.catalog_cmd import _cmd_catalog
from pyodide_llm.commands.chat import _cmd_chat, _cmd_translate
from pyodide_llm.commands.convert import _cmd_convert
from pyodide_llm.commands.eval_cmd import _cmd_eval
from pyodide_llm.commands.mcp_cmd import _cmd_mcp

__all__ = [
    "EXIT_NOT_FOUND",
    "EXIT_OK",
    "EXIT_RUNTIME_ERROR",
    "EXIT_USAGE_ERROR",
    "build_parser",
    "detect_simdkernel",
    "evaluate_decision",
    "main",
    "resolve_model_paths",
    "validate_gguf_file",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pyodide_llm",
        description="Unified pure-Python CLI for pyodide-llm (chat, translate, convert, eval, catalog).",
    )
    add_common_flags(parser)
    sub = parser.add_subparsers(dest="command", required=True)

    # --- chat ---
    p_chat = sub.add_parser("chat", help="Generate text (single prompt, stdin pipe, or interactive REPL)")
    add_common_flags(p_chat, subparser=True)
    p_chat.add_argument("--model", "-m", default=None, help="Path to checkpoint (.bin) or local .gguf file")
    p_chat.add_argument("--gguf", default=None, help="Path to local GGUF model file (.gguf) for quick inference")
    p_chat.add_argument("--tokenizer", "-t", default=None, help="Path to tokenizer (.bin)")
    p_chat.add_argument("--prompt", "-p", default=None, help="Prompt text (reads stdin if omitted and piped)")
    p_chat.add_argument("--max-tokens", type=int, default=128, help="Maximum tokens to generate")
    p_chat.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    p_chat.add_argument("--top-p", type=float, default=0.9, dest="topp", help="Nucleus sampling top-p")
    p_chat.add_argument("--top-k", type=int, default=0, help="Top-k sampling (0 = disabled)")
    p_chat.add_argument("--min-p", type=float, default=0.0, help="Min-p sampling (0 = disabled)")
    p_chat.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty")
    p_chat.add_argument("--presence-penalty", type=float, default=0.0, help="Presence penalty")
    p_chat.add_argument("--frequency-penalty", type=float, default=0.0, help="Frequency penalty")
    p_chat.add_argument("--stop", action="append", default=None, help="Stop string (repeatable)")
    p_chat.add_argument("--seed", type=int, default=None, help="Random seed")

    # --- translate ---
    p_tr = sub.add_parser("translate", help="Translate text or stdin lines using a Marian model")
    add_common_flags(p_tr, subparser=True)
    p_tr.add_argument("--model", "-m", required=True, help="Path to Marian model binary")
    p_tr.add_argument("--src-vocab", required=True, help="Path to source SentencePiece vocab")
    p_tr.add_argument("--tgt-vocab", default=None, help="Path to target SentencePiece vocab (defaults to --src-vocab)")
    p_tr.add_argument("--shortlist", default=None, help="Optional lexical shortlist binary")
    p_tr.add_argument("--text", default=None, help="Text to translate (reads stdin if omitted)")
    p_tr.add_argument("--batch", action="store_true", help="Translate stdin line-by-line as a batch")
    p_tr.add_argument("--beam-size", type=int, default=1, help="Beam search width")
    p_tr.add_argument("--max-length", type=int, default=None, help="Optional max target token length")

    # --- convert ---
    p_cv = sub.add_parser("convert", help="Convert a local Hugging Face directory or GGUF file")
    add_common_flags(p_cv, subparser=True)
    p_cv.add_argument("--input", "-i", required=True, help="Input HF directory (with config.json) or .gguf file")
    p_cv.add_argument("--output", "-o", required=True, help="Output prefix (writes <output>.bin and <output>.tokenizer.bin)")
    p_cv.add_argument("--dtype", choices=("float32", "float16", "int8"), default="int8", help="Target weight dtype")
    p_cv.add_argument("--max-seq-len", type=int, default=None, help="Optional context length cap")

    # --- eval ---
    p_ev = sub.add_parser("eval", help="Evaluate structured JSON/decision records (JSON or JSONL)")
    add_common_flags(p_ev, subparser=True)
    p_ev.add_argument("--model", "-m", required=True, help="Path to checkpoint (.bin)")
    p_ev.add_argument("--tokenizer", "-t", default=None, help="Path to tokenizer (.bin)")
    p_ev.add_argument("--input", "-i", default="-", help="JSON/JSONL input file or '-' for stdin")
    p_ev.add_argument("--head", choices=("grammar", "joint", "pointer"), default="grammar", help="Evaluation head kind")
    p_ev.add_argument("--schema", default=None, help="Optional JSON Schema file path")
    p_ev.add_argument("--max-tokens", type=int, default=64, help="Max tokens per record")

    # --- mcp (T964.2) ---
    p_mcp = sub.add_parser("mcp", help="Connect to an external stdio MCP server (list-tools / call)")
    add_common_flags(p_mcp, subparser=True)
    p_mcp.add_argument(
        "mcp_action",
        choices=("list-tools", "call"),
        help="MCP client action: list-tools or call",
    )
    p_mcp.add_argument(
        "--server",
        required=True,
        help="Command line to launch the external stdio MCP server (quoted string)",
    )
    p_mcp.add_argument("--tool", default=None, help="Tool name to invoke when mcp_action=call")
    p_mcp.add_argument("--args", default="{}", help="JSON object string of arguments for --tool")
    p_mcp.add_argument(
        "--allow-tool",
        action="append",
        default=[],
        help="Explicitly whitelisted MCP tool name (repeatable; default denies all)",
    )
    p_mcp.add_argument(
        "--allow-all-tools",
        action="store_true",
        help="Allow calling any tool exposed by the MCP server (opt-in override)",
    )
    p_mcp.add_argument(
        "--confirm",
        action="store_true",
        help="Prompt for interactive confirmation before executing an external MCP tool",
    )
    p_mcp.add_argument("--timeout", type=float, default=15.0, help="Per-request timeout in seconds")

    # --- catalog (T1481, T1491) ---
    p_cat = sub.add_parser("catalog", help="List or search models from catalog/models.json")
    add_common_flags(p_cat, subparser=True)
    p_cat.add_argument("--catalog", help="Path to models.json (defaults to repo catalog/models.json)")
    p_cat.add_argument(
        "--search",
        "--filter",
        dest="search",
        default=None,
        help="Case-insensitive search query matching model id, family, name, or arch",
    )

    return parser


def _validate_args(args: argparse.Namespace) -> None:
    """Validate numeric and finite CLI flag bounds before loading models or running commands."""
    cmd = getattr(args, "command", None)
    if cmd == "chat":
        has_model = bool(getattr(args, "model", None))
        has_gguf = bool(getattr(args, "gguf", None))
        if not has_model and not has_gguf:
            raise ValueError("Specify --model PATH (.bin) or --gguf PATH (.gguf).")
        if has_model and has_gguf:
            raise ValueError("Specify either --model or --gguf, not both.")
        if args.max_tokens <= 0:
            raise ValueError("--max-tokens must be a positive integer.")
        if not math.isfinite(args.temperature) or args.temperature < 0.0:
            raise ValueError("--temperature must be a finite number >= 0.")
        if not math.isfinite(args.topp) or not (0.0 <= args.topp <= 1.0):
            raise ValueError("--top-p must be between 0 and 1.")
        if args.top_k < 0:
            raise ValueError("--top-k must be >= 0.")
        if not math.isfinite(args.min_p) or not (0.0 <= args.min_p <= 1.0):
            raise ValueError("--min-p must be between 0 and 1.")
        if not math.isfinite(args.repetition_penalty) or args.repetition_penalty <= 0.0:
            raise ValueError("--repetition-penalty must be a finite number > 0.")
        if not math.isfinite(args.presence_penalty) or args.presence_penalty < 0.0:
            raise ValueError("--presence-penalty must be a finite number >= 0.")
        if not math.isfinite(args.frequency_penalty) or args.frequency_penalty < 0.0:
            raise ValueError("--frequency-penalty must be a finite number >= 0.")
    elif cmd == "translate":
        if args.beam_size <= 0:
            raise ValueError("--beam-size must be a positive integer.")
        if args.max_length is not None and args.max_length <= 0:
            raise ValueError("--max-length must be a positive integer.")
    elif cmd == "convert":
        if args.max_seq_len is not None and args.max_seq_len <= 0:
            raise ValueError("--max-seq-len must be a positive integer.")
    elif cmd == "eval":
        if args.max_tokens <= 0:
            raise ValueError("--max-tokens must be a positive integer.")
    elif cmd == "mcp":
        if not math.isfinite(args.timeout) or args.timeout <= 0.0:
            raise ValueError("--timeout must be a positive finite number.")


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
    model_loader: Callable[..., Model] = load,
    translator_loader: Callable[..., TranslatorSession] = load_translator,
) -> int:
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    parser = build_parser()
    try:
        with contextlib.redirect_stdout(out_stream), contextlib.redirect_stderr(err_stream):
            args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_USAGE_ERROR
        return code

    kernel_info = detect_simdkernel(args.kernel, disable=args.no_kernel)
    try:
        _validate_args(args)
        if args.command == "chat":
            return _cmd_chat(args, kernel_info, stdin=in_stream, stdout=out_stream, model_loader=model_loader)
        if args.command == "translate":
            return _cmd_translate(args, kernel_info, stdin=in_stream, stdout=out_stream, translator_loader=translator_loader)
        if args.command == "convert":
            return _cmd_convert(args, kernel_info, stdout=out_stream)
        if args.command == "eval":
            return _cmd_eval(args, kernel_info, stdin=in_stream, stdout=out_stream, model_loader=model_loader, evaluator=evaluate_decision)
        if args.command == "mcp":
            return _cmd_mcp(args, kernel_info, stdin=in_stream, stdout=out_stream, stderr=err_stream)
        if args.command == "catalog":
            return _cmd_catalog(args, kernel_info, stdout=out_stream)
        raise ValueError(f"Unknown command: {args.command}")
    except FileNotFoundError as exc:
        if args.as_json:
            _emit_json({"ok": False, "error": str(exc), "code": EXIT_NOT_FOUND}, out_stream)
        else:
            err_stream.write(f"error: {exc}\n")
        return EXIT_NOT_FOUND
    except ValueError as exc:
        if args.as_json:
            _emit_json({"ok": False, "error": str(exc), "code": EXIT_USAGE_ERROR}, out_stream)
        else:
            err_stream.write(f"error: {exc}\n")
        return EXIT_USAGE_ERROR
    except Exception as exc:
        if args.as_json:
            _emit_json({"ok": False, "error": str(exc), "code": EXIT_RUNTIME_ERROR}, out_stream)
        else:
            err_stream.write(f"error: {exc}\n")
        return EXIT_RUNTIME_ERROR
