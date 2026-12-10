"""Unified CLI for pyodide-llm (`python -m pyodide_llm`) (T935).

Provides subcommands:
- chat: single-turn, stdin-piped, or interactive streaming text generation
- translate: single text or stdin-piped batch translation
- convert: pure-Python checkpoint conversion (Hugging Face safetensors / GGUF)
- eval: structured decision / JSON Schema evaluation (single JSON or JSONL batch)
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO, Any

from engine.decide import evaluate_decision
from engine.kernels import load_kernels
from engine.mcp_client import McpSecurityPolicy, McpStdioClient
from engine.sampler import Sampling, normalize_sampling_params

from pyodide_llm.api import Model, TranslatorSession, load, load_translator

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_NOT_FOUND = 3


def detect_simdkernel(explicit: str | os.PathLike[str] | None = None, *, disable: bool = False) -> dict[str, Any]:
    """Auto-detect a locally built `simdkernel.so` or cleanly fall back to pure NumPy (T935.1.4).

    Returns a dictionary with keys:
    - backend: "simdkernel" | "numpy"
    - kernel_path: str | None
    - kernels: dict | None
    """
    if disable:
        return {"backend": "numpy", "kernel_path": None, "kernels": None}

    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_path = os.environ.get("PYODIDE_LLM_KERNEL")
    if env_path:
        candidates.append(Path(env_path))
    cwd = Path.cwd()
    repo_root = Path(__file__).resolve().parent.parent.parent
    for base in (cwd, repo_root):
        candidates.extend(
            [
                base / "simdkernel.so",
                base / "kernels" / "simdkernel.so",
                base / "public" / "simdkernel.so",
                base / "dist" / "simdkernel.so",
            ]
        )

    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.is_file():
            continue
        loaded = load_kernels(str(resolved))
        if loaded is not None:
            return {"backend": "simdkernel", "kernel_path": str(resolved), "kernels": loaded}

    return {"backend": "numpy", "kernel_path": None, "kernels": None}


def resolve_model_paths(model_arg: str, tokenizer_arg: str | None = None) -> tuple[Path, Path]:
    """Resolve checkpoint and tokenizer file paths with clear FileNotFoundError messages."""
    model_path = Path(model_arg)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    if tokenizer_arg is not None:
        tok_path = Path(tokenizer_arg)
        if not tok_path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
        return model_path, tok_path

    # Auto-discover sibling tokenizer.bin / <stem>.tokenizer.bin
    guesses = [
        model_path.with_suffix(".tokenizer.bin"),
        model_path.parent / "tokenizer.bin",
    ]
    for guess in guesses:
        if guess.is_file():
            return model_path, guess
    raise FileNotFoundError(
        f"Tokenizer file not specified and not found alongside {model_path} "
        f"(tried {', '.join(g.name for g in guesses)}; pass --tokenizer PATH)"
    )


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON output")
    parser.add_argument("--kernel", default=None, help="Explicit path to simdkernel.so")
    parser.add_argument("--no-kernel", action="store_true", help="Force pure-NumPy backend (skip simdkernel.so)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pyodide_llm",
        description="Unified pure-Python CLI for pyodide-llm (chat, translate, convert, eval).",
    )
    _add_common_flags(parser)
    sub = parser.add_subparsers(dest="command", required=True)

    # --- chat ---
    p_chat = sub.add_parser("chat", help="Generate text (single prompt, stdin pipe, or interactive REPL)")
    _add_common_flags(p_chat)
    p_chat.add_argument("--model", "-m", required=True, help="Path to checkpoint (.bin)")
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
    _add_common_flags(p_tr)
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
    _add_common_flags(p_cv)
    p_cv.add_argument("--input", "-i", required=True, help="Input HF directory (with config.json) or .gguf file")
    p_cv.add_argument("--output", "-o", required=True, help="Output prefix (writes <output>.bin and <output>.tokenizer.bin)")
    p_cv.add_argument("--dtype", choices=("float32", "float16", "int8"), default="int8", help="Target weight dtype")
    p_cv.add_argument("--max-seq-len", type=int, default=None, help="Optional context length cap")

    # --- eval ---
    p_ev = sub.add_parser("eval", help="Evaluate structured JSON/decision records (JSON or JSONL)")
    _add_common_flags(p_ev)
    p_ev.add_argument("--model", "-m", required=True, help="Path to checkpoint (.bin)")
    p_ev.add_argument("--tokenizer", "-t", default=None, help="Path to tokenizer (.bin)")
    p_ev.add_argument("--input", "-i", default="-", help="JSON/JSONL input file or '-' for stdin")
    p_ev.add_argument("--head", choices=("grammar", "joint", "pointer"), default="grammar", help="Evaluation head kind")
    p_ev.add_argument("--schema", default=None, help="Optional JSON Schema file path")
    p_ev.add_argument("--max-tokens", type=int, default=64, help="Max tokens per record")

    # --- mcp (T964.2) ---
    p_mcp = sub.add_parser("mcp", help="Connect to an external stdio MCP server (list-tools / call)")
    _add_common_flags(p_mcp)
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

    return parser


def _emit_json(payload: dict[str, Any], stream: IO[str]) -> None:
    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stream.flush()


def _cmd_chat(
    args: argparse.Namespace,
    kernel_info: dict[str, Any],
    *,
    stdin: IO[str],
    stdout: IO[str],
    model_loader: Callable[..., Model] = load,
) -> int:
    model_path, tok_path = resolve_model_paths(args.model, args.tokenizer)
    model = model_loader(model_path, tok_path)
    norm = normalize_sampling_params(
        {
            "temperature": args.temperature,
            "topp": args.topp,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "repetition_penalty": args.repetition_penalty,
            "presence_penalty": args.presence_penalty,
            "frequency_penalty": args.frequency_penalty,
            **({"stop": args.stop} if args.stop else {}),
        }
    )

    if args.prompt is not None:
        prompts = [args.prompt]
    elif not stdin.isatty():
        raw = stdin.read()
        prompts = [raw.rstrip("\n")] if raw.strip() else []
    else:
        prompts = []
        while True:
            stdout.write("> ")
            stdout.flush()
            line = stdin.readline()
            if not line or line.strip() in ("/exit", "/quit"):
                break
            prompt = line.strip()
            if not prompt:
                continue
            for chunk in model.stream(prompt, max_tokens=args.max_tokens, seed=args.seed, **norm):
                stdout.write(chunk)
                stdout.flush()
            stdout.write("\n")
            stdout.flush()
        return EXIT_OK

    if not prompts:
        raise ValueError("No prompt provided (pass --prompt or pipe text to stdin)")

    prompt = prompts[0]
    if args.as_json:
        text = "".join(model.stream(prompt, max_tokens=args.max_tokens, seed=args.seed, **norm))
        stats = getattr(model.inner, "stats", {})
        _emit_json(
            {
                "ok": True,
                "command": "chat",
                "backend": kernel_info["backend"],
                "prompt": prompt,
                "output": text,
                "stats": stats if isinstance(stats, dict) else {},
            },
            stdout,
        )
    else:
        for chunk in model.stream(prompt, max_tokens=args.max_tokens, seed=args.seed, **norm):
            stdout.write(chunk)
            stdout.flush()
        stdout.write("\n")
        stdout.flush()
    return EXIT_OK


def _cmd_translate(
    args: argparse.Namespace,
    kernel_info: dict[str, Any],
    *,
    stdin: IO[str],
    stdout: IO[str],
    translator_loader: Callable[..., TranslatorSession] = load_translator,
) -> int:
    model_path = Path(args.model)
    src_path = Path(args.src_vocab)
    tgt_path = Path(args.tgt_vocab) if args.tgt_vocab else src_path
    shortlist_path = Path(args.shortlist) if args.shortlist else None
    for label, p in (("model", model_path), ("src_vocab", src_path), ("tgt_vocab", tgt_path)):
        if not p.is_file():
            raise FileNotFoundError(f"{label} file not found: {p}")
    if shortlist_path is not None and not shortlist_path.is_file():
        raise FileNotFoundError(f"shortlist file not found: {shortlist_path}")

    session = translator_loader(model_path, src_path, tgt_path, shortlist=shortlist_path)
    if args.text is not None:
        sources = [args.text]
    else:
        raw = stdin.read()
        if args.batch:
            sources = [line for line in raw.splitlines() if line.strip()]
        else:
            sources = [raw.rstrip("\n")] if raw.strip() else []
    if not sources:
        raise ValueError("No input text provided (pass --text or pipe text to stdin)")

    items: list[dict[str, str]] = []
    for src in sources:
        translated = session.translate(src, beam_size=args.beam_size, max_length=args.max_length)
        items.append({"source": src, "translation": translated})
        if not args.as_json:
            stdout.write(translated + "\n")
            stdout.flush()

    if args.as_json:
        _emit_json(
            {
                "ok": True,
                "command": "translate",
                "backend": kernel_info["backend"],
                "count": len(items),
                "items": items,
            },
            stdout,
        )
    return EXIT_OK


def _cmd_convert(
    args: argparse.Namespace,
    kernel_info: dict[str, Any],
    *,
    stdout: IO[str],
) -> int:
    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input path not found: {in_path}")

    out_prefix = Path(args.output)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    if in_path.is_file() and in_path.suffix.lower() == ".gguf":
        from convert.gguf import gguf_read

        with in_path.open("rb") as fh:
            data = fh.read()
        metadata, tensors, data_offset = gguf_read(data)
        summary_path = out_prefix.with_suffix(".gguf.json")
        meta = {
            "source": str(in_path),
            "data_offset": data_offset,
            "tensor_count": len(tensors),
            "metadata_keys": sorted(metadata.keys()),
        }
        summary_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result = {
            "ok": True,
            "command": "convert",
            "format": "gguf",
            "input": str(in_path),
            "output": str(summary_path),
            "dtype": args.dtype,
            "tensor_count": meta["tensor_count"],
            "backend": kernel_info["backend"],
        }
        if args.as_json:
            _emit_json(result, stdout)
        else:
            stdout.write(f"Inspected GGUF ({meta['tensor_count']} tensors) -> {summary_path}\n")
        return EXIT_OK

    if not in_path.is_dir():
        raise ValueError(f"Expected a Hugging Face model directory or .gguf file, got: {in_path}")
    cfg_path = in_path / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found in {in_path}")

    import numpy as np
    from convert.checkpoint import checkpoint_size
    from convert.conduct import TOKENIZERS
    from convert.config import checkpoint_header, normalize
    from convert.plan import checkpoint_form
    from convert.sources import Safetensors, Shards
    from convert.stream import convert_weights
    from convert.vocabulary import vocabulary_of

    raw_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    norm_config = normalize(raw_config)
    max_seq_len = args.max_seq_len or int(norm_config.get("max_position_embeddings", 2048))
    dtype = np.dtype(args.dtype)
    single = in_path / "model.safetensors"
    index = in_path / "model.safetensors.index.json"
    if single.is_file():
        mapped = np.memmap(single, dtype=np.uint8, mode="r")
        source = Safetensors(lambda off, n: mapped[off : off + n])
    elif index.is_file():
        files = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        maps = [np.memmap(in_path / name, dtype=np.uint8, mode="r") for name in files]
        source = Shards([Safetensors(lambda off, n, data=m: data[off : off + n]) for m in maps])
    else:
        raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json found in {in_path}")

    bin_path = out_prefix.with_suffix(".bin")
    size = checkpoint_size(checkpoint_header(norm_config, source, max_seq_len), dtype, checkpoint_form(raw_config, source))
    out_buf = np.memmap(bin_path, dtype=np.uint8, mode="w+", shape=(size,))
    convert_weights(source, raw_config, dtype, max_seq_len, out_buf)
    out_buf.flush()

    written_files = [str(bin_path)]
    vocab_size = int(norm_config["vocab_size"])
    for tok_name in TOKENIZERS:
        tok_file = in_path / tok_name
        if tok_file.is_file():
            vocab = vocabulary_of(tok_file.read_bytes(), tok_name, vocab_size)
            tok_out = out_prefix.with_suffix(".tokenizer.bin")
            tok_out.write_bytes(vocab.tokenizer)
            written_files.append(str(tok_out))
            break

    result = {
        "ok": True,
        "command": "convert",
        "format": "safetensors",
        "input": str(in_path),
        "output": str(bin_path),
        "files": written_files,
        "dtype": dtype,
        "bytes": bin_path.stat().st_size,
        "backend": kernel_info["backend"],
    }
    if args.as_json:
        _emit_json(result, stdout)
    else:
        stdout.write(f"Converted {in_path} -> {', '.join(written_files)} ({result['bytes']} bytes)\n")
    return EXIT_OK


def _load_eval_records(input_arg: str, stdin: IO[str]) -> list[dict[str, Any]]:
    if input_arg == "-":
        raw = stdin.read()
    else:
        p = Path(input_arg)
        if not p.is_file():
            raise FileNotFoundError(f"Evaluation input file not found: {p}")
        raw = p.read_text(encoding="utf-8")
    stripped = raw.strip()
    if not stripped:
        raise ValueError("Evaluation input is empty")
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return [parsed]
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        except json.JSONDecodeError:
            pass
    records: list[dict[str, Any]] = []
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError("Each JSONL evaluation line must be a JSON object")
        records.append(item)
    return records


def _cmd_eval(
    args: argparse.Namespace,
    kernel_info: dict[str, Any],
    *,
    stdin: IO[str],
    stdout: IO[str],
    model_loader: Callable[..., Model] = load,
) -> int:
    model_path, tok_path = resolve_model_paths(args.model, args.tokenizer)
    model = model_loader(model_path, tok_path)
    records = _load_eval_records(args.input, stdin)
    schema = None
    if args.schema is not None:
        sp = Path(args.schema)
        if not sp.is_file():
            raise FileNotFoundError(f"JSON Schema file not found: {sp}")
        schema = json.loads(sp.read_text(encoding="utf-8"))

    results: list[dict[str, Any]] = []
    valid_count = 0
    for rec in records:
        res = evaluate_decision(
            model.inner,
            rec,
            head_kind=args.head,
            enforce_schema=True,
            json_schema=schema,
            sampling=Sampling(temperature=0.0),
            max_tokens=args.max_tokens,
        )
        is_valid = bool(res.get("schema_valid", res.get("valid", True)))
        if is_valid:
            valid_count += 1
        results.append(res)

    payload = {
        "ok": True,
        "command": "eval",
        "backend": kernel_info["backend"],
        "head": args.head,
        "total": len(results),
        "valid": valid_count,
        "results": results,
    }
    if args.as_json:
        _emit_json(payload, stdout)
    else:
        stdout.write(f"Evaluated {len(results)} record(s) [{args.head}]: {valid_count}/{len(results)} valid\n")
    return EXIT_OK


def _cmd_mcp(
    args: argparse.Namespace,
    kernel_info: dict[str, Any],
    *,
    stdin: IO[str],
    stdout: IO[str],
    stderr: IO[str],
) -> int:
    server_cmd = shlex.split(args.server)
    if not server_cmd:
        raise ValueError("--server command must not be empty")

    def _confirm(tool_name: str, tool_args: dict[str, Any]) -> bool:
        stderr.write(
            f"Allow MCP tool '{tool_name}' with arguments {json.dumps(tool_args, ensure_ascii=False)}? [y/N]: "
        )
        stderr.flush()
        answer = stdin.readline().strip().lower()
        return answer in ("y", "yes")

    policy = McpSecurityPolicy.from_names(
        args.allow_tool,
        allow_all=bool(args.allow_all_tools),
        confirm_before_call=bool(args.confirm),
        confirm_callback=_confirm if args.confirm else None,
    )

    with McpStdioClient(server_cmd, timeout_sec=args.timeout, policy=policy) as client:
        if args.mcp_action == "list-tools":
            tools = client.list_tools(filter_by_policy=bool(args.allow_tool and not args.allow_all_tools))
            payload = {
                "ok": True,
                "command": "mcp",
                "action": "list-tools",
                "backend": kernel_info["backend"],
                "tools": tools,
            }
            if args.as_json:
                _emit_json(payload, stdout)
            else:
                for tool in tools:
                    stdout.write(f"{tool['name']}: {tool.get('description', '')}\n")
            return EXIT_OK

        if not args.tool:
            raise ValueError("--tool is required when mcp_action is 'call'")
        parsed_args = json.loads(args.args)
        if not isinstance(parsed_args, dict):
            raise ValueError("--args must decode to a JSON object")
        result = client.call_tool(args.tool, parsed_args, timeout_sec=args.timeout)
        payload = {
            "ok": True,
            "command": "mcp",
            "action": "call",
            "backend": kernel_info["backend"],
            "tool": args.tool,
            "result": result,
        }
        if args.as_json:
            _emit_json(payload, stdout)
        else:
            stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
        return EXIT_OK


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
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_USAGE_ERROR
        return code

    kernel_info = detect_simdkernel(args.kernel, disable=args.no_kernel)
    try:
        if args.command == "chat":
            return _cmd_chat(args, kernel_info, stdin=in_stream, stdout=out_stream, model_loader=model_loader)
        if args.command == "translate":
            return _cmd_translate(args, kernel_info, stdin=in_stream, stdout=out_stream, translator_loader=translator_loader)
        if args.command == "convert":
            return _cmd_convert(args, kernel_info, stdout=out_stream)
        if args.command == "eval":
            return _cmd_eval(args, kernel_info, stdin=in_stream, stdout=out_stream, model_loader=model_loader)
        if args.command == "mcp":
            return _cmd_mcp(args, kernel_info, stdin=in_stream, stdout=out_stream, stderr=err_stream)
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
