"""Chat and translate CLI subcommand handlers (T1481, T1491)."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any, cast

from engine import sampler as _engine_sampler

from pyodide_llm.api import Model, TranslatorSession, load, load_translator
from pyodide_llm.commands import (
    EXIT_OK,
    resolve_model_paths,
    validate_gguf_file,
)
from pyodide_llm.commands import (
    emit_json as _emit_json,
)

__all__ = ["_cmd_chat", "_cmd_translate", "cmd_chat", "cmd_translate"]

_normalize_sampling_params: Callable[[dict[str, Any]], dict[str, Any]] = cast(
    Callable[[dict[str, Any]], dict[str, Any]],
    cast(Any, _engine_sampler).normalize_sampling_params,
)


def _load_chat_model(
    args: argparse.Namespace,
    model_loader: Callable[..., Model],
) -> tuple[Model, str, Path]:
    gguf_arg = getattr(args, "gguf", None)
    model_arg = getattr(args, "model", None)
    is_gguf = bool(gguf_arg) or (bool(model_arg) and Path(model_arg).suffix.lower() == ".gguf")
    if is_gguf:
        raw_gguf = gguf_arg or model_arg
        if not raw_gguf:
            raise ValueError("Specify --model PATH (.bin) or --gguf PATH (.gguf).")
        gguf_path = validate_gguf_file(raw_gguf)
        tok_path: Path | None = None
        if args.tokenizer is not None:
            tok_path = Path(args.tokenizer)
            if not tok_path.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
        return model_loader(gguf_path, tok_path), "gguf", gguf_path

    if not model_arg:
        raise ValueError("Specify --model PATH (.bin) or --gguf PATH (.gguf).")
    model_path, tok_path = resolve_model_paths(model_arg, args.tokenizer)
    return model_loader(model_path, tok_path), "checkpoint", model_path


def cmd_chat(
    args: argparse.Namespace,
    kernel_info: dict[str, Any],
    *,
    stdin: IO[str],
    stdout: IO[str],
    model_loader: Callable[..., Model] = load,
) -> int:
    model, model_format, model_path = _load_chat_model(args, model_loader)
    norm: dict[str, Any] = _normalize_sampling_params(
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
        payload: dict[str, Any] = {
            "ok": True,
            "command": "chat",
            "backend": kernel_info["backend"],
            "format": model_format,
            "model": str(model_path),
            "prompt": prompt,
            "output": text,
            "stats": stats if isinstance(stats, dict) else {},
        }
        _emit_json(payload, stdout)
    else:
        for chunk in model.stream(prompt, max_tokens=args.max_tokens, seed=args.seed, **norm):
            stdout.write(chunk)
            stdout.flush()
        stdout.write("\n")
        stdout.flush()
    return EXIT_OK


def cmd_translate(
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


_cmd_chat = cmd_chat
_cmd_translate = cmd_translate
