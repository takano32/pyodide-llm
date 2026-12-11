"""Chat and translate CLI subcommand handlers (T1481)."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from engine.sampler import normalize_sampling_params

from pyodide_llm.api import Model, TranslatorSession, load, load_translator
from pyodide_llm.commands import (
    EXIT_OK,
    resolve_model_paths,
)
from pyodide_llm.commands import (
    emit_json as _emit_json,
)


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


