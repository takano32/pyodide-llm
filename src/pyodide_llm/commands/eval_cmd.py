"""Eval CLI subcommand handler (T1481)."""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any, cast

from engine import decide as _engine_decide
from engine.sampler import Sampling

from pyodide_llm.api import Model, load
from pyodide_llm.commands import (
    EXIT_OK,
    resolve_model_paths,
)
from pyodide_llm.commands import (
    emit_json as _emit_json,
)

__all__ = ["_cmd_eval", "cmd_eval"]

_evaluate_decision: Callable[..., dict[str, Any]] = cast(
    Callable[..., dict[str, Any]],
    cast(Any, _engine_decide).evaluate_decision,
)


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
            parsed: Any = json.loads(stripped)
            if isinstance(parsed, dict):
                return [cast(dict[str, Any], parsed)]
            if isinstance(parsed, list):
                parsed_list = cast(list[Any], parsed)
                return [cast(dict[str, Any], item) for item in parsed_list if isinstance(item, dict)]
        except json.JSONDecodeError:
            pass
    records: list[dict[str, Any]] = []
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        item: Any = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError("Each JSONL evaluation line must be a JSON object")
        records.append(cast(dict[str, Any], item))
    return records


def cmd_eval(
    args: argparse.Namespace,
    kernel_info: dict[str, Any],
    *,
    stdin: IO[str],
    stdout: IO[str],
    model_loader: Callable[..., Model] = load,
    evaluator: Callable[..., Any] = _evaluate_decision,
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
        res = evaluator(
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


_cmd_eval = cmd_eval
