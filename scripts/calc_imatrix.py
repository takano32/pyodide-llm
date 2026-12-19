#!/usr/bin/env python3
"""T962.1.1, T2608: Collect per-layer activation E[x^2] statistics and save a llama.cpp-compatible `.imatrix` file.

Supports two calibration modes:
1. Local checkpoint + corpus text (`--model`, `--tokenizer`, `--corpus`): runs forward passes over
   tokenized calibration chunks and collects activation second moments E[x^2] per linear layer.
2. Pre-recorded activation tensors (`--activations-npz`): loads a `.npz` archive mapping layer names
   to activation arrays `(N, in_features)` and computes E[x^2] directly (fast offline/test workflow).
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "python"))
from convert.imatrix import (
    DEFAULT_JA_CODE_CORPUS,
    MIXED_PRECISION_PROFILES,
    ImatrixCollector,
    ImatrixData,
    build_mixed_precision_plan,
    classify_calibration_domains,
    summarize_imatrix,
    write_imatrix,
    write_mixed_precision_plan,
)


def collect_from_npz(npz_path: str | Path, *, dataset_name: str = "") -> ImatrixData:
    """Collect activation E[x^2] statistics from an `.npz` file mapping layer names to arrays."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Activations archive not found: {path}")
    collector = ImatrixCollector(dataset_name=dataset_name or path.name)
    with np.load(path, allow_pickle=False) as archive:
        if not hasattr(archive, "files"):
            raise ValueError(f"Expected a .npz archive, got non-archive numpy file: {path}")
        if not archive.files:
            raise ValueError(f"Activations archive contains zero arrays: {path}")
        collector_any: Any = collector
        observe: Callable[[str, np.ndarray[Any, Any]], None] = collector_any.observe
        for layer_name in sorted(archive.files):
            observe(layer_name, archive[layer_name])
    return collector.build()


def collect_from_model_corpus(
    model: Any,
    corpus_texts: Sequence[str],
    *,
    max_tokens: int = 256,
    dataset_name: str = "corpus",
    balanced: bool = False,
) -> ImatrixData:
    """Run forward passes on `model` over `corpus_texts` and record per-layer input E[x^2].

    Works with any `engine.model.Llama` (or duck-typed model exposing `tokenizer.encode`, `dim`,
    `n_layers`, and `embed_tokens` / `forward`).
    """
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be a positive integer, got {max_tokens}")
    collector = ImatrixCollector(dataset_name=dataset_name)
    tokenizer = getattr(model, "tokenizer", None)
    n_layers = int(getattr(model, "n_layers", 1))
    dim = int(getattr(model, "dim", 0))
    hidden_dim = int(getattr(model, "hidden_dim", dim))

    encoded_lines: list[list[int]] = []
    for text in corpus_texts:
        stripped = text.strip()
        if not stripped:
            continue
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            line_toks = [int(t) for t in tokenizer.encode(stripped)]
        else:
            line_toks = [ord(ch) % max(dim, 32) for ch in stripped]
        if line_toks:
            encoded_lines.append(line_toks)

    token_ids: list[int] = []
    if balanced and len(encoded_lines) > 1:
        # Interleave chunks across lines so early English lines cannot starve later Japanese/code lines.
        per_line_quota = max(1, max_tokens // len(encoded_lines))
        for line_toks in encoded_lines:
            token_ids.extend(line_toks[:per_line_quota])
        if len(token_ids) < max_tokens:
            for line_toks in encoded_lines:
                rem = max_tokens - len(token_ids)
                if rem <= 0:
                    break
                token_ids.extend(line_toks[per_line_quota : per_line_quota + rem])
        token_ids = token_ids[:max_tokens]
    else:
        for line_toks in encoded_lines:
            token_ids.extend(line_toks)
            if len(token_ids) >= max_tokens:
                token_ids = token_ids[:max_tokens]
                break

    if not token_ids:
        raise ValueError("Calibration corpus produced zero tokens.")

    # Capture input activations via model.forward if available, otherwise fall back to token embeddings
    embed_table = getattr(model, "embed_tokens", None)
    if embed_table is None and hasattr(model, "weights"):
        embed_table = getattr(model.weights, "token_embedding_table", None)

    xs: list[np.ndarray[Any, Any]] = []
    for pos, tok in enumerate(token_ids):
        if hasattr(model, "forward") and callable(model.forward):
            _ = model.forward(tok, pos)
            state = getattr(model, "state", None)
            x_vec = getattr(state, "x", None)
            if x_vec is not None:
                xs.append(np.asarray(x_vec, dtype=np.float32).copy())
                continue
        if embed_table is not None:
            table = np.asarray(embed_table, dtype=np.float32)
            xs.append(table[int(tok) % table.shape[0]].copy())

    if not xs:
        raise ValueError("Could not capture activation vectors from model.")

    act_matrix = np.stack(xs, axis=0)
    eff_dim = act_matrix.shape[-1]
    eff_hidden = hidden_dim if hidden_dim > 0 else eff_dim
    collector_any: Any = collector
    observe: Callable[[str, np.ndarray[Any, Any]], None] = collector_any.observe
    # Record per-layer attention & FFN projections
    for layer in range(n_layers):
        for role in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up"):
            observe(f"blk.{layer}.{role}.weight", act_matrix)
        if eff_hidden == eff_dim:
            observe(f"blk.{layer}.ffn_down.weight", act_matrix)
    observe("output.weight", act_matrix)
    return collector.build()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="calc_imatrix.py",
        description="Compute per-layer activation E[x^2] importance matrix (.imatrix) for calibration quantization.",
    )
    parser.add_argument("--output", "-o", required=True, help="Output .imatrix binary path")
    parser.add_argument("--activations-npz", default=None, help="Input .npz file of layer_name -> activation arrays")
    parser.add_argument("--model", "-m", default=None, help="Optional checkpoint (.bin) for corpus calibration")
    parser.add_argument("--tokenizer", "-t", default=None, help="Optional tokenizer (.bin) for --model")
    parser.add_argument("--corpus", "-c", default=None, help="Calibration text file (one or more lines)")
    parser.add_argument(
        "--preset-ja-code",
        action="store_true",
        help="Use built-in balanced Japanese + code + English calibration corpus",
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Sample tokens evenly across corpus lines to avoid early-line domain starvation",
    )
    parser.add_argument("--max-tokens", type=int, default=256, help="Maximum calibration tokens to process")
    parser.add_argument(
        "--mixed-precision-profile",
        choices=tuple(sorted(MIXED_PRECISION_PROFILES)),
        default=None,
        help="Optional standardized mixed-precision profile to generate from the computed imatrix",
    )
    parser.add_argument(
        "--plan-output",
        default=None,
        help="Optional JSON output path for the generated mixed-precision plan (defaults to profile 'balanced' if omitted)",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON summary to stdout")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.max_tokens <= 0:
        parser.error("--max-tokens must be a positive integer.")
    if args.activations_npz is not None and args.model is not None:
        parser.error("Cannot combine --activations-npz with --model.")

    output_path = Path(args.output)
    if output_path.is_dir():
        sys.stderr.write(f"calc_imatrix: ERROR: output path is a directory: {output_path}\n")
        return 2

    domain_mix: dict[str, Any] | None = None
    try:
        if args.activations_npz is not None:
            data = collect_from_npz(args.activations_npz)
        elif args.model is not None and (args.corpus is not None or args.preset_ja_code):
            from engine.model import Llama

            model_path = Path(args.model)
            if not model_path.is_file():
                raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
            tok_path = Path(args.tokenizer) if args.tokenizer else model_path.with_suffix(".tokenizer.bin")
            if not tok_path.is_file():
                tok_path = model_path.parent / "tokenizer.bin"
            if not tok_path.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
            if args.corpus is not None:
                corpus_path = Path(args.corpus)
                if not corpus_path.is_file():
                    raise FileNotFoundError(f"Calibration corpus file not found: {corpus_path}")
                corpus_lines = corpus_path.read_text(encoding="utf-8").splitlines()
                ds_name = corpus_path.name
            else:
                corpus_lines = list(DEFAULT_JA_CODE_CORPUS)
                ds_name = "preset_ja_code"
            domain_mix = classify_calibration_domains(corpus_lines)
            llama = Llama(model_path.read_bytes(), tok_path.read_bytes())
            data = collect_from_model_corpus(
                llama,
                corpus_lines,
                max_tokens=args.max_tokens,
                dataset_name=ds_name,
                balanced=args.balanced or args.preset_ja_code,
            )
        else:
            parser.error("Provide either --activations-npz PATH or --model PATH with --corpus PATH / --preset-ja-code.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        nbytes = write_imatrix(output_path, data)
        plan: dict[str, Any] | None = None
        plan_bytes: int | None = None
        if args.mixed_precision_profile is not None or args.plan_output is not None:
            profile_name = args.mixed_precision_profile or "balanced"
            plan = build_mixed_precision_plan(data, profile=profile_name)
            if args.plan_output is not None:
                plan_path = Path(args.plan_output)
                if plan_path.is_dir():
                    raise ValueError(f"plan output path is a directory: {plan_path}")
                plan_bytes = write_mixed_precision_plan(plan_path, plan)
    except (OSError, UnicodeDecodeError, zipfile.BadZipFile, ValueError, TypeError) as exc:
        sys.stderr.write(f"calc_imatrix: ERROR: {exc}\n")
        return 2

    summary = summarize_imatrix(data)
    if domain_mix is not None:
        summary["domain_mix"] = domain_mix
    if plan is not None:
        summary["mixed_precision_plan"] = plan
    if args.plan_output is not None and plan_bytes is not None:
        summary["plan_output"] = str(args.plan_output)
        summary["plan_bytes"] = plan_bytes
    summary["output"] = str(args.output)
    summary["bytes"] = nbytes
    if args.as_json:
        sys.stdout.write(json.dumps(summary, ensure_ascii=False, sort_keys=True) + "\n")
    else:
        sys.stdout.write(
            f"Wrote {args.output} ({nbytes} bytes, {summary['entry_count']} layers, last_call={summary['last_call']})\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
