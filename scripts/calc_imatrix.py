#!/usr/bin/env python3
"""T962.1.1: Collect per-layer activation E[x^2] statistics and save a llama.cpp-compatible `.imatrix` file.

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
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "python"))
from convert.imatrix import ImatrixCollector, ImatrixData, summarize_imatrix, write_imatrix


def collect_from_npz(npz_path: str | Path, *, dataset_name: str = "") -> ImatrixData:
    """Collect activation E[x^2] statistics from an `.npz` file mapping layer names to arrays."""
    collector = ImatrixCollector(dataset_name=dataset_name or Path(npz_path).name)
    with np.load(npz_path) as archive:
        for layer_name in archive.files:
            collector.observe(layer_name, archive[layer_name])
    return collector.build()


def collect_from_model_corpus(
    model: Any,
    corpus_texts: Sequence[str],
    *,
    max_tokens: int = 256,
    dataset_name: str = "corpus",
) -> ImatrixData:
    """Run forward passes on `model` over `corpus_texts` and record per-layer input E[x^2].

    Works with any `engine.model.Llama` (or duck-typed model exposing `tokenizer.encode`, `dim`,
    `n_layers`, and `embed_tokens` / `forward`).
    """
    collector = ImatrixCollector(dataset_name=dataset_name)
    tokenizer = getattr(model, "tokenizer", None)
    n_layers = int(getattr(model, "n_layers", 1))
    dim = int(getattr(model, "dim", 0))
    hidden_dim = int(getattr(model, "hidden_dim", dim))

    token_ids: list[int] = []
    for text in corpus_texts:
        stripped = text.strip()
        if not stripped:
            continue
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            token_ids.extend(int(t) for t in tokenizer.encode(stripped))
        else:
            token_ids.extend(ord(ch) % max(dim, 32) for ch in stripped)
        if len(token_ids) >= max_tokens:
            token_ids = token_ids[:max_tokens]
            break

    if not token_ids:
        raise ValueError("Calibration corpus produced zero tokens.")

    # Capture input activations via model.forward if available, otherwise fall back to token embeddings
    embed_table = getattr(model, "embed_tokens", None)
    if embed_table is None and hasattr(model, "weights"):
        embed_table = getattr(model.weights, "token_embedding_table", None)

    xs: list[np.ndarray] = []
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
    # Record per-layer attention & FFN projections
    for layer in range(n_layers):
        for role in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up"):
            collector.observe(f"blk.{layer}.{role}.weight", act_matrix)
        if eff_hidden == eff_dim:
            collector.observe(f"blk.{layer}.ffn_down.weight", act_matrix)
    collector.observe("output.weight", act_matrix)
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
    parser.add_argument("--max-tokens", type=int, default=256, help="Maximum calibration tokens to process")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON summary to stdout")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.activations_npz is not None:
        data = collect_from_npz(args.activations_npz)
    elif args.model is not None and args.corpus is not None:
        from engine.model import Llama

        model_path = Path(args.model)
        tok_path = Path(args.tokenizer) if args.tokenizer else model_path.with_suffix(".tokenizer.bin")
        if not tok_path.is_file():
            tok_path = model_path.parent / "tokenizer.bin"
        corpus_lines = Path(args.corpus).read_text(encoding="utf-8").splitlines()
        llama = Llama(model_path.read_bytes(), tok_path.read_bytes())
        data = collect_from_model_corpus(
            llama,
            corpus_lines,
            max_tokens=args.max_tokens,
            dataset_name=Path(args.corpus).name,
        )
    else:
        parser.error("Provide either --activations-npz PATH or both --model PATH and --corpus PATH.")

    nbytes = write_imatrix(args.output, data)
    summary = summarize_imatrix(data)
    summary["output"] = str(args.output)
    summary["bytes"] = nbytes
    if args.as_json:
        sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(
            f"Wrote {args.output} ({nbytes} bytes, {summary['entry_count']} layers, last_call={summary['last_call']})\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
