# scripts/quantize.py
# Turn a llama2.c "legacy" float32 checkpoint into this project's int8 variant, about 3.5x smaller:
# the matrices become int8 with one float32 scale per group of 32 values (as llama2.c's export.py does for
# runq.c), the norm weights stay float32, and the RoPE tables are dropped because llm.py computes them.
# Measured on stories15M: perplexity +0.04%. It runs when the site is deployed.
#
#   python3 scripts/quantize.py <in: float32 checkpoint> <out: int8 checkpoint> [int8 | int6] [--imatrix PATH]
#   python3 scripts/quantize.py --bench-ppl [--bench-formats int8,int6,q4_k,q6_k] [--max-ppl-delta PCT] [--json]
#
# int6 (T98): six bits a value, 32 values packed into 24 bytes (llm.pack6), the same float32 scales.
# (T640.8) The converter's Writer writes the file: it asks every row how it is stored in the dtype (engine/layout.py's
# kind_of(): a matrix packed, a vector float32, a RoPE table left out) and packs it as the converter does, so the
# file is the converter's to the byte.
# (T962.2.3) Passing --imatrix <path> loads a llama.cpp-compatible .imatrix file and optimizes int6/int8 group scales
# with per-layer activation importance E[x^2], falling back safely to uniform weights for missing layers.
# (T1146) Passing --bench-ppl runs a lightweight (<1s) perplexity degradation benchmark across int8, int6, Q4_K,
# and Q6_K against an FP32 baseline and exits non-zero if any format exceeds its PPL degradation threshold.
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

# the format and the arithmetic are shared with the converter, which also writes int8 directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "python"))
from convert.imatrix import ImatrixData, read_imatrix, resolve_importance
from convert.superblocks import (
    pack_q6_k,
    q4_k,
    q6_k,
    quantize_int6_imatrix,
    quantize_int8_imatrix,
    quantize_q4_k_imatrix,
)
from engine.packing import unpack6
from llama2_convert import Writer
from llm import dtype_of, file_size, placed, tensor_rows

BENCH_FORMATS = ("int8", "int6", "q4_k", "q6_k")
DEFAULT_MAX_PPL_DELTA_PCT: dict[str, float] = {
    "int8": 1.0,
    "int6": 2.0,
    "q6_k": 2.0,
    "q4_k": 10.0,
}


class File:
    """The Writer's sink: the checkpoint straight to a file, a tensor at a time. The file is made when the Writer
    opens it, after the dtype was found to suit the rows (int6 refuses rows that are not whole groups of 32)."""

    def __init__(self, path):
        self.path, self.f = path, None

    def open(self, size, header, dtype, form):
        self.f = open(self.path, "wb")  # noqa: SIM115 (closed in close())
        self.f.truncate(size)

    def write(self, offset, raw):
        assert self.f is not None
        self.f.seek(offset)
        self.f.write(raw.tobytes())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantize.py",
        description="Quantize a legacy float32 checkpoint to int8/int6 or run a lightweight PPL degradation benchmark.",
    )
    parser.add_argument("input", nargs="?", help="Input float32 legacy checkpoint path")
    parser.add_argument("output", nargs="?", help="Output quantized checkpoint path")
    parser.add_argument("dtype", nargs="?", choices=("int8", "int6"), default="int8", help="Target dtype (int8 or int6)")
    parser.add_argument(
        "--imatrix",
        default=None,
        help="Optional llama.cpp-compatible .imatrix binary path for importance-weighted scale optimization",
    )
    parser.add_argument(
        "--bench-ppl",
        action="store_true",
        help="Run lightweight autoregressive PPL degradation check across int8, int6, Q4_K, and Q6_K",
    )
    parser.add_argument(
        "--bench-formats",
        default=",".join(BENCH_FORMATS),
        help="Comma-separated quantization formats to evaluate in --bench-ppl mode (default: int8,int6,q4_k,q6_k)",
    )
    parser.add_argument(
        "--max-ppl-delta",
        type=float,
        default=None,
        help="Override maximum allowed relative PPL increase (%%) across all evaluated formats",
    )
    parser.add_argument("--seed", type=int, default=1146, help="Deterministic RNG seed for --bench-ppl")
    parser.add_argument("--json", action="store_true", help="Emit JSON output in --bench-ppl mode")
    return parser


def _dequantize_packed_int6(packed: np.ndarray, scales: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Unpack 6-bit packed bytes via engine.packing.unpack6 with group-32 float32 scales."""
    vals = unpack6(np.asarray(packed, dtype=np.uint8).reshape(-1)).reshape(rows, cols // 32, 32).astype(np.float32)
    sc = np.asarray(scales, dtype=np.float32).reshape(rows, cols // 32, 1)
    return (vals * sc).reshape(rows, cols)


def quantize_dequantize_matrix(weight: np.ndarray, fmt: str) -> np.ndarray:
    """Round-trip a 2D float32 weight matrix through int8, int6, q4_k, or q6_k."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {w.shape}")
    rows, cols = w.shape
    fmt_key = fmt.lower()
    if fmt_key == "int8":
        q, sc = quantize_int8_imatrix(w, None)
        return (q.reshape(rows, cols // 32, 32).astype(np.float32) * sc.reshape(rows, cols // 32, 1)).reshape(rows, cols)
    if fmt_key == "int6":
        packed, sc = quantize_int6_imatrix(w, None)
        return _dequantize_packed_int6(packed, sc, rows, cols)
    if fmt_key == "q4_k":
        raw = quantize_q4_k_imatrix(w, None)
        blocks = np.frombuffer(raw.tobytes(), dtype=np.uint8).reshape(rows * (cols // 256), 144)
        return q4_k(blocks).reshape(rows, cols).astype(np.float32)
    if fmt_key == "q6_k":
        raw = pack_q6_k(w)
        blocks = np.frombuffer(raw.tobytes(), dtype=np.uint8).reshape(rows * (cols // 256), 210)
        return q6_k(blocks).reshape(rows, cols).astype(np.float32)
    raise ValueError(f"Unsupported benchmark quantization format: {fmt!r} (expected one of {BENCH_FORMATS})")


def _rmsnorm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _forward_tiny_lm(weights: dict[str, np.ndarray], token_ids: Sequence[int]) -> np.ndarray:
    """Deterministic 2-layer SwiGLU transformer forward pass returning logits [T, V]."""
    x = weights["embed"][np.asarray(token_ids, dtype=np.int64)]  # [T, D]
    t_len, dim = x.shape
    scale = 1.0 / math.sqrt(float(dim))
    causal_mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)

    for layer in range(2):
        h = _rmsnorm(x)
        q = h @ weights[f"l{layer}.wq"].T
        k = h @ weights[f"l{layer}.wk"].T
        v = h @ weights[f"l{layer}.wv"].T
        scores = (q @ k.T) * scale + causal_mask
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        attn = (probs @ v) @ weights[f"l{layer}.wo"].T
        x = x + attn

        h2 = _rmsnorm(x)
        gate = _silu(h2 @ weights[f"l{layer}.w1"].T)
        up = h2 @ weights[f"l{layer}.w3"].T
        x = x + (gate * up) @ weights[f"l{layer}.w2"].T

    return _rmsnorm(x) @ weights["lm_head"].T


def compute_perplexity(logits: np.ndarray, target_ids: Sequence[int]) -> float:
    """Compute autoregressive perplexity exp(mean(cross_entropy)) over [T, V] logits."""
    if len(target_ids) == 0:
        raise ValueError("target_ids must be non-empty")
    arr = np.asarray(logits, dtype=np.float64)
    if arr.shape[0] != len(target_ids):
        raise ValueError(f"logits length {arr.shape[0]} != target_ids length {len(target_ids)}")
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    nll = -log_probs[np.arange(len(target_ids)), np.asarray(target_ids, dtype=np.int64)]
    return float(math.exp(float(np.mean(nll))))


def run_ppl_bench(
    formats: Sequence[str] = BENCH_FORMATS,
    *,
    max_ppl_delta_pct: float | None = None,
    seed: int = 1146,
    vocab_size: int = 64,
    dim: int = 256,
    seq_len: int = 32,
) -> dict[str, Any]:
    """Run a fast (<1s) deterministic PPL degradation benchmark across int8, int6, Q4_K, and Q6_K (T1146)."""
    if dim % 256 != 0:
        raise ValueError(f"dim must be a multiple of 256 for Q4_K/Q6_K superblocks, got {dim}")
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    fmt_list = [f.strip().lower() for f in formats if f.strip()]
    if not fmt_list:
        raise ValueError("At least one quantization format is required")
    for fmt in fmt_list:
        if fmt not in BENCH_FORMATS:
            raise ValueError(f"Unsupported format {fmt!r}; expected one of {BENCH_FORMATS}")

    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    std = 1.0 / math.sqrt(float(dim))
    base_weights: dict[str, np.ndarray] = {
        "embed": rng.normal(0.0, std, size=(vocab_size, dim)).astype(np.float32),
        "lm_head": rng.normal(0.0, std, size=(vocab_size, dim)).astype(np.float32),
    }
    for layer in range(2):
        for proj in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
            base_weights[f"l{layer}.{proj}"] = rng.normal(0.0, std, size=(dim, dim)).astype(np.float32)

    tokens = [int(x) for x in rng.integers(0, vocab_size, size=seq_len + 1)]
    inputs, targets = tokens[:-1], tokens[1:]

    fp32_logits = _forward_tiny_lm(base_weights, inputs)
    fp32_ppl = compute_perplexity(fp32_logits, targets)

    results: list[dict[str, Any]] = []
    all_passed = True
    for fmt in fmt_list:
        t0 = time.perf_counter()
        q_weights = {
            name: (quantize_dequantize_matrix(mat, fmt) if name != "embed" else mat)
            for name, mat in base_weights.items()
        }
        q_logits = _forward_tiny_lm(q_weights, inputs)
        q_ppl = compute_perplexity(q_logits, targets)
        delta_pct = ((q_ppl - fp32_ppl) / fp32_ppl) * 100.0 if fp32_ppl > 0 else 0.0
        max_logit_err = float(np.max(np.abs(q_logits - fp32_logits)))
        threshold = DEFAULT_MAX_PPL_DELTA_PCT[fmt] if max_ppl_delta_pct is None else float(max_ppl_delta_pct)
        passed = math.isfinite(q_ppl) and delta_pct <= threshold
        if not passed:
            all_passed = False
        results.append(
            {
                "format": fmt,
                "ppl_fp32": round(fp32_ppl, 6),
                "ppl_quant": round(q_ppl, 6),
                "ppl_delta_pct": round(delta_pct, 4),
                "max_allowed_delta_pct": threshold,
                "max_logit_abs_err": round(max_logit_err, 6),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "passed": passed,
            }
        )

    return {
        "seed": seed,
        "dim": dim,
        "vocab_size": vocab_size,
        "seq_len": seq_len,
        "ppl_fp32": round(fp32_ppl, 6),
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "passed": all_passed,
        "results": results,
    }


def quantize_checkpoint(
    input_path: str | Path,
    output_path: str | Path,
    dtype: str = "int8",
    *,
    imatrix_path: str | Path | None = None,
) -> dict[str, int]:
    """Quantize a float32 legacy checkpoint and return imatrix match/fallback layer statistics."""
    if dtype not in ("int8", "int6"):
        raise ValueError(f"Unsupported target dtype: {dtype!r} (expected 'int8' or 'int6')")
    in_path = Path(input_path)
    out_path = Path(output_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input checkpoint not found: {in_path}")
    if in_path.resolve() == out_path.resolve():
        raise ValueError("input and output paths must be different")
    if in_path.stat().st_size < 28:
        raise ValueError("not a float32 legacy checkpoint: file shorter than 28-byte header")

    data = np.memmap(in_path, dtype=np.uint8, mode="r")  # one tensor in memory at a time
    header = struct.unpack_from("<7i", data[:28].tobytes(), 0)
    rows = tensor_rows(header)
    if file_size(rows, dtype_of("float32")) != len(data):
        raise ValueError("not a float32 legacy checkpoint")

    imatrix: ImatrixData | None = read_imatrix(imatrix_path) if imatrix_path is not None else None
    active_importance: list[np.ndarray | None] = [None]

    def _imatrix_quantize_rows(matrix_rows: np.ndarray, kind_name: str):
        imp = active_importance[0]
        if kind_name == "int6":
            return quantize_int6_imatrix(matrix_rows, imp)
        if kind_name == "int8":
            return quantize_int8_imatrix(matrix_rows, imp)
        raise ValueError(f"Unsupported imatrix quantization kind: {kind_name}")

    out = File(output_path)
    writer = Writer(
        None,
        header,
        dtype,
        sink=out,
        quantize_rows=_imatrix_quantize_rows if imatrix is not None else None,
    )
    matched_layers = 0
    fallback_layers = 0
    try:
        assert out.f is not None
        with out.f:
            for index, place in enumerate(placed(rows, dtype_of("float32"))):
                tensor = np.frombuffer(data, dtype=np.float32, count=math.prod(place.row.shape), offset=place.offset)
                if imatrix is not None and len(place.row.shape) == 3:
                    n_layers = place.row.shape[0]
                    in_features = place.row.shape[-1]
                    per_layer = math.prod(place.row.shape[1:])
                    for layer in range(n_layers):
                        imp_vec, matched = resolve_importance(imatrix, f"{place.row.name}.{layer}", in_features)
                        if matched:
                            matched_layers += 1
                        else:
                            fallback_layers += 1
                        active_importance[0] = imp_vec
                        writer.write(index, layer * per_layer, tensor[layer * per_layer : (layer + 1) * per_layer])
                    active_importance[0] = None
                elif imatrix is not None and len(place.row.shape) == 2:
                    in_features = place.row.shape[-1]
                    imp_vec, matched = resolve_importance(imatrix, place.row.name, in_features)
                    if matched:
                        matched_layers += 1
                    else:
                        fallback_layers += 1
                    active_importance[0] = imp_vec
                    writer.write(index, 0, tensor)
                    active_importance[0] = None
                else:
                    active_importance[0] = None
                    writer.write(index, 0, tensor)
    except BaseException:
        # the file is made at its full size before it is written (zeros), so one left half-written would pass for a
        # checkpoint, and make would take it for done
        Path(out.path).unlink(missing_ok=True)
        raise
    return {"matched_layers": matched_layers, "fallback_layers": fallback_layers}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.bench_ppl:
        if args.max_ppl_delta is not None and not math.isfinite(args.max_ppl_delta):
            parser.error("--max-ppl-delta must be a finite number")
        formats = [f.strip() for f in args.bench_formats.split(",") if f.strip()]
        try:
            report = run_ppl_bench(formats, max_ppl_delta_pct=args.max_ppl_delta, seed=args.seed)
        except ValueError as exc:
            parser.error(str(exc))
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"quantize --bench-ppl: fp32_ppl={report['ppl_fp32']:.4f} "
                f"(elapsed={report['elapsed_ms']:.1f}ms, passed={report['passed']})"
            )
            for row in report["results"]:
                status = "OK" if row["passed"] else "FAIL"
                print(
                    f"  [{status}] {row['format']:4s}: ppl={row['ppl_quant']:.4f} "
                    f"(delta={row['ppl_delta_pct']:+.4f}%, limit={row['max_allowed_delta_pct']:.2f}%, "
                    f"max_logit_err={row['max_logit_abs_err']:.5f}, {row['elapsed_ms']:.1f}ms)"
                )
        return 0 if report["passed"] else 1

    if not args.input or not args.output:
        parser.error("the following arguments are required: input, output (unless --bench-ppl is set)")
    if not Path(args.input).is_file():
        parser.error(f"input checkpoint not found: {args.input}")
    if Path(args.input).resolve() == Path(args.output).resolve():
        parser.error("input and output paths must be different")
    if args.imatrix is not None and not Path(args.imatrix).is_file():
        parser.error(f"imatrix file not found: {args.imatrix}")
    try:
        quantize_checkpoint(args.input, args.output, args.dtype, imatrix_path=args.imatrix)
    except ValueError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
