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
import io
import json
import math
import struct
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray as _NDArray

NDArray = _NDArray[Any]

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

# the format and the arithmetic are shared with the converter, which also writes int8 directly
_SRC_PYTHON = str(Path(__file__).resolve().parent.parent / "src" / "python")
if _SRC_PYTHON not in sys.path:
    sys.path.insert(0, _SRC_PYTHON)

import llama2_convert as _l2c
import llm as _llm_mod
from _quantize_bench import (
    BENCH_FORMATS as BENCH_FORMATS,
)
from _quantize_bench import (
    DEFAULT_MAX_PPL_DELTA_PCT as DEFAULT_MAX_PPL_DELTA_PCT,
)
from _quantize_bench import (
    compute_perplexity as compute_perplexity,
)
from _quantize_bench import (
    pack_q6_k as pack_q6_k,
)
from _quantize_bench import (
    q4_k as q4_k,
)
from _quantize_bench import (
    q6_k as q6_k,
)
from _quantize_bench import (
    quantize_dequantize_matrix as quantize_dequantize_matrix,
)
from _quantize_bench import (
    quantize_int6_imatrix as quantize_int6_imatrix,
)
from _quantize_bench import (
    quantize_int8_imatrix as quantize_int8_imatrix,
)
from _quantize_bench import (
    quantize_mixed_precision_weights as quantize_mixed_precision_weights,
)
from _quantize_bench import (
    quantize_q4_k_imatrix as quantize_q4_k_imatrix,
)
from _quantize_bench import (
    resolve_importance as resolve_importance,
)
from _quantize_bench import (
    run_ppl_bench as run_ppl_bench,
)
from convert.imatrix import (
    MIXED_PRECISION_PROFILES as MIXED_PRECISION_PROFILES,
)
from convert.imatrix import (
    ImatrixCollector as ImatrixCollector,
)
from convert.imatrix import (
    ImatrixData as ImatrixData,
)
from convert.imatrix import (
    build_mixed_precision_plan as build_mixed_precision_plan,
)
from convert.imatrix import (
    read_imatrix as read_imatrix,
)
from convert.imatrix import (
    read_mixed_precision_plan as read_mixed_precision_plan,
)
from convert.imatrix import (
    resolve_layer_precision as resolve_layer_precision,
)
from convert.imatrix import (
    validate_mixed_precision_plan as validate_mixed_precision_plan,
)
from engine.packing import unpack6 as unpack6

_l2c_any: Any = _l2c
_llm_any: Any = _llm_mod
Writer: Any = _l2c_any.Writer
dtype_of: Callable[[Any], str] = _llm_any.dtype_of
file_size: Callable[..., int] = _llm_any.file_size
placed: Callable[..., list[Any]] = _llm_any.placed
tensor_rows: Callable[..., list[Any]] = _llm_any.tensor_rows


class File:
    """The Writer's sink: the checkpoint straight to a file, a tensor at a time. The file is made when the Writer
    opens it, after the dtype was found to suit the rows (int6 refuses rows that are not whole groups of 32)."""

    def __init__(self, path: str | Path) -> None:
        self.path: str | Path = path
        self.f: io.BufferedWriter | None = None

    def open(self, size: int, header: Any, dtype: Any, form: Any) -> None:
        del header, dtype, form
        self.f = io.BufferedWriter(io.FileIO(self.path, "wb"))
        self.f.truncate(size)

    def write(self, offset: int, raw: NDArray) -> None:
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
        "--mixed-precision-profile",
        choices=tuple(sorted(MIXED_PRECISION_PROFILES)),
        default=None,
        help="Standardized automatic mixed-precision profile (derives per-layer precision from --imatrix or bench activations)",
    )
    parser.add_argument(
        "--mixed-precision-plan",
        default=None,
        help="Path to a standardized mixed-precision plan JSON generated by calc_imatrix.py",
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


def quantize_checkpoint(
    input_path: str | Path,
    output_path: str | Path,
    dtype: str | None = "int8",
    *,
    imatrix_path: str | Path | None = None,
    mixed_precision_profile: str | None = None,
    mixed_precision_plan: str | Path | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Quantize a float32 legacy checkpoint and return imatrix / mixed-precision statistics."""
    if mixed_precision_profile is not None and mixed_precision_plan is not None:
        raise ValueError("Cannot combine mixed_precision_profile with mixed_precision_plan.")
    if dtype is not None and dtype not in ("auto", "int8", "int6"):
        raise ValueError(f"Unsupported target dtype: {dtype!r} (expected 'int8' or 'int6')")

    in_path = Path(input_path)
    out_path = Path(output_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input checkpoint not found: {in_path}")
    if in_path.resolve() == out_path.resolve():
        raise ValueError("input and output paths must be different")
    if in_path.stat().st_size < 28:
        raise ValueError("not a float32 legacy checkpoint: file shorter than 28-byte header")

    imatrix: ImatrixData | None = read_imatrix(imatrix_path) if imatrix_path is not None else None
    plan: dict[str, Any] | None = None
    if mixed_precision_plan is not None:
        if isinstance(mixed_precision_plan, Mapping):
            plan = validate_mixed_precision_plan(mixed_precision_plan)
        else:
            plan = read_mixed_precision_plan(mixed_precision_plan)
    elif mixed_precision_profile is not None:
        if imatrix is None:
            raise ValueError("--mixed-precision-profile requires --imatrix when quantizing a checkpoint.")
        plan = build_mixed_precision_plan(imatrix, profile=mixed_precision_profile)

    effective_dtype = dtype
    if effective_dtype is None or effective_dtype == "auto":
        effective_dtype = plan["checkpoint_dtype"] if plan is not None else "int8"
    if effective_dtype not in ("int8", "int6"):
        raise ValueError(f"Unsupported target dtype: {effective_dtype!r} (expected 'int8' or 'int6')")

    data = np.memmap(in_path, dtype=np.uint8, mode="r")  # one tensor in memory at a time
    header = struct.unpack_from("<7i", data[:28].tobytes(), 0)
    rows = tensor_rows(header)
    if file_size(rows, dtype_of("float32")) != len(data):
        raise ValueError("not a float32 legacy checkpoint")
    active_importance: list[NDArray | None] = [None]

    def _imatrix_quantize_rows(matrix_rows: NDArray, kind_name: str) -> tuple[NDArray, NDArray]:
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
        effective_dtype,
        sink=out,
        quantize_rows=_imatrix_quantize_rows if imatrix is not None else None,
    )
    matched_layers = 0
    fallback_layers = 0
    planned_dtype_counts: dict[str, int] = {}
    planned_matched = 0
    planned_fallback = 0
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
    if plan is not None:
        for row in rows:
            if len(row.shape) == 3:
                for layer in range(row.shape[0]):
                    dt, ok = resolve_layer_precision(plan, f"{row.name}.{layer}")
                    planned_dtype_counts[dt] = planned_dtype_counts.get(dt, 0) + 1
                    if ok:
                        planned_matched += 1
                    else:
                        planned_fallback += 1
            elif len(row.shape) == 2:
                dt, ok = resolve_layer_precision(plan, row.name)
                planned_dtype_counts[dt] = planned_dtype_counts.get(dt, 0) + 1
                if ok:
                    planned_matched += 1
                else:
                    planned_fallback += 1

    result: dict[str, Any] = {
        "matched_layers": matched_layers,
        "fallback_layers": fallback_layers,
        "dtype": effective_dtype,
    }
    if plan is not None:
        result["mixed_precision_profile"] = plan["profile"]
        result["planned_matched_layers"] = planned_matched
        result["planned_fallback_layers"] = planned_fallback
        result["planned_dtype_counts"] = dict(sorted(planned_dtype_counts.items()))
        result["estimated_bits_per_weight"] = plan["estimated_bits_per_weight"]
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.bench_ppl:
        if args.max_ppl_delta is not None and not math.isfinite(args.max_ppl_delta):
            parser.error("--max-ppl-delta must be a finite number")
        formats = [f.strip() for f in args.bench_formats.split(",") if f.strip()]
        try:
            loaded_plan = read_mixed_precision_plan(args.mixed_precision_plan) if args.mixed_precision_plan else None
            report = run_ppl_bench(
                formats,
                max_ppl_delta_pct=args.max_ppl_delta,
                seed=args.seed,
                mixed_precision_profile=args.mixed_precision_profile,
                mixed_precision_plan=loaded_plan,
            )
        except (FileNotFoundError, ValueError) as exc:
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
    if args.mixed_precision_plan is not None and not Path(args.mixed_precision_plan).is_file():
        parser.error(f"mixed-precision plan file not found: {args.mixed_precision_plan}")
    try:
        stats = quantize_checkpoint(
            args.input,
            args.output,
            args.dtype,
            imatrix_path=args.imatrix,
            mixed_precision_profile=args.mixed_precision_profile,
            mixed_precision_plan=args.mixed_precision_plan,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
