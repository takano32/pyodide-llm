# scripts/quantize.py
# Turn a llama2.c "legacy" float32 checkpoint into this project's int8 variant, about 3.5x smaller:
# the matrices become int8 with one float32 scale per group of 32 values (as llama2.c's export.py does for
# runq.c), the norm weights stay float32, and the RoPE tables are dropped because llm.py computes them.
# Measured on stories15M: perplexity +0.04%. It runs when the site is deployed.
#
#   python3 scripts/quantize.py <in: float32 checkpoint> <out: int8 checkpoint> [int8 | int6] [--imatrix PATH]
#
# int6 (T98): six bits a value, 32 values packed into 24 bytes (llm.pack6), the same float32 scales.
# (T640.8) The converter's Writer writes the file: it asks every row how it is stored in the dtype (engine/layout.py's
# kind_of(): a matrix packed, a vector float32, a RoPE table left out) and packs it as the converter does, so the
# file is the converter's to the byte.
# (T962.2.3) Passing --imatrix <path> loads a llama.cpp-compatible .imatrix file and optimizes int6/int8 group scales
# with per-layer activation importance E[x^2], falling back safely to uniform weights for missing layers.
from __future__ import annotations

import argparse
import math
import struct
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

# the format and the arithmetic are shared with the converter, which also writes int8 directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "python"))
from convert.imatrix import ImatrixData, read_imatrix, resolve_importance
from convert.superblocks import quantize_int6_imatrix, quantize_int8_imatrix
from llama2_convert import Writer
from llm import dtype_of, file_size, placed, tensor_rows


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
        description="Quantize a legacy float32 checkpoint to int8 or int6 (optionally with --imatrix calibration).",
    )
    parser.add_argument("input", help="Input float32 legacy checkpoint path")
    parser.add_argument("output", help="Output quantized checkpoint path")
    parser.add_argument("dtype", nargs="?", choices=("int8", "int6"), default="int8", help="Target dtype (int8 or int6)")
    parser.add_argument(
        "--imatrix",
        default=None,
        help="Optional llama.cpp-compatible .imatrix binary path for importance-weighted scale optimization",
    )
    return parser


def quantize_checkpoint(
    input_path: str | Path,
    output_path: str | Path,
    dtype: str = "int8",
    *,
    imatrix_path: str | Path | None = None,
) -> dict[str, int]:
    """Quantize a float32 legacy checkpoint and return imatrix match/fallback layer statistics."""
    data = np.memmap(input_path, dtype=np.uint8, mode="r")  # one tensor in memory at a time
    header = struct.unpack_from("<7i", data[:28].tobytes(), 0)
    rows = tensor_rows(header)
    assert file_size(rows, dtype_of("float32")) == len(data), "not a float32 legacy checkpoint"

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
    quantize_checkpoint(args.input, args.output, args.dtype, imatrix_path=args.imatrix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
