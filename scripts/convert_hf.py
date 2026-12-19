# scripts/convert_hf.py
# Convert a Hugging Face Llama checkpoint into what llm.py loads, with nothing but NumPy:
#   <out>.bin            llama2.c "legacy" checkpoint (7 int header, then the tensors): float32, float16 or int8
#   <out>.tokenizer.bin  llama2.c tokenizer format, from the sentencepiece model or the tokenizer.json
# It runs when the site is deployed, so no converted binary has to live in the repository. The conversion itself
# is src/python/llama2_convert.py, which the page uses too: this file adds what only the build needs, the files of a
# directory and PyTorch's pickle format.
#
#   python3 scripts/convert_hf.py <directory with config.json, pytorch_model.bin | model.safetensors | shards with an index,
#                          tokenizer.json | tokenizer.model | spiece.model> <out> [float32|float16|int8] [max seq_len]
#   python3 scripts/convert_hf.py --dry-run [--json] <directory> [out] [float32|float16|int8] [max seq_len]
from __future__ import annotations

import argparse
import json
import pickle
import sys
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "python"))
# (parts, read as the parts read one another: the window does not hand them out)
import llama2_convert as _l2c
from convert import vocabulary as _vocab_mod
from convert.conduct import TOKENIZERS
from convert.manifest import DEFAULT_CHUNK_SIZE, verify_manifest, write_manifest
from convert.tokenizer import Later, Only

_vocab_any: Any = _vocab_mod
_l2c_any: Any = _l2c
vocabulary_of: Callable[..., Any] = _vocab_any.vocabulary_of
Arrays: Any = _l2c_any.Arrays
Safetensors: Any = _l2c_any.Safetensors
Shards: Any = _l2c_any.Shards
bfloat16: Callable[[bytes], np.ndarray[Any, Any]] = _l2c_any.bfloat16
checkpoint_form: Callable[..., Any] = _l2c_any.checkpoint_form
checkpoint_header: Callable[..., Any] = _l2c_any.checkpoint_header
checkpoint_size: Callable[..., int] = _l2c_any.checkpoint_size
convert_weights: Callable[..., Any] = _l2c_any.convert_weights
family_of: Callable[..., Any] = _l2c_any.family_of
normalize: Callable[..., dict[str, Any]] = _l2c_any.normalize

# Deterministic throughput estimates (bytes/sec) for --dry-run conversion time estimation (T1150)
_DRY_RUN_THROUGHPUT_BPS = {
    "float32": 180 * 1024 * 1024,
    "float16": 140 * 1024 * 1024,
    "int8": 45 * 1024 * 1024,
}
VALID_DTYPES = ("float32", "float16", "int8")


# ------------------------------------------------------------------------------------------------ weights
def load_torch_pickle(path: str | Path) -> dict[str, np.ndarray[Any, Any]]:
    """Read a PyTorch zip checkpoint without PyTorch. Only tensor-rebuilding globals are allowed to unpickle."""
    with zipfile.ZipFile(path) as archive:
        prefix = next(name for name in archive.namelist() if name.endswith("/data.pkl"))[
            : -len("data.pkl")
        ]

        def _read_f32(raw: bytes) -> np.ndarray[Any, Any]:
            return np.frombuffer(raw, dtype=np.float32)

        def _read_f16(raw: bytes) -> np.ndarray[Any, Any]:
            return np.frombuffer(raw, dtype=np.float16)

        readers: dict[str, Callable[[bytes], np.ndarray[Any, Any]]] = {
            "FloatStorage": _read_f32,
            "HalfStorage": _read_f16,
            "BFloat16Storage": bfloat16,
        }

        def rebuild_tensor(
            storage: np.ndarray[Any, Any],
            storage_offset: int,
            size: Sequence[int],
            stride: Sequence[int],
            *unused: Any,
        ) -> np.ndarray[Any, Any]:
            del unused
            array = storage[storage_offset : storage_offset + int(np.prod(size))].reshape(size)
            assert tuple(stride) == tuple(s // array.itemsize for s in array.strides), (
                "non-contiguous tensor"
            )
            return array

        class Unpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                if (module, name) == ("collections", "OrderedDict"):
                    return dict
                if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                    return rebuild_tensor
                if module == "torch" and name in readers:
                    return readers[name]
                raise pickle.UnpicklingError(f"refusing to load {module}.{name}")

            def persistent_load(self, pid: Any) -> Any:
                _, reader, key, _, _ = pid
                return reader(archive.read(f"{prefix}data/{key}"))

        return Unpickler(archive.open(f"{prefix}data.pkl")).load()


def _slice_reader(data: np.memmap[Any, Any]) -> Callable[[int, int], np.ndarray[Any, Any]]:
    def _read(offset: int, length: int) -> np.ndarray[Any, Any]:
        return data[offset : offset + length]

    return _read


def open_source(directory: str | Path) -> Any:
    """Open the weight source of a Hugging Face checkpoint directory without reading all tensor bodies."""
    directory = Path(directory)
    safetensors = directory / "model.safetensors"
    index = directory / "model.safetensors.index.json"
    pytorch_bin = directory / "pytorch_model.bin"
    if safetensors.is_file():
        # read piece by piece, never as a whole
        data = np.memmap(safetensors, dtype=np.uint8, mode="r")
        return Safetensors(_slice_reader(data))
    if index.is_file():
        # split over several files (T105): the index says which; each is read like the one file above
        files = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        maps = [np.memmap(directory / name, dtype=np.uint8, mode="r") for name in files]
        return Shards([Safetensors(_slice_reader(data)) for data in maps])
    if pytorch_bin.is_file():
        return Arrays(load_torch_pickle(pytorch_bin))
    raise FileNotFoundError(
        f"{directory} has no weight files: expected model.safetensors, model.safetensors.index.json, or pytorch_model.bin"
    )


def estimate_conversion_seconds(output_bytes: int, dtype_name: str | np.dtype[Any]) -> float:
    """Estimate wall-clock conversion time in seconds from output size and target quantization dtype."""
    bps = _DRY_RUN_THROUGHPUT_BPS.get(str(dtype_name), 80 * 1024 * 1024)
    return round(max(0.01, int(output_bytes) / bps), 2)


def dry_run(directory: str | Path, dtype: str | np.dtype[Any] = "float32", max_seq_len: int = 2048) -> dict[str, Any]:
    """Inspect a Hugging Face model directory and return a dry-run conversion plan without writing files."""
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    norm = normalize(config)
    source = open_source(directory)
    dtype_obj = np.dtype(dtype)
    dtype_name = str(dtype_obj)
    header = checkpoint_header(norm, source, max_seq_len)
    form = checkpoint_form(config, source)
    size = int(checkpoint_size(header, dtype_name, form))
    return {
        "directory": str(directory),
        "model_type": norm.get("model_type", "unknown"),
        "arch": family_of(norm).arch,
        "dtype": dtype_name,
        "quantization": dtype_name,
        "max_seq_len": int(max_seq_len),
        "vocab_size": int(norm["vocab_size"]),
        "tied_embeddings": bool(header[5] > 0),
        "output_bytes": size,
        "output_mib": round(size / (1024 * 1024), 3),
        "estimated_seconds": estimate_conversion_seconds(size, dtype_name),
        "tokenizer_candidates": [name for name in TOKENIZERS if (directory / name).exists()],
        "options_note": options_note(directory),
    }


def convert(directory: Path, out_path: str | Path, dtype: str | np.dtype[Any], max_seq_len: int) -> int:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    source = open_source(directory)
    # a GPT-2 or a GPT-NeoX has more tensors than a Llama of the same header, a Qwen3 the norms of q and k and maybe
    # heads of another size (T124): the size needs what the header cannot say
    size = checkpoint_size(
        checkpoint_header(normalize(config), source, max_seq_len),
        dtype,
        checkpoint_form(config, source),
    )
    out = np.memmap(out_path, dtype=np.uint8, mode="w+", shape=(size,))
    convert_weights(source, config, dtype, max_seq_len, out)
    out.flush()
    return int(normalize(config)["vocab_size"])  # a Qwen3.5 has it one level down (T229)


def tokenizer_of(name: str, data: bytes, vocab_size: int, last: bool = True) -> bytes:
    """tokenizer.bin of one candidate's bytes, by its name: what the page's conversion makes of it (T640.7: the one
    reader, convert/vocabulary.py's VOCABULARIES, by convert.vocabulary's vocabulary_of()). The bytes do not hang on
    tokenizer_config.json, which only the options read. last: see Conversion (T257's Later)."""
    return bytes(vocabulary_of(data, name, vocab_size, last=last).tokenizer)


def convert_tokenizer(directory: Path, out_path: str | Path, vocab_size: int) -> None:
    """The tokenizer of the directory, as the page's conduct picks it (convert.conduct's tokenized()): of the candidates
    in its order (T374.2.3: convert.conduct's TOKENIZERS, the one list), the first that is there and that the converter
    reads, and a tokenizer.json that writes out a sentencepiece model with its dummy prefix only where no candidate
    after it will do (T257). Where none will do, the refusal of one that is there says why; where a later one does, a
    line on stderr says which was left and why (T414)."""
    refusal: Exception | None = None
    left: list[tuple[str, Exception]] = []
    later: tuple[str, bytes, Later] | None = None
    for name in TOKENIZERS:
        if not (directory / name).exists():
            continue
        data = (directory / name).read_bytes()
        try:
            vocabulary = tokenizer_of(name, data, vocab_size, last=False)
            break
        except Later as error:
            later = later or (name, data, error)
        except Only:  # (T659: no other is read in its place)
            raise
        except Exception as error:  # (whatever it was refused with: the next candidate may do)
            refusal = refusal or error
            left.append((name, error))
    else:
        if not later:
            raise refusal or FileNotFoundError(
                f"{directory} has no tokenizer: none of {', '.join(TOKENIZERS)}"
            )
        name, data, _ = later
        vocabulary = tokenizer_of(name, data, vocab_size)
    if later and later[0] != name:
        left.append((later[0], later[2]))
    for skipped, error in left:
        print(
            f"{directory / skipped}: not read ({type(error).__name__}: {' '.join(str(error).split())}), so the tokenizer is {name}",
            file=sys.stderr,
        )
    Path(out_path).write_bytes(vocabulary)


def options_note(directory: Path) -> str | None:
    """T255: the file of a SmolLM3 is a Llama's, and only the options (src/models.ts) say which layers RoPE leaves alone: a
    model listed without them runs as a Llama, writes worse text and throws nothing. The line to say it, or None."""
    config = normalize(json.loads((directory / "config.json").read_text(encoding="utf-8")))
    left = family_of(config).options(config).get("unturned", [])
    return (
        f"options: unturned {left} (to be given to the engine with the file: the file does not say it)"
        if left
        else None
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a Hugging Face checkpoint directory to llama2.c binary format."
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=None,
        help="Input directory containing config.json and weights",
    )
    parser.add_argument(
        "out", nargs="?", default=None, help="Output path prefix (omittable with --dry-run)"
    )
    parser.add_argument(
        "dtype", nargs="?", default=None, help="Target dtype (float32|float16|int8)"
    )
    parser.add_argument(
        "max_seq_len", nargs="?", type=int, default=None, help="Maximum sequence length"
    )
    parser.add_argument(
        "--dtype", dest="dtype_opt", default=None, help="Target dtype (float32|float16|int8)"
    )
    parser.add_argument(
        "--max-seq-len", dest="max_seq_len_opt", type=int, default=None, help="Maximum sequence length"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate output size and conversion time without writing files",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output (with --dry-run / --verify-manifest)",
    )
    parser.add_argument(
        "--manifest",
        action="store_true",
        help="Write <out>.manifest.json with per-8-MiB SHA-256 digests",
    )
    parser.add_argument(
        "--manifest-chunk-bytes",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Chunk size in bytes for --manifest (default 8 MiB)",
    )
    parser.add_argument(
        "--verify-manifest",
        type=Path,
        default=None,
        help="Verify converted checkpoint files against a manifest JSON",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.verify_manifest is not None:
        if not args.verify_manifest.is_file():
            print(f"convert_hf: manifest file not found: {args.verify_manifest}", file=sys.stderr)
            return 1
        try:
            result = verify_manifest(args.verify_manifest)
        except (OSError, ValueError, KeyError) as exc:
            print(f"convert_hf: failed to verify manifest: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        elif result["ok"]:
            print(
                f"manifest ok: {result['checked_files']} files, {result['checked_chunks']} chunks verified"
            )
        else:
            print(
                f"manifest FAILED: {len(result['corrupted_chunks'])} corrupted chunks, {len(result['errors'])} errors",
                file=sys.stderr,
            )
        return 0 if result["ok"] else 1
    if args.directory is None:
        parser.error("the following arguments are required: directory")
    dtype_str = args.dtype_opt or args.dtype or "float32"
    if dtype_str not in VALID_DTYPES:
        parser.error(f"invalid dtype {dtype_str!r}: choose from {', '.join(VALID_DTYPES)}")
    max_seq_len = (
        args.max_seq_len_opt
        if args.max_seq_len_opt is not None
        else (args.max_seq_len if args.max_seq_len is not None else 2048)
    )
    if max_seq_len <= 0:
        parser.error(f"max_seq_len must be a positive integer (got {max_seq_len})")
    if args.manifest_chunk_bytes <= 0:
        parser.error(
            f"--manifest-chunk-bytes must be a positive integer (got {args.manifest_chunk_bytes})"
        )

    if not args.directory.is_dir():
        print(f"convert_hf: input directory does not exist: {args.directory}", file=sys.stderr)
        return 1
    if not (args.directory / "config.json").is_file():
        print(f"convert_hf: missing config.json in {args.directory}", file=sys.stderr)
        return 1

    if args.dry_run:
        try:
            report = dry_run(args.directory, dtype_str, max_seq_len)
        except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
            print(f"convert_hf: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(
                f"dry-run {report['directory']}: {report['output_bytes']:,} bytes "
                f"({report['quantization']}, ~{report['estimated_seconds']}s), "
                f"arch={report['arch']}, vocabulary={report['vocab_size']}"
            )
            if report["options_note"]:
                print(report["options_note"])
        return 0

    if not args.out:
        parser.error("the following arguments are required: out")

    dtype = np.dtype(dtype_str)
    try:
        vocab_size = convert(args.directory, f"{args.out}.bin", dtype, max_seq_len)
        convert_tokenizer(args.directory, f"{args.out}.tokenizer.bin", vocab_size)
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        print(f"convert_hf: {exc}", file=sys.stderr)
        return 1
    print(
        f"{args.out}.bin: {Path(f'{args.out}.bin').stat().st_size:,} bytes ({dtype}), vocabulary {vocab_size}"
    )
    if args.manifest:
        mpath = Path(f"{args.out}.manifest.json")
        write_manifest(
            [Path(f"{args.out}.bin"), Path(f"{args.out}.tokenizer.bin")],
            mpath,
            chunk_size=args.manifest_chunk_bytes,
        )
        print(f"{mpath}: SHA-256 manifest written")
    note = options_note(args.directory)
    if note:
        print(note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
