"""Convert CLI subcommand handler (T1481, T1491)."""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any, cast

from pyodide_llm.commands import (
    EXIT_OK,
    validate_gguf_file,
)
from pyodide_llm.commands import (
    emit_json as _emit_json,
)

__all__ = ["_cmd_convert", "cmd_convert"]


def _make_slice_reader(buf: Any) -> Callable[[int, int], Any]:
    def _read(off: int, n: int) -> Any:
        return buf[off : off + n]

    return _read


def cmd_convert(
    args: argparse.Namespace,
    kernel_info: dict[str, Any],
    *,
    stdout: IO[str],
) -> int:
    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input path not found: {in_path}")

    if in_path.suffix.lower() == ".gguf":
        validate_gguf_file(in_path)
        from convert.gguf import gguf_read

        with in_path.open("rb") as fh:
            data = fh.read()
        metadata, tensors, data_offset = gguf_read(data)
        out_prefix = Path(args.output)
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        summary_path = out_prefix.with_suffix(".gguf.json")
        meta = {
            "source": str(in_path),
            "data_offset": data_offset,
            "tensor_count": len(tensors),
            "metadata_keys": sorted(metadata.keys()),
        }
        summary_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result: dict[str, Any] = {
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

    out_prefix = Path(args.output)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    import numpy as np
    from convert import plan as _convert_plan
    from convert import stream as _convert_stream
    from convert import vocabulary as _convert_vocabulary
    from convert.checkpoint import checkpoint_size
    from convert.conduct import TOKENIZERS
    from convert.config import checkpoint_header, normalize
    from convert.sources import Safetensors, Shards

    checkpoint_form = cast(Callable[..., dict[str, Any]], cast(Any, _convert_plan).checkpoint_form)
    convert_weights = cast(Callable[..., Any], cast(Any, _convert_stream).convert_weights)
    vocabulary_of = cast(Callable[..., Any], cast(Any, _convert_vocabulary).vocabulary_of)

    raw_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    norm_config = normalize(raw_config)
    max_seq_len = args.max_seq_len or int(norm_config.get("max_position_embeddings", 2048))
    dtype = np.dtype(args.dtype)
    single = in_path / "model.safetensors"
    index = in_path / "model.safetensors.index.json"
    if single.is_file():
        mapped = np.memmap(single, dtype=np.uint8, mode="r")
        source: Any = Safetensors(_make_slice_reader(mapped))
    elif index.is_file():
        files = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        maps = [np.memmap(in_path / name, dtype=np.uint8, mode="r") for name in files]
        source = Shards([Safetensors(_make_slice_reader(m)) for m in maps])
    else:
        raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json found in {in_path}")

    bin_path = out_prefix.with_suffix(".bin")
    size = checkpoint_size(
        checkpoint_header(norm_config, source, max_seq_len),
        str(dtype),
        checkpoint_form(raw_config, source),
    )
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
        "dtype": str(dtype),
        "bytes": bin_path.stat().st_size,
        "backend": kernel_info["backend"],
    }
    if args.as_json:
        _emit_json(result, stdout)
    else:
        stdout.write(f"Converted {in_path} -> {', '.join(written_files)} ({result['bytes']} bytes)\n")
    return EXIT_OK


_cmd_convert = cmd_convert
