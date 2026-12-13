# convert/gguf_mapping.py (T1122, T1534): GGUF tensor name mapping and safetensors-like header construction.
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from typing import Any

from convert.config import normalize
from convert.families import GGUF, named, resolve_gguf_arch
from convert.families.qwen4 import is_mtp_tensor
from convert.gguf_header import BufferLike, gguf_read
from convert.gguf_validate import NO_TABLE, attn_factor_taken, gguf_agrees, gguf_rotated, llama3_scaling
from convert.readers import GGUF_TENSORS, SOURCES
from convert.sources import ROTATED

# T640.3: what a mark of a family's gguf_marks() puts in a tensor's entry of the header, of the GGUF's own entry (info).
MARKS: dict[str, Callable[[dict[str, Any], dict[str, Any], Any], Any]] = {
    "turned": lambda entry, info, heads: entry.update(turned=heads),
    "split": lambda entry, info, heads: entry.update(split=heads),
    "tiled": lambda entry, info, tile: entry.update(tiled=tile),
    "done": lambda entry, info, step: entry.update(done=step),
    "transposed": lambda entry, info, yes: entry.update(shape=list(reversed(info["shape"])), transposed=yes),
    "axis": lambda entry, info, at: len(info["shape"]) == 2 and entry.update(
        shape=[*info["shape"][:at], 1, *info["shape"][at:]]),
}


def gguf_own(name: str, names: Mapping[str, str]) -> str:
    """A GGUF tensor's name as a family's gguf_marks() says it: the whole name outside the layers (in gguf_names), all of
    it after "blk.<layer>." in one."""
    return name if name in names else ".".join(name.split(".")[2:])


def gguf_model(
    metadata: Mapping[str, Any],
    tensors: Mapping[str, dict[str, Any]],
    base: int,
    rope_freqs: bool = False,
    table: Any = None,
    include_mtp: bool = False,
    file_size: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The safetensors-like header (Hugging Face's names, offsets from base) and the config.json of a GGUF."""
    arch = metadata.get("general.architecture")
    canonical = resolve_gguf_arch(arch)
    if canonical is None:
        raise ValueError(f"This GGUF holds a {arch}: only {named(family for _, family in GGUF.values())} ones are supported.")
    model_type, family = GGUF[canonical]
    gguf_cfg = family.gguf_config
    if gguf_cfg is None:
        raise ValueError(f"This GGUF holds a {arch}, which has no GGUF config reader.")
    key = lambda name, default=None: metadata.get(f"{arch}.{name}", metadata.get(f"{canonical}.{name}", default))
    config: dict[str, Any] = {
        "model_type": model_type,
        **gguf_cfg(key, tensors),
        "vocab_size": tensors["token_embd.weight"]["shape"][0] if "token_embd.weight" in tensors else None,
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id", 1),
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id", 2),
    }
    header: dict[str, Any] = {}
    if "rope_freqs.weight" in tensors and family.gguf_rope_freqs:
        info = tensors["rope_freqs.weight"]
        if info["type"] != 0:
            raise ValueError(f"rope_freqs.weight is stored as ggml type {info['type']}, not F32.")
        header["rope_freqs.weight"] = {
            "dtype": "F32",
            "shape": info["shape"],
            "rope_freqs": True,
            "data_offsets": [info["offset"], info["offset"] + 4 * math.prod(info["shape"])],
        }
    elif "rope_freqs.weight" in tensors:
        info = tensors["rope_freqs.weight"]
        if rope_freqs:
            if info["type"] != 0:
                raise ValueError(f"rope_freqs.weight is stored as ggml type {info['type']}, not F32.")
            size = 4 * math.prod(info["shape"])
            header["rope_freqs.weight"] = {
                "dtype": "F32",
                "shape": info["shape"],
                "rope_freqs": True,
                "data_offsets": [info["offset"], info["offset"] + size],
            }
        elif table is None:
            raise ValueError(NO_TABLE)
        else:
            scaling = llama3_scaling(table, config)
            if scaling:
                config["rope_scaling"] = scaling
    names, layer, layers = family.gguf_names
    marks = family.gguf_marks(config)
    if arch == "gptneox" and metadata.get("_gguf_version") == 2:
        marks = {}
    for name, info in tensors.items():
        if not include_mtp and is_mtp_tensor(name):
            continue
        if info["type"] not in GGUF_TENSORS:
            raise ValueError(f"{name} is stored as ggml type {info['type']}, which is not read.")
        parts = name.split(".")
        if name in names:
            target = names[name]
        elif len(parts) > 2 and parts[0] == "blk" and ".".join(parts[2:]) in layers:
            target = f"{layer.format(parts[1])}{layers['.'.join(parts[2:])]}"
        elif len(parts) == 4 and parts[0] == "blk" and parts[2] in layers:
            target = f"{layer.format(parts[1])}{layers[parts[2]]}.{parts[3]}"
        else:
            continue
        dtype = GGUF_TENSORS[info["type"]]
        if info["shape"][-1] % SOURCES[dtype].values:
            raise ValueError(
                f"{name} is {dtype} with rows of {info['shape'][-1]}, which is not a multiple of "
                f"{SOURCES[dtype].values}."
            )
        size = SOURCES[dtype].bytes(math.prod(info["shape"]))
        entry: dict[str, Any] = {"dtype": dtype, "shape": info["shape"], "data_offsets": [info["offset"], info["offset"] + size]}
        for mark, value in marks.get(gguf_own(name, names), {}).items():
            MARKS[mark](entry, info, value)
        header[target] = entry
    rotated = gguf_rotated(metadata, tensors, any("tiled" in entry for entry in header.values()))
    if rotated is not None:
        header["__metadata__"] = {ROTATED: json.dumps(rotated)}
        for target, entry in header.items():
            if target.endswith("linear_attn.out_proj.weight"):
                entry.pop("tiled", None)
    if file_size is not None:
        gguf_validate_size(header, base, file_size)
    return header, config


def gguf_weights(head: BufferLike, config: str | bytes, file_size: int | None = None) -> tuple[str, int]:
    """T136's second stage: the weights of a GGUF with the vocabulary and config.json of the original repository."""
    metadata, tensors, base = gguf_read(head)
    header, own = gguf_model(metadata, tensors, base, rope_freqs=True, file_size=file_size)
    try:
        original = json.loads(config)
    except ValueError:
        raise ValueError("config.json is not JSON.") from None
    if not isinstance(original, dict):
        raise ValueError("config.json is not the configuration of a model.")
    gguf_agrees(normalize(attn_factor_taken(own, original)), normalize(original))
    return json.dumps(header), base


def gguf_validate_size(header: Mapping[str, Any], base: int, file_size: int | None) -> None:
    """T1123: Verify that every mapped tensor payload fits within `file_size` bytes before streaming."""
    if file_size is None:
        return
    if isinstance(file_size, bool) or not isinstance(file_size, int) or file_size < base:
        raise ValueError(
            f"GGUF file is truncated ({file_size} bytes): header ends at byte {base}. "
            f"Re-download the complete GGUF file and retry."
        )
    for name, entry in header.items():
        if name == "__metadata__" or not isinstance(entry, dict) or "data_offsets" not in entry:
            continue
        start, end = entry["data_offsets"]
        if start < 0 or end < start:
            raise ValueError(f"Corrupted GGUF tensor {name!r}: invalid byte range [{start}, {end}].")
        required = base + end
        if required > file_size:
            raise ValueError(
                f"GGUF file is truncated: tensor {name!r} requires {required} bytes "
                f"(base {base} + end {end}), but file size is {file_size} bytes. "
                f"Re-download the complete GGUF file and retry."
            )
