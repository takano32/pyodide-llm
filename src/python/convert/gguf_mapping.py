# convert/gguf_mapping.py (T1122, T1534, T3009.1): GGUF tensor name mapping and safetensors-like header construction.
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any, cast

from convert.config import normalize
from convert.families import GGUF, named, resolve_gguf_arch
from convert.families.qwen4 import is_mtp_tensor
from convert.families.qwen35 import linear
from convert.gguf_header import BufferLike, gguf_read
from convert.gguf_validate import NO_TABLE, attn_factor_taken, gguf_agrees, gguf_rotated, llama3_scaling
from convert.readers import GGUF_TENSORS, SOURCES
from convert.sources import ROTATED

# T3097: Deprecated llama.cpp repacked ARM NEON / AVX2 GGML tensor type IDs removed from GGUF.
REPACKED_GGML_TYPES: dict[int, str] = {
    31: "Q4_0_4_4",
    32: "Q4_0_4_8",
    33: "Q4_0_8_8",
}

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


def _normalize_gguf_tensor_shape(shape: Sequence[Any]) -> list[int]:
    """T3168: Strip GGML 3D/4D leading singleton axes (`[1, 1, R, C]` -> `[R, C]`, `[1, 1, 1, D]` -> `[D]`).

    Unsloth/CHiPS/llama.cpp GGUF writers may emit full 4D GGML shapes with leading unit axes.
    Genuine 1D/2D shapes (including 1-row `[1, N]`) and higher-rank tensors whose leading dim > 1 are preserved.
    """
    dims = [int(d) for d in shape]
    if len(dims) >= 3 and dims[0] == 1:
        while len(dims) > 1 and dims[0] == 1:
            dims = dims[1:]
    return dims


def _normalize_fused_2d_shape(name: str, shape: Sequence[Any]) -> list[int]:
    """T3059: Normalize a fused linear-attention tensor shape to 2D by squeezing leading unit axes.

    Some llama.cpp converters emit GGML's 4D/3D shape with leading singleton axes
    (e.g. `[1, 1, 8192, 1024]` or `[1, 8192, 1024]`). Only leading axes of size 1 before the final
    two matrix dimensions are squeezed; tensors with fewer than 2 dimensions or any non-unit leading
    axis are rejected.
    """
    dims = list(shape)
    if len(dims) >= 2 and all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim == 1 for dim in dims[:-2]
    ):
        return [int(dims[-2]), int(dims[-1])]
    raise ValueError(f"{name} has shape {dims}, expected a 2D matrix for fused linear-attention split.")


def _fused_linear_attn_splits(
    parts: list[str],
    layers: Mapping[str, str],
    layer: str,
    config: Mapping[str, Any],
) -> tuple[tuple[str, str, int], tuple[str, str, int]] | None:
    """T3009.1: Split llama.cpp's fused linear-attention projections (`attn_qkv_gate` and `ssm_beta_alpha`).

    In upstream llama.cpp (#32102 / #33843), linear-attention same-input matmuls are concatenated along row axis 0:
    - `blk.N.attn_qkv_gate.weight` = `[attn_qkv ; attn_gate]` -> `linear_attn.in_proj_qkv.weight` + `in_proj_z.weight`
    - `blk.N.ssm_beta_alpha.weight` = `[ssm_beta ; ssm_alpha]` -> `linear_attn.in_proj_b.weight` + `in_proj_a.weight`
    """
    if len(parts) != 4 or parts[0] != "blk" or parts[3] != "weight":
        return None
    base = layer.format(parts[1])
    if parts[2] == "attn_qkv_gate" and "attn_qkv" in layers and "attn_gate" in layers:
        heads = linear(config)
        qkv_rows = 2 * heads["key_heads"] * heads["key_dim"] + heads["value_heads"] * heads["value_dim"]
        z_rows = heads["value_heads"] * heads["value_dim"]
        return (
            (f"{base}{layers['attn_qkv']}.weight", "attn_qkv.weight", qkv_rows),
            (f"{base}{layers['attn_gate']}.weight", "attn_gate.weight", z_rows),
        )
    if parts[2] == "ssm_beta_alpha" and "ssm_beta" in layers and "ssm_alpha" in layers:
        heads = linear(config)
        val_heads = heads["value_heads"]
        return (
            (f"{base}{layers['ssm_beta']}.weight", "ssm_beta.weight", val_heads),
            (f"{base}{layers['ssm_alpha']}.weight", "ssm_alpha.weight", val_heads),
        )
    return None


def _lookup_gguf_meta(
    metadata: Mapping[str, Any],
    arch: Any,
    arch_norm: str,
    canonical: str,
    name: str,
    default: Any = None,
) -> Any:
    if f"{arch}.{name}" in metadata:
        return metadata[f"{arch}.{name}"]
    if arch_norm and arch_norm != arch and f"{arch_norm}.{name}" in metadata:
        return metadata[f"{arch_norm}.{name}"]
    return metadata.get(f"{canonical}.{name}", default)


def _apply_gguf_rope_freqs(
    tensors: Mapping[str, dict[str, Any]],
    family: Any,
    rope_freqs: bool,
    table: Any,
    config: dict[str, Any],
    header: dict[str, Any],
) -> None:
    if "rope_freqs.weight" not in tensors:
        return
    info = tensors["rope_freqs.weight"]
    if family.gguf_rope_freqs or rope_freqs:
        if info["type"] != 0:
            raise ValueError(f"rope_freqs.weight is stored as ggml type {info['type']}, not F32.")
        size = 4 * math.prod(info["shape"])
        header["rope_freqs.weight"] = {
            "dtype": "F32",
            "shape": info["shape"],
            "rope_freqs": True,
            "data_offsets": [info["offset"], info["offset"] + size],
        }
        return
    if table is None:
        raise ValueError(NO_TABLE)
    scaling = llama3_scaling(table, config)
    if scaling:
        config["rope_scaling"] = scaling


def _resolve_phi3_layers(
    canonical: str,
    tensors: Mapping[str, dict[str, Any]],
    layers: Mapping[str, str],
) -> Mapping[str, str]:
    if canonical != "phi3":
        return layers
    has_unfused_qkv = any(t.endswith(".attn_q.weight") for t in tensors) and not any(
        t.endswith(".attn_qkv.weight") for t in tensors
    )
    has_unfused_ffn = any(t.endswith(".ffn_gate.weight") for t in tensors)
    if not (has_unfused_qkv or has_unfused_ffn):
        return layers
    updated = dict(layers)
    if has_unfused_qkv:
        updated.update({
            "attn_q": "self_attn.q_proj",
            "attn_k": "self_attn.k_proj",
            "attn_v": "self_attn.v_proj",
        })
    if has_unfused_ffn:
        updated["ffn_gate"] = "mlp.gate_proj"
        updated["ffn_up"] = "mlp.up_proj"
    return updated


def _validate_gguf_tensor_type(name: str, info: Mapping[str, Any]) -> str:
    if info["type"] in REPACKED_GGML_TYPES:
        repack_name = REPACKED_GGML_TYPES[info["type"]]
        raise ValueError(
            f"{name} is stored as ggml type {info['type']} ({repack_name}), "
            f"which is a repacked ARM/AVX layout that is not read. "
            f"Re-quantize or convert from the standard Q4_0 GGUF instead."
        )
    if info["type"] not in GGUF_TENSORS:
        raise ValueError(f"{name} is stored as ggml type {info['type']}, which is not read.")
    return GGUF_TENSORS[info["type"]]


def _add_fused_linear_attn_entries(
    name: str,
    info: dict[str, Any],
    dtype: str,
    splits: tuple[tuple[str, str, int], tuple[str, str, int]],
    marks: Mapping[str, Mapping[str, Any]],
    header: dict[str, Any],
) -> None:
    shape = _normalize_fused_2d_shape(name, info["shape"])
    if shape[-1] % SOURCES[dtype].values:
        raise ValueError(
            f"{name} is {dtype} with rows of {shape[-1]}, which is not a multiple of "
            f"{SOURCES[dtype].values}."
        )
    (target_a, mark_a, rows_a), (target_b, mark_b, rows_b) = splits
    if shape[0] != rows_a + rows_b:
        raise ValueError(
            f"{name} has {shape[0]} rows, expected {rows_a} + {rows_b} = {rows_a + rows_b}."
        )
    in_dim = shape[1]
    size_a = SOURCES[dtype].bytes(rows_a * in_dim)
    size_b = SOURCES[dtype].bytes(rows_b * in_dim)
    for part_target, mark_key, part_rows, start_off, part_size in (
        (target_a, mark_a, rows_a, info["offset"], size_a),
        (target_b, mark_b, rows_b, info["offset"] + size_a, size_b),
    ):
        part_shape = [part_rows, in_dim]
        part_info = {**info, "shape": part_shape, "offset": start_off}
        entry: dict[str, Any] = {
            "dtype": dtype,
            "shape": part_shape,
            "data_offsets": [start_off, start_off + part_size],
        }
        for mark, value in marks.get(mark_key, {}).items():
            MARKS[mark](entry, part_info, value)
        header[part_target] = entry


def _resolve_gguf_target(
    name: str,
    parts: list[str],
    names: Mapping[str, str],
    layer: str,
    layers: Mapping[str, str],
) -> str | None:
    if name in names:
        return names[name]
    if len(parts) > 2 and parts[0] == "blk" and ".".join(parts[2:]) in layers:
        return f"{layer.format(parts[1])}{layers['.'.join(parts[2:])]}"
    if len(parts) == 4 and parts[0] == "blk" and parts[2] in layers:
        return f"{layer.format(parts[1])}{layers[parts[2]]}.{parts[3]}"
    return None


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
    norm_tensors: dict[str, dict[str, Any]] = {}
    for t_name, t_info in tensors.items():
        raw_shape: Any = t_info.get("shape")
        if isinstance(raw_shape, list):
            raw_dims = cast(list[int], raw_shape)
            if len(raw_dims) >= 3 and raw_dims[0] == 1:
                norm_tensors[t_name] = {**t_info, "shape": _normalize_gguf_tensor_shape(raw_dims)}
                continue
        norm_tensors[t_name] = t_info
    tensors = norm_tensors
    arch_norm = arch.strip().lower() if isinstance(arch, str) else ""
    key = partial(_lookup_gguf_meta, metadata, arch, arch_norm, canonical)
    config: dict[str, Any] = {
        "model_type": model_type,
        **gguf_cfg(key, tensors),
        "vocab_size": tensors["token_embd.weight"]["shape"][0] if "token_embd.weight" in tensors else None,
        "bos_token_id": metadata.get("tokenizer.ggml.bos_token_id", 1),
        "eos_token_id": metadata.get("tokenizer.ggml.eos_token_id", 2),
    }
    header: dict[str, Any] = {}
    _apply_gguf_rope_freqs(tensors, family, rope_freqs, table, config, header)
    names, layer, raw_layers = family.gguf_names
    layers = _resolve_phi3_layers(canonical, tensors, raw_layers)
    marks = {} if (arch == "gptneox" and metadata.get("_gguf_version") == 2) else family.gguf_marks(config)
    raw_layers_count = config.get("num_hidden_layers")
    mtp_cutoff = (
        raw_layers_count
        if isinstance(raw_layers_count, int) and not isinstance(raw_layers_count, bool) and raw_layers_count > 0
        else None
    )
    for name, info in tensors.items():
        if not include_mtp and is_mtp_tensor(name, num_hidden_layers=mtp_cutoff):
            continue
        dtype = _validate_gguf_tensor_type(name, info)
        parts = name.split(".")
        splits = _fused_linear_attn_splits(parts, layers, layer, config)
        if splits is not None:
            _add_fused_linear_attn_entries(name, info, dtype, splits, marks, header)
            continue
        target = _resolve_gguf_target(name, parts, names, layer, layers)
        if target is None:
            continue
        if info["shape"][-1] % SOURCES[dtype].values:
            raise ValueError(
                f"{name} is {dtype} with rows of {info['shape'][-1]}, which is not a multiple of "
                f"{SOURCES[dtype].values}."
            )
        size = SOURCES[dtype].bytes(math.prod(info["shape"]))
        entry: dict[str, Any] = {
            "dtype": dtype,
            "shape": info["shape"],
            "data_offsets": [info["offset"], info["offset"] + size],
        }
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
    original_cfg = cast(dict[str, Any], original)
    gguf_agrees(normalize(attn_factor_taken(own, original_cfg)), normalize(original_cfg))
    return json.dumps(header), base


def gguf_validate_size(header: Mapping[str, Any], base: int, file_size: object) -> None:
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
        entry_map = cast(dict[str, Any], entry)
        raw_start, raw_end = entry_map["data_offsets"]
        start, end = int(raw_start), int(raw_end)
        if start < 0 or end < start:
            raise ValueError(f"Corrupted GGUF tensor {name!r}: invalid byte range [{start}, {end}].")
        required = base + end
        if required > file_size:
            raise ValueError(
                f"GGUF file is truncated: tensor {name!r} requires {required} bytes "
                f"(base {base} + end {end}), but file size is {file_size} bytes. "
                f"Re-download the complete GGUF file and retry."
            )
