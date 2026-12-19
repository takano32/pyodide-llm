# convert/gguf_validate.py (T1122): GGUF metadata agreement, RoPE frequency validation, and rotated-basis validation.
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from engine.layers import rope_frequencies, sign_bits
from numpy.typing import NDArray

from convert.config import head_size, normalize, yarn
from convert.families import (
    GGUF,
    MULTIMODAL_MODEL_TYPE_ALIASES,
    family_of,
    is_multimodal_config,
    resolve_gguf_arch,
    unwrap_text_config,
)
from convert.families.family import f32
from convert.gguf_header import Incomplete

NO_TABLE = "This GGUF scales its RoPE with a rope_freqs table, which the engine does not read."

# T237: the kinds of a layer's matrices that the engine multiplies a rotated input by, by llama.cpp's names (and
# output.weight): all the matrices of a Llama, a Qwen and a Qwen3.5 but the two small ones of a linear-attention
# layer's gates (ssm_alpha, ssm_beta)
GGUF_ROTATED = ("attn_q", "attn_k", "attn_v", "attn_output", "attn_qkv", "attn_gate", "ssm_out", "ffn_gate", "ffn_up",
                "ffn_down")


def gguf_rotated(
    metadata: Mapping[str, Any],
    tensors: Mapping[str, Mapping[str, Any]],
    more_value_heads: bool = False,
) -> dict[str, Any] | None:
    """T237: the rotated basis a GGUF of Prism ML's says its matrices are in (prism.hadamard.*), as FORM's "rotated"
    ({"block", "signs": {width: sign_bits()}}), or None where it says none."""
    def said(name: str, default: Any = None) -> Any:
        return metadata.get(f"prism.hadamard.{name}", default)

    version = said("version")
    if version is None:
        if any(key.startswith("prism.hadamard.") for key in metadata):
            raise ValueError("This GGUF says a rotated basis without its version.")
        return None

    def refuse(why: str) -> ValueError:
        return ValueError(f"This GGUF's rotated basis is not one the engine computes in: {why}.")

    tied = bool(said("tied_output", False))
    if version not in (1, 2) or (version == 2) != tied or (tied and "output.weight" in tensors):
        raise refuse(f"version {version}{' with a tied output' if tied else ''}")
    if said("transform") != "normalized-sylvester-walsh-hadamard" or said("axis") != "input-last-dimension":
        raise refuse(f"the transform {said('transform')} along {said('axis')}")
    block = said("block_size")
    if not isinstance(block, int) or block < 1 or block & (block - 1):
        raise refuse(f"blocks of {block}")

    def parts(name: str) -> list[str]:
        return name.split(".")

    folded = {name for name in tensors if name == "output.weight" or (
        len(parts(name)) == 4 and parts(name)[0] == "blk" and parts(name)[2] in GGUF_ROTATED and parts(name)[3] == "weight")}
    names: set[str] = set(said("weight_names", []))
    if names != folded:
        odd = sorted(names ^ folded)
        raise refuse(f"it rotates {'' if odd[0] in names else 'not '}{odd[0]}")
    if list(said("inverse_weight_names", [])) != ["token_embd.weight"]:
        raise refuse("the embedding's rows are not the only ones to turn back")
    if more_value_heads and not said("gdn_v_grouped", False):
        raise refuse("a linear-attention layer's output matrix in llama.cpp's order of value heads")
    widths: list[int] = sorted({int(tensors[name]["shape"][-1]) for name in folded | {"token_embd.weight"}})
    mode = said("sign_mode")
    signs: dict[int, NDArray[Any]]
    if mode == "identity":
        signs = {width: np.ones(width) for width in widths}
    elif mode == "explicit":
        values = np.asarray(said("sign_values", []), dtype=np.int64)
        signs = {}
        at = 0
        for width in said("sign_widths", []):
            signs[int(width)] = values[at:at + int(width)]
            at += int(width)
        if at != values.size or np.any(np.abs(values) != 1):
            raise refuse("its signs are not +1 and -1 for the widths it names")
    else:
        raise refuse(f"sign mode {mode}")
    for width in widths:
        if width % block or width not in signs or signs[width].size != width:
            raise refuse(f"no signs in whole blocks of {block} for an input {width} wide")
    return {"block": block, "signs": {str(width): sign_bits(signs[width]) for width in widths}}


def attn_factor_taken(own: dict[str, Any], original: Mapping[str, Any]) -> dict[str, Any]:
    """T683: the config a GGUF's reading gave (own: gguf_model()'s) with the attn_factor of the original's yarn where
    the GGUF's yarn says none, and DeepSeek-V2's yarn_log_multiplier (= 0.1 * mscale_all_dim) reconciled with original."""
    ours = own.get("rope_scaling")
    if not isinstance(ours, dict):
        return own
    ours_dict = cast(dict[str, Any], ours)
    if ours_dict.get("rope_type", ours_dict.get("type")) != "yarn":
        return own
    theirs: dict[str, Any] | None = None
    for key in ("rope_scaling", "rope_parameters"):
        cand = original.get(key)
        if isinstance(cand, dict):
            cand_dict = cast(dict[str, Any], cand)
            if cand_dict.get("rope_type", cand_dict.get("type")) == "yarn":
                theirs = cand_dict
                break
    if theirs is None:
        return own
    updated = dict(ours_dict)
    changed = False
    if "attn_factor" not in updated and theirs.get("attn_factor") is not None:
        updated["attn_factor"] = theirs["attn_factor"]
        changed = True
    log_mul = updated.get("yarn_log_multiplier")
    mscale_all = theirs.get("mscale_all_dim")
    if (
        isinstance(log_mul, (int, float))
        and isinstance(mscale_all, (int, float))
        and math.isclose(float(log_mul), 0.1 * float(mscale_all), rel_tol=1e-4, abs_tol=1e-5)
    ):
        updated.pop("yarn_log_multiplier", None)
        updated["mscale_all_dim"] = mscale_all
        if theirs.get("mscale") == mscale_all:
            updated["mscale"] = theirs["mscale"]
        if "beta_fast" not in updated and theirs.get("beta_fast") == 32:
            updated["beta_fast"] = theirs["beta_fast"]
        if "beta_slow" not in updated and theirs.get("beta_slow") == 1:
            updated["beta_slow"] = theirs["beta_slow"]
        changed = True
    return {**own, "rope_scaling": updated} if changed else own


def _agreed_number(value: Any) -> str:
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def _agreed_runs(layers: Sequence[int]) -> str:
    runs: list[str] = []
    start: int | None = None
    prev: int | None = None
    for n in layers:
        if start is None or prev is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            runs.append(f"{start} to {prev}" if prev > start else str(start))
            start = prev = n
    if start is not None and prev is not None:
        runs.append(f"{start} to {prev}" if prev > start else str(start))
    return ", ".join(runs)


def _agreed_words(value: Any) -> str:
    """T510: a value of gguf_agrees() in words rather than a Python repr (None, a local-layers dict, a RoPE scaling tuple)."""
    if value is None:
        return "none"
    if isinstance(value, dict):
        val_dict = cast(dict[str, Any], value)
        if {"layers", "window", "rope_theta"} <= set(val_dict):
            return (f"layers {_agreed_runs(val_dict['layers'])} with a window of {val_dict['window']} "
                    f"and a RoPE base of {_agreed_number(val_dict['rope_theta'])}")
    if isinstance(value, tuple):
        val_tuple = cast(tuple[Any, ...], value)
        if len(val_tuple) == 2 and isinstance(val_tuple[0], str):
            return f"{val_tuple[0]} by {_agreed_number(val_tuple[1])}"
    return str(cast(Any, value))


# T3059: Multimodal / OCR-derived text backbones (e.g. Qwen3.5-based Stockmark-OCR) whose GGUF
# conversions sometimes include a single trailing auxiliary/MTP/projector block (e.g. 25 blocks vs
# 24 layers in config.json) without setting `nextn_predict_layers`.
_TRAILING_AUX_BLOCK_MODEL_TYPES = frozenset({
    "qwen3_5_text",
    "qwen3_5_moe_text",
    "qwen4exp_text",
})

# T3057: GGUF architectures that legitimately represent a different HF model_type
# (e.g. unsloth/phi-4-GGUF exports Phi-4 as general.architecture="llama" while HF config.json is model_type="phi3").
# T3058: Prefixes for auxiliary multimodal metadata/tensor keys safely skipped during text-backbone validation.
AUXILIARY_MULTIMODAL_PREFIXES: tuple[str, ...] = ("vision.", "audio.", "mm.", "mmproj.", "v.", "a.")


def is_auxiliary_multimodal_key(key: Any) -> bool:
    """T3058: Return True if a metadata or tensor key belongs to a vision/audio auxiliary tower."""
    return isinstance(key, str) and key.startswith(AUXILIARY_MULTIMODAL_PREFIXES)


COMPATIBLE_GGUF_ARCHITECTURES: frozenset[tuple[str, str]] = frozenset({
    ("llama", "phi3"),
    ("lfm2", "lfm2_vl"),
    ("lfm2", "lfm2_audio"),
    ("lfm2", "lfm2_omni"),
    ("lfm3", "lfm3_vl"),
    ("lfm3", "lfm3_audio"),
    ("lfm3", "lfm3_omni"),
    ("granite", "granite_vision"),
    ("phi3", "phi4_multimodal"),
    ("phi3", "phi4mm"),
    ("llama", "phi4_multimodal"),
    ("qwen2", "qwen2_vl"),
    ("qwen2", "qwen2_5_vl"),
    ("qwen3", "qwen3_vl"),
    ("qwen3_moe", "qwen3_vl_moe"),
})


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _layers_agree(own: Mapping[str, Any], config: Mapping[str, Any], *, multimodal: bool = False) -> bool:
    """T3059: Whether a GGUF's block count agrees with config.json's `num_hidden_layers`.

    Requires exact equality by default. Allows GGUF to have strictly more blocks only when:
    1. `config` explicitly declares MTP/nextn layers (`mtp_num_hidden_layers` or
       `num_nextn_predict_layers`) and `here == there + mtp`, or
    2. Both configs share a multimodal/OCR-derived text model type (`_TRAILING_AUX_BLOCK_MODEL_TYPES`)
       with `there >= 4` and exactly 1 extra trailing block (`here == there + 1`).

    Fewer GGUF blocks than `config.json` (`here < there`) and larger discrepancies are always rejected.
    """
    here = own.get("num_hidden_layers")
    there = config.get("num_hidden_layers")
    if here == there:
        return True
    if not (_positive_int(here) and _positive_int(there)):
        return False
    here_i = int(cast(Any, here))
    there_i = int(cast(Any, there))
    own_type = own.get("model_type")
    cfg_type = config.get("model_type")
    cfg_resolved = MULTIMODAL_MODEL_TYPE_ALIASES.get(cfg_type, cfg_type) if isinstance(cfg_type, str) else cfg_type
    if own_type != cfg_type and own_type != cfg_resolved and (own_type, cfg_type) not in COMPATIBLE_GGUF_ARCHITECTURES:
        return False
    if here_i < there_i:
        return False
    for mtp_key in ("mtp_num_hidden_layers", "num_nextn_predict_layers"):
        mtp = config.get(mtp_key)
        if _positive_int(mtp) and here_i == there_i + int(cast(Any, mtp)):
            return True
    allow_trailing = own_type in _TRAILING_AUX_BLOCK_MODEL_TYPES or multimodal
    return bool(allow_trailing and there_i >= 4 and here_i == there_i + 1)


def gguf_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    """ValueError unless a GGUF (own: what gguf_model() read of it) holds the model config.json describes."""
    def scaled(c: Mapping[str, Any]) -> dict[str, Any] | None:
        y = yarn(c)
        if not y:
            return y
        return {
            key: (
                f32(cast(Any, value))
                if not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating))
                else value
            )
            for key, value in y.items()
        }

    multimodal = is_multimodal_config(config)
    raw_cfg_arch = config.get("model_type")
    if multimodal:
        config = unwrap_text_config(config)
    own_arch = own["model_type"]
    cfg_arch = config.get("model_type")
    resolved_cfg_arch = MULTIMODAL_MODEL_TYPE_ALIASES.get(cfg_arch, cfg_arch) if isinstance(cfg_arch, str) else cfg_arch
    arch_compatible = (
        (own_arch, cfg_arch) in COMPATIBLE_GGUF_ARCHITECTURES
        or (own_arch, raw_cfg_arch) in COMPATIBLE_GGUF_ARCHITECTURES
        or (own_arch, resolved_cfg_arch) in COMPATIBLE_GGUF_ARCHITECTURES
    )
    heads = config.get("num_attention_heads")
    pairs: list[tuple[str, Any, Any]] = []
    if not arch_compatible:
        pairs.append(("architecture", own_arch, cfg_arch))
    if not _layers_agree(own, config, multimodal=multimodal):
        pairs.append(("number of layers", own["num_hidden_layers"], config.get("num_hidden_layers")))
    pairs += [
        ("number of heads", own["num_attention_heads"], heads),
        ("number of key-value heads", own.get("num_key_value_heads", own["num_attention_heads"]),
         config.get("num_key_value_heads", heads)),
        ("RoPE theta", f32(own.get("rope_theta", 10000.0)), f32(config.get("rope_theta", 10000.0))),
        # T235: what a yarn says (None: no yarn), which changes every angle and is no tensor
        ("yarn RoPE scaling", scaled(own), scaled(config)),
    ]
    if own.get("hidden_size") is not None and config.get("hidden_size") is not None:
        pairs.append(("hidden size", own["hidden_size"], config["hidden_size"]))
    pure_moe = (
        _positive_int(own.get("moe_intermediate_size"))
        and own.get("moe_intermediate_size") == config.get("moe_intermediate_size")
        and not config.get("first_k_dense_replace")
        and not config.get("mlp_only_layers")
        and config.get("decoder_sparse_step", 1) == 1
    )
    if own.get("intermediate_size") is not None and config.get("intermediate_size") is not None and not pure_moe:
        pairs.append(("intermediate size", own["intermediate_size"], config["intermediate_size"]))
    if own.get("head_dim") and config.get("hidden_size") and heads:
        expected_head = (
            config["qk_nope_head_dim"] + config["qk_rope_head_dim"]
            if config.get("head_dim") is None
            and _positive_int(config.get("qk_nope_head_dim"))
            and _positive_int(config.get("qk_rope_head_dim"))
            else head_size(config)
        )
        pairs.append(("size of a head", own["head_dim"], expected_head))
    if own.get("rms_norm_eps") is not None and config.get("rms_norm_eps") is not None:
        pairs.append(("RMSNorm epsilon", f32(own["rms_norm_eps"]), f32(config["rms_norm_eps"])))
    if own_arch == cfg_arch or arch_compatible:
        # and what the family's numbers are that no tensor shows (another family's fails as the first pair)
        pairs += family_of(config).agrees(own, config)
    for what, here, there in pairs:
        if what == "number of layers" and _layers_agree(own, config, multimodal=multimodal):
            continue
        if here != there:
            raise ValueError(f"This GGUF does not belong with the original's config.json: its {what} is "
                             f"{_agreed_words(here)} here and {_agreed_words(there)} there.")
    if own["tie_word_embeddings"] and not config.get("tie_word_embeddings", False):
        raise ValueError("This GGUF does not belong with the original's config.json: the original has a classifier of "
                         "its own, this GGUF has none.")


def rope_freqs_values(
    head: bytes | bytearray | memoryview,
    tensors: Mapping[str, Mapping[str, Any]],
    base: int,
    metadata: Mapping[str, Any] | None = None,
) -> NDArray[Any] | None:
    """T505.2: llama.cpp's rope_freqs table of a GGUF alone, read off its head (the file from its beginning): float64,
    or None where the file has none."""
    info = tensors.get("rope_freqs.weight")
    arch = resolve_gguf_arch((metadata or {}).get("general.architecture"))
    if info is None or (arch is not None and GGUF[arch][1].gguf_rope_freqs):
        return None
    if info["type"] != 0 or info["offset"] != 0:
        raise ValueError(NO_TABLE)
    data = memoryview(head).cast("B")
    size = 4 * math.prod(info["shape"])
    if len(data) < base + size:
        raise Incomplete()
    return np.frombuffer(bytes(data[base:base + size]), dtype="<f4").astype(np.float64)


def llama3_scaling(table: Any, config: Mapping[str, Any]) -> dict[str, Any] | None:
    """T505.2: the rope_scaling (config.json's, of the llama3 kind) that makes llama.cpp's rope_freqs table."""
    table_arr = np.asarray(table, dtype=np.float64)
    width, theta = head_size(config), float(config.get("rope_theta", 10000.0))
    if table_arr.shape != (width // 2,) or not np.all(np.isfinite(table_arr)) or not np.all(table_arr >= 1 - 1e-6):
        raise ValueError(NO_TABLE)
    factor = float(table_arr.max())
    if factor - 1 < 1e-6:
        return None
    factor = float(round(factor)) if abs(round(factor) - factor) < 1e-5 * factor else factor
    tried: list[tuple[float, int | float]] = [(4.0, 8192)]
    between = (table_arr > 1 + 1e-4) & (table_arr < factor * (1 - 1e-4))
    if between.sum() >= 2:
        s = (1 / table_arr[between] - 1 / factor) / (1 - 1 / factor)
        fit = np.polyfit(rope_frequencies(width, theta)[between] / (2 * math.pi), s, 1)
        slope, at_zero = float(fit[0]), float(fit[1])
        if at_zero < 0 and slope > 0:
            high, original = 1 - 1 / at_zero, -slope / at_zero
            tried = [(float(round(high)), int(round(original))), (float(high), float(original)), *tried]
    for high, original in tried:
        scaling: dict[str, Any] = {
            "rope_type": "llama3",
            "factor": factor,
            "low_freq_factor": 1.0,
            "high_freq_factor": high,
            "original_max_position_embeddings": original,
        }
        try:
            if high > 1 and original > 0:
                rope_freqs_agree(table_arr, {**config, "rope_scaling": scaling})
                return scaling
        except ValueError:
            pass
    raise ValueError(NO_TABLE)


def rope_freqs_agree(table: Any, config: Mapping[str, Any]) -> None:
    """ValueError unless llama.cpp's rope_freqs (a divisor of each pair's angle) is what the original's rope_scaling
    makes."""
    norm_cfg = normalize(config)
    own = family_of(norm_cfg).gguf_rope_freqs
    if own:
        expected = own(norm_cfg)
    else:
        width = head_size(config)
        theta = config.get("rope_theta", 10000.0)
        expected = rope_frequencies(width, theta) / rope_frequencies(width, theta, config.get("rope_scaling"))
    table_arr = np.asarray(table, dtype=np.float64)
    worst = float(np.max(np.abs(table_arr - expected) / expected)) if table_arr.shape == expected.shape else float("inf")
    if not worst <= 1e-5:
        raise ValueError(f"This GGUF scales its RoPE otherwise than the original's rope_scaling says (by {worst:.1e} "
                         f"at most).")
