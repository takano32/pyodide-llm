"""Vision tower generation entrypoints (re-exports vision loader and patch budget helpers)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from engine.image_tiling import (
    TiledImage,
    bilinear_resize,
    gemma3_pan_and_scan_grid,
    internvl_best_grid,
    llava_next_best_grid,
    phi4_multimodal_hd_grid,
    qwen2_vl_smart_resize,
    smart_resize_qwen2_vl,
    tile_gemma3_pan_and_scan,
    tile_image_for_projector,
    tile_internvl,
    tile_llava_next,
    tile_phi4_multimodal,
)
from engine.mmproj_budget import (
    apply_exif_orientation,
    estimate_patch_budget,
    mobile_vision_limits,
    parse_jpeg_exif_orientation,
    plan_vision_batch_budget,
    resize_with_exif,
)
from engine.mmproj_vision import (
    GGUF_BF16,
    GGUF_F16,
    GGUF_F32,
    GGUF_IQ4_NL,
    GGUF_IQ4_XS,
    GGUF_Q4_0,
    GGUF_Q4_1,
    GGUF_Q4_K,
    GGUF_Q5_0,
    GGUF_Q5_1,
    GGUF_Q5_K,
    GGUF_Q6_K,
    GGUF_Q8_0,
    PROJECTOR_REGISTRY,
    SUPPORTED_GGUF_TYPES,
    SUPPORTED_PROJECTORS,
    BaseVisionEncoder,
    MuseGlimmerVision,
    Qwen3VLVision,
    cached_mmproj,
    clear_vision_cache,
    load_mmproj,
)

_cached_mmproj = cached_mmproj

__all__ = [
    "BaseVisionEncoder",
    "MuseGlimmerVision",
    "GGUF_BF16",
    "GGUF_F16",
    "GGUF_F32",
    "GGUF_IQ4_NL",
    "GGUF_IQ4_XS",
    "GGUF_Q4_0",
    "GGUF_Q4_1",
    "GGUF_Q4_K",
    "GGUF_Q5_0",
    "GGUF_Q5_1",
    "GGUF_Q5_K",
    "GGUF_Q6_K",
    "GGUF_Q8_0",
    "PROJECTOR_REGISTRY",
    "Path",
    "SUPPORTED_GGUF_TYPES",
    "SUPPORTED_PROJECTORS",
    "Qwen3VLVision",
    "TiledImage",
    "apply_exif_orientation",
    "bilinear_resize",
    "cached_mmproj",
    "clear_vision_cache",
    "estimate_patch_budget",
    "gemma3_pan_and_scan_grid",
    "generate_with_embeddings",
    "generate_with_image",
    "generate_with_video",
    "internvl_best_grid",
    "llava_next_best_grid",
    "load_mmproj",
    "mobile_vision_limits",
    "parse_jpeg_exif_orientation",
    "phi4_multimodal_hd_grid",
    "plan_vision_batch_budget",
    "prepare_vision_inputs",
    "qwen2_vl_smart_resize",
    "resize_with_exif",
    "smart_resize_qwen2_vl",
    "tile_gemma3_pan_and_scan",
    "tile_image_for_projector",
    "tile_internvl",
    "tile_llava_next",
    "tile_phi4_multimodal",
    "validate_vision_capability",
]


def validate_vision_capability(
    model: Any,
    *,
    mmproj_bytes: bytes | bytearray | memoryview | None = None,
    require_mmproj: bool = True,
    projector_type: str | None = None,
) -> dict[str, object]:
    """Verify that a model and vision projector support multimodal image/video input (T1234).

    Returns {supported: bool, reason: str, guidance: str}.
    """
    if model is None or not callable(getattr(model, "forward_embeddings", None)):
        return {
            "supported": False,
            "reason": "model_lacks_vision_embeddings",
            "guidance": (
                "The selected model is text-only and does not support image/video attachments. "
                "Switch to a multimodal vision model (with mmproj) to attach images."
            ),
        }
    if require_mmproj and (mmproj_bytes is None or len(memoryview(mmproj_bytes)) == 0):
        return {
            "supported": False,
            "reason": "missing_mmproj",
            "guidance": (
                "No vision projector (mmproj) is loaded for this model. "
                "Select a vision-capable model from the model picker to attach images."
            ),
        }
    if projector_type is not None and projector_type not in SUPPORTED_PROJECTORS:
        supported_list = ", ".join(sorted(SUPPORTED_PROJECTORS))
        return {
            "supported": False,
            "reason": "unsupported_projector_type",
            "guidance": (
                f"Unsupported vision projector type {projector_type!r}. "
                f"Supported projectors: {supported_list}."
            ),
        }
    return {"supported": True, "reason": "ok", "guidance": ""}


def _generate_with_vision_embeddings(
    model: Any,
    prompt: str,
    vis_embs: NDArray[Any],
    t0: float,
    steps: int = 0,
    echo: bool = False,
    seed: int | None = None,
    thinking: int = 0,
    **sampling_kwargs: Any,
) -> Iterator[str]:
    import codecs
    import time

    from engine.sampler import Sampling

    _ = (echo, thinking)
    marker = "<|im_start|>user\n"
    if marker in prompt:
        idx = prompt.index(marker) + len(marker)
        prefix_text, suffix_text = prompt[:idx], prompt[idx:]
    else:
        prefix_text, suffix_text = "", prompt

    specials = tuple(getattr(model, "specials", ()) or ())
    extra_specials = tuple(
        dict.fromkeys((*specials, "<|vision_start|>", "<|vision_end|>", "<|image_start|>", "<|image_end|>"))
    )

    def _enc(text: str) -> list[int]:
        if not text:
            return []
        try:
            return [int(t) for t in model.tokenizer.encode(text, extra_specials)]
        except TypeError:
            return [int(t) for t in model.tokenizer.encode(text)]

    prefix_ids = _enc(prefix_text)
    suffix_ids = _enc(suffix_text)
    bos = getattr(model, "bos", None)
    if bos is not None and (not prefix_ids or prefix_ids[0] != bos):
        prefix_ids = [int(bos), *prefix_ids]
    for start_tok, end_tok in (("<|vision_start|>", "<|vision_end|>"), ("<|image_start|>", "<|image_end|>")):
        try:
            vs = model.tokenizer.encode(start_tok, (start_tok,))
            ve = model.tokenizer.encode(end_tok, (end_tok,))
            if len(vs) == 1 and len(ve) == 1:
                prefix_ids = [*prefix_ids, int(vs[0])]
                suffix_ids = [int(ve[0]), *suffix_ids]
                break
        except (TypeError, KeyError, ValueError, LookupError):
            continue  # optional vision boundary tokens absent in this tokenizer

    prompt_len = len(prefix_ids) + len(vis_embs) + len(suffix_ids)
    if prompt_len < 1 or prompt_len > model.seq_len:
        raise ValueError(f"Vision prompt length {prompt_len} outside [1, {model.seq_len}]")
    pos = 0
    for tok in prefix_ids:
        model.forward(int(tok), pos, need_logits=False)
        pos += 1
    logits = model.forward_embeddings(vis_embs, pos=pos, need_logits=(len(suffix_ids) == 0))
    pos += len(vis_embs)
    for i, tok in enumerate(suffix_ids):
        logits = model.forward(int(tok), pos, need_logits=(i == len(suffix_ids) - 1))
        pos += 1

    t_prompt = time.perf_counter()
    prompt_tokens = pos
    prompt_seconds = max(t_prompt - t0, 1e-9)

    valid_fields = set(Sampling.__dataclass_fields__)
    sampling = Sampling(**{k: v for k, v in sampling_kwargs.items() if k in valid_fields and v is not None})
    rng = np.random.default_rng(seed)
    breakers: Any = (
        model.tokenizer.containing(getattr(sampling, "dry_sequence_breakers", ()))
        if sampling.dry > 0 and hasattr(model.tokenizer, "containing")
        else ()
    )
    draw = model.sampler.drawing(sampling, rng, breakers) if breakers else model.sampler.drawing(sampling, rng)
    stops: set[int] = set(getattr(model, "stop_tokens", ()) or ())
    eos = getattr(model, "eos", None)
    if eos is not None:
        stops.add(int(eos))
    limit = int(model.seq_len) - pos if not steps else min(int(steps), int(model.seq_len) - pos)
    history = list(prefix_ids) + list(suffix_ids)
    written: list[int] = []
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    first_token_seconds = prompt_seconds
    prev_tok = history[-1] if history else int(getattr(model, "bos", 1))

    try:
        for step_idx in range(max(0, limit)):
            tok = int(draw(logits, history, written))
            if step_idx == 0:
                first_token_seconds = max(time.perf_counter() - t0, 1e-9)
            if tok in stops:
                break
            written.append(tok)
            history.append(tok)
            piece = decoder.decode(model.tokenizer.decode(prev_tok, tok, getattr(model, "bos", 1)), final=False)
            prev_tok = tok
            if piece:
                yield piece
            if step_idx + 1 >= limit or pos >= model.seq_len:
                break
            logits = model.forward(tok, pos, need_logits=True)
            pos += 1
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail
    finally:
        total_seconds = max(time.perf_counter() - t0, 1e-9)
        gen_seconds = max(total_seconds - prompt_seconds, 1e-9)
        sampled_count = len(written)
        model.stats = {
            "tokens": prompt_tokens + sampled_count,
            "seconds": total_seconds,
            "tokens_per_second": sampled_count / gen_seconds if sampled_count else 0.0,
            "sampled": sampled_count,
            "prompt_tokens": prompt_tokens,
            "prompt_seconds": prompt_seconds,
            "prompt_tokens_per_second": prompt_tokens / prompt_seconds,
            "first_token_seconds": first_token_seconds,
            "thought": None,
            "thought_cut": False,
        }


def _f32_bytes(arr: NDArray[Any]) -> bytes:
    return np.ascontiguousarray(arr, dtype=np.float32).tobytes()


def prepare_vision_inputs(
    rgba_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    mmproj_bytes: bytes | bytearray | memoryview,
    max_size: int | None = None,
    *,
    dynamic_tiling: bool = False,
    tiling_strategy: str | None = None,
    tiling_kwargs: dict[str, Any] | None = None,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> dict[str, Any]:
    """T887.2: preprocess RGBA image and pack mmproj ViT float32 weights for WebGpuVisionRunner."""
    vision = _cached_mmproj(mmproj_bytes)
    rgba = np.frombuffer(rgba_bytes, dtype=np.uint8, count=int(width) * int(height) * 4).reshape(
        int(height), int(width), 4
    )
    rgb = rgba[:, :, :3]
    tiling_meta: dict[str, Any] | None = None
    tile_patches: list[bytes] | None = None
    if dynamic_tiling or tiling_strategy is not None:
        eff_tile_size = vision.image_size if max_size is None else int(max_size)
        tiled = vision.tile_image(
            rgb,
            strategy=tiling_strategy,
            tile_size=eff_tile_size,
            **(tiling_kwargs or {}),
        )
        preprocessed = [
            vision.preprocess(tiled.tiles[i][..., :3], max_size=eff_tile_size)
            for i in range(tiled.tiles.shape[0])
        ]
        patches, gh, gw = preprocessed[0]
        tile_patches = [_f32_bytes(p) for p, _, _ in preprocessed]
        tiling_meta = {
            "strategy": tiling_strategy if tiling_strategy is not None else vision.default_tiling_strategy,
            "grid": [int(tiled.grid[0]), int(tiled.grid[1])],
            "numTiles": int(tiled.tiles.shape[0]),
            "hasGlobal": bool(tiled.has_global),
        }
    elif (min_pixels is not None or max_pixels is not None) and isinstance(vision, Qwen3VLVision):
        patches, gh, gw = vision.preprocess(
            rgb,
            max_size=max_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
    else:
        patches, gh, gw = vision.preprocess(rgb, max_size=max_size)
    pos_embed = vision.interpolate_pos_embed(gh, gw)
    t = vision.tensors
    pw = t["v.patch_embd.weight"]
    if "v.patch_embd.weight.1" in t:
        pw = pw + t["v.patch_embd.weight.1"]
    pw = pw.reshape(vision.embed_dim, -1)
    ffn_dim = int(t["v.blk.0.ffn_up.weight"].shape[0])
    merger_hidden_dim = int(t["mm.0.weight"].shape[0])
    layers: list[dict[str, bytes]] = []
    for i in range(vision.n_layers):
        p = f"v.blk.{i}"
        layers.append(
            {
                "ln1W": _f32_bytes(t[f"{p}.ln1.weight"]),
                "ln1B": _f32_bytes(t[f"{p}.ln1.bias"]),
                "qkvW": _f32_bytes(t[f"{p}.attn_qkv.weight"]),
                "qkvB": _f32_bytes(t[f"{p}.attn_qkv.bias"]),
                "outW": _f32_bytes(t[f"{p}.attn_out.weight"]),
                "outB": _f32_bytes(t[f"{p}.attn_out.bias"]),
                "ln2W": _f32_bytes(t[f"{p}.ln2.weight"]),
                "ln2B": _f32_bytes(t[f"{p}.ln2.bias"]),
                "ffnUpW": _f32_bytes(t[f"{p}.ffn_up.weight"]),
                "ffnUpB": _f32_bytes(t[f"{p}.ffn_up.bias"]),
                "ffnDownW": _f32_bytes(t[f"{p}.ffn_down.weight"]),
                "ffnDownB": _f32_bytes(t[f"{p}.ffn_down.bias"]),
            }
        )
    return {
        "config": {
            "nLayers": vision.n_layers,
            "embedDim": vision.embed_dim,
            "nHeads": vision.n_heads,
            "headDim": vision.head_dim,
            "ffnDim": ffn_dim,
            "eps": vision.eps,
            "mergeSize": vision.merge_size,
            "projectionDim": vision.projection_dim,
            "patchDim": int(patches.shape[1]),
            "mergerHiddenDim": merger_hidden_dim,
        },
        "gh": int(gh),
        "gw": int(gw),
        "patches": _f32_bytes(patches),
        "posEmbed": _f32_bytes(pos_embed),
        "patchW": _f32_bytes(pw),
        "patchB": _f32_bytes(t["v.patch_embd.bias"]),
        "layers": layers,
        "postLnW": _f32_bytes(t["v.post_ln.weight"]),
        "postLnB": _f32_bytes(t["v.post_ln.bias"]),
        "mm0W": _f32_bytes(t["mm.0.weight"]),
        "mm0B": _f32_bytes(t["mm.0.bias"]),
        "mm2W": _f32_bytes(t["mm.2.weight"]),
        "mm2B": _f32_bytes(t["mm.2.bias"]),
        **({"tiling": tiling_meta, "tilePatches": tile_patches} if tiling_meta is not None else {}),
    }


def generate_with_embeddings(
    model: Any,
    prompt: str,
    emb_bytes: bytes | bytearray | memoryview,
    num_tokens: int,
    projection_dim: int,
    steps: int = 0,
    echo: bool = False,
    seed: int | None = None,
    thinking: int = 0,
    **sampling_kwargs: Any,
) -> Iterator[str]:
    """T887.2: inject precomputed float32 vision embeddings (e.g. from WebGpuVisionRunner) and yield text."""
    import time

    cap = validate_vision_capability(model, require_mmproj=False)
    if not cap["supported"]:
        raise ValueError(str(cap["guidance"]))
    t0 = time.perf_counter()
    n_tok = int(num_tokens)
    p_dim = int(projection_dim)
    vis_embs = (
        np.frombuffer(emb_bytes, dtype=np.float32, count=n_tok * p_dim)
        .reshape(n_tok, p_dim)
        .copy()
    )
    yield from _generate_with_vision_embeddings(
        model, prompt, vis_embs, t0, steps=steps, echo=echo, seed=seed, thinking=thinking, **sampling_kwargs
    )


def generate_with_image(
    model: Any,
    prompt: str,
    rgba_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    mmproj_bytes: bytes | bytearray | memoryview,
    steps: int = 0,
    echo: bool = False,
    seed: int | None = None,
    thinking: int = 0,
    on_progress: Callable[[int, int], Any] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    max_size: int | None = None,
    dynamic_tiling: bool = False,
    tiling_strategy: str | None = None,
    tiling_kwargs: dict[str, Any] | None = None,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    **sampling_kwargs: Any,
) -> Iterator[str]:
    """T284/T879: encode an RGBA image with mmproj, inject vision embeddings into the prompt, and yield generated text."""
    import time

    cap = validate_vision_capability(model, mmproj_bytes=mmproj_bytes, require_mmproj=True)
    if not cap["supported"]:
        raise ValueError(str(cap["guidance"]))
    t0 = time.perf_counter()
    vision = _cached_mmproj(mmproj_bytes)
    rgba = np.frombuffer(rgba_bytes, dtype=np.uint8, count=int(width) * int(height) * 4).reshape(
        int(height), int(width), 4
    )
    encode_kwargs: dict[str, Any] = {
        "on_progress": on_progress,
        "should_cancel": should_cancel,
    }
    if max_size is not None:
        encode_kwargs["max_size"] = max_size
    if dynamic_tiling or tiling_strategy is not None:
        encode_kwargs["dynamic_tiling"] = dynamic_tiling
        encode_kwargs["tiling_strategy"] = tiling_strategy
        if tiling_kwargs is not None:
            encode_kwargs["tiling_kwargs"] = tiling_kwargs
    if min_pixels is not None:
        encode_kwargs["min_pixels"] = min_pixels
    if max_pixels is not None:
        encode_kwargs["max_pixels"] = max_pixels
    vis_embs = vision.encode(rgba[:, :, :3], **encode_kwargs)
    yield from _generate_with_vision_embeddings(
        model, prompt, vis_embs, t0, steps=steps, echo=echo, seed=seed, thinking=thinking, **sampling_kwargs
    )


def generate_with_video(
    model: Any,
    prompt: str,
    frames_rgba: Sequence[bytes | bytearray | memoryview],
    width: int,
    height: int,
    mmproj_bytes: bytes | bytearray | memoryview,
    *,
    max_frames: int = 8,
    max_size: int | None = None,
    steps: int = 0,
    echo: bool = False,
    seed: int | None = None,
    thinking: int = 0,
    on_progress: Callable[[int, int], Any] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    **sampling_kwargs: Any,
) -> Iterator[str]:
    """T698/T324/T887.3: sample & encode RGBA video frames via engine.video.encode_video and yield generated text."""
    import time

    from engine.video import encode_video

    cap = validate_vision_capability(model, mmproj_bytes=mmproj_bytes, require_mmproj=True)
    if not cap["supported"]:
        raise ValueError(str(cap["guidance"]))
    t0 = time.perf_counter()
    vision = _cached_mmproj(mmproj_bytes)
    rgb_frames = [
        np.frombuffer(raw, dtype=np.uint8, count=int(width) * int(height) * 4).reshape(
            int(height), int(width), 4
        )[:, :, :3]
        for raw in frames_rgba
    ]
    vis_embs, _pos_ids = encode_video(
        vision,
        rgb_frames,
        max_frames=max_frames,
        max_size=max_size,
        on_progress=on_progress,
        should_cancel=should_cancel,
    )
    yield from _generate_with_vision_embeddings(
        model, prompt, vis_embs, t0, steps=steps, echo=echo, seed=seed, thinking=thinking, **sampling_kwargs
    )
