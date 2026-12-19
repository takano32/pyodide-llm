"""T284 / T3073: Vision encoders (mmproj GGUF) for multimodal models.

Reads standalone mmproj GGUF files (F32, F16, BF16, Q8_0, and quantized GGUF types such as
Q4_0, Q4_1, Q5_0, Q5_1, Q2_K..Q6_K, IQ4_NL, IQ4_XS via ``convert.readers``), preprocesses
RGB images, runs pure-NumPy ViT/SigLIP + projector forward passes, and returns float32
vision embeddings ready to feed into ``Llama.forward_embeddings()``.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from convert.gguf import gguf_read
from numpy.typing import NDArray

from engine.image_tiling import bilinear_resize
from engine.mmproj_vision_base import (
    GGUF_BF16,
    GGUF_F16,
    GGUF_F32,
    GGUF_IQ4_NL,
    GGUF_IQ4_XS,
    GGUF_Q2_K,
    GGUF_Q3_K,
    GGUF_Q4_0,
    GGUF_Q4_1,
    GGUF_Q4_K,
    GGUF_Q5_0,
    GGUF_Q5_1,
    GGUF_Q5_K,
    GGUF_Q6_K,
    GGUF_Q8_0,
    SUPPORTED_GGUF_TYPES,
    BaseVisionEncoder,
    avg_pool_2d,
    dequantize_q8_0,
    gelu,
    layer_norm,
    pixel_unshuffle,
    quick_gelu,
    read_tensor,
    rms_norm,
    rotate_half,
    silu,
    softmax,
)
from engine.mmproj_vision_families import (
    GemmaVision,
    InternVLVision,
    LFMVision,
    Llama4Vision,
    MLPVision,
    Phi4Vision,
    PixtralVision,
    Qwen3VLVision,
    ResamplerVision,
)

_avg_pool_2d = avg_pool_2d
_bilinear_resize = bilinear_resize
_dequantize_q8_0 = dequantize_q8_0
_gelu = gelu
_layer_norm = layer_norm
_pixel_unshuffle = pixel_unshuffle
_quick_gelu = quick_gelu
_read_tensor = read_tensor
_rms_norm = rms_norm
_rotate_half = rotate_half
_silu = silu
_softmax = softmax

PROJECTOR_REGISTRY: dict[str, type[BaseVisionEncoder]] = {
    # Existing Qwen-VL spatial merger family
    "qwen3vl_merger": Qwen3VLVision,
    "qwen35vl_merger": Qwen3VLVision,
    "qwen4vl_merger": Qwen3VLVision,
    "qwen4exp_merger": Qwen3VLVision,
    # Qwen2-VL / Qwen2.5-VL spatial merger family
    "qwen2vl_merger": Qwen3VLVision,
    "qwen2.5vl_merger": Qwen3VLVision,
    # LLaVA / CLIP / Granite Vision MLP
    "mlp": MLPVision,
    # Gemma 3 / Gemma 4 SigLIP + AvgPool / soft-tokens
    "gemma3": GemmaVision,
    "gemma4": GemmaVision,
    # Mistral / Pixtral patch merger
    "pixtral": PixtralVision,
    # LFM-VL pixel-unshuffle + MLP
    "lfm2": LFMVision,
    "lfm3": LFMVision,
    # InternVL pixel-unshuffle + LN + MLP
    "internvl": InternVLVision,
    # Llama 4 ViT + pixel-unshuffle + adapter MLP
    "llama4": Llama4Vision,
    # Phi-4 Multimodal SigLIP + spatial merge + MLP
    "phi4": Phi4Vision,
    # Perceiver / cross-attention resampler
    "resampler": ResamplerVision,
}

SUPPORTED_PROJECTORS = frozenset(PROJECTOR_REGISTRY.keys())


def load_mmproj(source: str | Path | bytes | bytearray | memoryview) -> BaseVisionEncoder:
    """Load an mmproj GGUF file from a path or raw bytes and dispatch via PROJECTOR_REGISTRY."""
    raw = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    view = memoryview(raw)
    meta, tensor_infos, data_offset = gguf_read(raw)
    projector_type = str(meta.get("clip.projector_type", "qwen3vl_merger"))
    cls = PROJECTOR_REGISTRY.get(projector_type)
    if cls is None:
        raise ValueError(f"Unsupported clip.projector_type: {projector_type}")
    tensors = {name: _read_tensor(view, data_offset, info) for name, info in tensor_infos.items()}
    return cls(meta, tensors)


_vision_cache: tuple[tuple[int, bytes, bytes], BaseVisionEncoder] | None = None


def clear_vision_cache() -> None:
    """Drop the cached vision encoder so its weights can be reclaimed."""
    global _vision_cache
    _vision_cache = None


def cached_mmproj(mmproj_bytes: bytes | bytearray | memoryview) -> BaseVisionEncoder:
    global _vision_cache
    view = memoryview(mmproj_bytes)
    key = (len(view), bytes(view[:64]), bytes(view[-64:]))
    if _vision_cache is not None and _vision_cache[0] == key:
        return _vision_cache[1]
    vision = load_mmproj(view)
    _vision_cache = (key, vision)
    return vision


_cached_mmproj = cached_mmproj


def format_multi_image_batch(
    images: Sequence[NDArray[Any]],
    *,
    max_images: int = 8,
    allow_rgba: bool = True,
) -> list[NDArray[Any]]:
    """Validate and normalize a batch of RGB/RGBA images into contiguous float32 (H, W, 3) arrays."""
    raw_images = cast(object, images)
    if isinstance(raw_images, (str, bytes, bytearray)) or not isinstance(raw_images, Sequence):
        raise TypeError(f"images must be a sequence of image arrays, got {type(images).__name__}")
    if not images:
        raise ValueError("Expected at least one image in batch")
    raw_max_images = cast(object, max_images)
    if isinstance(raw_max_images, bool) or not isinstance(raw_max_images, int) or raw_max_images < 1:
        raise ValueError(f"max_images must be a positive int, got {max_images!r}")
    if len(images) > max_images:
        raise ValueError(f"Image batch size {len(images)} exceeds max_images ({max_images})")

    formatted: list[NDArray[Any]] = []
    allowed_channels = (3, 4) if allow_rgba else (3,)
    for idx, img in enumerate(images):
        arr = np.asarray(img)
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
            raise TypeError(f"images[{idx}] must be a numeric array, got dtype {arr.dtype}")
        if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] not in allowed_channels:
            expected_c = "3|4" if allow_rgba else "3"
            raise ValueError(
                f"images[{idx}] must have shape (H, W, {expected_c}) with positive H, W; got {arr.shape}"
            )
        rgb = arr[..., :3].astype(np.float32, copy=False)
        if not np.all(np.isfinite(rgb)):
            raise ValueError(f"images[{idx}] contains non-finite values (NaN or Inf)")
        formatted.append(np.ascontiguousarray(rgb, dtype=np.float32))
    return formatted


def encode_multi_image_batch(
    vision: Any,
    images: Sequence[NDArray[Any]],
    *,
    max_images: int = 8,
    max_size: int | None = None,
    allow_rgba: bool = True,
    on_progress: Callable[[int, int], Any] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Encode a batch of images via ``vision.encode`` and return concatenated embeddings + per-image offsets."""
    if not callable(getattr(vision, "encode", None)):
        raise TypeError("vision must provide a callable encode() method")
    raw_max_size = cast(object, max_size)
    if raw_max_size is not None and (isinstance(raw_max_size, bool) or not isinstance(raw_max_size, int) or raw_max_size < 1):
        raise ValueError(f"max_size must be a positive int or None, got {max_size!r}")
    if on_progress is not None and not callable(on_progress):
        raise TypeError(f"on_progress must be callable or None, got {type(on_progress).__name__}")
    if should_cancel is not None and not callable(should_cancel):
        raise TypeError(f"should_cancel must be callable or None, got {type(should_cancel).__name__}")

    if should_cancel is not None and should_cancel():
        raise InterruptedError("Multi-image vision encoding cancelled.")

    batch = format_multi_image_batch(images, max_images=max_images, allow_rgba=allow_rgba)
    total = len(batch)
    embs: list[NDArray[Any]] = []
    token_counts: list[int] = []
    offsets: list[int] = []
    cursor = 0
    projection_dim: int | None = None

    for idx, rgb in enumerate(batch):
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Multi-image vision encoding cancelled.")
        if should_cancel is not None:
            try:
                raw_emb = vision.encode(rgb, max_size=max_size, should_cancel=should_cancel)
            except TypeError:
                raw_emb = vision.encode(rgb, max_size=max_size)
        else:
            raw_emb = vision.encode(rgb, max_size=max_size)

        emb = np.asarray(raw_emb, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] == 0 or emb.shape[1] == 0:
            raise ValueError(
                f"vision.encode() must return non-empty 2D embeddings for images[{idx}], got shape {emb.shape}"
            )
        if not np.all(np.isfinite(emb)):
            raise ValueError(f"vision.encode() returned non-finite embeddings for images[{idx}]")
        if projection_dim is None:
            projection_dim = int(emb.shape[1])
        elif int(emb.shape[1]) != projection_dim:
            raise ValueError(
                f"Inconsistent projection_dim across images: expected {projection_dim}, got {emb.shape[1]} at images[{idx}]"
            )

        count = int(emb.shape[0])
        offsets.append(cursor)
        token_counts.append(count)
        cursor += count
        embs.append(np.ascontiguousarray(emb, dtype=np.float32))
        if on_progress is not None:
            on_progress(idx + 1, total)

    if projection_dim is None:
        raise RuntimeError("Vision projection dimension was not determined from encoded images")
    return {
        "embeddings": np.concatenate(embs, axis=0),
        "token_counts": token_counts,
        "offsets": offsets,
        "image_count": total,
        "projection_dim": projection_dim,
    }


__all__ = (
    "GGUF_BF16",
    "GGUF_F16",
    "GGUF_F32",
    "GGUF_IQ4_NL",
    "GGUF_IQ4_XS",
    "GGUF_Q2_K",
    "GGUF_Q3_K",
    "GGUF_Q4_0",
    "GGUF_Q4_1",
    "GGUF_Q4_K",
    "GGUF_Q5_0",
    "GGUF_Q5_1",
    "GGUF_Q5_K",
    "GGUF_Q6_K",
    "GGUF_Q8_0",
    "PROJECTOR_REGISTRY",
    "SUPPORTED_GGUF_TYPES",
    "SUPPORTED_PROJECTORS",
    "BaseVisionEncoder",
    "GemmaVision",
    "InternVLVision",
    "LFMVision",
    "Llama4Vision",
    "MLPVision",
    "Phi4Vision",
    "PixtralVision",
    "Qwen3VLVision",
    "ResamplerVision",
    "_avg_pool_2d",
    "_bilinear_resize",
    "_cached_mmproj",
    "_dequantize_q8_0",
    "_gelu",
    "_layer_norm",
    "_pixel_unshuffle",
    "_quick_gelu",
    "_read_tensor",
    "_rms_norm",
    "_rotate_half",
    "_silu",
    "_softmax",
    "cached_mmproj",
    "clear_vision_cache",
    "dequantize_q8_0",
    "encode_multi_image_batch",
    "format_multi_image_batch",
    "load_mmproj",
)
