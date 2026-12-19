"""T3105: Pure-NumPy dynamic image tiling helpers for VLMs.

Supports four dynamic tiling strategies with zero extra dependencies (no Pillow required):
- ``internvl``: best-aspect-ratio dynamic grid tiling with optional thumbnail tile.
- ``llava_next``: AnyRes grid selection with aspect-preserving padding and optional base tile.
- ``gemma3``: Pan&Scan crop grid helper with optional global tile.
- ``phi4_multimodal``: HD Transform (``dynamic_hd`` grid) with optional global tile.
- ``qwen2_vl``: Qwen2-VL / Qwen2.5-VL / Qwen3-VL smart resize preserving aspect ratio within pixel bounds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

DEFAULT_INTERNVL_TILE_SIZE: Final[int] = 448
DEFAULT_LLAVA_NEXT_TILE_SIZE: Final[int] = 336
DEFAULT_GEMMA3_TILE_SIZE: Final[int] = 896
DEFAULT_PHI4_TILE_SIZE: Final[int] = 448
DEFAULT_LLAVA_NEXT_GRIDS: Final[tuple[tuple[int, int], ...]] = (
    (1, 2),
    (2, 1),
    (2, 2),
    (1, 3),
    (3, 1),
)
DEFAULT_QWEN2VL_FACTOR: Final[int] = 28
DEFAULT_QWEN2VL_MIN_PIXELS: Final[int] = 56 * 56
DEFAULT_QWEN2VL_MAX_PIXELS: Final[int] = 1280 * 28 * 28
DEFAULT_QWEN2VL_MAX_RATIO: Final[float] = 200.0
MAX_TILES: Final[int] = 256
SUPPORTED_TILING_STRATEGIES: Final[frozenset[str]] = frozenset(
    {"internvl", "llava_next", "gemma3", "phi4_multimodal"}
)

__all__ = [
    "DEFAULT_GEMMA3_TILE_SIZE",
    "DEFAULT_INTERNVL_TILE_SIZE",
    "DEFAULT_LLAVA_NEXT_GRIDS",
    "DEFAULT_LLAVA_NEXT_TILE_SIZE",
    "DEFAULT_PHI4_TILE_SIZE",
    "DEFAULT_QWEN2VL_FACTOR",
    "DEFAULT_QWEN2VL_MAX_PIXELS",
    "DEFAULT_QWEN2VL_MAX_RATIO",
    "DEFAULT_QWEN2VL_MIN_PIXELS",
    "MAX_TILES",
    "SUPPORTED_TILING_STRATEGIES",
    "TiledImage",
    "bilinear_resize",
    "gemma3_pan_and_scan_grid",
    "internvl_best_grid",
    "llava_next_best_grid",
    "phi4_multimodal_hd_grid",
    "qwen2_vl_smart_resize",
    "smart_resize_qwen2_vl",
    "tile_gemma3_pan_and_scan",
    "tile_image_for_projector",
    "tile_internvl",
    "tile_llava_next",
    "tile_phi4_multimodal",
]


@dataclass(frozen=True)
class TiledImage:
    """Result of dynamically tiling an image.

    Attributes:
        tiles: Stacked float32 tile array of shape ``(num_tiles, tile_size, tile_size, C)``.
        grid: Local tile grid ``(grid_h, grid_w)`` in ``(rows, cols)`` order.
        has_global: ``True`` if a full-image thumbnail/base/global tile is included.
    """

    tiles: NDArray[Any]
    grid: tuple[int, int]
    has_global: bool


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _require_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return out


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be bool, got {type(value).__name__}")
    return value


def _validate_image(image: Any, *, allow_any_channels: bool = False) -> NDArray[Any]:
    arr = np.asarray(image)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"image must be a numeric array, got dtype {arr.dtype}")
    if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] <= 0:
        raise ValueError(f"image must have shape (H, W, C) with positive dims; got {arr.shape}")
    if not allow_any_channels and arr.shape[2] not in (3, 4):
        raise ValueError(f"image must have 3 or 4 channels (H, W, 3|4); got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError("image contains non-finite values (NaN or Inf)")
    return arr.astype(np.float32, copy=False)


def _validate_hw(height: int, width: int) -> tuple[int, int]:
    h = _require_int(height, "height", min_value=1)
    w = _require_int(width, "width", min_value=1)
    return h, w


def bilinear_resize(image: NDArray[Any], new_h: int, new_w: int) -> NDArray[Any]:
    """Bilinear resize for an ``(H, W, C)`` image in pure NumPy.

    Returns a contiguous ``float32`` array of shape ``(new_h, new_w, C)``.
    """
    arr = _validate_image(image, allow_any_channels=True)
    th = _require_int(new_h, "new_h", min_value=1)
    tw = _require_int(new_w, "new_w", min_value=1)
    h, w, _c = arr.shape
    if h == th and w == tw:
        return arr.astype(np.float32, copy=False)
    y = np.linspace(0.0, h - 1.0, th, dtype=np.float32) if th > 1 else np.zeros(1, dtype=np.float32)
    x = np.linspace(0.0, w - 1.0, tw, dtype=np.float32) if tw > 1 else np.zeros(1, dtype=np.float32)
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    dy = (y - y0)[:, None, None]
    dx = (x - x0)[None, :, None]
    top = arr[y0][:, x0] * (np.float32(1.0) - dx) + arr[y0][:, x1] * dx
    bot = arr[y1][:, x0] * (np.float32(1.0) - dx) + arr[y1][:, x1] * dx
    return (top * (np.float32(1.0) - dy) + bot * dy).astype(np.float32)


def _resize_and_pad(
    image: NDArray[Any],
    target_h: int,
    target_w: int,
    *,
    pad_value: float = 0.0,
) -> NDArray[Any]:
    """Resize image preserving aspect ratio to fit inside ``(target_h, target_w)`` and center-pad."""
    h, w, c = image.shape
    scale = min(target_w / float(w), target_h / float(h))
    fit_h = max(1, min(target_h, int(round(h * scale))))
    fit_w = max(1, min(target_w, int(round(w * scale))))
    resized = bilinear_resize(image, fit_h, fit_w)
    if fit_h == target_h and fit_w == target_w:
        return resized
    canvas = np.full((target_h, target_w, c), np.float32(pad_value), dtype=np.float32)
    off_y = (target_h - fit_h) // 2
    off_x = (target_w - fit_w) // 2
    canvas[off_y : off_y + fit_h, off_x : off_x + fit_w] = resized
    return canvas


def _split_grid(image: NDArray[Any], grid_h: int, grid_w: int, tile_size: int) -> list[NDArray[Any]]:
    """Split ``(grid_h * tile_size, grid_w * tile_size, C)`` into row-major tiles."""
    tiles: list[NDArray[Any]] = []
    for row in range(grid_h):
        y0 = row * tile_size
        y1 = y0 + tile_size
        for col in range(grid_w):
            x0 = col * tile_size
            x1 = x0 + tile_size
            tiles.append(np.ascontiguousarray(image[y0:y1, x0:x1]))
    return tiles


def internvl_best_grid(
    height: int,
    width: int,
    *,
    min_num: int = 1,
    max_num: int = 12,
    tile_size: int = DEFAULT_INTERNVL_TILE_SIZE,
) -> tuple[int, int]:
    """Select the best ``(grid_h, grid_w)`` tile grid for InternVL dynamic tiling."""
    orig_h, orig_w = _validate_hw(height, width)
    lo = _require_int(min_num, "min_num", min_value=1, max_value=MAX_TILES)
    hi = _require_int(max_num, "max_num", min_value=lo, max_value=MAX_TILES)
    ts = _require_int(tile_size, "tile_size", min_value=1)

    target_ratios: list[tuple[int, int]] = []
    for n in range(lo, hi + 1):
        for gh in range(1, n + 1):
            for gw in range(1, n + 1):
                if lo <= gh * gw <= hi and (gh, gw) not in target_ratios:
                    target_ratios.append((gh, gw))
    target_ratios.sort(key=lambda r: (r[0] * r[1], r[0], r[1]))

    aspect_ratio = orig_w / float(orig_h)
    best_diff = float("inf")
    best_grid = (1, 1)
    area = orig_h * orig_w
    for gh, gw in target_ratios:
        ratio = gw / float(gh)
        diff = abs(aspect_ratio - ratio)
        if diff < best_diff:
            best_diff = diff
            best_grid = (gh, gw)
        elif diff == best_diff and area > 0.5 * ts * ts * gh * gw:
            best_grid = (gh, gw)
    return best_grid


def tile_internvl(
    image: NDArray[Any],
    *,
    tile_size: int = DEFAULT_INTERNVL_TILE_SIZE,
    min_num: int = 1,
    max_num: int = 12,
    use_thumbnail: bool = True,
) -> TiledImage:
    """Dynamically tile an RGB/RGBA image using InternVL best-aspect-ratio grid tiling.

    When ``use_thumbnail=True`` and more than one local tile is produced, a full-image
    thumbnail resized to ``(tile_size, tile_size, C)`` is appended as the final tile.
    """
    arr = _validate_image(image)
    ts = _require_int(tile_size, "tile_size", min_value=1)
    thumb = _require_bool(use_thumbnail, "use_thumbnail")
    gh, gw = internvl_best_grid(arr.shape[0], arr.shape[1], min_num=min_num, max_num=max_num, tile_size=ts)
    resized = bilinear_resize(arr, gh * ts, gw * ts)
    tiles = _split_grid(resized, gh, gw, ts)
    has_global = False
    if thumb and len(tiles) != 1:
        tiles.append(bilinear_resize(arr, ts, ts))
        has_global = True
    return TiledImage(tiles=np.stack(tiles, axis=0), grid=(gh, gw), has_global=has_global)


def llava_next_best_grid(
    height: int,
    width: int,
    *,
    tile_size: int = DEFAULT_LLAVA_NEXT_TILE_SIZE,
    candidate_grids: Sequence[tuple[int, int]] = DEFAULT_LLAVA_NEXT_GRIDS,
) -> tuple[int, int]:
    """Select the best ``(grid_h, grid_w)`` AnyRes grid for LLaVA-NeXT.

    Maximizes effective unpadded resolution, breaking ties by minimizing wasted padded area.
    """
    orig_h, orig_w = _validate_hw(height, width)
    _require_int(tile_size, "tile_size", min_value=1)
    raw_grids: object = cast(object, candidate_grids)
    if isinstance(raw_grids, (str, bytes, bytearray)) or not isinstance(raw_grids, Sequence):
        raise TypeError(f"candidate_grids must be a sequence of (grid_h, grid_w) tuples, got {type(candidate_grids).__name__}")
    if not candidate_grids:
        raise ValueError("candidate_grids must be non-empty")

    best_grid: tuple[int, int] | None = None
    best_effective = -1
    best_wasted = float("inf")
    orig_area = orig_h * orig_w

    for idx, pair in enumerate(candidate_grids):
        raw_pair: object = cast(object, pair)
        if not isinstance(raw_pair, tuple) or len(pair) != 2:
            raise ValueError(f"candidate_grids[{idx}] must be a 2-tuple (grid_h, grid_w), got {pair!r}")
        gh = _require_int(pair[0], f"candidate_grids[{idx}][0]", min_value=1, max_value=MAX_TILES)
        gw = _require_int(pair[1], f"candidate_grids[{idx}][1]", min_value=1, max_value=MAX_TILES)
        if gh * gw > MAX_TILES:
            raise ValueError(f"candidate_grids[{idx}] tile count {gh * gw} exceeds MAX_TILES ({MAX_TILES})")

        cand_h = gh * tile_size
        cand_w = gw * tile_size
        scale = min(cand_w / float(orig_w), cand_h / float(orig_h))
        down_w = int(orig_w * scale)
        down_h = int(orig_h * scale)
        effective = min(down_w * down_h, orig_area)
        wasted = (cand_w * cand_h) - effective
        if effective > best_effective or (effective == best_effective and wasted < best_wasted):
            best_effective = effective
            best_wasted = wasted
            best_grid = (gh, gw)

    if best_grid is None:
        raise RuntimeError("No candidate tiling grid was selected")
    return best_grid


def tile_llava_next(
    image: NDArray[Any],
    *,
    tile_size: int = DEFAULT_LLAVA_NEXT_TILE_SIZE,
    candidate_grids: Sequence[tuple[int, int]] = DEFAULT_LLAVA_NEXT_GRIDS,
    include_base: bool = True,
    pad_value: float = 0.0,
) -> TiledImage:
    """Dynamically tile an RGB/RGBA image using LLaVA-NeXT AnyRes grid selection.

    When ``include_base=True``, the full image resized to ``(tile_size, tile_size, C)``
    is prepended at index 0 ahead of the row-major local tiles.
    """
    arr = _validate_image(image)
    ts = _require_int(tile_size, "tile_size", min_value=1)
    add_base = _require_bool(include_base, "include_base")
    pv = _require_float(pad_value, "pad_value")
    gh, gw = llava_next_best_grid(arr.shape[0], arr.shape[1], tile_size=ts, candidate_grids=candidate_grids)
    padded = _resize_and_pad(arr, gh * ts, gw * ts, pad_value=pv)
    local_tiles = _split_grid(padded, gh, gw, ts)
    tiles = [bilinear_resize(arr, ts, ts), *local_tiles] if add_base else local_tiles
    return TiledImage(tiles=np.stack(tiles, axis=0), grid=(gh, gw), has_global=add_base)


def gemma3_pan_and_scan_grid(
    height: int,
    width: int,
    *,
    min_crop_size: int = 256,
    max_num_crops: int = 4,
    min_ratio_to_crop: float = 1.5,
) -> tuple[int, int]:
    """Compute the ``(grid_h, grid_w)`` Pan&Scan crop grid for Gemma 3.

    Returns ``(1, 1)`` when the aspect ratio is below ``min_ratio_to_crop`` or the image
    is too small to divide into crops of at least ``min_crop_size``.
    """
    orig_h, orig_w = _validate_hw(height, width)
    min_cs = _require_int(min_crop_size, "min_crop_size", min_value=1)
    max_crops = _require_int(max_num_crops, "max_num_crops", min_value=1, max_value=MAX_TILES)
    min_ratio = _require_float(min_ratio_to_crop, "min_ratio_to_crop", min_value=1.0)

    if max_crops == 1:
        return (1, 1)

    if orig_w >= orig_h:
        ratio = orig_w / float(orig_h)
        if ratio < min_ratio:
            return (1, 1)
        max_by_size = max(1, orig_w // min_cs)
        gw = min(max_crops, max_by_size, max(2, int(round(ratio))))
        return (1, gw)

    ratio = orig_h / float(orig_w)
    if ratio < min_ratio:
        return (1, 1)
    max_by_size = max(1, orig_h // min_cs)
    gh = min(max_crops, max_by_size, max(2, int(round(ratio))))
    return (gh, 1)


def tile_gemma3_pan_and_scan(
    image: NDArray[Any],
    *,
    tile_size: int = DEFAULT_GEMMA3_TILE_SIZE,
    min_crop_size: int = 256,
    max_num_crops: int = 4,
    min_ratio_to_crop: float = 1.5,
    include_global: bool = True,
) -> TiledImage:
    """Tile an RGB/RGBA image using Gemma 3 Pan&Scan crops with optional global image.

    When ``grid == (1, 1)``, only the global tile is returned (if ``include_global=True``)
    or a single resized tile (if ``include_global=False``). When multiple crops are produced,
    each crop is extracted from the original image along the grid and resized to
    ``(tile_size, tile_size, C)``; if ``include_global=True``, the full-image tile is prepended.
    """
    arr = _validate_image(image)
    ts = _require_int(tile_size, "tile_size", min_value=1)
    add_global = _require_bool(include_global, "include_global")
    gh, gw = gemma3_pan_and_scan_grid(
        arr.shape[0],
        arr.shape[1],
        min_crop_size=min_crop_size,
        max_num_crops=max_num_crops,
        min_ratio_to_crop=min_ratio_to_crop,
    )

    if gh == 1 and gw == 1:
        single = bilinear_resize(arr, ts, ts)
        return TiledImage(tiles=single[None, ...], grid=(1, 1), has_global=add_global)

    h, w = arr.shape[:2]
    tiles: list[NDArray[Any]] = []
    if add_global:
        tiles.append(bilinear_resize(arr, ts, ts))

    for row in range(gh):
        y0 = (row * h) // gh
        y1 = max(y0 + 1, ((row + 1) * h) // gh)
        for col in range(gw):
            x0 = (col * w) // gw
            x1 = max(x0 + 1, ((col + 1) * w) // gw)
            tiles.append(bilinear_resize(arr[y0:y1, x0:x1], ts, ts))

    return TiledImage(tiles=np.stack(tiles, axis=0), grid=(gh, gw), has_global=add_global)


def phi4_multimodal_hd_grid(
    height: int,
    width: int,
    *,
    tile_size: int = DEFAULT_PHI4_TILE_SIZE,
    dynamic_hd: int = 36,
) -> tuple[int, int]:
    """Compute the ``(grid_h, grid_w)`` HD Transform grid for Phi-4 Multimodal.

    Follows the ``dynamic_hd`` scaling rule so ``grid_h * grid_w <= dynamic_hd``.
    """
    orig_h, orig_w = _validate_hw(height, width)
    ts = _require_int(tile_size, "tile_size", min_value=1)
    hd_max = _require_int(dynamic_hd, "dynamic_hd", min_value=1, max_value=MAX_TILES)

    transposed = False
    w, h = orig_w, orig_h
    if w < h:
        w, h = h, w
        transposed = True

    ratio = w / float(h)
    scale = 1
    while scale * math.ceil(scale / ratio) <= hd_max:
        scale += 1
    scale = max(1, scale - 1)

    new_w = scale * ts
    new_h = max(ts, int(round(new_w / ratio)))
    gw = min(hd_max, scale)
    gh = max(1, math.ceil(new_h / ts))
    while gh * gw > hd_max and gh > 1:
        gh -= 1

    if transposed:
        return (gw, gh)
    return (gh, gw)


def tile_phi4_multimodal(
    image: NDArray[Any],
    *,
    tile_size: int = DEFAULT_PHI4_TILE_SIZE,
    dynamic_hd: int = 36,
    include_global: bool = True,
    pad_value: float = 0.0,
) -> TiledImage:
    """Dynamically tile an RGB/RGBA image using Phi-4 Multimodal HD Transform.

    Resizes the image to fit inside the ``dynamic_hd`` grid while preserving aspect ratio,
    center-pads to tile multiples, splits into local ``(tile_size, tile_size, C)`` tiles,
    and optionally prepends the global resized image at index 0.
    """
    arr = _validate_image(image)
    ts = _require_int(tile_size, "tile_size", min_value=1)
    add_global = _require_bool(include_global, "include_global")
    pv = _require_float(pad_value, "pad_value")
    gh, gw = phi4_multimodal_hd_grid(arr.shape[0], arr.shape[1], tile_size=ts, dynamic_hd=dynamic_hd)
    padded = _resize_and_pad(arr, gh * ts, gw * ts, pad_value=pv)
    local_tiles = _split_grid(padded, gh, gw, ts)
    tiles = [bilinear_resize(arr, ts, ts), *local_tiles] if add_global else local_tiles
    return TiledImage(tiles=np.stack(tiles, axis=0), grid=(gh, gw), has_global=add_global)


def qwen2_vl_smart_resize(
    height: int,
    width: int,
    *,
    factor: int = DEFAULT_QWEN2VL_FACTOR,
    min_pixels: int = DEFAULT_QWEN2VL_MIN_PIXELS,
    max_pixels: int = DEFAULT_QWEN2VL_MAX_PIXELS,
    max_ratio: float = DEFAULT_QWEN2VL_MAX_RATIO,
) -> tuple[int, int]:
    """Compute ``(new_h, new_w)`` for Qwen2-VL / Qwen2.5-VL / Qwen3-VL smart resize.

    Guarantees both dimensions are multiples of ``factor`` while preserving aspect ratio
    and keeping ``min_pixels <= new_h * new_w <= max_pixels`` whenever feasible.
    """
    orig_h, orig_w = _validate_hw(height, width)
    f = _require_int(factor, "factor", min_value=1)
    min_px = _require_int(min_pixels, "min_pixels", min_value=1)
    max_px = _require_int(max_pixels, "max_pixels", min_value=min_px)
    ratio_limit = _require_float(max_ratio, "max_ratio", min_value=1.0)

    aspect = max(orig_h, orig_w) / float(min(orig_h, orig_w))
    if aspect > ratio_limit:
        raise ValueError(
            f"Absolute aspect ratio ({aspect:.2f}) exceeds max_ratio ({ratio_limit:.2f})."
        )

    h_bar = max(f, int(round(orig_h / float(f))) * f)
    w_bar = max(f, int(round(orig_w / float(f))) * f)
    if h_bar * w_bar > max_px:
        beta = math.sqrt((orig_h * orig_w) / float(max_px))
        h_bar = max(f, math.floor(orig_h / beta / float(f)) * f)
        w_bar = max(f, math.floor(orig_w / beta / float(f)) * f)
    elif h_bar * w_bar < min_px:
        beta = math.sqrt(float(min_px) / float(orig_h * orig_w))
        h_bar = max(f, math.ceil(orig_h * beta / float(f)) * f)
        w_bar = max(f, math.ceil(orig_w * beta / float(f)) * f)
    return (h_bar, w_bar)


def smart_resize_qwen2_vl(
    image: NDArray[Any],
    *,
    factor: int = DEFAULT_QWEN2VL_FACTOR,
    min_pixels: int = DEFAULT_QWEN2VL_MIN_PIXELS,
    max_pixels: int = DEFAULT_QWEN2VL_MAX_PIXELS,
    max_ratio: float = DEFAULT_QWEN2VL_MAX_RATIO,
) -> NDArray[Any]:
    """Resize an RGB/RGBA image using Qwen2-VL smart resize in pure NumPy."""
    arr = _validate_image(image)
    new_h, new_w = qwen2_vl_smart_resize(
        arr.shape[0],
        arr.shape[1],
        factor=factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        max_ratio=max_ratio,
    )
    return bilinear_resize(arr, new_h, new_w)


_TILING_STRATEGY_ALIASES: Final[dict[str, str]] = {
    "internvl": "internvl",
    "llava_next": "llava_next",
    "llava-next": "llava_next",
    "anyres": "llava_next",
    "mlp": "llava_next",
    "gemma3": "gemma3",
    "gemma4": "gemma3",
    "pan_and_scan": "gemma3",
    "phi4": "phi4_multimodal",
    "phi4_multimodal": "phi4_multimodal",
    "phi4-multimodal": "phi4_multimodal",
    "hd_transform": "phi4_multimodal",
}


def tile_image_for_projector(
    image: NDArray[Any],
    strategy: str,
    *,
    tile_size: int | None = None,
    **kwargs: Any,
) -> TiledImage:
    """Dispatch dynamic image tiling by projector name or tiling strategy."""
    raw_strategy: object = cast(object, strategy)
    if not isinstance(raw_strategy, str) or not strategy.strip():
        raise ValueError(f"strategy must be a non-empty string, got {strategy!r}")
    canonical = _TILING_STRATEGY_ALIASES.get(strategy.strip().lower())
    if canonical is None:
        supported = ", ".join(sorted(SUPPORTED_TILING_STRATEGIES))
        raise ValueError(
            f"Unsupported tiling strategy {strategy!r}. Supported: {supported}."
        )
    if canonical == "internvl":
        ts = DEFAULT_INTERNVL_TILE_SIZE if tile_size is None else tile_size
        return tile_internvl(image, tile_size=ts, **kwargs)
    if canonical == "llava_next":
        ts = DEFAULT_LLAVA_NEXT_TILE_SIZE if tile_size is None else tile_size
        return tile_llava_next(image, tile_size=ts, **kwargs)
    if canonical == "gemma3":
        ts = DEFAULT_GEMMA3_TILE_SIZE if tile_size is None else tile_size
        return tile_gemma3_pan_and_scan(image, tile_size=ts, **kwargs)
    ts = DEFAULT_PHI4_TILE_SIZE if tile_size is None else tile_size
    return tile_phi4_multimodal(image, tile_size=ts, **kwargs)
