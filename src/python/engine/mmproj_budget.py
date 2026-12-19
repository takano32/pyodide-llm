"""Vision patch budget estimation and EXIF orientation resize helpers (T938.2.1, T1647)."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

MAX_IMAGE_DIM: int = 32768
MAX_EXIF_BYTES: int = 64 * 1024 * 1024
MAX_EXIF_IFD_ENTRIES: int = 4096
PDF_SCAN_MIN_CHARS_PER_PAGE: int = 24


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got bool {value!r}")
    try:
        parsed = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if min_value is not None and parsed < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {parsed}")
    if max_value is not None and parsed > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {parsed}")
    return parsed


def _require_pos_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    out = float(cast(int | float, value))
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be positive and finite when specified, got {value!r}")
    return out


def _validate_image_3d(rgb: Any, name: str = "rgb") -> NDArray[Any]:
    if rgb is None or isinstance(rgb, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a 3D (H, W, C) image array, got {type(rgb).__name__}")
    arr = np.asarray(rgb)
    if arr.ndim != 3:
        raise ValueError(f"{name} must be 3D (H, W, C), got shape {arr.shape}")
    h, w, c = arr.shape
    if h <= 0 or w <= 0 or c <= 0:
        raise ValueError(f"{name} dimensions must be positive, got shape {arr.shape}")
    if h > MAX_IMAGE_DIM or w > MAX_IMAGE_DIM:
        raise ValueError(f"{name} dimensions {h}x{w} exceed maximum supported size {MAX_IMAGE_DIM}")
    return arr


def _bilinear_resize(img: NDArray[Any], new_h: int, new_w: int) -> NDArray[Any]:
    """Bilinear resize for (H, W, C) float32 image in pure NumPy."""
    arr = _validate_image_3d(img, "img")
    nh = _require_int(new_h, "new_h", min_value=1, max_value=MAX_IMAGE_DIM)
    nw = _require_int(new_w, "new_w", min_value=1, max_value=MAX_IMAGE_DIM)
    h, w, _c = arr.shape
    if h == nh and w == nw:
        return arr.astype(np.float32, copy=False)
    y = np.linspace(0.0, h - 1.0, nh, dtype=np.float32) if nh > 1 else np.zeros(1, dtype=np.float32)
    x = np.linspace(0.0, w - 1.0, nw, dtype=np.float32) if nw > 1 else np.zeros(1, dtype=np.float32)
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    dy = (y - y0)[:, None, None]
    dx = (x - x0)[None, :, None]
    top = arr[y0][:, x0] * (1.0 - dx) + arr[y0][:, x1] * dx
    bot = arr[y1][:, x0] * (1.0 - dx) + arr[y1][:, x1] * dx
    return (top * (1.0 - dy) + bot * dy).astype(np.float32)


def estimate_patch_budget(
    width: int,
    height: int,
    *,
    patch_size: int = 16,
    merge_size: int = 2,
    max_size: int = 768,
    hidden_dim: int = 1024,
) -> dict[str, int | float]:
    """Estimate vision patch grid, merged token count, and activation memory (MB) (T922.2.1)."""
    w = _require_int(width, "width", min_value=1, max_value=MAX_IMAGE_DIM)
    h = _require_int(height, "height", min_value=1, max_value=MAX_IMAGE_DIM)
    ps = _require_int(patch_size, "patch_size", min_value=1, max_value=MAX_IMAGE_DIM)
    ms = _require_int(merge_size, "merge_size", min_value=1, max_value=MAX_IMAGE_DIM)
    msize = _require_int(max_size, "max_size", min_value=1, max_value=MAX_IMAGE_DIM)
    hdim = _require_int(hidden_dim, "hidden_dim", min_value=1)

    factor = ps * ms
    if max(h, w) > msize:
        scale = msize / float(max(h, w))
        h = max(factor, int(round(h * scale)))
        w = max(factor, int(round(w * scale)))
    new_h = max(factor, int(round(h / factor)) * factor)
    new_w = max(factor, int(round(w / factor)) * factor)
    grid_h = new_h // ps
    grid_w = new_w // ps
    num_patches = grid_h * grid_w
    tokens = (grid_h // ms) * (grid_w // ms)
    # Approximate FP32 patch + attention workspace footprint in MB
    patch_bytes = num_patches * 3 * ps * ps * 4
    embed_bytes = num_patches * hdim * 4 * 4
    est_mb = round((patch_bytes + embed_bytes) / (1024 * 1024), 2)
    return {
        "resized_width": new_w,
        "resized_height": new_h,
        "grid_h": grid_h,
        "grid_w": grid_w,
        "patches": num_patches,
        "tokens": tokens,
        "estimated_memory_mb": est_mb,
    }


def parse_jpeg_exif_orientation(data: bytes | bytearray | memoryview) -> int:
    """Read EXIF Orientation tag (1..8) from JPEG APP1 header; return 1 if absent (T922.2.2)."""
    if not isinstance(cast(object, data), (bytes, bytearray, memoryview)):
        raise TypeError(f"JPEG data must be bytes-like, got {type(data).__name__}")
    buf = memoryview(data)
    if buf.ndim != 1 or buf.itemsize != 1:
        buf = buf.cast("B")
    if len(buf) > MAX_EXIF_BYTES:
        raise ValueError(f"JPEG buffer exceeds maximum supported size ({len(buf)} > {MAX_EXIF_BYTES} bytes)")
    if len(buf) < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
        return 1
    pos = 2
    while pos + 4 <= len(buf):
        if buf[pos] != 0xFF:
            break
        while pos + 1 < len(buf) and buf[pos + 1] == 0xFF:
            pos += 1
        if pos + 2 > len(buf):
            break
        marker = buf[pos + 1]
        pos += 2
        if marker in (0xD9, 0xDA):  # EOI or SOS
            break
        if marker == 0x01 or (0xD0 <= marker <= 0xD7):
            continue
        if pos + 2 > len(buf):
            break
        seg_len = int.from_bytes(buf[pos : pos + 2], "big")
        if seg_len < 2 or pos + seg_len > len(buf):
            break
        if marker == 0xE1 and seg_len >= 16 and bytes(buf[pos + 2 : pos + 8]) == b"Exif\x00\x00":
            tiff = buf[pos + 8 : pos + seg_len]
            if len(tiff) < 8:
                return 1
            endian = bytes(tiff[0:2])
            if endian == b"II":
                bo: Any = "little"
            elif endian == b"MM":
                bo = "big"
            else:
                return 1
            if int.from_bytes(tiff[2:4], bo) != 42:
                return 1
            ifd_off = int.from_bytes(tiff[4:8], bo)
            if ifd_off < 8 or ifd_off + 2 > len(tiff):
                return 1
            count = min(int.from_bytes(tiff[ifd_off : ifd_off + 2], bo), MAX_EXIF_IFD_ENTRIES)
            entry_pos = ifd_off + 2
            for _ in range(count):
                if entry_pos + 12 > len(tiff):
                    break
                tag = int.from_bytes(tiff[entry_pos : entry_pos + 2], bo)
                if tag == 0x0112:
                    val = int.from_bytes(tiff[entry_pos + 8 : entry_pos + 10], bo)
                    return val if 1 <= val <= 8 else 1
                entry_pos += 12
            return 1
        pos += seg_len
    return 1


def apply_exif_orientation(rgb: NDArray[Any], orientation: int) -> NDArray[Any]:
    """Apply EXIF Orientation (1..8) to an (H, W, C) image array (T922.2.2)."""
    arr = _validate_image_3d(rgb, "rgb")
    ori = _require_int(orientation, "orientation")
    if ori == 2:
        return np.ascontiguousarray(arr[:, ::-1])
    if ori == 3:
        return np.ascontiguousarray(arr[::-1, ::-1])
    if ori == 4:
        return np.ascontiguousarray(arr[::-1, :])
    if ori == 5:
        return np.ascontiguousarray(np.rot90(arr, k=1)[:, ::-1])
    if ori == 6:
        return np.ascontiguousarray(np.rot90(arr, k=3))
    if ori == 7:
        return np.ascontiguousarray(np.rot90(arr, k=3)[:, ::-1])
    if ori == 8:
        return np.ascontiguousarray(np.rot90(arr, k=1))
    return arr


def resize_with_exif(
    rgb: NDArray[Any],
    *,
    orientation: int = 1,
    max_side: int = 768,
) -> NDArray[Any]:
    """Apply EXIF rotation and downscale high-resolution images so max(H, W) <= max_side (T922.2.2)."""
    arr = _validate_image_3d(rgb, "rgb")
    side = _require_int(max_side, "max_side", min_value=1, max_value=MAX_IMAGE_DIM)
    oriented = apply_exif_orientation(np.asarray(arr, dtype=np.float32), orientation)
    h, w = int(oriented.shape[0]), int(oriented.shape[1])
    if max(h, w) <= side:
        return oriented
    scale = side / float(max(h, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    return _bilinear_resize(oriented, new_h, new_w)


def mobile_vision_limits(device_memory_gb: float | None) -> dict[str, int | float]:
    """Return vision activation memory (MB), max image side, and token ceiling for device RAM (T1233)."""
    if device_memory_gb is not None:
        mem_gb = _require_pos_float(device_memory_gb, "device_memory_gb")
        if mem_gb <= 4.0:
            return {"memory_ceiling_mb": 32.0, "max_side": 512, "token_ceiling": 768}
        if mem_gb <= 8.0:
            return {"memory_ceiling_mb": 64.0, "max_side": 640, "token_ceiling": 1536}
    return {"memory_ceiling_mb": 160.0, "max_side": 768, "token_ceiling": 3072}


def plan_vision_batch_budget(
    images: Sequence[tuple[int, int]],
    *,
    device_memory_gb: float | None = None,
    patch_size: int = 16,
    merge_size: int = 2,
    hidden_dim: int = 1024,
    max_images: int = 4,
) -> dict[str, Any]:
    """Plan multi-image tile/resolution budget coupled to mobile RAM ceiling (T1233).

    Automatically steps down effective_max_size in multiples of (patch_size * merge_size)
    so multi-image batches stay within both memory_ceiling_mb and token_ceiling.
    """
    raw_images = cast(object, images)
    if raw_images is None or isinstance(raw_images, (str, bytes, bytearray)) or not isinstance(raw_images, Sequence):
        raise ValueError(f"images must be a sequence of (width, height) pairs, got {type(images).__name__}")
    ps = _require_int(patch_size, "patch_size", min_value=1, max_value=MAX_IMAGE_DIM)
    ms = _require_int(merge_size, "merge_size", min_value=1, max_value=MAX_IMAGE_DIM)
    hdim = _require_int(hidden_dim, "hidden_dim", min_value=1)
    max_img = _require_int(max_images, "max_images", min_value=1)

    limits = mobile_vision_limits(device_memory_gb)
    mem_ceiling = float(limits["memory_ceiling_mb"])
    tok_ceiling = int(limits["token_ceiling"])
    start_max_side = int(limits["max_side"])

    if not images:
        return {
            "fits": True,
            "effective_max_size": start_max_side,
            "memory_ceiling_mb": mem_ceiling,
            "token_ceiling": tok_ceiling,
            "total_tokens": 0,
            "total_memory_mb": 0.0,
            "per_image": [],
            "downscaled": False,
            "reason": "empty",
        }
    if len(images) > max_img:
        return {
            "fits": False,
            "effective_max_size": start_max_side,
            "memory_ceiling_mb": mem_ceiling,
            "token_ceiling": tok_ceiling,
            "total_tokens": 0,
            "total_memory_mb": 0.0,
            "per_image": [],
            "downscaled": False,
            "reason": f"too_many_images ({len(images)} > {max_img})",
        }

    dims: list[tuple[int, int]] = []
    for idx, item in enumerate(images):
        raw_item = cast(object, item)
        if isinstance(raw_item, (str, bytes, bytearray)) or not isinstance(raw_item, Sequence) or len(item) != 2:
            raise ValueError(f"images[{idx}] must be a (width, height) pair, got {item!r}")
        dims.append(
            (
                _require_int(item[0], f"images[{idx}][0] (width)", min_value=1, max_value=MAX_IMAGE_DIM),
                _require_int(item[1], f"images[{idx}][1] (height)", min_value=1, max_value=MAX_IMAGE_DIM),
            )
        )

    factor = ps * ms
    min_side = min(start_max_side, factor * 4)  # 128px floor for 16*2, never exceeding start_max_side
    candidate = start_max_side
    best: dict[str, Any] | None = None

    while candidate >= min_side:
        per_image = [
            estimate_patch_budget(
                w,
                h,
                patch_size=ps,
                merge_size=ms,
                max_size=candidate,
                hidden_dim=hdim,
            )
            for (w, h) in dims
        ]
        total_tokens = sum(int(item["tokens"]) for item in per_image)
        total_mem = round(sum(float(item["estimated_memory_mb"]) for item in per_image), 2)
        fits = total_mem <= mem_ceiling and total_tokens <= tok_ceiling
        best = {
            "fits": fits,
            "effective_max_size": candidate,
            "memory_ceiling_mb": mem_ceiling,
            "token_ceiling": tok_ceiling,
            "total_tokens": total_tokens,
            "total_memory_mb": total_mem,
            "per_image": per_image,
            "downscaled": candidate < start_max_side,
            "reason": "ok" if fits else "exceeds_mobile_ram_budget",
        }
        if fits:
            return best
        candidate -= factor

    if best is None:
        raise RuntimeError("No candidate vision resolution was evaluated")
    return best


VISION_RESOLUTION_PRESETS: dict[str, dict[str, int | float | str]] = {
    "balanced": {
        "name": "balanced",
        "desktop_max_side": 768,
        "mobile_8gb_max_side": 640,
        "mobile_4gb_max_side": 512,
        "max_tiles": 1,
        "tile_overlap_px": 0,
        "min_side_floor": 128,
        "max_images": 4,
    },
    "ocr_document": {
        "name": "ocr_document",
        "desktop_max_side": 1280,
        "mobile_8gb_max_side": 960,
        "mobile_4gb_max_side": 768,
        "max_tiles": 4,
        "tile_overlap_px": 32,
        "min_side_floor": 256,
        "max_images": 2,
    },
    "ocr_code": {
        "name": "ocr_code",
        "desktop_max_side": 1536,
        "mobile_8gb_max_side": 1024,
        "mobile_4gb_max_side": 768,
        "max_tiles": 6,
        "tile_overlap_px": 32,
        "min_side_floor": 256,
        "max_images": 1,
    },
}


def resolve_vision_preset(preset: str) -> dict[str, int | float | str]:
    """Return a copy of the named vision resolution/tiling preset (T1251)."""
    if not isinstance(cast(object, preset), str) or preset not in VISION_RESOLUTION_PRESETS:
        raise ValueError(
            f"Unknown vision preset: {preset!r} (expected one of {sorted(VISION_RESOLUTION_PRESETS)})"
        )
    return dict(VISION_RESOLUTION_PRESETS[preset])


def plan_ocr_tile_grid(
    width: int,
    height: int,
    *,
    preset: str = "ocr_document",
    device_memory_gb: float | None = None,
    patch_size: int = 16,
    merge_size: int = 2,
    hidden_dim: int = 1024,
) -> dict[str, Any]:
    """Compute an aspect-aware high-resolution tile grid for OCR (documents, receipts, code) (T1251)."""
    w = _require_int(width, "width", min_value=1, max_value=MAX_IMAGE_DIM)
    h = _require_int(height, "height", min_value=1, max_value=MAX_IMAGE_DIM)
    ps = _require_int(patch_size, "patch_size", min_value=1, max_value=MAX_IMAGE_DIM)
    ms = _require_int(merge_size, "merge_size", min_value=1, max_value=MAX_IMAGE_DIM)
    hdim = _require_int(hidden_dim, "hidden_dim", min_value=1)

    cfg = resolve_vision_preset(preset)
    limits = mobile_vision_limits(device_memory_gb)
    mem_ceiling = float(limits["memory_ceiling_mb"])
    if device_memory_gb is not None and float(device_memory_gb) <= 4.0:
        target_max_side = int(cfg["mobile_4gb_max_side"])
        max_tiles = min(int(cfg["max_tiles"]), 2)
    elif device_memory_gb is not None and float(device_memory_gb) <= 8.0:
        target_max_side = int(cfg["mobile_8gb_max_side"])
        max_tiles = min(int(cfg["max_tiles"]), 4)
    else:
        target_max_side = int(cfg["desktop_max_side"])
        max_tiles = int(cfg["max_tiles"])

    overlap = int(cfg["tile_overlap_px"])
    factor = ps * ms
    tile_side = max(int(cfg["min_side_floor"]), factor, (min(int(limits["max_side"]), target_max_side) // factor) * factor)

    per_tile = estimate_patch_budget(
        tile_side,
        tile_side,
        patch_size=ps,
        merge_size=ms,
        max_size=tile_side,
        hidden_dim=hdim,
    )
    per_tile_mem = float(per_tile["estimated_memory_mb"])
    per_tile_tokens = int(per_tile["tokens"])
    max_mem_tiles = max(1, int(mem_ceiling // per_tile_mem)) if per_tile_mem > 0 else max_tiles
    effective_max_tiles = min(max_tiles, max_mem_tiles)

    aspect = w / float(h)
    best_grid = (1, 1)
    best_score = float("inf")
    # Choose (cols, rows) <= effective_max_tiles whose aspect matches the source image and maximizes legibility
    for cols in range(1, effective_max_tiles + 1):
        for rows in range(1, effective_max_tiles + 1):
            if cols * rows > effective_max_tiles:
                continue
            if cols * rows == 1 and max(w, h) > tile_side and effective_max_tiles > 1:
                continue
            grid_aspect = cols / float(rows)
            aspect_err = abs(math.log(max(aspect, 1e-6) / max(grid_aspect, 1e-6)))
            coverage_bonus = -0.05 * (cols * rows)
            score = aspect_err + coverage_bonus
            if score < best_score:
                best_score = score
                best_grid = (cols, rows)

    cols, rows = best_grid
    n_tiles = cols * rows
    total_mem = round(per_tile_mem * n_tiles, 2)
    total_tokens = per_tile_tokens * n_tiles

    # Compute overlapping tile bounding boxes in original pixel coordinates
    step_x = w / float(cols)
    step_y = h / float(rows)
    half_ov = overlap // 2
    boxes: list[tuple[int, int, int, int]] = []
    for r in range(rows):
        y0 = max(0, int(round(r * step_y)) - (half_ov if r > 0 else 0))
        y1 = min(h, int(round((r + 1) * step_y)) + (half_ov if r < rows - 1 else 0))
        for c in range(cols):
            x0 = max(0, int(round(c * step_x)) - (half_ov if c > 0 else 0))
            x1 = min(w, int(round((c + 1) * step_x)) + (half_ov if c < cols - 1 else 0))
            boxes.append((x0, y0, x1, y1))

    return {
        "preset": preset,
        "grid": (cols, rows),
        "tile_count": cols * rows,
        "tile_side": tile_side,
        "tile_overlap_px": overlap,
        "boxes": boxes,
        "total_tokens": total_tokens,
        "total_memory_mb": total_mem,
        "memory_ceiling_mb": mem_ceiling,
        "fits": total_mem <= mem_ceiling,
    }


def classify_pdf_ingest_mode(
    extracted_text: str,
    page_count: int = 1,
    *,
    has_vision_model: bool = True,
    preferred_mode: str = "auto",
    min_chars_per_page: int = PDF_SCAN_MIN_CHARS_PER_PAGE,
) -> dict[str, Any]:
    """Classify PDF attachment into Vision page-image vs RAG text ingestion (T1258).

    Detects scanned/image-only PDFs where text extraction yields empty or sparse text
    (< min_chars_per_page non-whitespace characters per page) and recommends Vision
    routing while preserving explicit user overrides ("rag" or "vision").
    """
    if not isinstance(cast(object, extracted_text), str):
        raise ValueError(f"extracted_text must be a string, got {type(extracted_text).__name__}")
    pages = _require_int(page_count, "page_count", min_value=1)
    min_chars = _require_int(min_chars_per_page, "min_chars_per_page", min_value=1)
    if not isinstance(cast(object, has_vision_model), bool):
        raise ValueError(f"has_vision_model must be a bool, got {has_vision_model!r}")
    if not isinstance(cast(object, preferred_mode), str):
        raise ValueError(f"preferred_mode must be a string, got {preferred_mode!r}")
    mode = preferred_mode.strip().lower()
    if mode not in ("auto", "rag", "vision"):
        raise ValueError(f"Unsupported preferred_mode: {preferred_mode!r}")

    non_ws_chars = len("".join(extracted_text.split()))
    chars_per_page = round(non_ws_chars / float(pages), 2)
    is_scanned = non_ws_chars == 0 or chars_per_page < float(min_chars)

    if mode == "vision":
        return {
            "selected_mode": "vision",
            "recommended_mode": "vision",
            "is_scanned": is_scanned,
            "non_ws_chars": non_ws_chars,
            "chars_per_page": chars_per_page,
            "vision_available": has_vision_model,
            "needs_vision_model": not has_vision_model,
            "reason": "manual_vision" if has_vision_model else "manual_vision_unavailable",
        }
    if mode == "rag":
        return {
            "selected_mode": "rag",
            "recommended_mode": "vision" if is_scanned else "rag",
            "is_scanned": is_scanned,
            "non_ws_chars": non_ws_chars,
            "chars_per_page": chars_per_page,
            "vision_available": has_vision_model,
            "needs_vision_model": False,
            "reason": "manual_rag_sparse_warning" if is_scanned else "manual_rag",
        }

    # auto mode
    if is_scanned:
        return {
            "selected_mode": "vision",
            "recommended_mode": "vision",
            "is_scanned": True,
            "non_ws_chars": non_ws_chars,
            "chars_per_page": chars_per_page,
            "vision_available": has_vision_model,
            "needs_vision_model": not has_vision_model,
            "reason": "auto_scanned_to_vision" if has_vision_model else "auto_scanned_vision_required",
        }
    return {
        "selected_mode": "rag",
        "recommended_mode": "rag",
        "is_scanned": False,
        "non_ws_chars": non_ws_chars,
        "chars_per_page": chars_per_page,
        "vision_available": has_vision_model,
        "needs_vision_model": False,
        "reason": "auto_text_to_rag",
    }
