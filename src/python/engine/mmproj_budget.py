"""Vision patch budget estimation and EXIF orientation resize helpers (T938.2.1)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _bilinear_resize(img: NDArray[Any], new_h: int, new_w: int) -> NDArray[Any]:
    """Bilinear resize for (H, W, C) float32 image in pure NumPy."""
    h, w, _c = img.shape
    if h == new_h and w == new_w:
        return img.astype(np.float32, copy=False)
    y = np.linspace(0.0, h - 1.0, new_h, dtype=np.float32) if new_h > 1 else np.zeros(1, dtype=np.float32)
    x = np.linspace(0.0, w - 1.0, new_w, dtype=np.float32) if new_w > 1 else np.zeros(1, dtype=np.float32)
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    dy = (y - y0)[:, None, None]
    dx = (x - x0)[None, :, None]
    top = img[y0][:, x0] * (1.0 - dx) + img[y0][:, x1] * dx
    bot = img[y1][:, x0] * (1.0 - dx) + img[y1][:, x1] * dx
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
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive integers")
    if patch_size <= 0 or merge_size <= 0 or max_size <= 0:
        raise ValueError("patch_size, merge_size, and max_size must be positive")
    factor = patch_size * merge_size
    h, w = int(height), int(width)
    if max(h, w) > max_size:
        scale = max_size / float(max(h, w))
        h = max(factor, int(round(h * scale)))
        w = max(factor, int(round(w * scale)))
    new_h = max(factor, int(round(h / factor)) * factor)
    new_w = max(factor, int(round(w / factor)) * factor)
    grid_h = new_h // patch_size
    grid_w = new_w // patch_size
    num_patches = grid_h * grid_w
    tokens = (grid_h // merge_size) * (grid_w // merge_size)
    # Approximate FP32 patch + attention workspace footprint in MB
    patch_bytes = num_patches * 3 * patch_size * patch_size * 4
    embed_bytes = num_patches * hidden_dim * 4 * 4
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
    buf = memoryview(data)
    if len(buf) < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
        return 1
    pos = 2
    while pos + 4 <= len(buf):
        if buf[pos] != 0xFF:
            break
        marker = buf[pos + 1]
        pos += 2
        if marker in (0xD9, 0xDA):  # EOI or SOS
            break
        if marker == 0x01 or (0xD0 <= marker <= 0xD7):
            continue
        seg_len = int.from_bytes(buf[pos : pos + 2], "big")
        if seg_len < 2 or pos + seg_len > len(buf):
            break
        if marker == 0xE1 and seg_len >= 16 and bytes(buf[pos + 2 : pos + 8]) == b"Exif\x00\x00":
            tiff = buf[pos + 8 : pos + seg_len]
            if len(tiff) < 8:
                return 1
            endian = bytes(tiff[0:2])
            if endian == b"II":
                bo = "little"
            elif endian == b"MM":
                bo = "big"
            else:
                return 1
            if int.from_bytes(tiff[2:4], bo) != 42:
                return 1
            ifd_off = int.from_bytes(tiff[4:8], bo)
            if ifd_off + 2 > len(tiff):
                return 1
            count = int.from_bytes(tiff[ifd_off : ifd_off + 2], bo)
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
    if orientation == 2:
        return np.ascontiguousarray(rgb[:, ::-1])
    if orientation == 3:
        return np.ascontiguousarray(rgb[::-1, ::-1])
    if orientation == 4:
        return np.ascontiguousarray(rgb[::-1, :])
    if orientation == 5:
        return np.ascontiguousarray(np.rot90(rgb, k=1)[:, ::-1])
    if orientation == 6:
        return np.ascontiguousarray(np.rot90(rgb, k=3))
    if orientation == 7:
        return np.ascontiguousarray(np.rot90(rgb, k=3)[:, ::-1])
    if orientation == 8:
        return np.ascontiguousarray(np.rot90(rgb, k=1))
    return rgb


def resize_with_exif(
    rgb: NDArray[Any],
    *,
    orientation: int = 1,
    max_side: int = 768,
) -> NDArray[Any]:
    """Apply EXIF rotation and downscale high-resolution images so max(H, W) <= max_side (T922.2.2)."""
    oriented = apply_exif_orientation(np.asarray(rgb, dtype=np.float32), orientation)
    h, w = int(oriented.shape[0]), int(oriented.shape[1])
    if max(h, w) <= max_side:
        return oriented
    scale = max_side / float(max(h, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    return _bilinear_resize(oriented, new_h, new_w)


def mobile_vision_limits(device_memory_gb: float | None) -> dict[str, int | float]:
    """Return vision activation memory (MB), max image side, and token ceiling for device RAM (T1233)."""
    if device_memory_gb is not None and device_memory_gb <= 0:
        raise ValueError("device_memory_gb must be positive when specified")
    if device_memory_gb is not None and device_memory_gb <= 4.0:
        return {"memory_ceiling_mb": 32.0, "max_side": 512, "token_ceiling": 768}
    if device_memory_gb is not None and device_memory_gb <= 8.0:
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
    if len(images) > max_images:
        return {
            "fits": False,
            "effective_max_size": start_max_side,
            "memory_ceiling_mb": mem_ceiling,
            "token_ceiling": tok_ceiling,
            "total_tokens": 0,
            "total_memory_mb": 0.0,
            "per_image": [],
            "downscaled": False,
            "reason": f"too_many_images ({len(images)} > {max_images})",
        }

    factor = patch_size * merge_size
    min_side = factor * 4  # 128px floor for 16*2
    candidate = start_max_side
    best: dict[str, Any] | None = None

    while candidate >= min_side:
        per_image = [
            estimate_patch_budget(
                w,
                h,
                patch_size=patch_size,
                merge_size=merge_size,
                max_size=candidate,
                hidden_dim=hidden_dim,
            )
            for (w, h) in images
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

    assert best is not None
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
    if preset not in VISION_RESOLUTION_PRESETS:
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
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    cfg = resolve_vision_preset(preset)
    limits = mobile_vision_limits(device_memory_gb)
    mem_ceiling = float(limits["memory_ceiling_mb"])
    if device_memory_gb is not None and device_memory_gb <= 4.0:
        target_max_side = int(cfg["mobile_4gb_max_side"])
        max_tiles = min(int(cfg["max_tiles"]), 2)
    elif device_memory_gb is not None and device_memory_gb <= 8.0:
        target_max_side = int(cfg["mobile_8gb_max_side"])
        max_tiles = min(int(cfg["max_tiles"]), 4)
    else:
        target_max_side = int(cfg["desktop_max_side"])
        max_tiles = int(cfg["max_tiles"])

    overlap = int(cfg["tile_overlap_px"])
    factor = patch_size * merge_size
    tile_side = max(int(cfg["min_side_floor"]), (min(int(limits["max_side"]), target_max_side) // factor) * factor)

    per_tile = estimate_patch_budget(
        tile_side,
        tile_side,
        patch_size=patch_size,
        merge_size=merge_size,
        max_size=tile_side,
        hidden_dim=hidden_dim,
    )
    per_tile_mem = float(per_tile["estimated_memory_mb"])
    per_tile_tokens = int(per_tile["tokens"])
    max_mem_tiles = max(1, int(mem_ceiling // per_tile_mem)) if per_tile_mem > 0 else max_tiles
    effective_max_tiles = min(max_tiles, max_mem_tiles)

    aspect = width / float(height)
    best_grid = (1, 1)
    best_score = float("inf")
    # Choose (cols, rows) <= effective_max_tiles whose aspect matches the source image and maximizes legibility
    for cols in range(1, effective_max_tiles + 1):
        for rows in range(1, effective_max_tiles + 1):
            if cols * rows > effective_max_tiles:
                continue
            if cols * rows == 1 and max(width, height) > tile_side and effective_max_tiles > 1:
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
    step_x = width / float(cols)
    step_y = height / float(rows)
    half_ov = overlap // 2
    boxes: list[tuple[int, int, int, int]] = []
    for r in range(rows):
        y0 = max(0, int(round(r * step_y)) - (half_ov if r > 0 else 0))
        y1 = min(height, int(round((r + 1) * step_y)) + (half_ov if r < rows - 1 else 0))
        for c in range(cols):
            x0 = max(0, int(round(c * step_x)) - (half_ov if c > 0 else 0))
            x1 = min(width, int(round((c + 1) * step_x)) + (half_ov if c < cols - 1 else 0))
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
PDF_SCAN_MIN_CHARS_PER_PAGE = 24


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
    if page_count <= 0:
        raise ValueError("page_count must be positive")
    if min_chars_per_page < 1:
        raise ValueError("min_chars_per_page must be >= 1")
    mode = preferred_mode.strip().lower()
    if mode not in ("auto", "rag", "vision"):
        raise ValueError(f"Unsupported preferred_mode: {preferred_mode!r}")

    non_ws_chars = len("".join(extracted_text.split()))
    chars_per_page = round(non_ws_chars / float(page_count), 2)
    is_scanned = non_ws_chars == 0 or chars_per_page < float(min_chars_per_page)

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
