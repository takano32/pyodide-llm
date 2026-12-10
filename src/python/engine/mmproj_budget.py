"""Vision patch budget estimation and EXIF orientation resize helpers (T938.2.1)."""

from __future__ import annotations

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
