"""Unit tests for PWA PNG icons, web manifest, apple-touch-icon, .dockerignore, and Dockerfile HEALTHCHECK (T3163.3.1)."""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _read_png_ihdr(path: Path) -> tuple[int, int, int, int]:
    """Return (width, height, bit_depth, color_type) from a PNG IHDR chunk."""
    data = path.read_bytes()
    assert data.startswith(PNG_SIGNATURE), f"{path} is missing PNG magic header"
    chunk_len, chunk_type = struct.unpack(">I4s", data[8:16])
    assert chunk_type == b"IHDR" and chunk_len == 13, f"{path} has invalid IHDR chunk"
    width, height, bit_depth, color_type = struct.unpack(">IIBB", data[16:26])
    return width, height, bit_depth, color_type


def test_pwa_png_icons_exist_with_valid_headers_and_dimensions() -> None:
    expected = {
        "icon-192.png": (192, 192),
        "icon-512.png": (512, 512),
    }
    for filename, (exp_w, exp_h) in expected.items():
        icon_path = REPO_ROOT / "public" / filename
        assert icon_path.is_file(), f"Missing {icon_path}"
        width, height, bit_depth, color_type = _read_png_ihdr(icon_path)
        assert (width, height) == (exp_w, exp_h), f"{filename}: expected {exp_w}x{exp_h}, got {width}x{height}"
        assert bit_depth == 8, f"{filename}: expected 8-bit depth, got {bit_depth}"
        assert color_type == 6, f"{filename}: expected RGBA (color_type=6), got {color_type}"


def test_manifest_lists_png_and_svg_icons() -> None:
    manifest_path = REPO_ROOT / "public" / "manifest.webmanifest"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    icons = manifest.get("icons", [])
    assert isinstance(icons, list)

    by_src = {(entry.get("src"), entry.get("sizes"), entry.get("type")) for entry in icons}
    assert ("./icon.svg", "any", "image/svg+xml") in by_src
    assert ("./icon-192.png", "192x192", "image/png") in by_src
    assert ("./icon-512.png", "512x512", "image/png") in by_src


def test_index_html_links_apple_touch_icon() -> None:
    html = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    assert re.search(
        r'<link\b[^>]*\brel="apple-touch-icon"[^>]*\bhref="icon-192\.png"[^>]*>',
        html,
    ), "index.html must contain apple-touch-icon link pointing to icon-192.png"


def test_dockerignore_and_dockerfile_healthcheck() -> None:
    dockerignore_path = REPO_ROOT / ".dockerignore"
    assert dockerignore_path.is_file(), ".dockerignore must exist"
    entries = {
        line.strip()
        for line in dockerignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in (".git", "node_modules", ".venv", ".tmp", "dist", "tests", "docs"):
        assert required in entries, f".dockerignore missing required exclusion: {required}"

    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "HEALTHCHECK" in dockerfile, "Dockerfile must contain HEALTHCHECK"
    assert "Cross-Origin-Opener-Policy" in dockerfile
    assert "Cross-Origin-Embedder-Policy" in dockerfile
