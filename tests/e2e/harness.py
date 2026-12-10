"""T976.1: Unified Python browser E2E & GPU-check harness (replaces tests/lib/ & tests/gpu-check/).

Provides a threaded COOP/COEP static HTTP server for SharedArrayBuffer/WASM
isolation, 3-browser Playwright launch configuration (chromium/firefox/webkit),
and numerical GPU step verification helpers.
"""
from __future__ import annotations

import functools
import http.server
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from engine.benchmark_check import max_relative_error

BROWSERS = ("chromium", "firefox", "webkit")

COI_HEADERS = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cache-Control": "no-store",
}


class _CoiHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        for k, v in COI_HEADERS.items():
            self.send_header(k, v)
        super().end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


@contextmanager
def serve_coi_directory(root: Path, host: str = "127.0.0.1", port: int = 0) -> Iterator[str]:
    """Serve `root` over localhost with COOP/COEP headers on an ephemeral port."""
    handler = functools.partial(_CoiHandler, directory=str(root))
    server = http.server.ThreadingHTTPServer((host, port), handler)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{actual_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def browser_launch_options(browser: str, *, webgpu: bool = False) -> dict[str, Any]:
    """Return Playwright Python launch options for chromium, firefox, or webkit."""
    if browser not in BROWSERS:
        raise ValueError(f"Unsupported browser: {browser!r}")
    opts: dict[str, Any] = {"headless": True}
    if browser == "chromium" and webgpu:
        opts["args"] = [
            "--enable-unsafe-webgpu",
            "--enable-features=Vulkan,UseSkiaRenderer",
            "--disable-gpu-sandbox",
        ]
    return opts


def verify_gpu_check_steps(
    gpu_outputs: Sequence[np.ndarray],
    cpu_refs: Sequence[np.ndarray],
    tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Verify layer-by-layer GPU outputs against CPU references (tests/gpu-check/steps.ts)."""
    if len(gpu_outputs) != len(cpu_refs):
        raise ValueError(f"Step count mismatch: {len(gpu_outputs)} vs {len(cpu_refs)}")
    errors = [max_relative_error(g, c) for g, c in zip(gpu_outputs, cpu_refs, strict=True)]
    worst = max(errors, default=0.0)
    return {"ok": worst <= tolerance, "steps": len(errors), "worst_rel_error": worst, "errors": errors}
