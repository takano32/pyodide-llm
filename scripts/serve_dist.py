#!/usr/bin/env python3
"""Hardened COI-enabled static HTTP server for pyodide-llm dist/ (T940.2)."""

from __future__ import annotations

import argparse
import errno
import os
import posixpath
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

DEFAULT_PORT_FALLBACK_ATTEMPTS = 20

STRICT_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".wasm": "application/wasm",
    ".wgsl": "text/wgsl; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".zip": "application/zip",
    ".bin": "application/octet-stream",
    ".so": "application/octet-stream",
}

COI_HEADERS: tuple[tuple[str, str], ...] = (
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Cross-Origin-Embedder-Policy", "require-corp"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("X-Content-Type-Options", "nosniff"),
)


def content_type_for(path: Path) -> str:
    return STRICT_MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")


def resolve_safe_path(root: Path, raw_url_path: str) -> tuple[Path | None, HTTPStatus]:
    """Resolve URL path safely under `root`.

    Returns `(resolved_file, HTTPStatus.OK)` on success, or `(None, status)` on
    traversal rejection (`FORBIDDEN`), directory listing denial (`FORBIDDEN`),
    or missing file (`NOT_FOUND`).
    """
    split = urlsplit(raw_url_path)
    decoded = unquote(split.path)
    if "\x00" in decoded or "\\" in decoded:
        return None, HTTPStatus.FORBIDDEN

    raw_segments = [seg for seg in decoded.split("/") if seg]
    if any(seg == ".." for seg in raw_segments):
        return None, HTTPStatus.FORBIDDEN

    normalized = posixpath.normpath(decoded or "/")
    rel = normalized.lstrip("/")
    root_resolved = root.resolve()
    candidate = (root_resolved / rel).resolve()

    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        return None, HTTPStatus.FORBIDDEN

    if candidate.is_dir():
        index_file = (candidate / "index.html").resolve()
        try:
            index_file.relative_to(root_resolved)
        except ValueError:
            return None, HTTPStatus.FORBIDDEN
        if index_file.is_file():
            return index_file, HTTPStatus.OK
        # Directory listing strictly disabled
        return None, HTTPStatus.FORBIDDEN

    if not candidate.is_file():
        return None, HTTPStatus.NOT_FOUND

    return candidate, HTTPStatus.OK


def make_handler(root: Path) -> type[BaseHTTPRequestHandler]:
    root_resolved = root.resolve()

    class CoiStaticHandler(BaseHTTPRequestHandler):
        def _send_coi_headers(self) -> None:
            for k, v in COI_HEADERS:
                self.send_header(k, v)

        def _serve(self, *, send_body: bool) -> None:
            target, status = resolve_safe_path(root_resolved, self.path)
            if target is None:
                body = f"{status.value} {status.phrase}\n".encode()
                self.send_response(status)
                self._send_coi_headers()
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if send_body:
                    self.wfile.write(body)
                return

            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self._send_coi_headers()
            self.send_header("Content-Type", content_type_for(target))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if send_body:
                self.wfile.write(data)

        def do_GET(self) -> None:
            self._serve(send_body=True)

        def do_HEAD(self) -> None:
            self._serve(send_body=False)

        def log_message(self, format: str, *args: object) -> None:
            # Keep logs concise and quiet during tests unless VERBOSE=1
            if os.environ.get("SERVE_DIST_VERBOSE") == "1":
                super().log_message(format, *args)

    return CoiStaticHandler


def create_server(
    root: Path,
    host: str = "0.0.0.0",
    port: int = 8080,
    *,
    fallback: bool = True,
    max_port_attempts: int = DEFAULT_PORT_FALLBACK_ATTEMPTS,
) -> ThreadingHTTPServer:
    if not (0 <= port <= 65535):
        raise ValueError(f"port must be between 0 and 65535, got {port}")
    handler = make_handler(root)
    if port == 0 or not fallback:
        return ThreadingHTTPServer((host, port), handler)

    attempts = max(1, max_port_attempts)
    last_port = min(65535, port + attempts - 1)
    for candidate_port in range(port, last_port + 1):
        try:
            return ThreadingHTTPServer((host, candidate_port), handler)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise

    return ThreadingHTTPServer((host, 0), handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="COI-enabled static server for dist/")
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST") or os.environ.get("BIND_HOST") or "0.0.0.0",
        help="Bind host (default: $HOST or 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port (default: $PORT or 8080)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("DIST_ROOT", "dist")),
        help="Static root directory (default: $DIST_ROOT or dist)",
    )
    args = parser.parse_args(argv)

    if not args.host or not args.host.strip():
        parser.error("--host must be non-empty")

    if args.port is None:
        raw_port = os.environ.get("PORT", "8080")
        try:
            port = int(raw_port)
        except ValueError:
            parser.error(f"invalid PORT environment variable: {raw_port!r}")
    else:
        port = args.port

    if not (0 <= port <= 65535):
        parser.error(f"--port must be between 0 and 65535 (got {port})")

    if not args.root.is_dir():
        parser.error(f"--root must be an existing directory: {args.root}")

    server = create_server(args.root, host=args.host, port=port)
    actual_port = server.server_address[1]
    if port != 0 and actual_port != port:
        print(
            f"serve_dist: port {port} in use, fell back to http://{args.host}:{actual_port} "
            f"(root={args.root.resolve()})"
        )
    else:
        print(f"serve_dist: listening on http://{args.host}:{actual_port} (root={args.root.resolve()})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
