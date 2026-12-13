#!/usr/bin/env python3
"""scripts/ci/check_live_site.py (T2695): Synthetic monitor for deployed GitHub Pages routes
(`/`, `/benchmark/`, `/decide/`) and referenced local `_astro/` assets.

Uses Python stdlib only (`urllib.request`, `html.parser`, `argparse`, `json`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from typing import Any

DEFAULT_BASE_URL = "https://takano32.github.io/pyodide-llm/"
DEFAULT_ROUTES: tuple[str, ...] = ("/", "/benchmark/", "/decide/")
USER_AGENT = "pyodide-llm-synthetic-monitor/1.0"


@dataclass(frozen=True)
class RouteCheckResult:
    route: str
    url: str
    ok: bool
    status: int | None
    bytes: int
    coop: str | None
    coep: str | None
    has_coi_serviceworker: bool
    assets_found: int
    elapsed_ms: float
    error: str | None = None


@dataclass(frozen=True)
class AssetCheckResult:
    url: str
    method: str
    ok: bool
    status: int | None
    elapsed_ms: float
    error: str | None = None


def normalize_base_url(base_url: str) -> str:
    """Validate and normalize a base HTTP(S) URL so it ends with a single trailing slash."""
    raw = base_url.strip()
    if not raw:
        raise ValueError("base_url must be non-empty")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid base URL (expected http/https with host): {base_url!r}")
    path = parsed.path or "/"
    if not path.endswith("/"):
        path = f"{path}/"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def resolve_route_url(base_url: str, route: str) -> str:
    """Resolve a site route (e.g. '/', '/benchmark/') against a normalized base URL."""
    base = normalize_base_url(base_url)
    rel = route.lstrip("/")
    return urllib.parse.urljoin(base, rel)


class _AssetHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): v for k, v in attrs if v is not None}
        tag_lower = tag.lower()
        if tag_lower == "script" and "src" in attr_map:
            self.refs.append(attr_map["src"])
        elif tag_lower == "link" and "href" in attr_map:
            rel = attr_map.get("rel", "").lower()
            if any(tok in rel for tok in ("stylesheet", "modulepreload", "preload")) or "_astro/" in attr_map["href"]:
                self.refs.append(attr_map["href"])


def extract_astro_assets(html_text: str, page_url: str) -> list[str]:
    """Extract sorted unique same-origin `_astro/` script/stylesheet asset URLs from HTML."""
    parser = _AssetHTMLParser()
    parser.feed(html_text)
    parser.close()

    page_parts = urllib.parse.urlsplit(page_url)
    page_origin = (page_parts.scheme, page_parts.netloc)

    assets: set[str] = set()
    for raw_ref in parser.refs:
        ref = raw_ref.strip()
        if not ref or ref.startswith(("data:", "javascript:", "mailto:", "#")):
            continue
        resolved = urllib.parse.urljoin(page_url, ref)
        parts = urllib.parse.urlsplit(resolved)
        if (parts.scheme, parts.netloc) != page_origin:
            continue
        if "/_astro/" not in parts.path:
            continue
        clean = urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))
        assets.add(clean)
    return sorted(assets)


def _perform_request(
    url: str,
    *,
    method: str,
    timeout: float,
    opener: urllib.request.OpenerDirector | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
    open_fn = opener.open if opener is not None else urllib.request.urlopen
    with open_fn(req, timeout=timeout) as resp:
        status = int(getattr(resp, "status", resp.getcode()))
        headers = {k.lower(): v for k, v in resp.headers.items()}
        body = resp.read() if method != "HEAD" else b""
        return status, headers, body


def _fetch_with_retries(
    url: str,
    *,
    method: str,
    timeout: float,
    retries: int,
    opener: urllib.request.OpenerDirector | None = None,
) -> tuple[int | None, dict[str, str], bytes, str | None]:
    last_error: str | None = None
    last_status: int | None = None
    for attempt in range(retries + 1):
        try:
            status, headers, body = _perform_request(url, method=method, timeout=timeout, opener=opener)
            if status >= 500 and attempt < retries:
                last_status = status
                last_error = f"HTTP {status}"
                continue
            return status, headers, body, None
        except urllib.error.HTTPError as exc:
            last_status = int(exc.code)
            last_error = f"HTTP {exc.code}: {exc.reason}"
            if exc.code >= 500 and attempt < retries:
                continue
            return last_status, {}, b"", last_error
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = str(getattr(exc, "reason", exc))
            if attempt < retries:
                continue
            return None, {}, b"", last_error
    return last_status, {}, b"", last_error


def check_asset(
    url: str,
    *,
    timeout: float,
    retries: int = 1,
    opener: urllib.request.OpenerDirector | None = None,
) -> AssetCheckResult:
    """Verify an asset URL returns HTTP 200 using HEAD with GET fallback on 405/501."""
    started = time.perf_counter()
    method = "HEAD"
    status, _headers, _body, error = _fetch_with_retries(
        url, method="HEAD", timeout=timeout, retries=retries, opener=opener
    )
    if status in (405, 501):
        method = "GET"
        status, _headers, _body, error = _fetch_with_retries(
            url, method="GET", timeout=timeout, retries=retries, opener=opener
        )
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    ok = error is None and status == 200
    if not ok and error is None:
        error = f"Expected HTTP 200, got HTTP {status}"
    return AssetCheckResult(
        url=url,
        method=method,
        ok=ok,
        status=status,
        elapsed_ms=elapsed_ms,
        error=error,
    )


def check_live_site(
    base_url: str = DEFAULT_BASE_URL,
    *,
    routes: Sequence[str] = DEFAULT_ROUTES,
    timeout: float = 15.0,
    retries: int = 1,
    check_assets: bool = True,
    require_coop_coep: bool = False,
    opener: urllib.request.OpenerDirector | None = None,
) -> dict[str, Any]:
    """Run synthetic monitoring checks across routes and referenced `_astro/` assets."""
    normalized_base = normalize_base_url(base_url)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be a positive finite number, got {timeout!r}")
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries!r}")

    route_results: list[RouteCheckResult] = []
    discovered_assets: set[str] = set()

    for route in routes:
        url = resolve_route_url(normalized_base, route)
        started = time.perf_counter()
        status, headers, body, error = _fetch_with_retries(
            url, method="GET", timeout=timeout, retries=retries, opener=opener
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        coop = headers.get("cross-origin-opener-policy")
        coep = headers.get("cross-origin-embedder-policy")
        html_text = body.decode("utf-8", errors="replace") if body else ""
        has_coi_sw = "coi-serviceworker" in html_text.lower()
        page_assets = extract_astro_assets(html_text, url) if status == 200 and html_text else []
        discovered_assets.update(page_assets)

        ok = error is None and status == 200 and bool(html_text.strip())
        if error is None and status != 200:
            error = f"Expected HTTP 200, got HTTP {status}"
        elif error is None and not html_text.strip():
            error = "Response HTML body is empty"
        elif ok and require_coop_coep:
            has_native_coop_coep = (coop == "same-origin") and (coep in ("require-corp", "credentialless"))
            if not (has_native_coop_coep or has_coi_sw):
                ok = False
                error = "Missing COOP/COEP headers and coi-serviceworker bootstrap"

        route_results.append(
            RouteCheckResult(
                route=route,
                url=url,
                ok=ok,
                status=status,
                bytes=len(body),
                coop=coop,
                coep=coep,
                has_coi_serviceworker=has_coi_sw,
                assets_found=len(page_assets),
                elapsed_ms=elapsed_ms,
                error=error,
            )
        )

    asset_results: list[AssetCheckResult] = (
        [check_asset(asset_url, timeout=timeout, retries=retries, opener=opener) for asset_url in sorted(discovered_assets)]
        if check_assets
        else []
    )

    failures: list[str] = [f"route {r.route} ({r.url}): {r.error}" for r in route_results if not r.ok]
    failures.extend(f"asset {a.url}: {a.error}" for a in asset_results if not a.ok)

    return {
        "base_url": normalized_base,
        "ok": len(failures) == 0,
        "routes": [asdict(r) for r in route_results],
        "assets": [asdict(a) for a in asset_results],
        "failures": failures,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_live_site.py",
        description="Synthetic monitor for deployed pyodide-llm GitHub Pages routes and _astro/ assets.",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Deployed site base URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Per-request HTTP timeout in seconds (default: 15.0)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="Number of retries on transient 5xx/network errors (default: 1)",
    )
    parser.add_argument(
        "--check-assets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify referenced local _astro/ script and stylesheet assets return HTTP 200 (default: true)",
    )
    parser.add_argument(
        "--require-coop-coep",
        action="store_true",
        help="Fail if a route has neither COOP/COEP headers nor coi-serviceworker bootstrap",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print deterministic JSON report to stdout",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        report = check_live_site(
            args.base_url,
            timeout=args.timeout,
            retries=args.retries,
            check_assets=args.check_assets,
            require_coop_coep=args.require_coop_coep,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.as_json:
        sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    else:
        status_word = "OK" if report["ok"] else "FAIL"
        sys.stdout.write(
            f"check_live_site: {status_word} "
            f"(routes={len(report['routes'])}, assets={len(report['assets'])}, failures={len(report['failures'])})\n"
        )
        for failure in report["failures"]:
            sys.stderr.write(f"  - {failure}\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
