#!/usr/bin/env python3
"""scripts/check_hf_links.py (T968.1, T1414, T1142, T2609): Python SSOT Hugging Face catalog link checker.

Lightweight HEAD reachability, gated-repo, and repo-redirect/rename detector for all
Hugging Face entries in `catalog/models.json`.

Usage:
  python3 scripts/check_hf_links.py [--catalog PATH] [--concurrency 12] [--timeout 15000] [--limit N] [--json] [--summary] [--json-out PATH] [--dry-run]
"""

from __future__ import annotations

import argparse
import email.utils
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "catalog" / "models.json"
DEFAULT_HF_BASE = "https://huggingface.co"
HF_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co"})
DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
DEFAULT_RATE_LIMIT_RETRIES = 4
DEFAULT_RATE_LIMIT_BACKOFF_S = 15.0
DEFAULT_MAX_RATE_LIMIT_WAIT_S = 180.0

_RATELIMIT_RESET_RE = re.compile(r"(?:^|[;,\s])(?:t|reset)\s*=\s*(\d+(?:\.\d+)?)")

ProbeResult = (
    tuple[int, str | None]
    | tuple[int, str | None, str | None]
    | tuple[int, str | None, str | None, float | None]
)


@dataclass
class HfTarget:
    url: str
    repo: str
    revision: str
    file: str
    kinds: list[str]
    modelIds: list[str]


@dataclass
class CheckOutcome:
    target: HfTarget
    ok: bool
    status: int
    category: str  # "ok" | "redirect" | "gated" | "missing" | "error"
    detail: str
    redirected_repo: str | None = None


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: Any, msg: Any, headers: Any, newurl: Any) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirectHandler)


class _RateLimitCoordinator:
    """Thread-safe shared cooldown so all workers pause together on HTTP 429."""

    def __init__(self, clock_fn: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.Lock()
        self._clock = clock_fn
        self._cooldown_until = 0.0

    def notify_rate_limited(self, wait_s: float) -> float:
        wait = max(0.0, float(wait_s))
        now = self._clock()
        with self._lock:
            target = now + wait
            if target > self._cooldown_until:
                self._cooldown_until = target
            return max(0.0, self._cooldown_until - now)

    def wait_if_needed(self, sleep_fn: Callable[[float], None] = time.sleep) -> float:
        with self._lock:
            remaining = self._cooldown_until - self._clock()
        if remaining > 0.0:
            sleep_fn(remaining)
            return remaining
        return 0.0


def parse_retry_after(headers: Any, *, now_epoch: float | None = None) -> float | None:
    """Parse wait seconds from HTTP `Retry-After` or IETF `RateLimit` headers."""
    if headers is None:
        return None
    retry_after = headers.get("retry-after")
    if isinstance(retry_after, str) and retry_after.strip():
        raw = retry_after.strip()
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            try:
                dt = email.utils.parsedate_to_datetime(raw)
                ref = time.time() if now_epoch is None else now_epoch
                delta = dt.timestamp() - ref
                if delta > 0:
                    return delta
            except (TypeError, ValueError, OverflowError):
                pass
    ratelimit = headers.get("ratelimit")
    if isinstance(ratelimit, str) and ratelimit.strip():
        match = _RATELIMIT_RESET_RE.search(ratelimit)
        if match:
            try:
                val = float(match.group(1))
                if val > 0:
                    return val
            except ValueError:
                pass
    return None


def resolve_url(repo: str, revision: str, file: str) -> str:
    encoded_file = "/".join(urllib.parse.quote(part, safe="") for part in file.split("/"))
    encoded_rev = urllib.parse.quote(revision, safe="")
    return f"{DEFAULT_HF_BASE}/{repo}/resolve/{encoded_rev}/{encoded_file}"


def detect_repo_redirect(expected_repo: str, location: str | None) -> str | None:
    """Return the new `owner/repo` if an HTTP redirect Location points to a renamed/moved HF repo.

    Normal CDN / LFS / Xet / S3 blob redirects and same-repo resolve-cache redirects return None.
    """
    if not location or not expected_repo:
        return None
    parsed = urllib.parse.urlparse(location.strip())
    if parsed.netloc and parsed.netloc.lower() not in HF_HOSTS:
        return None

    parts = [p for p in parsed.path.split("/") if p]
    candidate: str | None = None
    # Pattern 1: /api/resolve-cache/models/<owner>/<repo>/...
    if len(parts) >= 5 and parts[0] == "api" and parts[1] == "resolve-cache" and parts[2] == "models":
        candidate = f"{parts[3]}/{parts[4]}"
    # Pattern 2: /models/<owner>/<repo>/resolve/...
    elif len(parts) >= 4 and parts[0] == "models" and parts[3] == "resolve":
        candidate = f"{parts[1]}/{parts[2]}"
    # Pattern 3: /<owner>/<repo>/resolve/...
    elif len(parts) >= 3 and parts[2] == "resolve":
        candidate = f"{parts[0]}/{parts[1]}"

    if candidate is None:
        return None
    if candidate.lower() == expected_repo.lower():
        return None
    return candidate


def collect_hf_targets(models: list[dict[str, Any]] | None = None, catalog_path: Path = CATALOG_PATH) -> list[HfTarget]:
    """Collect and deduplicate all Hugging Face file targets referenced in `catalog/models.json`."""
    entries: list[dict[str, Any]]
    if models is None:
        if not catalog_path.exists():
            raise FileNotFoundError(f"Catalog file does not exist: {catalog_path}")
        if catalog_path.is_dir():
            raise IsADirectoryError(f"Catalog path is a directory: {catalog_path}")
        raw_catalog: Any = json.loads(catalog_path.read_text(encoding="utf-8"))
        if not isinstance(raw_catalog, dict):
            raise ValueError(f"Catalog JSON root must be an object: {catalog_path}")
        catalog = cast(dict[str, Any], raw_catalog)
        raw_models = catalog.get("models")
        if raw_models is not None and not isinstance(raw_models, list):
            raise ValueError(f"Catalog 'models' field must be a list: {catalog_path}")
        entries = [cast(dict[str, Any], m) for m in cast(list[Any], raw_models) if isinstance(m, dict)] if isinstance(raw_models, list) else []
    else:
        entries = list(models)

    by_url: dict[str, HfTarget] = {}

    def add(repo: Any, revision: Any, file: Any, kind: str, model_id: str) -> None:
        if not isinstance(repo, str) or not repo or not isinstance(revision, str) or not revision:
            return
        if not isinstance(file, str) or not file:
            return
        url = resolve_url(repo, revision, file)
        existing = by_url.get(url)
        if existing is not None:
            if kind not in existing.kinds:
                existing.kinds.append(kind)
            if model_id not in existing.modelIds:
                existing.modelIds.append(model_id)
            return
        by_url[url] = HfTarget(url=url, repo=repo, revision=revision, file=file, kinds=[kind], modelIds=[model_id])

    for raw_entry in cast(list[Any], entries):
        if not isinstance(raw_entry, dict):
            continue
        entry = cast(dict[str, Any], raw_entry)
        raw_hf = entry.get("hf")
        if not isinstance(raw_hf, dict):
            continue
        hf = cast(dict[str, Any], raw_hf)
        model_id = str(entry.get("id", ""))
        weights = hf.get("weights")
        if isinstance(weights, list):
            for w in cast(list[Any], weights):
                add(hf.get("repo"), hf.get("revision"), w, "weights", model_id)
        elif isinstance(weights, str):
            add(hf.get("repo"), hf.get("revision"), weights, "weights", model_id)
        if isinstance(hf.get("config"), str):
            add(hf.get("repo"), hf.get("revision"), hf.get("config"), "config", model_id)
        if isinstance(hf.get("tokenizer"), str):
            add(hf.get("repo"), hf.get("revision"), hf.get("tokenizer"), "tokenizer", model_id)
        raw_vocab = hf.get("vocabulary")
        if isinstance(raw_vocab, dict):
            vocab = cast(dict[str, Any], raw_vocab)
            if vocab.get("repo") and vocab.get("revision"):
                add(vocab.get("repo"), vocab.get("revision"), vocab.get("tokenizer") or "tokenizer.json", "vocabulary", model_id)
        raw_mmproj = hf.get("mmproj")
        if isinstance(raw_mmproj, dict):
            mmproj = cast(dict[str, Any], raw_mmproj)
            if mmproj.get("repo") and mmproj.get("revision") and mmproj.get("file"):
                add(mmproj.get("repo"), mmproj.get("revision"), mmproj.get("file"), "mmproj", model_id)
        elif isinstance(raw_mmproj, str):
            add(hf.get("repo"), hf.get("revision"), raw_mmproj, "mmproj", model_id)

    return list(by_url.values())


def classify_status(
    status: int,
    error_header: str | None = None,
    location: str | None = None,
    expected_repo: str | None = None,
) -> tuple[bool, str, str, str | None]:
    if status == 200:
        return True, "ok", "HTTP 200", None
    if status in (301, 302, 307, 308):
        redirected = detect_repo_redirect(expected_repo or "", location)
        if redirected is not None:
            return (
                True,
                "redirect",
                f"HTTP {status} (repo redirected: {expected_repo} -> {redirected})",
                redirected,
            )
        return True, "ok", f"HTTP {status}", None
    if status in (401, 403):
        detail = f"HTTP {status} ({error_header})" if error_header else f"HTTP {status} (gated or unauthorized)"
        return False, "gated", detail, None
    if status in (404, 410):
        detail = f"HTTP {status} ({error_header})" if error_header else f"HTTP {status} (not found)"
        return False, "missing", detail, None
    detail = f"HTTP {status} ({error_header})" if error_header else f"HTTP {status}"
    return False, "error", detail, None


def _build_request_headers() -> dict[str, str]:
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _default_probe(url: str, timeout_s: float) -> tuple[int, str | None, str | None, float | None]:
    req = urllib.request.Request(url, method="HEAD", headers=_build_request_headers())
    try:
        with _OPENER.open(req, timeout=timeout_s) as resp:
            err_hdr = resp.headers.get("x-error-code") or resp.headers.get("x-error-message")
            loc_hdr = resp.headers.get("location")
            retry_after = parse_retry_after(resp.headers)
            return int(resp.status), err_hdr, loc_hdr, retry_after
    except urllib.error.HTTPError as err:
        err_hdr = err.headers.get("x-error-code") or err.headers.get("x-error-message") if err.headers else None
        loc_hdr = err.headers.get("location") if err.headers else None
        retry_after = parse_retry_after(err.headers)
        return int(err.code), err_hdr, loc_hdr, retry_after


def _unpack_probe(result: ProbeResult) -> tuple[int, str | None, str | None, float | None]:
    if len(result) == 2:
        status, err_hdr = result
        return int(status), err_hdr, None, None
    if len(result) == 3:
        status, err_hdr, loc_hdr = result
        return int(status), err_hdr, loc_hdr, None
    status, err_hdr, loc_hdr, retry_after = result
    return int(status), err_hdr, loc_hdr, retry_after


def probe_target(
    target: HfTarget,
    timeout_ms: int = 15000,
    retries: int = 1,
    probe_fn: Callable[[str, float], ProbeResult] = _default_probe,
    *,
    rate_limit_retries: int = DEFAULT_RATE_LIMIT_RETRIES,
    rate_limit_backoff_s: float = DEFAULT_RATE_LIMIT_BACKOFF_S,
    max_rate_limit_wait_s: float = DEFAULT_MAX_RATE_LIMIT_WAIT_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    rate_limiter: _RateLimitCoordinator | None = None,
) -> CheckOutcome:
    timeout_s = max(0.1, timeout_ms / 1000.0)
    last: CheckOutcome | None = None
    transient_attempts = 0
    rl_attempts = 0
    max_transient = max(0, retries)
    max_rl = max(0, rate_limit_retries)

    while True:
        if rate_limiter is not None:
            rate_limiter.wait_if_needed(sleep_fn)
        try:
            status, err_hdr, loc_hdr, retry_after = _unpack_probe(probe_fn(target.url, timeout_s))
            ok, category, detail, redirected = classify_status(status, err_hdr, loc_hdr, target.repo)
            last = CheckOutcome(
                target=target,
                ok=ok,
                status=status,
                category=category,
                detail=detail,
                redirected_repo=redirected,
            )
            if category == "missing" and (
                target.file == "model.safetensors" or target.file.endswith("/model.safetensors")
            ):
                index_file = f"{target.file}.index.json"
                index_url = resolve_url(target.repo, target.revision, index_file)
                fb_status, fb_err, fb_loc, _ = _unpack_probe(probe_fn(index_url, timeout_s))
                fb_ok, fb_cat, fb_detail, fb_redir = classify_status(fb_status, fb_err, fb_loc, target.repo)
                if fb_ok:
                    return CheckOutcome(
                        target=target,
                        ok=True,
                        status=fb_status,
                        category=fb_cat,
                        detail=f"{fb_detail} (sharded via {index_file})",
                        redirected_repo=fb_redir,
                    )
            if ok or category in ("gated", "missing"):
                return last
            if status == 429:
                if rl_attempts >= max_rl:
                    return last
                if retry_after is not None and retry_after > 0:
                    wait_s = min(max(retry_after, 1.0), max_rate_limit_wait_s)
                else:
                    wait_s = min(rate_limit_backoff_s * (2**rl_attempts), max_rate_limit_wait_s)
                rl_attempts += 1
                if rate_limiter is not None:
                    rate_limiter.notify_rate_limited(wait_s)
                else:
                    sleep_fn(wait_s)
                continue
        except Exception as exc:
            last = CheckOutcome(target=target, ok=False, status=0, category="error", detail=str(exc))

        if transient_attempts >= max_transient:
            break
        transient_attempts += 1

    assert last is not None
    return last


def check_hf_targets(
    targets: list[HfTarget],
    *,
    concurrency: int = 12,
    timeout_ms: int = 15000,
    retries: int = 1,
    rate_limit_retries: int = DEFAULT_RATE_LIMIT_RETRIES,
    rate_limit_backoff_s: float = DEFAULT_RATE_LIMIT_BACKOFF_S,
    max_rate_limit_wait_s: float = DEFAULT_MAX_RATE_LIMIT_WAIT_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    probe_fn: Callable[[str, float], ProbeResult] = _default_probe,
) -> list[CheckOutcome]:
    workers = max(1, min(concurrency, len(targets) or 1))
    coordinator = _RateLimitCoordinator()

    def _probe_one(target: HfTarget) -> CheckOutcome:
        return probe_target(
            target,
            timeout_ms=timeout_ms,
            retries=retries,
            probe_fn=probe_fn,
            rate_limit_retries=rate_limit_retries,
            rate_limit_backoff_s=rate_limit_backoff_s,
            max_rate_limit_wait_s=max_rate_limit_wait_s,
            sleep_fn=sleep_fn,
            rate_limiter=coordinator,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_probe_one, targets))


def format_markdown_summary(outcomes: list[CheckOutcome]) -> str:
    ok_count = sum(1 for o in outcomes if o.ok)
    problems = [o for o in outcomes if not o.ok]
    warnings = [o for o in outcomes if o.ok and o.category == "redirect"]
    gated_count = sum(1 for o in problems if o.category == "gated")
    lines = [
        "## Hugging Face Catalog Link Check",
        "",
        f"- Checked: **{len(outcomes)}** unique URLs",
        f"- Reachable: **{ok_count}**",
        f"- Warnings (repo redirects/renames): **{len(warnings)}**",
        f"- Problems: **{len(problems)}** (gated: **{gated_count}**)",
    ]
    if problems:
        lines.extend(["", "### Problems", "", "| Category | Status | Repo | File | Models | Detail |", "|---|---:|---|---|---|---|"])
        for p in problems[:50]:
            models = ", ".join(p.target.modelIds[:5])
            lines.append(f"| {p.category} | {p.status} | `{p.target.repo}` | `{p.target.file}` | {models} | {p.detail} |")
    if warnings:
        lines.extend(
            [
                "",
                "### Warnings (Redirected / Renamed Repositories)",
                "",
                "| Status | Repo | Redirected To | File | Models |",
                "|---:|---|---|---|---|",
            ]
        )
        for w in warnings[:50]:
            models = ", ".join(w.target.modelIds[:5])
            lines.append(
                f"| {w.status} | `{w.target.repo}` | `{w.redirected_repo or ''}` | `{w.target.file}` | {models} |"
            )
    return "\n".join(lines) + "\n"


def build_report(outcomes: list[CheckOutcome]) -> dict[str, Any]:
    problems = [asdict(o) for o in outcomes if not o.ok]
    warnings = [asdict(o) for o in outcomes if o.ok and o.category == "redirect"]
    gated = sum(1 for o in outcomes if o.category == "gated")
    return {
        "checked": len(outcomes),
        "ok": len(outcomes) - len(problems),
        "failed": len(problems),
        "warned": len(warnings),
        "gated": gated,
        "problems": problems,
        "warnings": warnings,
    }


def main(
    argv: list[str] | None = None,
    *,
    probe_fn: Callable[[str, float], ProbeResult] = _default_probe,
) -> None:
    parser = argparse.ArgumentParser(description="Check Hugging Face catalog links")
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH, help="Path to catalog models.json")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=15000, help="Request timeout in milliseconds")
    parser.add_argument("--limit", type=int, default=0, help="Check only the first N targets (0 = all)")
    parser.add_argument(
        "--rate-limit-retries",
        type=int,
        default=DEFAULT_RATE_LIMIT_RETRIES,
        help="Max retries on HTTP 429 rate-limit responses",
    )
    parser.add_argument(
        "--rate-limit-backoff",
        type=float,
        default=DEFAULT_RATE_LIMIT_BACKOFF_S,
        help="Base exponential backoff in seconds for HTTP 429 responses when Retry-After is absent",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    parser.add_argument("--summary", action="store_true", help="Write Markdown summary to GITHUB_STEP_SUMMARY if set")
    parser.add_argument("--json-out", type=Path, default=None, help="Write JSON report to file path")
    parser.add_argument("--dry-run", action="store_true", help="Collect targets without network calls")
    args = parser.parse_args(argv)

    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")
    if args.limit < 0:
        parser.error("--limit must be >= 0")
    if args.rate_limit_retries < 0:
        parser.error("--rate-limit-retries must be >= 0")
    if args.rate_limit_backoff < 0:
        parser.error("--rate-limit-backoff must be >= 0")

    try:
        targets = collect_hf_targets(catalog_path=args.catalog)
        if args.limit > 0:
            targets = targets[: args.limit]

        if args.dry_run:
            if args.json:
                print(
                    json.dumps(
                        {"checked": 0, "targets": len(targets), "sample": [asdict(t) for t in targets[:3]]},
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                )
            else:
                print(f"check_hf_links: dry-run ok ({len(targets)} unique HF file targets collected)")
            return

        outcomes = check_hf_targets(
            targets,
            concurrency=args.concurrency,
            timeout_ms=args.timeout,
            rate_limit_retries=args.rate_limit_retries,
            rate_limit_backoff_s=args.rate_limit_backoff,
            probe_fn=probe_fn,
        )
        report = build_report(outcomes)

        if args.json_out is not None:
            if args.json_out.exists() and args.json_out.is_dir():
                raise IsADirectoryError(f"Output path is a directory: {args.json_out}")
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        if args.summary:
            summary_md = format_markdown_summary(outcomes)
            summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
            if summary_file:
                with Path(summary_file).open("a", encoding="utf-8") as fh:
                    fh.write(summary_md)

        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
        else:
            print(
                f"check_hf_links: {report['ok']}/{report['checked']} ok, "
                f"{report['warned']} redirected, {report['failed']} failed (gated: {report['gated']})"
            )
    except (
        FileNotFoundError,
        IsADirectoryError,
        NotADirectoryError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        ValueError,
        OSError,
    ) as exc:
        print(f"check_hf_links: error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None

    if report["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
