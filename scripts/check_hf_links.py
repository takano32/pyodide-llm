#!/usr/bin/env python3
"""scripts/check_hf_links.py (T968.1): Python SSOT Hugging Face catalog link collector & checker."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import urllib.error
import urllib.request
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "catalog" / "models.json"
DEFAULT_HF_BASE = "https://huggingface.co"


@dataclass(frozen=True)
class HfTarget:
    model_id: str
    repo: str
    revision: str
    file: str

    @property
    def url(self) -> str:
        return f"{DEFAULT_HF_BASE}/{self.repo}/resolve/{self.revision}/{self.file}"


def collect_hf_targets(catalog_path: Path = CATALOG_PATH) -> list[HfTarget]:
    """Collect all Hugging Face file targets referenced in `catalog/models.json`."""
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    targets: list[HfTarget] = []
    for entry in catalog.get("models", []):
        hf = entry.get("hf")
        if not isinstance(hf, dict):
            continue
        repo = hf.get("repo")
        rev = hf.get("revision")
        if not isinstance(repo, str) or not isinstance(rev, str):
            continue
        for key in ("weights", "config", "tokenizer", "mmproj"):
            val = hf.get(key)
            if isinstance(val, str) and val:
                targets.append(HfTarget(entry["id"], repo, rev, val))
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, str) and item:
                        targets.append(HfTarget(entry["id"], repo, rev, item))
    return targets


def check_target(target: HfTarget, timeout: float = 10.0) -> dict[str, Any]:
    req = urllib.request.Request(target.url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return {"model_id": target.model_id, "url": target.url, "status": resp.status, "ok": 200 <= resp.status < 400}
    except urllib.error.HTTPError as err:
        return {"model_id": target.model_id, "url": target.url, "status": err.code, "ok": False, "gated": err.code in (401, 403)}
    except Exception as err:
        return {"model_id": target.model_id, "url": target.url, "status": 0, "ok": False, "error": str(err)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check Hugging Face catalog links")
    parser.add_argument("--dry-run", action="store_true", help="Collect targets without network calls")
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args(argv)

    targets = collect_hf_targets()
    if args.dry_run:
        print(f"check_hf_links: dry-run ok ({len(targets)} HF file targets collected)")
        return
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        results = list(pool.map(check_target, targets))
    failed = [r for r in results if not r["ok"]]
    print(f"check_hf_links: {len(results) - len(failed)}/{len(results)} ok, {len(failed)} failed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
