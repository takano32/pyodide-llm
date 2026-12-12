"""tests/unit/test_update_catalog_entry_t1157.py (T1157): Unit tests for Python SSOT
`scripts/update_catalog_entry.py` revision pinning, byte-size calculation, and error handling.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import update_catalog_entry


class _FakeResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))
        self.status = status

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_fetch_hub_model_info_validates_sha_and_http_status() -> None:
    sha = "a" * 40
    info = update_catalog_entry.fetch_hub_model_info(
        "org/model",
        "main",
        opener=lambda _req: _FakeResponse({"sha": sha, "siblings": [{"rfilename": "model.gguf", "lfs": {"size": 1234}}]}),
    )
    assert info["sha"] == sha
    assert info["siblings"][0]["rfilename"] == "model.gguf"

    with pytest.raises(ValueError, match="invalid commit sha"):
        update_catalog_entry.fetch_hub_model_info(
            "org/model",
            "main",
            opener=lambda _req: _FakeResponse({"sha": "not-a-sha", "siblings": []}),
        )

    with pytest.raises(RuntimeError, match="HTTP 404"):
        update_catalog_entry.fetch_hub_model_info(
            "org/model",
            "main",
            opener=lambda _req: _FakeResponse({}, status=404),
        )


def test_update_catalog_entry_dry_run_and_write(tmp_path: Path) -> None:
    catalog_path = tmp_path / "models.json"
    initial = {
        "models": [
            {
                "id": "hf-demo",
                "name": "Demo",
                "download": 100,
                "hf": {
                    "repo": "org/demo",
                    "revision": "0" * 40,
                    "weights": ["part1.safetensors", "part2.safetensors"],
                    "config": "config.json",
                    "tokenizer": "tokenizer.json",
                },
            }
        ]
    }
    catalog_path.write_text(json.dumps(initial, indent=2), encoding="utf-8")
    new_sha = "b" * 40

    def fake_fetch(_repo: str, _rev: str) -> dict[str, Any]:
        return {
            "sha": new_sha,
            "siblings": [
                {"rfilename": "part1.safetensors", "lfs": {"size": 1000}},
                {"rfilename": "part2.safetensors", "lfs": {"size": 2000}},
                {"rfilename": "config.json", "size": 50},
                {"rfilename": "tokenizer.json", "size": 250},
            ],
        }

    res_dry, _ = update_catalog_entry.update_catalog_entry(
        "hf-demo", catalog_path=catalog_path, dry_run=True, fetcher=fake_fetch
    )
    assert res_dry["dryRun"] is True
    assert res_dry["nextRevision"] == new_sha
    assert res_dry["nextDownload"] == 3300
    # File unchanged on dry-run
    assert json.loads(catalog_path.read_text())["models"][0]["hf"]["revision"] == "0" * 40

    res_write, _ = update_catalog_entry.update_catalog_entry(
        "hf-demo", catalog_path=catalog_path, dry_run=False, fetcher=fake_fetch
    )
    assert res_write["dryRun"] is False
    saved = json.loads(catalog_path.read_text())["models"][0]
    assert saved["hf"]["revision"] == new_sha
    assert saved["download"] == 3300


def test_update_catalog_entry_missing_id_raises(tmp_path: Path) -> None:
    catalog_path = tmp_path / "models.json"
    catalog_path.write_text(json.dumps({"models": []}), encoding="utf-8")
    with pytest.raises(KeyError, match="not found"):
        update_catalog_entry.update_catalog_entry("missing-id", catalog_path=catalog_path, dry_run=True)
