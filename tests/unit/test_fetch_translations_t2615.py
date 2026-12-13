"""Unit tests for T2615: CLI argument validation, error handling, deterministic output,
and idempotency of scripts/fetch_translations.py (all network/zstd calls mocked)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import fetch_translations


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_validate_models_table_and_build_notice_are_deterministic() -> None:
    specs1 = fetch_translations.validate_models_table(fetch_translations.MODELS)
    specs2 = fetch_translations.validate_models_table(fetch_translations.MODELS)
    assert specs1 == specs2
    assert [s.pair_id for s in specs1] == ["en-ja-3.0", "ja-en-3.0", "ja-en-3.1"]
    assert fetch_translations.build_notice(fetch_translations.MODELS) == fetch_translations.NOTICE

    with pytest.raises(ValueError, match="models table must not be empty"):
        fetch_translations.build_notice({})


def test_parse_cli_args_validation() -> None:
    folder, pairs = fetch_translations.parse_cli_args(["out/translations"])
    assert folder == Path("out/translations")
    assert pairs is None

    folder2, pairs2 = fetch_translations.parse_cli_args(
        ["out/translations", "--pairs", "en-ja-3.0, ja-en-3.1, en-ja-3.0"]
    )
    assert folder2 == Path("out/translations")
    assert pairs2 == ["en-ja-3.0", "ja-en-3.1"]

    with pytest.raises(SystemExit, match="Empty --pairs value"):
        fetch_translations.parse_cli_args(["out/translations", "--pairs", " , "])

    for bad_argv in [
        [],
        ["--pairs"],
        ["out", "--unknown", "en-ja-3.0"],
        ["out", "--pairs"],
        ["out", "--pairs", "en-ja-3.0", "extra"],
    ]:
        with pytest.raises(SystemExit, match="fetch_translations.py <folder>"):
            fetch_translations.parse_cli_args(bad_argv)


def test_held_validates_length_and_sha256() -> None:
    payload = b"hello firefox translations"
    digest = _sha256(payload)
    assert fetch_translations.held(payload, len(payload), digest) is None
    assert "bytes, not" in (fetch_translations.held(payload, len(payload) + 1, digest) or "")
    assert "sha256" in (fetch_translations.held(payload, len(payload), "0" * 64) or "")


def test_fetched_downloads_unpacks_verifies_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unpacked = b"unpacked-model-payload"
    packed = b"fake-zstd-payload"
    download_calls = 0

    def fake_download(url: str, dest: Path, **_kwargs: object) -> Path:
        nonlocal download_calls
        download_calls += 1
        assert url == fetch_translations.CDN + "main-workspace/test.zst"
        dest.write_bytes(packed)
        return dest

    monkeypatch.setattr(fetch_translations, "download", fake_download)
    monkeypatch.setattr(fetch_translations, "_decompress_zstd", lambda raw: unpacked if raw == packed else b"")

    folder = tmp_path / "en-ja-3.0"
    out1 = fetch_translations.fetched(
        folder,
        "model.enja.bin",
        "main-workspace/test.zst",
        len(packed),
        _sha256(packed),
        len(unpacked),
        _sha256(unpacked),
    )
    assert out1 == folder / "model.enja.bin"
    assert out1.read_bytes() == unpacked
    assert not (folder / "model.enja.bin.zst").exists()
    assert download_calls == 1

    # Second call sees valid cached file and skips network download completely.
    out2 = fetch_translations.fetched(
        folder,
        "model.enja.bin",
        "main-workspace/test.zst",
        len(packed),
        _sha256(packed),
        len(unpacked),
        _sha256(unpacked),
    )
    assert out2 == out1
    assert download_calls == 1


def test_fetched_rejects_corrupt_cached_packed_and_unpacked_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "ja-en-3.1"
    folder.mkdir(parents=True)
    cached = folder / "vocab.jaen.spm"
    cached.write_bytes(b"corrupted-local-file")

    # Corrupt existing file is unlinked and fails cleanly with SystemExit.
    with pytest.raises(SystemExit, match="deleted: the next build fetches it again"):
        fetch_translations.fetched(
            folder,
            "vocab.jaen.spm",
            "main-workspace/vocab.zst",
            10,
            "0" * 64,
            5,
            _sha256(b"valid"),
        )
    assert not cached.exists()

    # Corrupt downloaded .zst payload is cleaned up in finally block and raises SystemExit.
    def bad_download(_url: str, dest: Path, **_kwargs: object) -> Path:
        dest.write_bytes(b"wrong-packed")
        return dest

    monkeypatch.setattr(fetch_translations, "download", bad_download)
    with pytest.raises(SystemExit, match="bytes, not|sha256"):
        fetch_translations.fetched(
            folder,
            "vocab.jaen.spm",
            "main-workspace/vocab.zst",
            12,
            "f" * 64,
            5,
            _sha256(b"valid"),
        )
    assert not (folder / "vocab.jaen.spm.zst").exists()


def test_main_unknown_and_empty_pairs_fail_and_valid_run_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="Empty --pairs value"):
        fetch_translations.main(tmp_path, [])

    with pytest.raises(SystemExit, match="Unknown translation pair\\(s\\): fr-en-1.0"):
        fetch_translations.main(tmp_path, ["fr-en-1.0"])

    calls: list[tuple[str, str]] = []

    def fake_fetched(folder: Path, name: str, *_facts: object) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / name
        target.write_bytes(b"stub")
        calls.append((folder.name, name))
        return target

    monkeypatch.setattr(fetch_translations, "fetched", fake_fetched)

    out_root = tmp_path / "models_out"
    fetch_translations.main(out_root, ["ja-en-3.1", "ja-en-3.1"])
    assert len(calls) == len(fetch_translations.MODELS["ja-en-3.1"])
    assert all(model == "ja-en-3.1" for model, _ in calls)

    license_path = out_root / "LICENSE.txt"
    assert license_path.is_file()
    first_license = license_path.read_text(encoding="utf-8")
    first_mtime_ns = license_path.stat().st_mtime_ns
    assert "ja-en 3.1" in first_license
    assert "Mozilla Public License" in first_license

    # Repeated run keeps LICENSE.txt byte-identical without rewriting.
    fetch_translations.main(out_root, ["ja-en-3.1"])
    assert license_path.read_text(encoding="utf-8") == first_license
    assert license_path.stat().st_mtime_ns == first_mtime_ns
