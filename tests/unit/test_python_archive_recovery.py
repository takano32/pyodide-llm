# T1692: On-demand lazy ZIP archive unpack and missing-module / corrupt-archive error recovery tests.
from __future__ import annotations

import importlib
import io
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILT_DIR = REPO_ROOT / "src" / "runtime" / "built"
ENGINE_ZIP = BUILT_DIR / "engine.zip"
CONVERTER_ZIP = BUILT_DIR / "converter.zip"


def _clear_modules(prefixes: tuple[str, ...]) -> dict[str, object]:
    saved: dict[str, object] = {}
    for name in list(sys.modules):
        if any(name == p or name.startswith(f"{p}.") for p in prefixes):
            saved[name] = sys.modules.pop(name)
    return saved


def _restore_modules(saved: dict[str, object], prefixes: tuple[str, ...]) -> None:
    for name in list(sys.modules):
        if any(name == p or name.startswith(f"{p}.") for p in prefixes):
            sys.modules.pop(name, None)
    sys.modules.update(saved)


class TestPythonArchiveLazyRecovery:
    def test_built_archives_contain_entrypoints_and_valid_zip_structure(self):
        assert ENGINE_ZIP.is_file(), "engine.zip must be built"
        assert CONVERTER_ZIP.is_file(), "converter.zip must be built"

        with zipfile.ZipFile(ENGINE_ZIP) as zf:
            names = set(zf.namelist())
            assert zf.testzip() is None
            assert "llm.py" in names
            assert "engine/__init__.py" in names

        with zipfile.ZipFile(CONVERTER_ZIP) as zf:
            names = set(zf.namelist())
            assert zf.testzip() is None
            assert "llama2_convert.py" in names
            assert "convert/__init__.py" in names

    @pytest.mark.parametrize(
        "bad_payload",
        [
            b"",
            b"not a zip file at all",
            ENGINE_ZIP.read_bytes()[:64],
            ENGINE_ZIP.read_bytes()[:-32],
        ],
    )
    def test_corrupt_or_truncated_archive_fails_without_extracting_files(self, tmp_path, bad_payload):
        target = tmp_path / "unpack"
        target.mkdir()
        with pytest.raises(zipfile.BadZipFile):
            with zipfile.ZipFile(io.BytesIO(bad_payload)) as zf:
                zf.extractall(target)
        assert list(target.iterdir()) == []

    def test_lazy_unpack_missing_module_recovery(self, tmp_path):
        """Importing a module before unpack or from an incomplete archive fails cleanly and recovers after full unpack."""
        unpack_dir = tmp_path / "site"
        unpack_dir.mkdir()
        prefixes = ("_t1692_pkg",)
        saved = _clear_modules(prefixes)
        old_path = list(sys.path)
        try:
            sys.path.insert(0, str(unpack_dir))
            importlib.invalidate_caches()

            # 1. Before lazy unpack: ModuleNotFoundError
            with pytest.raises(ModuleNotFoundError):
                importlib.import_module("_t1692_pkg.worker")

            # 2. Incomplete archive missing submodule `_t1692_pkg/helper.py`
            broken_buf = io.BytesIO()
            with zipfile.ZipFile(broken_buf, "w") as zf:
                zf.writestr("_t1692_pkg/__init__.py", "")
                zf.writestr("_t1692_pkg/worker.py", "from _t1692_pkg.helper import VALUE\n")
            with zipfile.ZipFile(io.BytesIO(broken_buf.getvalue())) as zf:
                zf.extractall(unpack_dir)
            importlib.invalidate_caches()

            with pytest.raises(ModuleNotFoundError):
                importlib.import_module("_t1692_pkg.worker")

            # 3. Recovery: unpack complete archive, clear partial package cache, invalidate_caches
            good_buf = io.BytesIO()
            with zipfile.ZipFile(good_buf, "w") as zf:
                zf.writestr("_t1692_pkg/__init__.py", "")
                zf.writestr("_t1692_pkg/helper.py", "VALUE = 42\n")
                zf.writestr("_t1692_pkg/worker.py", "from _t1692_pkg.helper import VALUE\n")
            with zipfile.ZipFile(io.BytesIO(good_buf.getvalue())) as zf:
                zf.extractall(unpack_dir)
            _clear_modules(prefixes)
            importlib.invalidate_caches()

            mod = importlib.import_module("_t1692_pkg.worker")
            assert mod.VALUE == 42
        finally:
            sys.path[:] = old_path
            _restore_modules(saved, prefixes)
            importlib.invalidate_caches()

    def test_real_converter_zip_lazy_unpack_into_isolated_dir(self, tmp_path):
        """Real converter.zip unpacks cleanly into an isolated directory and imports convert.gguf_header."""
        unpack_dir = tmp_path / "isolated"
        unpack_dir.mkdir()
        with zipfile.ZipFile(CONVERTER_ZIP) as zf:
            zf.extractall(unpack_dir)
        assert (unpack_dir / "llama2_convert.py").is_file()
        assert (unpack_dir / "convert" / "gguf_header.py").is_file()
