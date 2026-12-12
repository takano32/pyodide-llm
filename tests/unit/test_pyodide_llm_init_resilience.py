"""tests/unit/test_pyodide_llm_init_resilience.py (T1687): Public surface, typing & resilience tests for pyodide_llm.__init__."""

from __future__ import annotations

import re

import pytest

import pyodide_llm
import pyodide_llm.api as api


def test_version_and_all_exports_integrity() -> None:
    assert isinstance(pyodide_llm.__version__, str)
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?", pyodide_llm.__version__)

    exported = pyodide_llm.__all__
    assert isinstance(exported, list)
    assert len(exported) == len(set(exported))
    assert exported == sorted(exported)

    for name in exported:
        assert not (name.startswith("_") and not (name.startswith("__") and name.endswith("__")))
        assert hasattr(pyodide_llm, name)
        if name != "__version__":
            assert getattr(pyodide_llm, name) is getattr(api, name)


def test_dir_and_getattr_error_guards() -> None:
    assert dir(pyodide_llm) == sorted(pyodide_llm.__all__)

    with pytest.raises(AttributeError, match="has no attribute 'does_not_exist'"):
        _ = pyodide_llm.does_not_exist

    for bad_name in (None, 123, b"load"):
        with pytest.raises(TypeError, match="str"):
            pyodide_llm.__getattr__(bad_name)  # type: ignore[arg-type]


def test_reexported_sampling_and_schema_boundary_guards() -> None:
    # Sampling accepts valid defaults and exposes deterministic fields
    s = pyodide_llm.Sampling()
    assert s.temperature >= 0.0

    # JsonSchemaGrammar rejects malformed non-dict schema via SchemaError or ValueError/TypeError
    with pytest.raises((pyodide_llm.SchemaError, TypeError, ValueError)):
        pyodide_llm.JsonSchemaGrammar("not-a-schema")  # type: ignore[arg-type]

    # load rejects empty/nonexistent checkpoint path cleanly
    with pytest.raises((FileNotFoundError, OSError, ValueError)):
        pyodide_llm.load("/nonexistent/path/to/missing-model-checkpoint.bin")
