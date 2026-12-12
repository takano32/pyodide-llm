"""tests/unit/test_security_tools_sandbox.py (T2803):
Security regression tests for Python sandbox dangerous module blocking and escape attempts.
"""
from __future__ import annotations

import pytest
from engine.tools import execute_python_sandbox, validate_python_ast

DANGEROUS_MODULES = [
    "os",
    "subprocess",
    "socket",
    "ctypes",
    "importlib",
    "sys",
    "builtins",
    "shutil",
    "pathlib",
    "urllib",
    "http",
    "pickle",
    "marshal",
    "gc",
    "inspect",
    "signal",
    "threading",
]


@pytest.mark.parametrize("mod", DANGEROUS_MODULES)
def test_blocks_dangerous_module_import_and_from_import(mod: str) -> None:
    res_imp = execute_python_sandbox(f"import {mod}")
    assert not res_imp.ok
    assert "Disallowed module import" in res_imp.error

    res_from = execute_python_sandbox(f"from {mod} import *")
    assert not res_from.ok
    assert "Disallowed module import" in res_from.error


ESCAPE_PAYLOADS = [
    # Direct dunder / MRO / subclasses traversal
    "().__class__.__base__.__subclasses__()",
    "object.__subclasses__()",
    # Dynamic import / eval / exec / open / getattr
    "__import__('os').system('id')",
    "eval('1+1')",
    "exec('import os')",
    "open('/etc/passwd').read()",
    "getattr(int, '__class__')",
    "globals()",
    "locals()",
    "vars()",
    # 3-arg type() metaclass escape
    "type('X', (object,), {})",
    # format_map and dynamic str.format() escape vectors
    "'{x.__class__}'.format_map({'x': 1})",
    'tpl = "{0." + "__class__}"; print(tpl.format(1))',
    'f = "{0." + "__class__.__mro__[1].__subclasses__}"; print(str.format(f, 1))',
    '"{0.__class__}".format(1)',
    # Relative import
    "from . import tools",
    # Resource exhaustion via literal exponent/shift
    "10 ** 1000000",
    "1 << 1000000",
]


@pytest.mark.parametrize("payload", ESCAPE_PAYLOADS)
def test_blocks_sandbox_escape_attempts(payload: str) -> None:
    violations = validate_python_ast(payload)
    assert violations, f"Expected AST violations for escape payload: {payload}"

    res = execute_python_sandbox(payload)
    assert not res.ok, f"Escape payload unexpectedly succeeded: {payload}"


def test_allows_safe_math_json_and_literal_format() -> None:
    code = """
import math, json
val = "{:.2f}".format(math.pi)
print(json.dumps({"pi": val}))
"""
    res = execute_python_sandbox(code)
    assert res.ok, res.error
    assert '{"pi": "3.14"}' in res.stdout
