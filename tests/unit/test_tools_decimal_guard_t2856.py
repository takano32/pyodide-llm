"""Unit tests for built-in high-precision Decimal calculator DoS & zero-division guards (T2856)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.tool_calling import ToolCall, ToolRegistry
from engine.tools import (
    MAX_DECIMAL_DEPTH,
    MAX_DECIMAL_EXPONENT,
    register_decimal_calculator,
    safe_decimal_calculate,
)


def test_high_precision_decimal_arithmetic() -> None:
    res = safe_decimal_calculate("0.1 + 0.2")
    assert res == {"ok": True, "result": "0.3", "error": ""}

    res_div = safe_decimal_calculate("1 / 8")
    assert res_div == {"ok": True, "result": "0.125", "error": ""}

    res_dec = safe_decimal_calculate("Decimal('1.00000000000000000001') + Decimal('2.00000000000000000002')")
    assert res_dec["ok"] is True
    assert res_dec["result"] == "3.00000000000000000003"

    res_pow = safe_decimal_calculate("pow(2, 10)")
    assert res_pow == {"ok": True, "result": "1024", "error": ""}

    res_sqrt = safe_decimal_calculate("sqrt(2)")
    assert res_sqrt["ok"] is True
    assert res_sqrt["result"].startswith("1.414213562373095")


@pytest.mark.parametrize(
    "expr",
    [
        "1 / 0",
        "10 // 0",
        "10 % 0",
        "1 / (5 - 5)",
        "0 ** -1",
        "pow(0, -2)",
        "pow(2, 5, 0)",
    ],
)
def test_division_and_modulo_by_zero_return_structured_error(expr: str) -> None:
    res = safe_decimal_calculate(expr)
    assert res["ok"] is False
    assert res["result"] == ""
    assert "zero" in res["error"].lower()


@pytest.mark.parametrize(
    "expr",
    [
        "10**10**10",
        "2**20**20",
        "10**1000000",
        "10**-1000000",
        "pow(10, 1000000)",
        "pow(10, -1000000)",
        f"10**{MAX_DECIMAL_EXPONENT + 1}",
        f"10**-{MAX_DECIMAL_EXPONENT + 1}",
        "pow(2, 10**10)",
        "pow(2, 1000000, 7)",
    ],
)
def test_huge_exponentiation_dos_inputs_rejected_fast(expr: str) -> None:
    t0 = time.monotonic()
    res = safe_decimal_calculate(expr)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5, f"DoS guard took too long ({elapsed:.3f}s) for {expr!r}"
    assert res["ok"] is False
    assert res["result"] == ""
    assert "exceeds safe limit" in res["error"].lower()


def test_deep_nesting_and_invalid_inputs_return_structured_error() -> None:
    deep_expr = "1+" * (MAX_DECIMAL_DEPTH + 5) + "1"
    res_deep = safe_decimal_calculate(deep_expr)
    assert res_deep["ok"] is False
    assert "depth" in res_deep["error"].lower()

    for bad in ("", "   ", "1 + * 2", "__import__('os')", "unknown_var + 1", "sqrt(-1)", "(-2) ** 0.5"):
        res = safe_decimal_calculate(bad)
        assert res["ok"] is False
        assert res["result"] == ""
        assert res["error"]

    res_long = safe_decimal_calculate("1+" * 200 + "1")
    assert res_long["ok"] is False
    assert "length" in res_long["error"].lower()


def test_register_decimal_calculator_in_tool_registry() -> None:
    reg = register_decimal_calculator(ToolRegistry())
    ok_res = reg.execute(ToolCall("c1", "calculate_decimal", {"expression": "0.1 + 0.2"}))
    assert ok_res.ok
    assert ok_res.output == {"ok": True, "result": "0.3", "error": ""}

    dos_res = reg.execute(ToolCall("c2", "calculate_decimal", {"expression": "10**10**10"}))
    assert dos_res.ok
    assert dos_res.output["ok"] is False
    assert "exceeds safe limit" in dos_res.output["error"].lower()

    z_res = reg.execute(ToolCall("c3", "calculate_decimal", {"expression": "1 / 0"}))
    assert z_res.ok
    assert z_res.output["ok"] is False
    assert "zero" in z_res.output["error"].lower()
