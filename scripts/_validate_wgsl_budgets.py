"""Hardware/driver budget guards and unused-symbol analysis for scripts/validate_wgsl.py."""

from __future__ import annotations

import ast
import math
import re

from _validate_wgsl_checks import strip_comments


def _safe_eval_int_arith(expr: str) -> int | None:
    """Safely evaluate a pure integer/float arithmetic expression without eval(), truncating toward zero."""
    if not re.match(r"^[\d+\-*/()\s]+$", expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError("unsupported unary op")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            raise ValueError("unsupported binary op")
        raise ValueError("unsupported AST node")

    try:
        val = _eval(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    if not math.isfinite(val):
        return None
    return math.trunc(val)


def check_apple_metal_limits(clean: str, max_invocations: int = 256) -> list[str]:
    """Audit Apple GPU (Metal / Safari) compatibility (T1878)."""
    errors: list[str] = []
    raw_consts: dict[str, str] = {}
    for m in re.finditer(r"\b(?:const|override)\s+([A-Za-z_]\w*)(?:\s*:\s*[A-Za-z0-9_<>]+)?\s*=\s*([^;]+);", clean):
        raw_consts[m.group(1)] = m.group(2).strip()

    resolved: dict[str, int] = {}

    def eval_expr(expr: str) -> int | None:
        cleaned = re.sub(r"\b(\d+)u\b", r"\1", expr).strip()
        replaced = re.sub(
            r"\b([A-Za-z_]\w*)\b",
            lambda match: str(resolved[match.group(1)]) if match.group(1) in resolved else match.group(1),
            cleaned,
        )
        return _safe_eval_int_arith(replaced)

    for _ in range(4):
        progress = False
        for k, expr in raw_consts.items():
            if k in resolved:
                continue
            val = eval_expr(expr)
            if val is not None:
                resolved[k] = val
                progress = True
        if not progress:
            break

    for m in re.finditer(r"@workgroup_size\s*\(([^)]*)\)", clean):
        raw_dims = [d.strip() for d in m.group(1).split(",") if d.strip()]
        vals = [eval_expr(d) for d in raw_dims]
        if any(v is None for v in vals) or not vals:
            errors.append(f"unresolved @workgroup_size({m.group(1).strip()}) expression for Metal/Safari limit audit")
            continue
        x = vals[0]
        y = vals[1] if len(vals) > 1 else 1
        z = vals[2] if len(vals) > 2 else 1
        assert x is not None and y is not None and z is not None
        if x < 1 or y < 1 or z < 1:
            errors.append(f"non-positive @workgroup_size({x}, {y}, {z})")
        if x > 256 or y > 256 or z > 64:
            errors.append(
                f"@workgroup_size({x}, {y}, {z}) exceeds Metal/WebGPU baseline per-axis limits (256, 256, 64)"
            )
        if x * y * z > max_invocations:
            errors.append(
                f"@workgroup_size({x}, {y}, {z}) total invocations ({x * y * z}) exceeds {max_invocations}"
            )

    for m in re.finditer(r"(?:<<|>>)\s*(?:vec\d+<[ui]32>\s*\(\s*)?(\d+)u?\b", clean):
        shift = int(m.group(1))
        if shift >= 32:
            errors.append(f"32-bit integer shift amount {shift} >= 32 is invalid on Metal/WGSL")

    if re.search(r"\b(?:i64|u64|f64)\b", clean):
        errors.append("uses unsupported 64-bit scalar type (i64/u64/f64)")
    return errors


def check_adreno_compile_budget(
    code: str,
    max_chars: int = 32768,
    max_for_loops: int = 32,
    max_fn_array_len: int = 256,
) -> list[str]:
    """T1880: Adreno (Qualcomm) shader compile-time spike & register-pressure budget guard."""
    errors: list[str] = []
    if len(code) > max_chars:
        errors.append(f"shader source length {len(code)} exceeds Adreno compile budget ({max_chars} chars)")
    for_count = len(re.findall(r"\bfor\s*\(", code))
    if for_count > max_for_loops:
        errors.append(f"shader contains {for_count} for-loops, exceeding Adreno compile budget ({max_for_loops})")
    for m in re.finditer(r"\bvar\s+(\w+)\s*:\s*array<[^,>]+,\s*(\d+)>", code):
        length = int(m.group(2))
        if length > max_fn_array_len:
            errors.append(f"function-scope array  length {length} exceeds Adreno register-spill budget ({max_fn_array_len})")
    return errors


def check_d3d12_safety(code: str, max_const_loop_bound: int = 128) -> list[str]:
    """T1881: Windows Direct3D 12 (FXC/DXC) loop unroll timeout & f16 safety guard."""
    errors: list[str] = []
    for m in re.finditer(r"\bfor\s*\([^;]*;[^;]*<=?\s*(\d+)u?\s*;", code):
        bound = int(m.group(1))
        if bound > max_const_loop_bound:
            errors.append(f"constant loop bound {bound} exceeds D3D12 FXC/DXC unroll budget ({max_const_loop_bound})")
    has_enable_f16 = bool(re.search(r"\benable\s+f16\s*;", code))
    if not has_enable_f16 and re.search(r"\b(?:f16|vec[234]<f16>|mat[234]x[234]<f16>)\b", code):
        errors.append("uses f16 type without enable f16 directive (rejected by DXC)")
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)h\b", code):
        val = float(m.group(1))
        if val > 65504:
            errors.append(f"f16 literal {m.group(0)} exceeds f16 max (65504)")
    return errors


def _has_external_identifier_reference(clean: str, name: str, decl_start: int, decl_end: int) -> bool:
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    for m in pattern.finditer(clean):
        idx = m.start()
        if idx == decl_start and idx + len(name) == decl_end:
            continue
        prev = idx - 1
        while prev >= 0 and clean[prev].isspace():
            prev -= 1
        if prev >= 0 and clean[prev] == ".":
            continue
        return True
    return False


def _mask_struct_bodies(clean: str) -> str:
    return re.sub(
        r"\bstruct\s+[A-Za-z_]\w*\s*\{[^}]*\}",
        lambda m: " " * len(m.group(0)),
        clean,
    )


def find_unused_wgsl_symbols(source: str) -> dict[str, list[str]]:
    """T1895: Static analyzer helper detecting unused WGSL helper functions and unused @group/@binding declarations."""
    clean = strip_comments(source)
    searchable = _mask_struct_bodies(clean)
    unused_functions: list[str] = []
    unused_bindings: list[str] = []
    seen_functions: set[str] = set()
    seen_bindings: set[str] = set()

    for m in re.finditer(r"\bfn\s+([A-Za-z_]\w*)\s*\(", clean):
        fn_index = m.start()
        name = m.group(1)
        boundary = max(clean.rfind(";", 0, fn_index), clean.rfind("}", 0, fn_index))
        boundary = 0 if boundary < 0 else boundary + 1
        header = clean[boundary:fn_index]
        if re.search(r"@(?:compute|vertex|fragment)\b", header):
            continue
        if name in seen_functions:
            continue
        seen_functions.add(name)
        name_offset = m.group(0).find(name)
        decl_start = fn_index + name_offset
        decl_end = decl_start + len(name)
        if not _has_external_identifier_reference(searchable, name, decl_start, decl_end):
            unused_functions.append(name)

    binding_re = re.compile(
        r"(?:@group\s*\([^)]*\)\s*@binding\s*\([^)]*\)|@binding\s*\([^)]*\)\s*@group\s*\([^)]*\))"
        r"\s*var(?:\s*<[^>]*>)?\s+([A-Za-z_]\w*)\b"
    )
    for m in binding_re.finditer(clean):
        match_index = m.start()
        name = m.group(1)
        if name in seen_bindings:
            continue
        seen_bindings.add(name)
        name_offset = m.group(0).rfind(name)
        decl_start = match_index + name_offset
        decl_end = decl_start + len(name)
        if not _has_external_identifier_reference(searchable, name, decl_start, decl_end):
            unused_bindings.append(name)

    return {"unusedFunctions": unused_functions, "unusedBindings": unused_bindings}
