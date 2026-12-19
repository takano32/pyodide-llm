#!/usr/bin/env python3
"""scripts/validate_wgsl.py (T791.3, T913, T2624, T3136.1.1): static WGSL shader validation
across all shaders produced by src/runtime/shaders/ and all primitive modules under
src/runtime/shaders/wgsl/.

Usage:
  python3 scripts/validate_wgsl.py [--strict-naga] [--json] [--help]

Runs strict built-in structural WGSL validation (including `enable subgroups;` directive and
subgroup builtin checks) on every generated shader and .wgsl module, and additionally invokes
the `naga` CLI validator whenever `naga` (or NAGA_BIN) is available with 0 skipped shaders.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _validate_wgsl_budgets import (
    check_adreno_compile_budget as check_adreno_compile_budget,
)
from _validate_wgsl_budgets import (
    check_apple_metal_limits as check_apple_metal_limits,
)
from _validate_wgsl_budgets import (
    check_d3d12_safety as check_d3d12_safety,
)
from _validate_wgsl_budgets import (
    find_unused_wgsl_symbols as find_unused_wgsl_symbols,
)
from _validate_wgsl_checks import (
    FIRST_DECL_RE as FIRST_DECL_RE,
)
from _validate_wgsl_checks import (
    SUBGROUP_BUILTIN_ATTR_RE as SUBGROUP_BUILTIN_ATTR_RE,
)
from _validate_wgsl_checks import (
    SUBGROUP_FN_CALL_RE as SUBGROUP_FN_CALL_RE,
)
from _validate_wgsl_checks import (
    VALID_WGSL_EXTENSIONS as VALID_WGSL_EXTENSIONS,
)
from _validate_wgsl_checks import (
    VALID_WGSL_LANGUAGE_EXTENSIONS as VALID_WGSL_LANGUAGE_EXTENSIONS,
)
from _validate_wgsl_checks import (
    check_balanced_delimiters as check_balanced_delimiters,
)
from _validate_wgsl_checks import (
    check_bindings as check_bindings,
)
from _validate_wgsl_checks import (
    check_entry_points as check_entry_points,
)
from _validate_wgsl_checks import (
    check_requires_directives as check_requires_directives,
)
from _validate_wgsl_checks import (
    check_storage_aliasing as check_storage_aliasing,
)
from _validate_wgsl_checks import (
    check_storage_pointer_params as check_storage_pointer_params,
)
from _validate_wgsl_checks import (
    check_subgroups_extension as check_subgroups_extension,
)
from _validate_wgsl_checks import (
    check_template_leaks as check_template_leaks,
)
from _validate_wgsl_checks import (
    check_uniform_std140_alignment as check_uniform_std140_alignment,
)
from _validate_wgsl_checks import (
    detect_bind_group_storage_aliasing as detect_bind_group_storage_aliasing,
)
from _validate_wgsl_checks import (
    strip_comments as strip_comments,
)
from _validate_wgsl_checks import (
    strip_valid_subgroups_enable as strip_valid_subgroups_enable,
)
from _validate_wgsl_runner import (
    ROOT as ROOT,
)
from _validate_wgsl_runner import (
    WGSL_DIR as WGSL_DIR,
)
from _validate_wgsl_runner import (
    collect_all_shaders as collect_all_shaders,
)
from _validate_wgsl_runner import (
    detect_naga as detect_naga,
)
from _validate_wgsl_runner import (
    validate_with_naga as validate_with_naga,
)

USAGE = "Usage: python3 scripts/validate_wgsl.py [--strict-naga] [--json] [--help]"


def validate_static(item: dict[str, Any]) -> list[dict[str, str]]:
    """Validate a single shader or WGSL primitive module structurally."""
    name = str(item["name"])
    code = item.get("code", "")
    kind = str(item.get("kind", "shader"))
    if not isinstance(code, str) or len(code.strip()) == 0:
        return [{"name": name, "message": "empty WGSL source"}]

    clean = strip_comments(code)
    errors: list[str] = []
    errors.extend(check_template_leaks(clean))
    errors.extend(check_balanced_delimiters(clean))
    errors.extend(check_subgroups_extension(clean, kind))
    errors.extend(check_requires_directives(clean))
    errors.extend(check_storage_pointer_params(clean))
    errors.extend(check_bindings(clean))
    errors.extend(check_uniform_std140_alignment(clean, kind))
    errors.extend(check_storage_aliasing(clean))

    if kind == "shader":
        errors.extend(check_entry_points(clean))
        errors.extend(check_apple_metal_limits(clean))
        errors.extend(check_adreno_compile_budget(clean))
        errors.extend(check_d3d12_safety(clean))
    else:
        stem = Path(name).stem
        module_header = re.search(r"^//\s*@module\s+([A-Za-z_]\w*)", code, re.MULTILINE)
        if not module_header:
            errors.append("missing '// @module <name>' header")
        elif module_header.group(1) != stem:
            errors.append(f"@module name '{module_header.group(1)}' does not match filename '{stem}.wgsl'")
        if not re.search(r"\b(?:fn|struct|const|alias|var)\b", clean):
            errors.append("module declares no WGSL items (fn/struct/const/alias/var)")

    return [{"name": name, "message": msg} for msg in errors]


@dataclass(frozen=True)
class CliOptions:
    strict_naga: bool = False
    help: bool = False
    json: bool = False
    bridge: bool = False


def parse_cli_args(argv: Sequence[str]) -> CliOptions:
    strict_naga = False
    help_flag = False
    json_flag = False
    bridge_flag = False
    for arg in argv:
        if arg == "--strict-naga":
            strict_naga = True
        elif arg in ("--help", "-h"):
            help_flag = True
        elif arg == "--json":
            json_flag = True
        elif arg == "--bridge":
            bridge_flag = True
        else:
            raise ValueError(f"unknown argument: {arg}")
    return CliOptions(strict_naga=strict_naga, help=help_flag, json=json_flag, bridge=bridge_flag)


def _run_bridge() -> int:
    """Internal JSON bridge over stdin/stdout so TS contract tests can invoke Python SSOT validators directly."""
    req = json.loads(sys.stdin.read())
    op = req.get("op")
    if op == "collectAllShaders":
        result: Any = collect_all_shaders()
    elif op == "validateStatic":
        result = validate_static(req["item"])
    elif op == "validateStaticBatch":
        result = [err for item in req["items"] for err in validate_static(item)]
    elif op == "stripComments":
        result = strip_comments(req["source"])
    elif op == "checkSubgroupsExtension":
        result = check_subgroups_extension(req["clean"], req.get("kind", "shader"))
    elif op == "stripValidSubgroupsEnable":
        result = strip_valid_subgroups_enable(req["source"])
    elif op == "checkUniformStd140Alignment":
        result = check_uniform_std140_alignment(req["clean"], req.get("kind", "shader"))
    elif op == "checkStorageAliasing":
        result = check_storage_aliasing(req["clean"])
    elif op == "detectBindGroupStorageAliasing":
        result = detect_bind_group_storage_aliasing(req["code"], req["boundBuffers"])
    elif op == "checkAppleMetalLimits":
        result = check_apple_metal_limits(req["clean"], int(req.get("maxInvocations", 256)))
    elif op == "checkAdrenoCompileBudget":
        result = check_adreno_compile_budget(
            req["code"],
            int(req.get("maxChars", 32768)),
            int(req.get("maxForLoops", 32)),
            int(req.get("maxFnArrayLen", 256)),
        )
    elif op == "checkD3d12Safety":
        result = check_d3d12_safety(req["code"], int(req.get("maxConstLoopBound", 128)))
    elif op == "findUnusedWgslSymbols":
        result = find_unused_wgsl_symbols(req["source"])
    elif op == "detectNaga":
        result = detect_naga()
    elif op == "validateWithNaga":
        result = validate_with_naga(req["bin"], req["items"])
    elif op == "auditAll":
        check_name = req["check"]
        items = collect_all_shaders()
        if check_name == "validateStatic":
            errs = [err for item in items for err in validate_static(item)]
        elif check_name == "checkAdrenoCompileBudget":
            errs = [
                {"name": item["name"], "message": msg}
                for item in items
                for msg in check_adreno_compile_budget(strip_comments(item["code"]))
            ]
        elif check_name == "checkAppleMetalLimits":
            max_inv = int(req.get("maxInvocations", 256))
            errs = [
                {"name": item["name"], "message": msg}
                for item in items
                if item["kind"] == "shader"
                for msg in check_apple_metal_limits(strip_comments(item["code"]), max_inv)
            ]
        elif check_name == "checkD3d12Safety":
            errs = [
                {"name": item["name"], "message": msg}
                for item in items
                for msg in check_d3d12_safety(strip_comments(item["code"]))
            ]
        elif check_name == "checkStorageAliasing":
            errs = [
                {"name": item["name"], "message": msg}
                for item in items
                for msg in check_storage_aliasing(strip_comments(item["code"]))
            ]
        elif check_name == "checkUniformStd140Alignment":
            errs = [
                {"name": item["name"], "message": msg}
                for item in items
                for msg in check_uniform_std140_alignment(strip_comments(item["code"]), item["kind"])
            ]
        else:
            raise ValueError(f"unknown auditAll check: {check_name}")
        f16_shaders = sum(1 for item in items if re.search(r"\benable\s+f16\s*;", strip_comments(item["code"])))
        f16_without_f32 = [
            item["name"]
            for item in items
            if re.search(r"\benable\s+f16\s*;", strip_comments(item["code"]))
            and not re.search(r"\bf32\b", strip_comments(item["code"]))
        ]
        result = {
            "total": len(items),
            "shaders": sum(1 for i in items if i["kind"] == "shader"),
            "modules": sum(1 for i in items if i["kind"] == "module"),
            "f16Shaders": f16_shaders,
            "f16WithoutF32": f16_without_f32,
            "errors": errs,
        }
    else:
        raise ValueError(f"unknown bridge op: {op}")

    sys.stdout.write(json.dumps(result))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    try:
        opts = parse_cli_args(raw_argv)
    except ValueError as exc:
        print(f"validate_wgsl: ERROR: {exc}\n{USAGE}", file=sys.stderr)
        return 2

    if opts.bridge:
        return _run_bridge()

    if opts.help:
        print(USAGE)
        return 0

    items = collect_all_shaders()
    shaders_count = sum(1 for item in items if item["kind"] == "shader")
    modules_count = sum(1 for item in items if item["kind"] == "module")

    all_errors: list[dict[str, str]] = []
    for item in items:
        all_errors.extend(validate_static(item))

    naga = detect_naga()
    naga_skipped = 0
    naga_subgroups_revalidated = 0
    if naga:
        if not opts.json:
            print(f"validate_wgsl: found {naga['bin']} ({naga['version']}); running naga on {len(items)} WGSL inputs")
        naga_result = validate_with_naga(naga["bin"], items)
        naga_skipped = naga_result["skipped"]
        naga_subgroups_revalidated = naga_result["subgroupsRevalidated"]
        all_errors.extend(naga_result["errors"])
        if naga_skipped != 0:
            all_errors.append(
                {
                    "name": "naga",
                    "message": f"strict skip check failed: expected 0 skipped shaders, got {naga_skipped}",
                }
            )
        if not opts.json and naga_subgroups_revalidated > 0:
            print(
                f"validate_wgsl: naga validated {naga_subgroups_revalidated} "
                "'enable subgroups;' shader body/bodies (0 skipped)"
            )
    elif opts.strict_naga:
        all_errors.append(
            {
                "name": "naga",
                "message": "--strict-naga set, but naga CLI was not found on PATH or NAGA_BIN",
            }
        )
    elif not opts.json:
        print("validate_wgsl: naga CLI not found on PATH; running built-in static structural WGSL validation")

    if opts.json:
        print(
            json.dumps(
                {
                    "ok": len(all_errors) == 0,
                    "shaders": shaders_count,
                    "modules": modules_count,
                    "skipped": naga_skipped,
                    "subgroupsRevalidated": naga_subgroups_revalidated,
                    "errors": all_errors,
                },
                separators=(",", ":"),
            )
        )
        return 1 if all_errors else 0

    if all_errors:
        for err in all_errors:
            print(f"validate_wgsl: FAIL [{err['name']}]: {err['message']}", file=sys.stderr)
        print(
            f"validate_wgsl: {len(all_errors)} error(s), {naga_skipped} skipped across "
            f"{shaders_count} shaders and {modules_count} .wgsl modules",
            file=sys.stderr,
        )
        return 1

    print(
        f"validate_wgsl: ok ({shaders_count} generated shaders + {modules_count} .wgsl modules, "
        f"0 errors, {naga_skipped} skipped)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
