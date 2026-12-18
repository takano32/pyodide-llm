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

import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
WGSL_DIR = ROOT / "src" / "runtime" / "shaders" / "wgsl"

USAGE = "Usage: python3 scripts/validate_wgsl.py [--strict-naga] [--json] [--help]"

VALID_WGSL_EXTENSIONS = frozenset(
    {
        "f16",
        "subgroups",
        "clip_distances",
        "dual_source_blending",
        "primitive_index",
    }
)

VALID_WGSL_LANGUAGE_EXTENSIONS = frozenset(
    {
        "readonly_and_readwrite_storage_textures",
        "packed_4x8_integer_dot_product",
        "unrestricted_pointer_parameters",
        "pointer_composite_access",
        "subgroup_id",
    }
)

SUBGROUP_BUILTIN_ATTR_RE = re.compile(
    r"@builtin\s*\(\s*(?:subgroup_size|subgroup_invocation_id|subgroup_id|num_subgroups)\s*\)"
)

SUBGROUP_FN_CALL_RE = re.compile(
    r"\b(?:subgroup(?:Add|All|And|Any|Ballot|Broadcast|BroadcastFirst|Elect|ExclusiveAdd|ExclusiveMul|"
    r"InclusiveAdd|InclusiveMul|Max|Min|Mul|Or|Shuffle|ShuffleDown|ShuffleUp|ShuffleXor|Xor)|"
    r"quadBroadcast|quadSwapDiagonal|quadSwapX|quadSwapY)\s*\("
)

FIRST_DECL_RE = re.compile(r"\b(?:fn|struct|var|const|alias|override)\b")

_NODE_COLLECTOR_JS = r"""
import * as shaders from "./src/runtime/shaders.ts";

const items = [];
const seenNames = new Set();
const add = (name, code) => {
  if (seenNames.has(name)) return;
  seenNames.add(name);
  items.push({ name, code, kind: "shader" });
};

const catalogueRows = [...shaders.ENGINE_SHADERS, ...shaders.TERNARY_SHADERS, ...shaders.BLOCK_SHADERS];
for (const row of catalogueRows) {
  const label = "given" in row && row.given
    ? `${row.name}(${Object.entries(row.given).map(([k, v]) => `${k}=${String(v)}`).join(", ")})`
    : row.name;
  add(`catalogue:${label}`, row.text());
}

const limits = {
  maxComputeWorkgroupStorageSize: 1e9,
  maxComputeInvocationsPerWorkgroup: 1e9,
  maxComputeWorkgroupSizeX: 1e9,
};
const featureSets = [
  { label: "f16+sg+dp4a", half: true, shuffles: true, subgroups: true, packed: true },
  { label: "plain", half: false, shuffles: false, subgroups: false, packed: false },
];
for (const own of [null, "ternary", "blocks"]) {
  for (const feat of featureSets) {
    const forms = shaders.devicePromptForms(feat, limits, own);
    for (const form of forms) {
      add(`prompt:${own ?? "default"}:${feat.label}:${form.name}`, form.code);
      if (form.blocks) {
        for (const [packing, code] of Object.entries(form.blocks)) {
          add(`prompt:${own ?? "default"}:${feat.label}:${form.name}:${packing}`, code);
        }
      }
    }
  }
}

for (const [exportName, value] of Object.entries(shaders)) {
  if (typeof value === "string" && value.includes("@compute")) {
    add(`export:${exportName}`, value);
  }
}

for (const half of [false, true]) {
  add(`maker:regTile(half=${half})`, shaders.regTile(half));
  add(`maker:nanShader(half=${half})`, shaders.nanShader(half));
  for (const shape of ["square", "affine"]) {
    add(`maker:fmaCeiling(half=${half}, shape=${shape})`, shaders.fmaCeiling(half, shape));
  }
}
for (const subgroups of [false, true]) {
  add(`maker:mulMatVec(subgroups=${subgroups})`, shaders.mulMatVec({ subgroups }));
  for (const weights of ["int8", "ternary", ...shaders.BLOCK_PACKINGS]) {
    add(`maker:dp4a(subgroups=${subgroups}, weights=${weights})`, shaders.dp4a({ subgroups, weights }));
  }
}
add("maker:matvecMlx4(group=64)", shaders.matvecMlx4(64));

process.stdout.write(JSON.stringify(items));
"""


def strip_comments(source: str) -> str:
    """Strip WGSL line comments and nested block comments while preserving line breaks."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
                continue
            if ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def check_balanced_delimiters(clean: str) -> list[str]:
    """Check balanced {}, (), and [] delimiters."""
    errors: list[str] = []
    stack: list[tuple[str, int]] = []
    pairs = {"}": "{", ")": "(", "]": "["}
    line = 1
    for ch in clean:
        if ch == "\n":
            line += 1
            continue
        if ch in "{([":
            stack.append((ch, line))
        elif ch in "})]":
            if not stack:
                errors.append(f"unmatched closing '{ch}' at line {line}")
            else:
                top_ch, top_line = stack.pop()
                if top_ch != pairs[ch]:
                    errors.append(f"mismatched '{top_ch}' (line {top_line}) closed by '{ch}' (line {line})")
    for unclosed_ch, unclosed_line in stack:
        errors.append(f"unclosed '{unclosed_ch}' opened at line {unclosed_line}")
    return errors


def check_template_leaks(clean: str) -> list[str]:
    """Detect accidental JS template interpolation leaks in generated WGSL."""
    errors: list[str] = []
    if re.search(r"\bundefined\b", clean):
        errors.append("contains leaked 'undefined' token")
    if re.search(r"\bNaN\b", clean):
        errors.append("contains leaked 'NaN' token")
    if re.search(r"\[object\s+Object\]", clean):
        errors.append("contains leaked '[object Object]' string")
    if "${" in clean:
        errors.append("contains unexpanded '${...}' template placeholder")
    return errors


def check_subgroups_extension(clean: str, kind: str = "shader") -> list[str]:
    """Validate WGSL `enable` directives (including `enable subgroups;`) and ensure subgroup
    builtins/functions are only used when `enable subgroups;` is validly declared at top-of-file.
    """
    errors: list[str] = []
    has_subgroups_enable = False
    first_decl_m = FIRST_DECL_RE.search(clean)
    first_decl_idx = first_decl_m.start() if first_decl_m else -1

    lines = clean.split("\n")
    offset = 0
    for idx, line in enumerate(lines):
        line_no = idx + 1
        trimmed = line.strip()
        if re.match(r"^enable\b", trimmed):
            if first_decl_idx != -1 and offset > first_decl_idx:
                errors.append(f"enable directive at line {line_no} must appear before module declarations")
            m = re.match(r"^enable\s+([^;]+);$", trimmed)
            if not m:
                errors.append(f"malformed enable directive at line {line_no}: '{trimmed}'")
            else:
                for part in m.group(1).split(","):
                    ext = part.strip()
                    if not ext:
                        errors.append(f"empty extension name in enable directive at line {line_no}: '{trimmed}'")
                        continue
                    if ext not in VALID_WGSL_EXTENSIONS:
                        errors.append(f"unknown or invalid WGSL enable extension '{ext}' at line {line_no}")
                        continue
                    if ext == "subgroups":
                        has_subgroups_enable = True
        offset += len(line) + 1

    if kind == "shader":
        uses_subgroup_builtin = bool(SUBGROUP_BUILTIN_ATTR_RE.search(clean))
        uses_subgroup_fn = bool(SUBGROUP_FN_CALL_RE.search(clean))
        if (uses_subgroup_builtin or uses_subgroup_fn) and not has_subgroups_enable:
            errors.append("uses subgroup builtins or functions without declaring 'enable subgroups;'")

    return errors


def check_requires_directives(clean: str) -> list[str]:
    """Validate WGSL `requires` language-extension directives (T1047)."""
    errors: list[str] = []
    first_decl_m = FIRST_DECL_RE.search(clean)
    first_decl_idx = first_decl_m.start() if first_decl_m else -1
    lines = clean.split("\n")
    offset = 0
    for idx, line in enumerate(lines):
        line_no = idx + 1
        trimmed = line.strip()
        if re.match(r"^requires\b", trimmed):
            if first_decl_idx != -1 and offset > first_decl_idx:
                errors.append(f"requires directive at line {line_no} must appear before module declarations")
            m = re.match(r"^requires\s+([^;]+);$", trimmed)
            if not m:
                errors.append(f"malformed requires directive at line {line_no}: '{trimmed}'")
            else:
                for part in m.group(1).split(","):
                    ext = part.strip()
                    if not ext:
                        errors.append(f"empty extension name in requires directive at line {line_no}: '{trimmed}'")
                        continue
                    if ext not in VALID_WGSL_LANGUAGE_EXTENSIONS:
                        errors.append(f"unknown or invalid WGSL language extension '{ext}' at line {line_no}")
        offset += len(line) + 1
    return errors


def check_storage_pointer_params(clean: str) -> list[str]:
    """Reject `ptr<storage, ...>` function parameters unless `unrestricted_pointer_parameters` is required."""
    if re.search(r"^\s*requires\b[^;]*\bunrestricted_pointer_parameters\b[^;]*;", clean, re.MULTILINE):
        return []
    errors: list[str] = []
    for m in re.finditer(r"\bfn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)", clean):
        fn_name = m.group(1)
        params = m.group(2)
        if re.search(r"\bptr\s*<\s*storage\b", params):
            errors.append(
                f"function '{fn_name}' passes ptr<storage, ...> parameter without "
                "'requires unrestricted_pointer_parameters;'"
            )
    return errors


def strip_valid_subgroups_enable(source: str) -> str | None:
    """Remove only a valid `subgroups` / `subgroup_id` entry from top-level directives while preserving line numbers."""
    changed = False
    out_lines: list[str] = []
    for line in source.split("\n"):
        enable_match = re.match(r"^(\s*)enable\s+([^;]+);(\s*(?://.*)?)$", line)
        if enable_match:
            indent, ext_list, trailing = enable_match.groups()
            exts = [part.strip() for part in ext_list.split(",")]
            if any(ext not in VALID_WGSL_EXTENSIONS for ext in exts) or "subgroups" not in exts:
                out_lines.append(line)
                continue
            changed = True
            remaining = [ext for ext in exts if ext != "subgroups"]
            if not remaining:
                out_lines.append(f"{indent}// enable subgroups;{trailing}")
            else:
                out_lines.append(f"{indent}enable {', '.join(remaining)};{trailing}")
            continue

        req_match = re.match(r"^(\s*)requires\s+([^;]+);(\s*(?://.*)?)$", line)
        if req_match:
            indent, ext_list, trailing = req_match.groups()
            exts = [part.strip() for part in ext_list.split(",")]
            if "subgroup_id" not in exts:
                out_lines.append(line)
                continue
            changed = True
            remaining = [ext for ext in exts if ext != "subgroup_id"]
            if not remaining:
                out_lines.append(f"{indent}// requires subgroup_id;{trailing}")
            else:
                out_lines.append(f"{indent}requires {', '.join(remaining)};{trailing}")
            continue

        out_lines.append(line)

    return "\n".join(out_lines) if changed else None


def check_bindings(clean: str) -> list[str]:
    """Validate @group(N) / @binding(M) syntax and uniqueness."""
    group_matches = list(re.finditer(r"@group\s*\(([^)]*)\)", clean))
    binding_matches = list(re.finditer(r"@binding\s*\(([^)]*)\)", clean))
    errors: list[str] = [
        f"invalid @group argument: '{m.group(1).strip()}'"
        for m in group_matches
        if not re.match(r"^\s*\d+u?\s*$", m.group(1))
    ]
    errors.extend(
        f"invalid @binding argument: '{m.group(1).strip()}'"
        for m in binding_matches
        if not re.match(r"^\s*\d+u?\s*$", m.group(1))
    )
    if len(group_matches) != len(binding_matches):
        errors.append(f"mismatched @group ({len(group_matches)}) and @binding ({len(binding_matches)}) counts")

    seen: set[str] = set()
    paired_re = re.compile(
        r"@group\s*\(\s*(\d+)u?\s*\)\s*@binding\s*\(\s*(\d+)u?\s*\)|"
        r"@binding\s*\(\s*(\d+)u?\s*\)\s*@group\s*\(\s*(\d+)u?\s*\)"
    )
    for m in paired_re.finditer(clean):
        group = m.group(1) if m.group(1) is not None else m.group(4)
        binding = m.group(2) if m.group(2) is not None else m.group(3)
        key = f"{group}:{binding}"
        if key in seen:
            errors.append(f"duplicate @group({group}) @binding({binding}) declaration")
        seen.add(key)
    return errors


def check_entry_points(clean: str) -> list[str]:
    """Validate @compute, @workgroup_size(...), and compute entry point functions."""
    errors: list[str] = []
    compute_count = len(re.findall(r"@compute\b", clean))
    if compute_count == 0:
        errors.append("missing @compute entry point")
        return errors

    wg_sizes = list(re.finditer(r"@workgroup_size\s*\(([^)]*)\)", clean))
    if len(wg_sizes) < compute_count:
        errors.append(
            f"found {compute_count} @compute attribute(s) but only {len(wg_sizes)} @workgroup_size(...) attribute(s)"
        )
    for m in wg_sizes:
        dims = [part.strip() for part in m.group(1).split(",") if part.strip()]
        if len(dims) < 1 or len(dims) > 3:
            errors.append(f"@workgroup_size must have 1 to 3 dimensions, got '{m.group(1).strip()}'")
        errors.extend(
            f"invalid @workgroup_size dimension expression: '{dim}'"
            for dim in dims
            if not re.match(r"^[A-Za-z0-9_+\-*/\s]+$", dim)
        )

    entry_regex = re.compile(r"@compute[\s\S]{0,160}?\bfn\s+([A-Za-z_]\w*)\s*\(")
    entry_names: set[str] = set()
    matched_entries = 0
    for m in entry_regex.finditer(clean):
        matched_entries += 1
        fn_name = m.group(1)
        if fn_name in entry_names:
            errors.append(f"duplicate compute entry point name '{fn_name}'")
        entry_names.add(fn_name)
    if matched_entries != compute_count:
        errors.append(
            f"found {compute_count} @compute attribute(s) but only {matched_entries} valid entry point fn declaration(s)"
        )
    return errors


def _split_wgsl_fields(body: str) -> list[str]:
    fields: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in body:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            joined = "".join(cur).strip()
            if joined:
                fields.append(joined)
            cur = []
        else:
            cur.append(ch)
    joined = "".join(cur).strip()
    if joined:
        fields.append(joined)
    return fields


def _wgsl_uniform_type_layout(
    raw_type: str,
    structs: dict[str, str],
    visiting: set[str] | None = None,
) -> dict[str, Any]:
    if visiting is None:
        visiting = set()
    ty = re.sub(r"\s+", "", raw_type)
    if re.match(r"^(?:u32|i32|f32)$", ty):
        return {"align": 4, "size": 4}
    if re.match(r"^(?:vec2<[uif]32>|vec2[uif])$", ty):
        return {"align": 8, "size": 8}
    if re.match(r"^(?:vec3<[uif]32>|vec3[uif])$", ty):
        return {"align": 16, "size": 12}
    if re.match(r"^(?:vec4<[uif]32>|vec4[uif])$", ty):
        return {"align": 16, "size": 16}
    if re.match(r"^(?:mat4x4<f32>|mat4x4f)$", ty):
        return {"align": 16, "size": 64}
    if re.match(r"^(?:f16|vec[234]<f16>|vec[234]h)$", ty):
        return {"error": f"f16 type '{ty}' is disallowed in portable uniform structs"}

    arr_match = re.match(r"^array<(.+),(\d+)u?>$", ty)
    if arr_match:
        elem = _wgsl_uniform_type_layout(arr_match.group(1), structs, visiting)
        if "error" in elem:
            return elem
        count = int(arr_match.group(2))
        if count < 1:
            return {"error": f"invalid uniform array length in '{ty}'"}
        stride = math.ceil(elem["size"] / elem["align"]) * elem["align"]
        if stride % 16 != 0:
            return {"error": f"uniform array '{ty}' element stride ({stride}B) must be a multiple of 16B (std140)"}
        return {"align": max(16, elem["align"]), "size": stride * count}

    if re.match(r"^array<.+>$", ty):
        return {"error": f"runtime-sized array '{ty}' is not allowed in uniform address space"}

    if ty in structs:
        if ty in visiting:
            return {"error": f"recursive uniform struct '{ty}'"}
        visiting.add(ty)
        fields = _split_wgsl_fields(structs[ty])
        if not fields:
            visiting.discard(ty)
            return {"error": f"empty uniform struct '{ty}'"}
        offset = 0
        max_align = 4
        for field in fields:
            cleaned = re.sub(r"@[A-Za-z_]\w*(?:\([^)]*\))?\s*", "", field).strip()
            colon = cleaned.find(":")
            if colon < 0:
                continue
            field_name = cleaned[:colon].strip()
            field_type = cleaned[colon + 1 :].strip()
            layout = _wgsl_uniform_type_layout(field_type, structs, visiting)
            if "error" in layout:
                visiting.discard(ty)
                return {"error": f"struct {ty}.{field_name}: {layout['error']}"}
            compact_field_type = re.sub(r"\s+", "", field_type)
            field_align = max(16, layout["align"]) if compact_field_type in structs else layout["align"]
            offset = math.ceil(offset / field_align) * field_align
            offset += layout["size"]
            if field_align > max_align:
                max_align = field_align
        visiting.discard(ty)
        size = math.ceil(offset / max_align) * max_align
        return {"align": max_align, "size": size}

    return {"error": f"unknown uniform type '{ty}'"}


def check_uniform_std140_alignment(clean: str, kind: str = "shader") -> list[str]:
    """Validate 16-byte std140 alignment for all `var<uniform>` types and uniform parameter structs (T1876)."""
    errors: list[str] = []
    structs: dict[str, str] = {}
    for m in re.finditer(r"\bstruct\s+([A-Za-z_]\w*)\s*\{([^}]*)\}", clean):
        structs[m.group(1)] = m.group(2).strip()

    checked: set[str] = set()
    for m in re.finditer(r"var\s*<\s*uniform\s*>\s*[A-Za-z_]\w*\s*:\s*([A-Za-z_]\w*(?:<[^>]+>)?)\s*;", clean):
        ty = re.sub(r"\s+", "", m.group(1))
        if ty in checked:
            continue
        checked.add(ty)
        layout = _wgsl_uniform_type_layout(ty, structs)
        if "error" in layout:
            errors.append(f"uniform type '{ty}': {layout['error']}")
        elif layout["size"] % 16 != 0:
            errors.append(f"uniform type '{ty}' size ({layout['size']}B) is not a multiple of 16 bytes (std140)")

    if kind == "module":
        for name in structs:
            if name in checked:
                continue
            if name in ("Step", "Norm", "Size") or name.endswith("Params"):
                checked.add(name)
                layout = _wgsl_uniform_type_layout(name, structs)
                if "error" in layout:
                    errors.append(f"uniform struct '{name}': {layout['error']}")
                elif layout["size"] % 16 != 0:
                    errors.append(
                        f"uniform struct '{name}' size ({layout['size']}B) is not a multiple of 16 bytes (std140)"
                    )
    return errors


def check_storage_aliasing(clean: str) -> list[str]:
    """Validate storage buffer access modes and disallow writes to read-only storage buffers (T1877)."""
    errors: list[str] = []
    storage_decl_re = re.compile(
        r"@group\s*\(\s*(\d+)u?\s*\)\s*@binding\s*\(\s*(\d+)u?\s*\)\s*"
        r"var\s*<\s*storage(?:\s*,\s*([A-Za-z_]\w*))?\s*>\s*([A-Za-z_]\w*)\s*:"
    )
    read_only_vars: set[str] = set()
    seen_names: dict[str, str] = {}
    slot_access: dict[str, str] = {}

    for m in storage_decl_re.finditer(clean):
        group, binding, raw_access, name = m.groups()
        access = (raw_access or "read").strip()
        slot_key = f"{group}:{binding}"

        if access not in ("read", "read_write"):
            errors.append(
                f"storage binding @group({group}) @binding({binding}) '{name}' has invalid access mode '{access}'"
            )
        prev_slot = slot_access.get(slot_key)
        if prev_slot and prev_slot != access:
            errors.append(f"storage binding @group({group}) @binding({binding}) aliases {prev_slot} and {access}")
        slot_access[slot_key] = access

        prev_name = seen_names.get(name)
        if prev_name:
            errors.append(f"duplicate storage binding name '{name}' ({prev_name} and {access})")
        seen_names[name] = access
        if access == "read":
            read_only_vars.add(name)

    for name in read_only_vars:
        esc = re.escape(name)
        write_re = re.compile(rf"\b{esc}\s*(?:\[[^\]]*\]|\.[A-Za-z_]\w*)+\s*(?:[+\-*/%&|^]?=)(?!=)")
        if write_re.search(clean):
            errors.append(f"read-only storage buffer '{name}' is written to")
        atomic_re = re.compile(
            rf"\batomic(?:Store|Add|Sub|Max|Min|And|Or|Xor|Exchange|CompareExchangeWeak)\s*\(\s*&\s*{esc}\b"
        )
        if atomic_re.search(clean):
            errors.append(f"read-only storage buffer '{name}' is mutated via atomic operation")
    return errors


def detect_bind_group_storage_aliasing(code: str, bound_buffers: Sequence[Any]) -> list[str]:
    """Detect if any underlying buffer is bound both as read and read_write (or twice as read_write) (T1877)."""
    clean = strip_comments(code)
    errors: list[str] = []
    storage_decl_re = re.compile(
        r"@group\s*\(\s*0u?\s*\)\s*@binding\s*\(\s*(\d+)u?\s*\)\s*"
        r"var\s*<\s*storage(?:\s*,\s*([A-Za-z_]\w*))?\s*>\s*([A-Za-z_]\w*)\s*:"
    )
    read_map: dict[Any, list[int]] = {}
    rw_map: dict[Any, list[int]] = {}

    for m in storage_decl_re.finditer(clean):
        binding = int(m.group(1))
        access = (m.group(2) or "read").strip()
        if binding >= len(bound_buffers):
            continue
        entry = bound_buffers[binding]
        if entry is None:
            continue
        if isinstance(entry, dict) and "buffer" in entry:
            underlying = entry["buffer"]
        else:
            underlying = entry
        key = underlying if isinstance(underlying, (str, int, float, bool)) else id(underlying)
        target = rw_map if access == "read_write" else read_map
        target.setdefault(key, []).append(binding)

    for key, rw_bindings in rw_map.items():
        if len(rw_bindings) > 1:
            joined = ", ".join(str(b) for b in rw_bindings)
            errors.append(f"buffer bound to multiple read_write storage bindings: [{joined}]")
        read_bindings = read_map.get(key)
        if read_bindings:
            r_joined = ", ".join(str(b) for b in read_bindings)
            rw_joined = ", ".join(str(b) for b in rw_bindings)
            errors.append(
                f"buffer aliased between read bindings [{r_joined}] and read_write bindings [{rw_joined}]"
            )
    return errors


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


def validate_static(item: dict[str, str]) -> list[dict[str, str]]:
    """Validate a single shader or WGSL primitive module structurally."""
    name = item["name"]
    code = item.get("code", "")
    kind = item.get("kind", "shader")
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


def collect_all_shaders() -> list[dict[str, str]]:
    """Enumerate all shaders produced by src/runtime/shaders/ and all .wgsl modules."""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _NODE_COLLECTOR_JS],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"failed to collect shaders via Node from src/runtime/shaders.ts: {detail}")

    raw_items: list[dict[str, str]] = json.loads(proc.stdout)
    items: list[dict[str, str]] = []
    seen_names: set[str] = set()
    for item in raw_items:
        name = item["name"]
        if name in seen_names:
            continue
        seen_names.add(name)
        items.append({"name": name, "code": item["code"], "kind": item["kind"]})

    if WGSL_DIR.is_dir():
        for wgsl_file in sorted(WGSL_DIR.glob("*.wgsl"), key=lambda p: p.name):
            mod_name = f"wgsl/{wgsl_file.name}"
            if mod_name in seen_names:
                continue
            seen_names.add(mod_name)
            items.append(
                {
                    "name": mod_name,
                    "code": wgsl_file.read_text(encoding="utf-8"),
                    "kind": "module",
                }
            )

    return items


def detect_naga() -> dict[str, str] | None:
    """Detect naga CLI binary if installed."""
    bin_path = os.environ.get("NAGA_BIN") or "naga"
    try:
        probe = subprocess.run([bin_path, "--version"], capture_output=True, text=True, check=False)
    except OSError:
        return None
    if probe.returncode != 0:
        return None
    return {"bin": bin_path, "version": f"{probe.stdout}{probe.stderr}".strip()}


def validate_with_naga(bin_path: str, items: Sequence[dict[str, str]]) -> dict[str, Any]:
    """Validate all items with naga CLI when available (0 skipped)."""
    errors: list[dict[str, str]] = []
    validated = 0
    skipped = 0
    subgroups_revalidated = 0

    with tempfile.TemporaryDirectory(prefix="validate-wgsl-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, item in enumerate(items):
            tmp_file = tmp_root / f"shader_{idx}.wgsl"
            tmp_file.write_text(item["code"], encoding="utf-8")
            try:
                res = subprocess.run([bin_path, str(tmp_file)], capture_output=True, text=True, timeout=30, check=False)
            except subprocess.TimeoutExpired:
                errors.append({"name": item["name"], "message": "naga: timed out after 30s"})
                continue
            if res.returncode == 0:
                validated += 1
                continue
            detail = f"{res.stderr}{res.stdout}".strip() or f"naga exited with status {res.returncode}"
            if (
                "the `subgroups` enable-extension is not yet supported" in detail
                or "unknown language extension `subgroup_id`" in detail
            ):
                body_for_naga = strip_valid_subgroups_enable(item["code"])
                if body_for_naga is not None:
                    tmp_file.write_text(body_for_naga, encoding="utf-8")
                    try:
                        res_body = subprocess.run(
                            [bin_path, str(tmp_file)],
                            capture_output=True,
                            text=True,
                            timeout=30,
                            check=False,
                        )
                    except subprocess.TimeoutExpired:
                        errors.append({"name": item["name"], "message": "naga (subgroups body): timed out after 30s"})
                        continue
                    if res_body.returncode == 0:
                        validated += 1
                        subgroups_revalidated += 1
                        continue
                    body_detail = (
                        f"{res_body.stderr}{res_body.stdout}".strip() or f"naga exited with status {res_body.returncode}"
                    )
                    errors.append({"name": item["name"], "message": f"naga (subgroups body): {body_detail}"})
                    continue
            errors.append({"name": item["name"], "message": f"naga: {detail}"})

    return {
        "errors": errors,
        "validated": validated,
        "skipped": skipped,
        "subgroupsRevalidated": subgroups_revalidated,
    }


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
        f16_shaders = sum(
            1 for item in items if re.search(r"\benable\s+f16\s*;", strip_comments(item["code"]))
        )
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
