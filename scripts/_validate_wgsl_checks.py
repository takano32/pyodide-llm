"""Structural and lexical WGSL validation checks for scripts/validate_wgsl.py."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, cast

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
        underlying: Any
        if isinstance(entry, dict) and "buffer" in entry:
            underlying = cast(dict[str, Any], entry)["buffer"]
        else:
            underlying = cast(Any, entry)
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
