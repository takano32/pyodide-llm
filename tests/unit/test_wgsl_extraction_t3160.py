"""T3160.3.1: Unit tests verifying static WGSL extraction, bundling, validation, and references."""

from __future__ import annotations

import re
from pathlib import Path

from scripts import build_wgsl, validate_wgsl

ROOT = Path(__file__).resolve().parents[2]
SHADERS_DIR = ROOT / "src" / "runtime" / "shaders"
WGSL_DIR = SHADERS_DIR / "wgsl"

EXTRACTED_WGSL_MODULES: dict[str, tuple[str, ...]] = {
    "extended-kernels-1.ts": (
        "depthwise_causal_conv1d",
        "wkv7_step",
        "bitnet_ternary_dequant_dot",
    ),
    "extended-kernels-2.ts": (
        "mla_compressed_kv_proj",
        "moe_sigmoid_group_topk",
        "bidirectional_attn_mask",
        "vit_patch_embed_proj",
    ),
    "moe.ts": (
        "moe_expert_down_accum",
        "moe_shared_expert_down_accum",
    ),
    "matvec.ts": (
        "ort_matvec",
        "matvec_ternary_helpers",
    ),
}

SUPERBLOCK_EXTRACTED_FNS: tuple[str, ...] = (
    "k_blk_scales",
    "q4_k_blk_values",
    "q2_k_blk_values",
    "q2_k_blk_scales",
    "q3_k_blk_values",
    "q3_scale",
    "q3_k_blk_scales",
    "q5_k_blk_values",
    "q6_k_blk_values",
    "q6_k_blk_scales",
    "blk_trit",
    "tq1_0_value",
    "tq1_0_blk_values",
    "tq1_0_blk_scales",
    "tq2_0_blk_values",
    "tq2_0_blk_scales",
    "q8_1_blk_values",
    "q8_1_blk_scales",
    "q8_k_blk_values",
    "q8_k_blk_scales",
)


def test_extracted_wgsl_files_exist_valid_and_shrink_on_minify() -> None:
    all_modules = [mod for mods in EXTRACTED_WGSL_MODULES.values() for mod in mods]
    assert len(all_modules) == 11

    for mod in all_modules:
        wgsl_path = WGSL_DIR / f"{mod}.wgsl"
        assert wgsl_path.is_file(), f"Missing extracted WGSL module: {wgsl_path}"
        raw = wgsl_path.read_text(encoding="utf-8")

        assert re.search(rf"^//\s*@module\s+{re.escape(mod)}\s*$", raw, re.MULTILINE), (
            f"{wgsl_path.name} missing matching '// @module {mod}' header"
        )
        assert not re.search(r"struct\s+\w+\s*\{[^}]*\}\s*;", raw), (
            f"{wgsl_path.name} has disallowed trailing semicolon after struct declaration"
        )

        minified = build_wgsl.minify_wgsl(raw)
        assert 0 < len(minified.encode("utf-8")) < len(raw.encode("utf-8")), (
            f"{wgsl_path.name} failed minification shrink check"
        )

        errors = validate_wgsl.validate_static(
            {"name": f"wgsl/{wgsl_path.name}", "code": raw, "kind": "module"}
        )
        assert errors == [], f"{wgsl_path.name} failed static WGSL validation: {errors}"


def test_superblocks_helpers_contains_extracted_decoders_and_is_valid() -> None:
    helpers_path = WGSL_DIR / "superblocks_helpers.wgsl"
    raw = helpers_path.read_text(encoding="utf-8")
    for fn_name in SUPERBLOCK_EXTRACTED_FNS:
        assert f"fn {fn_name}(" in raw, f"superblocks_helpers.wgsl missing extracted function {fn_name}"

    errors = validate_wgsl.validate_static(
        {"name": "wgsl/superblocks_helpers.wgsl", "code": raw, "kind": "module"}
    )
    assert errors == [], f"superblocks_helpers.wgsl failed static WGSL validation: {errors}"

    sb_ts = (SHADERS_DIR / "superblocks.ts").read_text(encoding="utf-8")
    assert "WGSL_MODULES.superblocks_helpers" in sb_ts
    for fn_name in ("q4_k_blk_values", "k_blk_scales", "q6_k_blk_values", "tq1_0_blk_values", "q8_k_blk_values"):
        assert f'"{fn_name}"' in sb_ts, f"superblocks.ts must reference extracted decoder {fn_name}"


def test_wgsl_bundle_is_fresh_and_includes_all_extracted_modules() -> None:
    check = build_wgsl.check_wgsl_bundle_freshness()
    assert check.ok, f"wgsl-bundle.ts drift or budget failure: {check.errors}"
    for mods in EXTRACTED_WGSL_MODULES.values():
        for mod in mods:
            assert mod in check.report.module_bytes, f"{mod} missing from wgsl-bundle.ts"


def test_ts_shader_files_reference_bundled_modules() -> None:
    for ts_name, mods in EXTRACTED_WGSL_MODULES.items():
        ts_text = (SHADERS_DIR / ts_name).read_text(encoding="utf-8")
        assert 'from "./wgsl-bundle.ts"' in ts_text, f"{ts_name} must import WGSL_MODULES from ./wgsl-bundle.ts"
        for mod in mods:
            assert f"WGSL_MODULES.{mod}" in ts_text, f"{ts_name} does not reference WGSL_MODULES.{mod}"
