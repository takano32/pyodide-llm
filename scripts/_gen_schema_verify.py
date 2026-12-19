"""Live Python and TypeScript source verification helpers for scripts/gen_schema.py."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent
JOBS_TS = ROOT / "src" / "runtime" / "jobs.ts"
BUILT_BLOCKS_TS = ROOT / "src" / "runtime" / "built" / "facts" / "blocks.ts"
CATALOG_MODELS_JSON = ROOT / "catalog" / "models.json"
CONTRACT_KEYS_TS = ROOT / "tests" / "contracts" / "generated" / "contract-keys.ts"


def check_live_python(packings_doc: dict[str, Any], families_doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    src_python = str(ROOT / "src" / "python")
    if src_python not in sys.path:
        sys.path.insert(0, src_python)

    from convert import superblocks as _sb_mod
    from convert.families import FAMILIES, titles
    from convert.readers import SOURCES

    _sb_any: Any = _sb_mod
    superblocks: dict[str, tuple[int, int, Any]] = _sb_any.SUPERBLOCKS
    from engine import dtypes as D
    from engine import layout as L

    consts = packings_doc["constants"]
    if consts["superblock_weights"] != D.BLOCK:
        errors.append(f"superblock_weights {consts['superblock_weights']} != dtypes.BLOCK {D.BLOCK}")
    if consts["codebook_bytes"] != D.CODEBOOKS:
        errors.append(f"codebook_bytes {consts['codebook_bytes']} != dtypes.CODEBOOKS {D.CODEBOOKS}")

    expected_order = list(D.QUANTIZED) + list(D.BLOCKS.keys())
    actual_order = [p["name"] for p in packings_doc["packings"]]
    if actual_order != expected_order:
        errors.append(f"packings order/set mismatch: schema={actual_order} vs dtypes.py={expected_order}")

    for p in packings_doc["packings"]:
        name = p["name"]
        if p["category"] == "native":
            if name not in D.DTYPES:
                errors.append(f"native packing {name} missing from dtypes.DTYPES")
                continue
            dt: Any = D.DTYPES[name]
            assert dt.group is not None
            group = int(dt.group(256))
            data_bytes, scale_bytes = cast(tuple[int, int], dt.stored_bytes(group, group))
            total_bytes = data_bytes + scale_bytes
            scale_type = "float16" if dt.scale == 2 else "float32"
            bpw = (total_bytes * 8) / group
            checks: list[tuple[str, Any, Any]] = [
                ("short", p["short"], dt.short),
                ("block_size", p["block_size"], group),
                ("data_bytes_per_block", p["data_bytes_per_block"], data_bytes),
                ("scale_bytes", p["scale_bytes"], scale_bytes),
                ("bytes_per_block", p["bytes_per_block"], total_bytes),
                ("scale_type", p["scale_type"], scale_type),
                ("value_bits", p["value_bits"], dt.bits),
                ("bits_per_weight", p["bits_per_weight"], bpw),
                ("rounds", p["rounds"], dt.rounds),
                ("packer", p["packer"], dt.packer),
                ("ggml_type", p["ggml_type"], None),
            ]
            for field, got, want in checks:
                if got != want:
                    errors.append(f"dtypes.py mismatch for {name}.{field}: schema={got!r} vs live={want!r}")
        elif p["category"] == "superblock":
            if name not in D.BLOCKS or name not in superblocks:
                errors.append(f"superblock packing {name} missing from dtypes.BLOCKS or convert.superblocks.SUPERBLOCKS")
                continue
            dt = D.BLOCKS[name]
            ggml_type, sb_size, _ = superblocks[name]
            bpw = (sb_size * 8) / D.BLOCK
            checks = [
                ("short", p["short"], dt.short),
                ("block_size", p["block_size"], D.BLOCK),
                ("data_bytes_per_block", p["data_bytes_per_block"], dt.block),
                ("scale_bytes", p["scale_bytes"], dt.scale),
                ("bytes_per_block", p["bytes_per_block"], sb_size),
                ("scale_type", p["scale_type"], "embedded"),
                ("value_bits", p["value_bits"], None),
                ("bits_per_weight", p["bits_per_weight"], bpw),
                ("rounds", p["rounds"], dt.rounds),
                ("packer", p["packer"], None),
                ("ggml_type", p["ggml_type"], ggml_type),
            ]
            for field, got, want in checks:
                if got != want:
                    errors.append(f"superblocks mismatch for {name}.{field}: schema={got!r} vs live={want!r}")
        elif p["category"] == "block":
            if name not in D.BLOCKS or name not in SOURCES:
                errors.append(f"block packing {name} missing from dtypes.BLOCKS or convert.readers.SOURCES")
                continue
            dt_block: Any = D.BLOCKS[name]
            src = SOURCES[name]
            assert dt_block.group is not None
            group = int(dt_block.group(src.values))
            bpw = (src.size * 8) / group
            checks = [
                ("short", p["short"], dt_block.short),
                ("block_size", p["block_size"], group),
                ("data_bytes_per_block", p["data_bytes_per_block"], dt_block.block),
                ("scale_bytes", p["scale_bytes"], dt_block.scale),
                ("bytes_per_block", p["bytes_per_block"], src.size),
                ("scale_type", p["scale_type"], "embedded"),
                ("bits_per_weight", p["bits_per_weight"], bpw),
                ("rounds", p["rounds"], dt_block.rounds),
                ("packer", p["packer"], None),
                ("ggml_type", p["ggml_type"], src.ggml),
            ]
            for field, got, want in checks:
                if got != want:
                    errors.append(f"block mismatch for {name}.{field}: schema={got!r} vs live={want!r}")
        else:
            errors.append(f"unknown packing category for {name}: {p['category']!r}")

    # Verify schema/families.json against live convert/families/ and engine/layout.py
    live_titles = titles(FAMILIES.values())
    schema_titles = [f["title"] for f in families_doc["families"]]
    if schema_titles != live_titles:
        errors.append(f"families titles mismatch: schema={schema_titles} vs live={live_titles}")

    by_title: dict[str, list[tuple[str, Any]]] = {}
    for mt, fam in FAMILIES.items():
        by_title.setdefault(fam.title, []).append((mt, fam))

    seen_model_types: set[str] = set()
    for f in families_doc["families"]:
        title = f["title"]
        if title not in by_title:
            errors.append(f"family {title!r} missing from convert.families.FAMILIES")
            continue
        entries = by_title[title]
        primary_mt, primary_fam = entries[0]
        lay = L.LAYOUTS[primary_fam.arch]
        gguf_names = [fam.gguf for _, fam in entries if fam.gguf is not None]
        expected_gguf = gguf_names[0] if gguf_names else None
        checks = [
            ("primary_model_type", f["primary_model_type"], primary_mt),
            ("model_types", f["model_types"], [mt for mt, _ in entries]),
            ("renamed_model_types", f["renamed_model_types"], [mt for mt, fam in entries if fam.renamed]),
            ("arch", f["arch"], primary_fam.arch),
            ("gguf", f["gguf"], expected_gguf),
            ("norm", f["norm"], "layer_norm" if lay.layer_norm else "rms_norm"),
            ("activation", f["activation"], lay.activation),
            ("gated_ffn", f["gated_ffn"], lay.gated_ffn),
            ("rope", f["rope"], lay.rope),
            ("fixed_context", f["fixed_context"], primary_fam.fixed_context),
            ("free_heads", f["free_heads"], primary_fam.free_heads),
            ("scaled_rope", f["scaled_rope"], primary_fam.scaled),
            ("rope_scalings", f["rope_scalings"], list(primary_fam.scalings) if primary_fam.scaled else []),
            ("per_layer_rotary", f["per_layer_rotary"], primary_fam.turns is not None),
            ("local_attention", f["local_attention"], lay.local),
            ("stateful", f["stateful"], lay.stateful.name if lay.stateful is not None else None),
            ("rotatable", f["rotatable"], lay.rotatable),
            ("classifier", f["classifier"], primary_fam.classifier),
        ]
        for field, got, want in checks:
            if got != want:
                errors.append(f"families mismatch for {title}.{field}: schema={got!r} vs live={want!r}")
        seen_model_types.update(f["model_types"])

    if seen_model_types != set(FAMILIES.keys()):
        errors.append(
            f"families model_types coverage mismatch: schema={sorted(seen_model_types)} "
            f"vs live={sorted(FAMILIES.keys())}"
        )

    return errors


def check_live_jobs_ts(
    packings_doc: dict[str, Any],
    jobs_ts_path: Path = JOBS_TS,
    built_blocks_ts_path: Path = BUILT_BLOCKS_TS,
) -> list[str]:
    errors: list[str] = []
    source_parts = [jobs_ts_path.read_text(encoding="utf-8")]
    for sibling in ("jobs-work.ts", "jobs-packed.ts"):
        sib_path = jobs_ts_path.parent / sibling
        if sib_path.exists():
            source_parts.append(sib_path.read_text(encoding="utf-8"))
    source = "\n".join(source_parts)
    consts = packings_doc["constants"]

    m_block = re.search(r"export const BLOCK\s*=\s*(\d+)\s*;", source)
    if not m_block or int(m_block.group(1)) != consts["superblock_weights"]:
        errors.append("jobs.ts BLOCK does not match schema.constants.superblock_weights")

    m_tables = re.search(r"export const BLOCK_TABLES\s*=\s*(\d+)\s*;", source)
    if not m_tables or int(m_tables.group(1)) != consts["block_tables_bytes"]:
        errors.append("jobs.ts BLOCK_TABLES does not match schema.constants.block_tables_bytes")

    # Static check: every packing name must appear in PACKED
    m_packed = re.search(r"(?:export const PACKED = packings\(\{|return packings\(\{)(.*?)\n\s*\}\);", source, re.DOTALL)
    if not m_packed:
        errors.append("could not locate PACKED table in src/runtime/jobs.ts")
        return errors

    packed_body = m_packed.group(1)
    for p in packings_doc["packings"]:
        name = p["name"]
        if not re.search(rf"\b{re.escape(name)}\s*:", packed_body):
            errors.append(f"packing {name} missing from PACKED in src/runtime/jobs.ts")

    # Dynamic check via Node when node and built/facts/blocks.ts are available
    node_bin = shutil.which("node")
    if node_bin and built_blocks_ts_path.exists():
        js = (
            'import fs from "node:fs";'
            'import { PACKED, BLOCK, BLOCK_TABLES, BLOCK_TYPES, weightBytes } from "./src/runtime/jobs.ts";'
            'const doc = JSON.parse(fs.readFileSync("schema/packings.json", "utf8"));'
            "const errs = [];"
            'if (doc.constants.superblock_weights !== BLOCK) errs.push("BLOCK mismatch");'
            'if (doc.constants.block_tables_bytes !== BLOCK_TABLES) errs.push("BLOCK_TABLES mismatch");'
            "const liveNames = Object.keys(PACKED);"
            "const schemaNames = doc.packings.map((p) => p.name);"
            'if (JSON.stringify(liveNames) !== JSON.stringify(schemaNames)) errs.push("PACKED keys mismatch");'
            "for (const p of doc.packings) {"
            "  const live = PACKED[p.name];"
            '  if (!live) { errs.push(`${p.name}: missing in PACKED`); continue; }'
            '  if (p.block_size !== live.group) errs.push(`${p.name}: group ${p.block_size} != ${live.group}`);'
            '  if (p.data_bytes_per_block !== live.rowBytes(p.block_size)) errs.push(`${p.name}: data_bytes`);'
            '  if (p.scale_bytes !== live.scale) errs.push(`${p.name}: scale ${p.scale_bytes} != ${live.scale}`);'
            "  if (p.bytes_per_block !== live.rowBytes(p.block_size) + live.scale) "
            'errs.push(`${p.name}: bytes_per_block`);'
            '  if (p.bits_per_weight !== weightBytes(live) * 8) errs.push(`${p.name}: bits_per_weight`);'
            '  if (p.takes !== live.takes) errs.push(`${p.name}: takes`);'
            '  if (p.xs_bytes !== live.xs) errs.push(`${p.name}: xs`);'
            '  if (p.sums_kernel !== live.sums) errs.push(`${p.name}: sums`);'
            '  if (JSON.stringify(p.gpu) !== JSON.stringify(live.gpu)) errs.push(`${p.name}: gpu`);'
            '  if (p.category === "superblock") {'
            '    if (p.ggml_type !== live.tabled) errs.push(`${p.name}: tabled`);'
            '    const bt = BLOCK_TYPES[p.name];'
            "    if (!bt || bt[0] !== p.ggml_type || bt[1] !== p.bytes_per_block) "
            'errs.push(`${p.name}: BLOCK_TYPES`);'
            "  } else if (live.tabled !== undefined) {"
            '    errs.push(`${p.name}: unexpected tabled`);'
            "  }"
            "}"
            "if (errs.length) { console.error(errs.join('\\n')); process.exit(1); }"
        )
        try:
            run = subprocess.run(
                [node_bin, "--input-type=module", "-e", js],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        except subprocess.TimeoutExpired:
            errors.append("jobs.ts runtime verification timed out after 30 s")
        else:
            if run.returncode != 0:
                detail = (run.stderr or run.stdout).strip()
                errors.append(f"jobs.ts runtime verification failed: {detail}")

    return errors


def collect_contract_python_meta() -> dict[str, Any]:
    """Collect schema-derived Python layout/form keys for contract codegen (T3154.2.4)."""
    src_python = str(ROOT / "src" / "python")
    if src_python not in sys.path:
        sys.path.insert(0, src_python)

    from engine.layout_core import gated_residual_form, moe_form, ngram_ple_form, sparse_attn_form
    from engine.layout_defs import ACTIVATIONS
    from engine.layouts import LAYOUTS

    moe = moe_form(
        {
            "experts": 8,
            "top_k": 2,
            "shared": 1,
            "expert_dim": 64,
            "shared_dim": 64,
            "norm_topk": True,
            "router": "sigmoid",
            "routed_scaling_factor": 2.5,
            "expert_norm": True,
            "dense_layers": [0],
            "router_bias": True,
            "expert_bias": True,
            "swiglu_limit": 7.0,
            "swiglu_alpha": 1.702,
            "shared_gate": True,
            "n_group": 4,
            "topk_group": 2,
            "selection_bias": True,
        }
    )
    sa = sparse_attn_form({"index_heads": 4, "index_dim": 32, "block_size": 4, "top_blocks": 16, "weights": True})
    gr = gated_residual_form({"streams": 4, "rank": 128, "hyper_connections": True})
    np_form = ngram_ple_form(
        {
            "n": 3,
            "buckets": 32,
            "dim": 64,
            "target_layer": 1,
            "quant": "int8",
            "weights": True,
            "layers": [1],
            "conv_kernel": 4,
            "embed_dim": 32,
            "proj_dim": 32,
            "heads_per_ngram": 2,
            "head_vocab_sizes": [16, 16],
            "head_offsets": [0, 16],
            "layer_multipliers": [1],
        }
    )
    assert moe is not None and sa is not None and gr is not None and np_form is not None
    return {
        "activations": list(ACTIVATIONS),
        "layout_activations": sorted({lay.activation for lay in LAYOUTS.values()}),
        "moe_form_keys": sorted(moe.keys()),
        "sparse_attn_form_keys": sorted(sa.keys()),
        "gated_residual_form_keys": sorted(gr.keys()),
        "ngram_ple_form_keys": sorted(np_form.keys()),
        "layout_archs": sorted(LAYOUTS.keys()),
    }


def check_live_contract_keys(
    contract_keys_doc: dict[str, Any],
    py_meta: dict[str, Any],
    catalog_path: Path = CATALOG_MODELS_JSON,
) -> list[str]:
    """Verify contract_keys.json stays in sync with live Python layouts and catalog/models.json."""
    activations = set(py_meta["activations"])
    errors: list[str] = [
        f"LAYOUTS uses activation {act!r}, missing from layout_defs.ACTIVATIONS"
        for act in py_meta["layout_activations"]
        if act not in activations
    ]

    layout_archs = set(py_meta["layout_archs"])
    custom_archs = set(contract_keys_doc["custom_family_archs"])
    unknown_custom = sorted(custom_archs - layout_archs)
    if unknown_custom:
        errors.append(f"contract_keys.json custom_family_archs not in LAYOUTS: {unknown_custom}")

    unknown_more = sorted(set(contract_keys_doc["extra_family_more"].keys()) - layout_archs)
    if unknown_more:
        errors.append(f"contract_keys.json extra_family_more not in LAYOUTS: {unknown_more}")

    overlap_more = sorted(set(contract_keys_doc["extra_family_more"].keys()) & custom_archs)
    if overlap_more:
        errors.append(f"contract_keys.json extra_family_more overlaps custom_family_archs: {overlap_more}")

    makers: list[str] = list(contract_keys_doc["makers"])
    naming: list[str] = list(contract_keys_doc["naming"])
    option_keys = set(contract_keys_doc["option_keys"])

    if makers != sorted(set(makers)):
        errors.append("contract_keys.json makers must be sorted and unique")
    if naming != sorted(set(naming)):
        errors.append("contract_keys.json naming must be sorted and unique")
    if list(contract_keys_doc["option_keys"]) != sorted(option_keys):
        errors.append("contract_keys.json option_keys must be sorted and unique")

    if catalog_path.is_file():
        catalog_doc = json.loads(catalog_path.read_text(encoding="utf-8"))
        models: list[dict[str, Any]] = catalog_doc.get("models", [])
        for entry in models:
            model_id = str(entry.get("id", "<unknown>"))
            name = str(entry.get("name", ""))
            if not (any(name.startswith(f"{m} ") for m in makers) or any(name.startswith(n) for n in naming)):
                errors.append(f"catalog model {model_id!r} ({name!r}) matches no maker/naming prefix in schema/contract_keys.json")
            opts = entry.get("options") or {}
            if isinstance(opts, dict):
                errors.extend(
                    f"catalog model {model_id!r} uses option key {key!r} missing from schema/contract_keys.json"
                    for key in opts
                    if key not in option_keys
                )
    return errors

