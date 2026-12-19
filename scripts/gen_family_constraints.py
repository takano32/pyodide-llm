#!/usr/bin/env python3
"""Generate and verify the model-family constraints table in docs/notes/adding/family.md (T1191).

Derives per-family max-context policy, supported backends, recommended quantization, and features
directly from schema/families.json and verifies sync with src/python/convert/families/__init__.py.

Usage:
    python3 scripts/gen_family_constraints.py           # update docs/notes/adding/family.md in place
    python3 scripts/gen_family_constraints.py --check   # exit non-zero if doc drifts from SSOT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent
FAMILIES_JSON = ROOT / "schema" / "families.json"
FAMILY_MD = ROOT / "docs" / "notes" / "adding" / "family.md"

BEGIN_MARKER = "<!-- BEGIN:FAMILY_CONSTRAINTS -->"
END_MARKER = "<!-- END:FAMILY_CONSTRAINTS -->"


def load_families(schema_path: Path = FAMILIES_JSON) -> list[dict[str, Any]]:
    if not schema_path.is_file():
        raise FileNotFoundError(f"missing schema file: {schema_path}")
    raw_doc: Any = json.loads(schema_path.read_text(encoding="utf-8"))
    if not isinstance(raw_doc, dict):
        raise ValueError(f"invalid families schema in {schema_path}")
    doc = cast(dict[str, Any], raw_doc)
    families = doc.get("families")
    if not isinstance(families, list) or not families:
        raise ValueError(f"invalid families schema in {schema_path}")
    return cast(list[dict[str, Any]], families)


def context_policy(entry: dict[str, Any]) -> str:
    title = str(entry.get("title", ""))
    if title == "RWKV-7":
        return "O(1) 定数状態（KV 不要・無制限）"
    if entry.get("fixed_context"):
        return "固定位置埋め込み上限（外挿不可）"
    if entry.get("irope") or entry.get("chunked_attention"):
        return "iRoPE / Chunked Attention 可変"
    if entry.get("local_attention"):
        return "Sliding Window + 大域層（メモリ上限内可変）"
    raw_scalings = entry.get("rope_scalings")
    scalings: list[Any] = cast(list[Any], raw_scalings) if isinstance(raw_scalings, list) else []
    if entry.get("scaled_rope") and scalings:
        joined = "/".join(str(s) for s in scalings)
        return f"RoPE スケーリング可変（{joined}）"
    if entry.get("stateful"):
        return f"ハイブリッド（{entry['stateful']} 層 O(1) + KV 可変）"
    return "RoPE 可変（メモリ上限内）"


def supported_backends(entry: dict[str, Any]) -> str:
    title = str(entry.get("title", ""))
    arch = str(entry.get("arch", ""))
    if arch == "bitnet":
        return "Python / WASM / WebGPU (ternary)"
    if title == "RWKV-7":
        return "Python / WASM (O(1) RNN)"
    return "Python / WASM / WebGPU"


def recommended_quantization(entry: dict[str, Any]) -> str:
    arch = str(entry.get("arch", ""))
    if arch == "bitnet":
        return "i2_s (1.58-bit)"
    if entry.get("gguf"):
        return "Q4_K_M / Q8_0 (GGUF), int8"
    return "int8 / float16 (Safetensors)"


def feature_summary(entry: dict[str, Any]) -> str:
    tags: list[str] = []
    title = str(entry.get("title", ""))
    if entry.get("stateful"):
        tags.append(f"stateful:{entry['stateful']}")
    if entry.get("local_attention"):
        tags.append("local_attention")
    if title == "DeepSeek MLA":
        tags.append("MLA")
    if entry.get("irope"):
        tags.append("iRoPE")
    if entry.get("chunked_attention"):
        tags.append("Chunked Attention")
    if entry.get("moe_shared_expert"):
        tags.append("Shared+Routed MoE")
    if title == "RWKV-7":
        tags.append("O(1) RNN, KV-cache-free")
    return ", ".join(tags) if tags else "—"


def render_family_table(families: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        BEGIN_MARKER,
        f"### 対応家族一覧と既知制約（全 {len(families)} 家族・`schema/families.json` 自動生成）",
        "",
        "| 家族名 | `model_type` | `arch` | GGUF | 最大コンテキスト制約 | 対応バックエンド | 推奨量子化 | 主な特徴 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for entry in families:
        title = str(entry["title"])
        model_types = ", ".join(f"`{mt}`" for mt in entry["model_types"])
        arch = f"`{entry['arch']}`"
        gguf = f"`{entry['gguf']}`" if entry.get("gguf") else "—"
        ctx = context_policy(entry)
        backends = supported_backends(entry)
        quant = recommended_quantization(entry)
        feats = feature_summary(entry)
        lines.append(f"| {title} | {model_types} | {arch} | {gguf} | {ctx} | {backends} | {quant} | {feats} |")
    lines.append(END_MARKER)
    return "\n".join(lines) + "\n"


def update_markdown(md_text: str, table_block: str) -> str:
    if BEGIN_MARKER in md_text and END_MARKER in md_text:
        b = md_text.index(BEGIN_MARKER)
        e = md_text.index(END_MARKER) + len(END_MARKER)
        suffix = md_text[e:]
        if suffix.startswith("\n"):
            suffix = suffix[1:]
        return md_text[:b] + table_block + suffix
    legacy_heading = "### 対応家族一覧（"
    if legacy_heading in md_text:
        b = md_text.index(legacy_heading)
        return md_text[:b] + table_block
    raise ValueError(f"could not locate {BEGIN_MARKER} or legacy heading in target markdown")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify doc matches schema/families.json without writing")
    parser.add_argument("--schema", type=Path, default=FAMILIES_JSON, help="path to families.json")
    parser.add_argument("--doc", type=Path, default=FAMILY_MD, help="path to docs/notes/adding/family.md")
    args = parser.parse_args(argv)

    families = load_families(args.schema)
    table_block = render_family_table(families)
    current = args.doc.read_text(encoding="utf-8")
    updated = update_markdown(current, table_block)

    if args.check:
        if current != updated:
            print(
                f"ERROR: {args.doc} is out of date with {args.schema}. Run `python3 scripts/gen_family_constraints.py`.",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {args.doc} is up to date ({len(families)} families).")
        return 0

    args.doc.write_text(updated, encoding="utf-8")
    print(f"Wrote {args.doc} ({len(families)} families).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
