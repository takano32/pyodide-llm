#!/usr/bin/env python3
"""Generate 3-language SSOT constants from schema/packings.json and schema/families.json.

Usage:
    python3 scripts/gen_schema.py           # write schema/generated/{packings.py,packings.ts,packings_as.ts}
    python3 scripts/gen_schema.py --check   # verify 0 drift from schema/*.json and live Python/TS sources
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path
from typing import Any, cast

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _gen_schema_render import (
    render_assemblyscript as render_assemblyscript,
)
from _gen_schema_render import (
    render_contract_keys_ts as render_contract_keys_ts,
)
from _gen_schema_render import (
    render_python as render_python,
)
from _gen_schema_render import (
    render_typescript as render_typescript,
)
from _gen_schema_verify import (
    BUILT_BLOCKS_TS as BUILT_BLOCKS_TS,
)
from _gen_schema_verify import (
    CONTRACT_KEYS_TS as CONTRACT_KEYS_TS,
)
from _gen_schema_verify import (
    JOBS_TS as JOBS_TS,
)
from _gen_schema_verify import (
    ROOT as ROOT,
)
from _gen_schema_verify import (
    check_live_contract_keys as check_live_contract_keys,
)
from _gen_schema_verify import (
    check_live_jobs_ts as check_live_jobs_ts,
)
from _gen_schema_verify import (
    check_live_python as check_live_python,
)
from _gen_schema_verify import (
    collect_contract_python_meta as collect_contract_python_meta,
)

SCHEMA_DIR = ROOT / "schema"
GENERATED_DIR = SCHEMA_DIR / "generated"
PACKINGS_JSON = SCHEMA_DIR / "packings.json"
FAMILIES_JSON = SCHEMA_DIR / "families.json"
CONTRACT_KEYS_JSON = SCHEMA_DIR / "contract_keys.json"


def load_schemas(
    packings_path: Path = PACKINGS_JSON,
    families_path: Path = FAMILIES_JSON,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not packings_path.is_file():
        raise FileNotFoundError(f"missing schema file: {packings_path}")
    if not families_path.is_file():
        raise FileNotFoundError(f"missing schema file: {families_path}")
    packings_doc = json.loads(packings_path.read_text(encoding="utf-8"))
    families_doc = json.loads(families_path.read_text(encoding="utf-8"))
    if not isinstance(packings_doc, dict) or "constants" not in packings_doc or "packings" not in packings_doc:
        raise ValueError(f"invalid packings schema structure in {packings_path}")
    if not isinstance(families_doc, dict) or "families" not in families_doc:
        raise ValueError(f"invalid families schema structure in {families_path}")
    return cast(dict[str, Any], packings_doc), cast(dict[str, Any], families_doc)


def _normalize_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def generate_targets(packings_doc: dict[str, Any], families_doc: dict[str, Any]) -> dict[Path, str]:
    raw = {
        GENERATED_DIR / "packings.py": _normalize_lf(render_python(packings_doc, families_doc)),
        GENERATED_DIR / "packings.ts": _normalize_lf(render_typescript(packings_doc, families_doc)),
        GENERATED_DIR / "packings_as.ts": _normalize_lf(render_assemblyscript(packings_doc)),
    }
    return dict(sorted(raw.items(), key=lambda kv: kv[0].name))


def load_contract_keys(contract_keys_path: Path = CONTRACT_KEYS_JSON) -> dict[str, Any]:
    if not contract_keys_path.is_file():
        raise FileNotFoundError(f"missing schema file: {contract_keys_path}")
    doc = json.loads(contract_keys_path.read_text(encoding="utf-8"))
    required = ("makers", "naming", "option_keys", "custom_family_archs", "extra_family_more")
    if not isinstance(doc, dict) or not all(key in doc for key in required):
        raise ValueError(f"invalid contract keys schema structure in {contract_keys_path}")
    return cast(dict[str, Any], doc)


def generate_contract_keys_target(
    packings_doc: dict[str, Any],
    contract_keys_doc: dict[str, Any],
    py_meta: dict[str, Any],
) -> dict[Path, str]:
    return {
        CONTRACT_KEYS_TS: _normalize_lf(render_contract_keys_ts(packings_doc, contract_keys_doc, py_meta)),
    }


def write_generated(targets: dict[Path, str]) -> list[Path]:
    written: list[Path] = []
    for path, content in sorted(targets.items(), key=lambda kv: str(kv[0])):
        path.parent.mkdir(parents=True, exist_ok=True)
        expected_bytes = _normalize_lf(content).encode("utf-8")
        if not path.exists() or path.read_bytes() != expected_bytes:
            path.write_bytes(expected_bytes)
            written.append(path)
    return written


def check_generated_drift(targets: dict[Path, str]) -> list[str]:
    errors: list[str] = []
    for path, expected in sorted(targets.items(), key=lambda kv: str(kv[0])):
        try:
            rel = str(path.relative_to(ROOT))
        except ValueError:
            rel = str(path)
        if not path.exists():
            errors.append(f"missing generated file: {rel}")
            continue
        actual_bytes = path.read_bytes()
        expected_lf = _normalize_lf(expected)
        expected_bytes = expected_lf.encode("utf-8")
        if actual_bytes == expected_bytes:
            continue
        if b"\r" in actual_bytes and actual_bytes.replace(b"\r\n", b"\n") == expected_bytes:
            errors.append(f"generated file has CRLF line endings: {rel} (run scripts/gen_schema.py)")
            continue
        actual_text = actual_bytes.decode("utf-8", errors="replace")
        diff_lines = list(
            difflib.unified_diff(
                expected_lf.splitlines(),
                actual_text.splitlines(),
                fromfile=f"expected/{rel}",
                tofile=f"actual/{rel}",
                lineterm="",
                n=1,
            )
        )[:16]
        snippet = "\n".join(diff_lines)
        errors.append(f"generated file out of date: {rel} (run scripts/gen_schema.py)\n{snippet}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify 3-language schema constants.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated files have 0 drift from schema/*.json and match live Python/TS sources.",
    )
    args = parser.parse_args(argv)

    try:
        packings_doc, families_doc = load_schemas()
        contract_keys_doc = load_contract_keys()
        py_meta = collect_contract_python_meta()
        targets = generate_targets(packings_doc, families_doc)
        contract_targets = generate_contract_keys_target(packings_doc, contract_keys_doc, py_meta)
    except (FileNotFoundError, json.JSONDecodeError, ValueError, KeyError) as exc:
        print(f"gen_schema: ERROR: {exc}", file=sys.stderr)
        return 1

    if args.check:
        errors = [
            *check_generated_drift(targets),
            *check_generated_drift(contract_targets),
            *check_live_python(packings_doc, families_doc),
            *check_live_jobs_ts(packings_doc),
            *check_live_contract_keys(contract_keys_doc, py_meta),
        ]
        if errors:
            for err in errors:
                print(f"gen_schema: ERROR: {err}", file=sys.stderr)
            return 1
        print(
            f"gen_schema: ok ({len(packings_doc['packings'])} packings, "
            f"{len(families_doc['families'])} families, "
            f"{len(targets) + len(contract_targets)} generated files verified with 0 drift)"
        )
        return 0

    written = write_generated({**targets, **contract_targets})
    if written:
        for path in written:
            print(f"gen_schema: wrote {path.relative_to(ROOT)}")
    else:
        print("gen_schema: all generated files up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
