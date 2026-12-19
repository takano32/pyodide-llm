"""Node shader collection and naga CLI runner helpers for scripts/validate_wgsl.py."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from _validate_wgsl_checks import strip_valid_subgroups_enable

ROOT = Path(__file__).resolve().parent.parent
WGSL_DIR = ROOT / "src" / "runtime" / "shaders" / "wgsl"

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

const FRAGMENT_EXPORTS = new Set(["DP4A_MAIN_HEAD"]);
for (const [exportName, value] of Object.entries(shaders)) {
  if (FRAGMENT_EXPORTS.has(exportName)) continue;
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


def collect_all_shaders(root: Path = ROOT, wgsl_dir: Path = WGSL_DIR) -> list[dict[str, str]]:
    """Enumerate all shaders produced by src/runtime/shaders/ and all .wgsl modules."""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _NODE_COLLECTOR_JS],
        cwd=root,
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

    if wgsl_dir.is_dir():
        for wgsl_file in sorted(wgsl_dir.glob("*.wgsl"), key=lambda p: p.name):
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
