// tests/contracts/hf-links-check.ts (T875.1, T1414): Contract check for Python SSOT scripts/check_hf_links.py
// (detailed unit tests live in tests/unit/test_scripts_ssot.py).
//
//   node tests/contracts/hf-links-check.ts
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));
const res = spawnSync("python3", ["scripts/check_hf_links.py", "--dry-run", "--json"], { cwd: root, encoding: "utf8" });
assert.equal(res.status, 0, `check_hf_links.py --dry-run failed: ${res.stderr || res.stdout}`);
const parsed = JSON.parse(res.stdout) as { checked: number; targets: number; sample: { url: string; modelIds: string[] }[] };
assert.ok(parsed.targets >= 200, `expected >= 200 unique HF targets, got ${parsed.targets}`);
assert.ok(parsed.sample.length > 0 && parsed.sample.every((t) => t.url.startsWith("https://huggingface.co/") && t.modelIds.length > 0));
console.log(`hf-links-check: ok (${parsed.targets} unique HF targets verified via Python SSOT check_hf_links.py)`);
