// tests/contracts/validate-wgsl-check.ts (T913.3):
// Regression & negative tests for scripts/validate_wgsl.ts:
//   1. All generated shaders + .wgsl modules pass static validation with 0 errors.
//   2. Malformed `enable subgroups` directives, misplaced enable directives, and subgroup
//      builtins/functions used without `enable subgroups;` fail static validation.
//   3. `validateWithNaga` enforces 0 skipped shaders (re-validates shader bodies when upstream
//      naga-cli rejects only the `enable subgroups;` header, and fails on invalid subgroup bodies).
//   4. When a real `naga` binary is available on PATH / NAGA_BIN (e.g. CI tests.yml), validates
//      both positive and negative subgroup shaders directly with real `naga`.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  checkSubgroupsExtension,
  collectAllShaders,
  detectNaga,
  stripComments,
  stripValidSubgroupsEnable,
  validateStatic,
  validateWithNaga,
} from "../../scripts/validate_wgsl.ts";

// 1. All repository shaders + .wgsl modules pass static validation
const items = collectAllShaders();
assert.ok(items.length >= 370, `expected >= 370 WGSL items, got ${items.length}`);
const staticErrors = items.flatMap((item) => validateStatic(item));
assert.equal(staticErrors.length, 0, `unexpected static errors: ${JSON.stringify(staticErrors.slice(0, 5))}`);

const validSubgroupsShader = `enable subgroups;

@group(0) @binding(0) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(32)
fn main(@builtin(subgroup_invocation_id) sg_id: u32, @builtin(subgroup_size) sg_size: u32) {
  let s = subgroupAdd(f32(sg_id));
  out[0] = s / f32(sg_size);
}
`;

assert.deepEqual(
  validateStatic({ name: "valid_subgroups", code: validSubgroupsShader, kind: "shader" }),
  [],
  "valid subgroups shader must pass static validation",
);

// 2. Negative tests for invalid `subgroups` syntax (T913.3.1)
const negativeCases: { label: string; code: string; expectMatch: RegExp }[] = [
  {
    label: "typo_extension_name",
    code: `enable subgroup;\n@compute @workgroup_size(1) fn main() {}`,
    expectMatch: /unknown or invalid WGSL enable extension 'subgroup'/,
  },
  {
    label: "missing_semicolon",
    code: `enable subgroups\n@compute @workgroup_size(1) fn main() {}`,
    expectMatch: /malformed enable directive/,
  },
  {
    label: "trailing_comma_in_enable",
    code: `enable subgroups, ;\n@compute @workgroup_size(1) fn main() {}`,
    expectMatch: /empty extension name in enable directive/,
  },
  {
    label: "enable_after_declaration",
    code: `struct S { x: f32 };\nenable subgroups;\n@compute @workgroup_size(1) fn main() {}`,
    expectMatch: /must appear before module declarations/,
  },
  {
    label: "subgroup_fn_without_enable",
    code: `@compute @workgroup_size(32) fn main() { let x = subgroupAdd(1.0); }`,
    expectMatch: /without declaring 'enable subgroups;'/,
  },
  {
    label: "subgroup_builtin_without_enable",
    code: `@compute @workgroup_size(32) fn main(@builtin(subgroup_size) sz: u32) { _ = sz; }`,
    expectMatch: /without declaring 'enable subgroups;'/,
  },
  {
    label: "unknown_requires_language_extension",
    code: `requires bogus_lang_ext;\n@compute @workgroup_size(1) fn main() {}`,
    expectMatch: /unknown or invalid WGSL language extension 'bogus_lang_ext'/,
  },
  {
    label: "malformed_requires_missing_semicolon",
    code: `requires subgroup_id\n@compute @workgroup_size(1) fn main() {}`,
    expectMatch: /malformed requires directive/,
  },
  {
    label: "requires_after_declaration",
    code: `struct S { x: f32 };\nrequires subgroup_id;\n@compute @workgroup_size(1) fn main() {}`,
    expectMatch: /requires directive at line 2 must appear before module declarations/,
  },
  {
    label: "storage_ptr_function_param",
    code: `fn read_scale(scales: ptr<storage, array<u32>, read>, idx: u32) -> f32 { return f32((*scales)[idx]); }\n@compute @workgroup_size(1) fn main() {}`,
    expectMatch: /passes ptr<storage, \.\.\.> parameter/,
  },
];

for (const tc of negativeCases) {
  const errs = validateStatic({ name: tc.label, code: tc.code, kind: "shader" });
  assert.ok(errs.length > 0, `negative case '${tc.label}' must fail static validation`);
  assert.ok(
    errs.some((e) => tc.expectMatch.test(e.message)),
    `negative case '${tc.label}' expected ${tc.expectMatch}, got ${JSON.stringify(errs)}`,
  );
}

// Verify local variables named `subgroup_size` / `subgroup_id` without @builtin(...) do NOT false-positive
const localVarOnly = `@compute @workgroup_size(32) fn main() { let subgroup_size = 32u; let subgroup_id = 0u; _ = subgroup_size + subgroup_id; }`;
assert.deepEqual(checkSubgroupsExtension(stripComments(localVarOnly), "shader"), []);

// 3. Unit test stripValidSubgroupsEnable
const strippedSingle = stripValidSubgroupsEnable(validSubgroupsShader);
assert.ok(strippedSingle !== null);
assert.equal(
  strippedSingle.split("\n").length,
  validSubgroupsShader.split("\n").length,
  "stripValidSubgroupsEnable must preserve line numbers",
);
assert.ok(strippedSingle.startsWith("// enable subgroups;"));

const strippedCombined = stripValidSubgroupsEnable("enable f16, subgroups;\n@compute @workgroup_size(1) fn main() {}");
assert.equal(
  stripValidSubgroupsEnable("enable subgroups;\nrequires subgroup_id;\n@compute @workgroup_size(1) fn main() {}"),
  "// enable subgroups;\n// requires subgroup_id;\n@compute @workgroup_size(1) fn main() {}",
);
assert.equal(strippedCombined, "enable f16;\n@compute @workgroup_size(1) fn main() {}");

assert.equal(
  stripValidSubgroupsEnable("enable subgroup;\n@compute @workgroup_size(1) fn main() {}"),
  null,
  "stripValidSubgroupsEnable must refuse malformed extension names",
);

// 4. End-to-end validateWithNaga check with a stub naga CLI simulating upstream wgpu#5555/#8202
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "validate-wgsl-check-"));
try {
  const stubBin = path.join(tmpDir, "fake-naga.sh");
  fs.writeFileSync(
    stubBin,
    `#!/usr/bin/env bash
set -euo pipefail
if [ "\${1:-}" = "--version" ]; then
  echo "naga 31.0.1"
  exit 0
fi
src="$(cat "$1")"
if printf '%s' "$src" | grep -Eq '^[[:space:]]*enable[[:space:]]+.*subgroups'; then
  echo 'error: the \`subgroups\` enable-extension is not yet supported' >&2
  exit 1
fi
if printf '%s' "$src" | grep -Fq 'SYNTAX_ERROR_SUBGROUP'; then
  echo "error: expected ';', found 'SYNTAX_ERROR_SUBGROUP'" >&2
  exit 1
fi
exit 0
`,
    { mode: 0o755 },
  );

  const brokenSubgroupsBody = `enable subgroups;
@compute @workgroup_size(32)
fn main() {
  let x = subgroupAdd(SYNTAX_ERROR_SUBGROUP);
}
`;
  const stubRes = validateWithNaga(stubBin, [
    { name: "valid_subgroups", code: validSubgroupsShader, kind: "shader" },
    { name: "broken_subgroups_body", code: brokenSubgroupsBody, kind: "shader" },
  ]);
  assert.equal(stubRes.skipped, 0, "validateWithNaga must never skip shaders");
  assert.equal(stubRes.validated, 1, "valid subgroups shader must pass after body re-validation");
  assert.equal(stubRes.subgroupsRevalidated, 1, "valid subgroups shader must be counted as re-validated");
  assert.equal(stubRes.errors.length, 1, "broken subgroups body must fail naga validation");
  assert.equal(stubRes.errors[0].name, "broken_subgroups_body");
  assert.match(stubRes.errors[0].message, /naga \(subgroups body\):/);
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

// 5. Real naga CLI regression check when installed (e.g., CI tests.yml)
const realNaga = detectNaga();
if (realNaga) {
  const realOk = validateWithNaga(realNaga.bin, [
    { name: "valid_subgroups", code: validSubgroupsShader, kind: "shader" },
  ]);
  assert.equal(realOk.skipped, 0, "real naga must skip 0 shaders");
  assert.equal(realOk.errors.length, 0, `real naga rejected valid subgroups shader: ${JSON.stringify(realOk.errors)}`);

  const realBad = validateWithNaga(realNaga.bin, [
    {
      name: "invalid_subgroups_type_error",
      code: `enable subgroups;\n@compute @workgroup_size(32)\nfn main() { let x: u32 = subgroupAdd(1.0f); _ = x; }\n`,
      kind: "shader",
    },
  ]);
  assert.equal(realBad.skipped, 0, "real naga must skip 0 shaders on failure too");
  assert.equal(realBad.errors.length, 1, "real naga must reject type-mismatched subgroupAdd");
  console.log(`validate-wgsl-check: ok (${items.length} WGSL items, ${negativeCases.length} negative cases, real ${realNaga.version} verified)`);
} else {
  console.log(`validate-wgsl-check: ok (${items.length} WGSL items, ${negativeCases.length} negative cases, naga stub verified)`);
}
