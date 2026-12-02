// tests/contracts/workspaces-check.ts (T793.2): enforces npm workspaces & TS Project References
// acyclic layer dependency boundaries across packages/{contracts,kernels,models,runtime,python} and apps/web.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const root = process.cwd();
const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
assert.deepEqual(pkg.workspaces, ["packages/*", "apps/*"], "root package.json defines workspaces");

const rootTs = JSON.parse(fs.readFileSync(path.join(root, "tsconfig.json"), "utf8"));
const refPaths = rootTs.references.map((r: { path: string }) => r.path);
for (const expected of ["./packages/contracts", "./packages/kernels", "./packages/models", "./packages/runtime", "./apps/web"]) {
  assert.ok(refPaths.includes(expected), `root tsconfig.json missing reference ${expected}`);
}

const allowedDeps: Record<string, string[]> = {
  "packages/contracts": [],
  "packages/kernels": ["../contracts"],
  "packages/models": ["../contracts"],
  "packages/runtime": ["../contracts", "../kernels", "../models"],
  "apps/web": ["../../packages/contracts", "../../packages/models", "../../packages/runtime"],
};

for (const [ws, expectedRefs] of Object.entries(allowedDeps)) {
  const ts = JSON.parse(fs.readFileSync(path.join(root, ws, "tsconfig.json"), "utf8"));
  const actualRefs = (ts.references ?? []).map((r: { path: string }) => r.path);
  assert.deepEqual(actualRefs, expectedRefs, `${ws} project references must respect layer boundaries`);
}

assert.ok(fs.existsSync(path.join(root, "packages/python/package.json")), "packages/python manifest exists");
console.log("workspaces-check: ok (6 workspace packages + acyclic TS Project References verified)");
