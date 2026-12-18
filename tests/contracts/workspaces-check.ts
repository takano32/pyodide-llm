// tests/contracts/workspaces-check.ts (T3136.3.3): verifies legacy monorepo stubs
// (apps/, packages/) have been removed and no stale workspace references remain.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const root = process.cwd();
assert.equal(fs.existsSync(path.join(root, "apps")), false, "legacy apps/ stub directory must not exist");
assert.equal(fs.existsSync(path.join(root, "packages")), false, "legacy packages/ stub directory must not exist");

const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
assert.equal(pkg.workspaces, undefined, "root package.json must not define legacy workspaces");

const rootTs = JSON.parse(fs.readFileSync(path.join(root, "tsconfig.json"), "utf8"));
const refPaths = (rootTs.references ?? []).map((r: { path: string }) => r.path);
assert.deepEqual(refPaths, [], "root tsconfig.json must not reference removed apps/ or packages/ stubs");

console.log("workspaces-check: ok (legacy apps/ and packages/ stubs removed)");
