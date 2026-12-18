// tests/contracts/orphan-checks-check.ts (T3135.2):
// Anti-orphan contract gate: every tests/{contracts,runtime,gpu,kernels,bench,checks,worker}/*-check.ts
// must be referenced in tests/suite/*.sh, tests/suite*.sh, .github/workflows/*.yml, package.json, or Makefile.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));
const CHECK_DIRS = ["contracts", "runtime", "gpu", "kernels", "bench", "checks", "worker"] as const;

function collectChecks(): string[] {
  const checks: string[] = [];
  for (const dir of CHECK_DIRS) {
    const absDir = path.join(root, "tests", dir);
    if (!fs.existsSync(absDir)) continue;
    for (const entry of fs.readdirSync(absDir).sort()) {
      if (entry.endsWith("-check.ts")) {
        checks.push(`tests/${dir}/${entry}`);
      }
    }
  }
  return checks;
}

function collectRegistrationText(): string {
  const files: string[] = [];
  const suiteDir = path.join(root, "tests", "suite");
  if (fs.existsSync(suiteDir)) {
    for (const f of fs.readdirSync(suiteDir).sort()) {
      if (f.endsWith(".sh")) files.push(path.join(suiteDir, f));
    }
  }
  const testsDir = path.join(root, "tests");
  if (fs.existsSync(testsDir)) {
    for (const f of fs.readdirSync(testsDir).sort()) {
      if (f.startsWith("suite") && f.endsWith(".sh")) files.push(path.join(testsDir, f));
    }
  }
  const wfDir = path.join(root, ".github", "workflows");
  if (fs.existsSync(wfDir)) {
    for (const f of fs.readdirSync(wfDir).sort()) {
      if (f.endsWith(".yml")) files.push(path.join(wfDir, f));
    }
  }
  for (const single of ["package.json", "Makefile"]) {
    const abs = path.join(root, single);
    if (fs.existsSync(abs)) files.push(abs);
  }
  return files.map((f) => fs.readFileSync(f, "utf8")).join("\n");
}

const allChecks = collectChecks();
const regText = collectRegistrationText();
const orphaned = allChecks.filter((relPath) => !regText.includes(relPath));

assert.equal(
  orphaned.length,
  0,
  `Found ${orphaned.length} orphaned *-check.ts file(s) not registered in tests/suite/*.sh, tests/suite*.sh, .github/workflows/*.yml, package.json, or Makefile:\n${orphaned.map((p) => `  - ${p}`).join("\n")}`,
);

console.log(`orphan-checks-check: ok (${allChecks.length} checks verified, 0 orphaned)`);
