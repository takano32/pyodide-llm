// tests/contracts/task-ledger-check.ts (T896.2): verify TASKS.md, docs/tasks/, and recent commit task numbering.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const ROOT = process.cwd();
const LEDGER_PATH = path.join(ROOT, "TASKS.md");
const DOCS_TASKS_DIR = path.join(ROOT, "docs", "tasks");
const DOCS_README_PATH = path.join(DOCS_TASKS_DIR, "README.md");

// 1. Run tests/ledger.py --check to ensure TASKS.md and docs/tasks/README.md are in sync
//    and no completed task remains in TASKS.md.
const pythonBin = fs.existsSync(path.join(ROOT, ".venv/bin/python3"))
  ? path.join(ROOT, ".venv/bin/python3")
  : "python3";
const ledgerOut = execFileSync(pythonBin, ["tests/ledger.py", "--check"], {
  cwd: ROOT,
  encoding: "utf8",
}).trim();
assert.equal(ledgerOut, "ledger: ok", `tests/ledger.py --check failed: ${ledgerOut}`);

// 2. Verify every docs/tasks/T*.md file is indexed in docs/tasks/README.md and has a heading.
const readmeText = fs.readFileSync(DOCS_README_PATH, "utf8");
const tasksMdText = fs.readFileSync(LEDGER_PATH, "utf8");
const archivedFiles = fs
  .readdirSync(DOCS_TASKS_DIR)
  .filter((name) => /^T\d+\.md$/.test(name))
  .sort();
assert.ok(archivedFiles.length > 0, "expected archived task files in docs/tasks/");
for (const file of archivedFiles) {
  const id = file.slice(0, -3);
  const body = fs.readFileSync(path.join(DOCS_TASKS_DIR, file), "utf8");
  assert.match(body, new RegExp(`^#{1,3} ${id}\\b`, "m"), `${file} is missing ${id} heading`);
  if (new RegExp(`^### ${id}\\b`, "m").test(body)) {
    assert.ok(readmeText.includes(`(${file})`), `docs/tasks/README.md is missing link to ${file}`);
  }
}

// 3. Verify recent commits reference valid task IDs in TASKS.md or docs/tasks/Txxx.md.
let checkedCommits = 0;
if (fs.existsSync(path.join(ROOT, ".git"))) {
  const logOut = execFileSync("git", ["log", "-n", "20", "--format=%s"], {
    cwd: ROOT,
    encoding: "utf8",
  });
  const subjects = logOut
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  for (const subject of subjects) {
    if (/^(Merge |Revert |chore(?:\([^)]+\))?:|chore\(deps\)|CI:|TASKS:)/.test(subject)) continue;
    const m = /\b(T\d+)(?:\.\d+)*\b/.exec(subject);
    assert.ok(m, `Recent commit subject is missing a T<num> task prefix: "${subject}"`);
    const parentId = m[1];
    const inDocs = fs.existsSync(path.join(DOCS_TASKS_DIR, `${parentId}.md`));
    const inLedger = new RegExp(`^### ${parentId}\\b`, "m").test(tasksMdText);
    assert.ok(
      inDocs || inLedger,
      `Commit "${subject}" references ${parentId}, which is in neither TASKS.md nor docs/tasks/${parentId}.md`,
    );
    checkedCommits += 1;
  }
}

console.log(
  `task-ledger-check: ok (${archivedFiles.length} archived task files, ${checkedCommits} recent commits verified)`,
);
