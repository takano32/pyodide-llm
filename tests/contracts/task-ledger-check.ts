// tests/contracts/task-ledger-check.ts (T896.2, T3154.3.2):
// Verify TASKS.md, banded docs/tasks/index-T*.md, banded docs/changelog/CHANGELOG-T*.md,
// and recent commit task numbering.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const ROOT = process.cwd();
const LEDGER_PATH = path.join(ROOT, "TASKS.md");
const CHANGELOG_PATH = path.join(ROOT, "CHANGELOG.md");
const DOCS_TASKS_DIR = path.join(ROOT, "docs", "tasks");
const DOCS_README_PATH = path.join(DOCS_TASKS_DIR, "README.md");
const DOCS_CHANGELOG_DIR = path.join(ROOT, "docs", "changelog");
const BAND_SIZE = 500;

function bandIndexName(taskNum: number): string {
  const lo = Math.floor((Math.max(1, taskNum) - 1) / BAND_SIZE) * BAND_SIZE + 1;
  const hi = lo + BAND_SIZE - 1;
  const loStr = String(lo).padStart(4, "0");
  const hiStr = String(hi).padStart(4, "0");
  return `index-T${loStr}-T${hiStr}.md`;
}

// 1. Run tests/ledger.py --check to ensure TASKS.md, docs/tasks/README.md, banded
//    index-T*.md files, and banded CHANGELOG archives are in sync and no completed
//    task remains in TASKS.md.
const pythonBin = fs.existsSync(path.join(ROOT, ".venv/bin/python3"))
  ? path.join(ROOT, ".venv/bin/python3")
  : "python3";
const ledgerOut = execFileSync(pythonBin, ["tests/ledger.py", "--check"], {
  cwd: ROOT,
  encoding: "utf8",
}).trim();
assert.equal(ledgerOut, "ledger: ok", `tests/ledger.py --check failed: ${ledgerOut}`);

// 2. Verify docs/tasks/README.md links every banded index-T*.md and every
//    docs/tasks/T*.md file is indexed in its corresponding band and has a heading.
const readmeText = fs.readFileSync(DOCS_README_PATH, "utf8");
const tasksMdText = fs.readFileSync(LEDGER_PATH, "utf8");
const dirEntries = fs.readdirSync(DOCS_TASKS_DIR);
const bandIndexFiles = dirEntries.filter((name) => /^index-T\d+-T\d+\.md$/.test(name)).sort();
assert.ok(bandIndexFiles.length > 0, "expected banded index-T*.md files in docs/tasks/");

const bandTexts = new Map<string, string>();
for (const bandFile of bandIndexFiles) {
  assert.ok(
    readmeText.includes(`(${bandFile})`),
    `docs/tasks/README.md is missing link to banded index ${bandFile}`,
  );
  bandTexts.set(bandFile, fs.readFileSync(path.join(DOCS_TASKS_DIR, bandFile), "utf8"));
}

const archivedFiles = dirEntries.filter((name) => /^T\d+\.md$/.test(name)).sort();
assert.ok(archivedFiles.length > 0, "expected archived task files in docs/tasks/");
for (const file of archivedFiles) {
  const id = file.slice(0, -3);
  const taskNum = Number.parseInt(id.slice(1), 10);
  const body = fs.readFileSync(path.join(DOCS_TASKS_DIR, file), "utf8");
  assert.match(body, new RegExp(`^#{1,3} ${id}\\b`, "m"), `${file} is missing ${id} heading`);
  if (new RegExp(`^### ${id}\\b`, "m").test(body)) {
    const expectedBand = bandIndexName(taskNum);
    const bandText = bandTexts.get(expectedBand);
    assert.ok(bandText !== undefined, `missing banded index file docs/tasks/${expectedBand} for ${file}`);
    assert.ok(
      bandText.includes(`(${file})`),
      `docs/tasks/${expectedBand} is missing link to ${file}`,
    );
  }
}

// 2b. Verify CHANGELOG.md links every banded docs/changelog/CHANGELOG-T*.md archive.
const changelogText = fs.readFileSync(CHANGELOG_PATH, "utf8");
assert.ok(fs.existsSync(DOCS_CHANGELOG_DIR), "expected docs/changelog/ directory");
const changelogBands = fs
  .readdirSync(DOCS_CHANGELOG_DIR)
  .filter((name) => /^CHANGELOG-T\d+-T\d+\.md$/.test(name))
  .sort();
assert.ok(changelogBands.length > 0, "expected banded CHANGELOG-T*.md files in docs/changelog/");
for (const bandFile of changelogBands) {
  assert.ok(
    changelogText.includes(`(docs/changelog/${bandFile})`),
    `CHANGELOG.md is missing link to docs/changelog/${bandFile}`,
  );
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
  `task-ledger-check: ok (${archivedFiles.length} archived task files across ${bandIndexFiles.length} bands, ${changelogBands.length} changelog archives, ${checkedCommits} recent commits verified)`,
);
