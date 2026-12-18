// .github/workflows: the rule of T262, held by a test (the review of T262: it was a sentence in AGENTS.md). A job that waits on a
// stuck download holds a runner until GitHub's limit of 360 minutes (run 36902097346 of gpu-prompt.yml stayed in the apt of
// `npx playwright-core install --with-deps` for 120 minutes and never began the tests), so
//   - every job has a timeout-minutes of its own;
//   - every step that installs a browser or runs apt has a timeout-minutes of its own, and where it runs apt (apt-get, or
//     playwright's --with-deps, which does) the time-outs of tests/scripts/apt-timeouts.sh are set first: in the step before the first
//     apt, or in an earlier step of the job.
// Node alone, no YAML library: the workflows are read by their indentation (jobs two spaces in, their keys four, a step's
// "- " six, its keys eight), which is how GitHub's own files are written. The checks are run on made-up files first, so that a
// check that sees nothing cannot pass.
//
// T335's review: and every `run:` of the workflows is read by bash -n. A comment with an apostrophe ("the original's") inside the
// single-quoted node script of gguf.yml's plan closed the shell's quote (T233), and every dispatch with candidates= or listed=
// failed in the plan job; nothing in the repository read the file as a shell script.
//
//   node tests/checks/workflows-check.ts
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";

const APT = /\bapt(-get)?\s+(-\S+\s+)*(install|update|upgrade)\b|--with-deps|install-deps/;
const BROWSER = /playwright(-core)? install\b/;
const SETTINGS = "apt-timeouts.sh";

/** the problems of one workflow file's text, as lines of words */
export function problems(name: string, text: string) {
  const out: string[] = [];
  const lines = text.split("\n");
  const start = lines.findIndex((line: string) => /^jobs:\s*$/.test(line));
  if (start < 0) return out;  // a file with no jobs (there is none)
  // jobs: the keys at two spaces; a job runs to the next one
  const heads: number[] = [];
  for (let i = start + 1; i < lines.length; i++) if (/^  [A-Za-z0-9_-]+:\s*$/.test(lines[i])) heads.push(i);
  heads.forEach((head, k) => {
    const job = lines[head].trim().slice(0, -1);
    const body = lines.slice(head + 1, k + 1 < heads.length ? heads[k + 1] : lines.length);
    const keys = body.filter((line: string) => /^    [A-Za-z-]+:/.test(line));
    if (!keys.some((line: string) => /^    timeout-minutes:\s*\S/.test(line))) out.push(`${name}: job ${job} has no timeout-minutes (GitHub's 360)`);
    // steps: "      - " at six spaces; a step runs to the next one
    const at = body.map((line: string, i: number) => (/^      - /.test(line) ? i : -1)).filter((i: number) => i >= 0);
    let configured = false;
    at.forEach((first: number, s: number) => {
      const step = body.slice(first, s + 1 < at.length ? at[s + 1] : body.length);
      const code = step.filter((line: string) => !/^\s*#/.test(line)).join("\n");  // (a comment may say apt)
      const label = (step[0].match(/name:\s*(.*)$/) ?? [])[1] ?? step[0].trim();
      const scrubbed = code.replaceAll(SETTINGS, "SETTINGS");  // (its own name has "apt" in it)
      const apt = APT.test(scrubbed), browser = BROWSER.test(scrubbed);
      const before = configured;
      if (code.includes(SETTINGS)) configured = true;
      if (!apt && !browser) return;
      if (!step.some((line: string) => /^        timeout-minutes:\s*\S/.test(line) || /^      - timeout-minutes:\s*\S/.test(line))) {
        out.push(`${name}: job ${job}, step "${label}" installs without a timeout-minutes of its own`);
      }
      if (apt) {
        const set = code.includes(SETTINGS) && code.indexOf(SETTINGS) < code.search(APT) || before;
        if (!set) out.push(`${name}: job ${job}, step "${label}" runs apt before ${SETTINGS} has set its time-outs`);
      }
    });
  });
  return out;
}

/** the `run:` scripts of one workflow file's text (a block `run: |` and a one-line plain `run: …`), with GitHub's ${{ }} replaced */
export function scripts(text: string) {
  const lines = text.split("\n"), found: { line: number; code: string }[] = [];
  for (let i = 0; i < lines.length; i++) {
    const head = lines[i].match(/^(\s*)(?:- )?run:\s*(.*)$/);
    if (!head) continue;
    const [, indent, rest] = head, depth = indent.length + (lines[i].trim().startsWith("- ") ? 2 : 0);
    if (/^[|>][-+]?\s*(#.*)?$/.test(rest)) {
      const body: string[] = [];
      for (let j = i + 1; j < lines.length && (lines[j].trim() === "" || lines[j].search(/\S/) > depth); j++) body.push(lines[j]);
      const margin = Math.min(...body.filter((line) => line.trim()).map((line) => line.search(/\S/)));
      found.push({ line: i + 1, code: body.map((line) => line.slice(margin)).join("\n") });
    } else if (rest && !/^["']/.test(rest)) found.push({ line: i + 1, code: rest });
  }
  return found.map(({ line, code }) => ({ line, code: code.replace(/\$\{\{.*?\}\}/gs, "X") }));
}

/** the scripts bash -n refuses */
export function shellProblems(name: string, text: string) {
  return scripts(text).flatMap(({ line, code }) => {
    const parsed = spawnSync("bash", ["-n"], { input: code, encoding: "utf8" });
    return parsed.status === 0 ? [] : [`${name}: the run: at line ${line} is not a shell script: ${(parsed.stderr || "").trim().split("\n")[0]}`];
  });
}

// ---- the check on made-up files: what it must say, and what it must not
const GOOD = `name: x
jobs:
  one:
    runs-on: ubuntu-latest
    timeout-minutes: 30
    steps:
      - name: Checkout
        uses: actions/checkout@v7
      # a comment that says apt-get install and --with-deps changes nothing
      - name: Install
        timeout-minutes: 20
        run: |
          bash tests/scripts/apt-timeouts.sh
          npm ci
          npx playwright-core install --with-deps chromium
      - name: Again, set up by the step before
        timeout-minutes: 20
        run: npx playwright-core install --with-deps firefox
  two:
    timeout-minutes: \${{ fromJSON(inputs.minutes || '90') }}
    steps:
      - name: Tests
        run: npm test
`;
assert.deepEqual(problems("good.yml", GOOD), []);
const without = (pattern: string | RegExp) => GOOD.replace(pattern, "");
const has = (text: string, part: string) => problems("bad.yml", text).some((line) => line.includes(part));
assert.ok(has(without("    timeout-minutes: 30\n"), "job one has no timeout-minutes"), "a job without a limit");
assert.ok(has(GOOD.replace("    timeout-minutes: ${{ fromJSON(inputs.minutes || '90') }}\n", ""), "job two has no timeout-minutes"), "the other job without one");
assert.ok(has(GOOD.replace("        timeout-minutes: 20\n        run: |", "        run: |"), 'step "Install" installs without a timeout-minutes'), "an install without a step limit");
assert.ok(has(without("          bash tests/scripts/apt-timeouts.sh\n"), 'step "Install" runs apt before'), "apt without the time-outs set");
assert.ok(has(GOOD.replace("          bash tests/scripts/apt-timeouts.sh\n          npm ci\n          npx playwright-core install --with-deps chromium",
  "          npx playwright-core install --with-deps chromium\n          bash tests/scripts/apt-timeouts.sh"), 'step "Install" runs apt before'), "the time-outs set after the apt");
assert.ok(has(GOOD.replace("Again, set up by the step before\n        timeout-minutes: 20", "Again, set up by the step before"), 'step "Again, set up by the step before" installs without'),
  "the second install without a step limit");
// a browser installed without apt (Windows, macOS: no --with-deps) still needs the step's own limit
const BROWSER_ONLY = GOOD.replace("npx playwright-core install --with-deps firefox", "npx playwright-core install firefox").replace("Again, set up by the step before\n        timeout-minutes: 20", "Again, set up by the step before");
assert.ok(has(BROWSER_ONLY, 'step "Again, set up by the step before" installs without'), "a browser alone needs the limit too");

// a script that bash -n reads, and one with a stray apostrophe in a single-quoted node script (what gguf.yml had)
const SHELL = `jobs:
  one:
    steps:
      - name: Plan
        run: |
          node -e '
            // the script
            console.log("a");
          ' >> "$OUT"
          echo \${{ inputs.x }}
`;
assert.equal(scripts(SHELL).length, 1, "a block script is found");
assert.deepEqual(shellProblems("good.yml", SHELL), []);
assert.equal(shellProblems("bad.yml", SHELL.replace("// the script", "// not the original's")).length, 1, "an apostrophe that closes the quote");
assert.equal(scripts("      - run: npm ci\n      - name: x\n        run: echo hi\n").length, 2, "one-line scripts are found");

// ---- the real files
const directory = new URL("../../.github/workflows/", import.meta.url);
const ymls = (fs.readdirSync(directory) as string[]).filter((file: string) => file.endsWith(".yml"));
const found = ymls.flatMap((file: string) => problems(file, fs.readFileSync(new URL(file, directory), "utf8")));
assert.deepEqual(found, [], `the workflows break T262's rule:\n${found.join("\n")}`);
// T384 (its review): the suite's `node` goes through tests/lib/limited.ts, and the deploy's limit for one test is under the job's
// own (a test that stood still was cut by the job before limited.ts could say where, the second time: run 38055812702)
const suite = fs.readFileSync(new URL("../suite.sh", import.meta.url), "utf8") + "\n" + fs.readFileSync(new URL("../suite/runner.sh", import.meta.url), "utf8");
export const limitedBy = (text: string) => /^node\(\) \{[^]*?\n\}/m.exec(text)?.[0].includes('tests/lib/limited.ts "${TEST_LIMIT:-') ?? false;
assert.ok(limitedBy(suite), "tests/suite.sh's node() does not run the tests through tests/lib/limited.ts with TEST_LIMIT");
assert.ok(!limitedBy(suite.replaceAll("tests/lib/limited.ts", "")), "the check of the suite's limit sees nothing");
const deploy = fs.readFileSync(new URL("deploy.yml", directory), "utf8");
const testLimit = Number(/TEST_LIMIT:\s*(\d+)/.exec(deploy)?.[1]);
const jobMinutes = Number(/^    timeout-minutes:\s*(\d+)/m.exec(deploy)?.[1]);
assert.ok(testLimit > 0 && jobMinutes > 0 && testLimit < jobMinutes * 60, `the deploy's TEST_LIMIT (${testLimit} s) is not under its first job's timeout-minutes (${jobMinutes})`);
const refused = ymls.flatMap((file: string) => shellProblems(file, fs.readFileSync(new URL(file, directory), "utf8")));
assert.deepEqual(refused, [], `bash -n refuses:\n${refused.join("\n")}`);
const missingPerms = ymls.filter((file: string) => !/^permissions:/m.test(fs.readFileSync(new URL(file, directory), "utf8")));
assert.deepEqual(missingPerms, [], `workflows missing top-level permissions: ${missingPerms.join(", ")}`);

// T918.2.3 & T918.3.1: every workflow reports to GITHUB_STEP_SUMMARY, and deploy.yml/tests.yml keep full test & cache coverage
const missingSummary = ymls.filter((file: string) => !fs.readFileSync(new URL(file, directory), "utf8").includes("GITHUB_STEP_SUMMARY"));
assert.deepEqual(missingSummary, [], `workflows missing GITHUB_STEP_SUMMARY output: ${missingSummary.join(", ")}`);
const testsYml = fs.readFileSync(new URL("tests.yml", directory), "utf8");
for (const [name, content] of [["deploy.yml", deploy], ["tests.yml", testsYml]] as const) {
  for (const required of ["tests/suite.sh", "npm run build", "dist-check.ts", "actions/cache@v4", "src/runtime/built", "public/models"]) {
    assert.ok(content.includes(required), `${name} is missing required coverage/cache entry: ${required}`);
  }
}
assert.ok(testsYml.includes("--strict-naga"), "tests.yml is missing strict naga WGSL validation");

// T918.3.2: verify deploy.yml paths-ignore skips docs/ledger-only pushes and triggers on src/kernels/workflow edits
const ignoreMatch = deploy.match(/paths-ignore:\n((?:\s+-\s+.*\n)+)/);
assert.ok(ignoreMatch, "deploy.yml must define push paths-ignore");
const ignorePatterns = ignoreMatch[1]
  .split("\n")
  .map((line) => line.trim())
  .filter((line) => line.startsWith("- "))
  .map((line) => line.slice(2).trim().replace(/^['"]|['"]$/g, ""));

const globToRegExp = (pattern: string): RegExp => {
  const escaped = pattern.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*\*/g, "::DOUBLESTAR::").replace(/\*/g, "[^/]*").replace(/::DOUBLESTAR::/g, ".*");
  return new RegExp(`^${escaped}$`);
};
const ignoreRegexes = ignorePatterns.map(globToRegExp);
const shouldTriggerDeploy = (changedFiles: string[]) => changedFiles.some((f) => !ignoreRegexes.some((re) => re.test(f)));

assert.equal(shouldTriggerDeploy(["README.md"]), false, "root markdown change should be ignored by deploy.yml");
assert.equal(shouldTriggerDeploy(["TASKS.md", "docs/tasks/T918.md"]), false, "docs/ledger-only push should be ignored by deploy.yml");
assert.equal(shouldTriggerDeploy(["docs/python-api.md", "LICENSE", ".gitignore"]), false, "docs/meta-only push should be ignored by deploy.yml");
assert.equal(shouldTriggerDeploy(["src/page/main.ts"]), true, "src change must trigger deploy.yml");
assert.equal(shouldTriggerDeploy(["src/python/engine/grammar.py"]), true, "Python engine change must trigger deploy.yml");
assert.equal(shouldTriggerDeploy(["kernels/simdkernel.ts"]), true, "kernel change must trigger deploy.yml");
assert.equal(shouldTriggerDeploy([".github/workflows/deploy.yml"]), true, "workflow change must trigger deploy.yml");
assert.equal(shouldTriggerDeploy(["README.md", "src/page/decide.tsx"]), true, "mixed docs+src push must trigger deploy.yml");

// T1383: deploy.yml & tests.yml share identical models-v3 cache key and emit warm-cache <240s budget monitoring
const modelsKeyOf = (text: string) => text.match(/key:\s*(models-v3-\S+)/)?.[1] ?? "";
const deployModelsKey = modelsKeyOf(deploy);
const testsModelsKey = modelsKeyOf(testsYml);
assert.ok(deployModelsKey.startsWith("models-v3-"), "deploy.yml must define models-v3- cache key");
assert.equal(deployModelsKey, testsModelsKey, "deploy.yml and tests.yml must share the exact same models-v3- cache key");
for (const [name, content] of [["deploy.yml", deploy], ["tests.yml", testsYml]] as const) {
  for (const marker of ["STEP_PREP_S", "STEP_TESTS_S", "240", "warm", "cold"]) {
    assert.ok(content.includes(marker), `${name} is missing T1383 timing/cache-budget marker: ${marker}`);
  }
}

// T1384: tests.yml caches .tmp/naga binary, validates cached binary health, and retries crates.io install on miss
for (const marker of ["id: naga-cache", "path: .tmp/naga", "key: naga-cli-", ".tmp/naga/bin/naga --version", "for attempt in 1 2 3"]) {
  assert.ok(testsYml.includes(marker), `tests.yml is missing T1384 naga cache/retry marker: ${marker}`);
}

// T1388: least-privilege permissions allowlist, <=180m timeout ceiling, and retry helper audit across all 15 workflows
const EXPECTED_WORKFLOWS = [
  "bench.yml", "browsers.yml", "catalog-links.yml", "coi.yml", "deploy.yml",
  "draft.yml", "fetch.yml", "gguf.yml", "gpu-prompt.yml", "models.yml",
  "preview.yml", "quant-quality.yml", "slow.yml", "tests.yml", "threads.yml",
];
assert.deepEqual([...ymls].sort(), EXPECTED_WORKFLOWS, "workflow inventory changed; update T1388 least-privilege audit");
const ALLOWED_WRITE_SCOPES: Record<string, readonly string[]> = {
  "catalog-links.yml": ["issues"],
  "deploy.yml": ["pages", "id-token", "actions"],
};
for (const file of ymls) {
  const text = fs.readFileSync(new URL(file, directory), "utf8");
  assert.ok(!/permissions:\s*write-all\b/.test(text), `${file}: forbidden permissions: write-all`);
  const allowed = ALLOWED_WRITE_SCOPES[file] ?? [];
  for (const [, scope] of text.matchAll(/^\s+([a-z-]+):\s*write\b/gm)) {
    assert.ok(allowed.includes(scope), `${file}: unapproved write permission '${scope}: write' (allowed: ${allowed.join(", ") || "none"})`);
  }
  for (const [, mins] of text.matchAll(/^    timeout-minutes:\s*(\d+)\s*$/gm)) {
    const val = Number(mins);
    assert.ok(val > 0 && val <= 180, `${file}: job timeout-minutes=${val} must be in 1..180`);
  }
}
const retryHelper = fs.readFileSync(new URL("../scripts/retry.sh", import.meta.url), "utf8");
assert.equal(spawnSync("bash", ["-n"], { input: retryHelper, encoding: "utf8" }).status, 0, "tests/scripts/retry.sh must pass bash -n");

// T1389: deploy.yml exports main_bundle, verifies live HTTP 200 + bundle hash after Pages deploy, and keeps T652 again retry job
for (const marker of ["main_bundle:", "Verify live HTTP 200 and latest bundle hash", 'grep -qF "$MAIN_BUNDLE"', "  again:"]) {
  assert.ok(deploy.includes(marker), `deploy.yml is missing T1389 deploy smoke/retry marker: ${marker}`);
}

// T3148.1.2: unified cache keys (kernels, models-v3, npm-modules) between deploy.yml & tests.yml,
// isolated sdk-wheel-smoke venv with DeprecationWarning as error, and 4-way sharded format_check cache
const keyOf = (text: string, prefix: string) => text.match(new RegExp(`key:\\s*(${prefix}[^\\n]+)`))?.[1]?.trim() ?? "";
for (const prefix of ["kernels-", "models-v3-", "npm-modules-"]) {
  const dk = keyOf(deploy, prefix);
  const tk = keyOf(testsYml, prefix);
  assert.ok(dk.startsWith(prefix), `deploy.yml must define ${prefix} cache key`);
  assert.equal(dk, tk, `deploy.yml and tests.yml must share identical ${prefix} cache key`);
}
for (const marker of [
  "python3 -m venv --clear .venv-wheel-smoke",
  "PYTHONNOUSERSITE: '1'",
  'cd "$(mktemp -d)"',
  "-W error::DeprecationWarning",
  "id: format-check-cache",
  "path: .tmp/format-check",
  "shard: ['1/4', '2/4', '3/4', '4/4']",
]) {
  assert.ok(testsYml.includes(marker), `tests.yml is missing T3148.1.2 marker: ${marker}`);
}

// T3149.1.1: cross-workflow least-privilege, credential isolation, concurrency, and unified cache key invariants
export function checkoutProblems(name: string, text: string) {
  const out: string[] = [];
  const lines = text.split("\n");
  for (let i = 0; i < lines.length; i++) {
    if (!/^\s*(?:-\s+)?uses:\s*actions\/checkout@/.test(lines[i])) continue;
    const stepIndent = lines[i].search(/\S/);
    let hasPersistFalse = false;
    for (let j = i + 1; j < lines.length; j++) {
      const line = lines[j];
      if (!line.trim() || /^\s*#/.test(line)) continue;
      const ind = line.search(/\S/);
      if (ind < stepIndent || /^\s{6}- /.test(line) || /^\s{2}[A-Za-z0-9_-]+:\s*$/.test(line)) break;
      if (/^\s+persist-credentials:\s*false\s*$/.test(line)) {
        hasPersistFalse = true;
        break;
      }
    }
    if (!hasPersistFalse) {
      out.push(`${name}: actions/checkout at line ${i + 1} must set persist-credentials: false`);
    }
  }
  return out;
}

// Synthetic self-checks for T3149.1.1 (checkout isolation & write-scope regex)
assert.deepEqual(
  checkoutProblems("good.yml", "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@v7\n        with:\n          persist-credentials: false\n"),
  [],
);
assert.equal(
  checkoutProblems("bad.yml", "jobs:\n  a:\n    steps:\n      - uses: actions/checkout@v7\n      - run: echo hi\n").length,
  1,
  "checkout without persist-credentials: false must be flagged",
);
assert.ok(/permissions:\s*write-all\b/.test("permissions: write-all\n"), "write-all regex must use word boundary");
assert.ok(/^\s+([a-z-]+):\s*write\b/m.test("  contents: write\n"), "write-scope regex must use word boundary");

const canonicalKernelsKey = keyOf(deploy, "kernels-");
const canonicalModelsKey = keyOf(deploy, "models-v3-");
const canonicalNpmKey = keyOf(deploy, "npm-modules-");
const CANONICAL_PW_PREFIX = "playwright-${{ runner.os }}-${{ runner.arch }}-${{ steps.pw-version.outputs.version }}-";

const EXPECTED_KERNELS_CACHE_WFS = ["bench.yml", "deploy.yml", "draft.yml", "gpu-prompt.yml", "preview.yml", "tests.yml", "threads.yml"];
const EXPECTED_MODELS_CACHE_WFS = ["deploy.yml", "gpu-prompt.yml", "tests.yml"];
const EXPECTED_NPM_CACHE_WFS = [
  "bench.yml",
  "browsers.yml",
  "coi.yml",
  "deploy.yml",
  "fetch.yml",
  "gpu-prompt.yml",
  "models.yml",
  "preview.yml",
  "tests.yml",
];
const EXPECTED_PW_CACHE_WFS = [
  "bench.yml",
  "browsers.yml",
  "coi.yml",
  "fetch.yml",
  "gpu-prompt.yml",
  "models.yml",
  "preview.yml",
  "slow.yml",
  "tests.yml",
];

const checkoutIssues: string[] = [];
for (const file of ymls) {
  const text = fs.readFileSync(new URL(file, directory), "utf8");
  checkoutIssues.push(...checkoutProblems(file, text));
  assert.ok(/^concurrency:\n(?:  [a-z-]+:.*\n)+/m.test(text), `${file}: missing top-level concurrency block`);
  assert.ok(/^  group:\s*\S/m.test(text) && /^  cancel-in-progress:\s*\S/m.test(text), `${file}: concurrency must define group and cancel-in-progress`);

  // Every cache key of a shared prefix across all 15 workflows must match deploy.yml's canonical key verbatim
  for (const [, key] of text.matchAll(/^\s+key:\s*(kernels-[^\n]+)/gm)) {
    assert.equal(key.trim(), canonicalKernelsKey, `${file}: kernels cache key diverged from deploy.yml`);
  }
  for (const [, key] of text.matchAll(/^\s+key:\s*(models-v3-[^\n]+)/gm)) {
    assert.equal(key.trim(), canonicalModelsKey, `${file}: models-v3 cache key diverged from deploy.yml`);
  }
  for (const [, key] of text.matchAll(/^\s+key:\s*(npm-modules-[^\n]+)/gm)) {
    assert.equal(key.trim(), canonicalNpmKey, `${file}: npm-modules cache key diverged from deploy.yml`);
  }
  for (const [, key] of text.matchAll(/^\s+key:\s*(playwright-[^\n]+)/gm)) {
    assert.ok(key.trim().startsWith(CANONICAL_PW_PREFIX), `${file}: playwright cache key "${key}" must start with "${CANONICAL_PW_PREFIX}"`);
  }
}
assert.deepEqual(checkoutIssues, [], `workflows missing persist-credentials: false:\n${checkoutIssues.join("\n")}`);

for (const file of EXPECTED_KERNELS_CACHE_WFS) {
  const text = fs.readFileSync(new URL(file, directory), "utf8");
  assert.ok(text.includes(`key: ${canonicalKernelsKey}`), `${file}: must use canonical kernels cache key`);
}
for (const file of EXPECTED_MODELS_CACHE_WFS) {
  const text = fs.readFileSync(new URL(file, directory), "utf8");
  assert.ok(text.includes(`key: ${canonicalModelsKey}`), `${file}: must use canonical models-v3 cache key`);
}
for (const file of EXPECTED_NPM_CACHE_WFS) {
  const text = fs.readFileSync(new URL(file, directory), "utf8");
  assert.ok(text.includes(`key: ${canonicalNpmKey}`), `${file}: must use canonical npm-modules cache key`);
}
for (const file of EXPECTED_PW_CACHE_WFS) {
  const text = fs.readFileSync(new URL(file, directory), "utf8");
  assert.ok(text.includes(`key: ${CANONICAL_PW_PREFIX}`), `${file}: must use canonical playwright cache key prefix`);
}

// Least-privilege job scoping in tests.yml: top-level contents: read only, join job has permissions: {}
assert.ok(/^permissions:\n  contents: read\n\nconcurrency:/m.test(testsYml), "tests.yml top-level permissions must be contents: read only");
assert.ok(testsYml.includes("  join:\n    name: Tests (join)\n    permissions: {}"), "tests.yml join job must declare empty permissions: {}");

console.log(`ok (${ymls.length} workflows)`);
