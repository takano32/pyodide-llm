// tests/contracts/t3149-static-hygiene-check.ts (T3149.1.3):
// Continuous static hygiene contract across all sources, kernels, and scripts:
//   1. Zero unapproved type-suppression comments (# type: ignore, @ts-ignore, @ts-expect-error,
//      eslint-disable, biome-ignore, and non-allowlisted # pyright: ignore[...]).
//   2. Zero unapproved eval() / new Function() / document.write() / string-timer sinks.
//   3. Zero innerHTML sinks outside DOMPurify or audited escaping/clearing callsites.
//   4. Full scripts/ + kernels/ Python/TS hygiene and strict pyright/tsc/biome/CSP/buffer gate alignment.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));

const SKIP_DIRS = new Set(["node_modules", "__pycache__", ".git", "dist", ".tmp"]);
const TS_JS_EXTS = new Set([".ts", ".tsx", ".js", ".mjs", ".cjs"]);

function walkFiles(relDir: string, exts: ReadonlySet<string>): string[] {
  const start = path.join(root, relDir);
  if (!fs.existsSync(start)) return [];
  const results: string[] = [];
  const visit = (dir: string) => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (SKIP_DIRS.has(entry.name)) continue;
      const full = path.join(dir, entry.name);
      const rel = path.relative(root, full).replace(/\\/g, "/");
      if (entry.isDirectory()) {
        if (rel === "src/runtime/built") continue;
        visit(full);
      } else if (exts.has(path.extname(entry.name))) {
        results.push(rel);
      }
    }
  };
  visit(start);
  results.sort();
  return results;
}

const pyFiles = [
  ...walkFiles("scripts", new Set([".py"])),
  ...walkFiles("kernels", new Set([".py"])),
  ...walkFiles("src/python", new Set([".py"])),
  ...walkFiles("src/pyodide_llm", new Set([".py"])),
];

const tsFiles = [
  ...walkFiles("scripts", TS_JS_EXTS),
  ...walkFiles("kernels", TS_JS_EXTS),
  ...walkFiles("src", TS_JS_EXTS),
];

assert.ok(pyFiles.length > 0, "expected Python files under scripts/, kernels/, src/python/, src/pyodide_llm/");
assert.ok(tsFiles.length > 0, "expected TS/JS files under scripts/, kernels/, src/");

// 1. Python static hygiene: zero `# type: ignore`, only allowlisted `# pyright: ignore[reportUnnecessaryIsInstance]`,
//    zero unapproved `eval(`, and zero debugger / bare-except antipatterns in scripts/ & kernels/.
const ALLOWED_PYRIGHT_IGNORES = new Set(["reportUnnecessaryIsInstance"]);
const APPROVED_PY_EVAL_FILES = new Set(["src/python/engine/tools_sandbox.py"]);

const pySuppressionViolations: string[] = [];
const pyEvalViolations: string[] = [];
const scriptsKernelsPyViolations: string[] = [];
let approvedPyrightIgnoreCount = 0;

for (const rel of pyFiles) {
  const text = fs.readFileSync(path.join(root, rel), "utf8");
  const lines = text.split("\n");
  let tripleQuote: string | null = null;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const loc = `${rel}:${i + 1}`;
    if (/#\s*type:\s*ignore\b/.test(line)) {
      pySuppressionViolations.push(`${loc}: forbidden '# type: ignore'`);
    }
    const pyrightMatch = /#\s*pyright:\s*ignore(?:\[([^\]]+)\])?/.exec(line);
    if (pyrightMatch) {
      const rawCodes = (pyrightMatch[1] ?? "")
        .split(",")
        .map((c) => c.trim())
        .filter(Boolean);
      if (rawCodes.length === 0 || rawCodes.some((c) => !ALLOWED_PYRIGHT_IGNORES.has(c))) {
        pySuppressionViolations.push(`${loc}: unapproved '# pyright: ignore' (${pyrightMatch[0]})`);
      } else {
        approvedPyrightIgnoreCount += 1;
      }
    }

    // Track multi-line triple-quoted docstrings/strings so docstring prose isn't flagged as eval()
    const codeOnly = line.replace(/#.*$/, "");
    const wasInTriple = tripleQuote !== null;
    if (tripleQuote !== null) {
      if (codeOnly.includes(tripleQuote)) tripleQuote = null;
    } else {
      for (const delim of ['"""', "'''"]) {
        const firstIdx = codeOnly.indexOf(delim);
        if (firstIdx !== -1) {
          const secondIdx = codeOnly.indexOf(delim, firstIdx + 3);
          if (secondIdx === -1) tripleQuote = delim;
          break;
        }
      }
    }
    const trimmed = codeOnly.trim();
    const looksLikeStringLine =
      wasInTriple ||
      trimmed.startsWith('"""') ||
      trimmed.startsWith("'''") ||
      trimmed.startsWith('"') ||
      trimmed.startsWith("'");
    if (!looksLikeStringLine && /\beval\s*\(/.test(codeOnly) && !APPROVED_PY_EVAL_FILES.has(rel)) {
      pyEvalViolations.push(`${loc}: unapproved eval()`);
    }

    if (!wasInTriple && (rel.startsWith("scripts/") || rel.startsWith("kernels/"))) {
      if (/\bbreakpoint\s*\(|\bpdb\.set_trace\s*\(/.test(codeOnly)) {
        scriptsKernelsPyViolations.push(`${loc}: debugger call`);
      }
      if (/^\s*except\s*:/.test(codeOnly)) {
        scriptsKernelsPyViolations.push(`${loc}: bare except: clause`);
      }
    }
  }
}

// Verify the single approved sandbox eval() callsite keeps AST validation + timeout/trace guards
const sandboxSrc = fs.readFileSync(path.join(root, "src/python/engine/tools_sandbox.py"), "utf8");
assert.ok(
  sandboxSrc.includes("sys.settrace(_trace_timeout)") && sandboxSrc.includes("sys.setrecursionlimit("),
  "src/python/engine/tools_sandbox.py must enforce trace timeout and recursion limit around sandbox eval()",
);

assert.deepEqual(pySuppressionViolations, [], `Python type-suppression violations:\n${pySuppressionViolations.join("\n")}`);
assert.deepEqual(pyEvalViolations, [], `Python unapproved eval() violations:\n${pyEvalViolations.join("\n")}`);
assert.deepEqual(
  scriptsKernelsPyViolations,
  [],
  `scripts/ & kernels/ Python hygiene violations:\n${scriptsKernelsPyViolations.join("\n")}`,
);

// 2. TypeScript / JavaScript static hygiene across scripts/, kernels/, src/
//    - Zero @ts-ignore / @ts-expect-error / eslint-disable / biome-ignore (except AssemblyScript `// @ts-ignore: decorator` in kernels/)
//    - Zero eval() / new Function() / document.write() / string-timer calls
//    - Kernels TS hygiene: zero explicit `: any`, zero `debugger`, zero `console.log(`
const tsSuppressionViolations: string[] = [];
const tsDangerousCodeViolations: string[] = [];
const kernelsTsViolations: string[] = [];
let approvedKernelDecoratorIgnores = 0;

for (const rel of tsFiles) {
  const text = fs.readFileSync(path.join(root, rel), "utf8");
  const lines = text.split("\n");
  const isKernel = rel.startsWith("kernels/");

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const loc = `${rel}:${i + 1}`;
    const trimmed = line.trim();

    if (/@ts-ignore\b/.test(line)) {
      if (isKernel && trimmed === "// @ts-ignore: decorator") {
        approvedKernelDecoratorIgnores += 1;
      } else {
        tsSuppressionViolations.push(`${loc}: forbidden @ts-ignore`);
      }
    }
    if (/@ts-expect-error\b/.test(line)) {
      tsSuppressionViolations.push(`${loc}: forbidden @ts-expect-error`);
    }
    if (/\beslint-disable\b/.test(line)) {
      tsSuppressionViolations.push(`${loc}: forbidden eslint-disable`);
    }
    if (/\bbiome-ignore\b/.test(line)) {
      tsSuppressionViolations.push(`${loc}: forbidden biome-ignore`);
    }

    if (/\beval\s*\(/.test(line)) {
      tsDangerousCodeViolations.push(`${loc}: forbidden eval()`);
    }
    if (/\bnew\s+Function\s*\(/.test(line)) {
      tsDangerousCodeViolations.push(`${loc}: forbidden new Function()`);
    }
    if (/\bdocument\.write\s*\(/.test(line)) {
      tsDangerousCodeViolations.push(`${loc}: forbidden document.write()`);
    }
    if (/\b(?:setTimeout|setInterval)\s*\(\s*["'`]/.test(line)) {
      tsDangerousCodeViolations.push(`${loc}: forbidden string-eval timer`);
    }

    if (isKernel) {
      const codeOnly = line.replace(/\/\/.*$/, "");
      if (/:\s*any\b/.test(codeOnly)) {
        kernelsTsViolations.push(`${loc}: explicit ': any' in AssemblyScript kernel`);
      }
      if (/\bdebugger\b/.test(codeOnly)) {
        kernelsTsViolations.push(`${loc}: debugger statement in kernel`);
      }
      if (/\bconsole\.log\s*\(/.test(codeOnly)) {
        kernelsTsViolations.push(`${loc}: console.log() in kernel`);
      }
    }
  }
}

assert.deepEqual(tsSuppressionViolations, [], `TS/JS suppression violations:\n${tsSuppressionViolations.join("\n")}`);
assert.deepEqual(
  tsDangerousCodeViolations,
  [],
  `TS/JS dangerous dynamic code violations:\n${tsDangerousCodeViolations.join("\n")}`,
);
assert.deepEqual(kernelsTsViolations, [], `kernels/ TS hygiene violations:\n${kernelsTsViolations.join("\n")}`);

// 3. innerHTML sink audit across scripts/, kernels/, src/
//    - Zero innerHTML assignments in src/runtime/, scripts/, kernels/
//    - Every non-empty innerHTML assignment in src/page/ or src/benchmark/ must be in an audited file
//      backed by DOMPurify, strict HTML escaping, KaTeX safe options, Shiki highlighter, or static-only markup.
const AUDITED_INNER_HTML_PATTERNS: ReadonlyMap<string, RegExp> = new Map([
  ["src/benchmark/run.ts", /\binnerHTML\s*=\s*rendered\(/],
  ["src/page/asr-panel.ts", /\binnerHTML\s*=\s*\[/],
  ["src/page/code-interpreter.ts", /\binnerHTML\s*=\s*(?:`<span\b[^`]*\$\{escapeHtml\(|renderCodeResultCard\()/],
  [
    "src/page/markdown-enhance.ts",
    /\binnerHTML\s*=\s*(?:loaded\.default\.renderToString\([^)]*KATEX_SAFE_OPTIONS|html\s*;)/,
  ],
  [
    "src/page/rag-panel.ts",
    /\binnerHTML\s*=\s*(?:renderRagCitationPreview|renderRagDocChips|renderRagCitationsCard)\(/,
  ],
  ["src/page/structured-doc.ts", /\binnerHTML\s*=\s*renderComparisonPreview\(/],
]);

const innerHtmlViolations: string[] = [];
let clearedInnerHtmlCount = 0;
let auditedInnerHtmlCount = 0;

for (const rel of tsFiles) {
  const text = fs.readFileSync(path.join(root, rel), "utf8");
  const lines = text.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const codeOnly = line.replace(/\/\/.*$/, "");
    if (!/\.innerHTML\s*=/.test(codeOnly)) continue;
    const loc = `${rel}:${i + 1}`;

    if (rel.startsWith("src/runtime/") || rel.startsWith("scripts/") || rel.startsWith("kernels/")) {
      innerHtmlViolations.push(`${loc}: innerHTML forbidden outside UI layer`);
      continue;
    }

    if (/\.innerHTML\s*=\s*(?:""|'')\s*;?\s*$/.test(codeOnly)) {
      clearedInnerHtmlCount += 1;
      continue;
    }

    const allowedPattern = AUDITED_INNER_HTML_PATTERNS.get(rel);
    if (!allowedPattern || !allowedPattern.test(codeOnly)) {
      innerHtmlViolations.push(`${loc}: unapproved innerHTML sink without DOMPurify/escaping (${codeOnly.trim()})`);
      continue;
    }
    auditedInnerHtmlCount += 1;
  }
}

// Verify DOMPurify policies in markdown.ts and markdown-enhance.ts remain intact
const markdownSrc = fs.readFileSync(path.join(root, "src/page/markdown.ts"), "utf8");
assert.ok(
  markdownSrc.includes('import("dompurify")') &&
    markdownSrc.includes("MARKDOWN_PURIFY_CONFIG") &&
    markdownSrc.includes("FORBID_TAGS") &&
    markdownSrc.includes("FORBID_ATTR"),
  "src/page/markdown.ts must enforce DOMPurify sanitization with FORBID_TAGS/FORBID_ATTR",
);
const markdownEnhanceSrc = fs.readFileSync(path.join(root, "src/page/markdown-enhance.ts"), "utf8");
assert.ok(
  markdownEnhanceSrc.includes('import("dompurify")') && markdownEnhanceSrc.includes("KATEX_SAFE_OPTIONS"),
  "src/page/markdown-enhance.ts must enforce DOMPurify for SVG/Mermaid previews and KATEX_SAFE_OPTIONS for KaTeX",
);
const benchSectionSrc = fs.readFileSync(path.join(root, "src/benchmark/section.ts"), "utf8");
assert.ok(
  benchSectionSrc.includes("const escape =") && benchSectionSrc.includes("escape(text)"),
  "src/benchmark/section.ts rendered() must HTML-escape all text",
);
const asrPanelSrc = fs.readFileSync(path.join(root, "src/page/asr-panel.ts"), "utf8");
const asrTemplateMatch = /root\.innerHTML\s*=\s*\[([\s\S]*?)\]\.join\("\\n"\)/.exec(asrPanelSrc);
assert.ok(asrTemplateMatch, "src/page/asr-panel.ts static template block not found");
assert.equal(
  asrTemplateMatch[1].includes("${"),
  false,
  "src/page/asr-panel.ts root.innerHTML template must contain zero string interpolation",
);

assert.deepEqual(innerHtmlViolations, [], `innerHTML security violations:\n${innerHtmlViolations.join("\n")}`);

// 4. Verify strict configuration alignment (pyproject.toml, biome.json, tests/types.ts, tests/suite/light.sh)
const pyproject = fs.readFileSync(path.join(root, "pyproject.toml"), "utf8");
for (const requiredInclude of ['"src/pyodide_llm"', '"src/python"', '"scripts"', '"kernels/build.py"', '"tests"']) {
  assert.ok(pyproject.includes(requiredInclude), `pyproject.toml [tool.pyright] missing ${requiredInclude}`);
}
assert.ok(pyproject.includes('"kernels/build.py"'), "pyproject.toml must type-check kernels/build.py in strict mode");

const biomeConfig = fs.readFileSync(path.join(root, "biome.json"), "utf8");
for (const requiredRule of ['"noUnusedImports": "error"', '"noDebugger": "error"', '"noVar": "error"', '"useImportType": "error"']) {
  assert.ok(biomeConfig.includes(requiredRule), `biome.json missing ${requiredRule}`);
}

const typesCheck = fs.readFileSync(path.join(root, "tests/types.ts"), "utf8");
assert.ok(typesCheck.includes("export const ANY_MOST = 0;"), "tests/types.ts must keep ANY_MOST = 0");
assert.ok(typesCheck.includes("export const SURE_MOST = 0;"), "tests/types.ts must keep SURE_MOST = 0");
assert.ok(typesCheck.includes("export const CAST_MOST = 0;"), "tests/types.ts must keep CAST_MOST = 0");

const lightSuite = fs.readFileSync(path.join(root, "tests/suite/light.sh"), "utf8");
for (const gate of [
  "tests/contracts/csp-check.ts",
  "tests/contracts/pyodide-buffer-safety-check.ts",
  "tests/contracts/t3149-static-hygiene-check.ts",
]) {
  assert.ok(lightSuite.includes(gate), `tests/suite/light.sh must register ${gate}`);
}

console.log(
  `t3149-static-hygiene-check: ok (${pyFiles.length} py files, ${tsFiles.length} ts/js files; 0 unapproved suppressions [${approvedPyrightIgnoreCount} pyright:reportUnnecessaryIsInstance, ${approvedKernelDecoratorIgnores} kernel decorator]; 0 unapproved eval/Function; ${clearedInnerHtmlCount} cleared + ${auditedInnerHtmlCount} audited innerHTML sinks; pyright/tsc/biome/CSP/buffer gates aligned)`,
);
