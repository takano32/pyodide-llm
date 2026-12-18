// tests/contracts/csp-check.ts (T2801):
// Enforces strict Content-Security-Policy across source and built HTML entrypoints,
// forbids inline scripts / inline event handlers, and blocks unsafe dynamic code patterns in src/page/.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));
const ENTRY_HTMLS = ["index.html", "benchmark/index.html", "decide/index.html"];

function parseDirectives(csp: string): Map<string, string> {
  const map = new Map<string, string>();
  for (const raw of csp.split(";")) {
    const part = raw.trim();
    if (!part) continue;
    const space = part.search(/\s/);
    if (space === -1) map.set(part.toLowerCase(), "");
    else map.set(part.slice(0, space).toLowerCase(), part.slice(space + 1).trim());
  }
  return map;
}

function checkHtml(rel: string) {
  const full = path.join(root, rel);
  const html = fs.readFileSync(full, "utf8");
  const match = /http-equiv="Content-Security-Policy"\s+content="([^"]+)"/.exec(html);
  assert.ok(match, `${rel}: missing Content-Security-Policy meta tag`);
  const dirs = parseDirectives(match[1]);

  assert.equal(dirs.get("default-src"), "'self'", `${rel}: default-src must be 'self'`);
  assert.equal(dirs.get("object-src"), "'none'", `${rel}: object-src must be 'none'`);
  assert.equal(dirs.get("base-uri"), "'self'", `${rel}: base-uri must be 'self'`);
  assert.equal(dirs.get("form-action"), "'self'", `${rel}: form-action must be 'self'`);

  const scriptSrc = dirs.get("script-src") ?? "";
  assert.ok(scriptSrc.includes("'self'"), `${rel}: script-src must allow 'self'`);
  assert.ok(scriptSrc.includes("'wasm-unsafe-eval'"), `${rel}: script-src must allow 'wasm-unsafe-eval' for Pyodide WASM`);
  for (const bad of ["'unsafe-inline'", "'unsafe-eval'", "*", "http:", "data:"]) {
    assert.ok(!scriptSrc.includes(bad), `${rel}: script-src must forbid ${bad}`);
  }

  const workerSrc = dirs.get("worker-src") ?? "";
  assert.ok(workerSrc.includes("'self'") && workerSrc.includes("blob:"), `${rel}: worker-src must allow 'self' and blob:`);

  const connectSrc = dirs.get("connect-src") ?? "";
  assert.ok(connectSrc.includes("'self'"), `${rel}: connect-src must include 'self'`);
  assert.ok(!connectSrc.includes("http:") && !/\s\*(?:\s|$)/.test(connectSrc), `${rel}: connect-src must not allow insecure http: or bare *`);

  // Forbid inline <script> blocks without src=
  for (const tag of html.matchAll(/<script\b([^>]*)>/gi)) {
    const attrs = tag[1] ?? "";
    assert.ok(/\bsrc\s*=/i.test(attrs), `${rel}: inline <script> without src= violates strict script-src`);
  }

  // Forbid inline HTML event handler attributes (onclick=, onerror=, onload=, ...)
  const inlineHandler = /\s(on(?:click|load|error|input|change|submit|focus|blur|mouseover|keydown|keyup))\s*=/i.exec(html);
  assert.equal(inlineHandler, null, `${rel}: inline event handler ${inlineHandler?.[0]} violates strict CSP`);
}

let checkedHtml = 0;
for (const rel of ENTRY_HTMLS) {
  checkHtml(rel);
  checkedHtml += 1;
  const distRel = path.posix.join("dist", rel);
  if (fs.existsSync(path.join(root, distRel))) {
    checkHtml(distRel);
    checkedHtml += 1;
  }
}

// Verify all TypeScript/TSX sources under src/ (excluding generated src/runtime/built/) contain no
// eval(), new Function(), document.write(), or string-eval setTimeout/setInterval calls (T3148.1.3)
const srcDir = path.join(root, "src");
let checkedSrcFiles = 0;
const walk = (dir: string) => {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (path.relative(srcDir, full).replace(/\\/g, "/") === "runtime/built") continue;
      walk(full);
    } else if (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx")) {
      checkedSrcFiles += 1;
      const body = fs.readFileSync(full, "utf8");
      const rel = path.relative(root, full).replace(/\\/g, "/");
      assert.equal(/\beval\s*\(/.test(body), false, `${rel}: eval() violates strict CSP`);
      assert.equal(/\bnew\s+Function\s*\(/.test(body), false, `${rel}: new Function() violates strict CSP`);
      assert.equal(/\bdocument\.write\s*\(/.test(body), false, `${rel}: document.write() violates strict CSP`);
      assert.equal(
        /\b(?:setTimeout|setInterval)\s*\(\s*["'`]/.test(body),
        false,
        `${rel}: string-based setTimeout/setInterval violates strict CSP`,
      );
    }
  }
};
walk(srcDir);

// Verify dev/preview/dist servers consistently send strict COOP/COEP/CORP isolation headers (T3148.1.3)
const viteConfig = fs.readFileSync(path.join(root, "vite.config.ts"), "utf8");
for (const section of ["server", "preview"] as const) {
  const blockMatch = new RegExp(`${section}:\\s*\\{[\\s\\S]*?headers:\\s*\\{([\\s\\S]*?)\\}`).exec(viteConfig);
  assert.ok(blockMatch, `vite.config.ts: missing ${section}.headers COOP/COEP/CORP block`);
  const headersBlock = blockMatch[1];
  assert.ok(headersBlock.includes('"Cross-Origin-Opener-Policy": "same-origin"'), `vite.config.ts ${section}.headers missing COOP same-origin`);
  assert.ok(headersBlock.includes('"Cross-Origin-Embedder-Policy": "require-corp"'), `vite.config.ts ${section}.headers missing COEP require-corp`);
  assert.ok(headersBlock.includes('"Cross-Origin-Resource-Policy": "same-origin"'), `vite.config.ts ${section}.headers missing CORP same-origin`);
}
const serveDist = fs.readFileSync(path.join(root, "scripts", "serve_dist.py"), "utf8");
assert.ok(serveDist.includes('("Cross-Origin-Opener-Policy", "same-origin")'), "scripts/serve_dist.py missing COOP same-origin");
assert.ok(serveDist.includes('("Cross-Origin-Embedder-Policy", "require-corp")'), "scripts/serve_dist.py missing COEP require-corp");
assert.ok(serveDist.includes('("Cross-Origin-Resource-Policy", "same-origin")'), "scripts/serve_dist.py missing CORP same-origin");

console.log(`csp-check: ok (${checkedHtml} HTML entrypoints, ${checkedSrcFiles} src modules, 0 inline scripts/handlers, 0 eval/Function/document.write, COOP/COEP/CORP verified)`);
