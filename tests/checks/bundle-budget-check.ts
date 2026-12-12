// tests/checks/bundle-budget-check.ts (T912.3.1, T912.3.3, T2094):
// Verifies dist-check Rules 1-12, initial index.html lazy-chunk isolation (no katex/shiki/marked/gpu/shaders
// or lazy UI panels in initial preloads), JS/CSS chunk size budgets, and Slow 4G (1.6 Mbps / 150ms RTT)
// critical-path TTI < 2.0s hard gate.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { gzipSync } from "node:zlib";
import { distSaid, keysSaid } from "./dist-check.ts";
import { treeOf } from "../tree.ts";

const FORBIDDEN_INITIAL = [
  "katex",
  "shiki-",
  "marked",
  "purify",
  "markdown-enhance",
  "gpu",
  "shaders",
  "forward",
  "kept",
  "vision",
  "extensions-chunk",
  "ModelPicker",
  "checkpoint-transfer",
  "diagnostics",
  "rag-panel",
  "support-report",
  "opfs-repair",
];

// Slow 4G reference profile: 1.6 Mbps (200,000 B/s), 150ms RTT, TTI budget < 2000ms (T2094)
const SLOW_4G_BYTES_PER_SEC = 200_000;
const SLOW_4G_RTT_MS = 150;
const SLOW_4G_TTI_BUDGET_MS = 2000;
const INITIAL_CSS_GZ_BUDGET_BYTES = 25 * 1024;

function sizeOf(dist: string, prefix: string): { file: string; raw: number; gz: number } | null {
  const astro = path.join(dist, "_astro");
  const match = fs
    .readdirSync(astro)
    .find((name) => new RegExp(`^${prefix}\\.[\\w-]{6,}\\.js$`).test(name));
  if (!match) return null;
  const buf = fs.readFileSync(path.join(astro, match));
  return { file: match, raw: buf.byteLength, gz: gzipSync(buf).byteLength };
}

async function main() {
  const tree = treeOf();
  const dist = path.join(tree.root, "dist");

  // 1. Run dist-check Rules 1-12
  const first = distSaid(dist, tree);
  const keys = await keysSaid(dist, tree);
  assert.deepEqual([...first.said, ...keys.said], [], "dist-check rules failed");

  // 2. Verify index.html initial scripts, modulepreloads, and stylesheets isolate lazy chunks
  const htmlBuf = fs.readFileSync(path.join(dist, "index.html"));
  const html = htmlBuf.toString("utf8");
  const htmlGz = gzipSync(htmlBuf).byteLength;
  const refs = [...html.matchAll(/(?:src|href)="([^"]+)"/g)].map((m) => m[1] ?? "");
  const initialJs = [...new Set(refs.filter((r) => r.includes("/_astro/") && r.endsWith(".js")))];
  const initialCss = [...new Set(refs.filter((r) => r.includes("/_astro/") && r.endsWith(".css")))];
  assert.ok(initialJs.length > 0, "index.html must reference initial JS chunks");
  assert.ok(initialCss.length > 0, "index.html must reference initial CSS chunks");
  for (const ref of [...initialJs, ...initialCss]) {
    const base = path.basename(ref);
    for (const forbidden of FORBIDDEN_INITIAL) {
      assert.ok(
        !base.startsWith(forbidden),
        `index.html eagerly loads lazy chunk ${base} (matched ${forbidden})`,
      );
    }
  }

  // 3. Measure initial critical-path JS + CSS payload & verify Slow 4G TTI < 2.0s gate (T2094)
  let initialJsRaw = 0;
  let initialJsGz = 0;
  for (const ref of initialJs) {
    const filePath = path.join(dist, "_astro", path.basename(ref));
    const buf = fs.readFileSync(filePath);
    initialJsRaw += buf.byteLength;
    initialJsGz += gzipSync(buf).byteLength;
  }

  let initialCssRaw = 0;
  let initialCssGz = 0;
  for (const ref of initialCss) {
    const filePath = path.join(dist, "_astro", path.basename(ref));
    const buf = fs.readFileSync(filePath);
    initialCssRaw += buf.byteLength;
    initialCssGz += gzipSync(buf).byteLength;
  }

  const tracked = ["main", "wake", "katex", "markdown-enhance", "gpu", "shaders", "vision"];
  const report: string[] = [];
  for (const name of tracked) {
    const info = sizeOf(dist, name);
    if (info) {
      report.push(`${name}=${(info.raw / 1024).toFixed(1)}kB(${(info.gz / 1024).toFixed(1)}kB gz)`);
    }
  }

  // Budget guards (prevent regressions)
  const mainInfo = sizeOf(dist, "main");
  const wakeInfo = sizeOf(dist, "wake");
  assert.ok(mainInfo && mainInfo.gz < 45 * 1024, `main.js gzip budget exceeded: ${mainInfo?.gz}`);
  if (wakeInfo) assert.ok(wakeInfo.gz < 70 * 1024, `wake.js gzip budget exceeded: ${wakeInfo?.gz}`);
  assert.ok(
    initialCssGz < INITIAL_CSS_GZ_BUDGET_BYTES,
    `initial CSS gzip budget exceeded: ${(initialCssGz / 1024).toFixed(1)}kB >= 25kB`,
  );

  // Slow 4G critical-path TTI estimate:
  // 2x RTT (HTML + critical JS/CSS fetch) + transfer (HTML + JS + CSS gz @ 1.6 Mbps) + mobile JS parse/eval (~0.5ms/kB raw)
  const criticalGz = htmlGz + initialJsGz + initialCssGz;
  const slow4gTransferMs = (criticalGz / SLOW_4G_BYTES_PER_SEC) * 1000 + SLOW_4G_RTT_MS * 2;
  const parseEvalMs = (initialJsRaw / 1024) * 0.5;
  const slow4gTtiMs = slow4gTransferMs + parseEvalMs;
  assert.ok(
    slow4gTtiMs < SLOW_4G_TTI_BUDGET_MS,
    `Slow 4G critical-path TTI estimate ${slow4gTtiMs.toFixed(0)}ms exceeds ${SLOW_4G_TTI_BUDGET_MS}ms budget (critical_gz=${(criticalGz / 1024).toFixed(1)}kB, js_raw=${(initialJsRaw / 1024).toFixed(1)}kB)`,
  );

  const katexInfo = sizeOf(dist, "katex");
  const deferredGz = katexInfo?.gz ?? 0;
  const slow4gSavedByLazyKatexMs = (deferredGz / SLOW_4G_BYTES_PER_SEC) * 1000;

  console.log(
    `bundle-budget-check: ok (initial_js=${initialJs.length} files ${(initialJsRaw / 1024).toFixed(1)}kB raw/${(initialJsGz / 1024).toFixed(1)}kB gz, initial_css=${initialCss.length} files ${(initialCssRaw / 1024).toFixed(1)}kB raw/${(initialCssGz / 1024).toFixed(1)}kB gz, slow4g_tti=${slow4gTtiMs.toFixed(0)}ms < ${SLOW_4G_TTI_BUDGET_MS}ms, katex_deferred_savings=${slow4gSavedByLazyKatexMs.toFixed(0)}ms | ${report.join(", ")})`,
  );
}

await main();
