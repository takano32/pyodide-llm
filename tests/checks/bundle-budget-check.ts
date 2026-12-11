// tests/checks/bundle-budget-check.ts (T912.3.1, T912.3.3):
// Verifies dist-check Rules 1-12, initial index.html lazy-chunk isolation (no katex/shiki/marked/gpu/shaders
// in initial preloads), chunk size budgets, and Slow 4G (1.6 Mbps / 150ms RTT) transfer TTI estimate.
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
];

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

  // 2. Verify index.html initial scripts & modulepreloads do not eagerly load heavy/lazy chunks
  const html = fs.readFileSync(path.join(dist, "index.html"), "utf8");
  const refs = [...html.matchAll(/(?:src|href)="([^"]+)"/g)].map((m) => m[1] ?? "");
  const initialJs = refs.filter((r) => r.includes("/_astro/") && r.endsWith(".js"));
  assert.ok(initialJs.length > 0, "index.html must reference initial JS chunks");
  for (const ref of initialJs) {
    const base = path.basename(ref);
    for (const forbidden of FORBIDDEN_INITIAL) {
      assert.ok(
        !base.startsWith(forbidden),
        `index.html eagerly preloads lazy chunk ${base} (matched ${forbidden})`,
      );
    }
  }

  // 3. Measure initial JS payload vs deferred lazy chunks & estimate Slow 4G transfer time (1.6 Mbps = 200 KB/s)
  let initialRaw = 0;
  let initialGz = 0;
  for (const ref of initialJs) {
    const filePath = path.join(dist, "_astro", path.basename(ref));
    const buf = fs.readFileSync(filePath);
    initialRaw += buf.byteLength;
    initialGz += gzipSync(buf).byteLength;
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
  if (wakeInfo) assert.ok(wakeInfo.gz < 70 * 1024, `wake.js gzip budget exceeded: ${wakeInfo.gz}`);

  // Slow 4G: 1.6 Mbps (200,000 B/s) + 150ms RTT
  const slow4gInitialMs = (initialGz / 200_000) * 1000 + 150;
  const katexInfo = sizeOf(dist, "katex");
  const deferredGz = (katexInfo?.gz ?? 0);
  const slow4gSavedByLazyKatexMs = (deferredGz / 200_000) * 1000;

  console.log(
    `bundle-budget-check: ok (initial_js=${initialJs.length} files, ${(initialRaw / 1024).toFixed(1)}kB raw / ${(initialGz / 1024).toFixed(1)}kB gz, slow4g_tti_transfer=${slow4gInitialMs.toFixed(0)}ms, katex_deferred_savings=${slow4gSavedByLazyKatexMs.toFixed(0)}ms | ${report.join(", ")})`,
  );
}

await main();
