import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { gzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";

describe("T2987: Production bundle budget verification (main.js / WASM / Python ZIP)", () => {
  const astroDir = "dist/_astro";
  const files = readdirSync(astroDir);

  it("keeps main.js gzip size strictly <= 45 kB", () => {
    const mainJs = files.find((f) => /^main\.[^.]+\.js$/.test(f));
    expect(mainJs, "built main.*.js not found in dist/_astro").toBeDefined();
    if (!mainJs) return;
    const raw = readFileSync(join(astroDir, mainJs));
    const gzBytes = gzipSync(raw, { level: 9 }).byteLength;
    expect(gzBytes).toBeLessThanOrEqual(45 * 1024);
  });

  it("keeps all WASM kernels and Python archives within budget", () => {
    const wasms = files.filter((f) => f.endsWith(".wasm"));
    expect(wasms.length).toBeGreaterThanOrEqual(16);
    for (const w of wasms) {
      const gzBytes = gzipSync(readFileSync(join(astroDir, w)), { level: 9 }).byteLength;
      expect(gzBytes, `${w} gzip exceeds 64 KiB`).toBeLessThanOrEqual(64 * 1024);
    }

    const engineZip = files.find((f) => /^engine\.[^.]+\.zip$/.test(f));
    const converterZip = files.find((f) => /^converter\.[^.]+\.zip$/.test(f));
    expect(engineZip).toBeDefined();
    expect(converterZip).toBeDefined();
    if (engineZip) {
      expect(statSync(join(astroDir, engineZip)).size).toBeLessThanOrEqual(512 * 1024);
    }
    if (converterZip) {
      expect(statSync(join(astroDir, converterZip)).size).toBeLessThanOrEqual(512 * 1024);
    }
  });
});
