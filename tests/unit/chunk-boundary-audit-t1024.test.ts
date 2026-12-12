import { readdirSync, readFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";

describe("T1024: page vs worker vs lazy Shiki chunk boundary audit", () => {
  it("isolates shiki-core strictly behind markdown-enhance and out of initial/worker bundles", () => {
    const astro = readdirSync("dist/_astro");
    const shikiCore = astro.find((f) => /^shiki-core\..*\.js$/.test(f));
    const mainJs = astro.find((f) => /^main\..*\.js$/.test(f));
    const workerJs = astro.find((f) => /^worker\..*\.js$/.test(f));
    const enhanceJs = astro.find((f) => /^markdown-enhance\..*\.js$/.test(f));

    expect(shikiCore).toBeTruthy();
    expect(mainJs).toBeTruthy();
    expect(workerJs).toBeTruthy();
    expect(enhanceJs).toBeTruthy();

    const indexHtml = readFileSync("dist/index.html", "utf8");
    const mainCode = readFileSync(`dist/_astro/${mainJs}`, "utf8");
    const workerCode = readFileSync(`dist/_astro/${workerJs}`, "utf8");
    const enhanceCode = readFileSync(`dist/_astro/${enhanceJs}`, "utf8");

    expect(indexHtml).not.toContain(shikiCore!);
    expect(mainCode).not.toContain(shikiCore!);
    expect(workerCode).not.toContain(shikiCore!);
    expect(enhanceCode).toContain(shikiCore!);

    // Worker must not pull in page-only UI libraries
    expect(workerCode).not.toMatch(/ModelPicker|HistoryDrawer|shiki-|katex/);

    // Initial main entry stays well under 45 kB gzip budget
    const mainGzip = gzipSync(Buffer.from(mainCode)).byteLength;
    expect(mainGzip).toBeLessThan(45 * 1024);
  });
});
