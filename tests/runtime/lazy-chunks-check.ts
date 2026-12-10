// tests/runtime/lazy-chunks-check.ts (T912.2.3, T912.3.2):
// Verifies on-demand KaTeX loading (skipped on plain text, loaded on math),
// GPU extension shader chunk dynamic loading, and graceful CPU fallback on chunk fetch failure.
import assert from "node:assert/strict";
import { hasFencedCode, hasMath, isKatexLoaded, renderMathToHtml } from "../../src/page/markdown-enhance.ts";
import { loadExtensionChunk, loadExtensionShaders } from "../../src/runtime/gpu/lazy-extensions.ts";

async function main() {
  // 1. Delimiter detection: plain text must not trigger math/code enhancement or KaTeX load
  assert.equal(hasMath("Hello world, price is $5 and no closing dollar"), false);
  assert.equal(hasFencedCode("Inline `code` only"), false);
  assert.equal(isKatexLoaded(), false, "KaTeX must not be loaded before any math is rendered");

  // 2. Math delimiter triggers on-demand KaTeX load and produces rendered HTML
  assert.equal(hasMath("Einstein wrote $E = mc^2$."), true);
  assert.equal(hasMath("$$\\int_0^1 x^2 dx = \\frac{1}{3}$$"), true);
  const html = await renderMathToHtml("E = mc^2", false);
  assert.equal(isKatexLoaded(), true, "KaTeX must be marked loaded after rendering math");
  assert.ok(html.includes("katex"), "rendered HTML must contain KaTeX markup");

  // 3. GPU extension shaders dynamic chunk loads cleanly on demand
  const extRes = await loadExtensionShaders();
  assert.equal(extRes.ok, true, "extension-shaders dynamic chunk must load cleanly");
  if (extRes.ok) {
    assert.ok(extRes.module.VIT_PATCH_EMBED.includes("@compute"), "ViT shader present in extension chunk");
    assert.ok(extRes.module.MXFP4_MATMUL.includes("@compute"), "MXFP4 shader present in extension chunk");
    assert.ok(extRes.module.MOE_ROUTER_TOPK.includes("@compute"), "MoE shader present in extension chunk");
    assert.ok(extRes.module.KV_Q8_0_ATTN.includes("@compute"), "KV Q8_0 shader present in extension chunk");
  }

  // 4. Dynamic chunk fetch failure returns structured CPU fallback without throwing (T912.2.3)
  const failRes = await loadExtensionChunk("mxfp4", async () => {
    throw new Error("HTTP 404 Not Found: _astro/mxfp4.stale.js");
  });
  assert.equal(failRes.ok, false, "failed dynamic chunk load must return ok=false");
  if (!failRes.ok) {
    assert.equal(failRes.chunk, "mxfp4");
    assert.equal(failRes.fallback, "cpu");
    assert.ok(failRes.reason.includes("404"));
    assert.ok(failRes.userMessage.includes("CPU fallback"));
  }

  console.log("lazy-chunks-check: ok (katex_lazy=verified, ext_shaders_chunk=verified, cpu_fallback_on_404=verified)");
}

await main();
