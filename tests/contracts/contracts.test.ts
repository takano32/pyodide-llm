import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { describe, expect, it } from "vitest";

const execFileAsync = promisify(execFile);

async function runNodeScript(scriptPath: string): Promise<string> {
  const { stdout, stderr } = await execFileAsync(process.execPath, [scriptPath], {
    cwd: process.cwd(),
    maxBuffer: 10 * 1024 * 1024,
  });
  return `${stdout}${stderr}`;
}

const CONTRACT_SCRIPTS = [
  "tests/contracts/contracts-check.ts",
  "tests/contracts/schemas-check.ts",
  "tests/contracts/coi-js-check.ts",
  "tests/contracts/offline-ux-check.ts",
  "tests/contracts/history-check.ts",
  "tests/contracts/updated-check.ts",
  "tests/contracts/fakes-check.ts",
  "tests/contracts/models-check.ts",
  "tests/contracts/shaders-catalogue-check.ts",
  "tests/contracts/shaders-modules-check.ts",
  "tests/contracts/plan-keys-check.ts",
  "tests/kernels/kernel-registry-check.ts",
  "tests/bench/bench-modules-check.ts",
  "tests/worker/worker-modules-check.ts",
  "scripts/verify_catalog.ts",
  "scripts/validate_wgsl.ts",
  "tests/contracts/validate-wgsl-check.ts",
  "scripts/build_wgsl.ts",
  "tests/contracts/ssot-check.ts",
  "tests/contracts/workspaces-check.ts",
  "tests/contracts/pyodide-optional-check.ts",
  "tests/contracts/native-core-check.ts",
  "tests/contracts/jinja-check.ts",
  "tests/contracts/markdown-enhance-check.ts",
  "tests/contracts/markdown-check.ts",
  "tests/contracts/catalog-check.ts",
  "tests/contracts/cancel-load-check.ts",
  "tests/contracts/picker-meta-check.ts",
  "tests/contracts/picker-ui-check.ts",
  "tests/contracts/hf-links-check.ts",
  "tests/contracts/checkpoint-dtype-check.ts",
  "tests/contracts/native-llama-check.ts",
  "tests/contracts/worker-extensions-check.ts",
  "tests/runtime/extensions-dispatch-check.ts",
  "tests/runtime/expert-cache-tuning-check.ts",
  "tests/gpu/vit-shader-check.ts",
  "tests/contracts/native-worker-boot-check.ts",
  "tests/contracts/bytebpe-tokenizer-check.ts",
  "tests/contracts/native-plan-parity-check.ts",
  "tests/gpu/token-extensions-dispatch-check.ts",
  "tests/runtime/opfs-moe-offload-check.ts",
  "tests/runtime/opfs-quota-eviction-check.ts",
  "tests/kernels/mxfp4-wasm-check.ts",
  "tests/kernels/nextgen-simd-check.ts",
  "tests/kernels/wasm64-regression-check.ts",
  "tests/gpu/gpu-vision-runner-check.ts",
  "tests/gpu/worker-vision-webgpu-check.ts",
  "tests/gpu/video-vision-check.ts",
  "tests/contracts/gguf-reader-check.ts",
  "tests/contracts/stream-writer-check.ts",
  "tests/contracts/native-converter-check.ts",
  "tests/contracts/translate-native-check.ts",
  "tests/contracts/unigram-tokenizer-check.ts",
  "tests/contracts/ui-a11y-check.ts",
  "tests/contracts/error-recovery-check.ts",
  "tests/contracts/mobile-resilience-check.ts",
  "tests/contracts/tool-calling-check.ts",
  "tests/contracts/structured-doc-check.ts",
  "tests/contracts/code-interpreter-check.ts",
  "tests/contracts/rag-panel-check.ts",
  "tests/contracts/decide-live-check.ts",
  "tests/contracts/multitab-check.ts",
  "tests/contracts/opfs-thermal-check.ts",
  "tests/contracts/local-mirror-check.ts",
  "tests/contracts/diagnostics-check.ts",
  "tests/contracts/bench-quick-check.ts",
  "tests/contracts/openai-client-check.ts",
  "tests/contracts/voice-check.ts",
  "tests/contracts/context-meter-check.ts",
  "tests/contracts/compare-check.ts",
  "tests/contracts/checkpoint-transfer-check.ts",
  "tests/contracts/multimodal-ux-check.ts",
  "tests/contracts/i18n-check.ts",
  "tests/contracts/lora-check.ts",
  "tests/contracts/branches-check.ts",
  "tests/contracts/catalog-update-check.ts",
  "tests/bench/nextgen-check.ts",
  "tests/contracts/styles-responsive-check.ts",
  "tests/contracts/audio-input-check.ts",
  "tests/contracts/embed-component-check.ts",
  "tests/contracts/support-report-check.ts",
  "tests/contracts/mla-check.ts",
  "tests/contracts/llama4-check.ts",
  "tests/contracts/rwkv7-check.ts",
  "tests/contracts/asr-panel-check.ts",
  "tests/contracts/task-ledger-check.ts",
] as const;

describe("pure Node/TS contract checks", () => {
  for (const script of CONTRACT_SCRIPTS) {
    it.concurrent(script, async () => {
      const out = await runNodeScript(script);
      expect(out.trim().length).toBeGreaterThan(0);
    });
  }
});
