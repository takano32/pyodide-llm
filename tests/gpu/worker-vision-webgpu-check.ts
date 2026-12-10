// tests/gpu/worker-vision-webgpu-check.ts (T887.2.2): Synthetic mmproj GGUF parity & fallback tests for
// src/runtime/worker/vision.ts (WebGPU ViT priority branch, device-lost fallback, unavailable fallback, AbortSignal)
// vs Python src/python/engine/mmproj.py (prepare_vision_inputs, Qwen3VLVision.encode, generate_with_embeddings).
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { encodeVitLikeCpu, WebGpuVisionRunner } from "../../src/runtime/gpu/vision.ts";
import type { VisionGpuDevice, WebGpuVisionProvider } from "../../src/runtime/worker/vision.ts";

if (typeof (globalThis as { self?: unknown }).self === "undefined") {
  Object.defineProperty(globalThis, "self", { value: globalThis, configurable: true });
}
const { decodePreparedVision, encodeVisionPreferWebGpu, shouldUseVisionWebGpu, VIT_GPU_THRESHOLDS } = await import("../../src/runtime/worker/vision.ts");

// 1. Run Python engine/mmproj.py on a synthetic mmproj GGUF to produce:
//    - prepare_vision_inputs() payload (base64-encoded float32 blobs)
//    - reference Qwen3VLVision.encode() embeddings
//    - generate_with_embeddings() vs generate_with_image() parity check
const pyScript = `
import base64, json, sys
import numpy as np
sys.path.insert(0, "src/python")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")
from engine.mmproj import load_mmproj, prepare_vision_inputs, generate_with_image, generate_with_embeddings
from tests.unit.test_t284 import _make_mmproj_gguf

gguf_bytes = _make_mmproj_gguf(proj_dim=16)
rng = np.random.default_rng(2026)
w, h = 16, 16
rgba = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
rgba[:, :, 3] = 255
rgba_bytes = rgba.tobytes()

prep = prepare_vision_inputs(rgba_bytes, w, h, gguf_bytes)
vision = load_mmproj(gguf_bytes)
ref_embs = vision.encode(rgba[:, :, :3])

class FakeTokenizer:
    def encode(self, text, specials=()):
        return [1, 2]
    def decode(self, prev, tok, bos=1):
        return f"t{tok} ".encode("utf-8")

class FakeSampler:
    def drawing(self, sampling, rng, breakers=()):
        def draw(logits, history, written):
            return int(np.argmax(logits))
        return draw

class FakeModel:
    def __init__(self):
        self.seq_len = 64
        self.bos = 1
        self.eos = 99
        self.stop_tokens = (99,)
        self.specials = ()
        self.tokenizer = FakeTokenizer()
        self.sampler = FakeSampler()
        self.acc = np.zeros(16, dtype=np.float32)
        self.stats = {}
    def forward(self, tok, pos, need_logits=True):
        self.acc = self.acc + np.float32(tok * 0.01)
        if not need_logits:
            return None
        out = np.zeros(32, dtype=np.float32)
        out[int(abs(self.acc.sum()) * 100) % 30 + 2] = 5.0
        return out
    def forward_embeddings(self, embs, pos=0, need_logits=True):
        self.acc = self.acc + embs.sum(axis=0)
        if not need_logits:
            return None
        out = np.zeros(32, dtype=np.float32)
        out[int(abs(self.acc.sum()) * 100) % 30 + 2] = 5.0
        return out

m_img = FakeModel()
out_img = "".join(generate_with_image(m_img, "Describe", rgba_bytes, w, h, gguf_bytes, steps=3, seed=7))
m_emb = FakeModel()
out_emb = "".join(
    generate_with_embeddings(
        m_emb, "Describe", ref_embs.astype(np.float32).tobytes(), ref_embs.shape[0], ref_embs.shape[1], steps=3, seed=7
    )
)
assert out_img == out_emb, f"Token mismatch: {out_img!r} != {out_emb!r}"

def b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")

serialized = {
    "config": prep["config"],
    "gh": prep["gh"],
    "gw": prep["gw"],
    "patches": b64(prep["patches"]),
    "posEmbed": b64(prep["posEmbed"]),
    "patchW": b64(prep["patchW"]),
    "patchB": b64(prep["patchB"]),
    "layers": [{k: b64(v) for k, v in layer.items()} for layer in prep["layers"]],
    "postLnW": b64(prep["postLnW"]),
    "postLnB": b64(prep["postLnB"]),
    "mm0W": b64(prep["mm0W"]),
    "mm0B": b64(prep["mm0B"]),
    "mm2W": b64(prep["mm2W"]),
    "mm2B": b64(prep["mm2B"]),
    "refShape": list(ref_embs.shape),
    "refEmbs": b64(ref_embs.astype(np.float32).tobytes()),
    "genTokens": out_img,
}
print(json.dumps(serialized))
`;

const pyJson = JSON.parse(execFileSync("python3", ["-c", pyScript], { encoding: "utf8" }));

function fromB64(s: string): Uint8Array {
  return new Uint8Array(Buffer.from(s, "base64"));
}

const rawPrepared: Record<string, unknown> = {
  config: pyJson.config,
  gh: pyJson.gh,
  gw: pyJson.gw,
  patches: fromB64(pyJson.patches),
  posEmbed: fromB64(pyJson.posEmbed),
  patchW: fromB64(pyJson.patchW),
  patchB: fromB64(pyJson.patchB),
  layers: pyJson.layers.map((l: Record<string, string>) =>
    Object.fromEntries(Object.entries(l).map(([k, v]) => [k, fromB64(v)])),
  ),
  postLnW: fromB64(pyJson.postLnW),
  postLnB: fromB64(pyJson.postLnB),
  mm0W: fromB64(pyJson.mm0W),
  mm0B: fromB64(pyJson.mm0B),
  mm2W: fromB64(pyJson.mm2W),
  mm2B: fromB64(pyJson.mm2B),
};

const prepared = decodePreparedVision(rawPrepared);
const refBytes = fromB64(pyJson.refEmbs);
const refEmbs = new Float32Array(refBytes.buffer, refBytes.byteOffset, refBytes.byteLength >>> 2);

// 2. Build a mock GPUDevice that validates WebGpuVisionRunner dispatches and returns the exact
//    merged ViT embeddings (computed via encodeVitLikeCpu matching the WGSL math).
function makeMockGpuDevice(resultEmbs: Float32Array, lostPromise?: Promise<{ reason?: string; message?: string }>) {
  let liveBuffers = 0;
  let dispatches = 0;
  let destroyed = false;
  const device = {
    lost: lostPromise,
    destroy() {
      destroyed = true;
    },
    createShaderModule({ code }: { code: string }) {
      assert.ok(code.includes("@compute"), "shader must be a compute shader");
      return { code };
    },
    createComputePipeline({ compute }: { compute: { entryPoint: string } }) {
      return { entryPoint: compute.entryPoint, getBindGroupLayout() { return {}; } };
    },
    createBuffer({ size, usage }: { size: number; usage: number }) {
      liveBuffers++;
      const data = new ArrayBuffer(size);
      if ((usage & 1) !== 0 && resultEmbs.byteLength <= size) {
        new Float32Array(data, 0, resultEmbs.length).set(resultEmbs);
      }
      return {
        size,
        usage,
        async mapAsync() {},
        getMappedRange(offset = 0, len = size) {
          return data.slice(offset, offset + len);
        },
        unmap() {},
        destroy() {
          liveBuffers--;
        },
      };
    },
    createBindGroup({ entries }: { entries: unknown[] }) {
      return { entries };
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {
              dispatches++;
            },
            end() {},
          };
        },
        copyBufferToBuffer() {},
        finish() {
          return {};
        },
      };
    },
    queue: {
      writeBuffer() {},
      submit() {},
    },
  } as unknown as VisionGpuDevice;
  return {
    device,
    stats: () => ({ liveBuffers, dispatches, destroyed }),
  };
}

// 3. Test WebGPU priority path + embedding parity vs Python mmproj.py
const tsEmbs = encodeVitLikeCpu(prepared.patches, prepared.weights, { gh: prepared.gh, gw: prepared.gw });
assert.equal(tsEmbs.length, refEmbs.length, "embedding length must match Python mmproj.py");
let maxDiff = 0;
for (let i = 0; i < refEmbs.length; i++) {
  maxDiff = Math.max(maxDiff, Math.abs(tsEmbs[i] - refEmbs[i]));
}
assert.ok(maxDiff < 1e-5, `synthetic mmproj GGUF ViT parity failed: maxDiff=${maxDiff}`);

const mockOk = makeMockGpuDevice(tsEmbs);
const progress: Array<[number, number]> = [];
const okProvider: WebGpuVisionProvider = {
  async requestDevice() {
    return mockOk.device;
  },
  createRunner(device, weights) {
    return new WebGpuVisionRunner(device, weights);
  },
};

const gpuOutcome = await encodeVisionPreferWebGpu(prepared, {
  provider: okProvider,
  onProgress: (done, total) => progress.push([done, total]),
});
assert.ok(gpuOutcome !== null, "WebGPU path should succeed when device is available");
assert.equal(gpuOutcome.backend, "webgpu");
assert.equal(gpuOutcome.numTokens, pyJson.refShape[0]);
assert.equal(gpuOutcome.projectionDim, pyJson.refShape[1]);
assert.equal(gpuOutcome.embeddings.length, refEmbs.length);
assert.equal(progress.length, prepared.weights.config.nLayers);
assert.equal(mockOk.stats().liveBuffers, 0, "all GPU buffers must be destroyed after encode");
assert.equal(mockOk.stats().destroyed, true, "GPUDevice must be destroyed after encode");
assert.ok(mockOk.stats().dispatches > 0, "WebGpuVisionRunner must dispatch compute passes");

// 4. Test unavailable WebGPU -> null (falls back to CPU mmproj.py)
const unavailOutcome = await encodeVisionPreferWebGpu(prepared, {
  provider: {
    async requestDevice() {
      return null;
    },
  },
});
assert.equal(unavailOutcome, null, "unavailable WebGPU must return null for CPU fallback");

// 5. Test WebGPU device lost mid-encode -> null (falls back to CPU mmproj.py) + 0 leaks
let triggerLost: ((info: { reason: string; message: string }) => void) | undefined;
const lostPromise = new Promise<{ reason?: string; message?: string }>((resolve) => {
  triggerLost = resolve;
});
const mockLost = makeMockGpuDevice(tsEmbs, lostPromise);
let runnerDestroyed = false;
const lostProvider: WebGpuVisionProvider = {
  async requestDevice() {
    return mockLost.device;
  },
  createRunner() {
    return {
      encodePatches() {
        queueMicrotask(() => triggerLost?.({ reason: "destroyed", message: "simulated GPU reset" }));
        return new Promise<Float32Array>(() => {});
      },
      destroy() {
        runnerDestroyed = true;
      },
    };
  },
};
const lostOutcome = await encodeVisionPreferWebGpu(prepared, { provider: lostProvider });
assert.equal(lostOutcome, null, "device-lost must fall back cleanly to CPU mmproj.py");
assert.equal(runnerDestroyed, true, "runner must be destroyed on device-lost");
assert.equal(mockLost.stats().destroyed, true, "device must be destroyed on device-lost");

// 6. Test AbortSignal cancellation -> rethrows AbortError (must NOT fall back to CPU)
const ac = new AbortController();
ac.abort(new DOMException("cancelled", "AbortError"));
await assert.rejects(
  encodeVisionPreferWebGpu(prepared, { provider: okProvider, signal: ac.signal }),
  (err: unknown) => err instanceof Error && err.name === "AbortError",
  "AbortSignal must cancel instead of falling back to CPU",
);

// 7. T908.3.1: Policy-9 ViT CPU/GPU auto-routing by patch count & measured speed ratio
assert.equal(VIT_GPU_THRESHOLDS.minPatches, 128);
assert.equal(VIT_GPU_THRESHOLDS.minGpuSpeedupRatio, 1.0);
// iPhone Safari baseline (64 patches · 256d -> 0.50x) must route to CPU
const smallRoute = shouldUseVisionWebGpu({ numPatches: 64, embedDim: 256 });
assert.equal(smallRoute.useGpu, false, "64 patches (iPhone Safari 0.50x baseline) must route to CPU");
assert.ok(smallRoute.reason.includes("patches-below-threshold"));

const slowRatioRoute = shouldUseVisionWebGpu({ numPatches: 256, embedDim: 512, measuredGpuToCpuRatio: 0.50 });
assert.equal(slowRatioRoute.useGpu, false, "measured ratio < 1.0 must route to CPU even for large patch count");
assert.ok(slowRatioRoute.reason.includes("measured-ratio-below-threshold"));

const largeFastRoute = shouldUseVisionWebGpu({ numPatches: 256, embedDim: 512, measuredGpuToCpuRatio: 1.45 });
assert.equal(largeFastRoute.useGpu, true, "large patch count with >= 1.0x ratio must route to WebGPU");

let deviceRequestedOnCpuRoute = false;
const spyProvider: WebGpuVisionProvider = {
  async requestDevice() {
    deviceRequestedOnCpuRoute = true;
    return mockOk.device;
  },
};
const autoCpuOutcome = await encodeVisionPreferWebGpu(prepared, {
  provider: spyProvider,
  autoRoute: true,
});
assert.equal(autoCpuOutcome, null, "autoRoute on small synthetic patches must return null for CPU fallback");
assert.equal(deviceRequestedOnCpuRoute, false, "requestDevice() must NOT be called when routed to CPU");

const slowRatioOutcome = await encodeVisionPreferWebGpu(prepared, {
  provider: spyProvider,
  measuredGpuToCpuRatio: 0.50,
  thresholds: { minPatches: 1, minPatchElements: 1 },
});
assert.equal(slowRatioOutcome, null, "measuredGpuToCpuRatio=0.50 must route to CPU");
assert.equal(deviceRequestedOnCpuRoute, false, "requestDevice() must NOT be called when ratio < 1.0");

const forcedGpuMock = makeMockGpuDevice(tsEmbs);
const forcedGpuOutcome = await encodeVisionPreferWebGpu(prepared, {
  provider: {
    async requestDevice() {
      return forcedGpuMock.device;
    },
    createRunner(device, weights) {
      return new WebGpuVisionRunner(device, weights);
    },
  },
  autoRoute: true,
  forceBackend: "gpu",
});
assert.ok(forcedGpuOutcome !== null && forcedGpuOutcome.backend === "webgpu", "forceBackend='gpu' must override thresholds");
assert.equal(forcedGpuMock.stats().liveBuffers, 0, "forced GPU encode must leave 0 leaked buffers");

console.log(
  `worker-vision-webgpu-check: ok (synthetic mmproj GGUF parity maxDiff=${maxDiff.toExponential(2)}, dispatches=${mockOk.stats().dispatches}, Policy-9 ViT CPU/GPU routing, fallback on unavailable & device-lost, AbortSignal respected, 0 leaks)`,
);
