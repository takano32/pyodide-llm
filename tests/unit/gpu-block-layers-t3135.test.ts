import { describe, expect, it, vi } from "vitest";
import type { Started, Vectors } from "../../src/runtime/contracts/gpu/protocol.ts";
import type { TensorName } from "../../src/runtime/contracts/plan.ts";
import { buildLayerBindings, stageBlockInputs, stateIn } from "../../src/runtime/gpu/block-layers.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";
import type { Tiled } from "../../src/runtime/gpu/forms.ts";
import type { Binding, KindBlock, State } from "../../src/runtime/gpu/kinds.ts";
import type { MatrixOn } from "../../src/runtime/gpu/weights.ts";

interface WriteRecord {
  buffer: GPUBuffer;
  offset: number;
  bytes: Uint8Array;
}

interface BindRecord {
  layout: GPUBindGroupLayout;
  entries: GPUBindGroupEntry[];
}

function createFakeBuffer(label: string, size = 1024, usage = 0): GPUBuffer {
  const buf: GPUBuffer = {
    __brand: "GPUBuffer",
    label,
    size,
    usage,
    mapState: "unmapped",
    mapAsync: async () => {},
    getMappedRange: () => new ArrayBuffer(size),
    unmap: () => {},
    destroy: () => {},
  };
  return buf;
}

function createFakeBindGroupLayout(label: string): GPUBindGroupLayout {
  return { __brand: "GPUBindGroupLayout", label };
}

function createFakeBindGroup(label: string): GPUBindGroup {
  return { __brand: "GPUBindGroup", label };
}

function createFakePipeline(label: string): GPUComputePipeline {
  const layout = createFakeBindGroupLayout(`${label}-layout`);
  return {
    __brand: "GPUComputePipeline",
    label,
    getBindGroupLayout: () => layout,
  };
}

function createFakeLimits(): GPUSupportedLimits {
  return {
    __brand: "GPUSupportedLimits",
    maxTextureDimension1D: 8192,
    maxTextureDimension2D: 8192,
    maxTextureDimension3D: 2048,
    maxTextureArrayLayers: 256,
    maxBindGroups: 4,
    maxBindGroupsPlusVertexBuffers: 24,
    maxBindingsPerBindGroup: 1000,
    maxDynamicUniformBuffersPerPipelineLayout: 8,
    maxDynamicStorageBuffersPerPipelineLayout: 4,
    maxSampledTexturesPerShaderStage: 16,
    maxSamplersPerShaderStage: 16,
    maxStorageBuffersPerShaderStage: 8,
    maxStorageTexturesPerShaderStage: 4,
    maxUniformBuffersPerShaderStage: 12,
    maxUniformBufferBindingSize: 65536,
    maxStorageBufferBindingSize: 134217728,
    minUniformBufferOffsetAlignment: 256,
    minStorageBufferOffsetAlignment: 256,
    maxVertexBuffers: 8,
    maxBufferSize: 268435456,
    maxVertexAttributes: 16,
    maxVertexBufferArrayStride: 2048,
    maxInterStageShaderVariables: 16,
    maxColorAttachments: 8,
    maxColorAttachmentBytesPerSample: 32,
    maxComputeWorkgroupStorageSize: 16384,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupSizeY: 256,
    maxComputeWorkgroupSizeZ: 64,
    maxComputeWorkgroupsPerDimension: 65535,
  };
}

function toUint8Copy(data: GPUAllowSharedBufferSource, dataOffset = 0, size?: number): Uint8Array {
  if (data instanceof ArrayBuffer || (typeof SharedArrayBuffer !== "undefined" && data instanceof SharedArrayBuffer)) {
    const len = size ?? data.byteLength - dataOffset;
    return new Uint8Array(data, dataOffset, len).slice();
  }
  const elemSize = data instanceof Uint8Array || data instanceof Int8Array ? 1
    : data instanceof Uint16Array || data instanceof Int16Array ? 2
      : data instanceof Uint32Array || data instanceof Int32Array || data instanceof Float32Array ? 4
        : data instanceof Float64Array ? 8 : 1;
  const byteStart = data.byteOffset + dataOffset * elemSize;
  const byteLen = size !== undefined ? size * elemSize : data.byteLength - dataOffset * elemSize;
  return new Uint8Array(data.buffer, byteStart, byteLen).slice();
}

function createFakeDevice() {
  const writes: WriteRecord[] = [];
  const bindCalls: BindRecord[] = [];
  const createdBuffers: GPUBuffer[] = [];
  const limits = createFakeLimits();
  const features: GPUSupportedFeatures = new Set<string>();
  const lost = new Promise<GPUDeviceLostInfo>(() => {});
  const adapterInfo: GPUAdapterInfo = {
    __brand: "GPUAdapterInfo",
    vendor: "test",
    architecture: "test",
    device: "test",
    description: "test",
    subgroupMinSize: 4,
    subgroupMaxSize: 32,
    isFallbackAdapter: false,
  };

  const queue: GPUQueue = {
    __brand: "GPUQueue",
    label: "queue",
    submit: () => {},
    onSubmittedWorkDone: async () => {},
    writeBuffer: (buffer, bufferOffset, data, dataOffset, size) => {
      writes.push({ buffer, offset: bufferOffset, bytes: toUint8Copy(data, dataOffset, size) });
    },
    writeTexture: () => {},
    copyExternalImageToTexture: () => {},
  };

  const unimplemented = (name: string) => () => {
    throw new Error(`unexpected GPUDevice.${name} call`);
  };

  const device: GPUDevice = {
    __brand: "GPUDevice",
    label: "fake-device",
    features,
    limits,
    adapterInfo,
    queue,
    lost,
    onuncapturederror: null,
    destroy: () => {},
    createBuffer: (desc) => {
      const b = createFakeBuffer(desc.label ?? `buf-${createdBuffers.length}`, desc.size, desc.usage);
      createdBuffers.push(b);
      return b;
    },
    createBindGroup: (desc) => {
      bindCalls.push({ layout: desc.layout, entries: [...desc.entries] });
      return createFakeBindGroup(`bg-${bindCalls.length}`);
    },
    createBindGroupLayout: () => createFakeBindGroupLayout("bgl"),
    createPipelineLayout: unimplemented("createPipelineLayout"),
    createTexture: unimplemented("createTexture"),
    createSampler: unimplemented("createSampler"),
    importExternalTexture: unimplemented("importExternalTexture"),
    createShaderModule: unimplemented("createShaderModule"),
    createComputePipeline: unimplemented("createComputePipeline"),
    createRenderPipeline: unimplemented("createRenderPipeline"),
    createComputePipelineAsync: unimplemented("createComputePipelineAsync"),
    createRenderPipelineAsync: unimplemented("createRenderPipelineAsync"),
    createCommandEncoder: unimplemented("createCommandEncoder"),
    createRenderBundleEncoder: unimplemented("createRenderBundleEncoder"),
    createQuerySet: unimplemented("createQuerySet"),
    pushErrorScope: () => {},
    popErrorScope: async () => null,
    addEventListener: () => {},
    removeEventListener: () => {},
    dispatchEvent: () => true,
  };

  const adapter: GPUAdapter = {
    __brand: "GPUAdapter",
    features,
    limits,
    info: adapterInfo,
    requestDevice: async () => device,
  };

  return { device, adapter, writes, bindCalls, createdBuffers };
}

function createFakeCommandEncoder() {
  const cleared: GPUBuffer[] = [];
  const unimplemented = (name: string) => () => {
    throw new Error(`unexpected GPUCommandEncoder.${name} call`);
  };
  const encoder: GPUCommandEncoder = {
    __brand: "GPUCommandEncoder",
    label: "encoder",
    beginRenderPass: unimplemented("beginRenderPass"),
    beginComputePass: unimplemented("beginComputePass"),
    copyBufferToBuffer: () => {},
    copyBufferToTexture: () => {},
    copyTextureToBuffer: () => {},
    copyTextureToTexture: () => {},
    clearBuffer: (buffer) => {
      cleared.push(buffer);
    },
    resolveQuerySet: () => {},
    finish: () => ({ __brand: "GPUCommandBuffer", label: "cb" }),
    pushDebugGroup: () => {},
    popDebugGroup: () => {},
    insertDebugMarker: () => {},
  };
  return { encoder, cleared };
}

function makeMatrix(name: string, rows: number, n: number, layerCount: number): MatrixOn {
  const layers: [GPUBuffer, GPUBuffer | null, "int8"][] = Array.from({ length: layerCount }, (_, l) => [
    createFakeBuffer(`${name}-val-${l}`, rows * n),
    createFakeBuffer(`${name}-scl-${l}`, rows * 4),
    "int8",
  ]);
  return {
    rows,
    n,
    packing: "int8",
    pieces: [{ first: 0, rows, layers }],
  };
}

interface BuildHarnessOptions {
  blockLayers?: number;
  layerNorm?: boolean;
  withBiases?: boolean;
  withW3?: boolean;
  withPostNorms?: boolean;
  withPerLayer?: boolean;
  withLayerScale?: boolean;
  direct?: boolean;
  turned?: number;
  withLocal?: boolean;
  states?: State[];
  kinds?: Started["kinds"];
  places?: number[];
  withForm?: boolean;
  withVectors?: boolean;
  missingKind?: boolean;
}

function createModelHarness(opts: BuildHarnessOptions = {}) {
  const { device, adapter, writes, bindCalls } = createFakeDevice();
  const blockLayers = opts.blockLayers ?? 2;
  const dim = 32;
  const hidden = 64;
  const batch = 4;
  const headSize = 16;
  const kvHeads = 2;
  const defaultKind: Started["kinds"][number] = "attention";
  const kinds = opts.kinds ?? Array.from({ length: blockLayers }, () => defaultKind);
  const places = opts.places ?? Array.from({ length: blockLayers }, (_, i) => i);

  const memory = new WebAssembly.Memory({ initial: 2 }); // 128 KiB
  const rowsAddr = 256;
  const cosAddr = 4096;
  const sinAddr = 8192;
  const localCosAddr = 12288;
  const localSinAddr = 16384;
  const perLayerInputsAddr = 20480;
  const stagingAddr = 32768;

  const planVectors: Vectors = {
    attention: { at: 0, size: dim },
    ffn: { at: 0, size: dim },
    ...(opts.layerNorm ? { attentionBias: { at: 0, size: dim }, ffnBias: { at: 0, size: dim } } : {}),
    ...(opts.withBiases ? { b1: { at: 0, size: hidden }, b2: { at: 0, size: dim } } : {}),
    ...(opts.withPostNorms ? { attentionPost: { at: 0, size: dim }, ffnPost: { at: 0, size: dim } } : {}),
    ...(opts.withPerLayer ? { plePost: { at: 0, size: dim } } : {}),
    ...(opts.withLayerScale ? { layerScale: { at: 0, size: 1 } } : {}),
  };

  const plan: Started = {
    convolution: null,
    linear: null,
    dim,
    hidden,
    layers: blockLayers,
    heads: 2,
    kvHeads,
    headSize,
    turned: opts.turned ?? headSize,
    seqLen: 32,
    kvStart: 16,
    eps: 1e-5,
    layerNorm: opts.layerNorm ?? false,
    parallel: false,
    activation: "silu",
    windows: Array.from({ length: blockLayers }, () => 0),
    local: opts.withLocal ? [0] : [],
    localCos: localCosAddr,
    localSin: localSinAddr,
    kinds,
    places,
    rotated: null,
    shapes: Array.from({ length: blockLayers }, (_, l) => ({
      head: headSize,
      kvHeads,
      wide: false,
      stack: l,
      kept: l,
      reads: l,
      double: false,
      turned: opts.turned ?? headSize,
    })),
    blockLayers,
    valueNorm: false,
    perLayer: opts.withPerLayer ? { width: 8, inputs: perLayerInputsAddr } : null,
    batch,
    matrices: {
      wo: { rows: dim, n: dim, packing: "int8", layers: Array.from({ length: blockLayers }, () => [0, 0]) },
      w1: { rows: hidden, n: dim, packing: "int8", layers: Array.from({ length: blockLayers }, () => [0, 0]) },
      w2: { rows: dim, n: hidden, packing: "int8", layers: Array.from({ length: blockLayers }, () => [0, 0]) },
      ...(opts.withW3 !== false ? { w3: { rows: hidden, n: dim, packing: "int8", layers: Array.from({ length: blockLayers }, () => [0, 0]) } } : {}),
      ...(opts.withPerLayer
        ? {
            per_layer_projection: { rows: blockLayers * 8, n: dim, packing: "int8", layers: [[0, 0]] },
            ple_gate: { rows: 8, n: dim, packing: "int8", layers: Array.from({ length: blockLayers }, () => [0, 0]) },
            ple_proj: { rows: dim, n: 8, packing: "int8", layers: Array.from({ length: blockLayers }, () => [0, 0]) },
          }
        : {}),
    },
    codebooks: 0,
    vectors: planVectors,
    rows: rowsAddr,
    tokens: null,
    cos: cosAddr,
    sin: sinAddr,
    staging: stagingAddr,
    force: {},
    remembered: undefined,
    direct: opts.direct ?? false,
    words: { done: 0, failed: 1, beat: 2, wanted: 3 },
  };

  const gpuVectors: Record<keyof Vectors, GPUBuffer> = {
    attention: createFakeBuffer("vec-attention"),
    ffn: createFakeBuffer("vec-ffn"),
    attentionBias: opts.layerNorm ? createFakeBuffer("vec-attn-bias") : createFakeBuffer("unused-attn-bias"),
    ffnBias: opts.layerNorm ? createFakeBuffer("vec-ffn-bias") : createFakeBuffer("unused-ffn-bias"),
    b1: createFakeBuffer("vec-b1"),
    b2: createFakeBuffer("vec-b2"),
    bq: createFakeBuffer("vec-bq"),
    bk: createFakeBuffer("vec-bk"),
    bv: createFakeBuffer("vec-bv"),
    bo: createFakeBuffer("vec-bo"),
    qNorm: createFakeBuffer("vec-qnorm"),
    kNorm: createFakeBuffer("vec-knorm"),
    qNormWide: createFakeBuffer("vec-qnorm-wide"),
    kNormWide: createFakeBuffer("vec-knorm-wide"),
    attentionPost: createFakeBuffer("vec-attn-post"),
    ffnPost: createFakeBuffer("vec-ffn-post"),
    perLayerNorm: createFakeBuffer("vec-ple-norm"),
    plePost: createFakeBuffer("vec-ple-post"),
    layerScale: createFakeBuffer("vec-layer-scale"),
    conv: createFakeBuffer("vec-conv"),
    linConv: createFakeBuffer("vec-lin-conv"),
    linA: createFakeBuffer("vec-lin-a"),
    linDt: createFakeBuffer("vec-lin-dt"),
    linNorm: createFakeBuffer("vec-lin-norm"),
    attnSinks: createFakeBuffer("vec-attn-sinks"),
  };

  // Strip optional vector buffers when disabled so `V[name]` is falsy as in production
  const activeVectors: Model["weights"]["vectors"] =
    opts.withVectors === false
      ? null
      : {
          attention: gpuVectors.attention,
          ffn: gpuVectors.ffn,
          ...(opts.layerNorm ? { attentionBias: gpuVectors.attentionBias, ffnBias: gpuVectors.ffnBias } : {}),
          ...(opts.withBiases ? { b1: gpuVectors.b1, b2: gpuVectors.b2 } : {}),
          ...(opts.withPostNorms ? { attentionPost: gpuVectors.attentionPost, ffnPost: gpuVectors.ffnPost } : {}),
          ...(opts.withPerLayer ? { plePost: gpuVectors.plePost } : {}),
          ...(opts.withLayerScale ? { layerScale: gpuVectors.layerScale } : {}),
        };

  const matrices: Partial<Record<TensorName, MatrixOn>> = {
    wo: makeMatrix("wo", dim, dim, blockLayers),
    w1: makeMatrix("w1", hidden, dim, blockLayers),
    w2: makeMatrix("w2", dim, hidden, blockLayers),
    ...(opts.withW3 !== false ? { w3: makeMatrix("w3", hidden, dim, blockLayers) } : {}),
    ...(opts.withPerLayer
      ? {
          per_layer_projection: makeMatrix("per_layer_projection", blockLayers * 8, dim, 1),
          ple_gate: makeMatrix("ple_gate", 8, dim, blockLayers),
          ple_proj: makeMatrix("ple_proj", dim, 8, blockLayers),
        }
      : {}),
  };

  const bindingCalls: Binding[] = [];
  const stepFn = () => false;
  const kindBlock: KindBlock = {
    states: opts.states ?? [],
    layer: (binding) => {
      bindingCalls.push(binding);
      // Exercise `out` callback once per layer to verify post-norm vs direct-add routing
      binding.out("wo", createFakeBuffer(`attn-in-${binding.l}`));
      return stepFn;
    },
    tokens: async () => ({ step: () => [] }),
    first: () => ({
      copies: () => {},
      then: async () => ({ o: new Float64Array(0), wrong: null }),
    }),
  };

  const form: Tiled = {
    name: "test-tiled",
    code: () => "",
    tile: { rows: 16, tokens: 16 },
    packed: false,
    half: false,
    ternary: false,
    pipeline: createFakePipeline("tiled-main"),
    blockPipelines: {},
  };

  const quantizePipe = createFakePipeline("quantize");
  const dummyQuant = { pipeline: quantizePipe, group: createFakeBindGroup("q-bg"), x: 1 };

  const xBuf = createFakeBuffer("x", batch * dim * 4);
  const xbBuf = createFakeBuffer("xb", batch * dim * 4);
  const gateBuf = createFakeBuffer("gate", batch * hidden * 4);
  const upBuf = opts.withW3 !== false ? createFakeBuffer("up", batch * hidden * 4) : null;
  const ffnInBuf = createFakeBuffer("ffnInput", batch * dim * 4);
  const idsBuf = opts.direct ? createFakeBuffer("ids", batch * 4) : null;

  const model: Model = {
    device,
    plan,
    memory,
    owned: [],
    held: null,
    limit: 134217728,
    info: {},
    fallback: false,
    remembered: null,
    adapter,
    key: "test-key",
    own: null,
    features: { half: false, shuffles: false, subgroups: false, packed: false },
    now: () => 0,
    weights: {
      matrices,
      together: null,
      unjoined: null,
      joined: [],
      widen: null,
      routes: null,
      partial: null,
      vectors: activeVectors,
      tables: null,
      finalNorm: null,
      finalBias: null,
      positions: null,
      angleTable: null,
      localAngleTable: null,
      signs: null,
    },
    block: {
      norm: createFakePipeline("norm"),
      headNorm: createFakePipeline("headNorm"),
      add: createFakePipeline("add"),
      rope: createFakePipeline("rope"),
      activation: createFakePipeline("activation"),
      quantize: quantizePipe,
      normAdd: opts.withPostNorms || opts.withPerLayer ? createFakePipeline("normAdd") : null,
      x: xBuf,
      xb: xbBuf,
      q: createFakeBuffer("q"),
      k: createFakeBuffer("k"),
      v: createFakeBuffer("v"),
      gate: gateBuf,
      up: upBuf,
      ffnInput: ffnInBuf,
      xq: createFakeBuffer("xq"),
      xs: createFakeBuffer("xs"),
      angles: createFakeBuffer("angles"),
      anglesLocal: opts.withLocal ? createFakeBuffer("anglesLocal") : null,
      step: createFakeBuffer("step", 16),
      readback: createFakeBuffer("readback"),
      rows: new Float32Array(batch * dim),
      turns: new Float32Array(batch * headSize),
      turnsLocal: opts.withLocal ? new Float32Array(batch * headSize) : null,
      angleHeads: [headSize, headSize],
      ropeOf: () => createFakeBuffer("rope-u"),
      activationGroup: createFakeBindGroup("act-bg"),
      quantizeXb: dummyQuant,
      quantizeHeads: {},
      quantizeFfn: dummyQuant,
      quantizeGate: dummyQuant,
      quantizing: () => dummyQuant,
      rotate: null,
      ones: null,
      perLayer: opts.withPerLayer
        ? {
            rows: createFakeBuffer("ple-rows"),
            projected: createFakeBuffer("ple-proj-buf"),
            inputs: createFakeBuffer("ple-inputs", blockLayers * batch * 8 * 4),
            gate: createFakeBuffer("ple-gate-buf"),
            stride: batch,
            quantizeStream: dummyQuant,
            quantizeGate: dummyQuant,
            pipeline: createFakePipeline("ple-pipe"),
            group: createFakeBindGroup("ple-bg"),
            project: null,
          }
        : null,
      scale: opts.withLayerScale ? createFakePipeline("scale") : null,
      unrotateRows: null,
      embedRows: null,
      ids: idsBuf,
      embedGroups: null,
      positionsBias: undefined,
      layers: null,
      cache: null,
      kinds: opts.missingKind ? {} : { attention: kindBlock, linear: kindBlock, convolution: kindBlock },
      states: opts.states ?? [],
      stateBytes: (opts.states ?? []).reduce((acc, s) => acc + s.bytes, 0),
      products: [],
    },
    forms: {
      attention: {
        name: "flash",
        pipeline: createFakePipeline("attn"),
        shape: { qTile: 4, kvTile: 64, half: false, subgroups: false, headSize, sinks: false },
        pipelines: {},
      },
      form: opts.withForm === false ? null : form,
      tried: [],
    },
  };

  return {
    model,
    writes,
    bindCalls,
    bindingCalls,
    addrs: { rowsAddr, cosAddr, sinAddr, localCosAddr, localSinAddr, perLayerInputsAddr, stagingAddr },
    buffers: { xBuf, xbBuf, gateBuf, idsBuf },
  };
}

describe("T3135.3.3 gpu/block-layers", () => {
  describe("buildLayerBindings", () => {
    it("throws when form, vectors, or a layer kind is missing", () => {
      const noForm = createModelHarness({ withForm: false });
      expect(() => buildLayerBindings(noForm.model)).toThrow("GPU block form or vectors are not initialized");

      const noVec = createModelHarness({ withVectors: false });
      expect(() => buildLayerBindings(noVec.model)).toThrow("GPU block form or vectors are not initialized");

      const missingKind = createModelHarness({ missingKind: true });
      expect(() => buildLayerBindings(missingKind.model)).toThrow("missing block kind attention");
    });

    it("builds standard RMSNorm + gated FFN layers without optional biases, post-norms, perLayer, or scale", () => {
      const h = createModelHarness({ blockLayers: 2, withW3: true });
      const { layers, perLayerProject } = buildLayerBindings(h.model);

      expect(perLayerProject).toBeNull();
      expect(layers).toHaveLength(2);
      expect(h.bindingCalls.map((c) => c.l)).toEqual([0, 1]);
      for (const layer of layers) {
        expect(layer.attentionPost).toBeNull();
        expect(layer.ffnPost).toBeNull();
        expect(layer.gateBias).toBeUndefined();
        expect(layer.downBias).toBeUndefined();
        expect(layer.up).not.toBeNull();
        expect(layer.perLayer).toBeNull();
        expect(layer.scale).toBeNull();
      }
    });

    it("wires LayerNorm biases, FFN biases, ungated FFN (no w3), post-norms, perLayer, and layerScale", () => {
      const h = createModelHarness({
        blockLayers: 2,
        layerNorm: true,
        withBiases: true,
        withW3: false,
        withPostNorms: true,
        withPerLayer: true,
        withLayerScale: true,
      });
      const { layers, perLayerProject } = buildLayerBindings(h.model);

      expect(perLayerProject).not.toBeNull();
      expect(layers).toHaveLength(2);
      for (const layer of layers) {
        expect(layer.up).toBeNull();
        expect(layer.attentionPost).not.toBeNull();
        expect(layer.ffnPost).not.toBeNull();
        expect(layer.gateBias).toBeDefined();
        expect(layer.gateBias?.x).toBe(Math.ceil(64 / 64));
        expect(layer.downBias).toBeDefined();
        expect(layer.downBias?.x).toBe(Math.ceil(32 / 64));
        expect(layer.perLayer).not.toBeNull();
        expect(layer.scale).not.toBeNull();
      }

      // Verify perLayer activation bind group uses layer-strided offset into ple-inputs
      const pleInputBinding1 = h.bindCalls.find((call) =>
        call.entries.some((e) => "buffer" in e.resource && e.resource.buffer === h.model.block.perLayer?.inputs && e.resource.offset === 4 * 8 * 4),
      );
      expect(pleInputBinding1).toBeDefined();
    });
  });

  describe("stateIn", () => {
    it("clears state buffers at pos === 0, skips when fresh === true, and copies from staging when fresh === false", () => {
      const s0 = createFakeBuffer("state-0", 16);
      const s1 = createFakeBuffer("state-1", 24);
      const h = createModelHarness({
        blockLayers: 2,
        kinds: ["attention", "linear"],
        places: [0, 0],
        states: [
          { buffer: s0, bytes: 16 },
          { buffer: s1, bytes: 24 },
        ],
      });

      // Populate expected bytes at staging + kvStagingBytes
      // attendingOf(plan).length = 1; kvStagingBytes = 2 * 1 * batch(4) * kvHeads(2) * widestHead(16) * 2 = 512
      const kvStagingBytes = 2 * 1 * 4 * 2 * 16 * 2;
      const memBytes = new Uint8Array(h.model.memory.buffer);
      for (let i = 0; i < 16; i++) memBytes[h.addrs.stagingAddr + kvStagingBytes + i] = 0x10 + i;
      for (let i = 0; i < 24; i++) memBytes[h.addrs.stagingAddr + kvStagingBytes + 16 + i] = 0x80 + i;

      // pos === 0 => clearBuffer on both states, no writes
      const enc0 = createFakeCommandEncoder();
      stateIn(h.model, enc0.encoder, 0, false);
      expect(enc0.cleared).toEqual([s0, s1]);
      expect(h.writes).toHaveLength(0);

      // pos > 0, fresh === true => no clear, no writes
      const encFresh = createFakeCommandEncoder();
      stateIn(h.model, encFresh.encoder, 4, true);
      expect(encFresh.cleared).toHaveLength(0);
      expect(h.writes).toHaveLength(0);

      // pos > 0, fresh === false => copyIn from staging into s0 then s1
      const encStale = createFakeCommandEncoder();
      stateIn(h.model, encStale.encoder, 4, false);
      expect(encStale.cleared).toHaveLength(0);
      expect(h.writes).toHaveLength(2);
      expect(h.writes[0]?.buffer).toBe(s0);
      expect(h.writes[0]?.bytes[0]).toBe(0x10);
      expect(h.writes[0]?.bytes[15]).toBe(0x1f);
      expect(h.writes[1]?.buffer).toBe(s1);
      expect(h.writes[1]?.bytes[0]).toBe(0x80);
      expect(h.writes[1]?.bytes[23]).toBe(0x97);
    });
  });

  describe("stageBlockInputs", () => {
    it("stages CPU rows, global + local RoPE angles, and perLayer table rows for non-timing runs", () => {
      const h = createModelHarness({ withLocal: true, withPerLayer: true, blockLayers: 2 });
      const dim = h.model.plan.dim;
      const head = h.model.plan.headSize;
      const half = head / 2;
      const count = 2;
      const pos = 3;

      const memRows = new Float32Array(h.model.memory.buffer, h.addrs.rowsAddr, count * dim);
      for (let i = 0; i < memRows.length; i++) memRows[i] = i + 1;

      const cosMem = new Float32Array(h.model.memory.buffer, h.addrs.cosAddr, 16 * half);
      const sinMem = new Float32Array(h.model.memory.buffer, h.addrs.sinAddr, 16 * half);
      const lCosMem = new Float32Array(h.model.memory.buffer, h.addrs.localCosAddr, 16 * half);
      const lSinMem = new Float32Array(h.model.memory.buffer, h.addrs.localSinAddr, 16 * half);
      for (let p = 0; p < 16; p++) {
        for (let d = 0; d < half; d++) {
          cosMem[p * half + d] = p * 10 + d;
          sinMem[p * half + d] = -(p * 10 + d);
          lCosMem[p * half + d] = p * 100 + d;
          lSinMem[p * half + d] = -(p * 100 + d);
        }
      }

      const pleMem = new Float32Array(h.model.memory.buffer, h.addrs.perLayerInputsAddr, count * 2 * 8);
      pleMem.fill(2.5);

      const res = stageBlockInputs(h.model, count, pos, false);
      expect(res.head).toBe(head);
      expect(res.headLocal).toBe(head);
      expect(res.tableRows).not.toBeNull();
      expect(res.tableRows?.[0]).toBe(2.5);
      expect(h.model.block.rows[0]).toBe(1);
      expect(h.model.block.rows[count * dim - 1]).toBe(count * dim);

      // Token 0 at pos=3, Token 1 at pos=4
      expect(h.model.block.turns[0]).toBe(30);
      expect(h.model.block.turns[half]).toBe(-30);
      expect(h.model.block.turns[head]).toBe(40);
      expect(h.model.block.turns[head + half]).toBe(-40);
      expect(h.model.block.turnsLocal?.[0]).toBe(300);
      expect(h.model.block.turnsLocal?.[half]).toBe(-300);
    });

    it("zeros rows, turns, and perLayer tableRows in timing mode and when plan.turned is 0", () => {
      const h = createModelHarness({ withLocal: true, withPerLayer: true, turned: 0 });
      h.model.block.rows.fill(9);
      h.model.block.turns.fill(9);
      h.model.block.turnsLocal?.fill(9);

      const res = stageBlockInputs(h.model, 2, 1, true);
      expect(h.model.block.rows.every((v) => v === 0)).toBe(true);
      expect(h.model.block.turns.every((v) => v === 0)).toBe(true);
      expect(h.model.block.turnsLocal?.every((v) => v === 0)).toBe(true);
      expect(res.tableRows?.every((v) => v === 0)).toBe(true);

      // Non-timing with turned === 0 still zeros turns
      h.model.block.turns.fill(7);
      stageBlockInputs(h.model, 2, 1, false);
      expect(h.model.block.turns.every((v) => v === 0)).toBe(true);
    });

    it("uploads token IDs to device buffer in direct mode (and zeros during timing)", () => {
      const h = createModelHarness({ direct: true });
      const writeSpy = vi.spyOn(h.model.device.queue, "writeBuffer");

      stageBlockInputs(h.model, 3, 0, false, [42, 7, 99]);
      expect(writeSpy).toHaveBeenCalledTimes(1);
      const firstWrite = h.writes[0];
      expect(firstWrite?.buffer).toBe(h.buffers.idsBuf);
      expect(Array.from(new Uint32Array(firstWrite?.bytes.buffer ?? new ArrayBuffer(0)))).toEqual([42, 7, 99]);

      stageBlockInputs(h.model, 3, 0, true, [42, 7, 99]);
      const secondWrite = h.writes[1];
      expect(Array.from(new Uint32Array(secondWrite?.bytes.buffer ?? new ArrayBuffer(0)))).toEqual([0, 0, 0]);
    });
  });
});
