// src/runtime/webnn.ts (T103): WebNN (navigator.ml) feature detection and minimal float32 matmul backend prototype.

export type WebNNDeviceType = "npu" | "gpu" | "cpu";

export type MLOperandLike = { shape?: number[]; dataType?: string };
export type MLGraphLike = object;
export type MLGraphBuilderLike = {
  input(name: string, desc: { dataType: string; shape: number[] }): MLOperandLike;
  matmul(a: MLOperandLike, b: MLOperandLike): MLOperandLike;
  build(outputs: Record<string, MLOperandLike>): Promise<MLGraphLike>;
};
export type MLContextLike = {
  compute?(graph: MLGraphLike, inputs: Record<string, Float32Array>, outputs: Record<string, Float32Array>): Promise<unknown>;
};
export type NavigatorML = {
  ml?: {
    createContext(options?: { deviceType?: WebNNDeviceType }): Promise<MLContextLike>;
  };
};

export type WebNNProbe = {
  available: boolean;
  devices: WebNNDeviceType[];
};

function isNavigatorML(nav: unknown): nav is Required<NavigatorML> {
  return typeof nav === "object" && nav !== null && "ml" in nav
    && typeof nav.ml === "object" && nav.ml !== null && "createContext" in nav.ml
    && typeof nav.ml.createContext === "function";
}

/** True when navigator.ml.createContext is present. */
export function hasWebNN(nav: object | undefined = typeof navigator !== "undefined" ? navigator : undefined): boolean {
  return isNavigatorML(nav);
}

/** Probe which WebNN device types (npu, gpu, cpu) can open a context in this browser. */
export async function probeWebNN(
  nav: object | undefined = typeof navigator !== "undefined" ? navigator : undefined,
): Promise<WebNNProbe> {
  if (!isNavigatorML(nav)) return { available: false, devices: [] };
  const devices: WebNNDeviceType[] = [];
  for (const deviceType of ["npu", "gpu", "cpu"] as const) {
    try {
      const ctx = await nav.ml.createContext({ deviceType });
      if (ctx) devices.push(deviceType);
    } catch (error) {
      console.warn(`webnn: ${deviceType} context unavailable (${String(error)})`);
    }
  }
  return { available: devices.length > 0, devices };
}

/** Execute a float32 [m, k] @ [k, n] matmul through a WebNN context and MLGraphBuilder constructor. */
export async function webnnMatmul(
  context: MLContextLike,
  BuilderCtor: new (ctx: MLContextLike) => MLGraphBuilderLike,
  a: Float32Array,
  b: Float32Array,
  m: number,
  k: number,
  n: number,
): Promise<Float32Array> {
  if (a.length !== m * k || b.length !== k * n) {
    throw new Error(`webnnMatmul shape mismatch: a=${a.length} (${m}x${k}), b=${b.length} (${k}x${n})`);
  }
  if (typeof context.compute !== "function") {
    throw new Error("WebNN context does not expose compute().");
  }
  const builder = new BuilderCtor(context);
  const opA = builder.input("a", { dataType: "float32", shape: [m, k] });
  const opB = builder.input("b", { dataType: "float32", shape: [k, n] });
  const opY = builder.matmul(opA, opB);
  const graph = await builder.build({ y: opY });
  const y = new Float32Array(m * n);
  await context.compute(graph, { a, b }, { y });
  return y;
}
