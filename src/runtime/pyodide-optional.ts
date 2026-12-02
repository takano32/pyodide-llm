// src/runtime/pyodide-optional.ts (T794.3): Routes model loading to the Pyodide-zero native TS/WASM
// path whenever the model is already cached in OPFS or is a direct GGUF / site binary checkpoint,
// loading Pyodide lazily ONLY when first-time safetensors conversion is required.

export type ModelSourceKind = "opfs-cached" | "site-binary" | "gguf-direct" | "hf-safetensors";

export type BootDecision = {
  readonly path: "native-zero-pyodide" | "pyodide-convert";
  readonly loadsPyodide: boolean;
  readonly reason: string;
};

export function selectBootPath(source: ModelSourceKind): BootDecision {
  switch (source) {
    case "opfs-cached":
      return { path: "native-zero-pyodide", loadsPyodide: false, reason: "OPFS converted checkpoint ready for direct TS/WASM boot" };
    case "site-binary":
      return { path: "native-zero-pyodide", loadsPyodide: false, reason: "Pre-converted site binary runs directly on TS/WASM" };
    case "gguf-direct":
      return { path: "native-zero-pyodide", loadsPyodide: false, reason: "GGUF blocks execute directly without Python conversion" };
    case "hf-safetensors":
      return { path: "pyodide-convert", loadsPyodide: true, reason: "First-time safetensors conversion requires lazy Pyodide converter" };
  }
}

export function createLazyPyodideGate<T>(loader: () => Promise<T>) {
  let loaded = false;
  let promise: Promise<T> | undefined;
  return {
    isLoaded: () => loaded,
    load: () => {
      promise ??= loader().then((val) => {
        loaded = true;
        return val;
      });
      return promise;
    },
  };
}
