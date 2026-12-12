// tests/unit/runtime-gpu-lazy-extensions.test.ts (T1811):
// Unit and contract tests for src/runtime/gpu/lazy-extensions.ts.
import { describe, expect, it } from "vitest";
import {
  type DestroyableResource,
  EXTENSION_CHUNK_NAMES,
  isExtensionChunkName,
  loadExtensionChunk,
  loadExtensionShaders,
  loadMoeShaders,
  loadMxfp4Shaders,
  loadSparseShaders,
  loadStatefulShaders,
  loadVisionExtension,
  loadVisionShaders,
  releaseExtensionResources,
  SHADER_FAMILIES,
  selectRequiredShaderFamilies,
} from "../../src/runtime/gpu/lazy-extensions.ts";

describe("EXTENSION_CHUNK_NAMES, SHADER_FAMILIES, and isExtensionChunkName", () => {
  it("validates canonical chunk names and rejects unknown values", () => {
    expect(EXTENSION_CHUNK_NAMES).toEqual([
      "extension-shaders",
      "vision",
      "moe",
      "mxfp4",
      "sparse",
      "stateful",
      "extensions",
    ]);
    expect(SHADER_FAMILIES).toEqual(["core", "vision", "moe", "sparse", "stateful", "mxfp4"]);

    for (const name of EXTENSION_CHUNK_NAMES) {
      expect(isExtensionChunkName(name)).toBe(true);
    }
    for (const bad of ["", "core", "unknown", "__proto__", null, undefined, 123, {}]) {
      expect(isExtensionChunkName(bad)).toBe(false);
    }
  });
});

describe("loadExtensionChunk", () => {
  it("loads all built-in shader and extension chunks cleanly", async () => {
    const results = await Promise.all([
      loadExtensionShaders(),
      loadVisionExtension(),
      loadVisionShaders(),
      loadMoeShaders(),
      loadSparseShaders(),
      loadStatefulShaders(),
      loadMxfp4Shaders(),
    ]);
    for (const res of results) {
      expect(res.ok).toBe(true);
      if (res.ok) {
        expect(res.module).toBeTruthy();
      }
    }
  });

  it("returns structured CPU fallback on sync throw, async rejection, empty Error, string, and unstringifiable objects", async () => {
    const syncThrow = await loadExtensionChunk("moe", () => {
      throw new Error("sync boom");
    });
    expect(syncThrow).toEqual({
      ok: false,
      chunk: "moe",
      reason: "sync boom",
      userMessage: 'WebGPU extension chunk "moe" could not be loaded (sync boom); continuing on CPU fallback.',
      fallback: "cpu",
    });

    const emptyErr = await loadExtensionChunk("vision", async () => {
      throw new Error("   ");
    });
    expect(emptyErr.ok).toBe(false);
    if (!emptyErr.ok) {
      expect(emptyErr.reason).toBe("Error");
      expect(emptyErr.fallback).toBe("cpu");
    }

    const strErr = await loadExtensionChunk("mxfp4", async () => {
      throw "shader compile failed";
    });
    expect(strErr.ok).toBe(false);
    if (!strErr.ok) {
      expect(strErr.reason).toBe("shader compile failed");
    }

    // Object.create(null) throws TypeError inside String(error) — must never escape catch
    const nullProto: unknown = Object.create(null);
    const unstringifiable = await loadExtensionChunk("sparse", async () => {
      throw nullProto;
    });
    expect(unstringifiable.ok).toBe(false);
    if (!unstringifiable.ok) {
      expect(unstringifiable.reason).toBe("unknown error");
      expect(unstringifiable.fallback).toBe("cpu");
    }
  });

  it("treats null or undefined resolved modules as empty-module fallback", async () => {
    const emptyNull = await loadExtensionChunk<null>("stateful", async () => null);
    expect(emptyNull.ok).toBe(false);
    if (!emptyNull.ok) {
      expect(emptyNull.reason).toBe("empty extension module");
      expect(emptyNull.fallback).toBe("cpu");
    }

    const emptyUndef = await loadExtensionChunk<undefined>("extensions", async () => undefined);
    expect(emptyUndef.ok).toBe(false);
    if (!emptyUndef.ok) {
      expect(emptyUndef.reason).toBe("empty extension module");
    }
  });

  it("supports timeoutMs for hanging imports and validates timeoutMs bounds", async () => {
    const timedOut = await loadExtensionChunk(
      "vision",
      () => new Promise<object>(() => {}),
      { timeoutMs: 15 },
    );
    expect(timedOut.ok).toBe(false);
    if (!timedOut.ok) {
      expect(timedOut.reason).toBe("timed out after 15 ms");
      expect(timedOut.fallback).toBe("cpu");
    }

    const fast = await loadExtensionChunk("moe", async () => ({ ready: true }), { timeoutMs: 5000 });
    expect(fast.ok).toBe(true);

    for (const badTimeout of [0, -10, Number.NaN, Number.POSITIVE_INFINITY]) {
      await expect(loadExtensionChunk("moe", async () => ({}), { timeoutMs: badTimeout })).rejects.toThrow(Error);
    }
  });
});

describe("selectRequiredShaderFamilies", () => {
  it("returns minimal deduplicated shader families in canonical order", () => {
    expect(selectRequiredShaderFamilies({})).toEqual(["core"]);
    expect(selectRequiredShaderFamilies({ hasMla: true, hasSparseAttn: true })).toEqual(["core", "sparse"]);
    expect(
      selectRequiredShaderFamilies({
        hasVision: true,
        hasMoe: true,
        hasMla: true,
        hasSparseAttn: true,
        hasStateful: true,
        hasMxfp4: true,
      }),
    ).toEqual([...SHADER_FAMILIES]);
  });
});

describe("releaseExtensionResources", () => {
  it("destroys all valid resources safely even when one destroy() throws", () => {
    const destroyed: string[] = [];
    const resources: (DestroyableResource | null | undefined)[] = [
      null,
      undefined,
      {},
      {
        destroy() {
          destroyed.push("bufA");
        },
      },
      {
        destroy() {
          destroyed.push("bufBoom");
          throw new Error("device lost");
        },
      },
      {
        destroy() {
          destroyed.push("bufB");
        },
      },
    ];

    const count = releaseExtensionResources(resources);
    expect(count).toBe(2);
    expect(destroyed).toEqual(["bufA", "bufBoom", "bufB"]);
  });
});
