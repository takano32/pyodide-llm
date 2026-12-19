import { execFileSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
import preact from "@preact/preset-vite";
import { defineConfig, type Plugin } from "vite";
import { MODELS } from "./src/models.ts";
import { TOKENIZERS } from "./src/page/folder.ts";

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const PYTHON = path.join(ROOT, "src", "python");
const CATALOG = path.join(ROOT, "catalog", "models.json");
const WGSL = path.join(ROOT, "src", "runtime", "shaders", "wgsl");

const archives = () =>
  execFileSync("python3", [path.join(ROOT, "scripts/python_archive.py")], {
    stdio: ["ignore", "ignore", "inherit"],
  });

const buildCatalogSplit = () =>
  execFileSync("python3", [path.join(ROOT, "scripts/build_catalog_split.py")], {
    stdio: ["ignore", "ignore", "inherit"],
  });

const buildWgsl = () =>
  execFileSync("python3", [path.join(ROOT, "scripts/build_wgsl.py")], {
    stdio: ["ignore", "ignore", "inherit"],
  });

const codegenAssets = (): Plugin => ({
  name: "codegen-assets",
  buildStart() {
    buildCatalogSplit();
    buildWgsl();
  },
  configureServer(server) {
    server.watcher.add([CATALOG, WGSL]);
    server.watcher.on("all", (event, file) => {
      if (file === CATALOG) {
        try {
          buildCatalogSplit();
        } catch (error) {
          const msg = error instanceof Error ? error.message : String(error);
          server.config.logger.error(`codegen-assets: catalog/models.json ${event}: ${msg}`);
          return;
        }
        server.config.logger.info(`codegen-assets: catalog/models.json ${event}: catalog split rebuilt`);
        server.ws.send({ type: "full-reload" });
      } else if (file.startsWith(WGSL + path.sep) && file.endsWith(".wgsl")) {
        try {
          buildWgsl();
        } catch (error) {
          const msg = error instanceof Error ? error.message : String(error);
          server.config.logger.error(`codegen-assets: ${path.relative(WGSL, file)} ${event}: ${msg}`);
          return;
        }
        server.config.logger.info(`codegen-assets: ${path.relative(WGSL, file)} ${event}: wgsl-bundle.ts rebuilt`);
        server.ws.send({ type: "full-reload" });
      }
    });
  },
});

const pythonArchives = (): Plugin => ({
  name: "python-archives",
  buildStart: archives,
  configureServer(server) {
    server.watcher.add(PYTHON);
    server.watcher.on("all", (event, file) => {
      if (!file.startsWith(PYTHON + path.sep) || !file.endsWith(".py")) return;
      try {
        archives();
      } catch (error) {
        const msg = error instanceof Error ? error.message : String(error);
        server.config.logger.error(`python-archives: ${path.relative(PYTHON, file)} ${event}: ${msg}`);
        return;
      }
      server.config.logger.info(`python-archives: ${path.relative(PYTHON, file)} ${event}: archives rebuilt`);
      server.ws.send({ type: "full-reload" });
    });
  },
});

const esc = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

const BENCH_MODEL = "llm-jp-3-150m";

const htmlPages = (): Plugin => ({
  name: "html-pages",
  transformIndexHtml(html) {
    if (html.includes("<!-- __SOURCES__ -->")) {
      const openTitle = `Open a model from this device: a llama2.c checkpoint and its tokenizer.bin, or the files of a Hugging Face model (.safetensors, config.json, and ${TOKENIZERS.slice(0, -1).join(", ")} or ${TOKENIZERS[TOKENIZERS.length - 1]}), or one .gguf file, and optionally settings as .json. Nothing is uploaded.`;
      const placeholderHtml = '<li data-sources-placeholder="true">Open Settings to view all model licenses.</li>';
      return html
        .replace("__OPEN_TITLE__", esc(openTitle))
        .replace("<!-- __SOURCES__ -->", placeholderHtml);
    }
    if (html.includes("<!-- __BENCH_MODELS__ -->")) {
      const siteModels = MODELS.filter((entry) => !entry.hf && entry.checkpoint);
      const optionsHtml = siteModels
        .map(
          (entry) =>
            `<option value="${esc(entry.id)}"${entry.id === BENCH_MODEL ? " selected" : ""}>${esc(entry.name)}</option>`,
        )
        .join("\n");
      return html.replace("<!-- __BENCH_MODELS__ -->", optionsHtml);
    }
    return html;
  },
});


/** T1020: Strip legacy .woff and .ttf fallbacks from KaTeX CSS so only .woff2 fonts are bundled. */
const katexWoff2Only = (): Plugin => ({
  name: "katex-woff2-only",
  enforce: "pre",
  transform(code, id) {
    if (!/[\\/]katex[\\/]dist[\\/]katex(?:\.min)?\.css(?:\?.*)?$/.test(id)) return null;
    const stripped = code.replace(
      /,\s*url\([^)]+\.(?:woff|ttf)\)\s*format\(["'](?:woff|truetype)["']\)/g,
      "",
    );
    return stripped === code ? null : { code: stripped, map: null };
  },
});

/**
 * T3155.2.2: Share heavy runtime modules across independent Vite worker sub-builds by emitting
 * canonical chunks with allow-extension signatures and matching codeSplitting groups so every
 * non-GPU worker produces the identical content hash (required by coi.js family deduplication
 * in tests/checks/dist-check.ts).
 * The GPU worker (`src/runtime/gpu.ts`) is excluded because dist-check's keysSaid() evaluates
 * `gpu.<hash>.js` as a self-contained script with no top-level static imports.
 */
const WORKER_SHARED_CHUNKS: ReadonlyArray<{
  readonly name: string;
  readonly entrySuffix: string;
  readonly memberSuffixes: readonly string[];
}> = [
  { name: "wgsl-bundle", entrySuffix: "/src/runtime/shaders/wgsl-bundle.ts", memberSuffixes: ["/src/runtime/shaders/wgsl-bundle.ts"] },
  { name: "pipeline-cache", entrySuffix: "/src/runtime/gpu/pipeline-cache.ts", memberSuffixes: ["/src/runtime/gpu/pipeline-cache.ts"] },
  { name: "worker-failure", entrySuffix: "/src/runtime/failure.ts", memberSuffixes: ["/src/runtime/failure.ts"] },
  { name: "worker-built", entrySuffix: "/src/runtime/built.ts", memberSuffixes: ["/src/runtime/built.ts"] },
  { name: "worker-updated", entrySuffix: "/src/runtime/updated.ts", memberSuffixes: ["/src/runtime/updated.ts"] },
  {
    name: "worker-jobs",
    entrySuffix: "/src/runtime/jobs.ts",
    memberSuffixes: ["/src/runtime/jobs.ts", "/src/runtime/jobs-work.ts", "/src/runtime/jobs-packed.ts", "/src/runtime/built/facts/blocks.ts"],
  },
  { name: "forward-classic-ops", entrySuffix: "/src/runtime/forward/classic-ops.ts", memberSuffixes: ["/src/runtime/forward/classic-ops.ts"] },
  { name: "forward-ergo", entrySuffix: "/src/runtime/forward/ergo.ts", memberSuffixes: ["/src/runtime/forward/ergo.ts"] },
  { name: "forward-sparse-attn", entrySuffix: "/src/runtime/forward/sparse-attn.ts", memberSuffixes: ["/src/runtime/forward/sparse-attn.ts"] },
  { name: "shaders-vit", entrySuffix: "/src/runtime/shaders/vit.ts", memberSuffixes: ["/src/runtime/shaders/vit.ts"] },
  { name: "shaders-moe", entrySuffix: "/src/runtime/shaders/moe.ts", memberSuffixes: ["/src/runtime/shaders/moe.ts"] },
  { name: "shaders-mxfp4", entrySuffix: "/src/runtime/shaders/mxfp4.ts", memberSuffixes: ["/src/runtime/shaders/mxfp4.ts"] },
  { name: "shaders-sparse-attn", entrySuffix: "/src/runtime/shaders/sparse-attn.ts", memberSuffixes: ["/src/runtime/shaders/sparse-attn.ts"] },
];

const SHADERS_ENGINE_VIRTUAL = "\0worker-shaders-engine";
const SHADERS_ENGINE_MODULES: readonly string[] = [
  "common.ts",
  "superblocks.ts",
  "prompttiles.ts",
  "prompt.ts",
  "steps.ts",
  "stateful.ts",
  "attention.ts",
  "attentionvec.ts",
  "fused.ts",
  "fuseddp4a.ts",
  "run.ts",
  "halves.ts",
  "sample.ts",
  "rotate.ts",
  "mlx4.ts",
  "gated-residual.ts",
  "kv-q8-0.ts",
  "kv-q4-0.ts",
  "mla.ts",
  "llama4.ts",
  "extended-kernels-1.ts",
  "extended-kernels-2.ts",
  "engine.ts",
];
const SHADERS_ENGINE_SUFFIXES: readonly string[] = SHADERS_ENGINE_MODULES.map(
  (file) => `/src/runtime/shaders/${file}`,
);

const inputMatchesSuffix = (input: unknown, suffix: string): boolean => {
  const check = (entry: string) => entry.replace(/\\/g, "/").endsWith(suffix);
  if (typeof input === "string") return check(input);
  if (Array.isArray(input)) return input.some((item) => typeof item === "string" && check(item));
  if (input && typeof input === "object") {
    return Object.values(input).some((item) => typeof item === "string" && check(item));
  }
  return false;
};

type ChunkModuleInfo = {
  readonly id: string;
  readonly isEntry: boolean;
  readonly importers: readonly string[];
  readonly dynamicImporters: readonly string[];
};

const isInsideGpuWorkerGraph = (
  moduleId: string,
  getModuleInfo: (id: string) => ChunkModuleInfo | null,
): boolean => {
  const visited = new Set<string>();
  const stack = [moduleId];
  while (stack.length > 0) {
    const current = stack.pop();
    if (!current || visited.has(current)) continue;
    visited.add(current);
    const info = getModuleInfo(current);
    if (!info) continue;
    if (info.isEntry && info.id.replace(/\\/g, "/").endsWith("/src/runtime/gpu.ts")) {
      return true;
    }
    for (const imp of info.importers) stack.push(imp);
    for (const imp of info.dynamicImporters) stack.push(imp);
  }
  return false;
};

const workerSharedChunks = (): Plugin => {
  let skipForGpu = false;
  const emitted = new Set<string>();
  return {
    name: "worker-shared-chunks",
    buildStart(options) {
      skipForGpu = inputMatchesSuffix(options.input, "/src/runtime/gpu.ts");
      emitted.clear();
    },
    resolveId(id) {
      if (id === SHADERS_ENGINE_VIRTUAL) return SHADERS_ENGINE_VIRTUAL;
      return null;
    },
    load(id) {
      if (id !== SHADERS_ENGINE_VIRTUAL) return null;
      return SHADERS_ENGINE_MODULES.map((file) => {
        const abs = path.join(ROOT, "src", "runtime", "shaders", file).replace(/\\/g, "/");
        return `export * from ${JSON.stringify(abs)};`;
      }).join("\n");
    },
    transform(code, id) {
      if (skipForGpu) return null;
      const normalized = id.replace(/\\/g, "/");
      if (
        normalized.endsWith("/src/runtime/shaders/key.ts") ||
        normalized.endsWith("/src/runtime/shaders.ts")
      ) {
        return {
          code: `import ${JSON.stringify(SHADERS_ENGINE_VIRTUAL)};\n${code}`,
          map: null,
        };
      }
      return null;
    },
    moduleParsed(info) {
      if (skipForGpu) return;
      if (info.id === SHADERS_ENGINE_VIRTUAL && !emitted.has("shaders-engine")) {
        emitted.add("shaders-engine");
        this.emitFile({
          type: "chunk",
          id: SHADERS_ENGINE_VIRTUAL,
          name: "shaders-engine",
          preserveSignature: "allow-extension",
        });
        return;
      }
      const normalized = info.id.replace(/\\/g, "/");
      for (const spec of WORKER_SHARED_CHUNKS) {
        if (normalized.endsWith(spec.entrySuffix) && !emitted.has(spec.name)) {
          emitted.add(spec.name);
          this.emitFile({
            type: "chunk",
            id: info.id,
            name: spec.name,
            preserveSignature: "allow-extension",
          });
          return;
        }
      }
    },
    generateBundle(_options, bundle) {
      if (skipForGpu) return;
      for (const [fileName, item] of Object.entries(bundle)) {
        if (item.type !== "chunk" || !item.isEntry || !emitted.has(item.name)) continue;
        if (item.moduleIds.length === 0) {
          delete bundle[fileName];
        }
      }
    },
  };
};

export default defineConfig({
  base: "/pyodide-llm/",
  plugins: [katexWoff2Only(), codegenAssets(), pythonArchives(), preact(), htmlPages()],
  build: {
    assetsInlineLimit: 0,
    rolldownOptions: {
      input: {
        main: path.resolve(ROOT, "index.html"),
        benchmark: path.resolve(ROOT, "benchmark/index.html"),
        decide: path.resolve(ROOT, "decide/index.html"),
      },
      output: {
        entryFileNames: "_astro/[name].[hash].js",
        chunkFileNames: (chunk) => {
          const fid = chunk.facadeModuleId ?? "";
          if (fid.includes("@shikijs/langs/")) return "_astro/shiki-[name].[hash].js";
          if (fid.includes("@shikijs/themes/")) return "_astro/shiki-theme-[name].[hash].js";
          if (fid.includes("@shikijs/core") || fid.includes("/shiki/dist/core")) return "_astro/shiki-core.[hash].js";
          if (fid.includes("@shikijs/engine-javascript") || fid.includes("/shiki/dist/engine-javascript")) return "_astro/shiki-engine-js.[hash].js";
          if (fid.endsWith("/src/bench.ts")) return "_astro/bench-entry.[hash].js";
          if (fid.endsWith("/catalog/generated/recipes.json")) return "_astro/recipes-entry.[hash].js";
          if (chunk.name === "catalog-index") return "_astro/models.[hash].js";
          return "_astro/[name].[hash].js";
        },
        assetFileNames: "_astro/[name].[hash][extname]",
      },
    },
  },
  server: {
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cross-Origin-Resource-Policy": "same-origin",
    },
  },
  preview: {
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cross-Origin-Resource-Policy": "same-origin",
    },
  },
  worker: {
    format: "es",
    plugins: () => [workerSharedChunks()],
    rolldownOptions: {
      output: {
        minify: false,
        minifyInternalExports: false,
        entryFileNames: (chunk) =>
          chunk.facadeModuleId?.includes("/runtime/benchmark/")
            ? "_astro/benchmark-[name].[hash].js"
            : "_astro/[name].[hash].js",
        chunkFileNames: "_astro/[name].[hash].js",
        assetFileNames: "_astro/[name].[hash][extname]",
        codeSplitting: {
          groups: [
            ...WORKER_SHARED_CHUNKS.map((spec) => ({
              name: (moduleId: string, ctx: { getModuleInfo: (id: string) => ChunkModuleInfo | null }) => {
                const normalized = moduleId.replace(/\\/g, "/");
                if (!spec.memberSuffixes.some((suffix) => normalized.endsWith(suffix))) return null;
                return isInsideGpuWorkerGraph(moduleId, (id) => ctx.getModuleInfo(id)) ? null : spec.name;
              },
            })),
            {
              name: (moduleId: string, ctx: { getModuleInfo: (id: string) => ChunkModuleInfo | null }) => {
                const normalized = moduleId.replace(/\\/g, "/");
                if (moduleId !== SHADERS_ENGINE_VIRTUAL && !SHADERS_ENGINE_SUFFIXES.some((suffix) => normalized.endsWith(suffix))) {
                  return null;
                }
                return isInsideGpuWorkerGraph(moduleId, (id) => ctx.getModuleInfo(id)) ? null : "shaders-engine";
              },
            },
          ],
        },
      },
    },
  },
  define: {
    __BUILD__: JSON.stringify((process.env.GITHUB_SHA ?? "dev").slice(0, 7)),
  },
});
