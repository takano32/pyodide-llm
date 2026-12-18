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
    rolldownOptions: {
      output: {
        minify: false,
        entryFileNames: (chunk) =>
          chunk.facadeModuleId?.includes("/runtime/benchmark/")
            ? "_astro/benchmark-[name].[hash].js"
            : "_astro/[name].[hash].js",
        chunkFileNames: "_astro/[name].[hash].js",
        assetFileNames: "_astro/[name].[hash][extname]",
      },
    },
  },
  define: {
    __BUILD__: JSON.stringify((process.env.GITHUB_SHA ?? "dev").slice(0, 7)),
  },
});
