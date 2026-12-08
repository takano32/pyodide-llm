import { execFileSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
import preact from "@preact/preset-vite";
import { defineConfig, type Plugin } from "vite";
import { LICENSE_TEXTS, MODELS, sources } from "./src/models.ts";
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
  execFileSync(process.execPath, [path.join(ROOT, "scripts/build_catalog_split.ts")], {
    stdio: ["ignore", "ignore", "inherit"],
  });

const buildWgsl = () =>
  execFileSync(process.execPath, [path.join(ROOT, "scripts/build_wgsl.ts")], {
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

const LOCAL_LICENSE: Record<string, string> = {
  "sbintuitions/tiny-lm": "models/tiny-lm.LICENSE.txt",
  "mozilla/translations": "models/translations/LICENSE.txt",
};
const ELSEWHERE: Record<string, string> = {
  "mozilla/translations": "https://github.com/mozilla/translations",
};
const BENCH_MODEL = "llm-jp-3-150m";

const htmlPages = (): Plugin => ({
  name: "html-pages",
  transformIndexHtml(html) {
    if (html.includes("<!-- __SOURCES__ -->")) {
      const openTitle = `Open a model from this device: a llama2.c checkpoint and its tokenizer.bin, or the files of a Hugging Face model (.safetensors, config.json, and ${TOKENIZERS.slice(0, -1).join(", ")} or ${TOKENIZERS[TOKENIZERS.length - 1]}), or one .gguf file, and optionally settings as .json. Nothing is uploaded.`;
      const listHtml = sources()
        .map(({ repo, license, notice, names }) => {
          const repoHref = ELSEWHERE[repo] ?? `https://huggingface.co/${repo}`;
          const licHref = LOCAL_LICENSE[repo] ?? LICENSE_TEXTS[repo] ?? repoHref;
          const tail = notice ? `. ${esc(notice)}` : "";
          return `<li><a href="${esc(repoHref)}">${esc(repo)}</a> (<a href="${esc(licHref)}">${esc(license)}</a>): ${esc(names.join(", "))}${tail}</li>`;
        })
        .join("\n");
      return html
        .replace("__OPEN_TITLE__", esc(openTitle))
        .replace("<!-- __SOURCES__ -->", listHtml);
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

export default defineConfig({
  base: "/pyodide-llm/",
  plugins: [codegenAssets(), pythonArchives(), preact(), htmlPages()],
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
        chunkFileNames: (chunk) =>
          chunk.facadeModuleId?.includes("@shikijs/langs/")
            ? "_astro/shiki-[name].[hash].js"
            : "_astro/[name].[hash].js",
        assetFileNames: "_astro/[name].[hash][extname]",
      },
    },
  },
  server: {
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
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
