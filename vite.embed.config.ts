// vite.embed.config.ts (T950.1.2): Standalone single-file ESM bundle for <pyodide-llm-chat>.
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const ROOT = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  publicDir: false,
  build: {
    outDir: path.join(ROOT, "dist-embed"),
    emptyOutDir: true,
    copyPublicDir: false,
    lib: {
      entry: path.join(ROOT, "src/page/embed-element.ts"),
      name: "PyodideLlmChat",
      formats: ["es"],
      fileName: () => "pyodide-llm-chat.js",
    },
    rollupOptions: {
      output: {
        codeSplitting: false,
      },
    },
  },
});
