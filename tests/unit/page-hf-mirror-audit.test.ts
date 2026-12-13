import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  DEFAULT_HF_ENDPOINT,
  RETRYABLE_HF_STATUSES,
  fetchHfWithMirrorRetry,
  isCustomMirror,
  mirrorBadgeText,
  mountHfMirrorUI,
  readMirrorFromUrl,
  resolveHfUrl,
  validateHfEndpoint,
} from "../../src/page/hf-mirror.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

function readFile(relPath: string): string {
  return fs.readFileSync(path.join(ROOT, relPath), "utf8");
}

const HF_MIRROR_SRC = readFile("src/page/hf-mirror.ts");
const MAIN_TS = readFile("src/page/main.ts");
const PANELS_CSS = readFile("src/styles/chat/panels.css");

describe("Page module audit: src/page/hf-mirror.ts (T2031)", () => {
  it("satisfies strict TypeScript cleanliness and XSS-safe DOM textContent usage", () => {
    const codeOnly = HF_MIRROR_SRC.replace(/\/\/.*$/gm, "");
    expect(codeOnly).not.toMatch(/:\s*any\b|\bany\[\]|<any>/);
    expect(HF_MIRROR_SRC).not.toContain("@ts-ignore");
    expect(HF_MIRROR_SRC).not.toContain("@ts-expect-error");
    expect(codeOnly).not.toMatch(/\bas\s+(?!const\b)[A-Za-z_]/);
    expect(codeOnly).not.toContain("innerHTML");
    expect(codeOnly).not.toContain("outerHTML");
    expect(HF_MIRROR_SRC).toContain("badge.textContent = text;");
    expect(HF_MIRROR_SRC).toContain("errEl.textContent =");
  });

  it("enforces strict URL scheme, host, SSRF/metadata, credential, query/fragment, and path-traversal guards", () => {
    // Valid endpoints
    expect(validateHfEndpoint(undefined)).toBe(DEFAULT_HF_ENDPOINT);
    expect(validateHfEndpoint("")).toBe(DEFAULT_HF_ENDPOINT);
    expect(validateHfEndpoint("   ")).toBe(DEFAULT_HF_ENDPOINT);
    expect(validateHfEndpoint("https://hf-mirror.com///")).toBe("https://hf-mirror.com");
    expect(validateHfEndpoint("https://mirror.example.org/hf/")).toBe("https://mirror.example.org/hf");
    expect(validateHfEndpoint("http://localhost:8080/")).toBe("http://localhost:8080");
    expect(validateHfEndpoint("http://127.0.0.1:9000")).toBe("http://127.0.0.1:9000");

    // Disallowed schemes, hosts, metadata endpoints, credentials, queries, fragments, control chars
    const badEndpoints = [
      "http://hf-mirror.com",
      "javascript:alert(1)",
      "data:text/html,hi",
      "file:///etc/passwd",
      "ftp://hf-mirror.com",
      "https://169.254.169.254",
      "https://metadata.google.internal",
      "https://0.0.0.0",
      "https://user:pass@hf-mirror.com",
      "https://hf-mirror.com?token=secret",
      "https://hf-mirror.com#frag",
      "https://hf-mirror.com/\nX-Injected: 1",
      "not a url",
    ];
    for (const bad of badEndpoints) {
      expect(() => validateHfEndpoint(bad), `should reject ${bad}`).toThrow();
    }

    // Path traversal & backslash guards in resolveHfUrl
    expect(resolveHfUrl("Qwen/Qwen2.5-0.5B", "config.json", "main", "https://hf-mirror.com/")).toBe(
      "https://hf-mirror.com/Qwen/Qwen2.5-0.5B/resolve/main/config.json",
    );
    expect(() => resolveHfUrl("../evil", "config.json")).toThrow(/Invalid repoId/);
    expect(() => resolveHfUrl("org/model", "..\\secret")).toThrow(/Invalid filename/);
    expect(() => resolveHfUrl("org/model", "config.json", "a/../b")).toThrow(/Invalid revision/);
  });

  it("formats badge text, parses ?hf_endpoint= URL params, and mounts safely without DOM", () => {
    expect(isCustomMirror(DEFAULT_HF_ENDPOINT)).toBe(false);
    expect(isCustomMirror("https://hf-mirror.com")).toBe(true);
    expect(mirrorBadgeText(DEFAULT_HF_ENDPOINT)).toBe("");
    expect(mirrorBadgeText("https://hf-mirror.com:8443/prefix")).toBe("HF Mirror: hf-mirror.com:8443");

    expect(readMirrorFromUrl("")).toBeNull();
    expect(readMirrorFromUrl("?hf_endpoint=https%3A%2F%2Fhf-mirror.com%2F")).toBe("https://hf-mirror.com");
    expect(() => readMirrorFromUrl("?hf_endpoint=http%3A%2F%2Fevil.example")).toThrow();

    // Node/headless environment without window/document returns default endpoint cleanly.
    const mounted = mountHfMirrorUI();
    expect(mounted.getEndpoint()).toBe(DEFAULT_HF_ENDPOINT);
  });

  it("retries retryable HTTP statuses with Retry-After cap and fails over across validated mirrors", async () => {
    expect(Array.from(RETRYABLE_HF_STATUSES)).toEqual([429, 502, 503, 504]);

    const delays: number[] = [];
    const seenUrls: string[] = [];
    const payload = new Uint8Array([1, 2, 3, 4]).buffer;

    const result = await fetchHfWithMirrorRetry("org/model", "config.json", {
      endpoints: ["https://mirror-a.example", "https://mirror-b.example"],
      maxRetries: 1,
      baseDelayMs: 25,
      sleepFn: async (ms) => {
        delays.push(ms);
      },
      fetchFn: async (url) => {
        seenUrls.push(url);
        if (url.startsWith("https://mirror-a.example")) {
          return {
            ok: false,
            status: 429,
            headers: { get: (name) => (name.toLowerCase() === "retry-after" ? "99" : null) },
            arrayBuffer: async () => new ArrayBuffer(0),
          };
        }
        return {
          ok: true,
          status: 200,
          arrayBuffer: async () => payload,
        };
      },
    });

    expect(result.endpoint).toBe("https://mirror-b.example");
    expect(Array.from(result.data)).toEqual([1, 2, 3, 4]);
    // Retry-After: 99s must be capped at 5000ms.
    expect(delays).toEqual([5000]);
    expect(seenUrls).toHaveLength(3);

    // Non-retryable 404 aborts immediately without sleeping or failing over.
    await expect(
      fetchHfWithMirrorRetry("org/missing", "config.json", {
        endpoints: ["https://mirror-a.example", "https://mirror-b.example"],
        fetchFn: async () => ({
          ok: false,
          status: 404,
          arrayBuffer: async () => new ArrayBuffer(0),
        }),
        sleepFn: async () => {
          throw new Error("sleepFn should not be called on 404");
        },
      }),
    ).rejects.toThrow(/non-retryable HTTP 404/);
  });

  it("stays behind the lazy-load boundary in main.ts and uses compact mobile-safe badge CSS", () => {
    // Lazy-loaded via dynamic import() in main.ts
    expect(MAIN_TS).toContain('import("./hf-mirror.ts")');
    expect(MAIN_TS).not.toMatch(/^import\s+.*hf-mirror/m);

    // Compact pill badge and clean [hidden] collapsing in panels.css for 375px viewports
    expect(PANELS_CSS).toContain(".hf-mirror-badge");
    expect(PANELS_CSS).toContain(".hf-mirror-badge[hidden], #hf-mirror-reset[hidden], #hf-mirror-error[hidden]");
    expect(PANELS_CSS).toContain("display: none;");
  });
});
