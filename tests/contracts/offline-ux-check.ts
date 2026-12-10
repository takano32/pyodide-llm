// tests/contracts/offline-ux-check.ts (T914.1.1, T914.2):
// Verifies Web App Manifest, standalone icon, HTML manifest references across all pages,
// and offline state detection / uncached model guidance helpers.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { attachOfflineListener, isBrowserOffline, offlineUncachedMessage } from "../../src/page/offline.ts";
import { isOffline } from "../../src/page/store.ts";

const root = fileURLToPath(new URL("../..", import.meta.url));

// 1. Web App Manifest & icon validation (T914.1.1)
const manifestPath = path.join(root, "public/manifest.webmanifest");
assert.ok(fs.existsSync(manifestPath), "public/manifest.webmanifest must exist");
const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8")) as {
  name?: string;
  short_name?: string;
  start_url?: string;
  scope?: string;
  display?: string;
  theme_color?: string;
  background_color?: string;
  icons?: { src: string; sizes: string; type: string }[];
};
assert.equal(manifest.name, "Pyodide LLM");
assert.equal(manifest.display, "standalone");
assert.equal(manifest.start_url, "./");
assert.equal(manifest.scope, "./");
assert.ok(typeof manifest.theme_color === "string" && manifest.theme_color.startsWith("#"));
assert.ok(Array.isArray(manifest.icons) && manifest.icons.length >= 1);
for (const icon of manifest.icons) {
  const iconFile = path.join(root, "public", icon.src.replace(/^\.\//, ""));
  assert.ok(fs.existsSync(iconFile), `manifest icon must exist: ${icon.src}`);
}

// 2. All HTML entry points reference manifest.webmanifest and theme-color
for (const [htmlFile, expectedHref] of [
  ["index.html", "manifest.webmanifest"],
  ["benchmark/index.html", "../manifest.webmanifest"],
  ["decide/index.html", "../manifest.webmanifest"],
] as const) {
  const html = fs.readFileSync(path.join(root, htmlFile), "utf8");
  assert.ok(
    html.includes(`<link rel="manifest" href="${expectedHref}" />`),
    `${htmlFile} must link ${expectedHref}`,
  );
  assert.ok(
    html.includes('<meta name="theme-color"'),
    `${htmlFile} must include theme-color meta tag`,
  );
}

// 3. Offline detection & event listener (T914.2.1)
assert.equal(isBrowserOffline({ onLine: false }), true);
assert.equal(isBrowserOffline({ onLine: true }), false);
assert.equal(isBrowserOffline({}), false);

const listeners = new Map<string, Set<() => void>>();
const fakeWindow = {
  addEventListener(type: string, fn: () => void) {
    const set = listeners.get(type) ?? new Set<() => void>();
    set.add(fn);
    listeners.set(type, set);
  },
  removeEventListener(type: string, fn: () => void) {
    listeners.get(type)?.delete(fn);
  },
};
const observed: boolean[] = [];
const detach = attachOfflineListener(fakeWindow, { onLine: true }, (v) => observed.push(v));
assert.equal(isOffline.value, false);
for (const fn of listeners.get("offline") ?? []) fn();
assert.equal(isOffline.value, true);
for (const fn of listeners.get("online") ?? []) fn();
assert.equal(isOffline.value, false);
assert.deepEqual(observed, [false, true, false]);
detach();
assert.equal(listeners.get("offline")?.size ?? 0, 0);
assert.equal(listeners.get("online")?.size ?? 0, 0);

// 4. Uncached model offline guidance message (T914.2.3)
const withSaved = offlineUncachedMessage("Qwen3 0.6B", 2);
assert.match(withSaved, /Qwen3 0\.6B/);
assert.match(withSaved, /2 件/);
const withoutSaved = offlineUncachedMessage("Qwen3 0.6B", 0);
assert.match(withoutSaved, /Qwen3 0\.6B/);
assert.match(withoutSaved, /ローカルファイル/);

console.log("offline-ux-check: ok (manifest + 3 HTML pages + offline listener + uncached guidance verified)");
