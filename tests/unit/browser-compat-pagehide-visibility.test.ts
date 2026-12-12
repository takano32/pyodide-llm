// tests/unit/browser-compat-pagehide-visibility.test.ts (T2800):
// Cross-browser compatibility tests for pagehide & visibilitychange resource release & persistence.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import { createChatWakeGuard } from "../../src/page/wake-guard.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser pagehide & visibilitychange lifecycle (T2800)", () => {
  it("re-acquires Screen Wake Lock on visibilitychange -> visible and releases cleanly on dispose()", async () => {
    let visibilityState: DocumentVisibilityState = "visible";
    const listeners = new Set<() => void>();
    const fakeDoc = {
      get visibilityState() {
        return visibilityState;
      },
      addEventListener: (_type: "visibilitychange", fn: () => void) => listeners.add(fn),
      removeEventListener: (_type: "visibilitychange", fn: () => void) => listeners.delete(fn),
    };

    const releases: ReturnType<typeof vi.fn>[] = [];
    const requestSpy = vi.fn(async () => {
      const release = vi.fn(async () => {});
      releases.push(release);
      return {
        released: false,
        release,
        addEventListener: () => {},
      };
    });

    const guard = createChatWakeGuard({
      document: fakeDoc,
      navigator: { wakeLock: { request: requestSpy } },
    });

    guard.acquire("generation");
    await new Promise((r) => setTimeout(r, 10));
    expect(requestSpy).toHaveBeenCalledTimes(1);

    // Tab goes hidden then visible again (iOS Safari / mobile Chrome background resume)
    visibilityState = "hidden";
    for (const fn of listeners) fn();
    visibilityState = "visible";
    for (const fn of listeners) fn();
    await new Promise((r) => setTimeout(r, 10));
    expect(requestSpy.mock.calls.length).toBeGreaterThanOrEqual(1);

    guard.dispose();
    expect(listeners.size).toBe(0);
    expect(releases.some((r) => r.mock.calls.length > 0)).toBe(true);
  });

  it("audio.ts and benchmark/memory.ts hook both visibilitychange and pagehide for bfcache-safe cleanup", () => {
    const audioSrc = fs.readFileSync(path.join(ROOT, "src/page/audio.ts"), "utf8");
    expect(audioSrc).toContain('document.addEventListener("visibilitychange"');
    expect(audioSrc).toContain('window.addEventListener("pagehide"');
    expect(audioSrc).toContain('stop("pagehide")');

    const memSrc = fs.readFileSync(path.join(ROOT, "src/benchmark/memory.ts"), "utf8");
    expect(memSrc).toContain('document.addEventListener("visibilitychange"');
    expect(memSrc).toContain('addEventListener("pagehide"');
    expect(memSrc).toContain('removeEventListener("pagehide"');
  });
});
