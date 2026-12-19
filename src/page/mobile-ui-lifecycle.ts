// src/page/mobile-ui-lifecycle.ts (T1001, T1004, T3163.2.1):
// Theme-color meta synchronization and mobile foreground WebGPU visibility recovery.

export const THEME_COLOR_LIGHT = "#ffffff";
export const THEME_COLOR_DARK = "#0f0f11";

/**
 * T1001: Resolve the `<meta name="theme-color">` hex value from an explicit
 * `data-theme` override ("light" | "dark") or the OS `prefers-color-scheme`.
 */
export function resolveThemeColor(
  explicitTheme: string | null | undefined,
  prefersDark: boolean,
): string {
  if (explicitTheme === "light") return THEME_COLOR_LIGHT;
  if (explicitTheme === "dark") return THEME_COLOR_DARK;
  return prefersDark ? THEME_COLOR_DARK : THEME_COLOR_LIGHT;
}

/**
 * T1001: Synchronize `<meta name="theme-color">` elements with the active theme
 * so iOS Safari and Android Chrome chrome bars match light/dark mode.
 */
export function syncThemeColorMeta(
  doc: Document | undefined = typeof document !== "undefined" ? document : undefined,
  prefersDark?: boolean,
): string {
  const isDark =
    typeof prefersDark === "boolean"
      ? prefersDark
      : typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-color-scheme: dark)").matches
        : false;
  const explicit = doc?.documentElement.getAttribute("data-theme");
  const color = resolveThemeColor(explicit, isDark);
  if (!doc) return color;

  const existing = doc.querySelectorAll('meta[name="theme-color"]');
  if (explicit === "light" || explicit === "dark") {
    let primary = doc.querySelector('meta[name="theme-color"]:not([media])');
    if (!primary) {
      primary = doc.createElement("meta");
      primary.setAttribute("name", "theme-color");
      doc.head.appendChild(primary);
    }
    primary.setAttribute("content", color);
    for (const tag of existing) {
      if (tag !== primary) tag.setAttribute("content", color);
    }
  } else {
    for (const tag of existing) {
      const media = tag.getAttribute("media") ?? "";
      if (media.includes("dark")) tag.setAttribute("content", THEME_COLOR_DARK);
      else if (media.includes("light")) tag.setAttribute("content", THEME_COLOR_LIGHT);
      else tag.setAttribute("content", color);
    }
  }
  return color;
}

/**
 * T1001: Keep `<meta name="theme-color">` in sync with `prefers-color-scheme`
 * changes and manual `data-theme` toggles on `<html>`.
 */
export function mountThemeColorSync(): void {
  if (typeof document === "undefined" || typeof window === "undefined") return;
  syncThemeColorMeta(document);
  if (typeof window.matchMedia === "function") {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onSchemeChange = () => {
      syncThemeColorMeta(document, mq.matches);
    };
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", onSchemeChange);
    }
  }
  const observer = new MutationObserver(() => {
    syncThemeColorMeta(document);
  });
  observer.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme"],
  });
}

/** T1004: Minimum hidden duration (ms) before probing foreground WebGPU/Worker liveness. */
export const BACKGROUND_EVICTION_MS = 30_000;

export interface ForegroundHealthProbeInput {
  readonly hiddenDurationMs: number;
  readonly modelLoaded: boolean;
  readonly generating: boolean;
  readonly minHiddenMs?: number;
}

/**
 * T1004: Decide whether returning from a background tab warrants checking
 * WebGPU adapter / worker liveness (mobile browsers often evict GPU contexts).
 */
export function shouldProbeForegroundHealth(input: ForegroundHealthProbeInput): boolean {
  const threshold = input.minHiddenMs ?? BACKGROUND_EVICTION_MS;
  if (!input.modelLoaded && !input.generating) return false;
  return input.hiddenDurationMs >= threshold;
}

export interface GpuAdapterProbeLike {
  requestAdapter?: () => Promise<unknown | null>;
}

/**
 * T1004: Probe whether WebGPU can still provide a live adapter after returning
 * from a background tab.
 */
export async function probeWebGpuAdapterHealth(
  gpuObj: GpuAdapterProbeLike | undefined,
): Promise<"ok" | "unavailable" | "lost"> {
  if (!gpuObj || typeof gpuObj.requestAdapter !== "function") return "unavailable";
  try {
    const adapter = await gpuObj.requestAdapter();
    return adapter ? "ok" : "lost";
  } catch (error) {
    console.warn(`mobile-ui: WebGPU adapter health probe failed (${error instanceof Error ? error.message : String(error)}): reporting lost`);
    return "lost";
  }
}

export interface VisibilityRecoveryHooks {
  readonly isModelLoaded: () => boolean;
  readonly isGenerating: () => boolean;
  readonly onRecoverNeeded: (reason: "webgpu-lost") => void;
  readonly minHiddenMs?: number;
}

/**
 * T1004: Listen to `visibilitychange` and trigger recovery UI if mobile
 * background suspension evicted the WebGPU adapter.
 */
export function mountVisibilityRecoveryUI(hooks: VisibilityRecoveryHooks): () => void {
  if (typeof document === "undefined") return () => {};
  let hiddenAt: number | null = document.hidden ? Date.now() : null;
  let probing = false;

  const onVisibilityChange = (): void => {
    if (document.hidden) {
      hiddenAt = Date.now();
      return;
    }
    const elapsed = hiddenAt === null ? 0 : Date.now() - hiddenAt;
    hiddenAt = null;
    if (
      probing ||
      !shouldProbeForegroundHealth({
        hiddenDurationMs: elapsed,
        modelLoaded: hooks.isModelLoaded(),
        generating: hooks.isGenerating(),
        minHiddenMs: hooks.minHiddenMs,
      })
    ) {
      return;
    }
    const rawGpu =
      typeof navigator !== "undefined" && "gpu" in navigator
        ? Reflect.get(navigator, "gpu")
        : undefined;
    const reqAdapter =
      rawGpu && typeof rawGpu === "object" ? Reflect.get(rawGpu, "requestAdapter") : undefined;
    const gpuObj: GpuAdapterProbeLike | undefined =
      rawGpu && typeof rawGpu === "object" && typeof reqAdapter === "function"
        ? {
            requestAdapter: () => Promise.resolve(Reflect.apply(reqAdapter, rawGpu, [])),
          }
        : undefined;
    probing = true;
    void probeWebGpuAdapterHealth(gpuObj)
      .then((status) => {
        if (status === "lost") {
          hooks.onRecoverNeeded("webgpu-lost");
        }
      })
      .finally(() => {
        probing = false;
      });
  };

  document.addEventListener("visibilitychange", onVisibilityChange);
  return () => {
    document.removeEventListener("visibilitychange", onVisibilityChange);
  };
}
