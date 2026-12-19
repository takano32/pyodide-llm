// src/page/thermal-badge.ts (T931.2.2, T931.2.3, T3158.2.2): Mobile thermal throttle monitor & subtle UI badge.

export type ThermalState = "nominal" | "throttled" | "recovering";

export interface ThermalSnapshot {
  state: ThermalState;
  recentTps: number;
  baselineTps: number;
  ratio: number;
  recommendedThreads: number;
  recommendedBatch: number;
  changed: boolean;
}

export const THERMAL_UPDATE_EVENT = "pyodide:thermal";

/** Validate an unknown payload before updating the thermal badge UI. */
export function isThermalSnapshot(value: unknown): value is ThermalSnapshot {
  if (typeof value !== "object" || value === null) return false;
  const state = Reflect.get(value, "state");
  if (state !== "nominal" && state !== "throttled" && state !== "recovering") return false;
  const recentTps = Reflect.get(value, "recentTps");
  const baselineTps = Reflect.get(value, "baselineTps");
  const ratio = Reflect.get(value, "ratio");
  const recommendedThreads = Reflect.get(value, "recommendedThreads");
  const recommendedBatch = Reflect.get(value, "recommendedBatch");
  const changed = Reflect.get(value, "changed");
  return (
    typeof recentTps === "number" &&
    Number.isFinite(recentTps) &&
    typeof baselineTps === "number" &&
    Number.isFinite(baselineTps) &&
    typeof ratio === "number" &&
    Number.isFinite(ratio) &&
    typeof recommendedThreads === "number" &&
    Number.isFinite(recommendedThreads) &&
    typeof recommendedBatch === "number" &&
    Number.isFinite(recommendedBatch) &&
    typeof changed === "boolean"
  );
}

/** Subtle status badge text for thermal adaptation (empty string when nominal) */
export function thermalBadgeText(snapshot: ThermalSnapshot): string {
  if (snapshot.state === "throttled") {
    return `Thermal throttle: reduced load (${snapshot.recommendedThreads}T / B${snapshot.recommendedBatch})`;
  }
  if (snapshot.state === "recovering") {
    return `Thermal recovering (${snapshot.recommendedThreads}T / B${snapshot.recommendedBatch})`;
  }
  return "";
}

/** Mount subtle thermal status badge updater onto #thermal-badge */
export function updateThermalBadgeElement(snapshot: ThermalSnapshot): void {
  if (typeof document === "undefined") return;
  const el = document.getElementById("thermal-badge");
  if (!el) return;
  const label = thermalBadgeText(snapshot);
  el.textContent = label;
  el.hidden = !label;
  el.setAttribute("data-thermal-state", snapshot.state);
}

/** Subscribe #thermal-badge to pyodide:thermal CustomEvents with pagehide cleanup. */
export function mountThermalBadgeUI(
  target: EventTarget | null = typeof document !== "undefined" ? document : null,
): () => void {
  if (!target || typeof document === "undefined") return () => undefined;
  const onThermal = (ev: Event): void => {
    const detail = Reflect.get(ev, "detail");
    if (isThermalSnapshot(detail)) {
      updateThermalBadgeElement(detail);
    }
  };
  target.addEventListener(THERMAL_UPDATE_EVENT, onThermal);
  const cleanup = (): void => {
    target.removeEventListener(THERMAL_UPDATE_EVENT, onThermal);
  };
  if (typeof window !== "undefined") {
    window.addEventListener("pagehide", cleanup, { once: true });
  }
  return cleanup;
}
