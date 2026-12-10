// src/page/thermal-badge.ts (T931.2.2, T931.2.3): Mobile thermal throttle monitor & subtle UI badge.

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
  const el = document.getElementById("thermal-badge");
  if (!el) return;
  const label = thermalBadgeText(snapshot);
  el.textContent = label;
  el.hidden = !label;
  el.setAttribute("data-thermal-state", snapshot.state);
}
