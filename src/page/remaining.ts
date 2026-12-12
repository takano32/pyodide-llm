// src/page/remaining.ts (T553): how long the fetch of a model has left, from the bytes the worker says have arrived and
// the times they were said at (model.ts holds what the reports so far say). The form is naidan's
// (src/features/llama-cpp-browser/hugging-face/download-estimate.ts at 852bdeab, MIT, Ryo Ota: no line of it is
// copied): the speed is an average of what each report adds, weighted by the time it covers so that it forgets the
// speed of about 10 seconds ago (a weight of 1 − e^(−seconds / 10)), and nothing is said for the first 3 seconds, nor
// while nothing arrived for 10 seconds, nor while the speed is not known. Pure: the clock is the caller's, and Node
// imports this file as it is (tests/contracts/page-parts-check.ts).
import type { Arriving } from "./model.ts";

const MEMORY = 10, FIRST = 3, STILL = 10;  // seconds

/** A report of `bytes` arrived at `now` (ms). A first report, or one of fewer bytes than the last (a fetch begun again),
 * begins anew. For its first 10 seconds the speed is the plain average since the first report (a weighted one would
 * hold on to the first report's alone), and from then on the weighted one. */
export function advanced(was: Arriving | undefined, bytes: number, now: number): Arriving {
  if (!was || bytes < was.bytes) return { began: now, first: bytes, at: now, bytes, moved: now };
  const seconds = (now - was.at) / 1000;
  if (seconds <= 0) return was;  // (the bytes count in the next report's share)
  const moved = bytes > was.bytes ? now : was.moved;
  const speed = now - was.began <= MEMORY * 1000 || was.speed === undefined ? ((bytes - was.first) / (now - was.began)) * 1000
    : was.speed + (1 - Math.exp(-seconds / MEMORY)) * ((bytes - was.bytes) / seconds - was.speed);
  return { ...was, at: now, bytes, moved, speed };
}

/** The seconds left to fetch `total` bytes at `now`, or undefined where nothing is to be said yet (or any more). */
export function secondsLeft(arriving: Arriving | undefined, total: number, now: number) {
  if (!arriving || !arriving.speed || arriving.speed <= 0 || arriving.bytes >= total) return undefined;
  if (now - arriving.began < FIRST * 1000 || now - arriving.moved >= STILL * 1000) return undefined;
  return Math.max(1, (total - arriving.bytes) / arriving.speed);
}

/** How the status line says it (the owner's words, T553): " · about 40 s left", or nothing. Whole seconds under 10,
 * fives under a minute, tens above: the estimate moves with the line, and a number that jumps by one each report reads
 * as more than it knows. */
export function leftSaid(seconds: number | undefined) {
  if (seconds === undefined) return "";
  const step = seconds < 10 ? 1 : seconds < 60 ? 5 : 10;
  return ` · about ${Math.max(1, Math.round(seconds / step) * step)} s left`;
}

/** How long after the last report a line that says the time left no longer holds (nothing arrived meanwhile). */
export const STILL_MS = STILL * 1000;

/** T1307: Current smoothed transfer speed in bytes/sec, or undefined while stalled or unknown. */
export function speedBytesPerSecond(arriving: Arriving | undefined, now: number): number | undefined {
  if (!arriving || !arriving.speed || arriving.speed <= 0) return undefined;
  if (now - arriving.moved >= STILL * 1000) return undefined;
  return arriving.speed;
}

/** T1307: Format transfer speed in MB/s (e.g. "12.4 MB/s") or empty string when unavailable. */
export function formatSpeedMb(bytesPerSecond: number | undefined): string {
  if (!bytesPerSecond || bytesPerSecond <= 0 || !Number.isFinite(bytesPerSecond)) return "";
  return `${(bytesPerSecond / 1e6).toFixed(1)} MB/s`;
}

/** T1307: Format remaining time as compact ETA (e.g. "45s" or "2m 10s"), or empty string when unavailable. */
export function formatEta(seconds: number | undefined): string {
  if (seconds === undefined || !Number.isFinite(seconds) || seconds <= 0) return "";
  const total = Math.max(1, Math.round(seconds));
  if (total < 60) return `${total}s`;
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}m ${String(secs).padStart(2, "0")}s`;
}

// T1347: Boot-phase classification and skeleton stepper (Pyodide -> Kernels -> Model -> Ready).
export type BootPhaseId = "pyodide" | "kernels" | "model" | "ready";

export interface BootPhaseStep {
  readonly id: Exclude<BootPhaseId, "ready">;
  readonly label: string;
  readonly state: "pending" | "active" | "done";
}

const PHASE_ORDER: readonly Exclude<BootPhaseId, "ready">[] = ["pyodide", "kernels", "model"];

export function inferBootPhase(statusText: string): BootPhaseId {
  const lower = statusText.toLowerCase();
  if (!lower.trim()) return "pyodide";
  if (lower.includes("ready") || lower.includes("準備完了")) return "ready";
  if (
    lower.includes("kernel") ||
    lower.includes("wasm") ||
    lower.includes("simd") ||
    lower.includes("shader") ||
    lower.includes("webgpu") ||
    lower.includes("カーネル")
  ) {
    return "kernels";
  }
  if (
    lower.includes("download") ||
    lower.includes("convert") ||
    lower.includes("weight") ||
    lower.includes("model") ||
    lower.includes("tokenizer") ||
    lower.includes("loading ") ||
    lower.includes("モデル") ||
    lower.includes("ダウンロード")
  ) {
    if (lower.includes("pyodide") || lower.includes("python")) return "pyodide";
    return "model";
  }
  if (lower.includes("pyodide") || lower.includes("python") || lower.includes("numpy")) {
    return "pyodide";
  }
  return "model";
}

export function buildBootPhaseSteps(
  activePhase: BootPhaseId,
  locale: "ja" | "en" = "ja",
): BootPhaseStep[] {
  const labels: Record<Exclude<BootPhaseId, "ready">, string> =
    locale === "en"
      ? { pyodide: "Fetch Pyodide", kernels: "Load Kernels", model: "Prepare Model" }
      : { pyodide: "Pyodide 取得", kernels: "カーネル読込", model: "モデル準備" };

  const activeIdx = activePhase === "ready" ? PHASE_ORDER.length : PHASE_ORDER.indexOf(activePhase);
  return PHASE_ORDER.map((id, idx) => ({
    id,
    label: labels[id],
    state: idx < activeIdx ? "done" : idx === activeIdx ? "active" : "pending",
  }));
}

export function renderBootPhaseStepperHtml(
  activePhase: BootPhaseId,
  locale: "ja" | "en" = "ja",
): string {
  const steps = buildBootPhaseSteps(activePhase, locale);
  const items = steps
    .map(
      (s) =>
        `<span class="boot-phase-step" data-phase="${s.id}" data-state="${s.state}">${s.label}</span>`,
    )
    .join(`<span class="boot-phase-sep" aria-hidden="true">→</span>`);
  const skeleton =
    activePhase === "ready" ? "" : `<span class="boot-skeleton-bar" aria-hidden="true"></span>`;
  return `<div class="boot-phase-stepper" role="status" aria-live="polite" data-active-phase="${activePhase}">${items}${skeleton}</div>`;
}
