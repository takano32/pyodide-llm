// Context window usage meter & automatic compression toast notification (T936.2, T1190).

export const CONTEXT_WARN_RATIO = 0.85;

export type HybridContextMemoryInfo = {
  totalLayers: number;
  attendingLayers: number;
  kvBytes: number;
  recurrentStateBytes?: number;
};

export type ContextMeterState = {
  used: number;
  max: number;
  ratio: number;
  percent: number;
  warning: boolean;
  label: string;
  tooltip: string;
  kvBytes?: number;
  recurrentStateBytes?: number;
  attendingLayers?: number;
  totalLayers?: number;
  isHybrid?: boolean;
  isConstantMemory?: boolean;
};

function formatMiB(bytes: number): string {
  const safe = Math.max(0, Number.isFinite(bytes) ? bytes : 0);
  const mib = safe / (1024 * 1024);
  return mib >= 10 ? `${mib.toFixed(1)} MiB` : `${mib.toFixed(2)} MiB`;
}

export function computeContextMeterState(
  used: number,
  max: number,
  memory?: HybridContextMemoryInfo,
): ContextMeterState {
  const safeMax = Math.max(1, Math.floor(max));
  const safeUsed = Math.max(0, Math.floor(used));
  const ratio = Math.min(1, safeUsed / safeMax);
  const percent = Math.round(ratio * 100);

  if (!memory) {
    const warning = ratio >= CONTEXT_WARN_RATIO;
    const label = `Context: ${safeUsed.toLocaleString()} / ${safeMax.toLocaleString()} (${percent}%)`;
    const tooltip = warning
      ? "Context is above 85%: Attention Sink / automatic middle-turn compression will activate to keep generation running."
      : "Current prompt + response tokens against model context limit.";
    return { used: safeUsed, max: safeMax, ratio, percent, warning, label, tooltip };
  }

  const totalLayers = Math.max(0, Math.floor(memory.totalLayers));
  const attendingLayers = Math.max(0, Math.min(totalLayers, Math.floor(memory.attendingLayers)));
  const constantLayers = Math.max(0, totalLayers - attendingLayers);
  const kvBytes = attendingLayers === 0 ? 0 : Math.max(0, Math.floor(memory.kvBytes));
  const recurrentStateBytes = Math.max(0, Math.floor(memory.recurrentStateBytes ?? 0));
  const isConstantMemory = totalLayers > 0 && attendingLayers === 0;
  const isHybrid = attendingLayers > 0 && constantLayers > 0;
  const warning = isConstantMemory ? false : ratio >= CONTEXT_WARN_RATIO;

  let label: string;
  let tooltip: string;
  if (isConstantMemory) {
    label = `Context: ${safeUsed.toLocaleString()} tokens (O(1) state: ${formatMiB(recurrentStateBytes)})`;
    tooltip = `Constant-memory recurrent model (${totalLayers} state layers, 0 KV layers): memory stays fixed at ${formatMiB(recurrentStateBytes)} regardless of context length.`;
  } else if (isHybrid) {
    const statePart = recurrentStateBytes > 0 ? ` + ${formatMiB(recurrentStateBytes)} state` : "";
    label = `Context: ${safeUsed.toLocaleString()} / ${safeMax.toLocaleString()} (${percent}%, KV ${formatMiB(kvBytes)}${statePart})`;
    tooltip = warning
      ? `Context is above 85% (hybrid: ${attendingLayers}/${totalLayers} Attention KV layers, ${constantLayers} constant-memory layers): Attention Sink / compression will activate.`
      : `Hybrid model: KV cache grows only on ${attendingLayers}/${totalLayers} Attention layers (${formatMiB(kvBytes)}); ${constantLayers} layers use fixed O(1) state.`;
  } else {
    label = `Context: ${safeUsed.toLocaleString()} / ${safeMax.toLocaleString()} (${percent}%, KV ${formatMiB(kvBytes)})`;
    tooltip = warning
      ? "Context is above 85%: Attention Sink / automatic middle-turn compression will activate to keep generation running."
      : `Current prompt + response tokens against model context limit (KV cache: ${formatMiB(kvBytes)} across ${attendingLayers} layers).`;
  }

  return {
    used: safeUsed,
    max: safeMax,
    ratio,
    percent,
    warning,
    label,
    tooltip,
    kvBytes,
    recurrentStateBytes,
    attendingLayers,
    totalLayers,
    isHybrid,
    isConstantMemory,
  };
}

export function formatCompressionToast(droppedTokens: number): string {
  const n = Math.max(0, Math.floor(droppedTokens));
  return `Context compressed automatically (${n.toLocaleString()} tokens compacted)`;
}

export type ContextMeterHandle = {
  update(used: number, max: number, memory?: HybridContextMemoryInfo): ContextMeterState;
  notifyCompressed(droppedTokens: number): void;
};

let activeMeter: ContextMeterHandle | null = null;

export function getContextMeter(): ContextMeterHandle | null {
  return activeMeter;
}

export function mountContextMeterUI(): ContextMeterHandle {
  const container = document.getElementById("context-meter");
  const bar = document.getElementById("context-meter-bar");
  const labelEl = document.getElementById("context-meter-label");
  const toastEl = document.getElementById("context-toast");
  let toastTimer: ReturnType<typeof setTimeout> | null = null;

  const handle: ContextMeterHandle = {
    update(used: number, max: number, memory?: HybridContextMemoryInfo): ContextMeterState {
      const state = computeContextMeterState(used, max, memory);
      if (container) {
        container.hidden = false;
        container.classList.toggle("ctx-warn", state.warning);
        container.title = state.tooltip;
      }
      if (bar instanceof HTMLElement) {
        bar.style.width = `${state.percent}%`;
        bar.setAttribute("aria-valuenow", String(state.used));
        bar.setAttribute("aria-valuemax", String(state.max));
      }
      if (labelEl) labelEl.textContent = state.label;
      return state;
    },
    notifyCompressed(droppedTokens: number): void {
      if (!toastEl) return;
      toastEl.textContent = formatCompressionToast(droppedTokens);
      toastEl.hidden = false;
      if (toastTimer !== null) clearTimeout(toastTimer);
      toastTimer = setTimeout(() => {
        toastEl.hidden = true;
      }, 6000);
    },
  };

  activeMeter = handle;
  return handle;
}

const FAST_SAMPLE_LIMIT_CHARS = 8_192;

/** T1373: O(1)-capped fast draft token estimator that avoids full-string scans on large pastes. */
export function estimateDraftTokensFast(text: string): number {
  const len = text.length;
  if (len === 0) return 0;

  let sample = text;
  let scale = 1;
  if (len > FAST_SAMPLE_LIMIT_CHARS) {
    const sliceLen = Math.floor(FAST_SAMPLE_LIMIT_CHARS / 3);
    const midStart = Math.floor((len - sliceLen) / 2);
    sample =
      text.slice(0, sliceLen) +
      text.slice(midStart, midStart + sliceLen) +
      text.slice(len - sliceLen);
    scale = len / sample.length;
  }

  let cjkCount = 0;
  let asciiCount = 0;
  for (let i = 0; i < sample.length; i += 1) {
    const code = sample.charCodeAt(i);
    if (
      (code >= 0x3040 && code <= 0x30ff) ||
      (code >= 0x3400 && code <= 0x9fff) ||
      (code >= 0xac00 && code <= 0xd7af)
    ) {
      cjkCount += 1;
    } else if (code > 0x20) {
      asciiCount += 1;
    }
  }
  // Empirically: CJK averages ~0.75 tokens/char; Latin/code averages ~0.25 tokens/char.
  const sampledTokens = cjkCount * 0.75 + asciiCount * 0.25;
  return Math.max(1, Math.round(sampledTokens * scale));
}

/** T1373: Scale input debounce delay by draft length to keep long-prompt typing jank-free. */
export function computeAdaptiveDebounceMs(charLength: number): number {
  const n = Math.max(0, Math.floor(charLength));
  if (n < 1_000) return 80;
  if (n < 8_000) return 180;
  if (n < 32_000) return 320;
  return 480;
}

export type DebouncedTokenEstimator = {
  schedule(text: string): number;
  flush(): void;
  cancel(): void;
  pending(): boolean;
};

/** T1373: Adaptive debounced draft token estimator for #context-meter live input tracking. */
export function createDebouncedTokenEstimator(
  onEstimate: (tokens: number, text: string) => void,
  options?: {
    estimate?: (text: string) => number;
    delayForLength?: (len: number) => number;
  },
): DebouncedTokenEstimator {
  const estimate = options?.estimate ?? estimateDraftTokensFast;
  const delayForLength = options?.delayForLength ?? computeAdaptiveDebounceMs;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let latestText: string | null = null;
  let lastEmittedText: string | null = null;

  const run = (): void => {
    timer = null;
    if (latestText === null || latestText === lastEmittedText) return;
    const target = latestText;
    lastEmittedText = target;
    onEstimate(estimate(target), target);
  };

  return {
    schedule(text: string): number {
      latestText = text;
      if (timer !== null) clearTimeout(timer);
      if (text === lastEmittedText) {
        timer = null;
        return 0;
      }
      const delay = delayForLength(text.length);
      timer = setTimeout(run, delay);
      return delay;
    },
    flush(): void {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      run();
    },
    cancel(): void {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      latestText = null;
    },
    pending(): boolean {
      return timer !== null;
    },
  };
}
