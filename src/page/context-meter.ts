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
