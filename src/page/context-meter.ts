// Context window usage meter & automatic compression toast notification (T936.2).

export const CONTEXT_WARN_RATIO = 0.85;

export type ContextMeterState = {
  used: number;
  max: number;
  ratio: number;
  percent: number;
  warning: boolean;
  label: string;
  tooltip: string;
};

export function computeContextMeterState(used: number, max: number): ContextMeterState {
  const safeMax = Math.max(1, Math.floor(max));
  const safeUsed = Math.max(0, Math.floor(used));
  const ratio = Math.min(1, safeUsed / safeMax);
  const percent = Math.round(ratio * 100);
  const warning = ratio >= CONTEXT_WARN_RATIO;
  const label = `Context: ${safeUsed.toLocaleString()} / ${safeMax.toLocaleString()} (${percent}%)`;
  const tooltip = warning
    ? "Context is above 85%: Attention Sink / automatic middle-turn compression will activate to keep generation running."
    : "Current prompt + response tokens against model context limit.";
  return { used: safeUsed, max: safeMax, ratio, percent, warning, label, tooltip };
}

export function formatCompressionToast(droppedTokens: number): string {
  const n = Math.max(0, Math.floor(droppedTokens));
  return `Context compressed automatically (${n.toLocaleString()} tokens compacted)`;
}

export type ContextMeterHandle = {
  update(used: number, max: number): ContextMeterState;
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
    update(used: number, max: number): ContextMeterState {
      const state = computeContextMeterState(used, max);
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
