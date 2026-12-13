// Context window usage meter & automatic compression toast notification (T936.2, T1190).

export const CONTEXT_WARN_RATIO = 0.85;

export type HybridContextMemoryInfo = {
  totalLayers: number;
  attendingLayers: number;
  kvBytes: number;
  recurrentStateBytes?: number;
};

export const DEFAULT_IMAGE_BASE_TOKENS = 85;
export const DEFAULT_IMAGE_TILE_TOKENS = 170;
export const DEFAULT_IMAGE_TILE_SIZE = 512;
export const DEFAULT_MAX_IMAGE_TILES = 16;
export const DEFAULT_UNKNOWN_IMAGE_TOKENS = 256;

export type ImageTokenEstimateInput = {
  width?: number;
  height?: number;
  patchSize?: number;
  tokensPerTile?: number;
  baseTokens?: number;
};

export type ImageAttachmentMeterInfo = {
  imageCount?: number;
  imageTokens?: number;
};

export type PreSendTokenEstimate = {
  textTokens: number;
  imageTokens: number;
  imageCount: number;
  historyTokens: number;
  totalTokens: number;
};

export type PreSendContextMeterInput = {
  text?: string;
  historyTokens?: number;
  images?: number | readonly ImageTokenEstimateInput[];
  max: number;
  memory?: HybridContextMemoryInfo;
};

export type ContextMeterState = {
  used: number;
  max: number;
  ratio: number;
  percent: number;
  warning: boolean;
  label: string;
  tooltip: string;
  imageCount?: number;
  imageTokens?: number;
  kvBytes?: number;
  recurrentStateBytes?: number;
  attendingLayers?: number;
  totalLayers?: number;
  isHybrid?: boolean;
  isConstantMemory?: boolean;
};

/** T2881: Estimate vision token consumption for a single attached image from dimensions/tile budget. */
export function estimateImageTokens(image?: ImageTokenEstimateInput): number {
  const width = image?.width;
  const height = image?.height;
  if (
    typeof width !== "number" ||
    typeof height !== "number" ||
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0
  ) {
    return DEFAULT_UNKNOWN_IMAGE_TOKENS;
  }
  const tileSize = Math.max(64, Math.floor(image?.patchSize ?? DEFAULT_IMAGE_TILE_SIZE));
  const tokensPerTile = Math.max(1, Math.floor(image?.tokensPerTile ?? DEFAULT_IMAGE_TILE_TOKENS));
  const baseTokens = Math.max(0, Math.floor(image?.baseTokens ?? DEFAULT_IMAGE_BASE_TOKENS));
  const rawTiles = Math.ceil(width / tileSize) * Math.ceil(height / tileSize);
  const tiles = Math.max(1, Math.min(DEFAULT_MAX_IMAGE_TILES, rawTiles));
  return baseTokens + tiles * tokensPerTile;
}

/** T2881: Estimate total vision tokens for an image count or list of image dimensions. */
export function estimateAttachedImagesTokens(
  images: number | readonly ImageTokenEstimateInput[],
): number {
  if (typeof images === "number") {
    if (!Number.isFinite(images) || images <= 0) return 0;
    return Math.floor(images) * DEFAULT_UNKNOWN_IMAGE_TOKENS;
  }
  let total = 0;
  for (const img of images) {
    total += estimateImageTokens(img);
  }
  return total;
}

/** T2881: Compute combined pre-send token estimate across history, draft text, and attached images. */
export function estimatePreSendTokens(
  text: string,
  images: number | readonly ImageTokenEstimateInput[] = 0,
  historyTokens = 0,
): PreSendTokenEstimate {
  const safeHistory =
    Number.isFinite(historyTokens) && historyTokens > 0 ? Math.floor(historyTokens) : 0;
  const textTokens = estimateDraftTokensFast(text);
  const imageCount =
    typeof images === "number"
      ? Number.isFinite(images) && images > 0
        ? Math.floor(images)
        : 0
      : images.length;
  const imageTokens = estimateAttachedImagesTokens(images);
  return {
    textTokens,
    imageTokens,
    imageCount,
    historyTokens: safeHistory,
    totalTokens: safeHistory + textTokens + imageTokens,
  };
}

function formatMiB(bytes: number): string {
  const safe = Math.max(0, Number.isFinite(bytes) ? bytes : 0);
  const mib = safe / (1024 * 1024);
  return mib >= 10 ? `${mib.toFixed(1)} MiB` : `${mib.toFixed(2)} MiB`;
}

function formatImageAttachmentSuffix(attachment?: ImageAttachmentMeterInfo): {
  imageCount: number;
  imageTokens: number;
  labelSuffix: string;
  tooltipSuffix: string;
} {
  const imageCount = Math.max(0, Math.floor(attachment?.imageCount ?? 0));
  const imageTokens = Math.max(0, Math.floor(attachment?.imageTokens ?? 0));
  if (imageTokens <= 0 && imageCount <= 0) {
    return { imageCount: 0, imageTokens: 0, labelSuffix: "", tooltipSuffix: "" };
  }
  const imgWord = imageCount === 1 ? "image" : "images";
  const labelSuffix =
    imageCount > 0
      ? `, ${imageCount} img ~${imageTokens.toLocaleString()} tok`
      : `, img ~${imageTokens.toLocaleString()} tok`;
  const tooltipSuffix =
    imageCount > 0
      ? ` Includes ~${imageTokens.toLocaleString()} estimated tokens for ${imageCount} attached ${imgWord}.`
      : ` Includes ~${imageTokens.toLocaleString()} estimated tokens for attached images.`;
  return { imageCount, imageTokens, labelSuffix, tooltipSuffix };
}

export function computeContextMeterState(
  used: number,
  max: number,
  memory?: HybridContextMemoryInfo,
  attachment?: ImageAttachmentMeterInfo,
): ContextMeterState {
  const safeMax = Math.max(1, Math.floor(max));
  const safeUsed = Math.max(0, Math.floor(used));
  const ratio = Math.min(1, safeUsed / safeMax);
  const percent = Math.round(ratio * 100);
  const imgInfo = formatImageAttachmentSuffix(attachment);

  if (!memory) {
    const warning = ratio >= CONTEXT_WARN_RATIO;
    const label = `Context: ${safeUsed.toLocaleString()} / ${safeMax.toLocaleString()} (${percent}%${imgInfo.labelSuffix})`;
    const baseTooltip = warning
      ? "Context is above 85%: Attention Sink / automatic middle-turn compression will activate to keep generation running."
      : "Current prompt + response tokens against model context limit.";
    return {
      used: safeUsed,
      max: safeMax,
      ratio,
      percent,
      warning,
      label,
      tooltip: `${baseTooltip}${imgInfo.tooltipSuffix}`,
      ...(imgInfo.imageCount > 0 ? { imageCount: imgInfo.imageCount } : {}),
      ...(imgInfo.imageTokens > 0 ? { imageTokens: imgInfo.imageTokens } : {}),
    };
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
    label = `Context: ${safeUsed.toLocaleString()} tokens (O(1) state: ${formatMiB(recurrentStateBytes)}${imgInfo.labelSuffix})`;
    tooltip = `Constant-memory recurrent model (${totalLayers} state layers, 0 KV layers): memory stays fixed at ${formatMiB(recurrentStateBytes)} regardless of context length.${imgInfo.tooltipSuffix}`;
  } else if (isHybrid) {
    const statePart = recurrentStateBytes > 0 ? ` + ${formatMiB(recurrentStateBytes)} state` : "";
    label = `Context: ${safeUsed.toLocaleString()} / ${safeMax.toLocaleString()} (${percent}%, KV ${formatMiB(kvBytes)}${statePart}${imgInfo.labelSuffix})`;
    tooltip = (warning
      ? `Context is above 85% (hybrid: ${attendingLayers}/${totalLayers} Attention KV layers, ${constantLayers} constant-memory layers): Attention Sink / compression will activate.`
      : `Hybrid model: KV cache grows only on ${attendingLayers}/${totalLayers} Attention layers (${formatMiB(kvBytes)}); ${constantLayers} layers use fixed O(1) state.`) + imgInfo.tooltipSuffix;
  } else {
    label = `Context: ${safeUsed.toLocaleString()} / ${safeMax.toLocaleString()} (${percent}%, KV ${formatMiB(kvBytes)}${imgInfo.labelSuffix})`;
    tooltip = (warning
      ? "Context is above 85%: Attention Sink / automatic middle-turn compression will activate to keep generation running."
      : `Current prompt + response tokens against model context limit (KV cache: ${formatMiB(kvBytes)} across ${attendingLayers} layers).`) + imgInfo.tooltipSuffix;
  }

  return {
    used: safeUsed,
    max: safeMax,
    ratio,
    percent,
    warning,
    label,
    tooltip,
    ...(imgInfo.imageCount > 0 ? { imageCount: imgInfo.imageCount } : {}),
    ...(imgInfo.imageTokens > 0 ? { imageTokens: imgInfo.imageTokens } : {}),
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

/** T2881: Compute #context-meter state for a pre-send draft including attached image tokens. */
export function computePreSendContextMeterState(input: PreSendContextMeterInput): ContextMeterState {
  const est = estimatePreSendTokens(input.text ?? "", input.images ?? 0, input.historyTokens ?? 0);
  return computeContextMeterState(est.totalTokens, input.max, input.memory, {
    imageCount: est.imageCount,
    imageTokens: est.imageTokens,
  });
}

export type ContextMeterHandle = {
  update(
    used: number,
    max: number,
    memory?: HybridContextMemoryInfo,
    attachment?: ImageAttachmentMeterInfo,
  ): ContextMeterState;
  updatePreSend(input: PreSendContextMeterInput): ContextMeterState;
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

  const applyState = (state: ContextMeterState): ContextMeterState => {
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
  };

  const handle: ContextMeterHandle = {
    update(
      used: number,
      max: number,
      memory?: HybridContextMemoryInfo,
      attachment?: ImageAttachmentMeterInfo,
    ): ContextMeterState {
      return applyState(computeContextMeterState(used, max, memory, attachment));
    },
    updatePreSend(input: PreSendContextMeterInput): ContextMeterState {
      return applyState(computePreSendContextMeterState(input));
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
