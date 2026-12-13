// Memory-safe sequential 2-model comparison orchestrator & side-by-side UI (T933.2, T2890).

export type CompareMetrics = {
  ttftMs: number | null;
  tokPerSec: number | null;
  memoryMb: number | null;
  tokens: number;
  elapsedMs?: number | null;
};

export type CompareRunResult = {
  label: string;
  status: "pending" | "running" | "ok" | "error" | "cancelled";
  output: string;
  metrics: CompareMetrics;
  error?: string;
};

export type CompareSnapshot = {
  prompt: string;
  a: CompareRunResult;
  b: CompareRunResult;
  badge: string;
};

export type CompareSideSummary = {
  label: string;
  status: CompareRunResult["status"];
  elapsedMs: number | null;
  elapsedText: string;
  tokPerSec: number | null;
  tokPerSecText: string;
  tokens: number;
  ttftMs: number | null;
  memoryMb: number | null;
};

export type CompareParallelSummary = {
  a: CompareSideSummary;
  b: CompareSideSummary;
  speedRatioBvsA: number | null;
  fasterLabel: string | null;
  elapsedDeltaMs: number | null;
  tokenDelta: number;
  headline: string;
};

export type SequentialCompareOptions = {
  prompt: string;
  modelA: string;
  modelB: string;
  runModel: (modelId: string, prompt: string, signal?: AbortSignal) => Promise<{ output: string; metrics: CompareMetrics }>;
  releaseModel: (modelId: string) => Promise<void>;
  signal?: AbortSignal;
  onUpdate?: (snapshot: CompareSnapshot) => void;
};

export function resolveElapsedMs(metrics: CompareMetrics): number | null {
  if (metrics.elapsedMs !== undefined && metrics.elapsedMs !== null && Number.isFinite(metrics.elapsedMs) && metrics.elapsedMs >= 0) {
    return Math.round(metrics.elapsedMs);
  }
  if (metrics.tokPerSec !== null && metrics.tokPerSec > 0 && metrics.tokens > 0) {
    const genMs = (metrics.tokens / metrics.tokPerSec) * 1000;
    const ttft = metrics.ttftMs !== null && metrics.ttftMs >= 0 ? metrics.ttftMs : 0;
    return Math.round(ttft + genMs);
  }
  return null;
}

export function formatElapsedMs(elapsedMs: number | null): string {
  if (elapsedMs === null || !Number.isFinite(elapsedMs) || elapsedMs < 0) return "—";
  if (elapsedMs < 1000) return `${Math.round(elapsedMs)} ms`;
  return `${(elapsedMs / 1000).toFixed(2)} s`;
}

function summarizeSide(res: CompareRunResult): CompareSideSummary {
  const elapsedMs = resolveElapsedMs(res.metrics);
  const tokPerSec = res.metrics.tokPerSec;
  return {
    label: res.label,
    status: res.status,
    elapsedMs,
    elapsedText: formatElapsedMs(elapsedMs),
    tokPerSec,
    tokPerSecText: tokPerSec === null ? "—" : `${tokPerSec.toFixed(1)} tok/s`,
    tokens: res.metrics.tokens,
    ttftMs: res.metrics.ttftMs,
    memoryMb: res.metrics.memoryMb,
  };
}

export function buildCompareSummary(snap: CompareSnapshot): CompareParallelSummary {
  const sideA = summarizeSide(snap.a);
  const sideB = summarizeSide(snap.b);
  const bothOk = snap.a.status === "ok" && snap.b.status === "ok";

  let speedRatioBvsA: number | null = null;
  let fasterLabel: string | null = null;
  if (bothOk && sideA.tokPerSec !== null && sideB.tokPerSec !== null && sideA.tokPerSec > 0) {
    speedRatioBvsA = sideB.tokPerSec / sideA.tokPerSec;
    if (sideB.tokPerSec > sideA.tokPerSec) {
      fasterLabel = sideB.label;
    } else if (sideA.tokPerSec > sideB.tokPerSec) {
      fasterLabel = sideA.label;
    }
  }

  const elapsedDeltaMs =
    bothOk && sideA.elapsedMs !== null && sideB.elapsedMs !== null ? sideB.elapsedMs - sideA.elapsedMs : null;
  const tokenDelta = bothOk ? sideB.tokens - sideA.tokens : 0;

  const base = `${sideA.label}: ${sideA.elapsedText} · ${sideA.tokPerSecText} · ${sideA.tokens} tok | ${sideB.label}: ${sideB.elapsedText} · ${sideB.tokPerSecText} · ${sideB.tokens} tok`;
  const extras: string[] = [];
  if (speedRatioBvsA !== null) {
    extras.push(`${sideB.label} ${speedRatioBvsA.toFixed(2)}× tok/s`);
  }
  if (elapsedDeltaMs !== null) {
    const sign = elapsedDeltaMs >= 0 ? "+" : "-";
    extras.push(`Δtime ${sign}${formatElapsedMs(Math.abs(elapsedDeltaMs))}`);
  }
  const headline = extras.length > 0 ? `${base} (${extras.join(", ")})` : base;

  return {
    a: sideA,
    b: sideB,
    speedRatioBvsA,
    fasterLabel,
    elapsedDeltaMs,
    tokenDelta,
    headline,
  };
}

export function formatParallelSummaryText(snap: CompareSnapshot): string {
  return buildCompareSummary(snap).headline;
}

export function formatSpeedBadge(a: CompareRunResult, b: CompareRunResult): string {
  const parts: string[] = [];
  if (
    a.status === "ok" &&
    b.status === "ok" &&
    a.metrics.tokPerSec !== null &&
    b.metrics.tokPerSec !== null &&
    a.metrics.tokPerSec > 0
  ) {
    const ratio = b.metrics.tokPerSec / a.metrics.tokPerSec;
    parts.push(`${b.label} ${ratio.toFixed(2)}× tok/s vs ${a.label}`);
  }
  if (
    a.status === "ok" &&
    b.status === "ok" &&
    a.metrics.ttftMs !== null &&
    b.metrics.ttftMs !== null
  ) {
    const diff = b.metrics.ttftMs - a.metrics.ttftMs;
    const sign = diff >= 0 ? "+" : "";
    parts.push(`TTFT ${sign}${Math.round(diff)} ms`);
  }
  if (parts.length > 0) return parts.join(" · ");
  if (a.status === "cancelled" || b.status === "cancelled") return "Cancelled";
  if (a.status === "error" || b.status === "error") return "Partial result (error)";
  return "Running sequential comparison…";
}

export function formatComparisonMarkdown(snap: CompareSnapshot): string {
  const fmt = (v: number | null, unit: string, digits = 1) => (v === null ? "—" : `${v.toFixed(digits)}${unit}`);
  const summary = buildCompareSummary(snap);
  return [
    "## Model Comparison",
    "",
    `**Prompt:** ${snap.prompt}`,
    `**Summary:** ${snap.badge}`,
    `**Parallel Metrics:** ${summary.headline}`,
    "",
    "| Model | Status | TTFT | Speed | Memory | Tokens |",
    "|---|---|---:|---:|---:|---:|",
    `| ${snap.a.label} | \`${snap.a.status}\` | ${fmt(snap.a.metrics.ttftMs, " ms", 0)} | ${fmt(snap.a.metrics.tokPerSec, " tok/s", 1)} | ${fmt(snap.a.metrics.memoryMb, " MB", 0)} | ${snap.a.metrics.tokens} |`,
    `| ${snap.b.label} | \`${snap.b.status}\` | ${fmt(snap.b.metrics.ttftMs, " ms", 0)} | ${fmt(snap.b.metrics.tokPerSec, " tok/s", 1)} | ${fmt(snap.b.metrics.memoryMb, " MB", 0)} | ${snap.b.metrics.tokens} |`,
    "",
    `### ${snap.a.label}`,
    snap.a.status === "ok" ? snap.a.output : `*${snap.a.status}: ${snap.a.error ?? "no output"}*`,
    "",
    `### ${snap.b.label}`,
    snap.b.status === "ok" ? snap.b.output : `*${snap.b.status}: ${snap.b.error ?? "no output"}*`,
  ].join("\n");
}

const emptyMetrics = (): CompareMetrics => ({ ttftMs: null, tokPerSec: null, memoryMb: null, tokens: 0 });

/** Execute Model A -> full memory release -> Model B -> full memory release sequentially. */
export async function runSequentialComparison(opts: SequentialCompareOptions): Promise<CompareSnapshot> {
  const snap: CompareSnapshot = {
    prompt: opts.prompt,
    a: { label: opts.modelA, status: "pending", output: "", metrics: emptyMetrics() },
    b: { label: opts.modelB, status: "pending", output: "", metrics: emptyMetrics() },
    badge: "Running sequential comparison…",
  };

  const emit = () => {
    snap.badge = formatSpeedBadge(snap.a, snap.b);
    opts.onUpdate?.({ ...snap, a: { ...snap.a }, b: { ...snap.b } });
  };

  if (opts.signal?.aborted) {
    snap.a.status = "cancelled";
    snap.b.status = "cancelled";
    emit();
    return snap;
  }

  // Step 1: Run Model A, then always release its memory before starting Model B
  snap.a.status = "running";
  emit();
  const startA = performance.now();
  try {
    const resA = await opts.runModel(opts.modelA, opts.prompt, opts.signal);
    if (opts.signal?.aborted) {
      snap.a.status = "cancelled";
    } else {
      const elapsedA = Math.round(performance.now() - startA);
      snap.a.status = "ok";
      snap.a.output = resA.output;
      snap.a.metrics =
        resA.metrics.elapsedMs !== undefined && resA.metrics.elapsedMs !== null
          ? resA.metrics
          : { ...resA.metrics, elapsedMs: elapsedA };
    }
  } catch (err) {
    snap.a.status = opts.signal?.aborted ? "cancelled" : "error";
    snap.a.error = err instanceof Error ? err.message : String(err);
  } finally {
    await opts.releaseModel(opts.modelA);
  }
  emit();

  if (opts.signal?.aborted) {
    snap.b.status = "cancelled";
    emit();
    return snap;
  }

  // Step 2: Run Model B after Model A memory has been released
  snap.b.status = "running";
  emit();
  const startB = performance.now();
  try {
    const resB = await opts.runModel(opts.modelB, opts.prompt, opts.signal);
    if (opts.signal?.aborted) {
      snap.b.status = "cancelled";
    } else {
      const elapsedB = Math.round(performance.now() - startB);
      snap.b.status = "ok";
      snap.b.output = resB.output;
      snap.b.metrics =
        resB.metrics.elapsedMs !== undefined && resB.metrics.elapsedMs !== null
          ? resB.metrics
          : { ...resB.metrics, elapsedMs: elapsedB };
    }
  } catch (err) {
    snap.b.status = opts.signal?.aborted ? "cancelled" : "error";
    snap.b.error = err instanceof Error ? err.message : String(err);
  } finally {
    await opts.releaseModel(opts.modelB);
  }
  emit();
  return snap;
}

export function mountCompareUI(): void {
  const toggle = document.getElementById("compare-toggle");
  const panel = document.getElementById("compare-panel");
  const badge = document.getElementById("compare-badge");
  const paneA = document.getElementById("compare-pane-a");
  const paneB = document.getElementById("compare-pane-b");
  const copyBtn = document.getElementById("compare-copy-md");
  const cancelBtn = document.getElementById("compare-cancel");

  let latest: CompareSnapshot | null = null;
  let activeAbort: AbortController | null = null;

  if (toggle instanceof HTMLInputElement && panel) {
    toggle.addEventListener("change", () => {
      panel.hidden = !toggle.checked;
    });
  }

  if (copyBtn instanceof HTMLButtonElement) {
    copyBtn.addEventListener("click", () => {
      if (!latest) return;
      const md = formatComparisonMarkdown(latest);
      void navigator.clipboard?.writeText(md);
    });
  }

  if (cancelBtn instanceof HTMLButtonElement) {
    cancelBtn.addEventListener("click", () => {
      activeAbort?.abort();
      activeAbort = null;
      if (badge) badge.textContent = "Cancelled";
    });
  }

  // Expose lightweight render hook for page integration without tight coupling
  const render = (snap: CompareSnapshot) => {
    latest = snap;
    if (panel) panel.hidden = false;
    if (badge) badge.textContent = snap.badge;
    if (paneA) paneA.textContent = snap.a.output || `[${snap.a.status}]`;
    if (paneB) paneB.textContent = snap.b.output || `[${snap.b.status}]`;
  };
  void render;
}
