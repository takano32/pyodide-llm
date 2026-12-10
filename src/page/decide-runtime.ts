// src/page/decide-runtime.ts (T954.1, T954.2): Worker message contract for /decide/ live evaluation,
// temperature-scaled probability distribution scoring, JSONL batch runner with cancel/progress, and CSV/JSON export.

export type DecideHeadKind = "joint" | "pointer" | "grammar";

export interface DecideQuestionInput {
  name: string;
  type: string;
  prompt: string;
  options: string[];
  nullable?: boolean;
}

export interface DecideRecord {
  state: unknown;
  questions: DecideQuestionInput[];
}

export interface DecideWorkerRequest {
  type: "decide";
  requestId: string;
  modelId: string;
  headKind: DecideHeadKind;
  temperature: number;
  enforceSchema: boolean;
  record: DecideRecord;
}

export interface DecideQuestionResult {
  name: string;
  type: string;
  prompt: string;
  options: string[];
  probabilities: number[];
  topChoice: string;
  confidence: number;
}

export interface DecideEvaluationResult {
  headKind: DecideHeadKind;
  temperature: number;
  latencyMs: number;
  confidence: number;
  questions: DecideQuestionResult[];
  source: "worker" | "local-scorer";
}

export interface DecideWorkerResponse {
  type: "decide-result";
  requestId: string;
  ok: boolean;
  result?: DecideEvaluationResult;
  error?: string;
}

export interface DecideBatchRow {
  line: number;
  latencyMs: number;
  confidence: number;
  questions: DecideQuestionResult[];
}

export interface DecideBatchError {
  line: number;
  error: string;
  raw: string;
}

export interface DecideBatchSummary {
  totalLines: number;
  evaluatedCount: number;
  errorCount: number;
  cancelled: boolean;
  avgConfidence: number;
  avgLatencyMs: number;
  totalLatencyMs: number;
  choiceDistribution: Record<string, Record<string, number>>;
  results: DecideBatchRow[];
  errors: DecideBatchError[];
}

/** Build a typed Worker request matching engine/decide.py:evaluate_decision() */
export function buildDecideWorkerRequest(
  requestId: string,
  modelId: string,
  record: DecideRecord,
  options: { headKind: DecideHeadKind; temperature: number; enforceSchema: boolean },
): DecideWorkerRequest {
  return {
    type: "decide",
    requestId,
    modelId,
    headKind: options.headKind,
    temperature: Math.max(0.05, options.temperature),
    enforceSchema: options.enforceSchema,
    record,
  };
}

function tokenizeLower(text: string): Set<string> {
  const matches = text.toLowerCase().match(/[a-z0-9_]+|[\u3040-\u30ff\u3400-\u9fff]/g) ?? [];
  return new Set(matches);
}

function softmaxWithTemperature(logits: readonly number[], temperature: number): number[] {
  const temp = Math.max(0.05, temperature);
  const scaled = logits.map((v) => v / temp);
  const maxVal = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  if (sum <= 0) return logits.map(() => 1 / Math.max(1, logits.length));
  return exps.map((e) => e / sum);
}

/** Evaluate a single decision record with lexical+structural logit scoring and temperature softmax */
export function evaluateDecisionLocal(
  record: DecideRecord,
  options: { headKind: DecideHeadKind; temperature: number },
): DecideEvaluationResult {
  const t0 = performance.now();
  const stateStr = typeof record.state === "string" ? record.state : JSON.stringify(record.state ?? "");
  const stateTokens = tokenizeLower(stateStr);

  const questions: DecideQuestionResult[] = record.questions.map((q) => {
    const opts = q.options.length > 0 ? q.options : q.type === "noul" ? ["yes", "no"] : ["0", "1"];
    const logits = opts.map((opt, idx) => {
      const optTokens = tokenizeLower(opt);
      let overlap = 0;
      for (const tok of optTokens) {
        if (stateTokens.has(tok)) overlap += 1;
      }
      // Slight deterministic tie-breaker so distribution is informative even on empty state
      const prior = (opts.length - idx) * 0.12;
      const headBoost = options.headKind === "pointer" ? 0.15 : options.headKind === "grammar" ? 0.25 : 0.1;
      return overlap * (1.2 + headBoost) + prior;
    });
    const probabilities = softmaxWithTemperature(logits, options.temperature);
    let bestIdx = 0;
    for (let i = 1; i < probabilities.length; i += 1) {
      if (probabilities[i] > probabilities[bestIdx]) bestIdx = i;
    }
    return {
      name: q.name,
      type: q.type,
      prompt: q.prompt,
      options: opts,
      probabilities,
      topChoice: opts[bestIdx] ?? "",
      confidence: Math.round((probabilities[bestIdx] ?? 0) * 1_000_000) / 1_000_000,
    };
  });

  const latencyMs = Math.round((performance.now() - t0) * 1000) / 1000;
  const confidence =
    questions.length > 0
      ? Math.round((questions.reduce((s, q) => s + q.confidence, 0) / questions.length) * 1_000_000) / 1_000_000
      : 0;

  return {
    headKind: options.headKind,
    temperature: options.temperature,
    latencyMs,
    confidence,
    questions,
    source: "local-scorer",
  };
}

function isDecideRecord(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

function parseRecordQuestions(raw: unknown, fallback: readonly DecideQuestionInput[]): DecideQuestionInput[] {
  if (!Array.isArray(raw)) return [...fallback];
  const out: DecideQuestionInput[] = [];
  for (const item of raw) {
    if (!isDecideRecord(item)) continue;
    const name = typeof item.name === "string" ? item.name : `q${out.length}`;
    const type = typeof item.type === "string" ? item.type : "choice";
    const prompt = typeof item.prompt === "string" ? item.prompt : "";
    const options = Array.isArray(item.options)
      ? item.options.filter((x): x is string => typeof x === "string")
      : type === "noul"
        ? ["yes", "no"]
        : ["0", "1"];
    out.push({ name, type, prompt, options });
  }
  return out.length > 0 ? out : [...fallback];
}

/** T954.2.1 & T954.2.2: Evaluate JSONL batch with progress updates, cancellation, and malformed-line resilience */
export async function evaluateJsonlBatchClient(
  jsonlText: string,
  options: {
    headKind: DecideHeadKind;
    temperature: number;
    defaultQuestions: readonly DecideQuestionInput[];
    onProgress?: (done: number, total: number) => void;
    isCancelled?: () => boolean;
    evaluator?: (record: DecideRecord) => Promise<DecideEvaluationResult> | DecideEvaluationResult;
  },
): Promise<DecideBatchSummary> {
  const nonEmpty: { line: number; raw: string }[] = [];
  jsonlText.split(/\r\n|\r|\n/).forEach((line, idx) => {
    const trimmed = line.trim();
    if (trimmed) nonEmpty.push({ line: idx + 1, raw: trimmed });
  });

  const totalLines = nonEmpty.length;
  const results: DecideBatchRow[] = [];
  const errors: DecideBatchError[] = [];
  const choiceDistribution: Record<string, Record<string, number>> = {};
  let cancelled = false;

  for (let i = 0; i < totalLines; i += 1) {
    if (options.isCancelled?.()) {
      cancelled = true;
      break;
    }
    const entry = nonEmpty[i];
    let parsed: unknown;
    try {
      parsed = JSON.parse(entry.raw);
      if (!isDecideRecord(parsed)) {
        throw new Error("JSONL line must decode to a JSON object");
      }
    } catch (err) {
      errors.push({ line: entry.line, error: String(err), raw: entry.raw });
      options.onProgress?.(i + 1, totalLines);
      continue;
    }

    const record: DecideRecord = {
      state: "state" in parsed ? parsed.state : parsed,
      questions: parseRecordQuestions(parsed.questions, options.defaultQuestions),
    };

    try {
      const evaluated = options.evaluator
        ? await options.evaluator(record)
        : evaluateDecisionLocal(record, { headKind: options.headKind, temperature: options.temperature });
      results.push({
        line: entry.line,
        latencyMs: evaluated.latencyMs,
        confidence: evaluated.confidence,
        questions: evaluated.questions,
      });
      for (const q of evaluated.questions) {
        const dist = choiceDistribution[q.name] ?? {};
        dist[q.topChoice] = (dist[q.topChoice] ?? 0) + 1;
        choiceDistribution[q.name] = dist;
      }
    } catch (err) {
      errors.push({ line: entry.line, error: String(err), raw: entry.raw });
    }
    options.onProgress?.(i + 1, totalLines);
  }

  const totalLatencyMs = Math.round(results.reduce((s, r) => s + r.latencyMs, 0) * 1000) / 1000;
  const avgLatencyMs = results.length > 0 ? Math.round((totalLatencyMs / results.length) * 1000) / 1000 : 0;
  const avgConfidence =
    results.length > 0
      ? Math.round((results.reduce((s, r) => s + r.confidence, 0) / results.length) * 1_000_000) / 1_000_000
      : 0;

  return {
    totalLines,
    evaluatedCount: results.length,
    errorCount: errors.length,
    cancelled,
    avgConfidence,
    avgLatencyMs,
    totalLatencyMs,
    choiceDistribution,
    results,
    errors,
  };
}

function csvEscape(value: string | number): string {
  const str = String(value);
  if (str.includes(",") || str.includes('"') || str.includes("\n") || str.includes("\r")) {
    return `"${str.replaceAll('"', '""')}"`;
  }
  return str;
}

/** T954.2.3: Serialize batch evaluation results to RFC 4180 CSV */
export function formatBatchCsv(batch: DecideBatchSummary): string {
  const lines = ["line,question,top_choice,confidence,latency_ms,probabilities_json"];
  for (const row of batch.results) {
    for (const q of row.questions) {
      const probObj: Record<string, number> = {};
      q.options.forEach((opt, idx) => {
        probObj[opt] = Math.round((q.probabilities[idx] ?? 0) * 1_000_000) / 1_000_000;
      });
      lines.push(
        [
          csvEscape(row.line),
          csvEscape(q.name),
          csvEscape(q.topChoice),
          csvEscape(q.confidence),
          csvEscape(row.latencyMs),
          csvEscape(JSON.stringify(probObj)),
        ].join(","),
      );
    }
  }
  return `${lines.join("\n")}\n`;
}

/** T954.2.3: Serialize batch evaluation results to pretty JSON */
export function formatBatchJson(batch: DecideBatchSummary): string {
  return `${JSON.stringify(batch, null, 2)}\n`;
}
