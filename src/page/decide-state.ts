// src/page/decide-state.ts (T3163.2.2): Reactive state, schema compilation, and batch/live evaluation
// helpers extracted from src/page/decide.tsx.
import { signal } from "@preact/signals";
import {
  type DecideBatchSummary,
  type DecideEvaluationResult,
  type DecideHeadKind,
  type DecideQuestionInput,
  buildDecideWorkerRequest,
  evaluateDecisionLocal,
  evaluateJsonlBatchClient,
} from "./decide-runtime.ts";

export type ParsedQuestionItem = {
  name: string;
  type: string;
  prompt: string;
  options?: string[];
  nullable: boolean;
};

export type EvaluatedQuestion = {
  name: string;
  type: string;
  prompt: string;
  options: string[];
  nullable: boolean;
  probabilities: number[];
  topChoice: string;
  confidence: number;
};

export type StateSummary = {
  kind: "empty" | "json" | "text";
  detail: string;
};

export type ConstraintStatus = {
  mode: "enforced" | "disabled" | "fallback";
  valid: boolean;
  detail: string;
  schemaJson: string | null;
};

const DEFAULT_QUESTIONS = JSON.stringify([{ name: "action", type: "choice", prompt: "Next action?", options: ["Approve refund", "Request details", "Escalate"] }]);

export const selectedModel = signal("clef-flash-4bit");
export const headKind = signal<DecideHeadKind>("joint");
export const temperature = signal(1.0);
export const modelLoadState = signal<"idle" | "ready">("ready");
export const stateText = signal("");
export const questionsText = signal(DEFAULT_QUESTIONS);
export const enforceSchema = signal(true);
export const submitted = signal(false);
export const errorText = signal<string | null>(null);
export const stateSummary = signal<StateSummary>({ kind: "empty", detail: "No state provided" });
export const evaluated = signal<EvaluatedQuestion[]>([]);
export const lastLiveEval = signal<DecideEvaluationResult | null>(null);
export const constraintStatus = signal<ConstraintStatus>({
  mode: "enforced",
  valid: true,
  detail: "Ready to validate JSON Schema constraints.",
  schemaJson: null,
});

// T954.2: JSONL batch evaluation signals
export const batchRunning = signal(false);
export const batchProgress = signal({ done: 0, total: 0 });
export const batchSummary = signal<DecideBatchSummary | null>(null);
let batchCancelFlag = false;

export function cancelJsonlBatch(): void {
  batchCancelFlag = true;
}

export function parseQuestionsArray(raw: unknown): ParsedQuestionItem[] {
  if (!Array.isArray(raw)) throw new Error("Expected a JSON array of questions");
  return raw.map((entry: unknown) => {
    if (typeof entry !== "object" || entry === null) {
      throw new Error("Expected a JSON array of questions");
    }
    const rec = Object.fromEntries(Object.entries(entry));
    const name = typeof rec.name === "string" ? rec.name : "";
    const type = typeof rec.type === "string" ? rec.type : "";
    const prompt = typeof rec.prompt === "string" ? rec.prompt : "";
    const options = Array.isArray(rec.options) && rec.options.every((x: unknown) => typeof x === "string")
      ? rec.options.filter((x: unknown): x is string => typeof x === "string")
      : undefined;
    const nullable = typeof rec.nullable === "boolean" ? rec.nullable : false;
    return { name, type, prompt, options, nullable };
  });
}

export function summarizeState(raw: string): StateSummary {
  const trimmed = raw.trim();
  if (!trimmed) return { kind: "empty", detail: "Empty state (add JSON or plain text context above)" };
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    try {
      const parsed: unknown = JSON.parse(trimmed);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        const keys = Object.keys(parsed);
        return {
          kind: "json",
          detail: `Valid JSON object (${keys.length} key${keys.length === 1 ? "" : "s"}: ${keys.slice(0, 5).join(", ")}${keys.length > 5 ? "…" : ""})`,
        };
      }
      return { kind: "json", detail: `Valid JSON (${Array.isArray(parsed) ? `${parsed.length} items` : typeof parsed})` };
    } catch (error) {
      const suffix = error instanceof Error ? "not valid JSON" : "not valid JSON";
      return { kind: "text", detail: `Plain text state (${trimmed.length} chars; ${suffix})` };
    }
  }
  return { kind: "text", detail: `Plain text state (${trimmed.length} chars)` };
}

export function buildJsonSchema(
  items: DecideQuestionInput[],
): { schema: Record<string, unknown> | null; error: string | null } {
  if (items.length === 0) {
    return { schema: null, error: "At least one question is required to build a JSON Schema." };
  }
  const properties: Record<string, Record<string, unknown>> = {};
  const required: string[] = [];
  for (let i = 0; i < items.length; i += 1) {
    const item = items[i];
    const name = item.name.trim();
    if (!name) {
      return { schema: null, error: `Question #${i + 1} is missing a non-empty "name".` };
    }
    const prop: Record<string, unknown> =
      item.type === "score"
        ? { type: "number" }
        : item.type === "boolean"
          ? { type: "boolean" }
          : item.type === "integer"
            ? { type: "integer" }
            : { type: "string", enum: item.options };
    if (item.nullable) prop.nullable = true;
    properties[name] = prop;
    required.push(name);
  }
  return {
    schema: { type: "object", properties, required, additionalProperties: false },
    error: null,
  };
}

export function parseQuestionsInput(): DecideQuestionInput[] {
  const raw: unknown = JSON.parse(questionsText.value);
  return parseQuestionsArray(raw).map((item) => {
    const options =
      item.options && item.options.length > 0
        ? item.options
        : item.type === "noul"
          ? ["yes", "no"]
          : ["0", "1"];
    return { name: item.name, type: item.type, prompt: item.prompt, options, nullable: item.nullable };
  });
}

export function parseStateValue(raw: string): unknown {
  const trimmed = raw.trim();
  if (!trimmed) return "";
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    try {
      return JSON.parse(trimmed);
    } catch (error) {
      return error instanceof Error ? raw : raw;
    }
  }
  return raw;
}

export function evaluateQuestions(runLive: boolean): void {
  submitted.value = true;
  errorText.value = null;
  stateSummary.value = summarizeState(stateText.value);
  try {
    const items = parseQuestionsInput();
    const built = buildJsonSchema(items);
    if (built.error || !built.schema) {
      constraintStatus.value = {
        mode: enforceSchema.value ? "fallback" : "disabled",
        valid: false,
        detail: built.error ?? "Schema could not be compiled.",
        schemaJson: null,
      };
    } else {
      const schemaJson = JSON.stringify(built.schema, null, 2);
      constraintStatus.value = enforceSchema.value
        ? {
            mode: "enforced",
            valid: true,
            detail: `JSON Schema compiled (${items.length} required field${items.length === 1 ? "" : "s"}). Logit mask will enforce valid JSON output.`,
            schemaJson,
          }
        : {
            mode: "disabled",
            valid: true,
            detail: "Schema is valid, but constrained sampling is disabled (unconstrained decoding).",
            schemaJson,
          };
    }

    if (runLive) {
      const record = { state: parseStateValue(stateText.value), questions: items };
      // Prepare typed Worker contract request (matches engine/decide.py:evaluate_decision)
      const req = buildDecideWorkerRequest(`dec_${Date.now()}`, selectedModel.value, record, {
        headKind: headKind.value,
        temperature: temperature.value,
        enforceSchema: enforceSchema.value,
      });
      const live = evaluateDecisionLocal(req.record, {
        headKind: req.headKind,
        temperature: req.temperature,
      });
      lastLiveEval.value = live;
      evaluated.value = live.questions.map((q, idx) => ({
        name: q.name,
        type: q.type,
        prompt: q.prompt,
        options: q.options,
        nullable: Boolean(items[idx]?.nullable),
        probabilities: q.probabilities,
        topChoice: q.topChoice,
        confidence: q.confidence,
      }));
    } else {
      lastLiveEval.value = null;
      evaluated.value = items.map((item) => {
        const u = 1 / Math.max(1, item.options.length);
        return {
          name: item.name,
          type: item.type,
          prompt: item.prompt,
          options: item.options,
          nullable: Boolean(item.nullable),
          probabilities: item.options.map(() => u),
          topChoice: item.options[0] ?? "",
          confidence: u,
        };
      });
    }
  } catch (err) {
    evaluated.value = [];
    lastLiveEval.value = null;
    const msg = `Invalid JSON: ${String(err)}`;
    errorText.value = msg;
    constraintStatus.value = {
      mode: enforceSchema.value ? "fallback" : "disabled",
      valid: false,
      detail: `${msg} — falls back to unconstrained mode until schema is fixed.`,
      schemaJson: null,
    };
  }
}

export async function runJsonlBatchFile(file: File): Promise<void> {
  let defaultQuestions: DecideQuestionInput[] = [];
  try {
    defaultQuestions = parseQuestionsInput();
  } catch (error) {
    defaultQuestions = error instanceof Error ? [] : [];
  }
  batchCancelFlag = false;
  batchRunning.value = true;
  batchSummary.value = null;
  const text = await file.text();
  const summary = await evaluateJsonlBatchClient(text, {
    headKind: headKind.value,
    temperature: temperature.value,
    defaultQuestions,
    onProgress: (done, total) => {
      batchProgress.value = { done, total };
    },
    isCancelled: () => batchCancelFlag,
  });
  batchSummary.value = summary;
  batchRunning.value = false;
}

export function triggerDownload(filename: string, mime: string, content: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
