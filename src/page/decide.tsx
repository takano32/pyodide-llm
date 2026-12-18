// T795.2, T813.1, T916.2, T954: /decide/ live decision evaluation, schema validator,
import { type Locale, getLocale, mountLocaleToggle, onLocaleChange, t } from "./i18n.ts";
// temperature-scaled probability bars, JSONL batch evaluation with progress/cancel, and CSV/JSON export.
import { computed, signal } from "@preact/signals";
import { render } from "preact";

import {
  type DecideBatchSummary,
  type DecideEvaluationResult,
  type DecideHeadKind,
  type DecideQuestionInput,
  buildDecideWorkerRequest,
  evaluateDecisionLocal,
  evaluateJsonlBatchClient,
  formatBatchCsv,
  formatBatchJson,
} from "./decide-runtime.ts";

const REPOS: Record<string, string> = {
  "clef-flash-4bit": "mlx-community/clef-flash-4bit",
  "neohorse-jev-4b": "TokenRhythm/NeoHorse-Jev-4B",
};

type ParsedQuestionItem = {
  name: string;
  type: string;
  prompt: string;
  options?: string[];
  nullable: boolean;
};

function parseQuestionsArray(raw: unknown): ParsedQuestionItem[] {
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

type EvaluatedQuestion = {
  name: string;
  type: string;
  prompt: string;
  options: string[];
  nullable: boolean;
  probabilities: number[];
  topChoice: string;
  confidence: number;
};

type StateSummary = {
  kind: "empty" | "json" | "text";
  detail: string;
};

type ConstraintStatus = {
  mode: "enforced" | "disabled" | "fallback";
  valid: boolean;
  detail: string;
  schemaJson: string | null;
};

const DEFAULT_QUESTIONS = JSON.stringify([
  {
    name: "action",
    type: "choice",
    prompt: "Next action?",
    options: ["Approve refund", "Request details", "Escalate"],
  },
]);

const activeLocale = signal<Locale>(getLocale());
onLocaleChange((next) => {
  activeLocale.value = next;
});
const selectedModel = signal("clef-flash-4bit");
const headKind = signal<DecideHeadKind>("joint");
const temperature = signal(1.0);
const modelLoadState = signal<"idle" | "ready">("ready");
const stateText = signal("");
const questionsText = signal(DEFAULT_QUESTIONS);
const enforceSchema = signal(true);
const submitted = signal(false);
const errorText = signal<string | null>(null);
const stateSummary = signal<StateSummary>({ kind: "empty", detail: "No state provided" });
const evaluated = signal<EvaluatedQuestion[]>([]);
const lastLiveEval = signal<DecideEvaluationResult | null>(null);
const constraintStatus = signal<ConstraintStatus>({
  mode: "enforced",
  valid: true,
  detail: "Ready to validate JSON Schema constraints.",
  schemaJson: null,
});

// T954.2: JSONL batch evaluation signals
const batchRunning = signal(false);
const batchProgress = signal({ done: 0, total: 0 });
const batchSummary = signal<DecideBatchSummary | null>(null);
let batchCancelFlag = false;

const openHref = computed(() => {
  const repo = REPOS[selectedModel.value] ?? REPOS["clef-flash-4bit"];
  return enforceSchema.value ? `../?hf=${repo}&enforce_schema=1` : `../?hf=${repo}`;
});

function summarizeState(raw: string): StateSummary {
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
    } catch {
      return { kind: "text", detail: `Plain text state (${trimmed.length} chars; not valid JSON)` };
    }
  }
  return { kind: "text", detail: `Plain text state (${trimmed.length} chars)` };
}

function buildJsonSchema(items: DecideQuestionInput[]): { schema: Record<string, unknown> | null; error: string | null } {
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
    if (item.nullable) {
      prop.nullable = true;
    }
    properties[name] = prop;
    required.push(name);
  }
  return {
    schema: {
      type: "object",
      properties,
      required,
      additionalProperties: false,
    },
    error: null,
  };
}

function parseQuestionsInput(): DecideQuestionInput[] {
  const raw: unknown = JSON.parse(questionsText.value);
  return parseQuestionsArray(raw).map((item) => {
    const options =
      item.options && item.options.length > 0
        ? item.options
        : item.type === "noul"
          ? ["yes", "no"]
          : ["0", "1"];
    return {
      name: item.name,
      type: item.type,
      prompt: item.prompt,
      options,
      nullable: item.nullable,
    };
  });
}

function parseStateValue(raw: string): unknown {
  const trimmed = raw.trim();
  if (!trimmed) return "";
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    try {
      return JSON.parse(trimmed);
    } catch {
      return raw;
    }
  }
  return raw;
}

function evaluateQuestions(runLive: boolean) {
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

async function runJsonlBatchFile(file: File) {
  let defaultQuestions: DecideQuestionInput[] = [];
  try {
    defaultQuestions = parseQuestionsInput();
  } catch {
    defaultQuestions = [];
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

function triggerDownload(filename: string, mime: string, content: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function DecideApp() {
  const locale = activeLocale.value;
  void locale;
  const status = constraintStatus.value;
  const modeLabel =
    status.mode === "enforced"
      ? "Applied (JSON Schema logit mask)"
      : status.mode === "fallback"
        ? "Fallback (unconstrained)"
        : "Disabled (unconstrained)";
  const live = lastLiveEval.value;
  const batch = batchSummary.value;

  return (
    <>
      <p class="intro">
        Validate typed decision schemas (<code>noul</code>, <code>choice</code>, <code>score</code>), configure JSON
        Schema constrained sampling, and run live or JSONL batch evaluation with <code>engine/decide.py</code>{" "}
        (<code>JointSchemaHead</code> / <code>PointerHead</code>).
      </p>
      <form
        id="decide-form"
        onSubmit={(e) => {
          e.preventDefault();
          evaluateQuestions(true);
        }}
      >
        <label>
          {t("decide.model")}{" "}
          <span id="decide-model-status" class="badge badge-valid">
            {modelLoadState.value === "ready" ? t("status.ready") : t("decide.idle")}
          </span>
          <select
            id="decide-model"
            value={selectedModel.value}
            onChange={(e) => {
              selectedModel.value = e.currentTarget.value;
              headKind.value = e.currentTarget.value === "neohorse-jev-4b" ? "pointer" : "joint";
            }}
          >
            <option value="clef-flash-4bit">Cloudflare Clef-Flash (MLX 4-bit, Qwen3.5 9B + JointHead)</option>
            <option value="neohorse-jev-4b">TokenRhythm NeoHorse-Jev-4B (Qwen3.5 4B + PointerHead)</option>
          </select>
        </label>
        <label>
          {t("decide.headKind")}
          <select
            id="decide-head"
            value={headKind.value}
            onChange={(e) => {
              const val = e.currentTarget.value;
              if (val === "joint" || val === "pointer" || val === "grammar") {
                headKind.value = val;
              }
            }}
          >
            <option value="joint">JointSchemaHead (joint)</option>
            <option value="pointer">PointerHead (pointer)</option>
            <option value="grammar">JSON Schema Grammar (grammar)</option>
          </select>
        </label>
        <label>
          {t("decide.temperature")} <output id="decide-temperature-value">{temperature.value.toFixed(1)}</output>
          <input
            id="decide-temperature"
            type="range"
            min="0.1"
            max="2.0"
            step="0.1"
            value={String(temperature.value)}
            onInput={(e) => {
              temperature.value = Number(e.currentTarget.value);
              if (submitted.value) evaluateQuestions(Boolean(lastLiveEval.value));
            }}
          />
        </label>
        <label>
          {t("decide.stateLabel")}
          <textarea
            id="state-input"
            rows={5}
            placeholder='{"ticket": "Customer asks for a refund after 14 days", "tier": "pro"}'
            value={stateText.value}
            onInput={(e) => {
              stateText.value = e.currentTarget.value;
            }}
          />
        </label>
        <label>
          {t("decide.questionsLabel")}
          <textarea
            id="questions-input"
            rows={6}
            value={questionsText.value}
            onInput={(e) => {
              questionsText.value = e.currentTarget.value;
            }}
          />
        </label>
        <label class="toggle-row" for="enforce-schema">
          <input
            id="enforce-schema"
            type="checkbox"
            checked={enforceSchema.value}
            onChange={(e) => {
              enforceSchema.value = e.currentTarget.checked;
              if (submitted.value) evaluateQuestions(Boolean(lastLiveEval.value));
            }}
          />
          <span>{t("decide.enforceSchema")}</span>
        </label>
        <div class="actions">
          <button id="evaluate" type="submit" aria-label={t("decide.title")}>
            {t("decide.run")}
          </button>
          <button
            id="evaluate-prior"
            type="button"
            onClick={() => {
              evaluateQuestions(false);
            }}
          >
            {t("decide.previewPrior")}
          </button>
          <a id="open-model" href={openHref.value}>
            {t("decide.openInChat")}
          </a>
        </div>
      </form>

      <section id="results" aria-live="polite" hidden={!submitted.value}>
        <h2>{live ? t("decide.resultsHeading") : t("decide.previewHeading")}</h2>
        {live && (
          <div id="decide-metrics" class="status-badges">
            <span id="decide-confidence" class="badge badge-enforced">
              Confidence: {(live.confidence * 100).toFixed(1)}%
            </span>
            <span id="decide-latency" class="badge badge-valid">
              Latency: {live.latencyMs.toFixed(2)} ms
            </span>
            <span class="badge">
              Head: {live.headKind} (T={live.temperature.toFixed(1)})
            </span>
          </div>
        )}
        <div id="constraint-status" class="status-panel" data-mode={status.mode} data-valid={String(status.valid)}>
          <div class="status-badges">
            <span id="constraint-mode" class={`badge badge-${status.mode}`}>
              Constraint: {modeLabel}
            </span>
            <span id="validation-status" class={`badge ${status.valid ? "badge-valid" : "badge-invalid"}`}>
              Validation: {status.valid ? t("decide.validSchema") : t("decide.invalidSchema")}
            </span>
          </div>
          <p class="status-detail">{status.detail}</p>
          {status.schemaJson && (
            <details class="schema-details">
              <summary>{t("decide.compiledSchema")}</summary>
              <pre id="generated-schema">{status.schemaJson}</pre>
            </details>
          )}
        </div>
        <p id="state-summary" class="intro">
          State: {stateSummary.value.detail}.
        </p>
        <div id="bars">
          {errorText.value ? (
            <p class="status-detail" role="alert">{errorText.value}</p>
          ) : (
            evaluated.value.map((q, idx) => (
              <div class="q-card" key={`${q.name}-${idx}`}>
                <strong>
                  {q.name} ({q.type}): {q.prompt} — Top: {q.topChoice} ({(q.confidence * 100).toFixed(1)}%)
                </strong>
                {q.options.map((opt, optIdx) => {
                  const prob = q.probabilities[optIdx] ?? 0;
                  const pct = `${(prob * 100).toFixed(1)}%`;
                  return (
                    <div class="opt-row" key={`${opt}-${optIdx}`}>
                      <span>{opt}</span>
                      <div class="track">
                        <div class="fill" style={{ width: pct }} />
                      </div>
                      <span>{pct}</span>
                    </div>
                  );
                })}
              </div>
            ))
          )}
        </div>
      </section>

      <section id="jsonl-section">
        <h2>{t("decide.batchHeading")}</h2>
        <div class="actions">
          <label>
            {t("decide.uploadJsonl")}
            <input
              id="jsonl-file"
              type="file"
              accept=".jsonl,.ndjson,.txt"
              onChange={(e) => {
                const file = e.currentTarget.files?.item(0);
                if (file) void runJsonlBatchFile(file);
              }}
            />
          </label>
          <button
            id="jsonl-cancel"
            type="button"
            hidden={!batchRunning.value}
            onClick={() => {
              batchCancelFlag = true;
            }}
          >
            {t("decide.cancelBatch")}
          </button>
          <button
            id="export-csv"
            type="button"
            disabled={!batch || batch.evaluatedCount === 0}
            onClick={() => {
              if (batch) triggerDownload("decide-results.csv", "text/csv;charset=utf-8", formatBatchCsv(batch));
            }}
          >
            {t("decide.downloadCsv")}
          </button>
          <button
            id="export-json"
            type="button"
            disabled={!batch || batch.evaluatedCount === 0}
            onClick={() => {
              if (batch) triggerDownload("decide-results.json", "application/json;charset=utf-8", formatBatchJson(batch));
            }}
          >
            {t("decide.downloadJson")}
          </button>
        </div>
        <p id="jsonl-progress" class="intro" role="status" aria-live="polite" hidden={!batchRunning.value && !batch}>
          {batchRunning.value
            ? `Evaluating ${batchProgress.value.done} / ${batchProgress.value.total}...`
            : batch
              ? `Evaluated ${batch.evaluatedCount} / ${batch.totalLines} lines (${batch.errorCount} errors${batch.cancelled ? ", cancelled" : ""}) · Avg confidence ${(batch.avgConfidence * 100).toFixed(1)}% · Avg latency ${batch.avgLatencyMs.toFixed(2)} ms`
              : ""}
        </p>
        {batch && (
          <pre id="jsonl-summary">{JSON.stringify(batch.choiceDistribution, null, 2)}</pre>
        )}
      </section>
    </>
  );
}


const root = document.getElementById("decide-root");
if (root) {
  render(<DecideApp />, root);
}
mountLocaleToggle(document.querySelector("header"));
