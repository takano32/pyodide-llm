// T795.2, T813.1, T916.2: /decide/ schema validator, JSON Schema constraint toggle & status preview page.
import { computed, signal } from "@preact/signals";
import { render } from "preact";
import * as v from "valibot";

const REPOS: Record<string, string> = {
  "clef-flash-4bit": "mlx-community/clef-flash-4bit",
  "neohorse-jev-4b": "TokenRhythm/NeoHorse-Jev-4B",
};

const QuestionItemSchema = v.looseObject({
  name: v.optional(v.string(), ""),
  type: v.optional(v.string(), ""),
  prompt: v.optional(v.string(), ""),
  options: v.optional(v.array(v.string())),
  nullable: v.optional(v.boolean(), false),
});
const QuestionsSchema = v.array(QuestionItemSchema);

type EvaluatedQuestion = {
  name: string;
  type: string;
  prompt: string;
  options: string[];
  nullable: boolean;
  uniform: number;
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

const selectedModel = signal("clef-flash-4bit");
const stateText = signal("");
const questionsText = signal(DEFAULT_QUESTIONS);
const enforceSchema = signal(true);
const submitted = signal(false);
const errorText = signal<string | null>(null);
const stateSummary = signal<StateSummary>({ kind: "empty", detail: "No state provided" });
const evaluated = signal<EvaluatedQuestion[]>([]);
const constraintStatus = signal<ConstraintStatus>({
  mode: "enforced",
  valid: true,
  detail: "Ready to validate JSON Schema constraints.",
  schemaJson: null,
});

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

function buildJsonSchema(items: EvaluatedQuestion[]): { schema: Record<string, unknown> | null; error: string | null } {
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

function evaluateQuestions() {
  submitted.value = true;
  errorText.value = null;
  stateSummary.value = summarizeState(stateText.value);
  try {
    const raw: unknown = JSON.parse(questionsText.value);
    const parsed = v.safeParse(QuestionsSchema, raw);
    if (!parsed.success) {
      throw new Error("Expected a JSON array of questions");
    }
    const items: EvaluatedQuestion[] = parsed.output.map((item) => {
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
        uniform: 1 / Math.max(1, options.length),
      };
    });
    evaluated.value = items;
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
  } catch (err) {
    evaluated.value = [];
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

function DecideApp() {
  const status = constraintStatus.value;
  const modeLabel =
    status.mode === "enforced"
      ? "Applied (JSON Schema logit mask)"
      : status.mode === "fallback"
        ? "Fallback (unconstrained)"
        : "Disabled (unconstrained)";

  return (
    <>
      <p class="intro">
        Validate typed decision schemas (<code>noul</code>, <code>choice</code>, <code>score</code>), configure JSON
        Schema constrained sampling, and preview uniform prior slots before running a live forward pass with Clef-Flash
        (MLX 4-bit) or NeoHorse-Jev-4B.
      </p>
      <form
        id="decide-form"
        onSubmit={(e) => {
          e.preventDefault();
          evaluateQuestions();
        }}
      >
        <label>
          Model
          <select
            id="decide-model"
            value={selectedModel.value}
            onChange={(e) => {
              selectedModel.value = e.currentTarget.value;
            }}
          >
            <option value="clef-flash-4bit">Cloudflare Clef-Flash (MLX 4-bit, Qwen3.5 9B + JointHead)</option>
            <option value="neohorse-jev-4b">TokenRhythm NeoHorse-Jev-4B (Qwen3.5 4B + PointerHead)</option>
          </select>
        </label>
        <label>
          State (plain text or JSON)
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
          Questions (JSON array of &#123;"name", "type", "prompt", "options"&#125;)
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
              if (submitted.value) evaluateQuestions();
            }}
          />
          <span>Enforce JSON Schema constrained sampling (Python grammar logit mask)</span>
        </label>
        <div class="actions">
          <button id="evaluate" type="submit">
            Validate schema &amp; preview prior
          </button>
          <a id="open-model" href={openHref.value}>
            Open model in Chat →
          </a>
        </div>
      </form>
      <section id="results" hidden={!submitted.value}>
        <h2>Schema Preview (Uniform Prior)</h2>
        <div id="constraint-status" class="status-panel" data-mode={status.mode} data-valid={String(status.valid)}>
          <div class="status-badges">
            <span id="constraint-mode" class={`badge badge-${status.mode}`}>
              Constraint: {modeLabel}
            </span>
            <span id="validation-status" class={`badge ${status.valid ? "badge-valid" : "badge-invalid"}`}>
              Validation: {status.valid ? "Valid JSON Schema" : "Invalid JSON Schema"}
            </span>
          </div>
          <p class="status-detail">{status.detail}</p>
          {status.schemaJson && (
            <details class="schema-details">
              <summary>Compiled JSON Schema</summary>
              <pre id="generated-schema">{status.schemaJson}</pre>
            </details>
          )}
        </div>
        <p id="state-summary" class="intro">
          State: {stateSummary.value.detail}. Live probabilities require loading the selected model in Chat (
          <a href={openHref.value}>open in Chat</a>).
        </p>
        <div id="bars">
          {errorText.value ? (
            errorText.value
          ) : (
            evaluated.value.map((q, idx) => (
              <div class="q-card" key={`${q.name}-${idx}`}>
                <strong>
                  {q.name} ({q.type}): {q.prompt}
                </strong>
                {q.options.map((opt, optIdx) => {
                  const pct = `${(q.uniform * 100).toFixed(1)}%`;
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
    </>
  );
}

const root = document.getElementById("decide-root");
if (root) {
  render(<DecideApp />, root);
}
