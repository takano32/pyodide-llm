// T795.2: /decide/ page componentized with Preact and @preact/signals.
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
});
const QuestionsSchema = v.array(QuestionItemSchema);

type EvaluatedQuestion = {
  name: string;
  type: string;
  prompt: string;
  options: string[];
  uniform: number;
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
const submitted = signal(false);
const errorText = signal<string | null>(null);
const evaluated = signal<EvaluatedQuestion[]>([]);

const openHref = computed(() => `../?hf=${REPOS[selectedModel.value] ?? REPOS["clef-flash-4bit"]}`);

function evaluateQuestions() {
  submitted.value = true;
  errorText.value = null;
  try {
    const raw: unknown = JSON.parse(questionsText.value);
    const parsed = v.safeParse(QuestionsSchema, raw);
    if (!parsed.success) {
      throw new Error("Expected a JSON array of questions");
    }
    evaluated.value = parsed.output.map((item) => {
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
        uniform: 1 / Math.max(1, options.length),
      };
    });
  } catch (err) {
    evaluated.value = [];
    errorText.value = `Invalid JSON: ${String(err)}`;
  }
}

function DecideApp() {
  return (
    <>
      <p class="intro">
        Evaluate typed decision questions (<code>noul</code>, <code>choice</code>, <code>score</code>) against a state
        in one forward pass using Clef-Flash (MLX 4-bit) or NeoHorse-Jev-4B.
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
        <div class="actions">
          <button id="evaluate" type="submit">
            Preview schema &amp; probabilities
          </button>
          <a id="open-model" href={openHref.value}>
            Open model in Chat →
          </a>
        </div>
      </form>
      <section id="results" hidden={!submitted.value}>
        <h2>Probabilities</h2>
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

const mount = document.getElementById("decide-root");
if (mount) {
  render(<DecideApp />, mount);
}
