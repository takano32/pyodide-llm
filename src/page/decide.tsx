// T795.2, T813.1, T916.2, T954, T3163.2.2: /decide/ live decision evaluation, schema validator,
// temperature-scaled probability bars, JSONL batch evaluation with progress/cancel, and CSV/JSON export.
import { computed, signal } from "@preact/signals";
import { render } from "preact";
import { getDomElement } from "./dom-registry.ts";
import { type Locale, getLocale, mountLocaleToggle, onLocaleChange, t } from "./i18n.ts";
import { formatBatchCsv, formatBatchJson } from "./decide-runtime.ts";
import {
  batchProgress,
  batchRunning,
  batchSummary,
  cancelJsonlBatch,
  constraintStatus,
  enforceSchema,
  errorText,
  evaluateQuestions,
  evaluated,
  headKind,
  lastLiveEval,
  modelLoadState,
  questionsText,
  runJsonlBatchFile,
  selectedModel,
  stateSummary,
  stateText,
  submitted,
  temperature,
  triggerDownload,
} from "./decide-state.ts";

const REPOS: Record<string, string> = {
  "clef-flash-4bit": "mlx-community/clef-flash-4bit",
  "neohorse-jev-4b": "TokenRhythm/NeoHorse-Jev-4B",
};

const activeLocale = signal<Locale>(getLocale());
onLocaleChange((next) => {
  activeLocale.value = next;
});

const openHref = computed(() => {
  const repo = REPOS[selectedModel.value] ?? REPOS["clef-flash-4bit"];
  return enforceSchema.value ? `../?hf=${repo}&enforce_schema=1` : `../?hf=${repo}`;
});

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
              if (val === "joint" || val === "pointer" || val === "grammar") headKind.value = val;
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
          <button id="evaluate" type="submit" aria-label={t("decide.title")}>{t("decide.run")}</button>
          <button id="evaluate-prior" type="button" onClick={() => { evaluateQuestions(false); }}>
            {t("decide.previewPrior")}
          </button>
          <a id="open-model" href={openHref.value}>{t("decide.openInChat")}</a>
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
            <span class="badge">Head: {live.headKind} (T={live.temperature.toFixed(1)})</span>
          </div>
        )}
        <div id="constraint-status" class="status-panel" data-mode={status.mode} data-valid={String(status.valid)}>
          <div class="status-badges">
            <span id="constraint-mode" class={`badge badge-${status.mode}`}>Constraint: {modeLabel}</span>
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
        <p id="state-summary" class="intro">State: {stateSummary.value.detail}.</p>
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
                  const pct = `${((q.probabilities[optIdx] ?? 0) * 100).toFixed(1)}%`;
                  return (
                    <div class="opt-row" key={`${opt}-${optIdx}`}>
                      <span>{opt}</span>
                      <div class="track"><div class="fill" style={{ width: pct }} /></div>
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
          <button id="jsonl-cancel" type="button" hidden={!batchRunning.value} onClick={cancelJsonlBatch}>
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
        {batch && <pre id="jsonl-summary">{JSON.stringify(batch.choiceDistribution, null, 2)}</pre>}
      </section>
    </>
  );
}

const root = getDomElement("decide-root");
if (root) {
  render(<DecideApp />, root);
}
mountLocaleToggle(document.querySelector("header"));
