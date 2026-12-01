// T776: extracted from src/pages/decide.astro so the page script is type-checked under tsconfig.page.json.
const REPOS: Record<string, string> = {
  "clef-flash-4bit": "mlx-community/clef-flash-4bit",
  "neohorse-jev-4b": "TokenRhythm/NeoHorse-Jev-4B",
};

const form = document.getElementById("decide-form");
const modelSelect = document.getElementById("decide-model");
const openModel = document.getElementById("open-model");
const qInput = document.getElementById("questions-input");
const results = document.getElementById("results");
const bars = document.getElementById("bars");

if (
  form instanceof HTMLFormElement &&
  modelSelect instanceof HTMLSelectElement &&
  openModel instanceof HTMLAnchorElement &&
  qInput instanceof HTMLTextAreaElement &&
  results instanceof HTMLElement &&
  bars instanceof HTMLElement
) {
  modelSelect.onchange = () => {
    openModel.href = `../?hf=${REPOS[modelSelect.value] ?? REPOS["clef-flash-4bit"]}`;
  };
  form.onsubmit = (e) => {
    e.preventDefault();
    bars.textContent = "";
    try {
      const parsed: unknown = JSON.parse(qInput.value);
      if (!Array.isArray(parsed)) throw new Error("Expected a JSON array of questions");
      for (const item of parsed) {
        if (!item || typeof item !== "object") continue;
        const name = "name" in item && typeof item.name === "string" ? item.name : "";
        const type = "type" in item && typeof item.type === "string" ? item.type : "";
        const prompt = "prompt" in item && typeof item.prompt === "string" ? item.prompt : "";
        const rawOpts = "options" in item ? item.options : undefined;
        const opts = Array.isArray(rawOpts) && rawOpts.every((o): o is string => typeof o === "string")
          ? rawOpts
          : (type === "noul" ? ["yes", "no"] : ["0", "1"]);
        const card = document.createElement("div");
        card.className = "q-card";
        const h = document.createElement("strong");
        h.textContent = `${name} (${type}): ${prompt}`;
        card.append(h);
        const uniform = 1 / Math.max(1, opts.length);
        for (const opt of opts) {
          const row = document.createElement("div");
          row.className = "opt-row";
          const label = document.createElement("span");
          label.textContent = opt;
          const track = document.createElement("div");
          track.className = "track";
          const fill = document.createElement("div");
          fill.className = "fill";
          fill.style.width = `${(uniform * 100).toFixed(1)}%`;
          track.append(fill);
          const pct = document.createElement("span");
          pct.textContent = `${(uniform * 100).toFixed(1)}%`;
          row.append(label, track, pct);
          card.append(row);
        }
        bars.append(card);
      }
      results.hidden = false;
    } catch (err) {
      bars.textContent = `Invalid JSON: ${String(err)}`;
      results.hidden = false;
    }
  };
}
