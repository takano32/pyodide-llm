// T309: what the page and the visitors' documents say of what opens, held to the tables it is made of.
//
//   (a) the model list's last entry (src/page/repository.ts's OTHER_REPOSITORY) names the families of the converter's
//       table (convert/families' FAMILIES, whose titles scripts/python_facts.py writes into src/runtime/built/facts/families.ts),
//       each once and in its order, and nothing else; one more family in the table is one more in the entry;
//   (b) README's ?hf= says the same families, as the converter's refusals say them ("A, B and C": convert/families'
//       named()). README is a document nobody builds, so it is not made from the table: it is held to it here, and a
//       family added to the converter fails this until README names it;
//   (c) the numbers README and docs/architecture.md say of the list's entries of Hugging Face (src/models.ts's MODELS,
//       the group "hf") and of those fetched as a GGUF (hf.weights a .gguf; as Q8_0 where its name says so);
//   (d) T779: every top-level note in docs/notes/ is indexed in docs/notes/README.md;
//   (e) T3154.1.2 / T3154.3.3: catalog/models.json and schema/families.json counts stay in sync with MODELS,
//       PYTHON_FAMILIES, and documented counts, and docs/notes/milestones/README.md indexes every milestone note.
//
//   node tests/checks/docs-check.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import { MODELS } from "../../src/models.ts";
import { OTHER_REPOSITORY, anyOf } from "../../src/page/repository.ts";
import { assertBuiltFileExists } from "../lib/built-guard.ts";

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const familiesPath = new URL("../../src/runtime/built/facts/families.ts", import.meta.url);
assertBuiltFileExists(familiesPath.pathname);
const familiesUrl = familiesPath.href;
const familiesMod: unknown = await import(familiesUrl);
assert.ok(isRecord(familiesMod) && Array.isArray(familiesMod.PYTHON_FAMILIES),
  "src/runtime/built/facts/families.ts must export PYTHON_FAMILIES array");
const families: readonly string[] = familiesMod.PYTHON_FAMILIES.map((item) => {
  assert.equal(typeof item, "string", "PYTHON_FAMILIES entries must be strings");
  return String(item);
});

const text = (name: string) => fs.readFileSync(new URL(`../../${name}`, import.meta.url), "utf8").replace(/\s+/g, " ");

// (a) the entry, by the one function that lists them
assert.equal(anyOf([]), "");
assert.equal(anyOf(["A"]), "A");
assert.equal(anyOf(["A", "B"]), "A or B");
assert.equal(anyOf(["A", "B", "C"]), "A, B or C");
const [head, listed] = OTHER_REPOSITORY.split(" — any ");
assert.equal(head, "Other repository…");
const named = listed.replace(" or ", ", ").split(", ");
assert.deepEqual(named, [...families], `the model list's last entry names ${named.join(", ")}, the converter's table ${families.join(", ")}`);
assert.ok(families.length > 1 && new Set(families).size === families.length, `the families' titles are many and each once: ${families}`);
const more = anyOf([...families, "Made-up"]);
assert.ok(more !== anyOf(families) && more.endsWith(`${families.at(-1)} or Made-up`), `one more family is not said: ${more}`);

// (b) README's ?hf=
const readme = text("README.md");
const said = `${families.slice(0, -1).join(", ")} and ${families.at(-1)}`;
assert.ok(readme.includes(`What it reads: the families ${said} (`),
  `README's ?hf= is to name the converter's families as "What it reads: the families ${said} (…": python_facts.py's families`);

// (c) the numbers of the entries
const hf = MODELS.filter((entry) => entry.group === "hf");
const weights = (entry: (typeof hf)[number]) => ("hf" in entry && entry.hf && "weights" in entry.hf ? String(entry.hf.weights) : "");
const gguf = hf.filter((entry) => /\.gguf$/i.test(weights(entry)));
const q8 = gguf.filter((entry) => /Q8_0/i.test(weights(entry)));
for (const [where, line] of [
  ["README.md", `(${hf.length} entries, from`],
  ["README.md", `(for ${gguf.length} of them a GGUF: Q8_0,`],
  ["docs/architecture.md", `${gguf.length} of the ${hf.length} Hugging Face entries in the list are fetched as a GGUF (${q8.length} as Q8_0,`],
]) {
  assert.ok(text(where).includes(line), `${where} is to say "${line}" (the list's entries of Hugging Face, those of a GGUF, of Q8_0)`);
}

// (d) T779: every top-level note in docs/notes/ is indexed in docs/notes/README.md and active docs links resolve
const notesDir = new URL("../../docs/notes/", import.meta.url);
const notesReadme = fs.readFileSync(new URL("README.md", notesDir), "utf8");
const unindexedNotes = fs.readdirSync(notesDir, { encoding: "utf8" })
  .filter((f: string) => f.endsWith(".md") && f !== "README.md")
  .filter((f: string) => !notesReadme.includes(f));
assert.deepEqual(unindexedNotes, [], `docs/notes/ files missing from docs/notes/README.md: ${unindexedNotes.join(", ")}`);

// (e) T3154.1.2 & T3154.3.3: catalog/models.json, schema/families.json, and docs/notes/milestones/README.md freshness
const catalogJson: unknown = JSON.parse(fs.readFileSync(new URL("../../catalog/models.json", import.meta.url), "utf8"));
assert.ok(isRecord(catalogJson) && Array.isArray(catalogJson.models), "catalog/models.json must contain a models array");
const catalogModels = catalogJson.models;
assert.equal(catalogModels.length, MODELS.length,
  `catalog/models.json has ${catalogModels.length} models, src/models.ts has ${MODELS.length}`);
let catalogHf = 0;
let catalogGguf = 0;
let catalogQ8 = 0;
for (const entry of catalogModels) {
  if (!isRecord(entry) || entry.group !== "hf") continue;
  catalogHf += 1;
  const hfObj = isRecord(entry.hf) ? entry.hf : null;
  const w = hfObj && typeof hfObj.weights === "string" ? hfObj.weights : "";
  if (/\.gguf$/i.test(w)) {
    catalogGguf += 1;
    if (/Q8_0/i.test(w)) catalogQ8 += 1;
  }
}
assert.equal(catalogHf, hf.length, `catalog/models.json HF count (${catalogHf}) != MODELS HF count (${hf.length})`);
assert.equal(catalogGguf, gguf.length, `catalog/models.json GGUF count (${catalogGguf}) != MODELS GGUF count (${gguf.length})`);
assert.equal(catalogQ8, q8.length, `catalog/models.json Q8_0 count (${catalogQ8}) != MODELS Q8_0 count (${q8.length})`);

const schemaFamiliesJson: unknown = JSON.parse(fs.readFileSync(new URL("../../schema/families.json", import.meta.url), "utf8"));
assert.ok(isRecord(schemaFamiliesJson) && Array.isArray(schemaFamiliesJson.families),
  "schema/families.json must contain a families array");
assert.equal(schemaFamiliesJson.families.length, families.length,
  `schema/families.json has ${schemaFamiliesJson.families.length} families, PYTHON_FAMILIES has ${families.length}`);

const milestonesDir = new URL("../../docs/notes/milestones/", import.meta.url);
const milestonesReadme = fs.readFileSync(new URL("README.md", milestonesDir), "utf8");
assert.ok(notesReadme.includes("milestones/README.md"), "docs/notes/README.md must link to milestones/README.md");
const unindexedMilestones = fs.readdirSync(milestonesDir, { encoding: "utf8" })
  .filter((f: string) => f.endsWith(".md") && f !== "README.md")
  .filter((f: string) => !milestonesReadme.includes(`(${f})`));
assert.deepEqual(unindexedMilestones, [],
  `docs/notes/milestones/ files missing from docs/notes/milestones/README.md: ${unindexedMilestones.join(", ")}`);

console.log(`docs-check: the model list's last entry and README name the converter's ${families.length} families ` +
  `(schema/families.json: ${schemaFamiliesJson.families.length}); ` +
  `README and docs/architecture.md say ${hf.length} entries of Hugging Face, ${gguf.length} of a GGUF, ${q8.length} of Q8_0 ` +
  `(catalog/models.json: ${catalogModels.length} total)`);
