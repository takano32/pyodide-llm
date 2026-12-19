// src/page/sources-list.ts (T1019):
// Hydrate the model & license attribution list inside #settings on first open,
// keeping dist/index.html slim (~27 kB instead of ~120 kB) for fast mobile FCP.
import { loadLicensesAsync, loadSourcesAsync } from "../models/catalog-index.ts";

const LOCAL_LICENSE: Record<string, string> = {
  "sbintuitions/tiny-lm": "models/tiny-lm.LICENSE.txt",
  "mozilla/translations": "models/translations/LICENSE.txt",
};

const ELSEWHERE: Record<string, string> = {
  "mozilla/translations": "https://github.com/mozilla/translations",
};

export async function mountSourcesListUI(): Promise<void> {
  if (typeof document === "undefined") return;
  const list = document.querySelector("ul.sources");
  if (!(list instanceof HTMLElement)) return;
  if (list.dataset.hydrated === "true") return;

  const [allSources, { licenseTexts: LICENSE_TEXTS }] = await Promise.all([
    loadSourcesAsync(),
    loadLicensesAsync(),
  ]);
  if (list.dataset.hydrated === "true") return;

  const fragment = document.createDocumentFragment();
  for (const { repo, license, notice, names } of allSources) {
    const repoHref = ELSEWHERE[repo] ?? `https://huggingface.co/${repo}`;
    const licHref = LOCAL_LICENSE[repo] ?? LICENSE_TEXTS[repo] ?? repoHref;

    const li = document.createElement("li");
    const repoLink = document.createElement("a");
    repoLink.href = repoHref;
    repoLink.textContent = repo;

    const licLink = document.createElement("a");
    licLink.href = licHref;
    licLink.textContent = license;

    const tail = notice ? `. ${notice}` : "";
    li.append(repoLink, " (", licLink, `): ${names.join(", ")}${tail}`);
    fragment.append(li);
  }
  list.replaceChildren(fragment);
  list.dataset.hydrated = "true";
}
