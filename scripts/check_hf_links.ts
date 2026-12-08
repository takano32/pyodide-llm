// scripts/check_hf_links.ts (T875.1): Lightweight HEAD reachability and gated-repo detector
// for all Hugging Face entries in catalog/models.json.
//
//   node scripts/check_hf_links.ts [--concurrency 12] [--timeout 15000] [--limit N] [--json]
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
export const CATALOG_PATH = path.join(root, "catalog", "models.json");
const DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)";

export type TargetKind = "weights" | "config" | "tokenizer" | "vocabulary" | "mmproj";

export type HfTarget = {
  url: string;
  repo: string;
  revision: string;
  file: string;
  kinds: TargetKind[];
  modelIds: string[];
};

export type CatalogEntry = {
  id: string;
  hf?: {
    repo?: string;
    revision?: string;
    weights?: string | string[];
    config?: string;
    tokenizer?: string;
    vocabulary?: {
      repo?: string;
      revision?: string;
      tokenizer?: string;
    };
    mmproj?: {
      repo?: string;
      revision?: string;
      file?: string;
    };
  };
};

export type CheckOutcome = {
  target: HfTarget;
  ok: boolean;
  status: number;
  category: "ok" | "gated" | "missing" | "error";
  detail: string;
};

export type CheckOptions = {
  concurrency?: number;
  timeoutMs?: number;
  retries?: number;
  fetchImpl?: typeof fetch;
};

function resolveUrl(repo: string, revision: string, file: string): string {
  const encodedFile = file.split("/").map((part) => encodeURIComponent(part)).join("/");
  return `https://huggingface.co/${repo}/resolve/${encodeURIComponent(revision)}/${encodedFile}`;
}

export function collectHfTargets(models: CatalogEntry[]): HfTarget[] {
  const map = new Map<string, HfTarget>();
  const add = (repo: string | undefined, revision: string | undefined, file: string | undefined, kind: TargetKind, modelId: string) => {
    if (!repo || !revision || !file) return;
    const url = resolveUrl(repo, revision, file);
    const existing = map.get(url);
    if (existing) {
      if (!existing.kinds.includes(kind)) existing.kinds.push(kind);
      if (!existing.modelIds.includes(modelId)) existing.modelIds.push(modelId);
      return;
    }
    map.set(url, { url, repo, revision, file, kinds: [kind], modelIds: [modelId] });
  };

  for (const model of models) {
    const hf = model.hf;
    if (!hf) continue;
    const weights = Array.isArray(hf.weights) ? hf.weights : hf.weights ? [hf.weights] : [];
    for (const weight of weights) add(hf.repo, hf.revision, weight, "weights", model.id);
    if (hf.config) add(hf.repo, hf.revision, hf.config, "config", model.id);
    if (hf.tokenizer) add(hf.repo, hf.revision, hf.tokenizer, "tokenizer", model.id);
    if (hf.vocabulary?.repo && hf.vocabulary.revision) {
      add(hf.vocabulary.repo, hf.vocabulary.revision, hf.vocabulary.tokenizer ?? "tokenizer.json", "vocabulary", model.id);
    }
    if (hf.mmproj?.repo && hf.mmproj.revision && hf.mmproj.file) {
      add(hf.mmproj.repo, hf.mmproj.revision, hf.mmproj.file, "mmproj", model.id);
    }
  }
  return [...map.values()];
}

function classifyStatus(status: number, errorHeader: string | null): Pick<CheckOutcome, "ok" | "category" | "detail"> {
  if (status === 200 || status === 301 || status === 302 || status === 307 || status === 308) {
    return { ok: true, category: "ok", detail: `HTTP ${status}` };
  }
  if (status === 401 || status === 403) {
    return { ok: false, category: "gated", detail: errorHeader ? `HTTP ${status} (${errorHeader})` : `HTTP ${status} (gated or unauthorized)` };
  }
  if (status === 404 || status === 410) {
    return { ok: false, category: "missing", detail: errorHeader ? `HTTP ${status} (${errorHeader})` : `HTTP ${status} (not found)` };
  }
  return { ok: false, category: "error", detail: errorHeader ? `HTTP ${status} (${errorHeader})` : `HTTP ${status}` };
}

async function probeOnce(target: HfTarget, fetchImpl: typeof fetch, timeoutMs: number): Promise<CheckOutcome> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(new Error(`timeout after ${timeoutMs}ms`)), timeoutMs);
  try {
    const res = await fetchImpl(target.url, {
      method: "HEAD",
      redirect: "manual",
      signal: controller.signal,
      headers: { "User-Agent": DEFAULT_USER_AGENT },
    });
    const errorHeader = res.headers.get("x-error-code") ?? res.headers.get("x-error-message");
    return { target, status: res.status, ...classifyStatus(res.status, errorHeader) };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return { target, ok: false, status: 0, category: "error", detail: message };
  } finally {
    clearTimeout(timer);
  }
}

export async function checkHfTargets(targets: HfTarget[], options: CheckOptions = {}): Promise<CheckOutcome[]> {
  const concurrency = Math.max(1, options.concurrency ?? 12);
  const timeoutMs = options.timeoutMs ?? 15_000;
  const retries = options.retries ?? 2;
  const fetchImpl = options.fetchImpl ?? fetch;

  const outcomes: CheckOutcome[] = new Array(targets.length);
  let cursor = 0;

  const worker = async () => {
    while (true) {
      const idx = cursor++;
      if (idx >= targets.length) return;
      const target = targets[idx];
      let outcome = await probeOnce(target, fetchImpl, timeoutMs);
      for (let attempt = 0; attempt < retries && outcome.category === "error" && (outcome.status === 0 || outcome.status === 429 || outcome.status >= 500); attempt++) {
        await new Promise((resolve) => setTimeout(resolve, 400 * (attempt + 1)));
        outcome = await probeOnce(target, fetchImpl, timeoutMs);
      }
      // Sharded safetensors repos expose model.safetensors.index.json instead of a single model.safetensors
      if (outcome.category === "missing" && target.file === "model.safetensors") {
        const indexTarget: HfTarget = { ...target, file: "model.safetensors.index.json", url: resolveUrl(target.repo, target.revision, "model.safetensors.index.json") };
        const fallback = await probeOnce(indexTarget, fetchImpl, timeoutMs);
        if (fallback.ok) outcome = { ...fallback, target, detail: `${fallback.detail} (via model.safetensors.index.json)` };
      }
      outcomes[idx] = outcome;
    }
  };

  await Promise.all(Array.from({ length: Math.min(concurrency, Math.max(1, targets.length)) }, () => worker()));
  return outcomes;
}

export function formatMarkdownSummary(outcomes: CheckOutcome[]): string {
  const okCount = outcomes.filter((o) => o.ok).length;
  const failed = outcomes.filter((o) => !o.ok);
  const lines = [
    `## Hugging Face Catalog Link Check`,
    ``,
    `- Checked unique URLs: **${outcomes.length}**`,
    `- Reachable: **${okCount}**`,
    `- Problems: **${failed.length}**`,
  ];
  if (failed.length > 0) {
    lines.push(``, `| Category | Status | Repo | File | Models | Detail |`, `|---|---:|---|---|---|---|`);
    for (const item of failed) {
      lines.push(`| ${item.category} | ${item.status} | \`${item.target.repo}\` | \`${item.target.file}\` | ${item.target.modelIds.join(", ")} | ${item.detail} |`);
    }
  }
  return `${lines.join("\n")}\n`;
}

async function main() {
  const args = process.argv.slice(2);
  const readFlag = (name: string): string | undefined => {
    const idx = args.indexOf(name);
    return idx >= 0 ? args[idx + 1] : undefined;
  };
  const concurrency = Number(readFlag("--concurrency") ?? "12");
  const timeoutMs = Number(readFlag("--timeout") ?? "15000");
  const limitRaw = readFlag("--limit");
  const asJson = args.includes("--json");
  const jsonOut = readFlag("--json-out");
  const writeSummary = args.includes("--summary");

  const catalog = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8")) as { models: CatalogEntry[] };
  let targets = collectHfTargets(catalog.models);
  if (limitRaw !== undefined) {
    targets = targets.slice(0, Math.max(0, Number(limitRaw)));
  }

  const started = performance.now();
  const outcomes = await checkHfTargets(targets, { concurrency, timeoutMs });
  const seconds = ((performance.now() - started) / 1000).toFixed(1);
  const failed = outcomes.filter((o) => !o.ok);

  if (writeSummary && process.env.GITHUB_STEP_SUMMARY) {
    fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, formatMarkdownSummary(outcomes));
  }

  const report = { checked: outcomes.length, ok: outcomes.length - failed.length, failed: failed.length, seconds: Number(seconds), problems: failed };
  if (jsonOut) {
    fs.mkdirSync(path.dirname(jsonOut), { recursive: true });
    fs.writeFileSync(jsonOut, JSON.stringify(report, null, 2));
  }
  if (asJson) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    console.log(`check_hf_links: ${outcomes.length - failed.length}/${outcomes.length} reachable (${failed.length} problems) in ${seconds}s`);
    for (const item of failed) {
      console.log(`  [${item.category}] ${item.detail} — ${item.target.repo}@${item.target.revision.slice(0, 8)}/${item.target.file} (models: ${item.target.modelIds.join(", ")})`);
    }
  }

  if (failed.length > 0) process.exit(1);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await main();
}
