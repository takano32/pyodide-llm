// tests/checks/ci-runs.ts (T679, T1404): pure helpers for `node tests/checks/ci.ts`:
// run selection (deployOfCommit, againOf, newerOf, notFound), gh error classification,
// safe JSON/option parsing, and failure log summarization. No gh, no clock, no network.
// A run here is the API's: { id, event, head_sha, created_at }.

// the minute either side of the job "again" in which its dispatch is made (the API's created_at and the job's started_at
// and completed_at come from two clocks)
export type Run = { id: number; event: string; head_sha: string; created_at: string; html_url?: string };
export type AgainJob = { started_at: string; completed_at?: string | null };
export type GhErrorKind = "rate_limit" | "auth" | "not_found" | "client_error" | "missing_binary" | "transient";
export type GhErrorInfo = { kind: GhErrorKind; retryable: boolean; summary: string; hint?: string };

export const AGAIN_SLACK = 60000;

// the deploy of a commit: the push's run before a dispatch's. A run that the job "again" dispatched has the same commit
// when main did not move, and is newer: taking the newest would wait for it alone and never see the push's failure
export function deployOfCommit(runs: Run[]): Run | undefined {
  return runs.find((run) => run.event === "push") ?? runs[0];
}

// the run the job "again" started: a dispatch of main made while that job ran (it runs main's head,
// which is another commit when a push came in between), the newest of them. Bounded on both sides, so a call made long
// after (ci.ts deploy --sha of an old commit) does not take a later dispatch of someone else's
export function againOf(runs: Run[], again: AgainJob): Run | undefined {
  const from = Date.parse(again.started_at) - AGAIN_SLACK;
  const to = again.completed_at ? Date.parse(again.completed_at) + AGAIN_SLACK : Infinity;
  return runs
    .filter((run) => run.event === "workflow_dispatch")
    .filter((run) => Date.parse(run.created_at) >= from && Date.parse(run.created_at) <= to)
    .sort((a, b) => b.id - a.id)[0];
}

// whether the list of dispatches can still change: until a minute after the job "again" ended its dispatch may not be
// in the API's list yet
export const againMayAppear = (again: AgainJob, now: number) => !again.completed_at || now <= Date.parse(again.completed_at) + AGAIN_SLACK;

// a newer deploy of main than run `after` (it has the commit too): the newest
export function newerOf(runs: Run[], after: number): Run | undefined {
  return runs.filter((run) => run.id > after).sort((a, b) => b.id - a.id)[0];
}

// the dates the API takes in `created=` for the minutes of the job "again"
export function againWindow(again: AgainJob) {
  const day = (ms: number) => new Date(ms).toISOString().replace(/\.\d+Z$/, "Z");
  const from = day(Date.parse(again.started_at) - AGAIN_SLACK);
  return again.completed_at ? `${from}..${day(Date.parse(again.completed_at) + AGAIN_SLACK)}` : `>=${from}`;
}

// T690: a run's own page (actions/runs/<ID>) can answer 404 for a moment after GitHub gave the run's ID.
export const NOT_FOUND_GRACE = 120000;
export const NOT_FOUND_EVERY = 5000;

// what a 404 of run `target` means at `now`: "missing" (its wait ends, exit 3) or "again" (look again).
export function notFound(target: { state?: string; since?: number }, now: number) {
  if (target.state || target.since === undefined) return "missing";
  return now - target.since < NOT_FOUND_GRACE ? "again" : "missing";
}

// T1404: classify `gh` CLI failures into actionable, retry-aware categories.
export function classifyGhError(raw: string): GhErrorInfo {
  const lines = raw.trim().split("\n").map((line) => line.trim()).filter(Boolean);
  const summary = lines.at(-1) ?? "unknown gh error";
  if (/ENOENT|spawn gh|not found.*gh/i.test(raw)) {
    return { kind: "missing_binary", retryable: false, summary, hint: "install GitHub CLI (gh) and ensure it is in PATH" };
  }
  if (/rate limit|secondary rate limit|abuse detection|HTTP 429/i.test(raw)) {
    return { kind: "rate_limit", retryable: true, summary, hint: "waiting for GitHub API rate limit window" };
  }
  if (/HTTP 401|not logged into|authentication|bad credentials/i.test(raw) || (/HTTP 403/i.test(raw) && !/rate limit/i.test(raw))) {
    return { kind: "auth", retryable: false, summary, hint: "run 'gh auth login' or verify workflow/repo token scopes" };
  }
  if (/HTTP 404|\b404 Not Found\b/i.test(raw)) {
    return { kind: "not_found", retryable: false, summary };
  }
  if (/HTTP 4(0[0-3]|22)|Unprocessable Entity|workflow does not have/i.test(raw)) {
    return { kind: "client_error", retryable: false, summary };
  }
  return { kind: "transient", retryable: true, summary };
}

// T1404: validate `--minutes` option to prevent NaN/non-positive deadlines.
export function validateMinutes(raw: string | number): number {
  const value = typeof raw === "number" ? raw : Number(raw);
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`--minutes must be a positive number (got: ${String(raw)})`);
  }
  return value;
}

// T1404: parse GitHub API JSON with contextual diagnostics when HTML or truncated responses arrive.
export function parseJsonSafe<T = ReturnType<typeof JSON.parse>>(text: string, context: string): T {
  try {
    return JSON.parse(text) as T;
  } catch (error) {
    const snippet = text.trim().slice(0, 120).replace(/\s+/g, " ");
    const reason = error instanceof Error ? error.message : String(error);
    throw new Error(`invalid JSON from ${context} (${reason}): ${snippet || "<empty>"}`);
  }
}

// T1404: extract concise failure lines from a GitHub Actions job log, falling back when ##[error] is absent.
export function extractFailureSummary(rawLog: string, maxLines = 15): string[] {
  const lines = rawLog.split("\n").map((line) => line.replace(/^\d{4}-\d\d-\d\dT[\d:.]+Z /, "").replace(/\r$/, ""));
  let end = lines.findIndex((line) => line.startsWith("##[error]"));
  if (end < 0) {
    end = lines.findIndex((line) => /\b(FAILED|AssertionError|Traceback \(most recent call last\)|UnhandledPromiseRejection|Error:)\b/.test(line));
  }
  const sliceEnd = end < 0 ? lines.length : end + 1;
  const step = lines.slice(0, sliceEnd).findLastIndex((line) => line.startsWith("##[group]Run "));
  const printed = lines
    .slice(Math.max(0, step), sliceEnd)
    .filter((line) => line.trim() && !/^(\x1b\[36;1m|##\[(group|endgroup)\]|shell: |env:$|  [A-Z0-9_]+: )/.test(line));
  return printed.slice(-Math.max(1, maxLines));
}
