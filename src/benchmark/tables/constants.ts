// Shared lightweight benchmark constants and URL helpers (T3017, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };

const C = spec.constants;
export const CPU_SPEED_KEY = C.cpu_speed_key;
export const USAGE_KEY = C.usage_key;
export const USAGE_DECAY = C.usage_decay;
export const REPOSITORY = C.repository;
export const QUESTIONS: [name: string, example: string][] = C.questions.map((q) => [q.name, q.example]);
export const REPORT_LIMIT = C.report_limit;
export const TOO_LONG = C.too_long;

type Told = { model?: string; pyodide?: string; build?: string; site?: string };
export type Environment = { userAgent: string; threads?: number; memory?: number } & Told;

export const usedAfter = (kept: { prompt?: number; written?: number } | null | undefined, prompt: number, written: number) => ({
  prompt: (kept?.prompt ?? 0) * USAGE_DECAY + prompt,
  written: (kept?.written ?? 0) * USAGE_DECAY + written,
});

export const threadsKey = (
  id: string,
  nav: Pick<Navigator, "hardwareConcurrency" | "userAgent"> & { deviceMemory?: number },
) => `threads:${id}:${nav.hardwareConcurrency}:${nav.deviceMemory ?? ""}:${nav.userAgent}`;

export function reportBody(markdown: string): string {
  return [...QUESTIONS.map(([name, example]) => `**${name}**: (${example})`), "", C.report_comment, markdown].join("\n");
}

const issueUrl = (body: string, environment: Environment) =>
  `https://github.com/${REPOSITORY}/issues/new?${new URLSearchParams({
    template: "benchmark.md",
    title: `Benchmark: ${environment.model ?? "this device"}`,
    body: reportBody(body),
  })}`;

export const throughLogin = (url: string) => `https://github.com/login?return_to=${encodeURIComponent(url)}`;
export const reportTooLong = (markdown: string, environment: Environment): boolean =>
  throughLogin(issueUrl(markdown, environment)).length > REPORT_LIMIT;

export function reportUrl(markdown: string, environment: Environment, summary?: string): string {
  const body = !reportTooLong(markdown, environment) ? markdown : summary && !reportTooLong(summary, environment) ? summary : TOO_LONG;
  return issueUrl(body, environment);
}
