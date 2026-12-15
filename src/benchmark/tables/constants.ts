// Shared lightweight benchmark constants and URL helpers (T3017).
// Extracted so src/page/ can import them without pulling in the full src/bench.ts barrel.

// T156: CPU speed and GPU usage localStorage keys + decay helper
export const CPU_SPEED_KEY = "benchmark:cpu";
export const USAGE_KEY = "gpu:usage";
export const USAGE_DECAY = 0.8;

export const usedAfter = (
  kept: { prompt?: number; written?: number } | null | undefined,
  prompt: number,
  written: number,
) => ({
  prompt: (kept?.prompt ?? 0) * USAGE_DECAY + prompt,
  written: (kept?.written ?? 0) * USAGE_DECAY + written,
});

// T93 / T190: localStorage key for remembered thread count per model and device
export const threadsKey = (
  id: string,
  nav: Pick<Navigator, "hardwareConcurrency" | "userAgent"> & { deviceMemory?: number },
) => `threads:${id}:${nav.hardwareConcurrency}:${nav.deviceMemory ?? ""}:${nav.userAgent}`;

// Environment metadata passed to benchmark Markdown and GitHub issue report URLs
type Told = { model?: string; pyodide?: string; build?: string; site?: string };
export type Environment = { userAgent: string; threads?: number; memory?: number } & Told;

// T91: GitHub benchmark issue reporting helpers
export const REPOSITORY = "takano32/pyodide-llm";
export const QUESTIONS: [name: string, example: string][] = [
  ["Device", "e.g. Pixel 8, MacBook Air M2, a desktop with a Ryzen 7 7700"],
  ["OS", "e.g. Android 16, macOS 26, Windows 11"],
  ["Browser", "e.g. Chrome 148, Safari 26, Firefox 150"],
];

export function reportBody(markdown: string): string {
  return [
    ...QUESTIONS.map(([name, example]) => `**${name}**: (${example})`),
    "",
    "<!-- the page's Markdown, as the page wrote it: please leave it as it is -->",
    markdown,
  ].join("\n");
}

export const REPORT_LIMIT = 7000;
export const TOO_LONG = "The results were too long for the link and are on your clipboard: please paste them here.";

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
  const body = !reportTooLong(markdown, environment)
    ? markdown
    : summary && !reportTooLong(summary, environment)
      ? summary
      : TOO_LONG;
  return issueUrl(body, environment);
}
