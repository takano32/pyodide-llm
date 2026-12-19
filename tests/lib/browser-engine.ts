// tests/lib/browser-engine.ts (T3158.3.1):
// Shared 3-engine (--browser chromium|firefox|webkit|chrome|msedge|all) CLI parser and
// Playwright launch-option builder for tests/browser/*.ts scripts.
import fs from "node:fs";
import * as playwright from "playwright-core";

export type BrowserEngine = "chromium" | "firefox" | "webkit";
export type BrowserChannel = "chrome" | "msedge";
export type BrowserTargetName = BrowserEngine | BrowserChannel;
export type PlaywrightBrowserType = typeof playwright.chromium;

export interface BrowserLaunchOptions {
  headless: boolean;
  channel?: BrowserChannel;
  executablePath?: string;
  args?: string[];
  acceptDownloads?: boolean;
}

export interface BrowserTarget {
  readonly name: BrowserTargetName;
  readonly engine: BrowserEngine;
  readonly browserType: PlaywrightBrowserType;
  readonly channel?: BrowserChannel;
  readonly executablePath?: string;
  readonly args: readonly string[];
}

export const ALL_BROWSER_ENGINES: readonly BrowserEngine[] = ["chromium", "firefox", "webkit"];

const VALID_BROWSER_NAMES = ["chromium", "firefox", "webkit", "chrome", "msedge", "all"] as const;

function resolveBrowserType(engine: BrowserEngine): PlaywrightBrowserType {
  switch (engine) {
    case "chromium":
      return playwright.chromium;
    case "firefox":
      return playwright.firefox;
    case "webkit":
      return playwright.webkit;
  }
}

function resolveExecutablePath(engine: BrowserEngine, channel?: BrowserChannel): string | undefined {
  if (channel) return undefined;
  if (engine === "chromium") {
    if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
    if (!fs.existsSync(playwright.chromium.executablePath()) && fs.existsSync("/usr/bin/chromium")) {
      return "/usr/bin/chromium";
    }
    return undefined;
  }
  if (engine === "firefox") {
    return process.env.FIREFOX_PATH || undefined;
  }
  return process.env.WEBKIT_PATH || undefined;
}

function buildTarget(name: BrowserTargetName, chromiumArgs: readonly string[]): BrowserTarget {
  const channel: BrowserChannel | undefined = name === "chrome" || name === "msedge" ? name : undefined;
  const engine: BrowserEngine = channel ? "chromium" : name === "firefox" ? "firefox" : name === "webkit" ? "webkit" : "chromium";
  return {
    name,
    engine,
    browserType: resolveBrowserType(engine),
    channel,
    executablePath: resolveExecutablePath(engine, channel),
    args: engine === "chromium" ? [...chromiumArgs] : [],
  };
}

function parseSingleBrowserName(raw: string, chromiumArgs: readonly string[]): BrowserTarget[] {
  const normalized = raw.trim().toLowerCase();
  if (normalized === "all") {
    return ALL_BROWSER_ENGINES.map((engine) => buildTarget(engine, chromiumArgs));
  }
  if (
    normalized === "chromium" ||
    normalized === "firefox" ||
    normalized === "webkit" ||
    normalized === "chrome" ||
    normalized === "msedge"
  ) {
    return [buildTarget(normalized, chromiumArgs)];
  }
  throw new Error(`Unsupported --browser value "${raw}". Expected one of: ${VALID_BROWSER_NAMES.join(", ")}`);
}

/**
 * Parse `--browser <name>`, `--browser=<name>`, or a positional engine name from `argv`.
 * Defaults to `[chromium]` when omitted.
 */
export function parseBrowserTargets(
  argv: readonly string[] = process.argv.slice(2),
  options: { readonly chromiumArgs?: readonly string[] } = {},
): BrowserTarget[] {
  const chromiumArgs = options.chromiumArgs ?? [];
  let rawBrowser: string | undefined;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--browser") {
      const next = argv[i + 1];
      if (!next || next.startsWith("-")) {
        throw new Error(`Missing value after --browser. Expected one of: ${VALID_BROWSER_NAMES.join(", ")}`);
      }
      rawBrowser = next;
      i += 1;
    } else if (arg.startsWith("--browser=")) {
      rawBrowser = arg.slice("--browser=".length);
    } else if (!arg.startsWith("-") && rawBrowser === undefined) {
      rawBrowser = arg;
    }
  }

  return parseSingleBrowserName(rawBrowser ?? "chromium", chromiumArgs);
}

/** Build Playwright launch options with Chromium-only flags cleanly guarded to Chromium. */
export function launchOptionsFor(target: BrowserTarget): BrowserLaunchOptions {
  const opts: BrowserLaunchOptions = { headless: true };
  if (target.channel) opts.channel = target.channel;
  if (target.executablePath) opts.executablePath = target.executablePath;
  if (target.args.length > 0) opts.args = [...target.args];
  return opts;
}

/** Format an unknown thrown value into a concise message without type casts. */
export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
