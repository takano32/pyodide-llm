// T1436: Network line / paced download benchmark runner split from src/runtime/benchmark/sections.ts.
import { errorMessage } from "../failure.ts";
import type { Alive, LineFetched, LineFound, ToSections } from "../contracts/benchmark.ts";

export type StageFn = (name: string, at: number, of: number) => void;

// ---- the line. A fetch read to its end, or read no faster than rate (MB/s): each piece is taken only when the bytes
// so far are due at that rate. Chromium and Firefox then stop taking from the connection, and the server's sending
// slows with it (the connection's flow control): what is paced is this page's download, not the whole line of the
// device. WebKit does not stop taking (T134's review): there only this page's reading is paced.
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
// A fetch that brings nothing for STALL_MS is given up (as the model's worker gives up on Pyodide, T118), and while
// bytes come the page hears of it once a second: its own deadline is for a section that says nothing at all.
const STALL_MS = 30_000;
// range: false for a part of the site's model, which GitHub Pages sends gzipped and answers a range of with a piece of
// the gzip stream (AGENTS.md): the whole part, read to its end
export async function measure(
  url: string,
  { bytes, rate, range = true, stallMs = STALL_MS }: { bytes: number; rate?: number; range?: boolean; stallMs?: number },
): Promise<LineFetched> {
  if (!Number.isFinite(bytes) || bytes <= 0) throw new Error(`invalid byte count: ${bytes}`);
  const safeRate = typeof rate === "number" && Number.isFinite(rate) && rate > 0 ? rate : undefined;
  const effectiveStallMs = Number.isFinite(stallMs) && stallMs > 0 ? stallMs : STALL_MS;
  const began = performance.now();
  const abort = new AbortController();
  let stalled = false, told = began, timer: ReturnType<typeof setTimeout> | undefined;
  const alive = () => {
    clearTimeout(timer);
    timer = setTimeout(() => { stalled = true; abort.abort(); }, effectiveStallMs);
    if (performance.now() - told > 1000) {
      told = performance.now();
      if (typeof postMessage === "function") postMessage({ alive: true } satisfies Alive);
    }
  };
  alive();
  let res: Response | undefined, headers: number | undefined, got = 0, first: number | undefined;
  try {
    res = await fetch(url, { headers: range ? { Range: `bytes=0-${bytes - 1}` } : {}, cache: "no-store", signal: abort.signal });
    if (!res.ok) throw new Error(`${url.split("?")[0]}: ${res.status}`);
    headers = performance.now() - began;
    if (!res.body) throw new Error("empty response body");
  const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      alive();
      if (done) break;
      first ??= performance.now();
      got += value.length;
      // the last piece waits too: WebKit takes the whole range whether it is read or not and hands it over in large
      // pieces, so there only the reading is paced, and a last piece taken at once made the rate look many times higher
      if (safeRate) {
        const due = first + (Math.min(got, bytes) / (safeRate * 1e6)) * 1000;
        const waitMs = Math.min(due - performance.now(), effectiveStallMs);
        if (waitMs > 0) await sleep(waitMs);
      }
      if (got >= bytes) {
        // a server that sends the whole file for a range (WebKit and Hugging Face's CDN, T112) is read no further
        Promise.resolve(reader.cancel?.()).catch(() => {});
        break;
      }
    }
  } catch (error) {
    throw stalled ? new Error(`no bytes came for ${Math.round(effectiveStallMs / 1000)} s`) : error;
  } finally {
    clearTimeout(timer);
  }
  const ended = performance.now();
  const elapsed = Math.max(0, ended - (first ?? began)) / 1000;
  return { status: res?.status ?? 0, headersMs: Math.max(0, headers ?? 0), firstByteMs: Math.max(0, (first ?? ended) - began),
           bytes: Math.min(got, bytes), MBps: elapsed > 0 ? Math.min(got, bytes) / 1e6 / elapsed : 0 };
}

export async function line({ site, hf, rates = [], seconds = 4 }: Extract<ToSections, { step: "line" }>, stage: StageFn): Promise<LineFound> {
  const safeRates = rates.filter((r) => typeof r === "number" && Number.isFinite(r) && r > 0);
  const safeSeconds = typeof seconds === "number" && Number.isFinite(seconds) && seconds > 0 ? seconds : 4;
  const out: LineFound = { site: null, hf: null, paced: [] };
  const stages = 2 + safeRates.length;
  stage("this site: a part of the model", 1, stages);
  try {
    out.site = await measure(site.url, site);
  } catch (error) {
    out.site = { error: errorMessage(error) };
  }
  stage("huggingface.co: a range of a model", 2, stages);
  try {
    out.hf = await measure(hf.url, { bytes: hf.bytes });
  } catch (error) {
    out.hf = { error: errorMessage(error) };
    return out;
  }
  for (const [i, rate] of safeRates.entries()) {
    stage(`huggingface.co no faster than ${rate} MB/s`, 3 + i, stages);
    // a line slower than the rate asked for cannot be paced to it: said as such, not measured for ever
    if (out.hf && out.hf.MBps !== undefined && out.hf.MBps < rate) {
      out.paced.push({ rate, slower: true });
      continue;
    }
    try {
      out.paced.push({ rate, ...(await measure(hf.url, { bytes: Math.round(rate * 1e6 * safeSeconds), rate })) });
    } catch (error) {
      out.paced.push({ rate, error: errorMessage(error) });
    }
  }
  return out;
}
