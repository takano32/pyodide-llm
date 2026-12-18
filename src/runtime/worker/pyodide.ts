// worker/pyodide.ts (T350): the version of Pyodide, its loading in named steps, and the watch that tells a slow line
// from one that stopped (T118, T129). It holds nothing of the worker's state but the count of the model's bytes that
// came (T298: modelPartArrived()): init() of worker.ts keeps what this loads.
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import { Failure, isError, told } from "../failure.ts";
import type { Status } from "../contracts/messages.ts";
import type { Pyodide, PyodideModule } from "../contracts/python.ts";

// the version becomes part of a CDN URL, so accept nothing but a plain version number
const PYODIDE_VERSION_PATTERN = /^\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?$/;

const PYODIDE_RETRY_STATUSES = new Set([429, 502, 503, 504]);
const PYODIDE_RETRY_DELAYS_MS: readonly number[] = [150, 300];

function retryAfterMs(res: Response, capMs: number): number | null {
  const raw = res.headers?.get?.("retry-after");
  if (!raw) return null;
  const secs = Number(raw.trim());
  if (!Number.isFinite(secs) || secs < 0) return null;
  return Math.min(Math.round(secs * 1000), capMs);
}

function waitBackoff(ms: number, signal?: AbortSignal | null): Promise<void> {
  if (signal?.aborted) return Promise.reject(signal.reason ?? new Error("Aborted"));
  if (ms <= 0) return Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason ?? new Error("Aborted"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/**
 * T1784: Exponential-backoff fetch wrapper for Pyodide version resolution and CDN assets.
 * Retries transient network errors and HTTP 429/502/503/504 on idempotent GET/HEAD requests,
 * respecting AbortSignal and Retry-After headers.
 */
export async function fetchPyodideWithBackoff(
  fetcher: typeof fetch,
  input: Parameters<typeof fetch>[0],
  init?: Parameters<typeof fetch>[1],
  opts: {
    delaysMs?: readonly number[];
    maxRetryAfterMs?: number;
    onRetry?: (attempt: number, delayMs: number, reason: string) => void;
  } = {},
): Promise<Response> {
  const method = (init?.method ?? "GET").toUpperCase();
  const idempotent = method === "GET" || method === "HEAD";
  const delays = idempotent ? (opts.delaysMs ?? PYODIDE_RETRY_DELAYS_MS) : [];
  const maxRetryAfterMs = opts.maxRetryAfterMs ?? 2000;
  const signal = init?.signal ?? null;

  for (let attempt = 0; ; attempt++) {
    if (signal?.aborted) throw signal.reason ?? new Error("Aborted");
    try {
      const res = await fetcher(input, init);
      if (!PYODIDE_RETRY_STATUSES.has(res.status) || attempt >= delays.length) {
        return res;
      }
      const delay = retryAfterMs(res, maxRetryAfterMs) ?? delays[attempt];
      opts.onRetry?.(attempt + 1, delay, `HTTP ${res.status}`);
      await waitBackoff(delay, signal);
    } catch (error) {
      if (signal?.aborted || (isError(error) && error.name === "AbortError") || attempt >= delays.length) {
        throw error;
      }
      const delay = delays[attempt];
      opts.onRetry?.(attempt + 1, delay, told(error));
      await waitBackoff(delay, signal);
    }
  }
}


// T298 (the review of T129, the owner's choice of 2026-11-26): the bytes of the model's parts that have come so far
// (download() of sources.ts says each chunk: a model of this site is fetched at once, while Pyodide loads). They count
// as a line that is alive. The parts start before Pyodide's own fetches are counted (the version is asked for first),
// and a line that they fill (a slow one, or one with a deep queue) holds the first bytes of a new connection back for
// longer than the stillness that is called a stop (slow.yml at 0.15 Mbps with one queue of 256 KB gave up "the
// loader" after 30 seconds while the model's part was arriving). The price: a jsDelivr that is down is found only
// QUIET_SECONDS after the model's last byte, not after QUIET_SECONDS (TASKS.md's T298).
let modelBytes = 0;
export function modelPartArrived(bytes: number) {
  modelBytes += bytes;
}

// { promise, cancel }: the promise settles once count() has not changed for seconds ticks of one second that ran.
// Ticks, not the clock's seconds: a page that a phone froze while another app was in front, or a worker busy for a
// long while, runs none, and a clock that jumped over it would call the line stopped (T129's review, as T120's).
function silence(seconds: number, count: () => number) {
  let timer: ReturnType<typeof setInterval>;
  const promise = new Promise<void>((resolve) => {
    let seen = -1, silent = 0;
    timer = setInterval(() => {
      const now = count();
      if (now !== seen) {
        [seen, silent] = [now, 0];
      } else if (++silent >= seconds) {
        clearInterval(timer);
        resolve();
      }
    }, 1000);
  });
  return { promise, cancel: () => clearInterval(timer) };
}

// the latest release on npm (the "latest" tag never points at an alpha), or ?pyodide=<version> to force one.
// T129 (1): its answer is a hundred bytes, so a connection that opened and never answered left "Loading Pyodide" for
// ever (the review of T118). It is given up after QUIET_SECONDS without a sign of life, like a step of Pyodide's (the
// page may try again without the service worker). Not a step under watchArrivals(), which is not on yet. On a line the
// model's parts fill, the first bytes of a new connection wait behind them (slow.yml, the review of T129: 20.5 s behind
// a 1 MB model at 0.4 Mbps with the oldest connection served first, 14.2 s through one queue of 256 KB at 0.4 Mbps,
// 0.8 s with the line shared by turns), so the model's bytes that come meanwhile are a sign of life (T298: modelBytes).
export async function resolvePyodideVersion(search: string) {
  const forced = new URLSearchParams(search).get("pyodide");
  if (forced && PYODIDE_VERSION_PATTERN.test(forced)) {  // (none: null, which is read as "null" and is no version)
    return forced;
  }
  const given = new AbortController();
  const silent = silence(QUIET_SECONDS, () => modelBytes);
  silent.promise.then(() => given.abort());
  let version: string;
  try {
    const res = await fetchPyodideWithBackoff(
      fetch,
      "https://data.jsdelivr.com/v1/packages/npm/pyodide/resolved?specifier=latest",
      { signal: given.signal },
    );
    if (!res.ok) {
      throw new Error(
        `Could not resolve the latest Pyodide version: data.jsdelivr.com returned HTTP ${res.status} (${res.statusText || "service unavailable"}). Check your connection and reload.`,
      );
    }
    version = (await res.json()).version;
  } catch (error) {
    if (!given.signal.aborted) throw error;
    throw new Failure("runtime", `The latest version of Pyodide: data.jsdelivr.com did not answer in ${QUIET_SECONDS} seconds`);
  } finally {
    silent.cancel();
  }
  if (!PYODIDE_VERSION_PATTERN.test(version)) {
    throw new Error(`Unexpected Pyodide version: ${version}`);
  }
  return version;
}

// Pyodide asks for the NumPy wheel only once it has started, several seconds after its own files: until then it
// does not know the name. That name is in pyodide-lock.json, which Pyodide fetches anyway, so this reads the lock
// as well and puts the wheel into the HTTP cache while Pyodide is still coming up. Nothing is written down here:
// the version is the one resolved at run time, the file name comes from the lock. Anything unexpected (another
// shape of the lock, a CDN that says no) only means no head start, so every error is dropped.
// T695: loadPyodide() imports pyodide.asm.mjs via dynamic import(), which bypasses self.fetch so watchArrivals()
// could not count its bytes as they streamed on a 0.15 Mbps line (PerformanceObserver only saw it finish). Prefetching
// it through the watched fetch warms the HTTP cache while counting every chunk; any error is dropped so loadPyodide()
// still runs as before.
async function prefetchRuntime(base: string, signal?: AbortSignal) {
  try {
    const res = await fetch(`${base}pyodide.asm.mjs`, signal ? { signal } : undefined);
    await (res.body ? res.body.pipeTo(new WritableStream(), signal ? { signal } : undefined) : res.arrayBuffer());
  } catch {
    // no head start (including abort on cancel)
  }
}

async function prefetchNumpy(base: string, signal?: AbortSignal) {
  try {
    const lock = await (await fetch(`${base}pyodide-lock.json`, signal ? { signal } : undefined)).json();
    const name = lock.packages?.numpy?.file_name;
    if (typeof name !== "string" || !/^[A-Za-z0-9._+-]+\.whl$/.test(name)) {
      return;
    }
    const wheel = await fetch(base + name, signal ? { signal } : undefined);
    // read it to the end so that the browser keeps it, and drop every chunk: this copy is never used
    await (wheel.body ? wheel.body.pipeTo(new WritableStream(), signal ? { signal } : undefined) : wheel.arrayBuffer());
  } catch {
    // no head start (including abort on cancel)
  }
}

// T118: whether Pyodide's loading still moves. Its large files (pyodide.asm.wasm 3.4 MB, the standard library 2.5 MB,
// NumPy's wheel 2.9 MB) come by this worker's fetch, which, while Pyodide loads, hands out responses whose bodies are
// counted as they arrive; a file that is finished (the two imports too) counts as well. A step is given up when
// nothing has arrived for QUIET_SECONDS, not when it takes long: on a line of 128 kbps to 1 Mbps (a phone's plan past
// its limit) the 9 MB took longer than T113's limits of 60 to 90 seconds, and a sound load fell back to no service
// worker, then timed out again. Nothing arriving for this long is a stop, not a slow line (128 kbps is 16 kB a second).
const QUIET_SECONDS = 30;
// (T368.3) what watches a load's arrivals: the count, stop() (the fetch as it was), quiet(seconds) (below)
type Watch = { arrived: number; stop(): void; quiet(seconds: number): { promise: Promise<void>; cancel(): void } };
function watchArrivals() {
  const plain = self.fetch;
  let observer: PerformanceObserver | undefined;
  const watch: Watch = {
    arrived: 0,
    stop() {
      self.fetch = plain;
      observer?.disconnect();
    },
    quiet(seconds) {
      return silence(seconds, () => watch.arrived + modelBytes);
    },
  };
  // T129 (6): a browser that would not make a Response of a stream piped through a TransformStream gets its responses
  // as they came, each counted once as it arrives (the three engines of the CI make them; a throw in the wrapper
  // failed every fetch of the load). Tried once on an empty stream, before a response's body is touched
  const wraps = (() => {
    try {
      new Response(new ReadableStream().pipeThrough(new TransformStream()));
      return true;
    } catch {
      return false;
    }
  })();
  self.fetch = async (...args: Parameters<typeof fetch>) => {
    const res = await fetchPyodideWithBackoff(plain, args[0], args[1], {
      onRetry: () => { watch.arrived += 1; },
    });
    if (PYODIDE_RETRY_STATUSES.has(res.status)) {
      console.warn(`pyodide: CDN returned HTTP ${res.status} after retries`);
    }
    watch.arrived += 1;
    if (!wraps || !res.body || [101, 204, 205, 304].includes(res.status)) {
      return res;
    }
    const counted = res.body.pipeThrough(new TransformStream({
      transform(chunk, out) {
        watch.arrived += chunk.byteLength;
        out.enqueue(chunk);
      },
    }));
    return new Response(counted, { status: res.status, statusText: res.statusText, headers: res.headers });
  };
  try {
    observer = new PerformanceObserver((list) => { watch.arrived += list.getEntries().length; });
    observer.observe({ type: "resource" });
  } catch {
    observer = undefined;  // no PerformanceObserver here: the fetches alone
  }
  return watch;
}

// A step of Pyodide's loading, named: it says its name in the status line (said), and ends in an error of the kind
// "runtime" (the page may try again without the service worker, isolation made this hang on iOS) where nothing has
// arrived for QUIET_SECONDS, rather than never. T640.14: jinja2's load, when a conversion first needs it, is one too.
// T692: a step that imports a module of Pyodide's (imports: "the loader", pyodide.mjs, and "the runtime", whose
// loadPyodide() imports pyodide.asm.mjs) ends in the same kind where it rejects with a TypeError: a dynamic import whose
// file did not come is one ("Failed to fetch dynamically imported module": a slow line whose TLS handshake jsDelivr
// closed while it waited behind the model, tests/browser/slow_in_browser.sh, T298), where a file that came and does not parse
// is a SyntaxError. Told apart by the step and the error's name, never by its words. (Said as "may not have arrived": a
// TypeError of loadPyodide() that is no line's, a browser without a feature it uses, is also taken; the page's one try is
// then the cost, and the sentence does not claim a file.) Not tried again here: the page's one try without the service
// worker is the try (an import that failed stays failed under its URL in the module map, and the import inside
// loadPyodide() is not this worker's to repeat).
function stepOf(version: string, watch: Watch, said = true) {
  const stop = (name: string, why: string, cause?: unknown) => new Failure("runtime", `Pyodide ${version}: "${name}" ${why}`, { cause });
  return async <T>(name: string, promise: Promise<T>, imports = false) => {
    if (said) postMessage({ type: "status", text: `Loading Pyodide ${version}: ${name}...` } satisfies Status);
    const quiet = watch.quiet(QUIET_SECONDS);
    const stalled = quiet.promise.then(() => { throw stop(name, `got nothing from the network for ${QUIET_SECONDS} seconds`); });
    try {
      return await Promise.race([promise, stalled]);
    } catch (error) {
      // T242: loadPyodide() goes on without a standard library whose fetch failed (it writes that to the console), and
      // Python then ends as it starts: the promise rejects with Emscripten's ExitStatus, which is no Error and said
      // "[object Object]" (bench.yml's Windows WebKit, 2026-10-01: its fetches of jsDelivr failed together now and then).
      // Told as a step of Pyodide's that stopped, as one whose file never came is
      if (imports && isError(error) && error.name === "TypeError") {
        throw stop(name, `stopped (${told(error)}): a module of its own may not have arrived`, error);
      }
      if (isError(error)) throw error;
      throw stop(name, `stopped as soon as it started (${told(error)}): one of its files may not have arrived`);
    } finally {
      quiet.cancel();
    }
  };
}

// Loads Pyodide and NumPy of version in named steps. Each step says its name, and ends in an error rather than
// never: loadPyodide() does not fail when a fetch of its files fails, it waits for ever (AGENTS.md), and a phone that
// stopped at "Loading Pyodide" said nothing else. It ends when nothing has arrived for QUIET_SECONDS (T118), however
// long it takes while bytes keep coming. importer(url) imports pyodide.mjs (tests/worker/worker-check.ts gives its own).
// T129 (2), the owner's choice (2026-09-28): loadPackage fetches NumPy's wheel without integrity (checkIntegrity:
// false). A fetch with integrity settles only once its whole body is in, so watchArrivals() counted none of the wheel
// until its end, and where the prefetch had not put it in the HTTP cache (no lock, another shape of it, a CDN that said
// no, a cache that did not keep it) a line below 0.8 Mbps gave NumPy up after QUIET_SECONDS while it was arriving. The
// check of the wheel's hash (SRI) goes; the wheel comes from the same CDN and version as the rest of Pyodide.
export async function pyodideSteps(version: string, importer: (url: string) => Promise<PyodideModule>) {
  const base = `https://cdn.jsdelivr.net/pyodide/v${version}/full/`;
  const watch = watchArrivals();
  const step = stepOf(version, watch);
  const prefetchAbort = new AbortController();
  try {
    // T695: warm pyodide.asm.mjs through the watched fetch so slow lines count its bytes and do not double-fetch
    const runtime = prefetchRuntime(base, prefetchAbort.signal);
    // while Pyodide starts, not after: loadPackage("numpy") below finds the wheel in the HTTP cache
    const numpy = prefetchNumpy(base, prefetchAbort.signal);
    const { loadPyodide } = await step("the loader", importer(`${base}pyodide.mjs`), true);
    const runtimeQuiet = watch.quiet(QUIET_SECONDS);
    await Promise.race([runtime, runtimeQuiet.promise]);
    runtimeQuiet.cancel();
    const loaded = await step("the runtime", loadPyodide(), true);
    // a prefetch that is still running would otherwise be raced by loadPackage, and the wheel fetched twice. One
    // that stopped is not waited for past a quiet spell (T118): loadPackage then fetches the wheel itself
    const quiet = watch.quiet(QUIET_SECONDS);
    await Promise.race([numpy, quiet.promise]);
    quiet.cancel();
    await step("NumPy", loaded.loadPackage("numpy", { checkIntegrity: false }));
    return loaded;
  } finally {
    prefetchAbort.abort();
    watch.stop();
  }
}

// T367.2: the site's Python comes as one archive a module (scripts/python_archive.py builds them of src/python/): engine.zip, which
// every load imports, and converter.zip, which the first conversion asks for. One request each, where every .py was one
// (fifteen and nineteen). An archive is a built file (built.ts): the bundler gives it a name with a hash of its bytes,
// and the worker's own text names that file, so it is the Python of the worker's own build (T367.3). It is fetched as
// every built file is (built.ts's built(): T367.4).

/** Unpacks an archive (its bytes, or a promise of them) where `import` finds what is in it: Pyodide's working folder,
 * where the files were written one by one before. Nothing is placed unless the whole archive came.
 * An archive that came and cannot be read (cut short, or something else served in its place) is said so by its name
 * (T432): what Python says of it names a temporary file. An archive that did not come fails as its fetch did. */
export async function placePython(pyodide: Pyodide, archive: ArrayBuffer | Promise<ArrayBuffer>, name: string) {
  const bytes = await archive;
  try {
    pyodide.unpackArchive(bytes, "zip");
  } catch (error) {
    throw new Error(`Could not read ${name}: the file did not arrive whole. Reload the page to try again.`, { cause: error });
  }
}

// T397: jinja2, with which the converter renders a model's own chat template as transformers does (convert/template.py).
// Pyodide's package of the version that is loaded, by its lock (no version is written here), asked for when a
// conversion is first made: most visitors never convert anything. T640.14 (the owner: as the other packages): it is
// waited for as NumPy is, a step of Pyodide's (stepOf()), and where it
// does not come the conversion fails as a load without NumPy does. (A package that did not come is said by loadPackage
// in the console only, and the converter's import of it then fails, as the engine's of NumPy would.)
// One load at a time for a Pyodide: watchArrivals() wraps self.fetch and puts back the one it found, so two overlapping
// ones (a conversion that was cancelled while jinja2 came, and the next one) would leave the first's wrapper on every
// fetch for good (T369 review). A load that failed is forgotten, and the next conversion tries again.
const templatePackages = new WeakMap<Pyodide, Promise<void>>();
export function templatePackage(pyodide: Pyodide) {
  if (!templatePackages.has(pyodide)) {
    templatePackages.set(pyodide, loadTemplatePackage(pyodide).catch((error) => {
      templatePackages.delete(pyodide);
      throw error;
    }));
  }
  const pkg = templatePackages.get(pyodide); if (!pkg) throw new Error("template packages missing"); return pkg;
}

async function loadTemplatePackage(pyodide: Pyodide) {
  const watch = watchArrivals();
  try {
    // (said = false: the conversion says what it does in the status line)
    await stepOf(pyodide.version, watch, false)("jinja2", pyodide.loadPackage("jinja2", { messageCallback: () => {} }));
  } finally {
    watch.stop();
  }
}
