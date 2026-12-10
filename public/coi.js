// @ts-check
// coi.js (T93, stage 3): the service worker that makes this site cross-origin isolated, so that the page gets a
// SharedArrayBuffer and forward.js its software threads. GitHub Pages cannot send response headers, so this adds
// the two that isolation needs to every response it passes on: Cross-Origin-Opener-Policy: same-origin and
// Cross-Origin-Embedder-Policy: require-corp (credentialless is not known to WebKit; tests/coi-check.mjs). The
// cross-origin files this site reads (Pyodide on jsDelivr, models on huggingface.co) pass through here as well,
// so that what the page gets is a response of its own. It adds nothing else and, unless offline mode is on (below),
// keeps nothing: without it the page runs on one thread.
// ?coi=off on the page unregisters it.
//
// T111: offline. Unless registered with offline=0 (the page's ?offline=off, remembered), it also keeps a copy of what it
// passed on: this site's files and Pyodide's (jsDelivr), not the models' parts (the worker keeps those itself).
// the latest Pyodide is still resolved each visit (policy 2), and the page itself is asked for each time; only when
// that fails does the copy answer. A file whose address says its version (Pyodide's under /pyodide/v…/, this site's
// under /_astro/) cannot change, so its copy answers without asking the network at all: on a
// mobile line a visit then costs the version check and the page, nothing more (the owner's wish; Safari does not
// say what line it is on, so this does not ask). One copy per file: a new build or a new Pyodide replaces the old
// one. Registered with offline=0, it throws the copies away.
// T367.6: and when a new build's Service Worker takes over, the copies of this site's files with another build's ?v=
// go (forgotten(), below): nobody asks for them again.
// T914: app-shell precaching via message ("precache-shell") and automatic purge of superseded versioned offline caches.
const OFFLINE = new URL(self.location.href).searchParams.get("offline") !== "0";
const KEPT = "offline-v1";
const OLD_CACHE_PREFIXES = ["offline-v", "pyodide-llm-shell-"];

/** Whether offline mode keeps a copy of this file. */
/** @param {Request} request */
function kept(request) {
  const url = new URL(request.url);
  if (request.method !== "GET" || request.headers.has("range")) return false;
  // the model's 8 MiB parts (.000, .001, …) the worker keeps itself; its tokenizer is kept here
  if (url.origin === self.location.origin) return !/\/models\/.*\.\d{3}$/.test(url.pathname);
  return url.hostname === "cdn.jsdelivr.net" || url.hostname === "data.jsdelivr.com";
}
/** Whether the address names one version of the file, which then never changes. */
/** @param {Request} request */
function lasting(request) {
  const url = new URL(request.url);
  // (T449: no ?v= any more: no file of this site has one since T367.3, and a page asked for with one was answered
  // from its copy, unasked, until the next activation)
  if (url.origin === self.location.origin) return url.pathname.includes("/_astro/");
  return url.hostname === "cdn.jsdelivr.net" && /\/pyodide\/v[^/]+\//.test(url.pathname);
}
/** Files that are versions of one another: the same path of this site whatever ?v=, the same file of any Pyodide.
 * T117: and the names that carry a version or a hash of their own, so that the old one goes when the new one is
 * kept: a wheel (numpy-2.2.5-cp313-….whl) of any version, a file of /_astro/ (index.3Fq9xZ1a.js) of any hash. */
/** @param {string} address */
function family(address) {
  const url = new URL(address);
  if (url.origin === self.location.origin) return url.origin + url.pathname.replace(/\/_astro\/(.+?)\.[\w-]{6,}\.(\w+)$/, "/_astro/$1.*.$2");
  return url.href.replace(/\/pyodide\/v[^/]+\//, "/pyodide/*/").replace(/\/([A-Za-z0-9_.]+?)-\d[^/]*\.whl$/, "/$1-*.whl");
}
/** @param {Request} request @param {Response} response */
async function keep(request, response) {
  const cache = await caches.open(KEPT);
  await cache.put(request.url, response);
  for (const old of await cache.keys()) {
    if (old.url !== request.url && family(old.url) === family(request.url)) await cache.delete(old);
  }
}
/** @param {Request} request */
async function copyOf(request) {
  const cache = await caches.open(KEPT);
  // T117: the page itself is asked for with whatever query the visitor wrote (?model=…): any of it will do. Nothing
  // else: a file of another build (worker.js?v=<another>) would mix two deployments in one page
  return (await cache.match(request.url)) ?? (request.mode === "navigate" ? await cache.match(request.url, { ignoreSearch: true }) : undefined);
}
// T117: the Cache API may fail to open (storage turned off, a private window, a full disk): then there is no copy,
// and the network answers as it did before T111. (A failure here made worker.js a network error with the network up.)
/** @template T @param {Promise<T>} promise @returns {Promise<T | undefined>} */
const quietly = (promise) => promise.catch(() => undefined);
// T367.6: the build this Service Worker was registered for (coi.js?v=<build>: src/page/isolation.ts)
const BUILD = new URL(self.location.href).searchParams.get("v");
/** Whether a copy is one that no page of this build asks for: a file of this site with another build's ?v=. Until
 * T367.3 the runtime's files were asked for as <file>?v=<build>; a bundler names them by a hash under /_astro/ now.
 * keep() drops the old copy of a file only when it keeps a new one, so the copies of files that are asked for no
 * more stayed for ever. (A file served as it is with this build's ?v= is not one of them: a page of this build may
 * have fetched it under the Service Worker before this one.) */
/** @param {string} address */
function forgotten(address) {
  const url = new URL(address), v = url.searchParams.get("v");
  return url.origin === self.location.origin && v !== null && v !== BUILD;
}
/** Drops the forgotten copies. Each one apart: one that cannot be deleted leaves the others to go. */
async function forget() {
  const cache = await caches.open(KEPT);
  for (const old of await cache.keys()) {
    if (forgotten(old.url)) await quietly((async () => cache.delete(old))());
  }
}
/** T914.1.4: Purge any superseded versioned offline/app-shell caches while leaving KEPT and converted model caches intact. */
async function purgeOldCaches() {
  if (typeof caches.keys !== "function") return;
  for (const name of await caches.keys()) {
    if (name !== KEPT && OLD_CACHE_PREFIXES.some((prefix) => name.startsWith(prefix))) {
      await quietly((async () => caches.delete(name))());
    }
  }
}
/** T914.1.2/T914.1.3: Proactively cache app-shell and Pyodide runtime URLs requested by the page. */
/** @param {readonly string[]} urls */
async function precacheShell(urls) {
  if (!OFFLINE || !Array.isArray(urls) || urls.length === 0) return;
  const cache = await caches.open(KEPT);
  for (const raw of urls) {
    if (typeof raw !== "string" || !raw) continue;
    const resolved = new URL(raw, self.location.href).href;
    const req = /** @type {Request} */ ({ url: resolved, method: "GET", headers: new Headers(), mode: "cors", cache: "default" });
    if (!kept(req)) continue;
    const existing = await cache.match(resolved);
    if (existing) continue;
    const res = await quietly(fetch(resolved));
    if (res && res.status === 200) await quietly(keep(req, res.clone()));
  }
}
/** @param {Response} response */
function isolated(response) {
  if (response.status === 0) return response;  // opaque: nothing to add, and nothing may be read
  const headers = new Headers(response.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil((async () => {
  // (T449: quietly: a delete that fails must not keep the claim from being made)
  if (!OFFLINE) await quietly(caches.delete(KEPT));
  await self.clients.claim();
  // T367.6: after the claim, which does not wait for it; and whatever fails in it, the activation ends
  if (OFFLINE) {
    await quietly(forget());
    await quietly(purgeOldCaches());
  }
})()));
self.addEventListener("message", (event) => {
  const data = event.data;
  if (OFFLINE && data && typeof data === "object" && data.type === "precache-shell" && Array.isArray(data.urls)) {
    const task = quietly(precacheShell(data.urls));
    if (typeof event.waitUntil === "function") event.waitUntil(task);
  }
});
self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.cache === "only-if-cached" && request.mode !== "same-origin") return;
  // Cross-origin fetches (Pyodide on jsDelivr, a model on huggingface.co) go through here too, on purpose: the
  // response made here is the page's own, and the isolation checks let it through. Leaving them to the browser
  // (T97, for a day on 2026-09-25) stopped Pyodide's NumPy on iOS Safari and the model's fetch on the owner's
  // phone and PC, from Japan, while CI's browsers in the US went on: the checks fell on the CDN's real headers.
  event.respondWith((async () => {
    if (OFFLINE && kept(request) && lasting(request)) {
      const copy = await quietly((async () => (await caches.open(KEPT)).match(request.url))());
      if (copy) return isolated(copy);
    }
    let response;
    try {
      response = await fetch(request);
    } catch (error) {
      const copy = OFFLINE && kept(request) ? await quietly(copyOf(request)) : undefined;
      if (copy) return isolated(copy);
      throw error;
    }
    if (OFFLINE && response.status === 200 && kept(request)) event.waitUntil(quietly(keep(request, response.clone())));
    return isolated(response);
  })());
});
