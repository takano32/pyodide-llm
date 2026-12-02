// T118: the page on a slow line and on one that stops, in Chromium, through a proxy of this script's own that
// passes every connection on at a shared rate (a token bucket: rate bytes a second for all of them together, the
// way one line is shared). For CI (slow.yml): the development machine runs no browser.
//
//   node tests/contracts/slow-check.ts <slow|stall> [site URL] [--rate <bytes per second>] [--model <id>]
//                             [--queue <lane|fair|fifo>] [--buffer <bytes>] [--dist <folder>]
//
//   --dist  a site built on this machine (npm run build: dist), served by tests/lib/serving.ts as plain HTTP through the
//           same paced line, in place of the deployed one: a branch's (T538: tests/browser/slow_in_browser.sh builds two)
//
//   slow   the whole line at --rate (default 50000: 0.4 Mbps). Pyodide's 9 MB take minutes; the load must end
//          ready, without falling back to no service worker (before T118 a step was given up after 60 to 90
//          seconds however much was still arriving, and the page fell back, then failed again). T692: ready after a
//          fallback for an import of Pyodide's that did not come (no stillness said) is ok too, and says so
//   stall  cdn.jsdelivr.net stops sending after 200 kB. The load must end in an error that says so, after one
//          fallback, and not hang
//
// How the one line is shared by the connections (--queue; T129's review, 2026-10-01: the version of Pyodide is asked
// for while the model's parts fill the line, and how long its answer waits depends on this):
//   lane   the oldest connection is served first, a newer one gets what is left (T118's. A newer connection, such as
//          the one of data.jsdelivr.com, waits until every older one has nothing queued: the model of this site comes
//          over the connection the page itself came by, which is the oldest)
//   fair   every connection a share of the second, a packet each in turn
//   fifo   one queue of --buffer bytes (default 262144) in the order the servers sent, as a phone's line with a deep
//          buffer: what a connection that opens meanwhile, a TLS handshake or a small answer, waits behind is the
//          buffer's worth (the buffer over the rate, once for each time it must wait: about three or four times)
// The lines of data.jsdelivr.com (the version of Pyodide: a hundred bytes after the handshake) are told at the end,
// from the start of the page's worker: when it opened, and when its first and its last byte went through.
import http from "node:http";
import net from "node:net";
import * as playwright from "playwright-core";
import { closed, leave } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";

const args = process.argv.slice(2);
const option = (name: string, value?: string | number) => (args.includes(name) ? args[args.indexOf(name) + 1] : value);
const [scenario = "slow", deployed = "https://takano32.github.io/pyodide-llm/"] = args.filter((a: string, i: number) => !a.startsWith("--") && !(args[i - 1] ?? "").startsWith("--"));
// T538: --dist <folder> serves a site built on this machine (a branch's: tests/browser/slow_in_browser.sh) instead of the deployed one
const distArg = option("--dist");
const served = distArg ? await serving(String(distArg)) : undefined;
const site = served?.url ?? deployed;
const rate = Number(option("--rate", 50000)), model = option("--model", "stories260K");
const queueMode = String(option("--queue", "lane")), bufferBytes = Number(option("--buffer", 262144));
if (!["lane", "fair", "fifo"].includes(queueMode)) throw new Error(`--queue is lane, fair or fifo, not ${queueMode}`);
const STALL_AFTER = 200_000;

// ---- the proxy: CONNECT tunnels; what comes back from a server is paced, what goes to it is not
type Lane = { host: string; client: any; upstream: any; queue: Uint8Array[]; size: number; opened: number; first: number | undefined; last: number | undefined; bytes: number; closing?: () => boolean };
const lanes = new Set<Lane>(), everyLane: Lane[] = [], closing = new Set<Lane>();  // closing: lanes whose upstream closed, until they drain
const fifo: { lane: Lane; chunk: Uint8Array }[] = [];  // fifo: { lane, chunk } in the order the servers sent them
let fifoBytes = 0, tick = 0;
const sentByHost = new Map();
let budget = 0;
const deliver = (lane: Lane, chunk: Uint8Array, take: number) => {
  lane.client.write(chunk.subarray(0, take));
  const now = Date.now();
  lane.first ??= now;
  lane.last = now;
  lane.bytes += take;
  sentByHost.set(lane.host, (sentByHost.get(lane.host) ?? 0) + take);
};
const stalled = (lane: Lane) => scenario === "stall" && lane.host === "cdn.jsdelivr.net" && (sentByHost.get(lane.host) ?? 0) >= STALL_AFTER;
const paceTimer: unknown = setInterval(() => {
  for (const lane of closing) if (lane.closing!()) closing.delete(lane);
  budget = Math.min(rate / 10, budget + rate / 20);
  if (queueMode === "fifo") {
    while (fifo.length && budget > 0) {
      const { lane, chunk } = fifo[0];
      const take = Math.min(chunk.length, Math.ceil(budget));
      deliver(lane, chunk, take);
      budget -= take;
      fifoBytes -= take;
      if (take === chunk.length) fifo.shift();
      else fifo[0].chunk = chunk.subarray(take);
    }
    if (fifoBytes < bufferBytes / 2) for (const lane of lanes) lane.upstream.resume();
    return;
  }
  if (queueMode === "fair") {
    const list = [...lanes], start = tick++ % Math.max(list.length, 1);
    for (let moved = true; moved && budget > 0;) {
      moved = false;
      for (let i = 0; i < list.length && budget > 0; i++) {
        const lane = list[(start + i) % list.length];
        if (!lane.queue.length || stalled(lane)) continue;
        const chunk = lane.queue[0], take = Math.min(chunk.length, 1460, Math.ceil(budget));
        deliver(lane, chunk, take);
        budget -= take;
        lane.size -= take;
        moved = true;
        if (take === chunk.length) lane.queue.shift();
        else lane.queue[0] = chunk.subarray(take);
      }
    }
  } else {
    for (const lane of lanes) {
      while (lane.queue.length && budget > 0 && !stalled(lane)) {
        const chunk = lane.queue[0];
        const take = Math.min(chunk.length, Math.ceil(budget));
        deliver(lane, chunk, take);
        budget -= take;
        lane.size -= take;
        if (take === chunk.length) lane.queue.shift();
        else lane.queue[0] = chunk.subarray(take);
      }
    }
  }
  for (const lane of lanes) if (lane.size < 64 * 1024) lane.upstream.resume();
}, 50);
(paceTimer as { unref?: () => void }).unref?.();
const proxy = http.createServer();
// a lane: what comes back on upstream is queued, and passed on to client at the line's pace. An upstream that closes
// (a server's answer of Connection: close) ends the lane once what it queued has gone through (T538: before, the
// client was closed at once, and what was still queued lost: the tunnels' servers seldom closed first)
const laneOf = (host: string, client: any, upstream: any) => {
  const lane: Lane = { host, client, upstream, queue: [], size: 0, opened: Date.now(), first: undefined, last: undefined, bytes: 0 };
  lanes.add(lane);
  everyLane.push(lane);
  upstream.on("data", (chunk: Uint8Array) => {
    if (queueMode === "fifo") {
      fifo.push({ lane, chunk });
      fifoBytes += chunk.length;
      if (fifoBytes > bufferBytes) for (const other of lanes) other.upstream.pause();
      return;
    }
    lane.queue.push(chunk);
    lane.size += chunk.length;
    if (lane.size > 256 * 1024) upstream.pause();
  });
  const end = () => {
    lanes.delete(lane);
    lane.queue.length = 0;
    for (let i = fifo.length - 1; i >= 0; i--) {
      if (fifo[i].lane === lane) fifoBytes -= fifo.splice(i, 1)[0].chunk.length;
    }
    client.destroy();
    upstream.destroy();
  };
  lane.closing = () => (lane.queue.length || fifo.some((item) => item.lane === lane) ? false : (end(), true));
  upstream.on("error", end).on("close", () => {
    if (!lane.closing!()) closing.add(lane);
  });
  client.on("error", end).on("close", end);
};
proxy.on("connect", (req: any, client: any, head: Uint8Array) => {
  const [host, port] = req.url.split(":");
  const upstream = net.connect(Number(port) || 443, host, () => {
    client.write("HTTP/1.1 200 Connection Established\r\n\r\n");
    if (head.length) upstream.write(head);
    client.pipe(upstream);
  });
  laneOf(host, client, upstream);
});
// T538: a site of this machine (--dist) is plain HTTP, which the browser sends to the proxy as requests, not tunnels
// (Playwright's Chromium proxies the loopback too). Each goes to the server on a connection of its own (Connection:
// close), and what it answers comes back paced on a lane, raw, on the browser's socket, which then closes
proxy.on("request", (req: any) => {
  const target = new URL(req.url);
  const client = req.socket;
  const upstream = net.connect(Number(target.port) || 80, target.hostname, () => {
    const headers = Object.entries(req.headers).filter(([name]) => !/^(connection|proxy-connection|keep-alive)$/i.test(name));
    upstream.write(`${req.method} ${target.pathname}${target.search} HTTP/1.1\r\n` +
      headers.map(([name, value]) => `${name}: ${value}\r\n`).join("") + "connection: close\r\n\r\n");
    req.on("data", (chunk: Uint8Array) => upstream.write(chunk));  // (not piped: its end would half-close the line, and the server close it unanswered)
  });
  laneOf(target.hostname, client, upstream);
});
await new Promise<void>((resolve) => proxy.listen(0, "127.0.0.1", () => resolve()));

// ---- the page
const proxyAddr = proxy.address() as { port: number };
const browser = await playwright.chromium.launch({ proxy: { server: `http://127.0.0.1:${proxyAddr.port}` } });
const page = await (await browser.newContext()).newPage();
const console_: string[] = [];
page.on("console", (message: { text: () => string }) => console_.push(message.text()));
const workers: number[] = [];  // when the page's workers (the model's first, then the software threads) began
page.on("worker", () => workers.push(Date.now()));
const began = Date.now();
await page.goto(`${site}?model=${model}`, { timeout: 600000 });
// ready (the run button on) or an error, across the reloads (the service worker's first one, a fallback's)
let outcome: { ready?: boolean; error?: string };
for (;;) {
  try {
    outcome = await page.waitForFunction(() => {
      if (document.querySelector(".error")) return { error: document.querySelector(".error .bubble")?.textContent ?? "" };
      if ((document.getElementById("run") as HTMLButtonElement | null)?.disabled === false) return { ready: true };
      return null;
    }, null, { timeout: 900000, polling: 1000 }).then((handle: { jsonValue: () => Promise<{ ready?: boolean; error?: string }> }) => handle.jsonValue());
    break;
  } catch (error) {
    const msg = String((error as Error)?.message);
    if (!/destroyed|navigat|detached/i.test(msg)) {
      outcome = { error: `the test: ${msg.split("\n")[0]}` };
      break;
    }
  }
}
const state = await page.evaluate(() => ({ fellBack: sessionStorage.getItem("coi-fallback") === "1", isolated: self.crossOriginIsolated,
  status: document.getElementById("status-text")?.textContent ?? "" })).catch(() => ({}));
const seconds = ((Date.now() - began) / 1000).toFixed(0);
const megabytes = [...sentByHost].map(([host, bytes]) => `${host} ${(bytes / 1e6).toFixed(1)} MB`).join(", ");
console.log(`${scenario} at ${(rate * 8 / 1e6).toFixed(2)} Mbps: after ${seconds} s ${outcome.ready ? "ready" : `error "${outcome.error}"`}; ` +
  `fell back to no service worker: ${state.fellBack}; isolated: ${state.isolated}; status: ${state.status}`);
console.log(`through the proxy: ${megabytes}`);
const [workerAt] = workers, since = (ms: number | undefined) => (ms === undefined ? "never" : workerAt ? `${((ms - workerAt) / 1000).toFixed(1)} s` : "?");
console.log(`the line was shared as ${queueMode}${queueMode === "fifo" ? ` (a queue of ${bufferBytes} bytes)` : ""}; model ${model}; ` +
  `the worker began ${workerAt ? ((workerAt - began) / 1000).toFixed(1) : "never"} s after the page was asked for`);
for (const lane of everyLane.filter((one) => one.host === "data.jsdelivr.com")) {
  console.log(`the version's line, from the worker's start: opened ${since(lane.opened)}, first byte ${since(lane.first)}, ` +
    `last byte ${since(lane.last)}, ${lane.bytes} bytes (T129: the worker gives the answer up after 30 s)`);
}
const pyodideLines = console_.filter((line) => /pyodide|quiet|nothing/i.test(line)).slice(-5);
if (pyodideLines.length) console.log(`console: ${pyodideLines.join(" / ")}`);
await closed(() => browser.close());  // (T141, T391.6: never waited on for long)
proxy.close();
await served?.close();
// T692: on a slow line, a fallback is the check's failure where the worker took the line for one that stopped (its 30
// seconds of stillness, what T118 and T298 are about). One after an import whose file did not come (a TLS handshake
// that jsDelivr closed while it waited behind the model: the line broke, it was not slow) is the page doing what it
// should, and ready after it is ok, said as such. Read from the worker's error in the page's console, and by what is
// to be found there (the sentence of worker/pyodide.ts's stepOf(), which tests/worker/worker-check.ts holds), not by what is
// not: a sentence that changed fails this check, where a search for the stillness's words passed every fallback
const imported = console_.some((line: string) => /"the (?:loader|runtime)" stopped \(TypeError.*a module of its own may not have arrived/.test(line));
const ok = scenario === "slow" ? Boolean(outcome.ready) && (!state.fellBack || imported) : Boolean(outcome.error) && state.fellBack && !/the test:/.test(outcome.error ?? "");
console.log(ok ? (scenario === "slow" && state.fellBack ? "ok (ready after a fallback for an import that did not come)" : "ok") : "FAILED");
await leave(ok ? 0 : 1);
