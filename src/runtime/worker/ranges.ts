// worker/ranges.ts (T350): a file of huggingface.co (or of any server that answers range requests) in parts, fed in
// order, with what is tried again and what stops the other connections (T107, T112, T119, T129).
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import { Failure, failureOf, kindOf } from "../failure.ts";
import { weightsRoom } from "./alone.ts";
import { breathe } from "./clock.ts";
import { hfConnections, hfPartBytes } from "./runtime.ts";

// T129 (3): an AbortController of one download or fetch in order, which also stops where signal (the load's) does.
// A part that failed for good ends the download: the other connections stop with it rather than fetching the rest of
// the model until the next load cancels this one (the review of T97). done() lets go of the load's signal.
export function innerAbort(signal: AbortSignal) {
  const controller = new AbortController();
  const outer = () => controller.abort(signal.reason);
  if (signal.aborted) outer();
  else signal.addEventListener("abort", outer, { once: true });
  return Object.assign(controller, {
    done() {
      signal.removeEventListener("abort", outer);
    },
  });
}
// T129 (4, 5): the statuses another try may cure: the server's own failures (5xx) and 408 (it gave up waiting). The
// rest of 4xx is answered the same the next time; 429 is huggingface.co's limit on the requests of an address, which
// a try within the second only adds to (refused() says to wait).
export const worthRetrying = (status: number): boolean =>
  Number.isInteger(status) && ((status >= 500 && status < 600) || status === 408);

// Every await in here may end with the AbortError of signal: a newer load has taken over, and this one must
// leave nothing behind, least of all a Python buffer as large as its model.
// A Hugging Face model of huggingface.co ({repo, revision, weights, config, tokenizer} are names; one of the visitor's
// disk is read as the disk gives it, conduct.ts): model.safetensors arrives in the order of the file, a few
// megabytes at a time, and the Python code that builds the models of this site converts every tensor as it comes and
// writes it to its place in a buffer of the final size. Reading in the order of the output instead would mean
// hundreds of range requests, and each one takes a second.
// 16 MiB over 6 connections (T107, measured in CI against huggingface.co): parts of 8 MiB took 1.36 times as long
// for Qwen2.5 0.5B, of 4 MiB 2.8 times; more connections gained 6% at most. But the first bytes then come late on a
// slow line, and a phone has less room for what waits in the queue (two parts per connection: 192 MB at 16 MiB),
// so the first part is 8 MiB wherever the size is not fixed by the URL, and the rest follow what it measured
// (the owner's ask, 2026-09-25): 16 MiB where that part came in at 4 MB/s or more and the device says nothing of a
// small memory, 8 MiB otherwise.
const HF_PART_BYTES = 16 * 1024 * 1024;
const HF_SMALL_PART_BYTES = 8 * 1024 * 1024;
const HF_FAST_BYTES_PER_SECOND = 4e6;

// The size of a file, for the few places that need it (the whole of a model: how many parts to ask for). A range
// response says it in Content-Range, but that header is not one CORS shows by default: huggingface.co exposes it by
// name, its CDN by "*", and a browser that does not honour "*" (WebKit; T112) sees none and the fetch never began
// ("The file ended before all of its tensors were read"). Content-Length of a HEAD is always shown.
export async function fileSize(url: string, signal: AbortSignal): Promise<number> {
  if (!url || !url.trim()) throw new Error("fileSize: url must be non-empty");
  const res = await fetch(url, { method: "HEAD", signal });
  const length = Number(res.headers.get("Content-Length"));
  if (!res.ok) {
    if (res.status === 416 || res.status === 405 || res.status === 501) {
      throw refused(url, res);
    }
    throw new Error(`Could not learn the size of ${url}: ${res.status}`);
  }
  if (!Number.isSafeInteger(length) || length <= 0) {
    throw new Failure(
      "refused",
      `Could not learn the size of ${url}: the server did not expose Content-Length via CORS (Access-Control-Expose-Headers). Download the model files and load them from a local folder, or use a CORS-enabled Hugging Face mirror.`,
      { status: res.status, again: false },
    );
  }
  return length;
}
// the size a range response reported, or the file's size asked for separately when it did not
export const sized = async (url: string, result: { bytes: Uint8Array; total: number }, signal: AbortSignal) =>
  Number.isSafeInteger(result.total) && result.total > 0 ? result : { ...result, total: await fileSize(url, signal) };

// Bytes from..to of a response's body, taken as they stream past and no further: the rest is cancelled.
// arriving(count) is told of every stretch kept. Fewer bytes than asked for when the body ends first.
async function bodyBetween(
  res: Response,
  from: number,
  to: number,
  arriving?: (count: number) => void,
): Promise<Uint8Array<ArrayBuffer>> {
  if (!Number.isSafeInteger(from) || !Number.isSafeInteger(to) || from < 0 || to < from) {
    throw new Error(`bodyBetween: invalid byte window [${from}, ${to})`);
  }
  if (!res.body) throw new Error("response has no body");
  const bytes = new Uint8Array(to - from);
  let at = 0;
  let kept = 0; // at: where in the body the next chunk begins
  const reader = res.body.getReader();
  try {
    while (at < to) {
      const { done, value } = await reader.read();
      if (done || !value) break;
      const start = Math.max(from - at, 0);
      const stop = Math.min(to - at, value.length);
      if (stop > start) {
        bytes.set(value.subarray(start, stop), at + start - from);
        kept += stop - start;
        arriving?.(stop - start);
      }
      at += value.length;
    }
  } finally {
    Promise.resolve(reader.cancel?.()).catch(() => {});
  }
  return bytes.subarray(0, kept);
}

// arriving(count): told of every stretch of the body as it comes, for a progress line before a whole part is in
// A fetch that huggingface.co refused, in the visitor's words (T119). The status alone does not tell: a gated
// repository and one that is not there (or private) both answer 401; X-Error-Code (which CORS shows) says which.
// Such an answer is the same the next time: it is not asked again (the failure says so: again).
export function refused(url: string, res: Response): Failure {
  const [, repository, revision, file] = /^https:\/\/huggingface\.co\/(.+?)\/resolve\/([^/]+)\/(.+)$/.exec(url) ?? [];
  const code = res.headers.get("X-Error-Code");
  const rangeHint =
    res.status === 416 || res.status === 405 || res.status === 501
      ? `The server for ${url} rejected HTTP Range requests (HTTP ${res.status}). Download the model files locally and open the folder directly, or switch to a Range/CORS-capable Hugging Face mirror.`
      : null;
  return new Failure(
    "refused",
    rangeHint ??
      (!repository
        ? `Could not fetch ${url}: ${res.status}`
        : code === "GatedRepo"
          ? `${repository} is gated on huggingface.co: its owner lets it be fetched only after a login and an accepted license, which this page cannot do. A copy of it that someone else published openly may work.`
          : code === "RevisionNotFound"
            ? `${repository} has no revision ${revision} on huggingface.co.`
            : code === "EntryNotFound"
              ? `${repository} has no ${file} at ${revision} on huggingface.co` +
                // a commit that does not exist is answered so too (only a branch or tag that does not is RevisionNotFound)
                (/^[0-9a-f]{40}$/.test(revision) ? `, or has no commit ${revision}.` : ".")
              : res.status === 401 || res.status === 404
                ? `huggingface.co has no public repository ${repository}: check its name.`
                : // T129 (5): its limit on the requests of one address, which another try at once only adds to
                  res.status === 429
                  ? `huggingface.co asks this address to make fewer requests for a while. Wait a few minutes, then choose ${repository} again.`
                  : `huggingface.co answered ${res.status} for ${file} of ${repository}.`),
    // (T129 (5): the rest of 4xx is answered the same the next time; 408 and 5xx not)
    { status: res.status, again: res.status < 400 || worthRetrying(res.status) },
  );
}

export async function fetchRange(
  url: string,
  begin: number,
  end: number,
  signal: AbortSignal,
  arriving?: (count: number) => void,
): Promise<{ bytes: Uint8Array<ArrayBuffer>; total: number }> {
  if (!url || !url.trim()) throw new Error("fetchRange: url must be non-empty");
  if (!Number.isSafeInteger(begin) || !Number.isSafeInteger(end) || begin < 0 || end <= begin) {
    throw new Error(`fetchRange: invalid byte range [${begin}, ${end})`);
  }
  signal.throwIfAborted();
  for (let attempt = 0; ; attempt++) {
    // the bytes of a body that broke come again with the next try: they are taken back (the review of T119)
    let counted = 0;
    const counting =
      arriving &&
      ((count: number) => {
        counted += count;
        arriving(count);
      });
    try {
      const res = await fetch(url, { headers: { Range: `bytes=${begin}-${end - 1}` }, signal });
      if (res.status !== 206 && res.status !== 200) {
        throw refused(url, res);
      }
      // 200: the server ignored the range and sends the whole file (T112: a browser whose stack does this is one to
      // know about). What was asked for is cut out as it streams past, and the rest is never fetched: taking the
      // whole file for every part fetched SmolLM2's 145 MB ten times over, and held it whole for each (the review)
      const whole = res.status === 200;
      if (whole) {
        console.warn(`${url} answered a range request with the whole file`);
      }
      const bytes = await bodyBetween(res, whole ? begin : 0, whole ? end : end - begin, counting);
      const total = Number(
        whole ? res.headers.get("Content-Length") : (res.headers.get("Content-Range") ?? "").split("/")[1],
      );
      return { bytes, total };
    } catch (error) {
      if (counted && arriving) arriving(-counted);
      // (a refusal that says another try is answered the same: refused())
      if (signal.aborted || attempt === 2 || failureOf(error).again === false) {
        throw error;
      }
    }
  }
}

// feed(bytes) gets the file from position start to its end, in order, although the parts arrive as they like.
// The parts are cut as they are asked for: the first small, the rest by what the first one measured (see above).
// arriving(bytes): how much of the file is in so far, told as it comes (the page shows it until the conversion of
// the first part gives it percentages: on a slow line the first part alone takes a while, and a line that says
// nothing looks stuck).
export async function inOrder(
  url: string,
  start: number,
  size: number,
  feed: (bytes: Uint8Array<ArrayBuffer>) => void,
  outer: AbortSignal,
  arriving: (received: number) => void = () => {},
): Promise<void> {
  if (!url || !url.trim()) throw new Error("inOrder: url must be non-empty");
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(size) || start < 0 || size < start) {
    throw new Error(`inOrder: invalid byte bounds [${start}, ${size})`);
  }
  outer.throwIfAborted();
  if (start === size) return;
  const small = typeof navigator !== "undefined" && navigator.deviceMemory !== undefined && navigator.deviceMemory <= 4;
  const concurrency = Math.max(1, hfConnections);
  let partBytes = hfPartBytes || HF_SMALL_PART_BYTES;
  const ranges: [number, number][] = []; // [begin, end] of every part asked for so far, in the order of the file
  const arrived = new Map<number, Uint8Array<ArrayBuffer>>();
  let scheduled = start;
  let fed = 0;
  const waiting: (() => void)[] = [];
  let received = start;
  // T129 (3): a part that failed for good (or a feed the converter refused) stops the other connections rather than
  // fetching the rest of the file until the next load cancels this one. (One that waits for room is woken on abort
  // or completion so no connection stays suspended.)
  const inner = innerAbort(outer);
  const signal = inner.signal;
  const wakeAll = () => {
    for (const resolve of waiting.splice(0)) resolve();
  };
  const connection = async () => {
    for (;;) {
      // no more than two parts per connection wait in memory for an earlier one
      while (!signal.aborted && ranges.length - fed >= 2 * concurrency) {
        await new Promise<void>((resolve) => waiting.push(resolve));
      }
      if (signal.aborted || scheduled >= size) {
        return;
      }
      const part = ranges.length;
      const begin = scheduled;
      const end = Math.min(begin + partBytes, size);
      ranges.push([begin, end]);
      scheduled = end;
      const began = performance.now();
      const { bytes } = await fetchRange(url, begin, end, signal, (count) => {
        received += count;
        arriving(received);
      });
      // every part lies inside the file: a short one would feed the converter a file with a hole in it, which it
      // would convert without a word (the review of T112; the header's fetches may ask past the end, these not)
      if (bytes.length !== end - begin) {
        throw new Error(`${url} gave ${bytes.length} of the ${end - begin} bytes asked for at ${begin}`);
      }
      arrived.set(part, bytes);
      if (part === 0 && !hfPartBytes) {
        const elapsed = Math.max(performance.now() - began, 0);
        const rate = elapsed > 0 ? (end - begin) / (elapsed / 1000) : Number.POSITIVE_INFINITY;
        partBytes = rate >= HF_FAST_BYTES_PER_SECOND && !small ? HF_PART_BYTES : HF_SMALL_PART_BYTES;
      }
      while (arrived.has(fed)) {
        signal.throwIfAborted();
        try {
          const chunk = arrived.get(fed);
          if (chunk) feed(chunk);
        } catch (error) {
          // T404: the others stop now, before one of them hands the converter the part it refused once more. The
          // reason is the feed's own error, which they throw as it is; the catch below aborts again, to no effect
          inner.abort(error);
          throw error;
        }
        arrived.delete(fed++);
        // the conversion of a part takes a moment: let messages in (T156: and the GPU's worker catch up)
        await breathe();
        await weightsRoom();
      }
      wakeAll();
    }
  };
  try {
    await Promise.all(Array.from({ length: concurrency }, connection));
  } catch (error) {
    inner.abort(error);
    wakeAll();
    throw error;
  } finally {
    wakeAll();
    arrived.clear();
    inner.done();
  }
}

/** T1136: Classify HTTP Range / CORS fetch failures into actionable diagnostics and fallback guidance. */
export type RangeErrorDiagnosis = {
  kind: "cors" | "range_unsupported" | "network" | "refused";
  message: string;
  suggestion: string;
};

const CORS_ERROR_RE = /failed to fetch|networkerror|load failed|cors|access-control-allow-origin/i;

export function diagnoseRangeError(url: string, error: unknown): RangeErrorDiagnosis {
  const f = failureOf(error);
  const status = typeof f.status === "number" ? f.status : undefined;
  const rawMsg = error instanceof Error ? error.message : String(error ?? "");

  if (status === 416 || status === 405 || status === 501) {
    return {
      kind: "range_unsupported",
      message: `HTTP Range request rejected (HTTP ${status}) for ${url}.`,
      suggestion:
        "Download the model files and load them via local folder drag-and-drop, or use a Hugging Face mirror that supports HTTP 206 Partial Content.",
    };
  }
  if (/Content-Length|Content-Range|Access-Control-Expose-Headers/i.test(rawMsg)) {
    return {
      kind: "cors",
      message: `CORS headers missing Content-Length / Content-Range for ${url}.`,
      suggestion:
        "Ensure the server sends Access-Control-Expose-Headers: Content-Length, Content-Range, or load the model from a local folder.",
    };
  }
  if (
    (error instanceof Error && error.name === "TypeError" && CORS_ERROR_RE.test(rawMsg)) ||
    /cors|access-control/i.test(rawMsg)
  ) {
    return {
      kind: "cors",
      message: `Cross-origin (CORS) or network error fetching ${url}: ${rawMsg || "TypeError"}.`,
      suggestion:
        "The server may block browser CORS or Range preflight requests. Load the model files from a local folder or switch to a CORS-enabled Hugging Face mirror.",
    };
  }
  if (kindOf(error) === "refused") {
    return {
      kind: "refused",
      message: rawMsg || `Request refused for ${url}.`,
      suggestion: "Verify the repository name, public access permissions, or load a local copy of the weights.",
    };
  }
  return {
    kind: "network",
    message: rawMsg || `Network error fetching ${url}.`,
    suggestion: "Check your network connection and retry, or load the model from a local folder.",
  };
}
