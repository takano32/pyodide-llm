import { errorMessage } from "../failure.ts";
// worker/sources.ts (T350): where the bytes of a llama2.c checkpoint come from: the parts of this site's models
// (download(), with the Cache API), a file of the visitor's disk (readFile()) and a URL (readUrl()). Each gives a source
// whose into(write) writes every byte where it belongs. T641.4: what a load does with each kind is the table SOURCES.
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import { root } from "./request.ts";
import { Failure, failureOf, told } from "../failure.ts";
import { since } from "./clock.ts";
import { weightsRoom } from "./alone.ts";
import { modelPartArrived } from "./pyodide.ts";
import { innerAbort, worthRetrying, inOrder, fetchRange, sized } from "./ranges.ts";
import type { Write } from "./weights.ts";
import type { OfThisSite, OfTwoFiles, OfTwoUrls, Progress } from "../contracts/messages.ts";
import type { Options } from "../contracts/python.ts";

// T368.3: a source of a checkpoint: into(write) writes every byte where it belongs (write: the place of the weights,
// weights.ts); seconds: how long its bytes took, once they are in. A download of this site's has besides: overlapped
// (it runs while Pyodide loads), header (the checkpoint's first bytes, as soon as they come) and stop(why) (it
// fetches no more)
export type Source = { into(write: Write): Promise<void>; seconds?: number; overlapped?: boolean; header?: Promise<Uint8Array>; stop?(why?: unknown): void };

// Checkpoints are deployed in parts of 8 MiB (see the Makefile). Several parts download at once, which is
// about twice as fast as one stream, and the download runs while Pyodide is still loading: until the Python
// buffer exists the chunks wait in a queue, after that every chunk is written straight into it.
const PART_BYTES = 8 * 1024 * 1024;
const CONNECTIONS = 8;

// GitHub Pages lets the browser keep a file for ten minutes only, so the parts also go into the Cache API: the
// next visit starts without downloading the model again. The size is part of the key, so a rebuilt model of
// another size is fetched anew. Without the Cache API (some private modes) this is a plain fetch.
// v2: llm-jp-3-150m got its whole context of 4096 tokens, which changed its header and not its size
const MODEL_CACHE = "models-v2";
// what a download reads of a model of this site: the name of its file under models/ (its parts are <name>.000, ...) and
// its bytes (T648.4: a translation model's file is one too)
type Parts = Pick<OfThisSite, "checkpoint" | "bytes">;

// A part's bytes: PART_BYTES, the last one less
const partBytes = (model: Parts, part: number) => Math.min(PART_BYTES, model.bytes - part * PART_BYTES);
const partKey = (url: string, model: Parts) => `${url}?bytes=${model.bytes}`;

async function fetchPart(url: string, model: Parts, part: number, signal: AbortSignal) {
  const cache = await globalThis.caches?.open(MODEL_CACHE).catch(() => undefined);
  const key = partKey(url, model);
  // a Cache API that fails here (T117 met it in the service worker) leaves the network to answer
  const cached = await cache?.match(key).catch(() => undefined);
  if (cached) {
    return cached;
  }
  const res = await fetch(url, { signal });
  if (res.ok && cache) {
    // stored while the other copy streams into Python; a full disk must not stop the download. A part that is
    // cancelled half way is not stored at all, the finished ones stay for the next time. Nor is one whose body
    // ends short without an error (the review of T97): it would come back from here on every visit
    const expected = partBytes(model, part);
    let count = 0;
    const whole = new TransformStream({
      transform(chunk, out) {
        count += chunk.byteLength;
        out.enqueue(chunk);
      },
      flush() {
        if (count !== expected) throw new Error(`part ${part}: ${count} of ${expected} bytes`);
      },
    });
    const cloneBody = res.clone().body;
    if (cloneBody) cache.put(key, new Response(cloneBody.pipeThrough(whole))).catch((error) => {
        console.warn(`cache.put failed (${errorMessage(error)})`);
      });
  }
  return res;
}
// a part that broke is not read from the cache again: the next try asks the network
async function forgetPart(url: string, model: Parts) {
  const cache = await globalThis.caches?.open(MODEL_CACHE).catch(() => undefined);
  await cache?.delete(partKey(url, model)).catch(() => {});
}

// parts of this checkpoint that were cached for another size are of no use any more
export async function dropStaleParts(model: Parts) {
  const cache = await globalThis.caches?.open(MODEL_CACHE).catch(() => undefined);
  for (const request of (await cache?.keys().catch(() => undefined)) ?? []) {
    const url = new URL(request.url);
    if (url.pathname.includes(`/models/${model.checkpoint}.`) && url.searchParams.get("bytes") !== String(model.bytes)) {
      cache?.delete(request).catch((error) => {
        console.warn(`cache.delete failed (${errorMessage(error)})`);
      });
    }
  }
}

// shown: the page hears the download's progress (T650: a translation's shortlist comes beside its model, unsaid)
export function download(model: Parts, signal: AbortSignal, load: number, shown = true) {
  const parts = Math.ceil(model.bytes / PART_BYTES);
  const queue: [number, Uint8Array<ArrayBuffer>][] = [];
  const started = performance.now();
  const inner = innerAbort(signal);
  let sink: Write | undefined, next = 0, received = 0, reported = -1;
  // T115: the checkpoint's first bytes (its header), as soon as the first part brings them
  let head = new Uint8Array(0), tell: (head: Uint8Array) => void;
  const header = new Promise<Uint8Array>((resolve) => { tell = resolve; });
  // T97: Firefox on Windows breaks the body of a part now and then ("Error in input stream", 1 load in 12 on the CI
  // runners, with the service worker and without it alike): the part is fetched again, twice at most. Its chunks go
  // to the same offsets, so what arrived before the break is written over with the same bytes. T129 (4): so is a
  // part the server failed (5xx, 408), as a fetch from huggingface.co is.
  const partUrl = (part: number) => new URL(`models/${model.checkpoint}.${String(part).padStart(3, "0")}`, root).href;
  const fetchOnce = async (part: number) => {
    const res = await fetchPart(partUrl(part), model, part, inner.signal);
    if (!res.ok) {
      throw new Failure("refused", `Could not fetch part ${part} of ${model.checkpoint}: ${res.status}`, { status: res.status, again: worthRetrying(res.status) });
    }
    const body = res.body;
    if (!body) throw new Error(`empty response body for part ${part}`);
    const reader = body.getReader();
    let got = 0;
    try {
      for (let offset = part * PART_BYTES; ;) {
        const { done, value } = await reader.read();
        if (done) {
          // a body that ends short without an error is a break too (the review of T97)
          if (got !== partBytes(model, part)) throw new Error(`part ${part} of ${model.checkpoint} ended after ${got} of ${partBytes(model, part)} bytes`);
          return;
        }
        // a chunk that was already on its way when the load was cancelled: its buffer is gone
        inner.signal.throwIfAborted();
        // T298: a sign that the line is alive, for the watch of Pyodide's loading that runs meanwhile
        modelPartArrived(value.length);
        if (sink) {
          // T129 (3): a write the memory refused (gone, or too small) is not cured by fetching the part again, nor is a
          // GPU's worker that takes no more of the weights (T156: a model on the GPU alone, its worker no more than
          // FLOW_BYTES behind; it gives up after FLOW_STALL_MS, and three more tries would wait that long each): the
          // download ends here, as it is (T380.1: nothing is written on what was caught to say so)
          try {
            sink(offset, value);
            await weightsRoom();
          } catch (error) {
            inner.abort(error);
            throw error;
          }
        } else {
          queue.push([offset, value]);
        }
        // the header's bytes that this chunk brings (a part fetched again brings some a second time)
        if (head.length < HEADER_BYTES && offset <= head.length && offset + value.length > head.length) {
          head = new Uint8Array([...head, ...value.subarray(head.length - offset, HEADER_BYTES - offset)]);
          if (head.length === HEADER_BYTES) tell(head);
        }
        offset += value.length;
        got += value.length;
        received += value.length;
        // one message per percent is plenty; none that goes back (T129 (4): a part fetched again takes back what its
        // broken body had brought, and the page showed the bar going back for a moment)
        const percent = Math.floor((received / model.bytes) * 100);
        if (shown && percent > reported) {
          reported = percent;
          postMessage({ type: "progress", load, received, total: model.bytes } satisfies Progress);
        }
      }
    } catch (error) {
      received -= got;  // counted again when the part comes again
      Promise.resolve(reader.cancel?.()).catch(() => {});
      throw error;
    }
  };
  const connection = async () => {
    while (next < parts) {
      const part = next++;
      for (let attempt = 0; ; attempt++) {
        try {
          await fetchOnce(part);
          break;
        } catch (error) {
          if (inner.signal.aborted || failureOf(error).again === false) {
            throw error;
          }
          const detail = error instanceof Error ? error.message : told(error);
          if (attempt === 2) {
            // T129 (4): which part, where the browser's words do not say ("TypeError: Error in input stream")
            throw new Error(`Part ${part} of ${model.checkpoint} failed three times: ${detail}`, { cause: error });
          }
          console.warn(`part ${part} of ${model.checkpoint} broke off (${detail}): fetched again`);
          await forgetPart(partUrl(part), model);  // it may have come from the cache: the next try is the network's
        }
      }
    }
  };
  // The download runs while Pyodide loads, so it usually ends long before into() can write anything into Python.
  // Its own seconds are the time until the last byte arrived, not the time until the waiting was over as well.
  const finished = Promise.all(Array.from({ length: Math.min(CONNECTIONS, parts) }, connection))
    .then(() => { source.seconds = since(started); }, (error) => {
      inner.abort(error);  // T129 (3): the other connections stop with the part that failed for good
      throw error;
    })
    .finally(() => inner.done());
  // a load that is cancelled while Pyodide still loads never gets to into(): that is no unhandled rejection
  finished.catch(() => {});
  // a download that fails before the header came fails the wait for it
  const source: Required<Source> = {
    overlapped: true,
    seconds: 0,
    header: Promise.race([header, finished.then(() => head)]),
    // write(offset, chunk) receives everything queued so far, and every later chunk
    // T129 (3): the load stops the download where it failed without it (the memory refused the queued chunks, or the
    // checkpoint before into(): weightsBuffer() said no)
    stop: (why) => inner.abort(why),
    into: async (write) => {
      sink = write;
      try {
        queue.splice(0).forEach(([offset, chunk]) => write(offset, chunk));
      } catch (error) {
        source.stop(error);
        throw error;
      }
      await finished;
      if (received !== model.bytes) {
        throw new Error(`${model.checkpoint}: got ${received} bytes instead of ${model.bytes}`);
      }
    },
  };
  source.header.catch(() => {});
  return source;
}

// The same for a file of the visitor's own disk: read in chunks straight into the Python buffer, never as a whole.
export function readFile(model: OfTwoFiles, signal: AbortSignal, load: number) {
  // a file is read only once there is somewhere to put it, so these seconds begin here and not at the choice
  const source: Source = {
    async into(write) {
      const started = performance.now();
      const reader = model.file.stream().getReader();
      let reported = -1;
      try {
        for (let offset = 0; ;) {
          const { done, value } = await reader.read();
          if (done) {
            break;
          }
          signal.throwIfAborted();
          write(offset, value);
          await weightsRoom();  // (T156)
          offset += value.length;
          const percent = Math.floor((offset / model.bytes) * 100);
          if (percent !== reported) {
            reported = percent;
            postMessage({ type: "progress", load, received: offset, total: model.bytes } satisfies Progress);
          }
        }
      } catch (error) {
        Promise.resolve(reader.cancel?.()).catch(() => {});
        throw error;
      }
      source.seconds = since(started);
    },
  };
  return source;
}

// A llama2.c checkpoint at a URL (?checkpoint=&tokenizer=): range requests in parallel, written where they belong
// (T368.3, Sized: its size is known by now: load.ts asked the server)
export type Sized = OfTwoUrls & { bytes: number };
export function readUrl(model: Sized, signal: AbortSignal, load: number) {
  const source: Source = {
    async into(write) {
      const started = performance.now();
      let offset = 0, reported = -1;
      await inOrder(model.url.checkpoint, 0, model.bytes, (bytes) => {
        write(offset, bytes);
        offset += bytes.length;
        const percent = Math.floor((offset / model.bytes) * 100);
        if (percent !== reported) {
          reported = percent;
          postMessage({ type: "progress", load, received: offset, total: model.bytes } satisfies Progress);
        }
      }, signal);
      source.seconds = since(started);
    },
  };
  return source;
}

// The header of the legacy format: 7 ints, the shape of the model. T115: they also say what the forward pass puts
// after the checkpoint (forward.ts's footprint()), which the memory is chosen by.
export const HEADER_BYTES = 28;
export const headerInts = (bytes: Uint8Array) => [...new Int32Array(bytes.slice(0, HEADER_BYTES).buffer)];

// T641.4: a kind of a llama2.c checkpoint's source, as a load uses it (load.ts tells the kinds apart nowhere but by
// sourceOf(), once). verb: the status line's word for what is done with it. opened(signal, load): its checkpoint's
// source and its tokenizer.bin's bytes, both on their way (a URL's server is asked its size first), and header(): the
// checkpoint's first bytes, asked for once the runtime is there. options: what its engine is made with, the list's (none:
// its files' own, load.ts's localOptions()). misread(reason): what is said where the engine refuses the two as one model (none:
// the engine's error as it is). ready(): what follows its ready.
export type OpenedSource = { checkpoint: Source; tokenizer: Promise<ArrayBuffer>; header(): Promise<Uint8Array> };
export type SourceKind = { verb: string; options?: Options; opened(signal: AbortSignal, load: number): OpenedSource | Promise<OpenedSource>; misread?(reason: string): string; ready?(): void };

// a tokenizer.bin at a URL (name: what a failure calls it; T648.4: and a translation model's vocabulary)
export const tokenizerAt = (url: string | URL, name: string, signal: AbortSignal) => fetch(url, { signal }).then((res) => {
  if (!res.ok) {
    throw new Error(`Could not fetch ${name}: ${res.status}`);
  }
  return res.arrayBuffer();
});

export const SOURCES = {
  // a model of this site: its parts under models/ (their download runs while Pyodide loads, and tells the header when
  // its first part comes); parts of it cached for another size are dropped once it is ready
  site: (model: OfThisSite): SourceKind => ({
    verb: "Downloading", options: model.options,
    opened(signal, load) {
      const checkpoint = download(model, signal, load);
      return { checkpoint, tokenizer: tokenizerAt(new URL(`models/${model.tokenizer}`, root), model.tokenizer, signal), header: () => checkpoint.header };
    },
    ready() {
      dropStaleParts(model);
    },
  }),
  // two files of the visitor's disk, read where they are; the engine that refuses them refuses the second as the
  // tokenizer.bin of the first (the checkpoint has passed its check by then)
  file: (model: OfTwoFiles): SourceKind => ({
    verb: "Reading",
    opened: (signal, load) => ({
      checkpoint: readFile(model, signal, load), tokenizer: model.tokenizerFile.arrayBuffer(),
      header: async () => new Uint8Array(await model.file.slice(0, HEADER_BYTES).arrayBuffer()),
    }),
    misread: (reason) => `${model.tokenizerFile.name} does not work as the tokenizer.bin of ${model.file.name} (${reason})`,
  }),
  // two URLs (?checkpoint=&tokenizer=, or T653: an entry of the list, a checkpoint of Hugging Face read with a
  // tokenizer.bin of this site's): the size of a file somewhere else is what its server says to the first range
  // request, which brings the header too
  url: (model: OfTwoUrls): SourceKind => ({
    verb: "Downloading",
    async opened(signal, load) {
      const first = await fetchRange(model.url.checkpoint, 0, HEADER_BYTES, signal);
      model.bytes = (await sized(model.url.checkpoint, first, signal)).total;
      if (!(model.bytes > 28)) {
        throw new Error(`${model.url.checkpoint} does not answer range requests, so its size is unknown.`);
      }
      // (T653: a tokenizer that is a name and no address, an entry of the list's, is the one of this site's models/)
      const tokenizer = new URL(model.url.tokenizer, new URL("models/", root));
      const sizedModel: Sized = { ...model, bytes: model.bytes };
      return { checkpoint: readUrl(sizedModel, signal, load), tokenizer: tokenizerAt(tokenizer, model.url.tokenizer, signal), header: async () => first.bytes };
    },
  }),
};
/** The kind of a llama2.c checkpoint's source that a model of the list, the visitor's two files or two URLs is */
export const sourceOf = (model: OfThisSite | OfTwoFiles | OfTwoUrls) => (model.file ? SOURCES.file(model) : model.url ? SOURCES.url(model) : SOURCES.site(model));
