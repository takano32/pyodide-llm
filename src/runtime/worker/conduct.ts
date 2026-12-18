// worker/conduct.ts (T374.2.1): the worker's side of a conversion's conduct. Which file a model needs, how much of its
// head, which tokenizer is tried next and which parts of the weights follow is Python's (src/python/convert/conduct.py: a
// generator that asks). Here is what answers it (T374.2.2): the loop, which knows nothing of where a file is, and the
// two answerers it is handed one of: huggingface.co's (the fetches, their parts and their order, what is tried again)
// and a folder's of the visitor's disk (its Files, read as the disk gives them). Nothing of a model's layout is known
// here, and nothing of a line or a disk there.
//
// An answerer: { answers: { text, bytes, range, size, stream }, missing }. Each answer takes what its request has
// after the kind (where, name, ...) and gives what src/python/convert/conduct.py says the request is answered with; a file
// that is not there is answered with undefined, which is None in Python (null is not). Every other failure is thrown
// and never answered. missing(where, name): the error of a conduct that ended for want of that file, in the words of
// whoever knows the place (or nothing: the loop has a sentence of its own, which neither answerer here leaves it to).
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import { pyodide } from "./runtime.ts";
import { fileSize, refused, fetchRange, inOrder } from "./ranges.ts";
import { weightsRoom } from "./alone.ts";
import { failureOf } from "../failure.ts";
import type { Hf } from "../contracts/messages.ts";
import type { Answerer, Feed, Progress, Request, Where } from "../contracts/conduct.ts";
import type { Conduct, Conversion } from "../contracts/python.ts";

// The conduct of the conversion of a model as it is listed: the generator, not yet asked anything.
// hf: the item's (weights, config, tokenizer, vocabulary: names, wherever the files are); make: what the converter
// takes besides the files.
// Every proxy on the way is let go: each keeps its Python object alive.
export function conductOf(hf: Hf, make: object) {
  const module = pyodide.pyimport("convert.conduct"), conduct = module.conduct;
  // (JSON: a key whose value is undefined is left out. In Python it would be there, with a value that is not None)
  const listed = pyodide.toPy(JSON.parse(JSON.stringify(hf)));
  try {
    return conduct.callKwargs(listed, make);
  } finally {
    listed.destroy();
    conduct.destroy();
    module.destroy();
  }
}

// What next() of the generator gave, as an array, its proxy let go. The conversion of ("done", conversion) stays a
// proxy (depth 1), which whoever asked for it destroys; and so does the feed of a stream, which the loop destroys.
function requestOf(step: ReturnType<Conduct["next"]>): Request {
  if (step.done) {
    throw new Error("The conduct of the conversion ended without a word.");
  }
  try {
    return step.value.toJs({ depth: 1 });
  } finally {
    step.value.destroy();
  }
}

// Answers the requests of steps (a conduct: next(answer) sends, and gives { done, value }) from an answerer until it
// ends, and returns the conversion it ends with, finished: a proxy for the caller to destroy.
//
// A file that is not there is an answer (undefined): the conduct goes on to another file, or ends with ("missing",
// where, name), and what is thrown then is the answerer's to say. Every other failure (the line, a refusal of the
// server, a file of the disk that cannot be read, a cancelled load, a part cut short) is thrown from here as it came
// and never answered: whoever called closes the generator (return()) and lets go of it, as it does after the end.
//
// A proxy a request brings (the feed of a stream: the conversion's own) is the loop's to let go of, once the request is
// answered, or failed, or was of a kind nothing answers (T407): no answerer has to remember it.
function isConversion(value: unknown): value is Conversion {
  return value !== null && (typeof value === "object" || typeof value === "function") && "destroy" in value && typeof value.destroy === "function";
}

export async function answered(steps: Conduct, { answers, missing }: Answerer, signal: AbortSignal) {
  for (let request = requestOf(steps.next()); ;) {
    if (request[0] === "done") {
      const conversion = request[1];
      if (!isConversion(conversion)) throw new Error("The conduct of the conversion ended without a valid conversion proxy.");
      return conversion;
    }
    let answer: unknown;
    try {
      switch (request[0]) {
        case "missing":
          throw missing(request[1], request[2]) ?? new Error(`The conversion needs ${request[2]}, which is not there.`);
        case "text":
          answer = await answers.text(request[1], request[2]);
          break;
        case "bytes":
          answer = await answers.bytes(request[1], request[2]);
          break;
        case "range":
          answer = await answers.range(request[1], request[2], request[3], request[4]);
          break;
        case "size":
          answer = await answers.size(request[1], request[2]);
          break;
        case "stream":
          answer = await answers.stream(request[1], request[2], request[3], request[4], request[5], request[6], request[7]);
          break;
        default: {
          const unknownKind: never = request;
          throw new Error(`The conduct of the conversion asked for ${String(Array.isArray(unknownKind) ? unknownKind[0] : unknownKind)}, which nothing here answers.`);
        }
      }
    } finally {
      for (let i = 1; i < request.length; i++) {
        const brought = request[i];
        if (brought && (typeof brought === "object" || typeof brought === "function") && "destroy" in brought && typeof brought.destroy === "function") brought.destroy();
      }
    }
    // (a load cancelled while its answer came converts nothing more)
    signal.throwIfAborted();
    request = requestOf(steps.next(answer));
  }
}

// What answers a conduct from huggingface.co. hf: where the places are ({ repo, revision }, and the same under
// vocabulary where the model names another repository for it, T136).
//
// A 404 is the answer "not there", and the 404 of the file a conduct ends on is what missing() gives: the words are
// refused()'s.
//
// progress: of(total) once the size of what is streamed is known, arriving(bytes in so far), converting(feed): feed()
// hands a part to the conversion and returns the share converted (the time it takes is the converter's, T84).
// A stream's parts go from here to the conversion's own feed, which the request brings: the call the worker's own
// steps made for a part, and nothing more.
export function fromHub(hf: Hf, signal: AbortSignal, progress: Progress): Answerer {
  const places = { weights: hf, vocabulary: hf.vocabulary };
  const at = (where: Where, name: string) => {
    const place = places[where];
    if (!place) throw new Error(`missing ${where} repository`);
    return `https://huggingface.co/${place.repo}/resolve/${place.revision}/${name}`;
  };
  const notThere = new Map<string, Error>();  // by URL, the error of each 404 answered with undefined
  const orNot = async <T>(url: string, fetched: () => Promise<T>) => {
    try {
      return await fetched();
    } catch (error) {
      if (failureOf(error).status !== 404) {
        throw error;
      }
      if (error instanceof Error) notThere.set(url, error);
      return undefined;
    }
  };
  const file = async (url: string) => {
    const res = await fetch(url, { signal });
    if (!res.ok) {
      throw refused(url, res);
    }
    return res;
  };
  // (each answer by the address of its file)
  const of = <More extends unknown[], Given>(answer: (url: string, ...more: More) => Given) => (where: Where, name: string, ...more: More) => answer(at(where, name), ...more);
  return {
    answers: {
      text: of((url) => orNot(url, async () => (await file(url)).text())),
      bytes: of((url) => orNot(url, async () => new Uint8Array(await (await file(url)).arrayBuffer()))),
      // [the bytes, the size of the whole file]; undefined for a size the answer did not show (Content-Range is not a
      // header CORS shows by default, T112): the conduct then asks for it
      range: of((url, begin: number, end: number) => orNot(url, async (): Promise<[Uint8Array, number | undefined]> => {
        const { bytes, total } = await fetchRange(url, begin, end, signal);
        return [bytes, Number.isFinite(total) && total > 0 ? total : undefined];
      })),
      size: of((url) => fileSize(url, signal)),
      // the parts go to the conversion itself (feed) as inOrder() has them in the order of the file: nothing of the
      // conduct runs for a part, which costs what it did. What is answered is the end of the stream. Of total bytes,
      // before were in when this stream began (the shards count one after another: the review of T119)
      stream: of(async (url, begin: number, end: number, before: number, total: number, feed: Feed) => {
        progress.of(total);
        await inOrder(url, begin, end, (part) => progress.converting(() => feed(part)), signal,
          (received) => progress.arriving(before + received - begin));
        return undefined;
      }),
    },
    missing: (where, name) => notThere.get(at(where, name)),
  };
}

// What answers a conduct from a folder of the visitor's disk (T374.2.2). files: the Files chosen, all of them; the
// conduct asks for each by its name, and a name is found whatever its letters' case (as the page finds the three files
// a model needs; of two names that differ in that alone, the first). where is not looked at: a folder is one place.
//
// A name the folder does not have is the answer "not there". A file that is there and cannot be read is a failure,
// thrown as the browser says it. A file a conduct ends for want of is said in the folder's words (T427: the page asks
// for a model's three files before the worker hears of the folder, so it is a file one of those names).
//
// progress: as fromHub()'s, but for arriving(): what a disk gives has all arrived. A part goes to the conversion's
// feed as the disk gives it, one call a part, and waits for the room its weights need where they go on (T156).
export function fromFolder(files: File[], signal: AbortSignal, progress: Progress): Answerer {
  const named = new Map<string, File>();
  for (const file of files) {
    const name = file.name.toLowerCase();
    if (!named.has(name)) named.set(name, file);
  }
  // (each answer by the File of that name, where there is one)
  const of = <More extends unknown[], Given>(answer: (file: File, ...more: More) => Given) => (where: Where, name: string, ...more: More) => {
    const file = named.get(name.toLowerCase());
    return file && answer(file, ...more);
  };
  return {
    answers: {
      text: of((file) => file.text()),
      bytes: of(async (file) => new Uint8Array(await file.arrayBuffer())),
      range: of(async (file, begin: number, end: number): Promise<[Uint8Array, number]> => [new Uint8Array(await file.slice(begin, end).arrayBuffer()), file.size]),
      size: of((file) => file.size),
      stream: of(async (file, begin: number, end: number, before: number, total: number, feed: Feed) => {
        progress.of(total);
        const reader = file.slice(begin, end).stream().getReader();
        try {
          for (;;) {
            const { done, value } = await reader.read();
            if (done) {
              return undefined;
            }
            signal.throwIfAborted();
            progress.converting(() => feed(value));
            await weightsRoom();  // (T156)
          }
        } catch (error) {
          Promise.resolve(reader.cancel?.()).catch(() => {});
          throw error;
        }
      }),
    },
    missing: (where, name) => new Error(`The folder has no ${name}, which the model needs.`),
  };
}
