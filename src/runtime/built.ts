// built.ts (T367.3; built.js until T368.7): the files of this site that are built and not written (`make kernels`: kernels/build.py; `make
// python`: scripts/python_archive.py), in src/runtime/built/, each by its own literal name. That is how a bundler is told of a
// file it is to serve: Vite gives each a name with a hash of its bytes (_astro/simdkernel_plain.<hash>.wasm), so a file
// that did not change keeps its name from one deployment to the next, and a page never reads one of another build.
// One by one and never by a name put together (`./built/${name}`): a URL with a variable in it makes the bundler copy
// the whole folder, and files of less than 4 KB went into the worker's text as data: URLs (T365).
// T367.4: built() is how one is fetched, here and nowhere else: a page left open across a deployment asks for a name
// that is gone, and the 404 it gets is told as the site having been updated (updated.ts), not as a failed fetch.
import { answeredGone, updated } from "./updated.ts";

export const BUILT = Object.freeze({
  "simdkernel.so": new URL("./built/simdkernel.so", import.meta.url),
  "simdkernel_plain.wasm": new URL("./built/simdkernel_plain.wasm", import.meta.url),
  "simdkernel_relaxed_plain.wasm": new URL("./built/simdkernel_relaxed_plain.wasm", import.meta.url),
  "simdkernel_shared.wasm": new URL("./built/simdkernel_shared.wasm", import.meta.url),
  "simdkernel_relaxed_shared.wasm": new URL("./built/simdkernel_relaxed_shared.wasm", import.meta.url),
  "simdkernel_plain64.wasm": new URL("./built/simdkernel_plain64.wasm", import.meta.url),
  "simdkernel_relaxed_plain64.wasm": new URL("./built/simdkernel_relaxed_plain64.wasm", import.meta.url),
  "simdkernel_shared64.wasm": new URL("./built/simdkernel_shared64.wasm", import.meta.url),
  "simdkernel_relaxed_shared64.wasm": new URL("./built/simdkernel_relaxed_shared64.wasm", import.meta.url),
  // (T363.4: the kernels of llama.cpp's blocks, kernels/blocks.ts. No one fetches them before T363.5 has a model that needs them)
  "blockkernel_plain.wasm": new URL("./built/blockkernel_plain.wasm", import.meta.url),
  "blockkernel_relaxed_plain.wasm": new URL("./built/blockkernel_relaxed_plain.wasm", import.meta.url),
  "blockkernel_shared.wasm": new URL("./built/blockkernel_shared.wasm", import.meta.url),
  "blockkernel_relaxed_shared.wasm": new URL("./built/blockkernel_relaxed_shared.wasm", import.meta.url),
  "blockkernel_plain64.wasm": new URL("./built/blockkernel_plain64.wasm", import.meta.url),
  "blockkernel_relaxed_plain64.wasm": new URL("./built/blockkernel_relaxed_plain64.wasm", import.meta.url),
  "blockkernel_shared64.wasm": new URL("./built/blockkernel_shared64.wasm", import.meta.url),
  "blockkernel_relaxed_shared64.wasm": new URL("./built/blockkernel_relaxed_shared64.wasm", import.meta.url),
  "ceilings_plain.wasm": new URL("./built/ceilings_plain.wasm", import.meta.url),
  "ceilings_relaxed_plain.wasm": new URL("./built/ceilings_relaxed_plain.wasm", import.meta.url),
  "ceilings_shared.wasm": new URL("./built/ceilings_shared.wasm", import.meta.url),
  "ceilings_relaxed_shared.wasm": new URL("./built/ceilings_relaxed_shared.wasm", import.meta.url),
  "engine.zip": new URL("./built/engine.zip", import.meta.url),
  "converter.zip": new URL("./built/converter.zip", import.meta.url),
});

// (T368.7: a built file's name: a key of the table. A name put together is held to it too, where its parts are typed)
export type Built = keyof typeof BUILT;

/** Runtime type guard verifying that a string is an own key of BUILT (rejecting prototype keys). */
export function isBuiltName(name: string): name is Built {
  return Object.prototype.hasOwnProperty.call(BUILT, name);
}

/** The answer for one of them, by its name in the table: one that is ok, whose body the caller reads. A 404 for a file
 * of this site's build is updated() (the page is of a build the site no longer serves); any other answer that is not
 * ok is said by the name and the status, and a fetch that fails (offline, a line that dropped, an abort by `signal`)
 * fails as it did. Where the engine has a fallback for the file (the kernels: NumPy), the caller catches all of it. */
export async function built(name: Built, signal?: AbortSignal): Promise<Response> {
  if (!isBuiltName(name)) {
    throw new Error(`Unknown built asset: ${String(name)}`);
  }
  if (signal?.aborted) {
    throw signal.reason instanceof Error ? signal.reason : new Error(`Aborted fetch of ${name}`);
  }
  const url = BUILT[name];
  const res = await fetch(url, { signal });
  if (answeredGone(url, res.status)) {
    if (res.body) {
      await res.body.cancel().catch((_err: unknown) => undefined);
    }
    throw updated();
  }
  if (!res.ok) {
    if (res.body) {
      await res.body.cancel().catch((_err: unknown) => undefined);
    }
    throw new Error(`Could not fetch ${name}: ${res.status}`);
  }
  return res;
}
