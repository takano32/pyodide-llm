// worker/clock.ts (T350): the seconds since a moment and those of a load's parts, and a turn of the event loop.
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import type { LoadSeconds } from "../contracts/messages.ts";

export const since = (started: number) => (performance.now() - started) / 1000;

// How long the load took, in seconds: Pyodide once per session, the others per load (T460: a load begins with none of
// them, so that a site's model after a conversion does not say the conversion's seconds). The download of a model
// of this site runs while Pyodide loads and usually ends first, so its seconds are counted until the last byte
// arrives (not until the bytes reach Python, which has to wait for Pyodide). The page says that the two overlap
// instead of adding them up, but only for the model that was loaded while Pyodide was still coming.
const seconds: Partial<LoadSeconds> = {};
/** A part of the load (pyodide, download, convert, construct) took so many seconds */
export function took(part: keyof LoadSeconds, spent: number) {
  seconds[part] = spent;
}
/** A load begins: the parts of the one before are not its own (Pyodide's, once a session, stays) */
export function loadStarted() {
  delete seconds.download;
  delete seconds.construct;
  delete seconds.convert;
}
/** The seconds of the load's parts as they stand, for the ready a load reports */
export const secondsSoFar = (): LoadSeconds => ({ pyodide: 0, download: 0, construct: 0, ...seconds });

// Hand the event loop a turn, so that a message sent meanwhile is delivered. setTimeout would cost 4ms per
// call (the browsers clamp it), a MessageChannel comes back in the same millisecond.
export function breathe() {
  return new Promise<void>((resolve) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = () => resolve();
    channel.port2.postMessage(0);
  });
}
