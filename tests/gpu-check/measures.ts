// T357.3: the measures of tests/gpu/gpu-check.ts, a part of that tool: how far two arrays of floats are from each other
// (the worst row, the scale, the logits' KL divergence). Arithmetic on what it is given, nothing else.
const floats = (b64: string) => {
  const bytes = Buffer.from(b64, "base64");
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
};
// the worst row (width values) of got against want: the largest difference over the row's largest value
function worstRow(got: ArrayLike<number>, want: ArrayLike<number>, width: number) {
  let worst = 0;
  for (let at = 0; at < want.length; at += width) {
    let largest = 0, difference = 0;
    for (let i = at; i < at + width; i++) {
      largest = Math.max(largest, Math.abs(want[i]));
      difference = Math.max(difference, Math.abs(got[i] - want[i]));
    }
    worst = Math.max(worst, difference / (largest || 1));
  }
  return worst;
}
// the worst layer of the ratios of its distances to its lines: the first that is NaN (a NaN is worse than any number),
// else the largest. A comparison with a NaN is false, so "x is not within the worst so far" alone let the layer after a
// NaN take its place and the NaN go unsaid unless it was the last (T357.3's review)
const worstAt = (ratios: number[]) => ratios.reduce((worst, x, l) => (Number.isNaN(ratios[worst]) ? worst : !(x <= ratios[worst]) ? l : worst), 0);
const argmax = (xs: ArrayLike<number>) => { let best = 0; for (let i = 1; i < xs.length; i++) if (xs[i] > xs[best]) best = i; return best; };
// T187: the log-probabilities of logits (float64)
function logSoftmax(logits: number[] | Float32Array) {
  const top = (logits as number[]).reduce((m: number, x: number) => Math.max(m, x), -Infinity);
  let sum = 0;
  for (const x of logits) sum += Math.exp(x - top);
  const log = top + Math.log(sum);
  return Float64Array.from(logits, (x: any) => Number(x) - log);
}
// the KL divergence (nats) of got's softmax from want's (want's log-probabilities given)
function divergence(p: ArrayLike<number>, got: number[] | Float32Array) {
  const q = logSoftmax(got);
  let kl = 0;
  for (let i = 0; i < p.length; i++) if (p[i] > -80) kl += Math.exp(p[i]) * (p[i] - q[i]);
  return Math.max(kl, 0);
}
// the least-squares factor of got against want, less 1: a scale that is wrong by a little shows here, where the
// rounding of every value (a noise) averages out
function scaleOff(got: ArrayLike<number>, want: ArrayLike<number>) {
  let gw = 0, ww = 0;
  for (let i = 0; i < want.length; i++) { gw += got[i] * want[i]; ww += want[i] * want[i]; }
  return gw / ww - 1;
}

// T558.1: keys or values ([layer][position][width]) with the positions before from[layer] of each layer zeroed: the
// positions a ring of the CPU's cache no longer holds (a window's layer, T510.1), compared as rows of zeros on both sides
// (worstRow() reads a row of zeros as 0 from another)
function held(b64: string, from: number[] | null | undefined, positions: number, width: number) {
  if (!from?.some(Boolean)) return b64;
  const out = floats(b64).slice();
  from.forEach((first: number, l: number) => out.fill(0, l * positions * width, (l * positions + first) * width));
  return Buffer.from(out.buffer).toString("base64");
}
// T334.1: keys or values of layers of their own widths, one layer's after another's ([layer][position][its width]: a
// Gemma 4's, NumPy's and the page's engine's alike, of the layers that keep their own), as rows of the widest
// ([layer][position][width], each row filled with zeros past its own width), so that a layer and a row are where they
// are in a model whose layers are all as wide (worstRow() reads the zeros as 0 from 0). widths: none, or all of the
// width: as they are
function padded(b64: string, widths: number[] | null | undefined, width: number) {
  if (!widths || widths.every((each) => each === width)) return b64;
  const given = floats(b64), positions = given.length / widths.reduce((sum, each) => sum + each, 0);
  const out = new Float32Array(widths.length * positions * width);
  let from = 0;
  widths.forEach((each, l) => {
    for (let p = 0; p < positions; p++, from += each) out.set(given.subarray(from, from + each), (l * positions + p) * width);
  });
  return Buffer.from(out.buffer).toString("base64");
}
export { floats, worstRow, worstAt, argmax, logSoftmax, divergence, scaleOff, held, padded };
