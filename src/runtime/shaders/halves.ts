// shaders/halves.ts (T642.7): float16 in JavaScript, both ways: halvesOf (float32 values into float16 bits, as the GPU's
// keys and values are rounded) and floatOfHalf (a float16's bits as the number it is). The one copy of each in the GPU's
// worker (gpu/) and the shaders' parts (the checks' answers of superblocks.ts and attention.ts). Two others stay, each
// for its chunk: forward/memory.ts's halfToFloat (the forward chunk takes nothing of the shaders) and /benchmark/'s
// benchmark/gpu/halves.ts's fromHalf (its worker fetches the shaders when it uses them). tests/gpu/gpu-choice-check.ts
// holds the three the same on all 65,536 float16s.
// A part of src/runtime/shaders.ts, which is the window. It imports nothing.

/** T152's review (T160): float32 values into float16 bits, rounded to the nearest (ties to even), as the GPU's own keys
 * and values are (pack2x16float) where it rounds so: a float32 cache's keys and values going up to the GPU. out: a
 * Uint16Array as long as floats. Infinities and NaN stay so, what is past float16's largest becomes an infinity, and
 * what is below half its least subnormal 0. */
const floatWord = new Float32Array(1);
const floatBits = new Uint32Array(floatWord.buffer);

export function halvesOf(floats: ArrayLike<number>, out: Uint16Array): Uint16Array {
  if (!floats || typeof floats.length !== "number" || !Number.isSafeInteger(floats.length) || floats.length < 0) {
    throw new Error("halvesOf requires a valid ArrayLike<number> input.");
  }
  if (!(out instanceof Uint16Array)) {
    throw new Error("halvesOf requires a Uint16Array output buffer.");
  }
  if (out.length < floats.length) {
    throw new Error(`halvesOf output length (${out.length}) is smaller than input length (${floats.length}).`);
  }
  for (let i = 0; i < floats.length; i++) {
    floatWord[0] = floats[i];
    const bits = floatBits[0];
    const sign = (bits >>> 16) & 0x8000;
    const exponent = (bits >>> 23) & 0xff;
    const fraction = bits & 0x7fffff;
    let half: number;
    if (exponent === 0xff) {
      half = 0x7c00 | (fraction ? 0x200 : 0);
    } else {
      const e = exponent - 112; // float16's biased exponent
      if (e >= 0x1f) {
        half = 0x7c00;
      } else if (e <= 0) {
        // a subnormal (or 0): the fraction with its leading 1, shifted to units of 2^-24
        const shift = 14 - e;
        if (shift > 24) {
          half = 0;
        } else {
          const whole = fraction | 0x800000;
          const rest = whole & ((1 << shift) - 1);
          const middle = 1 << (shift - 1);
          half = whole >>> shift;
          if (rest > middle || (rest === middle && (half & 1))) half += 1;
        }
      } else {
        const rest = fraction & 0x1fff;
        half = (e << 10) | (fraction >>> 13);
        // (a carry into the exponent is right: to the next power of two, or to the infinity at the top)
        if (rest > 0x1000 || (rest === 0x1000 && (half & 1))) half += 1;
      }
    }
    out[i] = sign | half;
  }
  return out;
}

/** T642.7: a float16's bits (the low 16 of bits) as the number it is, exactly (every float16 is a float32): ±0, the
 * subnormals (fraction × 2^-24), ±Infinity and NaN (exponent 31) too, as NumPy's astype(float32) reads them. */
export function floatOfHalf(bits: number): number {
  if (typeof bits !== "number" || !Number.isFinite(bits)) {
    throw new Error(`floatOfHalf requires a finite numeric bit pattern, got ${String(bits)}.`);
  }
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 31) return fraction ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

/** Convert a single float32 number to IEEE-754 float16 bits (round-to-nearest-even), matching KV quantizers. */
export function f32ToF16Bits(v: number): number {
  floatWord[0] = v;
  const bits = floatBits[0] ?? 0;
  const sign = (bits >>> 16) & 0x8000;
  const exp = ((bits >>> 23) & 0xff) - 112;
  let mant = bits & 0x7fffff;
  if (exp >= 31) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - exp;
    const rest = mant & ((1 << shift) - 1);
    const mid = 1 << (shift - 1);
    let val = mant >>> shift;
    if (rest > mid || (rest === mid && (val & 1) !== 0)) val += 1;
    return sign | val;
  }
  const rest = mant & 0x1fff;
  let val = (exp << 10) | (mant >>> 13);
  if (rest > 0x1000 || (rest === 0x1000 && (val & 1) !== 0)) val += 1;
  return sign | val;
}

/** Read the idx-th float16 value from a Uint32Array of 2x packed float16 words. */
export function readPackedHalf(words: Uint32Array, idx: number): number {
  const word = words[idx >>> 1] ?? 0;
  return floatOfHalf((idx & 1) === 0 ? word & 0xffff : (word >>> 16) & 0xffff);
}
