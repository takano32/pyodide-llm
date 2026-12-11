// tests/kernels/attention-check.ts (T217, the review of T201): attention's softmax against its meaning where the largest score
// decides something. The kernel takes exp(score - largest) with its exponent held to at most 88 (fexp and vexp), and
// divides by the sum, so a largest that leaves out one position (the largest one) moves nothing past rounding: that
// position's weight is exp(its lead) over the sum either way, and past a lead of 88 every other weight is below
// float32's reach in both. It does matter where two or more positions lead the largest taken by more than 88: they
// all get exp(88) and so the same weight (and where the largest taken is too high, every weight is exp(-87) or 0).
// forward-check's models never lead by that much, so its line (1e-3) does not see a largest that leaves positions out
// (T201's record: only attention-compare --exact did, to the bit). Here the scores of a head are made so: two
// positions far above the rest, 3 apart, at every pair 1, 4 and 32 apart (a lane, a vector of four, a turn of the
// eight maxima), in every count of positions from 2 to 72; one head far above zero and one far below it (a largest
// begun at 0 instead of -f32.MAX_VALUE is wrong only there). Their weights are then 1 / (1 + e^-3) and the rest,
// whatever the kernel's exp() does below -87: the output is those two values' mix to 1e-3, float32 and float16 caches.
// The expected output is float64 from the very numbers the kernel reads (the float16 cache's halves widened here).
//   node tests/kernels/attention-check.ts            (after make kernels; exit 1 if a head is off)
import fs from "node:fs";
import { built } from "../tree.ts";

const memory = new WebAssembly.Memory({ initial: 32 });
const k = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(built("simdkernel_plain.wasm"))), { env: { memory } }).exports as Record<string, (...args: number[]) => void>;
const F = new Float32Array(memory.buffer), H = new Uint16Array(memory.buffer);

const halfToFloat = (h: number) => {
  const sign = h & 0x8000 ? -1 : 1, exponent = (h >> 10) & 31, mantissa = h & 1023;
  if (exponent === 0) return sign * mantissa * 2 ** -24;
  return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
};
let seed = 12345;
const random = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8) / 2 ** 24;  // [0, 1)

const nh = 2, hs = 8, kvDim = nh * hs, most = 72, LINE = 1e-3, LEAD = 3;
const q = 1 << 20, att = q + 4096, out = att + 4096, kc = out + 4096, vc = kc + most * kvDim * 4;
const kh = vc + most * kvDim * 4, vh = kh + most * kvDim * 2;
// one query for both heads (a kv head of its own each): the direction u
const u = Array.from({ length: hs }, () => random() * 2 - 1), uu = u.reduce((sum, x) => sum + x * x, 0);
for (let h = 0; h < nh; h++) for (let i = 0; i < hs; i++) F[q / 4 + h * hs + i] = u[i];
// head 0: the rest from -2 to 2 and the two at 110 and 107; head 1: the rest from -260 to -250 and the two at -100 and -103
const levels = [{ rest: [-2, 2], top: 110 }, { rest: [-260, -250], top: -100 }];

let cases = 0, worst = 0, failed = 0;
for (let count = 2; count <= most; count++) {
  for (const apart of [1, 4, 32]) {
    for (let a = 0; a + apart < count; a++) {
      const b = a + apart;
      for (let h = 0; h < nh; h++) {
        const { rest: [low, high], top } = levels[h];
        for (let t = 0; t < count; t++) {
          // a key along u gives the score it is scaled to (score × √hs / |u|²); the values: +1 at a, -1 at b
          const score = t === a ? top : t === b ? top - LEAD : low + (high - low) * random();
          for (let i = 0; i < hs; i++) {
            F[kc / 4 + t * kvDim + h * hs + i] = (score * Math.sqrt(hs) / uu) * u[i];
            F[vc / 4 + t * kvDim + h * hs + i] = t === a ? 1 : t === b ? -1 : random() * 2 - 1;
          }
        }
      }
      k.to_f16(kh, kc, count * kvDim);
      k.to_f16(vh, vc, count * kvDim);
      for (const [name, keys, values, read] of [["flash_attn", kc, vc, (at: number, i: number) => F[at / 4 + i]], ["flash_attn_f16", kh, vh, (at: number, i: number) => halfToFloat(H[at / 2 + i])]] as const) {
        F.fill(NaN, out / 4, out / 4 + nh * hs);
        k[name](out, q, keys, values, att, count - 1, nh, nh, hs, 0, nh);
        for (let h = 0; h < nh; h++) {
          const scores = Array.from({ length: count }, (_, t) => {
            let sum = 0;
            for (let i = 0; i < hs; i++) sum += F[q / 4 + h * hs + i] * read(keys, t * kvDim + h * hs + i);
            return sum / Math.sqrt(hs);
          });
          const largest = Math.max(...scores), weights = scores.map((s) => Math.exp(s - largest));
          const total = weights.reduce((sum, w) => sum + w, 0);
          for (let i = 0; i < hs; i++) {
            let want = 0;
            for (let t = 0; t < count; t++) want += (weights[t] / total) * read(values, t * kvDim + h * hs + i);
            const off = Math.abs(F[out / 4 + h * hs + i] - want);
            if (!(off <= worst)) worst = Number.isNaN(off) ? NaN : Math.max(worst, off);
            if (!(off <= LINE)) {
              if (failed < 5) console.log(`${name}: ${count} positions, the two far largest at ${a} and ${b}, head ${h} (${levels[h].top > 0 ? "above" : "below"} 0): ${F[out / 4 + h * hs + i]} where ${want.toFixed(6)} is right`);
              failed++;
              break;
            }
          }
        }
        cases++;
      }
    }
  }
}
// T612: the capped kernels, cap * tanh(score / cap) before the softmax: scores of -24 to 24 by a cap of 4 (most of them
// well into the tanh), every count of positions from 1 to 40 (four at a time and the ones left over), against float64
// from the very numbers the kernel reads, float32 and float16 caches
const CAP = 4, CAPPED_LINE = 1e-4;
let capped = 0, cappedWorst = 0;
for (let count = 1; count <= 40; count++) {
  for (let h = 0; h < nh; h++) {
    for (let t = 0; t < count; t++) {
      const score = (random() * 2 - 1) * 24;
      for (let i = 0; i < hs; i++) {
        F[kc / 4 + t * kvDim + h * hs + i] = (score * Math.sqrt(hs) / uu) * u[i];
        F[vc / 4 + t * kvDim + h * hs + i] = random() * 2 - 1;
      }
    }
  }
  k.to_f16(kh, kc, count * kvDim);
  k.to_f16(vh, vc, count * kvDim);
  for (const [name, keys, values, read] of [["flash_attn_capped", kc, vc, (at: number, i: number) => F[at / 4 + i]], ["flash_attn_f16_capped", kh, vh, (at: number, i: number) => halfToFloat(H[at / 2 + i])]] as const) {
    F.fill(NaN, out / 4, out / 4 + nh * hs);
    k[name](out, q, keys, values, att, count - 1, nh, nh, hs, 0, nh, CAP);
    for (let h = 0; h < nh; h++) {
      const scores = Array.from({ length: count }, (_, t) => {
        let sum = 0;
        for (let i = 0; i < hs; i++) sum += F[q / 4 + h * hs + i] * read(keys, t * kvDim + h * hs + i);
        return CAP * Math.tanh(sum / Math.sqrt(hs) / CAP);
      });
      const largest = Math.max(...scores), weights = scores.map((s) => Math.exp(s - largest));
      const total = weights.reduce((sum, w) => sum + w, 0);
      for (let i = 0; i < hs; i++) {
        let want = 0;
        for (let t = 0; t < count; t++) want += (weights[t] / total) * read(values, t * kvDim + h * hs + i);
        const off = Math.abs(F[out / 4 + h * hs + i] - want);
        if (!(off <= cappedWorst)) cappedWorst = Number.isNaN(off) ? NaN : Math.max(cappedWorst, off);
        if (!(off <= CAPPED_LINE)) {
          if (failed < 5) console.log(`${name}: ${count} positions, head ${h}: ${F[out / 4 + h * hs + i]} where ${want.toFixed(6)} is right`);
          failed++;
          break;
        }
      }
    }
    capped++;
  }
}
console.log(`attention-check: ${capped} calls of the capped kernels (scores of -24 to 24 capped by ${CAP}, 1 to 40 positions), the worst ` +
  `${Number.isNaN(cappedWorst) ? "NaN" : cappedWorst.toExponential(1)} from the right mix (line ${CAPPED_LINE})`);
console.log(`attention-check: ${cases} calls (${nh} heads each: two positions far above the rest, 1, 4 and 32 apart, 2 to ${most} positions), ` +
  `the worst ${Number.isNaN(worst) ? "NaN" : worst.toExponential(1)} from the right mix (line ${LINE})${failed ? `, ${failed} heads off — FAILED` : ""}`);

// T1091: extreme logits (±1e4, partial -Infinity, all-masked -Infinity) NaN-prevention tests
// across flash_attn, flash_attn_f16, flash_attn_capped, flash_attn_f16_capped, and flash_attn_q8_0.
let extremeCases = 0;
const assertFiniteAll = (label: string, start: number, len: number) => {
  for (let i = 0; i < len; i++) {
    const v = F[start / 4 + i];
    if (!Number.isFinite(v)) {
      if (failed < 5) console.log(`${label}: non-finite value ${v} at index ${i}`);
      failed++;
      return false;
    }
  }
  return true;
};

// (a) Extreme ±1e4 logits (positive dominance, negative dominance, and mixed ±1e4)
const extremeScenarios: Array<{ label: string; scoresFor: (count: number) => number[] }> = [
  { label: "extreme +1e4 vs -1e4", scoresFor: (n) => Array.from({ length: n }, (_, t) => (t === n - 1 ? 1e4 : -1e4)) },
  { label: "extreme all +1e4", scoresFor: (n) => Array.from({ length: n }, () => 1e4) },
  { label: "extreme all -1e4", scoresFor: (n) => Array.from({ length: n }, () => -1e4) },
  { label: "partial -Infinity mask", scoresFor: (n) => Array.from({ length: n }, (_, t) => (t % 2 === 0 ? -Infinity : (t === n - 1 ? 5.0 : -3.0))) },
  { label: "all-masked -Infinity", scoresFor: (n) => Array.from({ length: n }, () => -Infinity) },
];

for (const scen of extremeScenarios) {
  for (const count of [1, 2, 3, 4, 5, 8, 17]) {
    const targetScores = scen.scoresFor(count);
    for (let h = 0; h < nh; h++) {
      for (let t = 0; t < count; t++) {
        const sc = targetScores[t];
        for (let i = 0; i < hs; i++) {
          F[kc / 4 + t * kvDim + h * hs + i] = Number.isFinite(sc)
            ? (sc * Math.sqrt(hs) / uu) * u[i]
            : (u[i] >= 0 ? -Infinity : Infinity);
          F[vc / 4 + t * kvDim + h * hs + i] = (t + 1) * 0.25 * (h === 0 ? 1 : -1);
        }
      }
    }
    // flash_attn & flash_attn_capped on f32 cache
    for (const [name, cap] of [["flash_attn", 0], ["flash_attn_capped", 50.0]] as const) {
      F.fill(NaN, out / 4, out / 4 + nh * hs);
      if (cap > 0) k[name](out, q, kc, vc, att, count - 1, nh, nh, hs, 0, nh, cap);
      else k[name](out, q, kc, vc, att, count - 1, nh, nh, hs, 0, nh);
      assertFiniteAll(`${name} (${scen.label}, n=${count}) att`, att, nh * count);
      assertFiniteAll(`${name} (${scen.label}, n=${count}) out`, out, nh * hs);
      extremeCases++;
    }
    // f16 cache (finite extreme ±1e4 scenarios where f16 stays finite)
    if (scen.label.startsWith("extreme")) {
      k.to_f16(kh, kc, count * kvDim);
      k.to_f16(vh, vc, count * kvDim);
      for (const [name, cap] of [["flash_attn_f16", 0], ["flash_attn_f16_capped", 50.0]] as const) {
        F.fill(NaN, out / 4, out / 4 + nh * hs);
        if (cap > 0) k[name](out, q, kh, vh, att, count - 1, nh, nh, hs, 0, nh, cap);
        else k[name](out, q, kh, vh, att, count - 1, nh, nh, hs, 0, nh);
        assertFiniteAll(`${name} (${scen.label}, n=${count}) att`, att, nh * count);
        assertFiniteAll(`${name} (${scen.label}, n=${count}) out`, out, nh * hs);
        extremeCases++;
      }
    }
  }
}

// (b) flash_attn_q8_0 with head_size=32 on extreme ±1e4 logits
{
  const qHs = 32, qNh = 2, qKvDim = qNh * qHs;
  const qOff = 1 << 19;
  const kF32 = qOff + 4096, vF32 = kF32 + 16 * qKvDim * 4;
  const kQ8 = vF32 + 16 * qKvDim * 4, vQ8 = kQ8 + 16 * qNh * 34 + 64;
  const attQ8 = vQ8 + 16 * qNh * 34 + 64, outQ8 = attQ8 + 4096;
  for (let h = 0; h < qNh; h++) {
    for (let i = 0; i < qHs; i++) F[qOff / 4 + h * qHs + i] = i === 0 ? 100.0 : 0.0;
  }
  for (const count of [1, 3, 4, 8]) {
    for (let t = 0; t < count; t++) {
      for (let h = 0; h < qNh; h++) {
        for (let i = 0; i < qHs; i++) {
          F[kF32 / 4 + t * qKvDim + h * qHs + i] = i === 0 ? (t === count - 1 ? 600.0 : -600.0) : 0.0;
          F[vF32 / 4 + t * qKvDim + h * qHs + i] = t === count - 1 ? 2.5 : -1.5;
        }
      }
    }
    k.to_q8_0_kv(kQ8, kF32, count * qKvDim);
    k.to_q8_0_kv(vQ8, vF32, count * qKvDim);
    F.fill(NaN, outQ8 / 4, outQ8 / 4 + qNh * qHs);
    k.flash_attn_q8_0(outQ8, qOff, kQ8, vQ8, attQ8, count - 1, qNh, qNh, qHs, 0, qNh);
    assertFiniteAll(`flash_attn_q8_0 (extreme ±1e4, n=${count}) att`, attQ8, qNh * count);
    assertFiniteAll(`flash_attn_q8_0 (extreme ±1e4, n=${count}) out`, outQ8, qNh * qHs);
    extremeCases++;
  }
}
console.log(`attention-check: ${extremeCases} extreme-logit (±1e4, -Infinity, all-masked) NaN-prevention calls passed`);

process.exit(failed ? 1 : 0);
