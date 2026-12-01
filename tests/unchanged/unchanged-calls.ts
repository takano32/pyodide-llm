// unchanged-calls.ts (T346)
// What forward.js asks of its kernels, as one hash a case: every call (the kernel's name and its arguments, the
// addresses with them) of an engine made with kernels that do nothing, for made-up models of every kind, dtype, memory
// and type of the keys and values, through single tokens and a prompt's blocks. A refactoring of forward.js, jobs.js or
// of Python's plan (llm's Places and tensor order) that moves nothing leaves every hash as it was; and so does
// the plan itself, which is hashed too. tests/unchanged/unchanged.ts runs this on the working tree and on another commit's.
//   node tests/unchanged/unchanged-calls.ts <the root of a tree>        (PYTHON=.venv/bin/python)        -> one JSON object
// One thread: a second would take its chunks in an order of its own.
import crypto from "node:crypto";
import path from "node:path";
import { plans } from "../lib/plans.ts";
import { treeOf } from "../tree.ts";

const root = path.resolve(process.argv[2] ?? ".");
const tree = treeOf(root);
const { createForward, footprint, keysInHalf } = await import(tree.runtimeUrl("forward.js"));
const { CONTROL_BYTES } = await import(tree.runtimeUrl("jobs.ts"));
const { plansOf, planOf, FORM, empty } = plans(root);
const PAGE = 65536, MiB = 2 ** 20;
const LINEAR = { every: 4, key_heads: 8, value_heads: 16, key_dim: 128, value_dim: 128, conv: 4 };
const CONVOLUTION = { layers: "ccaccaca", taps: 4 };
const ROTATED = { block: 64, signs: { 256: "", 512: "" } };
const of = (name: string, header: number[], form: Record<string, any>, dtypes: string[]) => dtypes.map((dtype) => ({ name, header, form: { ...FORM, ...form }, dtype }));
const shapes = [
  ...of("llama", [256, 512, 4, 8, 8, -2000, 300], {}, ["int8", "int6", "float32", "float16"]),
  ...of("llama, grouped-query", [256, 512, 4, 8, 2, 2000, 300], {}, ["int8", "float32"]),
  ...of("qwen2", [256, 512, 4, 8, 2, 2000, 300], { bias: true }, ["int8", "float32"]),
  ...of("qwen3", [256, 512, 4, 8, 4, 2000, 300], { qk_norm: true, head_dim: 64 }, ["int8", "int6", "float32", "ternary"]),
  ...of("ternary, a classifier of its own", [256, 768, 4, 8, 8, -2000, 300], {}, ["ternary"]),
  ...of("gpt2", [256, 1024, 3, 8, 8, 2000, 300], { arch: "gpt2" }, ["int8", "int6", "float32"]),
  ...of("neox", [256, 1024, 3, 8, 8, -2000, 300], { arch: "neox" }, ["int8", "float32"]),
  ...of("int8 kernels cannot run", [200, 400, 3, 4, 4, 1000, 300], {}, ["int8"]),
  ...of("qwen3.5", [256, 512, 8, 4, 2, 2000, 300], { arch: "qwen35", head_dim: 64, linear: LINEAR }, ["int8", "int6", "float32", "float16"]),
  ...of("qwen3.5, rotated", [256, 512, 8, 4, 2, 2000, 300], { arch: "qwen35", head_dim: 64, linear: LINEAR, rotated: ROTATED }, ["int8", "ternary"]),
  ...of("llama, rotated", [256, 512, 4, 8, 2, 2000, 300], { rotated: ROTATED }, ["int8", "ternary"]),
  ...of("lfm2", [256, 512, 8, 8, 2, -2000, 300], { arch: "lfm2", convolution: CONVOLUTION }, ["int8", "int6", "float32"]),
];
// T261: a Gemma 3 (the norms behind, a GELU in the gate, local layers with a window of 8 positions: tests/lib/plans.ts),
// asked apart: a tree before T261 has no such architecture and says nothing of it, which the net reads as new here
const gemma3 = of("gemma3", [256, 512, 6, 4, 1, 2000, 300], { arch: "gemma3", head_dim: 64 }, ["int8", "int6", "float32", "float16"]);
// T675: and a Gemma 4 whose last two layers read the keys and values of others and keep none (heads twice as wide in its
// full-attention layers, an FFN twice as wide in the sharing ones: tests/runtime/memory-check.ts's), asked apart as Gemma 3 is.
// Its prompt's tokens that need no logits stop at the last layer that keeps keys and values (T673, forward/engine.ts's
// promptLayers), which no check of correctness sees: every one is bit for bit, through all the layers or not
const gemma4 = of("gemma4, sharing keys and values", [256, 512, 6, 4, 1, 2000, 300], { arch: "gemma4", head_dim: 64,
  wide: { layers: [2, 5], head_dim: 128 }, double: [4, 5], kv_shared: { layers: [4, 5], from: [3, 2] } }, ["int8", "float32"]);
const sha = (text: string) => crypto.createHash("sha256").update(text).digest("hex").slice(0, 16);
const found: Record<string, string> = {};
const asked = (list: Array<{ name: string; header: number[]; form: Record<string, any>; dtype: string }>) => plansOf(list.map(({ name, ...shape }) => shape));
const apart = (list: Array<{ name: string; header: number[]; form: Record<string, any>; dtype: string }>) => { try { return asked(list); } catch { return []; } };
const later = [...apart(gemma3), ...apart(gemma4)];
for (const p of [...asked(shapes), ...later]) {
  const quantized = ["int8", "int6", "ternary"].includes(p.dtype);
  // (what was hashed before T375.2: where the tensors are. The plan the engine is handed, p.plan, is Python's own from
  // then on; the net's layouts writes it down for more models than these, and the calls below are what it does)
  const { plan: _, ...placed } = p;
  found[`plan: ${JSON.stringify([p.header, p.form, p.dtype])}`] = sha(JSON.stringify(placed));
  for (const relaxed of [true, false]) for (const shared of [true, false]) {
    const options = { ...p.form, dtype: p.dtype, int8: true, relaxed, halfKV: quantized, outliers: 8, gpu: false, shared };
    const base = shared ? CONTROL_BYTES : 64, bound = footprint(p.header, p.size, options), halfKeys = keysInHalf(p.header, p.size, options);
    const memory = shared
      ? new WebAssembly.Memory({ initial: Math.ceil((base + p.size) / PAGE) + 1, maximum: Math.ceil((base + p.size + bound + 2 * MiB) / PAGE) + 2, shared: true })
      : new WebAssembly.Memory({ initial: Math.ceil((base + p.size) / PAGE) + 1 });
    const hash = crypto.createHash("sha256");
    let calls = 0;
    const kernels = () => new Proxy({}, { get: (_, name) => (...args: any[]) => { calls++; hash.update(`${String(name)}(${args.join(",")});`); return 0; } });
    const plan = planOf(p, { relaxed, kvStart: 16, outliers: 8 });
    const engine = createForward({ memory, base, size: p.size, kernels: { plain: empty, relaxed: relaxed ? empty : null, wide: false }, plan, halfKeys, wrap: kernels });
    const mark = (what: string) => hash.update(`|${what}|`);
    let pos = 0;
    // a prompt in blocks (the last needs logits, as generate() asks), then tokens one by one through two doublings
    // of the cache; then from position 0 again (a model with a state starts over there)
    for (const count of [16, 5, 1]) { mark(`block ${count} at ${pos}`); engine.forwardMany(Array.from({ length: count }, (_, i) => 3 + i), pos); pos += count; }
    for (; pos < 70; pos++) { mark(`token at ${pos}`); engine.forward(7, pos, pos % 3 !== 0); }
    for (pos = 0; pos < 3; pos++) { mark(`again at ${pos}`); engine.forward(9, pos, true); }
    mark(`footprint ${bound}, keys in half ${halfKeys}, the memory ${memory.buffer.byteLength}`);
    engine.release();
    found[`calls: ${JSON.stringify([p.header, p.form, p.dtype])}${relaxed ? "" : ", no relaxed SIMD"}, ${shared ? "shared" : "plain"}`] = `${hash.digest("hex").slice(0, 16)} (${calls} calls)`;
  }
}
console.log(JSON.stringify(found));
process.exit(0);
