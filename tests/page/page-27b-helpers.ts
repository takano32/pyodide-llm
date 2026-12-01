// T760: helpers and convert() split from tests/page/page-27b.ts.
// page-27b.ts (T233): Ternary Bonsai 2 27B on the page's forward pass (src/runtime/forward.js, the ternary kernels, the
// rotated basis, a 64-bit shared memory, software threads), in Node, for CI: the model is 7.66 GB as the ternary
// checkpoint, so the development machine runs none of this (tests/page/page_27b.sh has the stages and fetches the files).
//
//   node tests/page/page-27b.ts <out> compare <references> [--texts 0,1,2,3] [--broken <name>,...] [--weak <name>,...]
//                                                        [--expect-failure]
//                                                        [--threads 4] [--lines none | <logits>,<kl>,<kv>]
//   node tests/page/page-27b.ts <out> speed [--threads 1,2,4] [--positions 12] [--rounds 2]
//   node tests/page/page-27b.ts <out> memory [--threads 4]
//   node tests/page/page-27b.ts <out> write <prompt> [--tokens 1500] [--seed 1] [--threads 4]
//   node tests/page/page-27b.ts <out> long <references> [--context 8192] [--threads 4] [--lines none | <logits>,<kl>,<growth>] [--broken <name>,...]
//   node tests/page/page-27b.ts <out> convert <folder with config.json, the tokenizer and the GGUF> [--context 4096]
//   node tests/page/page-27b.ts <out> starts <text file> [--heads <ids or none>] [--positions 128] [--window <tokens>] [--threads 4]
//   node tests/page/page-27b.ts <out> chat [--heads <A's first token>,<the token put in front of it>] [--fidelity 24] [--format <id>] [--threads 4]
//
// <out>: what tests/page/page_27b.py convert (or tests/eval/perplexity_prepare.py) wrote, <out>.bin, <out>.tokenizer.bin and
// <out>.json (--wide: on a 64-bit memory whatever its size, as the 27B is). The engine gets the options the page's worker merges: the conversion's, then those of the list's entry
// (--entry <id>, hf-ternary-bonsai-2-27b where the list has it; --entry none: the conversion's alone).
//
// compare: what the review of T238 listed (TASKS.md, "T233 が比べること"). <references> is the work directory of
//   tests/reference/reference_27b.sh run with SAVE_LOGITS=<references>/saved: fork-<i>.ids (the fork's own ids of each text, and
//   the 16 tokens it wrote), f32/fork-<i>.single (the logits of the fork with float32 activations, a token at a time),
//   saved/engine-<i>-as-8-bits-round.{logits,keys,values} (the engine's NumPy forward pass with the activations rounded
//   as the ternary kernels round them: the run the page's path corresponds to). The ids go through forward.js one at a
//   time, on --threads threads. Then, for every text:
//     the keys and values of the layers that attend (keysAndValues) against the reference's, rounded to the type the
//       page keeps them in (float16 on a shared memory for this model: keysInHalf);
//     the logits against the float32 fork's: the largest difference, the KL of every position, the most likely token;
//     the 16 tokens the fork wrote: the most likely token after the prompt and after each of them.
//   The lines are LINES below. --broken: the engine broken on purpose in ways that need no other checkpoint (a sign of
//   the rotated basis the other way round, the embedding's rows not turned back), each on the first text: it must
//   fail. --weak: the same for errors smaller than what the rounding of the activations moves this comparison by (one
//   sign of the 17408 or of the 6144 values): what is seen of them is said, and it fails nothing.
//   --expect-failure: the checkpoint itself is a broken conversion (tests/page/page_27b.py --broken): it must fail.
// speed: tokens a second with each count of threads (the counts in turn, --rounds times, the median), the logits the
//   same to the bit with every count, a prompt in blocks (forwardMany) of 4 and 16 tokens and its last logits the same
//   to the bit, what is placed after the checkpoint against footprint(), and that no GPU is started (with why).
// memory: the whole context in blocks of 16, as a long prompt goes: what forward.js has placed after the checkpoint
//   at its end against footprint(), which the worker sizes the memory by, and the tokens a second on the way.
// write: the page's generate() (Python's loop, the sampling kernels, the entry's sampling and format) for a prompt:
//   how many tokens until it stops, how long, and the text (--entry hf-ternary-bonsai-2-27b-thinking: the entry that
//   thinks, its format and its sampling).
// long (the review of T233): a prompt past the 4096 positions the list's context is, through the page's way of a prompt
//   (forwardMany in blocks, a token with its logits where the reference has a row), against what the fork of llama.cpp
//   computes for the same ids (tests/reference/reference_27b.sh's `long` stage: <references>/fork-long.{ids,rows,logits} and
//   long.txt). --context 8192: the checkpoint's header says that many positions (the 4 bytes of it are all that differs
//   between the contexts of a ternary checkpoint, so the file made for 4096 serves: the memory is sized by that header
//   and the engine reads it from there, as it would from a file converted with max_seq_len 8192). What it says: the
//   difference of the logits row by row (the largest, the KL, the most likely token) in bands of positions, and
//   whether it grows past the floor of the first rows (under 128 positions: the rounding of the activations, the
//   fork's own batch path and the keys in float16, which no context length touches), the 16 tokens the fork wrote after
//   the prompt, the tokens a second by 500 positions, and what is placed after the checkpoint against footprint()
//   at that context. The lines: the largest difference of a row past 127 positions at most LOGITS or GROWTH times the
//   floor's largest, whichever is more; the KL likewise; a most likely token that differs only where the fork's own first
//   two are no more than twice the row's largest difference apart. --lines none: the numbers alone.
// starts (T364.2): the same text after each of some first tokens (--heads), a token at a time, the perplexity of
//   the text but its first token. --window (T633): the text in windows of that many tokens, each begun again after the
//   first token, as tests/runtime/start_check.ts measures (its windows of 512): a model too slow for start_check.ts's one thread.
// chat (T633): tests/runtime/chat_nll.py's two readings on the page's engine, for a model whose original does not fit a runner
//   in transformers (the 27B's float16 is 54 GB): A is the page's ids (the entry's BOS, the first token of its format,
//   then the format: [heads[0], ...the format's ids]), B the same with another token in front ([heads[1], ...A]).
//   1. fluency, on the 24 answers written by hand (tests/fixtures/chat-answers.jsonl) and the end of their turn
//   (<|im_end|>, the entry's last stop), in the form that answers at once: the mean nll of their tokens under A and B.
//   2. fidelity, on the model's own greedy answers of 40 tokens, both ways (AGENTS.md: an answer is likelier in the
//   context that wrote it, so each start writes and the other scores): the nll of A's answers and of B's answers under
//   each, KL(A || B) along each, how often the most likely token is the same. The entry's form (--entry ...-thinking:
//   the thinking form, and no fluency, as chat_nll.py). --fidelity N: N prompts, every other one of the 24 up to N
//   (both languages). --format <id>: the format of that entry of the list, the options another's (a made-up model).
// convert: the page's conversion (Pyodide, NumPy with 32-bit integers, the kernels' quantizer) of the GGUF into a
//   64-bit shared memory through a sink, as the worker's checkpointSink has it, by the conduct of a conversion answered
//   from the folder (T374.4, tests/lib/conducting.ts), the tensors fed 16 MiB at a time; the time (from the first of those on), the
//   megabytes a second, Pyodide's heap at the end, and the sha256 of the checkpoint (page_27b.sh holds it to the
//   native conversion's file).
import crypto from "node:crypto";
import fs from "node:fs";

import { softwareThread } from "../lib/helper-node.ts";
import { built, runtimeUrl } from "../tree.ts";
const { compileBlocks, compileKernels, createForward, footprint, keysInHalf, needsWide, weightsMemory } = await import(runtimeUrl("forward.js"));
const { BLOCK_TYPES } = await import(runtimeUrl("jobs.ts"));
import { converted, fromFolder, listed } from "../lib/conducting.ts";

const root = new URL("../../", import.meta.url).pathname;
const GiB = 2 ** 30, MiB = 2 ** 20;
// The lines of compare. Logits against the float32 fork: twice the step the rounding of the activations moves the
// engine's own NumPy forward pass by (the review of T238 saw 0.075 to 0.171 and a KL of 1.0e-3 at most, on three kinds
// of x86-64 and on arm64): 0.35 and 2e-3; the most likely token may be another only where the fork's own first two
// are closer than twice the largest difference. This line does not see an error as small as one sign of the 17408
// values (0.11), which is what the keys and values are for: against the engine's own run with the same rounding the
// noise is float32's order of sums and the rounding steps it tips, not the step itself. kv: the largest difference of
// a key or a value, as a part of the largest key or value of its layer (TASKS.md's T233 has what was measured).
const LINES = { logits: 0.35, kl: 2e-3, kv: 0.05 };
// The lines of long (the review of T233): not the fork with float32 activations (it widens every row it multiplies by,
// 9 seconds a token: 15 hours for 6,000) but the fork as it is, whose own batch and one-token paths are 0.1 apart: so the
// floor is measured in the same run, on the first rows, and what is looked for is growth with the position. A row
// past 127 positions may be as far as LOGITS, or GROWTH times the largest of the floor, whichever is more (KL likewise).
// The lines of the first comparison (0.35 and 2e-3: tests/page/page-27b.ts compare), which the long pass measured itself against in the
// review of T233: 42 rows to position 6001 of a text of 5,987 tokens, 0.055 to 0.186 over the likely tokens and a KL of 1.0e-3 at most
// (runs 36967190043, 36977437791 and 36980828635 print the same rows: the page's forward pass is deterministic, and equal on x86-64 and arm64 to four digits in the first comparison)
const LONG_LINES = { logits: 0.35, kl: 2e-3, growth: 2 };
// The long pass holds the largest difference of a row over the tokens the fork gives a probability of at least this (the T233 review:
// over all 248,320 tokens, one of 42 rows had a tail token of a probability of 4e-8 move 0.79 where the row's KL was 7e-6, and the
// 155 positions of the first comparison moved at most 0.19: the largest over a vocabulary has a tail; what no sampling reaches
// is not a logit anyone reads). The largest over all of them is told all the same
const LIKELY = 1e-6;
const FLOOR_BELOW = 128;
// the engine broken on purpose, by what the plan hands forward.js (a sign of the rotated basis: sign-<the width>-<the
// place, or all>) or by a kernel that does nothing (embedding: the rows of the embedding are not turned back)
const breakOf = (name: string) => {
  if (name === "embedding") return { what: "the embedding's rows not turned back", kernel: "unrotate" };
  // T364.2: a plan of llama.cpp's blocks (Underdog Saluki 27B) said wrong in ways no refusal catches
  const another = (kind: string) => { const names = Object.keys(BLOCK_TYPES); return names[(names.indexOf(kind) + 1) % names.length]; };
  if (name === "untiled") return { what: "the linear layers' output matrices read in the other order of the value heads", plan: (plan: any) => ({ ...plan, tiled: !plan.tiled }) };
  if (name === "codebooks") return { what: "the codebooks read a byte off",
    plan: (plan: any) => ({ ...plan, tensors: { ...plan.tensors, codebooks: { ...plan.tensors.codebooks, offset: plan.tensors.codebooks.offset - 1 } } }) };
  if (name === "embedding-kind") return { what: "the embedding's blocks taken for another type's",
    plan: (plan: any) => ({ ...plan, tensors: { ...plan.tensors, token_embedding_table: { ...plan.tensors.token_embedding_table, kind: another(plan.tensors.token_embedding_table.kind) } } }) };
  const layer = /^layer-(\w+)-(\d+)$/.exec(name);
  if (layer) return { what: `layer ${layer[2]} of ${layer[1]} taken for the type after its own`, plan: (plan: any) => {
    const stack = plan.tensors[layer[1]], at = Number(layer[2]);
    if (!stack?.layers?.[at]) throw new Error(`the plan has no layer ${at} of a stack ${layer[1]} with a kind to a layer`);
    return { ...plan, tensors: { ...plan.tensors, [layer[1]]: { ...stack, layers: stack.layers.map((one: any, l: number) => (l === at ? { ...one, kind: another(one.kind) } : one)) } } };
  } };
  const sign = /^sign-(\d+)-(\d+|all)$/.exec(name);
  if (!sign) throw new Error(`no break called ${name}: embedding, sign-<width>-<place | all>, or of a plan of blocks untiled, codebooks, embedding-kind, layer-<stack>-<layer>`);
  return { sign: [Number(sign[1]), sign[2] === "all" ? -1 : Number(sign[2])],
    what: sign[2] === "all" ? `every sign of the ${sign[1]} values the other way round` : `the sign at ${sign[2]} of the ${sign[1]} values the other way round` };
};

const spawn = (data: unknown) => new Promise((resolve) => {
  const worker = softwareThread(runtimeUrl("helper.ts"));  // (the sources' helper beside the sources' forward: tests/lib/helper-node.ts)
  worker.once("message", () => resolve({ terminate: () => worker.terminate() }));
  worker.postMessage(data);
});
const base4GiB = (bytes: number) => bytes > 4 * GiB;
/** whether this engine reads v128.load32_splat of an address above 4 GiB where it is (tests/kernels/ternary-check.ts's canary:
 * a module of a 64-bit memory it imports, splat(address) = lane 0 of v128.load32_splat) */
function splatsRight(again = false) {
  // asked again (after --no-liftoff), the module has a custom section the engine ignores: V8 keeps the compiled code of a
  // module by its bytes, and the same bytes would hand back the function Liftoff compiled for the first question (T233's
  // review: the second question got the right answer here only because a new 4 GiB memory had made the engine collect it)
  const canary = Uint8Array.from([0, 97, 115, 109, 1, 0, 0, 0, 1, 6, 1, 96, 1, 126, 1, 125, 2, 15, 1, 3, 101, 110, 118, 6, 109, 101, 109, 111, 114, 121, 2, 4, 1,
    3, 2, 1, 0, 7, 9, 1, 5, 115, 112, 108, 97, 116, 0, 0, 10, 13, 1, 11, 0, 32, 0, 253, 9, 2, 0, 253, 31, 0, 11, ...(again ? [0, 2, 1, 97] : [])]);
  const high = 4 * GiB + 2 * 65536, at = high + 4096;
  const memory = new WebAssembly.Memory({ initial: BigInt(Math.ceil((high + 4 * MiB) / 65536)), address: "i64" } as any);
  const splat = new WebAssembly.Instance(new WebAssembly.Module(canary), { env: { memory } }).exports.splat as (at: bigint) => number;
  const F = new Float32Array(memory.buffer);
  F[at / 4] = 1.5;
  F[(at - 2 ** 32) / 4] = 2.5;  // where an address that lost its upper 32 bits would read
  return splat(BigInt(at)) === 1.5;
}
const argmax = (row: ArrayLike<number>) => { let at = 0; for (let i = 1; i < row.length; i++) if (row[i] > row[at]) at = i; return at; };
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1];


async function convert(out: string, folder: string, context: number, pyodideWithEngine: (opts: { shared: boolean; wide: boolean }) => Promise<any>, blocks = false, dtype = "ternary") {
  const { pyodide: py } = await pyodideWithEngine({ shared: true, wide: true });
  const convert = py.pyimport("llama2_convert"), numpy = py.pyimport("llm");
  const quantizeRows = numpy.kernel_quantizer("simdkernel.so");
  const readers = convert.kernel_readers("simdkernel.so");  // the stored types on the kernels, as the page (T273: the two ternary ones)
  // (T426: said, as forgetting them changes no byte, only the speed)
  console.log(`pyodide: the converter reads on the kernels: ${readers ? [...readers].join(", ") : "nothing (the kernels did not load)"}`);
  // T374.4: by the conduct of a conversion, answered from the folder (tests/lib/conducting.ts) as the worker answers it from
  // huggingface.co: the GGUF's head in growing pieces, the original's config.json, its tokenizer (the conduct's
  // candidates) and its template, then the tensors, 16 MiB at a time as the worker's later parts are
  const { hf } = listed(folder), gguf = hf.weights, size = fs.statSync(`${folder}/${gguf}`).size;
  const into: Record<string, any> = {};
  const sink = {
    open(bytes: number, head: any, dtype: string, form: any) {
      const ints = head.toJs(), options = { dtype, ...form.toJs({ dict_converter: Object.fromEntries }) };
      head.destroy();
      form.destroy();
      // (a form with kinds of its own: Python counts the weights of the file's dtype, as worker/weights.ts asks it)
      const counted = options.kinds ? { weights: numpy.dtype_weights(py.toPy(ints), dtype, py.toPy(options)) } : {};
      const forwardOptions = { ...options, ...counted, int8: true, relaxed: true, halfKV: true, shared: true, outliers: 8, gpu: false };
      Object.assign(into, { dtype, kinds: options.kinds ? Object.keys(options.kinds).length : 0 });
      const after = footprint(ints, bytes, forwardOptions), wide = needsWide(bytes, after);
      Object.assign(into, weightsMemory(bytes, { shared: true, wide, after }), { bytes, wide, after, ints });
    },
    write(offset: number, array: any) {
      const view = array.getBuffer("u8");
      new Uint8Array(into.memory.buffer, into.base + offset, view.data.length).set(view.data);
      view.release();
    },
  };
  let began = 0, reading = 0;
  const answerer = fromFolder(folder, {
    part: 16 * MiB,
    // (the conversion is made by now and its sink opened; what came with the GGUF's head, at most 32 MiB of it, is converted already)
    starting() {
      console.log(`pyodide: ${gguf} (${size} bytes) to ${into.bytes} bytes of ${into.dtype} checkpoint${into.kinds ? ` (${into.kinds} rows kept in the file's blocks)` : ""}, header ${JSON.stringify(into.ints)}, on a ${into.wide ? "64" : "32"}-bit shared memory ` +
        `(footprint() counts ${(into.after / GiB).toFixed(3)} GiB after it); Pyodide's heap is ${(py._module.HEAPU8.length / MiB).toFixed(0)} MiB before the weights`);
      began = performance.now();
    },
    reading(ms: number) { reading += ms; },
  } as any);
  const conversion = converted(py, hf, { ...(blocks ? { dtype: "int8", blocks: true } : { dtype }), max_seq_len: context, sink, quantize_rows: quantizeRows, readers }, answerer);
  const seconds = (performance.now() - began) / 1000;
  console.log(`pyodide: converted in ${seconds.toFixed(0)} s (${(size / 1e6 / seconds).toFixed(1)} MB/s of the file, ${(reading / 1000).toFixed(0)} s of them reading it), ` +
    `Pyodide's heap is ${(py._module.HEAPU8.length / MiB).toFixed(0)} MiB at the end, the process's largest resident set ${(process.resourceUsage().maxRSS / 1024).toFixed(0)} MiB`);
  const hash = crypto.createHash("sha256");
  for (let offset = 0; offset < into.bytes; offset += 64 * MiB) {
    hash.update(new Uint8Array(into.memory.buffer, into.base + offset, Math.min(64 * MiB, into.bytes - offset)).slice());
  }
  const view = (conversion as any).tokenizer.getBuffer("u8");
  const vocabulary = crypto.createHash("sha256").update(view.data.slice()).digest("hex");
  view.release();
  const options = (conversion as any).options.toJs({ dict_converter: Object.fromEntries });
  console.log(`pyodide: sha256 of the checkpoint ${hash.digest("hex")}`);
  console.log(`pyodide: sha256 of tokenizer.bin ${vocabulary}`);
  if (out !== "-") fs.writeFileSync(`${out}.pyodide.json`, JSON.stringify({ ...options, template: undefined }));
}

export { root, GiB, MiB, LINES, LONG_LINES, LIKELY, FLOOR_BELOW, breakOf, spawn, base4GiB, splatsRight, argmax, median, convert, built, runtimeUrl, compileBlocks, compileKernels, createForward, footprint, keysInHalf, needsWide, weightsMemory, BLOCK_TYPES };
