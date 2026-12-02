// T760: speed, memory, long, starts, chat, write modes split from tests/page/page-27b.ts.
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
import { parentPort } from "node:worker_threads";
import { GiB, MiB, FLOOR_BELOW, spawn, createForward, footprint, runtimeUrl } from "./page-27b-helpers.ts";

export async function runModes({ job, size, say, breakOf, distance, argmax, median, LIKELY, failed, engineOf, cpu, base, header, forwardOptions, plan, memory, kernels, halfKeys, floats, vocab, logSoftmax, wide }: any) {
  if (job.mode === "speed") {
    const engine = engineOf(null), { positions, rounds } = job, counts = job.threads;
    const greedy = () => {
      const seen = [];
      let token = job.bos;
      const began = performance.now();
      for (let position = 0; position < positions; position++) {
        engine.forward(token, position, true);
        seen.push(engine.logits().slice());
        token = argmax(seen[position]);
      }
      return { seen, tokensPerSecond: positions * 1000 / (performance.now() - began) };
    };
    let reference: Float32Array[] | undefined;
    const times: Record<number, number[]> = Object.fromEntries(counts.map((n: number) => [n, []])), differ: number[] = [];
    for (let round = 0; round < rounds; round++) {
      for (const n of counts) {
        await engine.setThreads(n);
        const { seen, tokensPerSecond } = greedy();
        times[n].push(tokensPerSecond);
        reference ??= seen;
        if (!seen.every((row, i) => row.every((v: number, j: number) => Object.is(v, reference![i][j]))) && !differ.includes(n)) differ.push(n);
      }
    }
    const one = median(times[counts[0]]);
    say(`${cpu}, ${engine.backend}: ${differ.length ? `logits DIFFER with ${differ.join(", ")} threads — FAILED` : `logits the same to the bit with ${counts.join(", ")} threads`} ` +
      `(${positions} positions from the BOS, ${rounds} rounds); ` + counts.map((n: number) => `${n}: ${median(times[n]).toFixed(3)} tok/s (${(median(times[n]) / one).toFixed(2)}×)`).join(", "));
    failed ||= differ.length > 0;
    // the same text as a prompt in blocks, then the last token with its logits
    const text = [job.bos, ...reference!.slice(0, -1).map(argmax)];
    const blocks = [];
    for (const n of counts) {
      await engine.setThreads(n);
      for (const k of [4, 16]) {
        const began = performance.now();
        for (let at = 0; at < positions - 1; at += k) engine.forwardMany(text.slice(at, Math.min(at + k, positions - 1)), at);
        const tokensPerSecond = (positions - 1) * 1000 / (performance.now() - began);
        engine.forward(text[positions - 1], positions - 1, true);
        const same = engine.logits().every((v: number, j: number) => Object.is(v, reference![positions - 1][j]));
        blocks.push(`${n} thread(s), blocks of ${k}: ${tokensPerSecond.toFixed(3)} tok/s${same ? "" : " and the last logits DIFFER — FAILED"}`);
        failed ||= !same;
      }
    }
    say(`a prompt of ${positions - 1} tokens in blocks, the last logits the same to the bit as a token at a time: ${blocks.join("; ")}`);
    const placed = engine.memoryBytes() - base - size, bound = footprint(header, size, forwardOptions);
    say(`after the checkpoint at position ${positions}: ${(placed / MiB).toFixed(1)} MiB placed, footprint() counts ${(bound / MiB).toFixed(1)} MiB for the whole context of ${plan.seq_len}`);
    // T364.2 (--prompts 40,256): a prompt of so many tokens as the page hands one over (blocks of 16, no logits) on the most threads
    for (const length of job.prompts) {
      await engine.setThreads(counts.at(-1));
      const began = performance.now();
      for (let at = 0; at < length; at += 16) engine.forwardMany(Array.from({ length: Math.min(16, length - at) }, (_, i) => 1000 + (at + i) % 1000), at);
      const seconds = (performance.now() - began) / 1000;
      say(`${cpu}: a prompt of ${length} tokens in blocks of 16 on ${engine.threads} threads: ${seconds.toFixed(1)} s (${(length / seconds).toFixed(2)} tok/s)`);
    }
    engine.stopThreads();
    await engine.release();
    if (plan.own_kinds) {
      // T364.2: the tile of the signed dot product (arm64's relaxed SIMD) and the tile every engine has, on the model's
      // own rows: the same text as a prompt in blocks with each, the last logits the same to the bit
      for (const signed of [false, true]) {
        let tried;
        try { tried = engineOf(null, { trying: { signed } }); } catch (error) { say(`the tile of the signed dot product ${signed ? "asked for" : "left out"}: ${error instanceof Error ? error.message : String(error)}`); continue; }
        await tried.setThreads(counts.at(-1));
        for (let at = 0; at < positions - 1; at += 16) tried.forwardMany(text.slice(at, Math.min(at + 16, positions - 1)), at);
        tried.forward(text[positions - 1], positions - 1, true);
        const same = tried.logits().every((v: number, j: number) => Object.is(v, reference![positions - 1][j]));
        say(`a prompt in blocks ${signed ? "with" : "without"} the tile of the signed dot product (${tried.backend}): the last logits ${same ? "the same to the bit" : `DIFFER${signed ? " (as they must where this engine's relaxed dot product takes one side for unsigned: x86-64)" : " — FAILED"}`}`);
        if (!signed) failed ||= !same;
        tried.stopThreads();
        await tried.release();
      }
    }
    // a browser with WebGPU: the page's worker hands forward.js the GPU's worker. T588: since T271.1 took away the last gate
    // (the rotated basis: the 27B's shape) and T547 read llama.cpp's blocks on the GPU (Saluki's) such a model goes to it: its
    // worker is started once (a stand-in that answers nothing here: what forward.js does after is gpu-check's)
    let spawned = 0;
    const withGpu = createForward({ memory, base, size, kernels, plan, spawn, halfKeys,
      gpu: () => { spawned++; return { postMessage() {}, set onmessage(_handler: any) {}, set onerror(_handler: any) {}, terminate() {} }; } });
    const status = await Promise.race([withGpu.gpu, new Promise((resolve) => setTimeout(() => resolve("no answer in 3 s"), 3000))]);
    say(`with a GPU offered: its worker was started ${spawned} time(s)${spawned === 1 ? "" : " — FAILED (once, where it is offered)"}; the status line: ${JSON.stringify(withGpu.gpuStatus ?? status)}`);
    failed ||= spawned !== 1;
    await withGpu.release();
  }
  if (job.mode === "memory") {
    const engine = engineOf(null), seqLen = plan.seq_len, bound = footprint(header, size, forwardOptions);
    await engine.setThreads(job.threads[0]);
    let began = performance.now(), last = 0;
    const every = Math.max(256, seqLen >> 4);
    for (let at = 0; at < seqLen; at += 16) {
      // (some text: the tokens 1000 to 1999 in turn; forwardMany makes no logits)
      engine.forwardMany(Array.from({ length: Math.min(16, seqLen - at) }, (_, i) => 1000 + (at + i) % 1000), at);
      const done = Math.min(at + 16, seqLen);
      if (done - last >= every || done === seqLen) {
        const now = performance.now();
        say(`positions ${last} to ${done}: ${((done - last) * 1000 / (now - began)).toFixed(2)} tok/s in blocks of 16 on ${engine.threads} threads, ` +
          `${((engine.memoryBytes() - base - size) / MiB).toFixed(1)} MiB after the checkpoint`);
        [began, last] = [now, done];
      }
    }
    const placed = engine.memoryBytes() - base - size;
    // above what was placed, and by little (tests/runtime/forward-check.ts's line: a few percent and the megabytes of alignment)
    const close = placed <= bound && bound - placed <= 0.05 * bound + 6 * MiB;
    say(`${cpu}: at the end of the context of ${seqLen}: ${(placed / MiB).toFixed(1)} MiB placed after the checkpoint, footprint() counts ${(bound / MiB).toFixed(1)} MiB` +
      `${close ? "" : " — FAILED"}; in all ${((base + size + placed) / GiB).toFixed(3)} GiB`);
    failed ||= !close;
    engine.stopThreads();
    await engine.release();
  }
  if (job.mode === "long") {
    const { references, lines } = job, { prompt, wrote, rows } = job.long, seqLen = plan.seq_len;
    // the fork's rows: those of the prompt's positions listed in fork-long.rows, then one for each token it wrote but the last
    // (decoded one at a time): a fork that ran out of time wrote fewer than the list says
    const kept = floats(`${references}/fork-long.logits`);
    const positions = [...rows, ...Array.from({ length: Math.max(0, wrote.length - 1) }, (_, i) => prompt.length + i)];
    const have = Math.min(positions.length, Math.floor(kept.length / vocab));
    const wanted = new Set(positions.slice(0, have)), stop = Math.max(...wanted) + 1;
    const ids = [...prompt, ...wrote.slice(0, -1)];
    if (stop > seqLen) throw new Error(`the fork's rows go to position ${stop - 1}, the engine's context is ${seqLen} positions: --context ${stop} or more`);
    let limits: { floorWorst: number; floorKl: number; worst: number; kl: number } | null = null;  // (the right engine's lines, which a broken one is held to)
    for (const name of [null, ...job.broken]) {
      const engine = engineOf(name ? breakOf(name) : null);
      await engine.setThreads(job.threads[0]);
      const label = name ? `broken (${breakOf(name).what})` : "the page's forward pass";
      const got = new Map(), bands = [];
      const began = performance.now();
      let bandBegan = began, bandFrom = 0;
      for (let at = 0; at < stop;) {
        if (wanted.has(at)) {
          engine.forward(ids[at], at, true);
          got.set(at, engine.logits().slice());
          at += 1;
        } else {
          // (a run of positions the reference has no row for: a prompt in blocks, as the page's generate() hands one over)
          let next = at;
          while (next < stop && !wanted.has(next)) next++;
          engine.forwardMany(ids.slice(at, next), at);
          at = next;
        }
        if (at - bandFrom >= 500 || at === stop) {
          const now = performance.now();
          bands.push({ from: bandFrom, to: at, rate: (at - bandFrom) * 1000 / (now - bandBegan) });
          if (!name) say(`positions ${bandFrom} to ${at}: ${bands.at(-1)!.rate.toFixed(2)} tok/s on ${engine.threads} threads, ${((engine.memoryBytes() - base - size) / MiB).toFixed(0)} MiB after the checkpoint`);
          [bandBegan, bandFrom] = [now, at];
        }
      }
      const seconds = (performance.now() - began) / 1000;
      // the rows, one by one, against the fork's
      const found: Array<{ position: number; worst: number; likely: number; kl: number; same: boolean; gap: number; token: number; ours: number; theirs: number; probability: number }> = [];
      for (let k = 0; k < have; k++) {
        const position = positions[k], d = distance([got.get(position)], kept.subarray(k * vocab, (k + 1) * vocab));
        found.push({ position, worst: d.worst, likely: d.likely, kl: d.klWorst, same: d.same === 1, gap: d.gaps[0]?.gap, token: d.token, ours: d.ours, theirs: d.theirs, probability: d.probability });
      }
      const band = (from: number, to: number) => found.filter(({ position }) => position >= from && position < to);
      const tell = (list: typeof found) => list.length ? `${list.length} rows, largest difference ${Math.max(...list.map((r) => r.worst)).toFixed(4)}, KL ${Math.max(...list.map((r) => r.kl)).toExponential(2)} at most, ` +
        `the same most likely token at ${list.filter((r) => r.same).length}` : "no rows";
      const edges = [FLOOR_BELOW, 1024, 2048, 4096, Infinity];
      say(`${label}: ${stop} positions in ${seconds.toFixed(0)} s (${(stop / seconds).toFixed(2)} tok/s, ${cpu}), ${engine.backend}`);
      if (!name) say(`${label}: by band of positions (the first, under ${FLOOR_BELOW}, is the floor): ` + edges.map((to, i) => {
        const from = i ? edges[i - 1] : 0;
        return `${from} to ${to === Infinity ? "the end" : to}: ${tell(band(from, to))}`;
      }).join("; "));
      say(`${label}: the rows (the largest difference over the tokens the fork gives a probability of ${LIKELY} or more / over all, KL): ` +
        found.map((r) => `${r.position}: ${r.likely.toFixed(3)}/${r.worst.toFixed(3)}/${r.kl.toExponential(1)}${r.same ? "" : " (another most likely token)"}`).join(", "));
      say(`${label}: the five rows furthest from the fork's: ` + [...found].sort((x, y) => y.worst - x.worst).slice(0, 5)
        .map((r) => `${r.position}: ${r.worst.toFixed(3)} at token ${r.token} (the fork's ${r.theirs.toFixed(2)}, the page's ${r.ours.toFixed(2)}, a probability of ${r.probability.toExponential(0)})`).join("; "));
      // what is looked for: a difference that grows with the position, past the floor the first rows measure. A broken engine is
      // held to the lines of the right one (its own first rows are as wrong as the rest): every row of it is looked at
      const floor = band(0, FLOOR_BELOW), past = found.filter(({ position }) => position >= FLOOR_BELOW);
      const reasons = [];
      if (lines) {
        if (!name) {
          const floorWorst = Math.max(0, ...floor.map((r) => r.likely)), floorKl = Math.max(0, ...floor.map((r) => r.kl));
          limits = { floorWorst, floorKl, worst: Math.max(lines.logits, lines.growth * floorWorst), kl: Math.max(lines.kl, lines.growth * floorKl) };
          say(`${label}: the floor (under ${FLOOR_BELOW} positions) is ${floorWorst.toFixed(4)} and KL ${floorKl.toExponential(2)}; the lines past it: ${limits.worst.toFixed(4)} and ${limits.kl.toExponential(2)}`);
        }
        for (const r of name ? found : past) {
          if (r.likely > limits!.worst) reasons.push(`position ${r.position}: ${r.likely.toFixed(4)} from the fork's over the tokens it gives a probability, past ${limits!.worst.toFixed(4)}`);
          if (r.kl > limits!.kl) reasons.push(`position ${r.position}: KL ${r.kl.toExponential(2)}, past ${limits!.kl.toExponential(2)}`);
          if (!r.same && r.gap > 2 * r.likely) reasons.push(`position ${r.position}: another most likely token where the fork's first two are ${r.gap.toFixed(4)} apart (more than twice ${r.likely.toFixed(4)})`);
        }
      }
      const greedy = wrote.map((token: number, i: number) => (got.has(prompt.length - 1 + i) ? argmax(got.get(prompt.length - 1 + i)) === token : null));
      say(`${label}: greedy: ${greedy.filter((same: boolean | null) => same).length} of the ${greedy.filter((same: boolean | null) => same !== null).length} tokens the fork wrote after the prompt are the most likely ones after it`);
      const mustFail = Boolean(name);
      if (!lines) say(`${label}: no lines asked for`);
      else if (mustFail) say(`${label}: ${reasons.length ? `caught (${reasons.length} rows): ${reasons[0]}` : "NOT CAUGHT — FAILED"}`);
      else say(`${label}: ${reasons.length ? `FAILED: ${reasons.slice(0, 6).join("; ")}` : "ok: no row past the floor's lines"}`);
      failed ||= Boolean(lines) && (mustFail ? !reasons.length : reasons.length > 0);
      if (!name) {
        const placed = engine.memoryBytes() - base - size, bound = footprint(header, size, forwardOptions);
        // footprint() counts the whole context: the cache has grown to it only once a position past half of it was reached (it
        // doubles from 256; a pass of 600 positions of 8192 holds a cache of 1024 and is judged only to be under the bound)
        const whole = stop > seqLen / 2;
        const close = placed <= bound && (!whole || bound - placed <= 0.05 * bound + 6 * MiB);
        say(`${label}: after ${stop} positions of a context of ${seqLen}: ${(placed / MiB).toFixed(1)} MiB placed after the checkpoint, footprint() counts ${(bound / MiB).toFixed(1)} MiB${whole ? "" : " (the run ended before the cache's last doubling: held under it only)"}${close ? "" : " — FAILED"}; ` +
          `in all ${((base + size + placed) / GiB).toFixed(3)} GiB`);
        failed ||= !close;
      }
      engine.stopThreads();
      await engine.release();
    }
  }
  if (job.mode === "starts") {
    // the same text after each first token: the mean of -log p of every token of the text but its first (which a run with
    // no token before it cannot predict), and of the second half of them alone
    const told: Array<{ head: string; perplexity: number }> = [];
    for (const { head, ids: all } of job.starts) {
      const engine = engineOf(null), lead = all.length - job.text.tokens, text = all.slice(lead);
      await engine.setThreads(job.threads[0]);
      const surprise: number[] = [], began = performance.now();
      // (T633: windows of job.window tokens, of 64 at least as start_check.ts's, each from position 0 after the head again)
      for (let from = 0; from < text.length; from += job.window) {
        const window = text.slice(from, from + job.window);
        if (window.length < 64 && from > 0) break;
        const ids = [...all.slice(0, lead), ...window];
        for (let position = 0; position < ids.length - 1; position++) {
          engine.forward(ids[position], position, true);
          if (position >= lead) surprise.push(-logSoftmax(engine.logits())[ids[position + 1]]);
        }
      }
      const mean = (list: number[]) => list.reduce((sum: number, value: number) => sum + value, 0) / list.length, late = surprise.slice(surprise.length >> 1);
      say(`${job.text.file}, ${job.text.tokens} tokens${job.window < job.text.tokens ? ` in windows of ${job.window}` : ""} after ${head === "none" ? "no token" : `token ${head}`}: ${mean(surprise).toFixed(4)} nats a token over ${surprise.length} ` +
        `(a perplexity of ${Math.exp(mean(surprise)).toFixed(3)}), ${mean(late).toFixed(4)} over the last ${late.length} (${Math.exp(mean(late)).toFixed(3)}); ` +
        `${((performance.now() - began) / 1000).toFixed(0)} s on ${engine.threads} threads, ${cpu}`);
      told.push({ head, perplexity: Math.exp(mean(surprise)) });
      engine.stopThreads();
      await engine.release();
    }
    say(`${job.text.file}: ` + told.slice(1).map(({ head, perplexity }) => `after ${head === "none" ? "no token" : `token ${head}`} the perplexity is ${((perplexity / told[0].perplexity - 1) * 100).toFixed(2)}% from that after ${told[0].head}`).join("; "));
  }
  if (job.mode === "chat") {
    const engine = engineOf(null);
    await engine.setThreads(job.threads[0]);
    const began = performance.now();
    let forwards = 0;
    /** the log probabilities of the next token at every position of answer after prefix (from position 0) */
    const scored = (prefix: number[], answer: number[]) => {
      const ids = [...prefix, ...answer], rows: Float64Array[] = [];
      for (let position = 0; position < ids.length - 1; position++) {
        engine.forward(ids[position], position, true);
        forwards += 1;
        if (position >= prefix.length - 1) rows.push(logSoftmax(engine.logits()));
      }
      return rows;
    };
    /** the greedy answer of job.tokens tokens after prefix, and the log probabilities it was drawn from */
    const greedy = (prefix: number[]) => {
      const written: number[] = [], rows: Float64Array[] = [];
      for (let position = 0; position < prefix.length - 1; position++) { engine.forward(prefix[position], position, false); forwards += 1; }
      let token = prefix[prefix.length - 1];
      for (let position = prefix.length - 1; written.length < job.tokens; position++) {
        engine.forward(token, position, true);
        forwards += 1;
        const row = logSoftmax(engine.logits());
        rows.push(row);
        token = argmax(row);
        written.push(token);
        if (job.stops.includes(token)) break;
      }
      return { written, rows };
    };
    const nll = (rows: Float64Array[], answer: number[]) => answer.reduce((sum: number, token: number, i: number) => sum - rows[i][token], 0);
    const kl = (a: Float64Array, b: Float64Array) => { let sum = 0; for (let i = 0; i < a.length; i++) sum += Math.exp(a[i]) * (a[i] - b[i]); return sum; };
    const mean = (list: number[]) => list.reduce((sum: number, value: number) => sum + value, 0) / list.length;
    const error = (list: number[]) => { const m = mean(list); return Math.sqrt(list.reduce((sum: number, value: number) => sum + (value - m) ** 2, 0) / (list.length - 1) / list.length); };
    const A = (head: number[]) => head, B = (head: number[]) => [job.other, ...head];
    say(`chat: A begins with ${job.first} and the format of ${job.form}${job.thinking ? " (thinking)" : ""}, B puts ${job.other} in front of it; the end of a turn ${job.end}; ${engine.threads} threads, ${cpu}`);
    // 1. fluency
    const rows = job.fluency.map(({ language, head, answer }: { language: string; head: number[]; answer: number[] }) => ({ language, tokens: answer.length, A: nll(scored(A(head), answer), answer), B: nll(scored(B(head), answer), answer) }));
    for (const language of rows.length ? ["ja", "en", null] : []) {
      const part = rows.filter((row: any) => language === null || row.language === language), tokens = part.reduce((sum: number, row: any) => sum + row.tokens, 0);
      const a = part.reduce((sum: number, row: any) => sum + row.A, 0) / tokens, b = part.reduce((sum: number, row: any) => sum + row.B, 0) / tokens;
      const differences = part.map((row: any) => (row.B - row.A) / row.tokens);
      say(`chat: fluency, ${language ?? "all"} (${part.length} answers written by hand, ${tokens} tokens): nll A ${a.toFixed(4)}, B ${b.toFixed(4)} (B - A ${(b - a).toFixed(4)}, ` +
        `perplexity ${((Math.exp(b - a) - 1) * 100).toFixed(2)}%); B is worse on ${differences.filter((d: number) => d > 0).length} of ${part.length}; a pair's B - A ` +
        `${mean(differences).toFixed(4)}, standard error ${error(differences).toFixed(4)}`);
    }
    // 2. fidelity, both ways
    const own: Record<"A" | "B", any[]> = { A: [], B: [] };
    for (const { language, head } of job.fidelity) {
      for (const [writer, , from, to] of [["A", "B", A, B], ["B", "A", B, A]] as Array<["A" | "B", string, (h: number[]) => number[], (h: number[]) => number[]]>) {
        const { written, rows: theirs } = greedy(from(head)), ours = scored(to(head), written);
        const [a, b] = writer === "A" ? [theirs, ours] : [ours, theirs];
        own[writer].push({ language, tokens: written.length, A: nll(a, written) / written.length, B: nll(b, written) / written.length,
          kl: mean(a.map((row, i) => kl(row, b[i]))), top1: mean(a.map((row, i) => (argmax(row) === argmax(b[i]) ? 1 : 0))) });
      }
    }
    for (const writer of (job.fidelity.length ? ["A", "B"] : []) as Array<"A" | "B">) {
      const part = own[writer];
      say(`chat: fidelity, ${job.thinking ? "thinking" : "at once"}, ${writer}'s own greedy answers (${part.length} prompts, ${job.tokens} tokens at most): nll under A ${mean(part.map((r: any) => r.A)).toFixed(4)}, ` +
        `under B ${mean(part.map((r: any) => r.B)).toFixed(4)} (worse under B on ${part.filter((r: any) => r.B > r.A).length} of ${part.length}); KL(A || B) ${mean(part.map((r: any) => r.kl)).toFixed(4)} nats a token ` +
        `(standard error ${error(part.map((r: any) => r.kl)).toFixed(4)}); the most likely token the same at ${(mean(part.map((r: any) => r.top1)) * 100).toFixed(1)}% of the positions`);
    }
    if (job.fidelity.length) {
      const both = [...own.A, ...own.B];
      say(`chat: fidelity, ${job.thinking ? "thinking" : "at once"}, both starts' answers (${both.length}): nll under A ${mean(both.map((r: any) => r.A)).toFixed(4)}, under B ${mean(both.map((r: any) => r.B)).toFixed(4)} ` +
        `(B - A ${(mean(both.map((r: any) => r.B)) - mean(both.map((r: any) => r.A))).toFixed(4)}, a pair's standard error ${error(both.map((r: any) => r.B - r.A)).toFixed(4)})`);
    }
    say(`chat: ${forwards} tokens in ${((performance.now() - began) / 1000).toFixed(0)} s`);
    engine.stopThreads();
    await engine.release();
  }
  if (job.mode === "write") {
    const { pyodideWithEngine } = await import("../lib/engine.ts");
    const { external } = await import(runtimeUrl("forward.js"));
    const { pyodide: py } = await pyodideWithEngine({ shared: true, wide });
    py.FS.writeFile("tokenizer.bin", job.tokenizer);
    const live = external({ memory, base, size, kernels, spawn, halfKeys });
    py.globals.set("OUTSIDE", live);
    py.globals.set("OPTIONS", py.toPy(job.options));
    py.runPython(`from llm import Llama\nllama = Llama(None, open("tokenizer.bin", "rb").read(), kernels="simdkernel.so", backend=OUTSIDE, **OPTIONS)`);
    await live.engine.setThreads(job.threads[0]);
    const { sampling } = job;
    py.globals.set("PROMPT", job.text);
    // (the entry's sampling as the page hands it over: top_k, min_p and presence_penalty too where it has them, T274)
    const { steps: _, ...settings } = sampling;
    py.globals.set("SETTINGS", py.toPy({ ...settings, steps: job.tokens, seed: job.seed }));
    say(`${job.entry}: writing with ${JSON.stringify(sampling)} and the seed ${job.seed}, ${live.engine.threads} threads, at most ${job.tokens} positions, the format ${JSON.stringify(job.template)}`);
    const began = performance.now();
    const text = py.runPython(`"".join(llama.generate(PROMPT, echo=False, **SETTINGS))`);
    const seconds = (performance.now() - began) / 1000;
    const stats = py.runPython("llama.stats").toJs({ dict_converter: Object.fromEntries });
    const closed = text.indexOf("</think>");
    py.globals.set("THOUGHT", text.slice(0, Math.max(closed, 0)));
    const thought = py.runPython("len(llama.tokenizer.encode(THOUGHT, llama.specials))");
    say(`${JSON.stringify(job.prompt)}${job.thinking ? " (thinking)" : ""}: ${seconds.toFixed(0)} s, ${JSON.stringify(stats)}, ${cpu}; ` +
      (job.thinking ? (closed < 0 ? "the thought did not end; " : `the thought ended after ${thought} tokens (${closed} characters); `) : "") + `it wrote ${JSON.stringify(text)}`);
    await live.engine.release();
  }
  parentPort!.postMessage({ failed });
  return failed;
}
