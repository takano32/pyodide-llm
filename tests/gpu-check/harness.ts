// T769: GPU harness main model loop (split from harness.js).
declare const STEPS: string[];
declare const NAN_ROUNDS: { models: string | string[]; weights: boolean };
declare const compileKernels: any;
declare const compileBlocks: any;
declare const createForward: any;
declare const weightsMemory: any;
declare const footprint: any;
declare const external: any;
declare const gpuOnlyWeights: any;
declare const gpuOnlyPlan: any;
declare const layerWeightsOf: any;
declare const tableHole: any;
declare const placer: any;
declare const ringPositions: any;
declare const GPU_DONE: number;
declare const GPU_FAILED: number;
declare const GPU_BEAT: number;
declare const GPU_WANTED: number;
declare function fetched(url: string): Promise<Uint8Array>;
declare function streamed(url: string, put: (at: number, chunk: Uint8Array) => unknown): Promise<number>;
declare function b64(floats: ArrayBufferView): string;
declare function openGpu(): Worker;
declare let ownSerial: number;
declare let refusals: number;
declare const wgsl: any;
declare const adapter: GPUAdapter | null;
declare function formsOf(own: string | null | boolean): string[];
declare function tokenFormsOf(ternary: boolean, rotated: boolean): string[];
declare const tokenAttentions: string[];
declare function quantizerProbe(): Promise<any>;
declare function progress(text: string): void;
try {
  const narrow = compileKernels(await fetched("/built/simdkernel_shared.wasm"), await fetched("/built/simdkernel_relaxed_shared.wasm"));
  const quantizers = await quantizerProbe().catch((error: unknown) => ({ error: String((error as Error)?.stack ?? error) }));
  // (T645: posted before the models and each model's result as it is through, so that a run stopped at its limit still
  // has the verdicts of the models before; the last message says the harness got to its end)
  postMessage({ forms: formsOf(false), quantizers });
  const all = await (await fetch("/cases.json")).json();
  for (const [index, c] of all.entries()) {
    const caseBegan = performance.now();
    progress(`${c.id} (${index + 1} of ${all.length}) begun`);
    // (T634.3: a binary model is multiplied by ternary's shaders, its bits gone up as their codes)
    const plan = c.plan, ternary = c.dtype === "ternary" || c.dtype === "binary";
    // (T547.2.3: a model with Q4_K blocks among its matrices: its own tiles; T547.2.4: and the steps of DP4A alone)
    // (T547.3.1: a stack's layers among them)
    // (T547.3.3: of any type of llama.cpp's blocks the GPU reads)
    const shaders = ternary ? "ternary" : Object.values(c.options.kinds ?? {}).flat().some((kind: unknown) => wgsl.BLOCK_PACKINGS.includes(kind)) ? "blocks" : null;
    const forms = formsOf(shaders), tokenForms = tokenFormsOf(ternary, Boolean(plan.rotated)).filter((name: string) => shaders !== "blocks" || name.startsWith("DP4A"));
    // T209: what a third of a table is in bytes on the GPU (T232: a ternary weight is a quarter of a byte)
    // (T547.3.6: a table's rows in its packing's bytes, llama.cpp's blocks' too: the classifier in three pieces, and no
    // piece of the embedding smaller than the 64 rows a piece starts at a multiple of)
    const rowBytesOf = (kind: string) => (wgsl.BLOCK_PACKINGS.includes(kind) ? (plan.dim / 256) * wgsl.SUPERBLOCKS[kind].bytes : ternary ? plan.dim / 4 : plan.dim);
    const kinds = c.options.kinds ?? {}, embeddingKind = kinds.token_embedding_table, classifierKind = kinds.wcls ?? embeddingKind;
    const tablePieceBytes = Math.max(Math.ceil((plan.vocab_size * rowBytesOf(classifierKind)) / 3), 64 * rowBytesOf(embeddingKind));
    for (const name of Object.keys(plan.derived)) plan.derived[name] = Uint8Array.from(atob(plan.derived[name]), (ch) => ch.charCodeAt(0));
    // T334.5: a table every layer reads a row of (a Gemma 4's) out of the memory, as the page holds it where it can
    // (forward.ts's tableHole() and Apart): the rest packed without it, a tensor at place(its offset), the table's rows
    // read from a buffer of its own (rows), and the checkpoint streamed into the two as it comes: the real E2B's 5.2 GB
    // whole beside its memory and its copy of fetch() did not fit a runner of 16 GB. The checkpoint whole (checkpoint)
    // is then not here: only the GPU alone reads it (direct(), below), which takes no such model
    const size = c.size, tokens = c.reference.tokens, n = tokens.length - 1, hole = tableHole(plan.tensors);
    const stored = hole ? size - (hole[1] - hole[0]) : size, table = hole && new Uint8Array(hole[1] - hole[0]);
    const checkpoint = hole ? null : await fetched(c.checkpoint);
    // (T334.3: the tensors where the checkpoint has them, which the GPU alone's plan places itself: external())
    const unmoved = plan.tensors;
    if (hole) {
      const place = placer([hole]), moved = (t: any) => ({ ...t, offset: place(t.offset), ...(t.scales ? { scales: place(t.scales) } : {}) });
      plan.tensors = Object.fromEntries(Object.entries(plan.tensors).map(([name, t]: [string, any]) => [name, { ...moved(t), ...(t.layers ? { layers: t.layers.map(moved) } : {}) }]));
    }
    // T155: a 64-bit memory (c.wide) with its kernels, the checkpoint 4 GiB up as threads-check's --high puts it
    const high = c.wide ? 2 ** 32 : 0;
    const built = c.wide ? compileKernels(await fetched("/built/simdkernel_shared64.wasm"), await fetched("/built/simdkernel_relaxed_shared64.wasm"), true) : narrow;
    // (T547.2.3: and the kernels of llama.cpp's blocks for a model with rows of them, which its CPU's side multiplies by)
    const kernels = shaders === "blocks" ? { ...built, blocks: compileBlocks(await fetched("/built/blockkernel_shared.wasm"), await fetched("/built/blockkernel_relaxed_shared.wasm")) } : built;
    const after = footprint(c.reference.header, size, { dtype: c.dtype, halfKV: true, shared: true, gpu: true, head_dim: c.headDim, arch: c.arch });
    const { memory, base: low } = weightsMemory(stored + high, { shared: true, wide: Boolean(c.wide), after });
    const base = low + high;
    if (hole) {
      await streamed(c.checkpoint, (at: number, chunk: Uint8Array) => {
        for (let i = 0; i < chunk.length;) {
          const p = at + i, inTable = p >= hole[0] && p < hole[1], k = Math.min(chunk.length - i, (p < hole[0] ? hole[0] : inTable ? hole[1] : size) - p);
          if (inTable) table.set(chunk.subarray(i, i + k), p - hole[0]);
          else new Uint8Array(memory.buffer, base + (p < hole[0] ? p : p - table.length), k).set(chunk.subarray(i, i + k));
          i += k;
        }
      });
    } else {
      new Uint8Array(memory.buffer, base, size).set(checkpoint!);
    }
    // (the table's rows by their offsets in the checkpoint, which the plan leaves them: forward.ts's external())
    const rows = hole ? (offset: number, bytes: number, to: number) => new Uint8Array(memory.buffer, to, bytes).set(table.subarray(offset - hole[0], offset - hole[0] + bytes)) : undefined;
    const forwardOf = (more: Record<string, any>) => createForward({ memory, base, size: stored, kernels, plan, rows, ...more });
    // T148: SwiftShader and lavapipe are fallback adapters, which the page refuses: the tests take them (fallback),
    // and give the GPU every block it can take (always: a fallback adapter is far slower than the CPU). T155: the
    // case's own (the pieces of its matrices)
    const TESTS = { fallback: true, always: true, ...c.force };
    // T241's review: whether this browser puts a NaN in this model's rows and values (NAN_ROUNDS; models.ts says why)
    const nan = NAN_ROUNDS.models === "all" || (NAN_ROUNDS.models === "made-up" ? c.id.startsWith("synthetic") : NAN_ROUNDS.models.includes(c.id));
    // the seconds the NaN rounds take in this model's runs (the log's "seconds of the NaN rounds of <model>"): rows and
    // values (T241), the NaN-logits round (T219), the block through forward.js (T243), the weights (T241)
    const nanSeconds = { rows: 0, values: 0, logits: 0, block: 0, weights: 0 };
    const timed = <T>(round: keyof typeof nanSeconds, fn: () => T): T => {
      const began = performance.now();
      try {
        return fn();
      } finally {
        nanSeconds[round] += (performance.now() - began) / 1000;
      }
    };
    // T152: the steps of a generation (see the head of steps.ts), where the GPU took them
    const generation = (engine: any) => {
      // (T152's review: and the most this adapter binds, which a classifier may pass, Llama 3.2 1B's 262.7 MB on lavapipe's 128 MiB)
      if (!engine.tokenBlock) return { why: engine.gpuTokensWhyNot ?? "the GPU took no steps", planned: engine.gpuTokensPlanned,
        binds: Math.min(adapter!.limits.maxStorageBufferBindingSize, adapter!.limits.maxBufferSize) };
      const greedy = c.reference.greedy, history = (ids: number[]) => [...tokens, ...ids];
      // T545.2: a model whose layers keep a state from token to token (an LFM2's) goes on only from the position after
      // the last it computed (forward.js's follow()), where keys and values can be written again at any position: a
      // step asked at position n again has the prompt through first (by the side that took it in the run, or the CPU's
      // where rewound says so: the CPU's keys and values going up, below), its state then the prompt's
      const keepsState = plan.layers.some((layer: any) => layer.kind !== "attention");
      let rewound: string | null = null;
      const again = (pos: number) => {
        if (!keepsState || pos !== n) return;
        const side = engine.gpuSide;
        engine.gpuSide = rewound;
        engine.forwardMany(tokens.slice(0, n), 0);
        engine.gpuSide = side;
      };
      // (T546: narrowing, a top-k, min-p and the presence penalty, of which the ids before are the sampled ones)
      // (T334.2: count steps in requests of the most the engine hands the GPU at once, engine.tokenBlock: a Gemma 4's are
      // one step a request, each fed the id the one before sampled, as Python's generate() feeds them; a stop token ends
      // them. One request where count is no more than that: every other model's)
      const most = engine.tokenBlock;
      const ask = (token: number, pos: number, before: number[], count: number, settings = [0, 0.9, 1], randoms: number[] = [], stops: number[] = [], narrowing = [0, 0, 0]): number[] | null => {
        const out: number[] = [];
        while (out.length < count) {
          const part = Math.min(most, count - out.length), done = [...before, ...out], h = history(done);
          again(pos + out.length);
          const ids = engine.generateMany(out.length ? out[out.length - 1] : token, pos + out.length, h.slice(-64), h.length, part, ...settings,
            randoms.slice(out.length, out.length + part), stops, ...narrowing, done.length);
          if (!ids) return out.length ? out : ids;
          out.push(...ids);
          if (ids.length < part || stops.includes(ids[ids.length - 1])) break;
        }
        return out;
      };
      const out: any = { form: engine.gpuReady?.tokens, attention: engine.gpuReady?.tokenAttention, pieces: engine.gpuReady?.tablePieces, first: ask(tokens[n], n, [], 4) };
      if (out.first && out.first.every((id: number, i: number) => id === greedy[i])) {
        // the CPU's step, on the keys and values the GPU wrote back; then the GPU's, from the CPU's position up
        engine.forward(greedy[3], n + 4);
        out.cpuStep = Array.from(engine.logits() as Float32Array).reduce((best, x, i, xs) => (x > xs[best] ? i : best), 0);
        out.second = ask(greedy[4], n + 5, greedy.slice(0, 5), 3);
      }
      const rows = engine.keysAndValues(n, 8);
      Object.assign(out, { keys: b64(rows.keys), values: b64(rows.values) });
      out.stopped = ask(tokens[n], n, [], 4, [0, 0.9, 1], [], [greedy[1]]);
      // the penalty: NumPy's first id in the history, 100 greedy
      out.penaltyHistory = [...tokens.slice(0, -1), greedy[0], tokens[n]];
      again(n);
      out.penalized = engine.generateMany(tokens[n], n, out.penaltyHistory.slice(-64), out.penaltyHistory.length, 1, 0, 0.9, 100, [], []);
      out.sampled = [0.02, 0.98].map((random) => ask(tokens[n], n, [], 1, [2, 0.999, 1], [random]));
      // T546: a top-k of 3 and min-p 0.5 at temperature 2 with random numbers of 0.02 and 0.98; the presence penalty
      // (100, greedy) on the history's latest 1 and 2 (NumPy's first id the second last: penalized as a sampled
      // token only in the second); and 4 steps with all three in one submission against the same 4 one at a time
      out.narrowed = {
        topK: [0.02, 0.98].map((random) => ask(tokens[n], n, [], 1, [2, 1, 1], [random], [], [3, 0, 0])),
        minP: [0.02, 0.98].map((random) => ask(tokens[n], n, [], 1, [2, 1, 1], [random], [], [0, 0.5, 0])),
        presence: [1, 2].map((written) => again(n) ?? engine.generateMany(tokens[n], n, out.penaltyHistory.slice(-64), out.penaltyHistory.length, 1, 0, 0.9, 1, [], [], 0, 0, 100, written)),
      };
      const narrowing = [20, 0.05, 1.5];
      out.narrowed.together = ask(tokens[n], n, [], 4, [2, 0.95, 1.1], [0.3, 0.7, 0.1, 0.9], [], narrowing);
      out.narrowed.apart = [];
      for (let i = 0; i < 4; i++) {
        const before = out.narrowed.apart;
        out.narrowed.apart.push(...(ask(i ? before[i - 1] : tokens[n], n + i, before.slice(0, i), 1, [2, 0.95, 1.1], [[0.3, 0.7, 0.1, 0.9][i]], [], narrowing) ?? [NaN]));
      }
      // (T152's review) 4 sampled steps with a penalty in one submission against the same 4 asked one at a time: the
      // GPU's arithmetic is the same, so the ids are to the bit (the random numbers taken in their order, and the
      // penalty's window handed over from the history at every request as the GPU carries it within a submission)
      const drawn = [2, 0.999, 1.3], numbers = [0.3, 0.7, 0.1, 0.9];
      out.together = ask(tokens[n], n, [], 4, drawn, numbers);
      out.apart = [];
      for (let i = 0; i < 4; i++) out.apart.push(...(ask(i ? out.apart[i - 1] : tokens[n], n + i, out.apart.slice(0, i), 1, drawn, [numbers[i]]) ?? [NaN]));
      // the CPU's keys and values going up: a prompt of other tokens through the GPU (its own cache then holds theirs),
      // the prompt through the CPU, and the GPU's step from its last token, which must see the CPU's of every position.
      // Twice, over two others (the review: the ids alone let a position left out pass, the GPU's own keys and values of
      // the same token being near the CPU's): the keys and values the step wrote back are then to the bit the same
      const upload = (other: number[]) => {
        engine.forwardMany(other, 0);
        engine.gpuSide = "cpu";
        engine.forwardMany(tokens.slice(0, -1), 0);
        engine.gpuSide = null;
        // (the CPU's logits of the prompt's last token on the CPU's keys and values, the answer: NumPy's is not, the
        // CPU's keys and values being up to 46% from NumPy's on the made-up models)
        engine.forward(tokens[n], n);
        rewound = "cpu";
        const logits = b64(engine.logits().slice()), id = ask(tokens[n], n, [], 1), rows = engine.keysAndValues(n, 1);
        rewound = null;
        return { logits, id, kv: b64(rows.keys) + b64(rows.values) };
      };
      // (the two others differ at every position, the last as well: the first try's two ended on the same token, whose
      // first layer's keys and values are the token's alone, and an upload that left the last position out passed on a
      // model of two layers)
      const reversed = tokens.slice(0, -1).reverse();
      const [one, two] = [reversed, [...reversed.slice(1), reversed[0]]].map(upload);
      Object.assign(out, { uploadedLogits: one.logits, uploaded: one.id, uploadedTwice: two.id, uploadedSame: one.kv === two.kv });
      return out;
    };
    // T219 (2): the sampler's refusal of logits that are not finite numbers, end to end from the GPU's own forward pass
    // (shaders.js's SAMPLE sets the State's not_finite word, gpu.js's generate() writes it after the ids, forward.js's
    // generateMany() reads it, and the status line says why). The prompt goes through the CPU; then one value of its cache
    // is made NaN in place (the first attending layer's, at the prompt's last position, which every layer reads, a
    // window's too: both copies in a ring), so that the GPU, which takes the CPU's keys and values up for the step, reads
    // it and its logits are NaN. Asked after everything else a run does, for the GPU stops; the value goes back.
    // T244: not by the CPU writing a NaN (its norm weights made NaN, as before): a float16 cache now says so
    // (cache.ts's unfiniteBy()) and the step after it is the CPU's, which never asks the GPU. Where the cache is comes
    // from the last request for steps (seen.tokens, as brokenValues() reads it): the places of then, which hold while
    // the cache has not grown since, as the steps before this one leave it (they went past n + 4)
    const refusal = (engine: any, seen: any) => {
      const cache = seen.tokens?.cache;
      if (!cache) return { skipped: "no request for steps on the GPU before, to say where the CPU's cache is" };
      engine.newGeneration();
      engine.gpuSide = "cpu";
      engine.forwardMany(tokens.slice(0, -1), 0);
      engine.gpuSide = null;
      const place = cache.places[0], row = (at: number) => place.values + at * place.row;
      // (the last position of the prompt, which every layer reads, a window's too; a ring holds it twice)
      const at = n - 1, cells = (place.ring ? [at % place.ring, at % place.ring + place.ring] : [at]).map((one) => (cache.half ? new Uint16Array(memory.buffer, row(one), 1) : new Float32Array(memory.buffer, row(one), 1)));
      const kept = cells.map((cell) => cell[0]);
      for (const cell of cells) cell[0] = cache.half ? 0x7e00 : NaN;
      // (T334.2: as many steps as a request of the engine's has, a Gemma 4's one)
      const taken = engine.generateMany(tokens[n], n, tokens.slice(-64), tokens.length, seen.plan?.tokens?.most ?? 4, 0, 0.9, 1, [], []);
      cells.forEach((cell, i) => { cell[0] = kept[i]; });
      return { taken: taken ?? null, status: engine.gpuStatus };
    };
    // T241: the GPU's worker as forward.js is given it, with what forward.js posts seen on the way (seen.plan: the
    // start's plan, where the rows of a prompt's block and the ids of a step are; seen.tokens: the last request for
    // steps, where the CPU's cache is; seen.worker: the worker itself) and a block of a prompt changed before it goes
    // (seen.block), for the rounds below. gpu.js has no message that puts a number into what it holds: these rounds
    // change what forward.js hands it, in the shared memory
    const watched = (open: () => Worker, seen: any) => () => {
      const inner = open();
      seen.worker = inner;
      return { postMessage: (data: any, ...rest: any[]) => {
        if (data.type === "start") seen.plan = data.plan;
        if (data.type === "tokens") seen.tokens = data;
        if (data.type === "prompt") seen.block?.(data);
        inner.postMessage(data, ...rest);
      }, terminate: () => inner.terminate(), set onmessage(f: any) { inner.onmessage = f; }, set onerror(f: any) { inner.onerror = f; } };
    };
    // T241: a request of this harness's own to the GPU's worker, past forward.js (which stops the GPU at the first
    // refusal), waited for where gpu.js answers: [answered, failed]
    const own = (worker: Worker, message: Record<string, any>) => {
      const words = new Int32Array(memory.buffer, 0, GPU_WANTED + 1), serial = ownSerial++;
      Atomics.store(words, GPU_WANTED, serial);
      worker.postMessage({ ...message, serial });
      const until = performance.now() + 120000;
      for (let done = Atomics.load(words, GPU_DONE); done !== serial && performance.now() < until; done = Atomics.load(words, GPU_DONE)) {
        Atomics.wait(words, GPU_DONE, done, 1000);
      }
      return [Atomics.load(words, GPU_DONE) === serial, Atomics.load(words, GPU_FAILED)];
    };
    // T241: a block of a prompt with a row (the embedding of one token, which forward.js hands the GPU) that holds a
    // NaN, or an infinity: the stream of that token is no finite number from the first norm on, and its keys and
    // values of every layer are to come back so. A packed form quantizes the normed stream (QUANTIZE), whose float max
    // and i32() made zeros and finite numbers of it before T241, on lavapipe; with an infinity the norm's scale is 0
    // and the row holds one NaN (0 x inf) among zeros. They are read as the GPU wrote them back, float16 in the staging
    // place, by their bits. T243: forward.js refuses such a block and stops the GPU (refusedBlock below), so the
    // requests are this harness's own: a block through forward.js first (its rows are then where the GPU reads them),
    // the value put into a row, the same block asked again past forward.js, the value put back
    const brokenRows = (engine: any, seen: any) => {
      const P = seen.plan;
      if (!P?.rows) return { skipped: "no rows of a prompt's block in the shared memory" };
      engine.newGeneration();
      engine.forwardMany(tokens.slice(0, 16), 0);
      if (engine.gpuTokens !== 16) return { skipped: "the GPU took " + engine.gpuTokens + " tokens of a block of 16" };
      // (T545: the staging place holds the attending layers' keys and values alone; T334.1: each layer's positions of its
      // own width in a place of the widest's, none of a layer that reads another's: a Gemma 4's)
      const attending = P.kinds.flatMap((kind: string, l: number) => (kind === "attention" ? [l] : [])), widest = P.kvHeads * Math.max(P.headSize, ...(P.shapes ?? []).map(({ head }: any) => head));
      const widths = attending.map((l: number) => (P.shapes && P.shapes[l].kept < 0 ? 0 : P.kvHeads * (P.shapes?.[l].head ?? P.headSize)));
      const cases = [], total = widths.reduce((sum: number, width: number) => sum + width, 0);
      for (const [value, t, j] of [[NaN, 3, 5], [Infinity, 15, plan.dim - 1]]) {
        const cell = new Float32Array(memory.buffer, P.rows + (t * plan.dim + j) * 4, 1), kept = cell[0];
        cell[0] = value;
        const [answered, failed] = own(seen.worker, { type: "prompt", count: 16, pos: 0 });
        cell[0] = kept;
        let finite = 0;
        for (let part = 0; part < 2 * attending.length; part++) {
          const width = widths[part % attending.length];
          for (const half of new Uint16Array(memory.buffer, P.staging + part * P.batch * widest * 2 + t * width * 2, width)) finite += (half & 0x7c00) !== 0x7c00 ? 1 : 0;
        }
        cases.push({ value: String(value), token: t, at: j, answered, failed, finite, of: 2 * total });
      }
      return { cases };
    };
    // T243: the same through forward.js, which is to refuse the block: the CPU's readers of a float16 make a finite
    // number of a NaN and of an infinity (kernels/kernel.ts's halves4: 65536 and more), so that forward.js looks at the
    // keys and values the GPU wrote back by their bits before any goes into the cache. Nothing of the block is taken
    // (no token counted on the GPU), the GPU stops and the status line says why, the CPU takes the block and the next:
    // the cache of both is the CPU's own, to the bit (held to the CPU's run below). The last a run asks of its GPU
    const refusedBlock = (engine: any, seen: any, [value, t, j]: [number, number, number]) => {
      const P = seen.plan;
      if (!P?.rows || !engine.gpuReady) return { skipped: "no GPU that takes a prompt's block" };
      engine.newGeneration();
      seen.block = () => { new Float32Array(memory.buffer, P.rows + (t * plan.dim + j) * 4, 1)[0] = value; };
      engine.forwardMany(tokens.slice(0, 16), 0);
      seen.block = null;
      const gpuTokens = engine.gpuTokens, status = engine.gpuStatus;
      engine.forwardMany(tokens.slice(16, 32), 16);
      const { keys, values } = engine.keysAndValues(0, 32);
      return { value: String(value), token: t, at: j, gpuTokens, after: engine.gpuTokens, status, keys: b64(keys), values: b64(values) };
    };
    // T241: a step over keys and values of which one value is a NaN, or an infinity: of the first layer and of the
    // last, the first column of the first position and the last column of the last (the attention's output then has
    // it in its first group and in its last: what the DP4A forms quantize before o). The prompt goes through the CPU
    // and one step through forward.js (which shows where the CPU's cache is: the request it posted); then the requests
    // are this harness's own, past forward.js (which stops the GPU at the first refusal): the value changed in the
    // CPU's cache, the positions sent up again from 0, one step, the answer read where gpu.js writes it (the ids and
    // after them T219's word), the value put back. Every form is to refuse every one (sampled 0, the word 1)
    const brokenValues = (engine: any, seen: any) => {
      engine.newGeneration();
      engine.gpuSide = "cpu";
      engine.forwardMany(tokens.slice(0, -1), 0);
      engine.gpuSide = null;
      const clean = engine.generateMany(tokens[n], n, tokens.slice(-64), tokens.length, 1, 0, 0.9, 1, [], []);
      const request = seen.tokens, cache = request?.cache, most = seen.plan?.tokens?.most;
      if (!clean || !cache) return { skipped: "no step on the GPU over the CPU's keys and values (" + JSON.stringify(clean ?? null) + ")" };
      const ids = new Int32Array(memory.buffer, seen.plan.tokens.ids, 2 + most);
      const width = cache.half ? 2 : 4, cases = [];
      // (T334.2: the last of them that keeps keys and values of its own: a Gemma 4's that read another's have none there)
      const last = cache.places.findLastIndex((place: any) => place.row > 0);
      for (const [value, half] of [[NaN, 0x7e00], [Infinity, 0x7c00]]) {
        // (T261.4.2: an attending layer's place in the CPU's cache, a block or a ring: the first and the last of them)
        for (const layer of [0, last]) {
          // (T334.2: of the place's own width)
          const columns = cache.places[layer].row / width;
          // (and of a layer that attends a window, a Gemma 3's local ones, the first position the step's window reads,
          // not 0: the step reads nothing before it)
          const reach = plan.layers.filter((one: any) => one.kind === "attention")[layer]?.window ?? 0;
          for (const [position, column] of [[reach ? Math.max(0, n + 1 - reach) : 0, 0], [n - 1, columns - 1]]) {
            // (T558.1: a ring holds every position twice, at p mod its period and a period after: both, as the CPU
            // writes them, whichever the step's keys and values are taken up from)
            const place = cache.places[layer], row = (at: number) => place.values + at * place.row + column * width;
            const cells = (place.ring ? [position % place.ring, position % place.ring + place.ring] : [position])
              .map((at) => (cache.half ? new Uint16Array(memory.buffer, row(at), 1) : new Float32Array(memory.buffer, row(at), 1)));
            const kept = cells.map((cell) => cell[0]);
            for (const cell of cells) cell[0] = cache.half ? half : value;
            ids.fill(-2);
            const [answered, failed] = own(seen.worker, { ...request, count: 1, pos: n, from: 0 });
            cells.forEach((cell, i) => { cell[0] = kept[i]; });
            cases.push({ value: String(value), layer, position, column, answered, failed, sampled: ids[0], id: ids[1], notFinite: ids[1 + most] });
          }
        }
      }
      return { cases };
    };
    // T241: a step on a GPU that holds a weight that is no finite number, in the last layer (the GPU's worker checks
    // the first layer and the head against JavaScript on the same weights as it gets ready, and would refuse the form:
    // a weight of those cannot be changed so): a weight of the attention's norm (the normed stream then has it, which
    // the DP4A forms quantize before q, k and v), of the FFN's norm (before gate and up), a scale of w1 (a row of the
    // gate, and so the activation's output, quantized before down). The weight is changed in the shared memory before
    // the engine starts (the GPU copies the weights as it gets ready) and put back once the GPU is ready; the prompt
    // goes through the CPU, the step through forward.js, which is to refuse it (the status line says the logits were
    // not finite). An engine a case: the GPU stops at a refusal
    const brokenPlaces = () => {
      const T = plan.tensors, last = plan.n_layers - 1, w1 = T.w1, [rows, wide] = w1?.shape.slice(-2) ?? [], groups = wide / w1?.group;
      const float = (t: any, i: number) => (t?.kind === "f32" ? base + t.offset + (last * plan.dim + i) * 4 : 0);
      return [["a weight of the attention's norm (before q, k and v)", float(T.rms_att_weight, 7)],
        ["a weight of the FFN's norm (before gate and up)", float(T.rms_ffn_weight, plan.dim - 1)],
        // (T533: a ternary matrix's scales are float16s, 2 bytes each)
        ["a scale of w1 (before down)", w1?.scales ? base + w1.scales + ((last * rows + 3) * groups + 1) * (w1.kind === "ternary" || w1.kind === "binary" ? 2 : 4) : 0, w1?.kind === "ternary" || w1?.kind === "binary"]]
        .filter(([, address]) => last > 0 && address);
    };
    // (a float16's bits of the two numbers written: NaN and Infinity)
    const halfBits = (value: number) => (Number.isNaN(value) ? 0x7e00 : value > 0 ? 0x7c00 : 0xfc00);
    const brokenWeight = async (form: string, [name, address, half]: [string, number, boolean?], value: number, force: Record<string, any>) => {
      const cell = half ? new Uint16Array(memory.buffer, address, 1) : new Float32Array(memory.buffer, address, 1), kept = cell[0];
      cell[0] = half ? halfBits(value) : value;
      const engine = forwardOf({ gpu: openGpu, gpuForce: { ...TESTS, ...force, tokens: form } });
      const note = await engine.gpu;
      cell[0] = kept;
      engine.gpuSide = "cpu";
      engine.forwardMany(tokens.slice(0, -1), 0);
      engine.gpuSide = null;
      const asked = Boolean(engine.tokenBlock);
      const taken = asked ? engine.generateMany(tokens[n], n, tokens.slice(-64), tokens.length, 1, 0, 0.9, 1, [], []) : undefined;
      const out = { form, name, value: String(value), note, asked, why: engine.gpuTokensWhyNot, taken: taken ?? null, status: engine.gpuStatus };
      await engine.release();
      progress(`${c.id}: a run, steps ${form} with ${value} in ${name}`);
      return out;
    };
    const run = async (gpu: any, gpuForce: Record<string, any> = {}, gpuRemembered?: any, steps = false) => {
      const started = performance.now(), seen = {};
      const engine = forwardOf({ gpu: gpu && watched(gpu, seen), gpuForce: { ...TESTS, ...gpuForce }, gpuRemembered });
      const note = gpu ? await engine.gpu : undefined;
      const readySeconds = (performance.now() - started) / 1000;
      const ready = engine.gpuReady;
      const began = performance.now();
      // blocks of 16 at first (T108's, as Python handed them before T147): each block sees the keys and values the
      // GPU keeps of the ones before it, and the caches grow between them
      for (let at = 0; at < n; at += 16) engine.forwardMany(tokens.slice(at, Math.min(at + 16, n)), at);
      const promptMs = performance.now() - began, gpuTokens = engine.gpuTokens;
      engine.forward(tokens[n], n);
      const logits = engine.logits().slice(), { keys, values } = engine.keysAndValues(0, n);
      const out: any = { note, ready, form: engine.gpuForm, attention: engine.gpuAttention, promptMs, gpuTokens, logits: b64(logits), keys: b64(keys), values: b64(values) };
      // T152: a generation's steps on the GPU, where this run takes them (steps)
      if (gpu && steps) out.steps = { ...generation(engine), forced: gpuForce.tokens, cut: Boolean(gpuForce.tablePieceBytes) && plan.vocab_size >= 192 };
      if (gpu) {
        // the same prompt again from position 0, all of it at once (one block of the GPU's): the GPU's keys and values
        // of the first run are written over
        engine.newGeneration();
        engine.forwardMany(tokens.slice(0, -1), 0);
        engine.forward(tokens[n], n);
        const again = engine.keysAndValues(0, n);
        out.again = { gpuTokens: engine.gpuTokens, logits: b64(engine.logits().slice()), keys: b64(again.keys), values: b64(again.values) };
        // a block that begins past what the GPU holds (the CPU wrote position n) goes to the CPU
        engine.newGeneration();
        engine.forwardMany(tokens.slice(0, 2), n + 1);
        out.past = { gpuTokens: engine.gpuTokens };
        if (nan) out.brokenRows = timed("rows", () => brokenRows(engine, seen));
      }
      if (gpu && steps && out.steps && !out.steps.why) {
        if (nan) out.steps.brokenValues = timed("values", () => brokenValues(engine, seen));
        out.steps.nanLogits = timed("logits", () => refusal(engine, seen));
      } else if (gpu && nan) {
        // T243 (the runs whose last request is not refusal()'s: either stops the GPU; T241's review: where this browser
        // puts a NaN in this model's rows, NAN_ROUNDS)
        out.refusedBlock = timed("block", () => refusedBlock(engine, seen, ([[NaN, 0, 5], [Infinity, 15, plan.dim - 1], [NaN, 15, 0], [Infinity, 0, 3]] as [number, number, number][])[refusals++ % 4]));
      }
      // T205: the GPU's worker says it let go of its device before the next model is read (false: not within 5 s)
      out.ended = await engine.release();
      // T183: the seconds of the run, and of those until the GPU's worker said it was ready (its shaders compiled)
      const seconds = (performance.now() - started) / 1000;
      const what = !gpu ? "the CPU" : gpuForce?.tokens ? `steps ${gpuForce.tokens}${gpuForce.tokenAttention ? `, ${gpuForce.tokenAttention}` : ""}`
        : gpuForce?.attention ? `attention ${gpuForce.attention}` : gpuForce?.matrices ? `tiles ${gpuForce.matrices}` : gpuRemembered ? "remembered" : "chosen";
      progress(`${c.id}: a run, ${what}, in ${seconds.toFixed(1)} s`);
      return { ...out, seconds, readySeconds };
    };
    // T147: a GPU that answers late. forward.js gives its request up (stalledMs 1: the GPU's worker counts every 250
    // ms) and runs the block itself; the stop it posts never reaches the worker (a worker that went on before it read
    // the stop). When the worker is done (its count stands for a second) it must have answered nothing: forward.js
    // wanted the request no more, and the memory could be the next model's by then
    const late = async () => {
      let inner!: Worker;
      const stopLost = () => {
        inner = openGpu();
        return { postMessage: (data: any) => data.type !== "stop" && inner.postMessage(data), set onmessage(f: any) { inner.onmessage = f; },
          set onerror(f: any) { inner.onerror = f; } };
      };
      const engine = forwardOf({ gpu: stopLost, gpuForce: TESTS, stalledMs: 1 });
      const note = await engine.gpu;
      const words = new Int32Array(memory.buffer, 0, GPU_WANTED + 1);
      engine.forwardMany(tokens.slice(0, -1), 0);
      // T148: the CPU did the blocks the GPU gave up (the same numbers as the CPU's own run: its blocks of 16)
      const cpuKeys = b64(engine.keysAndValues(0, n).keys);
      const gpuTokens = engine.gpuTokens;
      for (let beat = -1, still = 0, waited = 0; still < 1000 && waited < 120000; waited += 100) {
        await new Promise((resolve) => setTimeout(resolve, 100));
        still = Atomics.load(words, GPU_BEAT) === beat ? still + 100 : 0;
        beat = Atomics.load(words, GPU_BEAT);
      }
      const out = { note, gpuTokens, keys: cpuKeys, done: Atomics.load(words, GPU_DONE), failed: Atomics.load(words, GPU_FAILED) };
      engine.release();
      inner.terminate();
      return out;
    };
    // T156: the model on the GPU alone, as the worker puts one it cannot hold twice (forward.js's gpuOnlyWeights): the
    // checkpoint streamed in stretches of odd sizes (a stretch ends in the middle of a word, a matrix, a layer), the
    // layers' matrices to the GPU's worker and the rest into memory packed without them. The prompt and 4 greedy steps
    // (none on the CPU); then a step on the CPU, which must throw (the weights are not here). And a GPU that fails as
    // it opens (pieces of 4096 bytes, fewer than the device's alignment of rows: gpu.js's piecesOf refuses): the bytes
    // still counted as taken, the GPU lost with the reason as the engine starts, a step on the CPU throws. cpu (the made-up
    // model only): /benchmark/'s CPU reading made up, far slower than the GPU (it stays) or far faster (the GPU is given
    // up as it is ready, and the verdict to keep has the device's key)
    // (T334.3: a Gemma 4's too, whose table of every layer's inputs stays apart, hole, neither in the memory nor on the GPU
    // (the page's: where the model is kept), its rows read from the harness's copy (rows): the checkpoint streamed again,
    // as the real E2B's does not fit here whole)
    const direct = async (force: Record<string, any>, cpu?: any) => {
      const worker = openGpu();
      const weights = gpuOnlyWeights({ memory, base, size, tensors: c.places, worker, apart: hole });
      // (T271.4: by the model's form, a Qwen3.5's layers of two kinds; T334.3: a Gemma 4's stacks of some of its layers)
      worker.postMessage({ type: "open", plan: gpuOnlyPlan(c.reference.header, c.places, force, undefined, c.options), flow: weights.flow });
      const began = performance.now(), stretches = [1234567, 777, 3, 65536, 1 << 20];
      let k = 0;
      const inStretches = async (from: number, bytes: Uint8Array) => {
        for (let at = 0; at < bytes.length; at += stretches[k++ % stretches.length]) {
          weights.write(from + at, bytes.subarray(at, Math.min(bytes.length, at + stretches[k % stretches.length])));
          await weights.room();
        }
      };
      if (hole) await streamed(c.checkpoint, inStretches);
      else await inStretches(0, checkpoint!);
      await weights.drained();
      let lostWhy: string | null = null;
      const told: any = { place: weights.place, stored: weights.stored, onLost: (why: string) => { lostWhy = why; }, size, cpu, rows,
        layerWeights: layerWeightsOf(c.reference.header, { head_dim: c.headDim }), usage: { prompt: 1, written: 1 } };
      const outside = external({ memory, base, size, kernels, gpu: () => worker, gpuForce: force, halfKeys: true, direct: told });
      const engine = outside.start(structuredClone({ ...plan, tensors: unmoved }));
      const note = await engine.gpu;
      const out: any = { note, stored: weights.stored };
      if (!lostWhy) {
        for (let at = 0; at < n; at += 16) engine.forwardMany(tokens.slice(at, Math.min(at + 16, n)), at);
        const { keys, values } = engine.keysAndValues(0, n);
        // (T334.3: 4 greedy steps in requests of the most the engine hands the GPU at once: a Gemma 4's one a request, each
        // fed the id the one before sampled, as the run with the weights here takes them: ask())
        const first: number[] = [];
        for (let ids: number[] | null = []; ids && first.length < 4; first.push(...(ids ?? []))) {
          ids = engine.generateMany(first.length ? first[first.length - 1] : tokens[n], n + first.length, tokens.slice(-64), tokens.length + first.length,
            Math.min(engine.tokenBlock || 4, 4 - first.length), 0, 0.9, 1, [], []);
        }
        Object.assign(out, { keys: b64(keys), values: b64(values), gpuTokens: engine.gpuTokens, status: engine.gpuStatus, first: first.length ? first : undefined });
        // T680: a token forced after the steps (generate()'s closing mark of a thought at its budget) goes to the GPU as a
        // block of one, from the keys and values (and the state) its steps left; and a step goes on after it
        if (first.length === 4) {
          try {
            engine.forwardMany([first[3]], n + 4);
            // (T680's review: the 3 steps after it are fed what NumPy's continuation has there, greedy[4] at n + 5, so that
            // verdicts.ts holds their ids to NumPy's greedy[5 ..], as the steps' second request is)
            const ids: number[] = [];
            for (let got: number[] | null = []; got && ids.length < 3; ids.push(...(got ?? []))) {
              got = engine.generateMany(ids.length ? ids[ids.length - 1] : c.reference.greedy[4], n + 5 + ids.length, tokens.slice(-64),
                tokens.length + 5 + ids.length, Math.min(engine.tokenBlock || 4, 3 - ids.length), 0, 0.9, 1, [], []);
            }
            out.forced = { blocks: engine.gpuTokens - n, ids };
          } catch (error) {
            out.forced = { threw: String((error as Error)?.message ?? error) };
          }
        }
      }
      out.lost = lostWhy;  // (before the step on the CPU below, which loses the GPU: the worker would load it again)
      out.verdict = told.verdict;
      try {
        engine.forward(tokens[n], n);
      } catch (error) {
        out.threw = String((error as Error)?.message ?? error);
      }
      out.seconds = (performance.now() - began) / 1000;
      engine.release();
      progress(`${c.id}: a run on the GPU alone${force.pieceBytes === 4096 ? " (pieces of 4096 bytes)" : cpu ? " (a CPU's reading made up)" : ""}, in ${((performance.now() - began) / 1000).toFixed(1)} s`);
      return out;
    };
    const gpu = [];
    // (the forced ones untimed, T153: a block of 64 tokens of Qwen3 0.6B took more than the 180 s of a step on lavapipe)
    for (const form of [undefined, ...forms]) gpu.push(await run(openGpu, form ? { matrices: form, quick: true } : {}, undefined, !form));
    // T152: every form of a token's layer, forced, where the model's steps go to the GPU (T226: every made-up model's;
    // a model with LayerNorm has no DP4A form with the norm in the quantizer, NORM_QUANTIZE being RMSNorm's: gpu.js's
    // tokenCandidates); in one piece each (a token's layer reads a matrix whole: the first run's pieces, T155, left the steps on
    // the CPU)
    // T209: the classifier and the embedding in pieces of about a third of the table (as a table past what the device
    // binds: Llama 3.2 3B's on the owner's Android), so that EMBED's and the classifier's pieces are what the steps read
    // (T344's review: forms[0] is the first of promptForms(), a float form on every device but where --forms leaves none
    // or the model's shaders are its own (DP4A's alone): the float steps after it are held to their float line, steps.ts.
    // And --steps leaves out the runs of the forms and attentions whose names hold none of its parts)
    const stepsAsked = (name: string) => !STEPS.length || STEPS.some((part) => name.includes(part));
    if (gpu[0].steps?.planned !== false) {
      for (const form of tokenForms.filter((name) => (ternary || c.arch === "llama" || name !== "DP4A, fused (T175)") && stepsAsked(name))) gpu.push(await run(openGpu, { matrices: forms[0], quick: true, tokens: form, pieceBytes: Infinity, tablePieceBytes }, undefined, true));
      for (const attention of tokenAttentions.filter(stepsAsked)) {
        gpu.push(await run(openGpu, { matrices: forms[0], quick: true, tokens: tokenForms[0], tokenAttention: attention, pieceBytes: Infinity, tablePieceBytes }, undefined, true));
      }
    }
    // T241: the DP4A forms on a GPU with a weight of the last layer that is no finite number (brokenWeight), on three
    // of the made-up models (Llama's form, Qwen3's norms of the heads, GPT-2's LayerNorm and GELU: an engine a case)
    const broken = [];
    // (T232: and the ternary one, whose matrices multiply the same quantized vectors: T241's NaN scales carry on there too)
    if (NAN_ROUNDS.weights && gpu[0].steps?.planned !== false && ["synthetic", "synthetic-qwen3", "synthetic-gpt2", "synthetic-ternary"].includes(c.id)) {
      const force = { matrices: forms[0], quick: true, pieceBytes: Infinity }, weightsBegan = performance.now();
      for (const form of tokenForms.filter((name) => /DP4A/.test(name) && (ternary || c.arch === "llama" || name !== "DP4A, fused (T175)"))) {
        for (const place of brokenPlaces() as Array<[string, number, boolean?]>) for (const value of [NaN, Infinity]) broken.push(await brokenWeight(form, place, value, force));
      }
      nanSeconds.weights = (performance.now() - weightsBegan) / 1000;
    }
    // the attention without subgroups or f16 (the lanes of the workgroup stand for a subgroup), where the adapter
    // has them and so chose the other
    if (forms.length) gpu.push(await run(openGpu, { matrices: forms[0], attention: "llama.cpp flash attention tiles", quick: true }));
    // T148 (the made-up model only): a fallback adapter refused as the page refuses it, before anything is compiled;
    // the shaders of the first run remembered for this adapter (its key), which are then the only ones compiled, and
    // not for another key (T296: and of the real models too, with the seconds the GPU took to get ready: nothing
    // remembered, what the page kept before T296, and a token's attention too)
    let refused: any, remembered: any;
    if (c.id === "synthetic") {
      const began = performance.now(), engine = forwardOf({ gpu: openGpu });
      refused = { note: await engine.gpu, seconds: (performance.now() - began) / 1000, ended: await engine.release() };
      // T205: a model let go while its GPU is still getting ready (gpu.js's start() stops at its next step and says so)
      const starting = forwardOf({ gpu: openGpu, gpuForce: TESTS });
      const stopped = performance.now();
      refused.whileStarting = { ended: await starting.release(), seconds: (performance.now() - stopped) / 1000 };
    }
    if (c.id === "synthetic" || !c.id.startsWith("synthetic")) {
      // (the GPU got ready and let go, no run on it: what the GPU chose is all these are read for, and a real model's
      // whole run takes some 135 s on lavapipe, which three of them a model took past the tool's 90 minutes)
      const readied = async (gpuRemembered: any) => {
        const engine = forwardOf({ gpu: openGpu, gpuForce: TESTS, gpuRemembered });
        await engine.gpu;
        const ready = engine.gpuReady;
        await engine.release();
        progress(`${c.id}: the GPU ready, ${ready?.remembered ? "remembered" : "chosen"}, in ${ready?.seconds?.toFixed(1)} s`);
        return ready;
      };
      const first = gpu[0].ready ?? {}, older = { key: first.key, matrices: first.matrices, attention: first.attention, tokens: first.tokens };
      const kept = { ...older, tokenAttention: first.tokenAttention };
      remembered = { first, older: await readied(older), same: await readied(kept), other: await readied({ ...kept, key: kept.key + "|another" }) };
    }
    const cpu = await run(undefined), lateRun = c.id === "synthetic" ? await late() : undefined;
    // T156: the model on the GPU alone, last (it packs the memory the others read the checkpoint whole from). (T271.5's
    // review: a case whose force is the bundles of its states alone runs it too: the 27B's way is the GPU alone)
    let alone;
    const tokenRun = gpu.find((r) => r.steps?.forced === tokenForms[0] && r.steps?.first);
    // (T547.3.2 to T547.3.6 left out a model of llama.cpp's blocks by layer, of IQ types or of tables of blocks, until
    // T547.3.7 gave the GPU alone their places, codebooks and tables)
    if (c.places && tokenRun && !c.wide && !c.force?.pieceBytes) {
      const force = { ...TESTS, matrices: forms[0], quick: true, tokens: tokenForms[0], pieceBytes: Infinity, tablePieceBytes };
      const synthetic = c.id === "synthetic";
      alone = { right: await direct(force, synthetic ? { GBps: 1e-6, promptGMACs: 1e-6 } : undefined), pieces: await direct({ ...force, pieceBytes: 4096 }),
        // (timed: the GPU's step and block are what the verdict weighs, which the tests' quick leaves untimed)
        ...(synthetic ? { cpuFaster: await direct({ ...force, quick: false }, { GBps: 1e9, promptGMACs: 1e9 }), key: adapter && wgsl.deviceKey(adapter) } : {}),
        keys: tokenRun.keys, values: tokenRun.values, first: tokenRun.steps.first };
    }
    // T558.1: of every attending layer, the first position of the prompt the CPU's cache still holds after it (a ring's,
    // a window's layer: the last period of positions, memory.ts's ringPositions(); every position otherwise)
    // (T334.1: of those that keep their own, as the keys and values are read: a Gemma 4's that read another's keep none)
    const heldFrom = c.plan.layers.filter((layer: any) => layer.kind === "attention" && layer.kept >= 0).map((layer: any) => {
      const period = ringPositions(layer.window ?? 0, c.plan.seq_len) / 2;
      return period ? Math.max(0, n - period + 1) : 0;
    });
    postMessage({ result: { id: c.id, cpu, gpu, late: lateRun, refused, remembered, alone, broken, nanSeconds, heldFrom } });
    progress(`${c.id} done in ${((performance.now() - caseBegan) / 1000).toFixed(1)} s`);
  }
  postMessage({ ended: true });
} catch (error) {
  postMessage({ error: String((error as Error)?.stack ?? error), ended: true });
}
