// gpu-default/tokens.ts (T742): token-step & failure checks split from tests/gpu/gpu-default-check.ts.
import { Worker } from "node:worker_threads";
import { FAKE, faced, madeUpHalf } from "./fake-gpu.ts";

export async function runTokens({ memory, base, size, plan, tokenizer, options, quick, createForward, external, OUTSIDE_VOCABULARY, kernels, spawn, say, failures, prompt, feed, alone, perToken, expect, all, fs, placeKernels, placePython, treeOf }: any) {
  // T152: the steps of a generation. The CPU's ms of a token here (the median of five of a GPU-less engine); a prompt of
  // 16 (on the CPU: the made-up GPU's prompt is slow here), then STEPS steps as Python takes them: [on the GPU, on the CPU]
  const STEPS = 20;
  const cpuStep = (() => {
    const engine = createForward({ memory, base, size, kernels, plan });
    engine.forwardMany(prompt(16), 0);
    const ms = [16, 17, 18, 19, 20].map((pos) => {
      const began = performance.now();
      engine.forward(100, pos);
      return performance.now() - began;
    }).sort((a, b) => a - b)[2];
    engine.release();
    return ms;
  })();
  say(`the CPU: ${cpuStep.toFixed(2)} ms a token with its logits`);
  const write = (engine: any) => {
    engine.newGeneration();
    const fed = prompt(16);
    engine.forwardMany(fed, 0);
    let token = 100, pos = fed.length, onGpu = 0, onCpu = 0;
    const history = [...fed, token];
    while (pos < fed.length + STEPS) {
      const many = Math.min(engine.tokenBlock, fed.length + STEPS - pos);
      const ids = many > 0 ? engine.generateMany(token, pos, history.slice(-64), history.length, many, 0, 0.9, 1, [], []) : null;
      const chosen = ids ?? (engine.forward(token, pos), [token + 1]);
      if (ids) onGpu += ids.length;
      else onCpu += 1;
      for (const id of chosen) {
        history.push(id);
        token = id;
        pos += 1;
      }
    }
    return [onGpu, onCpu];
  };
  const steps = async (name: string, stepCost: number, generations: number, more: Record<string, any> = {}) => {
    const line = { fixed: 60 * perToken, perToken: 2 * perToken, step: stepCost * cpuStep, ...more };
    const gpu = () => {
      const fake = new Worker(FAKE, { eval: true, workerData: line });
      return faced(fake);
    };
    const engine = createForward({ memory, base, size, kernels, plan, spawn, gpu });
    await engine.setThreads(1);
    await engine.gpu;
    const seen = [];
    for (let g = 1; g <= generations; g++) seen.push(write(engine));
    say(`${name}: [on the GPU, on the CPU] ${seen.map((pair) => pair.join("/")).join(" ")}; status ${engine.gpuStatus}`);
    const status = engine.gpuStatus;
    engine.release();
    return Object.assign(seen, { status });
  };
  {
    const seen = await steps("the steps, a GPU far faster", 0.2, 12);
    expect("the first generation: 2 steps on the CPU (timed), the rest on the GPU", seen[0], [STEPS - 2, 2]);
    expect("then every step on the GPU", seen.slice(1, 8), all(2, 8, [STEPS, 0]));
    expect("the eighth after the first verdict: its first 4 on the CPU", seen[8], [STEPS - 4, 4]);
    expect("and the GPU again", seen.slice(9), all(10, 12, [STEPS, 0]));
    // (the owner's words, 2026-09-27: "prompts and answers on WebGPU", or the prompts' own verdict and "answers on WebGPU")
    expect(`the status line says the answers are on WebGPU (${seen.status})`, /answers on WebGPU$/.test(seen.status), true);
  }
  // T485: what forward.js copies into its cache of the keys and values a GPU's block wrote back (fromStaging()), to the
  // bit, in a float16 cache and a float32 one: in the quick run too (the whole check's T243 does it with the rest)
  for (const halfKeys of [true, false]) {
    const LAYERS = plan.n_layers, ROW = plan.n_kv_heads * (plan.dim / plan.n_heads), FED = 150;  // blocks of 64, 64 and 22
    const wide = new Float16Array(1), narrow = new Uint16Array(wide.buffer);
    const float = (bits: number) => { narrow[0] = bits; return wide[0]; };
    const side = (s: number) => Float32Array.from({ length: LAYERS * FED * ROW }, (_, j) =>
      float(madeUpHalf(s * LAYERS + Math.floor(j / (FED * ROW)), Math.floor(j / ROW) % FED % 64, j % ROW)));
    const bits = (floats: Float32Array) => [...new Uint32Array(floats.buffer, floats.byteOffset, floats.length)].join();
    const gpu = () => {
      const fake = new Worker(FAKE, { eval: true, workerData: { fixed: 10 * perToken, perToken: 0.05 * perToken, kv: { stale: 0x7e00 } } });
      return faced(fake);
    };
    const engine = createForward({ memory, base, size, kernels, plan, spawn, halfKeys, gpu });
    await engine.setThreads(1);
    await engine.gpu;
    engine.gpuSide = "gpu";
    const tokens = feed(engine, FED)[1], got = engine.keysAndValues(0, FED);
    await engine.release();
    say(`T485, ${halfKeys ? "a float16 cache" : "a float32 cache"}: ${tokens} of ${FED} tokens on the GPU, its keys and values ${bits(got.keys) === bits(side(0)) && bits(got.values) === bits(side(1)) ? "the cache's to the bit" : "NOT the cache's"}`);
    expect(`T485, ${halfKeys ? "a float16 cache" : "a float32 cache"}: the keys and values the GPU wrote back are the cache's, to the bit`,
      [tokens, bits(got.keys) === bits(side(0)), bits(got.values) === bits(side(1))], [FED, true, true]);
  }
  if (!quick) {
    {
      const seen = await steps("the steps, a GPU far slower", 5, 12);
      expect("every step on the CPU but the check's first run", [...seen], [...all(1, 8, [0, STEPS]), [4, STEPS - 4], ...all(10, 12, [0, STEPS])]);
      // ("prompts on WebGPU, answers on the CPU (faster here)", or both on the CPU where the prompts are too)
      expect(`the status line says the answers are on the CPU, faster (${seen.status})`,
        /(, answers on the CPU \(faster here\)|^prompts and answers on the CPU \(faster here than WebGPU\))$/.test(seen.status), true);
    }
    {
      const seen = await steps("the steps, a GPU that fails on its second request", 0.2, 2, { failTokensAt: 2 });
      expect("the CPU from the failure on", [...seen], [[4, STEPS - 4], [0, STEPS]]);
      expect(`the status line says why the prompts are on the CPU, and nothing of the answers (${seen.status})`,
        /^prompts on the CPU \(.*failed on a token/.test(seen.status) && !/answers/.test(seen.status), true);
    }
    // T219: a GPU whose second request samples an id outside the vocabulary last (what SAMPLE gives for logits that are
    // not finite: -1, or one past the end): the whole request refused, the CPU takes the steps from there (and would stop
    // with T195's NOT_FINITE where its own logits were not finite either; here they are), the GPU stopped
    for (const outsideId of [-1, plan.vocab_size]) {
      const seen = await steps(`the steps, a GPU that samples ${outsideId} on its second request`, 0.2, 2, { outsideAt: 2, outsideId });
      expect(`${outsideId}: the CPU from that request on, none of its ids taken`, [...seen], [[4, STEPS - 4], [0, STEPS]]);
      expect(`${outsideId}: the status line says the GPU sampled outside the vocabulary (${seen.status})`,
        new RegExp(`^prompts on the CPU \\(the GPU sampled ${outsideId}, outside the vocabulary`).test(seen.status), true);
    }
    // T219 (2): a GPU whose sampler refused a step (its logits not finite: the State's not_finite word after the ids) on
    // its second request, after one sampled token: the whole request refused (that token not taken either), the CPU from
    // there on, the GPU stopped and the status line says why (as an id outside the vocabulary above)
    {
      const seen = await steps("the steps, a GPU whose sampler refuses a step (logits not finite) on its second request", 0.2, 2, { refuseAt: 2, refuseAfter: 1 });
      expect("refused: the CPU from that request on, its one id not taken", [...seen], [[4, STEPS - 4], [0, STEPS]]);
      expect(`refused: the status line says the GPU computed logits that are not finite (${seen.status})`,
        /^prompts on the CPU \(the GPU computed logits that are not finite numbers/.test(seen.status), true);
    }
    // T219: a model on the GPU alone (T156's direct) cannot take the step on the CPU: generateMany stops with words (the
    // page says them), and does not load the model again on the CPU (onLost: the CPU's logits would be those of the same
    // weights); a request of good ids after it is taken on the GPU as before. (2): the same where the sampler refused the
    // first request's first step
    for (const [outsideId, more] of [[-1, { outsideAt: 1, outsideId: -1 }], [plan.vocab_size, { outsideAt: 1, outsideId: plan.vocab_size }], ["a refused step", { refuseAt: 1, refuseAfter: 0 }]]) {
      const line = { fixed: 10 * perToken, perToken: 0.05 * perToken, step: 0.2 * cpuStep, ...more };
      const fake = new Worker(FAKE, { eval: true, workerData: line });
      const gpu = () => faced(fake);
      let lost: string | null = null;
      const engine = createForward({ memory, base, size, kernels, plan, gpu, direct: { onLost: (why: string) => { lost = why; } } });
      await engine.gpu;
      engine.newGeneration();
      const fed = prompt(16);
      engine.forwardMany(fed, 0);
      let thrown = null, first;
      try {
        first = engine.generateMany(100, fed.length, [...fed, 100].slice(-64), fed.length + 1, 4, 0, 0.9, 1, [], []);
      } catch (error) {
        thrown = (error as Error).message;
      }
      const second = thrown ? engine.generateMany(100, fed.length, [...fed, 100].slice(-64), fed.length + 1, 4, 0, 0.9, 1, [], []) : undefined;
      say(`T219: on the GPU alone, ${outsideId} sampled: ${thrown ?? `no error (${JSON.stringify(first)})`}; lost ${lost}; then ${JSON.stringify(second)}`);
      expect(`${outsideId} on the GPU alone: stopped with words, not loaded again on the CPU, the GPU still taking the steps`,
        [thrown === OUTSIDE_VOCABULARY, lost, second], [true, null, [101, 102, 103, 104]]);
      await engine.release();
    }
    // T349's review: a cache that has grown (a prompt past the 256 positions it starts with), and the steps asked of the GPU
    // after it: the request names the cache's keys, values and capacity as they are now, and the halves the blocks wrote are
    // at them. (forward/engine.js hands forward/gpuside.js `held`, whose getters read the engine's variables each time: a
    // copy made once would name the cache as it was, and nothing else here grows the cache and then asks for steps)
    {
      const probes: any[] = [], FED = 300;
      const gpu = () => {
        const fake = new Worker(FAKE, { eval: true, workerData: { fixed: 10 * perToken, perToken: 0.05 * perToken, step: 0.2 * cpuStep, kv: { stale: 0x7e00, probe: true } } });
        fake.on("message", (data: any) => { if (data.type === "probe") probes.push(data); });
        return faced(fake);
      };
      const engine = createForward({ memory, base, size, kernels, plan, spawn, gpu });
      await engine.setThreads(1);
      await engine.gpu;
      engine.gpuSide = "gpu";
      const [, onGpu] = feed(engine, FED);
      const ids = engine.generateMany(100, FED, [...prompt(FED), 100].slice(-64), FED + 1, 4, 0, 0.9, 1, [], []) ?? null;
      await engine.release();
      expect("T349: a prompt of 300 on the GPU, then steps asked after the cache grew: taken, with the cache's keys, values and capacity as they are",
        [onGpu, ids, probes.map((p: any) => p.right), probes.map((p: any) => p.capacity >= FED + 4)], [FED, [101, 102, 103, 104], [true], [true]]);
    }
    // T243: a made-up GPU that writes keys and values back (madeUpHalf), one of them no finite number. In a cache kept in
    // float16 (this model's on a shared memory) and in a float32 one (halfKeys false: a grouped-query model's, T160, into
    // which the GPU's are widened); every block and step is put to the GPU (gpuSide), on one thread
    {
      const fast = { fixed: 10 * perToken, perToken: 0.05 * perToken, step: 0.2 * cpuStep };
      const LAYERS = plan.n_layers, ROW = plan.n_kv_heads * (plan.dim / plan.n_heads), FED = 150;  // blocks of 64, 64 and 22
      const wide = new Float16Array(1), narrow = new Uint16Array(wide.buffer);
      const float = (bits: number) => { narrow[0] = bits; return wide[0]; };
      const bitsOf = (floats: Float32Array) => new Uint32Array(floats.buffer, floats.byteOffset, floats.length);
      const same = (a: Float32Array, b: Float32Array) => { const x = bitsOf(a), y = bitsOf(b); return x.length === y.length && x.every((word, i) => word === y[i]); };
      const sameKv = (a: { keys: Float32Array; values: Float32Array }, b: { keys: Float32Array; values: Float32Array }) => same(a.keys, b.keys) && same(a.values, b.values);
      // what the cache holds of count positions the made-up GPU wrote back, whose place in their request at(p) gives
      const madeUp = (count: number, at: (p: number) => number) => {
        const side = (s: number) => Float32Array.from({ length: LAYERS * count * ROW }, (_, j) =>
          float(madeUpHalf(s * LAYERS + Math.floor(j / (count * ROW)), at(Math.floor(j / ROW) % count), j % ROW)));
        return { keys: side(0), values: side(1) };
      };
      const notFinite = (where: string) => new RegExp(`^prompts on the CPU \\(the GPU computed keys or values that are not finite numbers \\(NaN or infinity\\) ${where}\\)`);
      const NAN = 0x7e00, INF = 0x7c00, MINUS_INF = 0xfc00;
      const names: Record<number, string> = { [NAN]: "a NaN", [INF]: "+inf", [MINUS_INF]: "-inf", 0x7c01: "a NaN of the smallest mantissa", 0xffff: "a NaN of every bit" };
      // one key or one value: of the first layer and of the last, of the request's first position and of its last, in the
      // first column and in the last, each of the three kinds on either side
      const BAD = [{ side: 0, layer: 0, token: 0, column: 0, bits: NAN }, { side: 0, layer: 1, token: 1, column: 1, bits: INF },
        { side: 0, layer: 0, token: 1, column: 0, bits: MINUS_INF }, { side: 1, layer: 0, token: 0, column: 1, bits: INF },
        { side: 1, layer: 1, token: 1, column: 1, bits: NAN }, { side: 1, layer: 1, token: 0, column: 0, bits: MINUS_INF },
        { side: 1, layer: 0, token: 1, column: 0, bits: 0x7c01 }, { side: 0, layer: 1, token: 0, column: 1, bits: 0xffff }];
      const said = (bad: typeof BAD[number]) => `${names[bad.bits]} in a ${bad.side ? "value" : "key"} of the ${bad.layer ? "last" : "first"} layer, the ${bad.token ? "last" : "first"} position, the ${bad.column ? "last" : "first"} column`;
      for (const halfKeys of [true, false]) {
        const cache = halfKeys ? "a float16 cache" : "a float32 cache";
        const open = (kv: any) => {
          const gpu = () => {
            const fake = new Worker(FAKE, { eval: true, workerData: { ...fast, kv } });
            return faced(fake);
          };
          return createForward({ memory, base, size, kernels, plan, spawn, halfKeys, ...(kv ? { gpu } : {}) });
        };
        const ready = async (kv: any) => {
          const engine = open(kv);
          await engine.setThreads(1);
          await engine.gpu;
          engine.gpuSide = "gpu";
          return engine;
        };
        // the CPU alone: what a prompt refused from its first block on is to leave. (The cache is the kind asked for: the
        // CPU's own keys are float16 numbers in the one, and not all of them in the other)
        const cpu = open(null);
        await cpu.setThreads(1);
        feed(cpu, FED);
        const cpuKv = cpu.keysAndValues(0, FED);
        cpu.release();
        expect(`T243, ${cache}: the CPU's own keys are ${halfKeys ? "" : "not all "}float16 numbers`, cpuKv.keys.every((x: number) => Math.f16round(x) === x), halfKeys);
        // every block finite: all taken, and the cache holds what the GPU wrote, to the bit
        {
          const engine = await ready({ stale: NAN });
          const tokens = feed(engine, FED)[1], got = engine.keysAndValues(0, FED), status = engine.gpuStatus;
          await engine.release();
          // (T243's review: and the positions after the last block's 22, bad ones in the read-back buffer's, are left alone)
          expect(`T243, ${cache}: a prompt of finite keys and values is taken whole, as the GPU wrote it (${status})`,
            [tokens, sameKv(got, madeUp(FED, (p) => p % 64)), /not finite/.test(status ?? "")], [FED, true, false]);
        }
        // the first block refused: nothing on the GPU, the cache the CPU's own, and the next prompt on the CPU too
        const outcomes = [];
        for (const bad of BAD) {
          const engine = await ready({ request: "prompt", at: 1, bad });
          const tokens = feed(engine, FED)[1], got = engine.keysAndValues(0, FED), status = engine.gpuStatus, next = feed(engine, FED)[1];
          await engine.release();
          outcomes.push(`${names[bad.bits]}: ${tokens}`);
          expect(`T243, ${cache}, a block of the prompt with ${said(bad)}: refused, the cache the CPU's own, the next prompt on the CPU (${status})`,
            [tokens, sameKv(got, cpuKv), notFinite("in a block of the prompt at position 0").test(status ?? ""), next], [0, true, true, 0]);
        }
        // the second block refused: the first stays as the GPU wrote it, and the CPU goes on from it as it would have
        // (a GPU whose first block is taken and whose side is then the CPU's)
        {
          const engine = await ready({});
          engine.newGeneration();
          engine.forwardMany(prompt(FED).slice(0, 64), 0);
          engine.gpuSide = "cpu";
          for (let at = 64; at < FED; at += 16) engine.forwardMany(prompt(FED).slice(at, Math.min(at + 16, FED)), at);
          const want = engine.keysAndValues(0, FED);
          await engine.release();
          const bad = BAD[4], refused = await ready({ request: "prompt", at: 2, bad });
          const tokens = feed(refused, FED)[1], got = refused.keysAndValues(0, FED), status = refused.gpuStatus;
          await refused.release();
          outcomes.push(`the second block: ${tokens}`);
          expect(`T243, ${cache}, the second block with ${said(bad)}: refused, the first block the GPU's, the rest the CPU's from it (${status})`,
            [tokens, sameKv(got, want), notFinite("in a block of the prompt at position 64").test(status ?? "")], [64, true, true]);
        }
        say(`T243, ${cache}: tokens on a GPU of a prompt of ${FED} whose keys or values hold ${outcomes.join(", ")}`);
        // the steps: a prompt of 16 and a request of 4 on the GPU (taken: the cache holds them), then a request refused:
        // nothing of it written (the cache at its positions as it was, and not the GPU's), the GPU stopped, and the CPU's
        // step from there what it is after a GPU that only stopped taking steps
        const fed = prompt(16), history = [...fed, 100, 101, 102, 103, 104];
        const ask = (engine: any, token: number, pos: number) => engine.generateMany(token, pos, history.slice(0, pos + 1).slice(-64), pos + 1, 4, 0, 0.9, 1, [], []) ?? null;
        const begin = async (kv: any) => {
          const engine = await ready(kv);
          engine.newGeneration();
          engine.forwardMany(fed, 0);
          return [engine, ask(engine, 100, 16)];
        };
        const [good, first] = await begin({ stale: NAN });
        const taken = good.keysAndValues(16, 4);
        good.gpuSide = "cpu";
        good.forward(104, 20);
        const want = good.keysAndValues(0, 21);
        await good.release();
        expect(`T243, ${cache}: steps of finite keys and values are taken as the GPU wrote them`, [first, sameKv(taken, madeUp(4, (p) => p))], [[101, 102, 103, 104], true]);
        // (T243's review) a request that stops early, at a stop token: 2 of the 4 steps, the positions after them bad ones in the
        // read-back buffer: only the 2 are looked at and taken
        {
          const [engine, early] = await begin({ stale: NAN, stopAfter: 2 });
          const got = engine.keysAndValues(16, 2), status = engine.gpuStatus, sampled = engine.gpuSampled;
          await engine.release();
          expect(`T243, ${cache}: a request that stops after 2 of 4 steps takes the 2 (${status})`,
            [early, sameKv(got, madeUp(2, (p) => p)), sampled, /not finite/.test(status ?? "")], [[101, 102], true, 2, false]);
        }
        const steps = [];
        for (const bad of BAD) {
          const [engine, before] = await begin({ request: "tokens", at: 2, bad });
          const was = engine.keysAndValues(20, 4), second = ask(engine, 104, 20), now = engine.keysAndValues(20, 4), status = engine.gpuStatus;
          const third = ask(engine, 104, 20), sampled = engine.gpuSampled;
          engine.forward(104, 20);
          const got = engine.keysAndValues(0, 21), finite = engine.logits().every((x: number) => Number.isFinite(x));
          await engine.release();
          steps.push(`${names[bad.bits]}: ${JSON.stringify(second)}`);
          expect(`T243, ${cache}, steps with ${said(bad)}: the request refused whole, nothing of it written, the GPU stopped, the CPU's step from its own cache (${status})`,
            [before, second, sameKv(was, now), sameKv(now, madeUp(4, (p) => p)), notFinite("in a step at position 20").test(status ?? ""), third, sampled, sameKv(got, want), finite],
            [[101, 102, 103, 104], null, true, false, true, null, 4, true, true]);
        }
        say(`T243, ${cache}: the second request for steps of a GPU whose keys or values hold ${steps.join(", ")}`);
      }
    }
    // T205: the next model is read after the GPU's worker let go of its device (an iPhone's tab went down in
    // /benchmark/'s rounds where the one before still held it). release() waits for its "ended": a slow let-go of 400 ms
    // is waited for; one that never comes is given up after 5 s and the worker terminated; a model let go while its GPU
    // is getting ready waits the same (the late "ready" after the stop changes nothing)
    {
      const fast = { fixed: 10 * perToken, perToken: 0.05 * perToken, step: 0.2 * cpuStep };
      const released = async (more: Record<string, any>, ready = true) => {
        let exited = false;
        const gpu = () => {
          const fake = new Worker(FAKE, { eval: true, workerData: { ...fast, ...more } });
          fake.once("exit", () => { exited = true; });
          return faced(fake);
        };
        const warned = console.warn;
        console.warn = () => {};  // the line forward.js writes of a worker that did not end
        const engine = createForward({ memory, base, size, kernels, plan, gpu });
        if (ready) await engine.gpu;
        const began = performance.now(), ended = await engine.release(), ms = performance.now() - began;
        console.warn = warned;
        await new Promise((resolve) => setTimeout(resolve, 300));
        say(`T205: a GPU's worker ${more.endAfter === Infinity ? "that never ends" : `ending ${more.endAfter} ms after the stop`}` +
          `${ready ? "" : ", stopped while it got ready"}: release() ${ended ? "saw it end" : "gave it up"} in ${ms.toFixed(0)} ms` +
          `, the worker ${exited ? "gone" : "still there"}; status ${engine.gpuStatus}`);
        return { ended, ms, exited, status: engine.gpuStatus };
      };
      const slow = await released({ endAfter: 400 });
      expect("release() waits for a slow GPU's worker to end", [slow.ended, slow.ms >= 380 && slow.ms < 2500, slow.exited], [true, true, true]);
      const hung = await released({ endAfter: Infinity });
      expect("release() gives up a GPU's worker that never ends after 5 s, and terminates it",
        [hung.ended, hung.ms >= 4900 && hung.ms < 7000, hung.exited], [false, true, true]);
      const early = await released({ endAfter: 200 }, false);
      expect("a model let go while its GPU gets ready: waited for, and the late ready ignored",
        [early.ended, early.ms >= 180 && early.ms < 2500, early.exited, /WebGPU/.test(early.status ?? "") && !/CPU/.test(early.status ?? "")], [true, true, true, false]);
    }
    // T548 (T205 undone, the owner's choice): a browser that does not say the device's memory (Safari, Firefox) has its
    // steps on the GPU as any other; the engine is told nothing of the memory (memoryUnsaid is gone)
    {
      const fast = { fixed: 10 * perToken, perToken: 0.05 * perToken, step: 0.2 * cpuStep };
      const gpu = () => {
        const fake = new Worker(FAKE, { eval: true, workerData: fast });
        return faced(fake);
      };
      const outcome = async () => {
        const engine = createForward({ memory, base, size, kernels, plan, spawn, gpu });
        await engine.setThreads(1);
        await engine.gpu;
        const prompts = [1, 2, 3].map(() => feed(engine)[1]);
        const written = [1, 2, 3].map(() => write(engine));
        const got = { planned: engine.gpuTokensPlanned, why: engine.gpuTokensWhyNot, prompts, written, status: engine.gpuStatus };
        await engine.release();
        say(`T548: the steps whatever the browser says of its memory: ${JSON.stringify(got)}`);
        return got;
      };
      const said = await outcome();
      expect("the steps asked of the GPU, and taken there (no word of the device's memory reaches the engine)", [said.planned, (said.written.at(-1)?.[0] ?? 0) > 0], [true, true]);
    }
    // T152: Python's generate() through forward.js's external() (as the page's worker has it) on the made-up GPU far
    // faster: the steps go to it (Python draws the random numbers and hands the history over as the made-up GPU expects),
    // and the text and the counts are those of the steps
    {
      const { loadPyodide } = await import("pyodide");
      const py = await loadPyodide();
      await py.loadPackage("numpy", { messageCallback: () => {} });
      placePython(py, treeOf());
      placeKernels(py, treeOf());
      py.FS.writeFile("tokenizer.bin", fs.readFileSync(tokenizer));
      const line = { fixed: 60 * perToken, perToken: 2 * perToken, step: 0.2 * cpuStep };
      const gpuOf = (workerData: Record<string, any>) => () => {
        const fake = new Worker(FAKE, { eval: true, workerData });
        return faced(fake);
      };
      // (T205's review: its worker says ended 300 ms after the stop, for the release through Python below)
      const outside = external({ memory, base, size, kernels, gpu: gpuOf({ ...line, endAfter: 300 }) });
      py.globals.set("OUTSIDE", outside);
      py.globals.set("OPTIONS", py.toPy(options));
      py.runPython(`from llm import Llama\nllama = Llama(None, open("tokenizer.bin", "rb").read(), kernels="simdkernel.so", backend=OUTSIDE, **OPTIONS)`);
      await outside.engine.gpu;
      const written = [];
      for (const settings of ["temperature=0.8, topp=0.9, repetition_penalty=1.1, seed=3", "temperature=0.0"]) {
        outside.engine.newGeneration();
        py.runPython(`text = "".join(llama.generate("こんにちは、今日は", steps=48, ${settings}))`);
        const stats = py.runPython("llama.stats").toJs({ dict_converter: Object.fromEntries });
        written.push({ sampled: stats.sampled, gpu: outside.engine.gpuSampled, prompt: stats.prompt_tokens, text: py.globals.get("text").length });
      }
      // T205's review: the release as the page's worker makes it (worker/load.js's load()): Llama.release() called from
      // JavaScript hands forward.js's promise back through Python, and the next model is read once it settles. An await
      // of anything else (None, a PyProxy) waits for nothing, and every other test here would still pass
      const pythonLlama = py.globals.get("llama");
      const releasedAt = performance.now(), released = pythonLlama.release?.();
      const promised = typeof released?.then === "function";
      const endedThrough = promised ? await released : undefined, releaseMs = performance.now() - releasedAt;
      pythonLlama.destroy();
      say(`T205: Llama.release() through Python: ${promised ? `a promise, ${endedThrough ? "its worker ended" : "not ended"} after ${releaseMs.toFixed(0)} ms` : `${released} (no promise)`}`);
      if (!(promised && endedThrough === true && releaseMs >= 280)) {
        failures.push(`Llama.release() through Python: ${promised ? `${endedThrough} after ${releaseMs.toFixed(0)} ms (its worker ends 300 ms after the stop)` : "no promise to wait for"}`);
      }
      say(`Python's generate() on the made-up GPU: ${JSON.stringify(written)}; status ${outside.engine.gpuStatus}`);
      written.forEach(({ sampled, gpu, prompt, text }, i) => {
        if (!(sampled === 48 - prompt && gpu >= sampled - 2 && text > 0)) {
          failures.push(`Python's generate() ${i ? "greedy" : "sampled"}: ${sampled} sampled, ${gpu} on the GPU, ${text} characters`);
        }
      });
      // T152's review: the same through Python on a GPU that fails on its second request. generateMany gives the steps
      // back (null), and Python takes them on the CPU: the generation goes on whole (Pyodide makes JavaScript's null
      // jsnull, not None, unless asked: generateMany says undefined, which is None)
      const failing = external({ memory, base, size, kernels, gpu: gpuOf({ ...line, failTokensAt: 2 }) });
      py.globals.set("OUTSIDE", failing);
      py.runPython(`llama = Llama(None, open("tokenizer.bin", "rb").read(), kernels="simdkernel.so", backend=OUTSIDE, **OPTIONS)`);
      await failing.engine.gpu;
      failing.engine.newGeneration();
      let broke = null;
      try {
        py.runPython(`text = "".join(llama.generate("こんにちは、今日は", steps=48, temperature=0.8, topp=0.9, repetition_penalty=1.1, seed=3))`);
      } catch (error) {
        broke = String((error as Error)?.message ?? error).split("\n").filter(Boolean).at(-1);
      }
      const after = py.runPython("llama.stats").toJs({ dict_converter: Object.fromEntries });
      py.runPython("llama.release()");
      say(`Python's generate() on a GPU that fails on its second request: ${broke ?? `${after.sampled} sampled, ${failing.engine.gpuSampled} on the GPU`}; status ${failing.engine.gpuStatus}`);
      if (broke || !(after.sampled === 48 - after.prompt_tokens && failing.engine.gpuSampled === 4 && /failed on a token/.test(failing.engine.gpuStatus ?? ""))) {
        failures.push(`Python's generate() on a GPU that fails: ${broke ?? `${after.sampled} sampled, ${failing.engine.gpuSampled} on the GPU, ${failing.engine.gpuStatus}`}`);
      }
    }
  }
}
