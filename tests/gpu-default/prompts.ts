// gpu-default/prompts.ts (T742): prompt & thread-search checks split from tests/gpu/gpu-default-check.ts.
import { Worker } from "node:worker_threads";
import { FAKE, faced } from "./fake-gpu.ts";

export async function runPrompts({ memory, base, size, plan, quick, createForward, endSearch, timePrompts, pathTable, kernels, spawn, say, failures, PROMPT, feed, perToken, run, expect, all, tokenClock, root, path, runtimeUrl }: any) {
  // T458 (--quick, the light suite's): the far faster GPU's prompts above and steps below alone, which fail where the
  // engine forgets to tell the GPU's side what happened (run() and cpuWrote, forward() and the CPU's steps timed,
  // newGeneration() and generationBegan); the rest only with the whole check
  if (!quick) {
    // a GPU far slower: 60 fixed and twice the CPU's a token
    {
      const tokens = (await run("a GPU far slower", 60, 2, 12)).seen.map(([, t]: [number, number]) => t);
      expect("every prompt on the CPU but the GPU's check, its first block", tokens, [0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0]);
    }
    // a GPU faster from 36 tokens on (30 fixed, a tenth of the CPU's a token): whole blocks on the GPU, the last block of
    // 38 either way; the check must cost little (the first version of T148: about three times here)
    {
      const { seen } = await run("a GPU faster from 36 tokens", 30, 0.1, 12);
      const normal = seen.slice(1, 8).map(([ms]: [number, number]) => ms).sort((a: number, b: number) => a - b)[3], check = seen[8][0];
      expect("the check: the last 32 tokens on the CPU", seen[8][1], PROMPT - 38);
      if (!(check <= 1.5 * normal)) failures.push(`the check took ${check.toFixed(0)} ms, the others ${normal.toFixed(0)} (more than 1.5 times)`);
    }
    // T455: the GPU's side times its blocks by the engine's clock (createForward's clock), not a clock of its own: an
    // engine on one thread with no search reads its clock only there
    {
      let reads = 0;
      const line = { fixed: 10 * perToken, perToken: 0.05 * perToken, failAt: 0 };
      const gpu = () => {
        const fake = new Worker(FAKE, { eval: true, workerData: line });
        return faced(fake);
      };
      const engine = createForward({ memory, base, size, kernels, plan, spawn, gpu, clock: () => (reads++, performance.now()) });
      await engine.setThreads(1);
      await engine.gpu;
      const tokens = [feed(engine)[1], feed(engine)[1]];
      engine.release();
      say(`T455, the engine's clock: read ${reads} times over two prompts (tokens on the GPU ${tokens.join(" ")})`);
      expect("T455: the second prompt on the GPU", tokens, [0, PROMPT]);
      if (!reads) failures.push("T455: the GPU's side timed the prompts by a clock other than the engine's");
    }
    // T184: the page path of /benchmark/, as worker/timing.js's timedPaths times it (2 rounds here), and its table
    const paths = (engine: any) => {
      const ready = engine.gpuReady;  // as timedPaths: what the GPU was before the sides were timed
      const rows = timePrompts(engine, { words: [100, 101, 102, 103, 104], counts: [64, 256], rounds: 2 });
      const gpu = ready ? { seconds: 0, matrices: "made up", attention: "made up", ...(engine.gpuWhyNot ? { lost: engine.gpuWhyNot } : {}) }
        : { why: engine.gpuWhyNot };
      return { rows, table: pathTable({ threads: engine.threads, gpu, status: engine.gpuStatus, rows }) };
    };
    {
      const { more } = await run("the page path, a GPU far faster", 10, 0.05, 0, async (engine: any) => paths(engine));
      say(more.table);
      expect("the GPU's side all on the GPU", more.rows.map((row: any) => row.gpu.gpuTokens), [64, 256]);
      expect("as chosen: the GPU", more.rows.map((row: any) => row.chosen.gpuTokens), [64, 256]);
      expect("the CPU's side on the CPU", more.rows.map((row: any) => row.cpu.gpuTokens), [0, 0]);
      if ((more.table.match(/×/g) ?? []).length !== 2) failures.push("the page path: a ratio a prompt where the GPU ran them");
    }
    {
      const { more } = await run("the page path, a GPU that fails on its sixth block", 10, 0.05, 0, async (engine: any) => paths(engine), 6);
      say(more.table);
      // the sixth block is the first of 256's warm-up: 64's GPU side ran whole before it, 256's on the CPU after it
      expect("the GPU's cell of 256 empty, with why", more.rows.map((row: any) => row.gpu.skip), [undefined, "the GPU failed on a block of the prompt"]);
      if (/×/.test(more.table) || !more.table.includes("WebGPU stopped while timed")) failures.push("the page path: a ratio, or no word of the GPU that stopped");
    }
    {
      const engine = createForward({ memory, base, size, kernels, plan, spawn });
      await engine.setThreads(1);
      const { rows, table } = paths(engine);
      engine.release();
      say(table);
      expect("no GPU: the CPU's side alone", rows.map((row: any) => [row.chosen.same, row.gpu.skip]), [["cpu", "no WebGPU in a worker here"], ["cpu", "no WebGPU in a worker here"]]);
    }
    // T190: the page path is timed on the model page's number of threads. A search from the logical cores runs to its end
    // (endSearch), on generations of few logits each (the owner's Android timed it on 1 thread where the page runs 4:
    // T184 stopped the search after 8 generations); a count the model page remembers is taken as is, with no search
    {
      const engine = createForward({ memory, base, size, kernels, plan, spawn });
      let chose = 0, tokens = 0;
      await engine.findThreads({ from: 2, chose: (count: number) => (chose = count) });
      // a generation of 6 tokens with logits: a comparison takes 20 of them, so more than 3 generations
      const write = () => { for (let pos = 0; pos < 6; pos++, tokens++) engine.forward(100 + pos, pos, true); };
      const ended = await endSearch(engine, write);
      const log = engine.searchLog.map(({ best, candidate, faster }: any) => `${best} or ${candidate}: ${faster ? candidate : best}`);
      engine.release();
      say(`the search to its end: ${ended.threads} threads after ${ended.generations} generations of 6 tokens (${log.join(", ")}), the search chose ${chose}`);
      expect("the search ended", [ended.ended, engine.searching], [true, false]);
      expect("timed on the count the search chose", ended.threads, chose);
      if (!log.length) failures.push("the search to its end: no comparison made");
    }
    {
      const engine = createForward({ memory, base, size, kernels, plan, spawn });
      let tokens = 0;
      await engine.findThreads({ from: 2, remembered: 3 });
      const ended = await endSearch(engine, () => tokens++);
      engine.release();
      expect("a count the model page remembers: no search, that count", [ended.threads, ended.generations, tokens], [3, 0, 0]);
    }
    // T199: the search's verdict stands where one block of 4 timed tokens is slowed whole (a collection of the garbage,
    // another tab). On a made-up clock (forward.js's clock) a token of n threads takes ms[n], and in every comparison the
    // tokens of one block (0 and 3 are the best count's, 1 and 2 the candidate's) take 3 times as long: the owner's
    // Android (4 threads fastest, from its 8 logical cores) and CI's runner where 2 threads were 1.3 times as fast as 1
    // (the upper median chose 1 twice, T190's review)
    for (const [name, ms, from, want] of [["the owner's Android", { 1: 16.4, 2: 10.5, 4: 8.8, 8: 12 } as Record<number, number>, 8, 4],
                                          ["CI's runner", { 1: 13, 2: 10, 4: 11 } as Record<number, number>, 4, 2]] as const) {
      const chosen = [];
      for (const slowed of [null, 0, 1, 2, 3]) {
        let engine: any = null, comparison = -1, token = 0;
        // (the search reads the clock as a token starts and as it ends: tests/fakes/token-clock.ts)
        const clock = tokenClock(() => {
          // the end of a token: its count is the one the engine runs it on. No helper is started on the way to the
          // count wanted (the search goes down from counts whose helpers findThreads started), so a comparison's 20 tokens
          // are its 4 blocks of 5. (A count past ms: a search gone the wrong way)
          if (engine.searchLog.length !== comparison) [comparison, token] = [engine.searchLog.length, 0];
          const block = Math.floor(token++ / 5);
          return (ms[engine.threads] ?? 30) * (block === slowed ? 3 : 1);
        });
        engine = createForward({ memory, base, size, kernels, plan, spawn, clock });
        await engine.findThreads({ from });
        const ended = await endSearch(engine, () => { for (let pos = 0; pos < 6; pos++) engine.forward(100 + pos, pos, true); });
        const log = engine.searchLog.map(({ best, candidate, faster }: any) => `${best} or ${candidate}: ${faster ? candidate : best}`);
        engine.release();
        chosen.push(`${slowed === null ? "none slowed" : `block ${slowed} slowed`}: ${ended.threads} (${log.join(", ")})`);
        expect(`${name}, ${slowed === null ? "no block" : `block ${slowed}`} slowed 3 times: the count chosen`, [ended.ended, ended.threads], [true, want]);
      }
      say(`the search on a made-up clock, ${name}: ${chosen.join("; ")}`);
    }
    // T223: the owner's Android's writing of llm-jp-3 150M on the CPU alone (/benchmark/, site d531cd5): 1 thread 110,
    // 2 123, 4 38.6, 8 32.3 tok/s; as ms a token
    const LLM_JP: Record<number, number> = { 1: 1000 / 110, 2: 1000 / 123, 4: 1000 / 38.6, 8: 1000 / 32.3 };
    const generation = (engine: any) => {
      engine.newGeneration();
      for (let pos = 0; pos < 6; pos++) engine.forward(100 + pos, pos, true);
    };
    const verdicts = (engine: any) => engine.searchLog.map(({ best, candidate, faster, whileGpu }: any) => `${best} or ${candidate}: ${faster ? candidate : best}${whileGpu ? " (GPU getting ready)" : ""}`);
    {
      let engine: any = null;
      engine = createForward({ memory, base, size, kernels, plan, spawn, clock: tokenClock(() => LLM_JP[engine.threads] ?? 40) });
      const told: number[] = [];
      await engine.findThreads({ from: 8, chose: (count: number) => told.push(count) });
      const ended = await endSearch(engine, () => generation(engine));
      say(`T223, llm-jp-3 150M of the owner's Android on a made-up clock: ${ended.threads} (${verdicts(engine).join(", ")})`);
      engine.release();
      expect("T223: llm-jp-3 150M of the owner's Android from its 8 logical cores: 2 threads, remembered", [ended.threads, told], [2, [2]]);
    }
    {
      // the GPU gets ready when told; until then a token's times are those beside it (4 fastest), then llm-jp's
      let engine: any = null, gpuReady = false, fake: any = null;
      const beside: Record<number, number> = { 1: 16, 2: 12, 4: 8, 8: 10 };
      const gpu = () => {
        fake = new Worker(FAKE, { eval: true, workerData: { fixed: 1e3, perToken: 1e3, readyOnGo: true } });
        return faced(fake);
      };
      engine = createForward({ memory, base, size, kernels, plan, spawn, gpu, clock: tokenClock(() => (gpuReady ? LLM_JP : beside as Record<number, number>)[engine.threads] ?? 40) });
      const told: number[] = [];
      await engine.findThreads({ from: 8, chose: (count: number) => told.push(count) });
      const turn = () => new Promise((resolve) => setTimeout(resolve, 0));
      for (let g = 0; g < 200 && engine.searching; g++) {
        generation(engine);
        await turn();
      }
      const beforeReady = { threads: engine.threads, told: [...told], searched: engine.searchLog.length };
      for (let g = 0; g < 3; g++) generation(engine);  // no search begins while the GPU gets ready
      const idle = engine.searching || engine.searchLog.length !== beforeReady.searched;
      fake!.postMessage({ type: "go" });
      await engine.gpu;
      gpuReady = true;
      for (let g = 0; g < 200 && (g === 0 || engine.searching); g++) {
        generation(engine);
        await turn();
      }
      say(`T223, a search while the GPU gets ready: ${beforeReady.threads} then ${engine.threads}, remembered ${JSON.stringify(told)} (${verdicts(engine).join(", ")})`);
      const log = engine.searchLog, after = engine.threads;
      engine.release();  // (one thread from here on)
      expect("T223: while the GPU gets ready, the search's 4 used and not remembered", [beforeReady.threads, beforeReady.told], [4, []]);
      expect("T223: no search begins while the GPU gets ready", idle, false);
      expect("T223: the verdicts beside the GPU marked, those after it not", log.map((v: any) => v.whileGpu),
        log.map((_: any, i: number) => i < beforeReady.searched));
      expect("T223: searched again once the GPU is ready: 2, remembered", [after, told], [2, [2]]);
    }
    {
      // T240: the GPU ready inside a generation. The first search ends beside the GPU's getting ready (4, not remembered);
      // the next generation writes 3 tokens, the GPU is ready, and the same generation goes on: the search begins at its
      // next token (not at the next generation's head) and ends in it, 2 remembered
      let engine: any = null, gpuReady = false, fake: any = null;
      const beside: Record<number, number> = { 1: 16, 2: 12, 4: 8, 8: 10 };
      const gpu = () => {
        fake = new Worker(FAKE, { eval: true, workerData: { fixed: 1e3, perToken: 1e3, readyOnGo: true } });
        return faced(fake);
      };
      engine = createForward({ memory, base, size, kernels, plan, spawn, gpu, clock: tokenClock(() => (gpuReady ? LLM_JP : beside as Record<number, number>)[engine.threads] ?? 40) });
      const told: number[] = [];
      await engine.findThreads({ from: 8, chose: (count: number) => told.push(count) });
      const turn = () => new Promise((resolve) => setTimeout(resolve, 0));
      for (let g = 0; g < 200 && engine.searching; g++) {
        generation(engine);
        await turn();
      }
      const before = { threads: engine.threads, told: [...told], searched: engine.searchLog.length };
      engine.newGeneration();
      for (let pos = 0; pos < 3; pos++) engine.forward(100 + pos, pos, true);
      const idle = engine.searching || engine.searchLog.length !== before.searched;
      fake!.postMessage({ type: "go" });
      await engine.gpu;
      gpuReady = true;
      engine.forward(103, 3, true);  // the generation goes on: no newGeneration() from here
      const began = engine.searching;
      for (let t = 0; t < 600 && engine.searching; t++) {
        engine.forward(100 + (t % 6), t % 6, true);
        if (t % 6 === 5) await turn();
      }
      say(`T240, the GPU ready inside a generation: ${before.threads} then ${engine.threads}, remembered ${JSON.stringify(told)} (${verdicts(engine).join(", ")})`);
      const log = engine.searchLog, after = engine.threads;
      engine.release();
      expect("T240: beside the GPU's getting ready, the search's 4 used and not remembered", [before.threads, before.told], [4, []]);
      expect("T240: no search begins inside a generation while the GPU gets ready", idle, false);
      expect("T240: the search begins at the token after the GPU is ready, inside the generation", began, true);
      expect("T240: ...and ends in it: 2, remembered, its verdicts not marked", [after, told, log.slice(before.searched).map((v: any) => v.whileGpu)], [2, [2], [false, false]]);
    }
    {
      // T239: the owner's PC's llm-jp-3 150M (2 threads 171 tok/s, 8 threads 158; 1, 4 and 16 made up to agree with its
      // verdicts "16 or 8: 8, 8 or 4: 8"): the 8 the page remembers there is left for 2, by the quarter (8 or 2)
      const PC: Record<number, number> = { 1: 1000 / 100, 2: 1000 / 171, 4: 1000 / 150, 8: 1000 / 158, 16: 1000 / 120 };
      let engine: any = null;
      engine = createForward({ memory, base, size, kernels, plan, spawn, clock: tokenClock(() => PC[engine.threads] ?? 40) });
      const told: number[] = [];
      await engine.findThreads({ from: 16, remembered: 8, chose: (count: number) => told.push(count) });
      const turn = () => new Promise((resolve) => setTimeout(resolve, 0));
      for (let g = 0; g < 200 && (g === 0 || engine.searching); g++) {
        generation(engine);
        await turn();
      }
      const after = engine.threads, log = verdicts(engine);
      say(`T239, a remembered 8 on the owner's PC's times: ${after}, remembered ${JSON.stringify(told)} (${log.join(", ")})`);
      engine.release();
      expect("T239: a remembered 8 on the owner's PC: 8 or 2 after 8 or 4, then 2 remembered", [log, after, told], [["8 or 4: 8", "8 or 2: 2", "2 or 1: 2"], 2, [2]]);
    }
    {
      // a count remembered from an earlier visit (4, the owner's Android's) is searched again on the first generation
      let engine: any = null;
      engine = createForward({ memory, base, size, kernels, plan, spawn, clock: tokenClock(() => LLM_JP[engine.threads] ?? 40) });
      const told: number[] = [];
      await engine.findThreads({ from: 8, remembered: 4, chose: (count: number) => told.push(count) });
      const idle = engine.searching;
      generation(engine);
      const began = engine.searching;
      const turn = () => new Promise((resolve) => setTimeout(resolve, 0));
      for (let g = 0; g < 200 && engine.searching; g++) {
        generation(engine);
        await turn();
      }
      const after = engine.threads;
      say(`T223, a remembered 4 on its first generation: ${after}, remembered ${JSON.stringify(told)} (${verdicts(engine).join(", ")})`);
      engine.release();
      expect("T223: a remembered count: no search as it loads, one on the first generation, 2 remembered", [idle, began, after, told], [false, true, 2, [2]]);
    }
    {
      const { threadsKey } = await import(path.join(root, "src/bench.ts"));
      const device = { hardwareConcurrency: 8, deviceMemory: 8, userAgent: "made up" };
      expect("T223: the page remembers the count one a model", threadsKey("llm-jp-3-150m", device) !== threadsKey("tiny-lm", device), true);
    }
    // T190's review: a software thread that stops in the search (T120: the engine gives its helpers up and goes on with
    // one) leaves found at 1 as well, so "fewer than found" never says it: the page path's head reads lostThreads. This
    // helper takes a chunk and ends without counting it (threads-check's)
    {
      const { WAKE, COUNTER, ACTIVE, CONTROL_BYTES } = await import(runtimeUrl("jobs.ts"));
      const dying = ({ memory: shared, share }: { memory: WebAssembly.Memory; share: number }) => new Promise((resolve) => {
        const helper = new Worker(`
          const { parentPort, workerData: { memory, share, WAKE, COUNTER, ACTIVE, CONTROL_BYTES } } = require("node:worker_threads");
          const ctl = new Int32Array(memory.buffer, 0, CONTROL_BYTES / 4);
          parentPort.postMessage("ready");
          for (let gen = Atomics.load(ctl, WAKE + share); ; gen = Atomics.load(ctl, WAKE + share)) {
            Atomics.wait(ctl, WAKE + share, gen);
            if (Atomics.load(ctl, WAKE + share) & 1) continue;
            Atomics.add(ctl, ACTIVE, 1);
            Atomics.add(ctl, COUNTER, 1);  // a chunk taken, never done
            process.exit(0);
          }`, { eval: true, workerData: { memory: shared, share, WAKE, COUNTER, ACTIVE, CONTROL_BYTES } });
        helper.once("message", () => resolve({ terminate: () => helper.terminate() }));
      });
      const engine = createForward({ memory, base, size, kernels, plan, spawn: dying, stalledMs: 300 });
      await engine.findThreads({ from: 2 });
      const warned = console.warn;
      console.warn = () => {};  // the one line forward.js writes about it
      const ended = await endSearch(engine, () => { for (let pos = 0; pos < 6; pos++) engine.forward(100 + pos, pos, true); });
      console.warn = warned;
      const lost = engine.lostThreads;
      engine.release();
      expect("a software thread that stops in the search: one thread, found 1 too, lostThreads", [ended.threads, ended.found, lost], [1, 1, true]);
    }
  }
}
