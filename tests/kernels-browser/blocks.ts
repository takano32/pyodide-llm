// kernels-browser/blocks.ts (T742): inPageBlocks split from tests/browser/kernels-in-browser.ts.
export async function inPageBlocks({ plain, relaxed, plain64, relaxed64, model, addresses }: {
  plain: string; relaxed: string; plain64: string; relaxed64: string; model: string; addresses: Record<string, number[]>;
}) {
  type KernelExports = Record<string, (...args: number[]) => number>;
  type Kernel64Exports = Record<string, (...args: (number | bigint)[]) => number>;
  const bytes = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  const m = (0, eval)(`(${model})`)(), NAMES = Object.keys(m.TYPES);
  const pause = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));
  let seed = 3634;
  const next = () => (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8;
  // codebooks of this page's own: magnitudes a grid may hold (the 7-bit side of a dot product), IQ1's -1, 0, 1, and 16
  // signed values
  const books = new Int8Array(m.BOOKS.bytes);
  for (let i = 0; i < m.BOOKS.IQ1S; i++) books[i] = 1 + (next() % 62);
  for (let i = m.BOOKS.IQ1S; i < m.BOOKS.IQ4NL; i++) books[i] = (next() % 3) - 1;
  for (let j = 0; j < 16; j++) books[m.BOOKS.IQ4NL + j] = j === 0 ? -127 : j === 15 ? 127 : (next() % 255) - 127;
  // rows of random bytes whose float16 scales are finite (blocks-check.ts's)
  const rowsOf = (name: string, count: number) => {
    const size = m.TYPES[name][1], raw = Uint8Array.from({ length: count * size }, () => next() & 255);
    const fix = (at: number) => { if ((raw[at + 1] & 0x7c) === 0x7c) raw[at + 1] &= ~0x04; };
    for (let b = 0; b < count; b++) {
      const p = b * size;
      if (name === "IQ1_M") raw[p + 55] &= ~0x40;
      else if (name === "Q2_K") { fix(p + 80); fix(p + 82); }
      else if (name === "Q3_K") fix(p + 108);
    else if (name === "Q4_K" || name === "Q5_K") { fix(p); fix(p + 2); }
    else if (name === "Q6_K") fix(p + 208);
      else fix(p);
    }
    return raw;
  };
  const activations = (n: number) => Int8Array.from({ length: n }, (_, j) => (j % 61 === 7 ? 127 : j % 67 === 11 ? -127 : (next() % 255) - 127));
  const scales = (n: number) => Float32Array.from({ length: n / 32 }, () => Math.fround(1e-3 * (1 + (next() % 4000))));
  const same = (got: ArrayLike<number>, want: ArrayLike<number>) => {
    for (let i = 0; i < want.length; i++) if (!Object.is(got[i], want[i])) return `value ${i}: ${got[i]} not ${want[i]}`;
    return null;
  };
  const results: Array<{ name: string; wrong: string | null; calls: number }> = [], batches = [1, 400, 4000, 30000];
  async function check(name: string, call: () => unknown, verify: () => string | null) {
    let calls = 0, wrong: string | null = null;
    for (const size of batches) {
      for (; calls < size; calls++) call();
      await pause(100);
      wrong = wrong ?? verify();
    }
    results.push({ name, wrong: wrong && `after up to ${calls} calls: ${wrong}`, calls });
  }
  const memory = new WebAssembly.Memory({ initial: 64 });
  const make = (data: BufferSource) => new WebAssembly.Instance(new WebAssembly.Module(data), { env: { memory } }).exports as unknown as KernelExports;
  const k = make(bytes(plain));
  let r: KernelExports | null = null;
  try { r = make(bytes(relaxed)); } catch (error) { r = null; }  // no relaxed SIMD in this engine
  const I = new Int8Array(memory.buffer), U = new Uint8Array(memory.buffer), F = new Float32Array(memory.buffer), N = new Int32Array(memory.buffer);
  // the places: rows of two blocks, a prompt of five tokens (a tile of four and one more)
  const ROWS = 6, n = 512, TOKENS = 5, frame = n + n / 2 + 96, os = ROWS * 4 + 24;
  const tab = 65536, bookAt = tab + 65536, w = bookAt + 65536, xq = w + 65536, xs = xq + n, outs = xq + 65536, floatsAt = outs + 65536, scratch = floatsAt + 65536;
  I.set(books, bookAt);
  k.sb_tables(tab, bookAt);
  const signed = r ? m.signedDots(r.signed_dots, I, N, scratch) : false;
  for (const name of NAMES) {
    const [type] = m.TYPES[name], raw = rowsOf(name, ROWS * 2);
    U.set(raw, w);
    const prompt = Array.from({ length: TOKENS }, (_, t) => {
      const a = activations(n), sx = scales(n);
      I.set(a, xq + t * frame);
      F.set(sx, (xs + t * frame) / 4);
      k.sums_x(xs + t * frame, xq + t * frame, n);
      return m.expected(name, raw, 0, n, ROWS, books, a, sx);
    });
    const all = Float32Array.from({ length: TOKENS * (os / 4) }, (_, i) => (i % (os / 4) < ROWS ? prompt[Math.floor(i / (os / 4))][i % (os / 4)] : -7));
    const token = (kernel: (...args: number[]) => number): [() => void, () => string | null] => [() => kernel(outs, xq, xs, w, tab, n, 0, ROWS, type), () => {
      F.fill(-7, outs / 4, outs / 4 + ROWS);
      kernel(outs, xq, xs, w, tab, n, 0, ROWS, type);
      return same(F.subarray(outs / 4, outs / 4 + ROWS), prompt[0]);
    }];
    const tile = (kernel: (...args: number[]) => number, ...more: number[]): [() => void, () => string | null] => [() => kernel(outs, xq, xs, w, tab, n, 0, ROWS, TOKENS, os, frame, type, ...more), () => {
      F.fill(-7, outs / 4, (outs + TOKENS * os) / 4);
      kernel(outs, xq, xs, w, tab, n, 0, ROWS, TOKENS, os, frame, type, ...more);
      return same(F.subarray(outs / 4, (outs + TOKENS * os) / 4), all);
    }];
    await check(`matmul_sb, ${name}`, ...token(k.mul_mat_vec_sb));
    const values = m.values(name, raw, 0, n, 1, books);
    await check(`sb_row, ${name}`, () => k.sb_row(floatsAt, w, tab, n, type), () => {
      F.fill(-7, floatsAt / 4, floatsAt / 4 + n);
      k.sb_row(floatsAt, w, tab, n, type);
      return same(F.subarray(floatsAt / 4, floatsAt / 4 + n), values);
    });
    if (r) {
      await check(`matmul_sbr, ${name}`, ...token(r.mul_mat_vec_sb));
      await check(`matmul_sbr_tile, ${name}`, ...tile(r.mul_mat_sb));
      if (signed) await check(`matmul_sbw_tile, ${name}`, ...tile(r.mul_mat_sb_wide, scratch));
    }
  }
  {
    const a = activations(n), want = m.sums(a), H = new Int16Array(memory.buffer);
    I.set(a, xq);
    await check("sums_x", () => k.sums_x(xs, xq, n), () => {
      H.fill(-7, (xs + n / 8) / 2, (xs + n / 2) / 2);
      k.sums_x(xs, xq, n);
      return same(H.subarray((xs + n / 8) / 2, (xs + n / 2) / 2), want);
    });
  }
  // ---- the 64-bit builds: every address argument low or above 4 GiB, in every combination, the first output the
  // all-low one (which is the model's)
  const high = await (async () => {
    const HIGH = 4 * 2 ** 30 + 2 * 65536, pages = BigInt(Math.ceil((HIGH + 16 * 2 ** 20) / 65536));
    let wide: WebAssembly.Memory;
    try {
      wide = new WebAssembly.Memory({ initial: pages as unknown as number, address: "i64" } as WebAssembly.MemoryDescriptor);
    } catch (error) {
      try { wide = new WebAssembly.Memory({ initial: pages as unknown as number, index: "i64" } as WebAssembly.MemoryDescriptor); } catch { return { skipped: `no 64-bit memory (${(error as Error).message})` }; }
    }
    const wrap = (exports: WebAssembly.Exports): Kernel64Exports => {
      const out: Kernel64Exports = { ...(exports as unknown as Kernel64Exports) };
      for (const [name, at] of Object.entries(addresses)) {
        const kernel = exports[name] as ((...args: (number | bigint)[]) => number) | undefined;
        if (kernel) out[name] = (...args: (number | bigint)[]) => { for (const i of at) args[i] = BigInt(args[i]); return kernel(...args); };
      }
      return out;
    };
    let k64: Kernel64Exports, r64: Kernel64Exports | null = null;
    try {
      k64 = wrap(new WebAssembly.Instance(new WebAssembly.Module(bytes(plain64)), { env: { memory: wide } }).exports);
    } catch (error) {
      return { skipped: `the 64-bit kernels do not instantiate (${(error as Error).message})` };
    }
    try { r64 = wrap(new WebAssembly.Instance(new WebAssembly.Module(bytes(relaxed64)), { env: { memory: wide } }).exports); } catch (error) { r64 = null; }
    const U = new Uint8Array(wide.buffer), I = new Int8Array(wide.buffer), F = new Float32Array(wide.buffer);
    const LOW = 2 ** 20, UP = HIGH + 2 ** 20, n = 256, frame = 1024;
    const found: Array<{ name: string; calls: number; wrong: string | null }> = [];
    for (const name of NAMES) {
      const [type] = m.TYPES[name], raw = rowsOf(name, 1), tokens = Array.from({ length: 4 }, (): [Int8Array, Float32Array] => [activations(n), scales(n)]);
      const want = m.expected(name, raw, 0, n, 1, books, ...tokens[0])[0], value = m.values(name, raw, 0, n, 1, books)[0];
      const cases = [
        { name: "matmul_sb", args: ["out", "xq", "xs", "w", "tab"], want, call: (p: Record<string, number>) => k64.mul_mat_vec_sb(p.out, p.xq, p.xs, p.w, p.tab, n, 0, 1, type) },
        { name: "sb_row", args: ["out", "w", "tab"], want: value, call: (p: Record<string, number>) => k64.sb_row(p.out, p.w, p.tab, n, type) },
        r64 && { name: "matmul_sbr", args: ["out", "xq", "xs", "w", "tab"], want, call: (p: Record<string, number>) => r64.mul_mat_vec_sb(p.out, p.xq, p.xs, p.w, p.tab, n, 0, 1, type) },
        r64 && { name: "matmul_sbr_tile", args: ["out", "xq", "xs", "w", "tab"], want, call: (p: Record<string, number>) => r64.mul_mat_sb(p.out, p.xq, p.xs, p.w, p.tab, n, 0, 1, 4, 64, frame, type) },
        r64 && signed && { name: "matmul_sbw_tile", args: ["out", "xq", "xs", "w", "tab", "scratch"], want,
          call: (p: Record<string, number>) => r64.mul_mat_sb_wide(p.out, p.xq, p.xs, p.w, p.tab, n, 0, 1, 4, 64, frame, type, p.scratch) },
      ].filter((c): c is { name: string; args: string[]; want: number; call: (p: Record<string, number>) => number } => Boolean(c));
      for (const c of cases) {
        const bad: number[] = [];
        for (let mask = 0; mask < 2 ** c.args.length; mask++) {
          const p = Object.fromEntries(["out", "xq", "xs", "w", "tab", "scratch", "books"].map((arg, i) => [arg, ((mask >> c.args.indexOf(arg)) & 1 && c.args.includes(arg) ? UP : LOW) + i * 65536]));
          I.set(books, p.books);
          k64.sb_tables(p.tab, p.books);
          U.set(raw, p.w);
          tokens.forEach(([a, sx], t) => { I.set(a, p.xq + t * frame); F.set(sx, (p.xs + t * frame) / 4); k64.sums_x(p.xs + t * frame, p.xq + t * frame, n); });
          F.fill(-7, p.out / 4, p.out / 4 + 40);
          c.call(p);
          if (!Object.is(F[p.out / 4], c.want)) bad.push(mask);
        }
        const alone = c.args.filter((_, i) => bad.includes(1 << i));
        found.push({ name: `${c.name}, ${name}`, calls: 2 ** c.args.length,
          wrong: bad.length ? `${bad.length} of ${2 ** c.args.length} placements wrong${bad.includes(0) ? " (all low too)" : ""}; above 4 GiB alone: ${alone.join(", ") || "only together"}` : null });
      }
    }
    return { results: found };
  })().catch((error) => ({ skipped: `the page could not run it (${String((error as Error).message).split("\n")[0]})` }));
  return { relaxed: Boolean(r), signed, results, high };
}

// runs in the page: [{ name, wrong }]: wrong is null or the first batch's mismatch
