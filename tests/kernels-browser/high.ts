// kernels-browser/high.ts (T742): inPageHigh split from tests/browser/kernels-in-browser.ts.
export async function inPageHigh({ plain, relaxed, addresses, relaxedAddresses = {} }: {
  plain: string; relaxed: string; addresses: Record<string, number[]>; relaxedAddresses?: Record<string, number[]>;
}) {
  type Kernel64Exports = Record<string, (...args: (number | bigint)[]) => number>;
  const bytes = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  const HIGH = 4 * 2 ** 30 + 2 * 65536;
  const pages = BigInt(Math.ceil((HIGH + 8 * 2 ** 20) / 65536));
  let memory: WebAssembly.Memory;
  try {
    memory = new WebAssembly.Memory({ initial: pages as unknown as number, address: "i64" } as WebAssembly.MemoryDescriptor);
  } catch (error) {
    try { memory = new WebAssembly.Memory({ initial: pages as unknown as number, index: "i64" } as WebAssembly.MemoryDescriptor); } catch { return { skipped: `no 64-bit memory (${(error as Error).message})` }; }
  }
  const wrap = (exports: WebAssembly.Exports, table: Record<string, number[]>): Kernel64Exports => {
    const out: Kernel64Exports = { ...(exports as unknown as Kernel64Exports) };
    for (const [name, at] of Object.entries(table)) {
      const kernel = exports[name] as ((...args: (number | bigint)[]) => number) | undefined;
      if (kernel) out[name] = (...args: (number | bigint)[]) => { for (const i of at) args[i] = BigInt(args[i]); return kernel(...args); };
    }
    return out;
  };
  let k: Kernel64Exports, r: Kernel64Exports | null = null;
  try {
    k = wrap(new WebAssembly.Instance(new WebAssembly.Module(bytes(plain)), { env: { memory } }).exports, addresses);
  } catch (error) {
    return { skipped: `the 64-bit kernels do not instantiate (${(error as Error).message})` };
  }
  try { r = wrap(new WebAssembly.Instance(new WebAssembly.Module(bytes(relaxed)), { env: { memory } }).exports, { ...addresses, ...relaxedAddresses }); } catch (error) { r = null; }
  const U = new Uint8Array(memory.buffer), I = new Int8Array(memory.buffer), F = new Float32Array(memory.buffer), N = new Int32Array(memory.buffer);
  const LOW = 65536, UP = HIGH + 65536, SPREAD = [0, 8192, 16384, 24576, 40960, 49152, 57344];
  // every case: the names of its address arguments, setup(p) writing the inputs at p, call(p), and the result it must give
  // (null: whatever it gives with every argument low)
  type AddrMap = Record<string, number>;
  const ternary = (p: AddrMap, tokens: number) => {
    U.fill(0, p.w, p.w + 32);
    for (let j = 0; j < 128; j++) U[p.w + (j >> 2)] |= 2 << (2 * (j & 3));  // 128 weights of +1
    new Uint16Array(memory.buffer)[p.ws / 2] = 0x3c00;  // (T533: a float16 scale of 1)
    for (let t = 0; t < tokens; t++) {
      for (let j = 0; j < 128; j++) I[p.xq + t * 1024 + j] = 3;
      for (let g = 0; g < 4; g++) F[(p.xs + t * 1024) / 4 + g] = 1;
      k.interleave(p.xq + t * 1024, p.xs + t * 1024, 128);
    }
  };
  // (T634: the same 128 weights of +1, one bit each)
  const binary = (p: AddrMap, tokens: number) => {
    ternary(p, tokens);
    U.fill(0xFF, p.w, p.w + 16);
  };
  const int8 = (p: AddrMap, tokens: number, bias: number) => {
    for (let i = 0; i < 128 * tokens; i++) I[p.w + i] = 2;
    for (let g = 0; g < 4 * tokens; g++) { F[p.ws / 4 + g] = 1; if (p.wc !== undefined) N[p.wc / 4 + g] = -64 * 2 * 32; }
    for (let t = 0; t < 4; t++) {
      for (let j = 0; j < 128; j++) I[p.xq + t * 1024 + j] = 3 + bias;
      for (let g = 0; g < 4; g++) F[(p.xs + t * 1024) / 4 + g] = 1;
    }
  };
  // rotate and unrotate (T237; the review of T233): 128 values of a block of 128, x and signs up or down, the result of the
  // first value (a sum of all of them) the all-low one
  const turn = (p: AddrMap) => {
    for (let j = 0; j < 128; j++) { F[p.x / 4 + j] = (j % 7) - 3.25; F[p.signs / 4 + j] = (j % 3 ? 1 : -1) * 0.08838835; }
  };
  type HighCase = { name: string; args: string[]; want: number | null; setup: (p: AddrMap) => void; call: (p: AddrMap) => number };
  const cases: HighCase[] = ([
    { name: "rotate", args: ["out", "x", "signs"], want: null, setup: turn, call: (p: AddrMap) => k.rotate(p.out, p.x, p.signs, 128, 128) },
    { name: "unrotate", args: ["out", "x", "signs"], want: null, setup: turn, call: (p: AddrMap) => k.unrotate(p.out, p.x, p.signs, 128, 128) },
    { name: "matmul_q8", args: ["out", "xq", "xs", "w", "ws"], want: 768, setup: (p: AddrMap) => int8(p, 1, 0), call: (p: AddrMap) => k.mul_mat_vec_q8(p.out, p.xq, p.xs, p.w, p.ws, 128, 0, 1) },
    // (T314: 128 weights of 2 by activations of 3 as they are, float32)
    { name: "matmul_q8f", args: ["out", "x", "w", "ws"], want: 768,
      setup: (p: AddrMap) => {
        for (let i = 0; i < 128; i++) { I[p.w + i] = 2; F[p.x / 4 + i] = 3; }
        for (let g = 0; g < 4; g++) F[p.ws / 4 + g] = 1;
      },
      call: (p: AddrMap) => k.mul_mat_vec_q8_f32(p.out, p.x, p.w, p.ws, 128, 0, 1) },
    { name: "matmul_q6", args: ["out", "xq", "xs", "w", "ws"], want: null,
      setup: (p: AddrMap) => {  // 4 groups of 32 values of 2, packed as pack6 does (the low nibbles in bytes 0..15, the top bits 0 in 16..23)
        U.fill(0, p.w, p.w + 96);
        for (let g = 0; g < 4; g++) U.fill(0x22, p.w + g * 24, p.w + g * 24 + 16);
        for (let g = 0; g < 4; g++) { F[p.ws / 4 + g] = 1; F[p.xs / 4 + g] = 1; }
        for (let j = 0; j < 128; j++) I[p.xq + j] = 3;
      },
      call: (p: AddrMap) => k.mul_mat_vec_q6(p.out, p.xq, p.xs, p.w, p.ws, 128, 0, 1) },
    { name: "matmul_t2", args: ["out", "xq", "xs", "w", "ws"], want: 384, setup: (p: AddrMap) => ternary(p, 1), call: (p: AddrMap) => k.mul_mat_vec_t2(p.out, p.xq, p.xs, p.w, p.ws, 128, 0, 1, 3) },
    { name: "matmul_b1", args: ["out", "xq", "xs", "w", "ws"], want: 384, setup: (p: AddrMap) => binary(p, 1), call: (p: AddrMap) => k.mul_mat_vec_b1(p.out, p.xq, p.xs, p.w, p.ws, 128, 0, 1, 2) },
    r && { name: "matmul_q8r", args: ["out", "xq", "xs", "w", "ws", "wc"], want: 768, setup: (p: AddrMap) => int8(p, 1, 64),
      call: (p: AddrMap) => r!.mul_mat_vec_q8(p.out, p.xq, p.xs, p.w, p.ws, p.wc, 128, 0, 1) },
    r && { name: "matmul_q8r_tile", args: ["out", "xq", "xs", "w", "ws", "wc"], want: 768, setup: (p: AddrMap) => int8(p, 4, 64),
      call: (p: AddrMap) => r!.mul_mat_q8(p.out, p.xq, p.xs, p.w, p.ws, p.wc, 128, 0, 4, 4, 64, 1024) },
    r && { name: "matmul_t2r", args: ["out", "xq", "xs", "w", "ws"], want: 384, setup: (p: AddrMap) => ternary(p, 1), call: (p: AddrMap) => r!.mul_mat_vec_t2(p.out, p.xq, p.xs, p.w, p.ws, 128, 0, 1, 3) },
    r && { name: "matmul_t2r_tile", args: ["out", "xq", "xs", "w", "ws"], want: 384, setup: (p: AddrMap) => ternary(p, 4),
      call: (p: AddrMap) => r!.mul_mat_t2(p.out, p.xq, p.xs, p.w, p.ws, 128, 0, 1, 4, 64, 1024, 3) },
    r && { name: "matmul_t2x", args: ["out", "xq", "xs", "w", "ws"], want: 384, setup: (p: AddrMap) => ternary(p, 1), call: (p: AddrMap) => r!.mul_mat_vec_t2_i16(p.out, p.xq, p.xs, p.w, p.ws, 128, 0, 1, 3) },
    r && { name: "matmul_t2x_tile", args: ["out", "xq", "xs", "w", "ws"], want: 384, setup: (p: AddrMap) => ternary(p, 4),
      call: (p: AddrMap) => r!.mul_mat_t2_i16(p.out, p.xq, p.xs, p.w, p.ws, 128, 0, 1, 4, 64, 1024, 3) },
    r && { name: "matmul_b1r", args: ["out", "xq", "xs", "w", "ws"], want: 384, setup: (p: AddrMap) => binary(p, 1), call: (p: AddrMap) => r!.mul_mat_vec_b1(p.out, p.xq, p.xs, p.w, p.ws, 128, 0, 1, 2) },
    r && { name: "matmul_b1r_tile", args: ["out", "xq", "xs", "w", "ws"], want: 384, setup: (p: AddrMap) => binary(p, 4),
      call: (p: AddrMap) => r!.mul_mat_b1(p.out, p.xq, p.xs, p.w, p.ws, 128, 0, 1, 4, 64, 1024, 2) },
  ] as Array<HighCase | null | false>).filter((c): c is HighCase => Boolean(c));
  const results: Array<{ name: string; wrong: string | null; calls: number }> = [];
  for (const c of cases) {
    let reference = c.want, wrong: string | null = null;
    const bad: number[] = [];
    for (let mask = 0; mask < 2 ** c.args.length; mask++) {
      const p = Object.fromEntries(c.args.map((arg, i) => [arg, (mask >> i & 1 ? UP : LOW) + SPREAD[i]]));
      c.setup(p);
      F.fill(-7, p.out / 4, p.out / 4 + 40);
      c.call(p);
      const got = F[p.out / 4];
      if (mask === 0 && reference === null) reference = got;
      if (got !== reference) bad.push(mask);
    }
    // the arguments that break it alone: only that one above 4 GiB
    const alone = c.args.filter((_, i) => bad.includes(1 << i));
    if (bad.length) wrong = `${bad.length} of ${2 ** c.args.length} placements wrong; above 4 GiB alone: ${alone.join(", ") || "only together"}`;
    results.push({ name: c.name, wrong, calls: 2 ** c.args.length });
  }
  return { relaxed: Boolean(r), results };
}
