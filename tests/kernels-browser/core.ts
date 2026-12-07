// kernels-browser/core.ts (T742): inPage split from tests/browser/kernels-in-browser.ts.
export async function inPage({ plain, relaxed }: { plain: string; relaxed: string }) {
  type KernelExports = Record<string, (...args: number[]) => number>;
  const bytes = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  const memory = new WebAssembly.Memory({ initial: 128 });
  const make = (data: BufferSource) => new WebAssembly.Instance(new WebAssembly.Module(data), { env: { memory } }).exports as unknown as KernelExports;
  const k = make(bytes(plain));
  let r: KernelExports | null = null;
  try { r = make(bytes(relaxed)); } catch (error) { r = null; }  // no relaxed SIMD in this engine
  const I = new Int8Array(memory.buffer), U = new Uint8Array(memory.buffer), F = new Float32Array(memory.buffer), N = new Int32Array(memory.buffer);
  const f = Math.fround;
  let seed = 7;
  const next = () => (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8;
  const pause = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));
  const batches = [1, 400, 4000, 30000];
  const results: Array<{ name: string; wrong: string | null; calls: number }> = [];
  // one check: call() until the batch is reached, then verify() says null or what is wrong
  async function check(name: string, call: () => unknown, verify: () => string | null) {
    let calls = 0, wrong: string | null = null;
    for (const size of batches) {
      for (; calls < size; calls++) call();
      await pause(250);
      wrong = wrong ?? verify();
    }
    results.push({ name, wrong: wrong && `after up to ${calls} calls: ${wrong}`, calls });
  }
  // the memory: a ternary matrix of 64 rows of 16 groups of 128 (a row of 2048), its scales, the activations of a token
  // and of a prompt's tokens, the outputs
  const rows = 64, groups = 16, n = groups * 128, ng = n / 32, tokens = 5, frame = 4096;
  const w = 65536, ws = w + rows * n / 4, xq = ws + rows * groups * 4 + 64, xs = xq + n, out = xs + ng * 8 + 64;
  const frames = out + rows * 4 + 4096, outs = frames + tokens * frame, extra = outs + tokens * 1024;
  const codes = Uint8Array.from({ length: rows * n }, () => next() % 3);  // -1, 0, 1
  U.fill(0, w, w + rows * n / 4);
  codes.forEach((code, j) => { U[w + (j >> 2)] |= code << (2 * (j & 3)); });
  // (T533: the weights' scales are float16s: k / 1024, which a float16 holds, written as its bits)
  const sw = Float32Array.from({ length: rows * groups }, () => (1 + (next() % 1000)) / 1024);
  const halfOf = (x: number) => { const e = Math.floor(Math.log2(x)); return ((e + 15) << 10) | Math.round((x / 2 ** e - 1) * 1024); };
  new Uint16Array(memory.buffer).set(Array.from(sw, halfOf), ws / 2);
  const activations = (t: number) => Int8Array.from({ length: n }, (_, j) => ((next() ^ (j * 31 + t * 17)) & 255) - 128);
  const a = activations(0), sx = Float32Array.from({ length: ng }, () => f(1e-2 * (1 + (next() % 1000))));
  const want = (a: Int8Array, sx: Float32Array) => Array.from({ length: rows }, (_, i) => {
    const lanes = [0, 0, 0, 0];
    for (let g = 0; g < groups; g++) {
      for (let lane = 0; lane < 4; lane++) {
        let sum = 0;
        for (let j = g * 128 + lane * 32; j < g * 128 + lane * 32 + 32; j++) sum += (codes[i * n + j] - 1) * a[j];
        lanes[lane] = f(lanes[lane] + f(f(sum * sx[g * 4 + lane]) * sw[i * groups + g]));
      }
    }
    return f(f(f(lanes[0] + lanes[1]) + lanes[2]) + lanes[3]);
  });
  const prepare = (at: number, a: Int8Array, sx: Float32Array) => { I.set(a, at); F.set(sx, (at + n) / 4); k.interleave(at, at + n, n); };
  const against = (got: (i: number) => number, expected: ArrayLike<number>, rowsOf = rows) => {
    for (let i = 0; i < rowsOf; i++) if (!Object.is(got(i), expected[i])) return `row ${i}: ${got(i)} not ${expected[i]}`;
    return null;
  };

  // ---- interleave(): the bytes of a block in four planes and the sums after the scales
  await check("interleave", () => { I.set(a, xq); F.set(sx, xs / 4); k.interleave(xq, xs, n); }, () => {
    I.set(a, xq); F.set(sx, xs / 4); k.interleave(xq, xs, n);
    let bad = 0;
    for (let at = 0; at < n; at++) if (I[xq + at] !== a[(at & ~63) + 4 * (at & 15) + ((at >> 4) & 3)]) bad++;
    for (let g = 0; g < ng; g++) if (N[xs / 4 + ng + g] !== -a.subarray(g * 32, g * 32 + 32).reduce((s, v) => s + v, 0)) bad++;
    return bad ? `${bad} of ${n} bytes and ${ng} sums wrong` : null;
  });

  // ---- T244: to_f16, a token's keys into a float16 cache, and how many of them were no finite number (a NaN or an
  // infinity of float32's; one too large is written as an infinity and not counted). 67 values: the eights and a rest
  const halves = [[1, 0x3c00], [-2, 0xc000], [0.5, 0x3800], [65504, 0x7bff], [70000, 0x7c00], [-1e30, 0xfc00], [0, 0], [-0, 0x8000],
    [2 ** -24, 1], [NaN, 0x7c00], [Infinity, 0x7c00], [-Infinity, 0xfc00]];
  const picked = Array.from({ length: 67 }, (_, i) => halves[(next() + i) % halves.length]);
  const unfinite = picked.filter(([x]) => !Number.isFinite(x)).length;
  await check("to_f16", () => { F.set(picked.map(([x]) => x), xq / 4); k.to_f16(out, xq, picked.length); }, () => {
    F.set(picked.map(([x]) => x), xq / 4);
    const counted = k.to_f16(out, xq, picked.length), H = new Uint16Array(memory.buffer, out, picked.length);
    if (counted !== unfinite) return `counted ${counted} not ${unfinite}`;
    const at = picked.findIndex(([, bits], i) => H[i] !== bits);
    return at < 0 ? null : `value ${at} (${picked[at][0]}): ${H[at].toString(16)} not ${picked[at][1].toString(16)}`;
  });

  // ---- T273: the converter's readers of the two ternary types of a GGUF (24 blocks each, high in the memory)
  const blocksOf = 24, raw = 7 << 20, wide = raw + 4096;
  const scaleBits = Array.from({ length: blocksOf }, () => ((1 + next() % 29) << 10) | (next() % 1024));  // normal, positive
  const scaleOf = (bits: number) => f(2 ** ((bits >> 10) - 15) * (1 + (bits & 1023) / 1024));
  for (const [name, size, scaleAt, valueOf] of ([
    // PQ2_0: value j of a block is the j-th two bits of its 32 bytes (after the scale), less one
    ["widen_pq2_0", 34, 0, (block: Uint8Array, j: number) => ((block[2 + (j >> 2)] >> (2 * (j & 3))) & 3) - 1],
    // PTQ1_0: digit n of byte m in base 3, the first the most significant (the byte is ceil(256 v / 243))
    ["widen_ptq1_0", 28, 26, (block: Uint8Array, j: number) => {
      const [byte, digit] = j < 80 ? [j % 16, j >> 4, 5] : j < 120 ? [16 + (j - 80) % 8, (j - 80) >> 3, 5] : [24 + (j - 120) % 2, (j - 120) >> 1, 4];
      let left = block[byte], found = 0;
      for (let d = 0; d <= digit; d++) { left *= 3; found = left >> 8; left &= 255; }
      return found - 1;
    }],
  ] as Array<[string, number, number, (block: Uint8Array, j: number) => number]>)) {
    const data = Uint8Array.from({ length: blocksOf * size }, (_, at) => at < 256 ? at : next() & 255);
    scaleBits.forEach((bits, b) => { data[b * size + scaleAt] = bits & 255; data[b * size + scaleAt + 1] = bits >> 8; });
    const call = () => { U.set(data, raw); k[name](wide, raw, blocksOf); };
    await check(name, call, () => {
      F.fill(-7, wide / 4, wide / 4 + blocksOf * 128);
      call();
      for (let b = 0; b < blocksOf; b++) {
        const block = data.subarray(b * size, b * size + size), d = scaleOf(scaleBits[b]);
        for (let j = 0; j < 128; j++) {
          const expected = f(valueOf(block, j) * d), got = F[wide / 4 + b * 128 + j];
          if (!Object.is(got, expected)) return `block ${b}, value ${j}: ${got} not ${expected}`;
        }
      }
      return null;
    });
  }

  // ---- the ternary matrix products, to the bit
  const expected = want(a, sx);
  const product = (name: string, call: () => unknown) => check(name, call, () => {
    prepare(xq, a, sx);
    F.fill(-7, out / 4, out / 4 + rows);
    call();
    return against((i: number) => F[out / 4 + i], expected);
  });
  prepare(xq, a, sx);
  await product("matmul_t2", () => k.mul_mat_vec_t2(out, xq, xs, w, ws, n, 0, rows, 3));
  if (r) {
    await product("matmul_t2r", () => r!.mul_mat_vec_t2(out, xq, xs, w, ws, n, 0, rows, 3));
    // (T686: the sums in int16, x86's form, the same numbers)
    await product("matmul_t2x", () => r!.mul_mat_vec_t2_i16(out, xq, xs, w, ws, n, 0, rows, 3));
    // the tile: five tokens a frame apart (a four and one), each its own activations
    const perToken = Array.from({ length: tokens }, (_, t) => { const at = activations(t + 1); const sc = Float32Array.from({ length: ng }, () => f(1e-2 * (1 + (next() % 1000)))); return { at, sc, expected: want(at, sc) }; });
    const setUp = () => perToken.forEach(({ at, sc }, t) => prepare(frames + t * frame, at, sc));
    for (const [name, fn] of [["matmul_t2r_tile", "mul_mat_t2"], ["matmul_t2x_tile", "mul_mat_t2_i16"]] as const) {
      await check(name, () => r![fn](outs, frames, frames + n, w, ws, n, 0, rows, tokens, 1024, frame, 3), () => {
        setUp();
        F.fill(-7, outs / 4, outs / 4 + tokens * 256);
        r![fn](outs, frames, frames + n, w, ws, n, 0, rows, tokens, 1024, frame, 3);
        for (let t = 0; t < tokens; t++) {
          const wrong = against((i: number) => F[(outs + t * 1024) / 4 + i], perToken[t].expected);
          if (wrong) return `token ${t} ${wrong}`;
        }
        return null;
      });
    }
  }

  // ---- T544: the same products of rows of 7 groups (a number no multiple of 4: the scales read four at a time and then
  // the rest one at a time, half(), and a row's scales starting at any of the four places of a word pair), to the bit
  {
    const groups7 = 7, n7 = groups7 * 128, ng7 = n7 / 32, base = extra + 3145728 + 131072;
    const w7 = base, ws7 = w7 + rows * n7 / 4, xq7 = ws7 + rows * groups7 * 2 + 64, xs7 = xq7 + n7, out7 = xs7 + ng7 * 8 + 64;
    const frames7 = out7 + rows * 4 + 4096, outs7 = frames7 + tokens * frame;
    const codes7 = Uint8Array.from({ length: rows * n7 }, () => next() % 3);
    U.fill(0, w7, w7 + rows * n7 / 4);
    codes7.forEach((code, j) => { U[w7 + (j >> 2)] |= code << (2 * (j & 3)); });
    const sw7 = Float32Array.from({ length: rows * groups7 }, () => (1 + (next() % 1000)) / 1024);
    new Uint16Array(memory.buffer).set(Array.from(sw7, halfOf), ws7 / 2);
    const activations7 = (t: number) => Int8Array.from({ length: n7 }, (_, j) => ((next() ^ (j * 29 + t * 13)) & 255) - 128);
    const scales7 = () => Float32Array.from({ length: ng7 }, () => f(1e-2 * (1 + (next() % 1000))));
    const want7 = (a: Int8Array, sx: Float32Array) => Array.from({ length: rows }, (_, i) => {
      const lanes = [0, 0, 0, 0];
      for (let g = 0; g < groups7; g++) {
        for (let lane = 0; lane < 4; lane++) {
          let sum = 0;
          for (let j = g * 128 + lane * 32; j < g * 128 + lane * 32 + 32; j++) sum += (codes7[i * n7 + j] - 1) * a[j];
          lanes[lane] = f(lanes[lane] + f(f(sum * sx[g * 4 + lane]) * sw7[i * groups7 + g]));
        }
      }
      return f(f(f(lanes[0] + lanes[1]) + lanes[2]) + lanes[3]);
    });
    const prepare7 = (at: number, a: Int8Array, sx: Float32Array) => { I.set(a, at); F.set(sx, (at + n7) / 4); k.interleave(at, at + n7, n7); };
    const a7 = activations7(0), sx7 = scales7(), expected7 = want7(a7, sx7);
    const product7 = (name: string, call: () => unknown) => check(`${name} (7 groups a row)`, call, () => {
      prepare7(xq7, a7, sx7);
      F.fill(-7, out7 / 4, out7 / 4 + rows);
      call();
      return against((i: number) => F[out7 / 4 + i], expected7);
    });
    prepare7(xq7, a7, sx7);
    await product7("matmul_t2", () => k.mul_mat_vec_t2(out7, xq7, xs7, w7, ws7, n7, 0, rows, 3));
    if (r) {
      await product7("matmul_t2r", () => r!.mul_mat_vec_t2(out7, xq7, xs7, w7, ws7, n7, 0, rows, 3));
      await product7("matmul_t2x", () => r!.mul_mat_vec_t2_i16(out7, xq7, xs7, w7, ws7, n7, 0, rows, 3));
      const perToken7 = Array.from({ length: tokens }, (_, t) => { const at = activations7(t + 1), sc = scales7(); return { at, sc, expected: want7(at, sc) }; });
      for (const [name, fn] of [["matmul_t2r_tile", "mul_mat_t2"], ["matmul_t2x_tile", "mul_mat_t2_i16"]]) {
        await check(`${name} (7 groups a row)`, () => r![fn](outs7, frames7, frames7 + n7, w7, ws7, n7, 0, rows, tokens, 1024, frame, 3), () => {
          perToken7.forEach(({ at, sc }, t) => prepare7(frames7 + t * frame, at, sc));
          F.fill(-7, outs7 / 4, outs7 / 4 + tokens * 256);
          r![fn](outs7, frames7, frames7 + n7, w7, ws7, n7, 0, rows, tokens, 1024, frame, 3);
          for (let t = 0; t < tokens; t++) {
            const wrong = against((i: number) => F[(outs7 + t * 1024) / 4 + i], perToken7[t].expected);
            if (wrong) return `token ${t} ${wrong}`;
          }
          return null;
        });
      }
    }
  }

  // ---- T634: the binary products (kernels/binary.ts: weight 64 h + 4 c + p of a group at bit 4 h + p of its byte c, set
  // for +1), of rows of 7 groups, to the bit: the ternary products' numbers for the same signs, written out here as theirs
  {
    const groupsB = 7, nB = groupsB * 128, ngB = nB / 32, base = extra + 4194304;
    const wB = base, wsB = wB + rows * nB / 8, xqB = wsB + rows * groupsB * 2 + 64, xsB = xqB + nB, outB = xsB + ngB * 8 + 64;
    const framesB = outB + rows * 4 + 4096, outsB = framesB + tokens * frame;
    const bitsB = Uint8Array.from({ length: rows * nB }, () => next() & 1);
    U.fill(0, wB, wB + rows * nB / 8);
    bitsB.forEach((bit, j) => {
      const i = j % nB;
      U[wB + (j - i) / 8 + ((i >> 7) << 4) + ((i >> 2) & 15)] |= bit << ((((i >> 6) & 1) << 2) | (i & 3));
    });
    const swB = Float32Array.from({ length: rows * groupsB }, () => (1 + (next() % 1000)) / 1024);
    new Uint16Array(memory.buffer).set(Array.from(swB, halfOf), wsB / 2);
    const activationsB = (t: number) => Int8Array.from({ length: nB }, (_, j) => ((next() ^ (j * 23 + t * 11)) & 255) - 128);
    const scalesB = () => Float32Array.from({ length: ngB }, () => f(1e-2 * (1 + (next() % 1000))));
    const wantB = (a: Int8Array, sx: Float32Array) => Array.from({ length: rows }, (_, i) => {
      const lanes = [0, 0, 0, 0];
      for (let g = 0; g < groupsB; g++) {
        for (let lane = 0; lane < 4; lane++) {
          let sum = 0;
          for (let j = g * 128 + lane * 32; j < g * 128 + lane * 32 + 32; j++) sum += (2 * bitsB[i * nB + j] - 1) * a[j];
          lanes[lane] = f(lanes[lane] + f(f(sum * sx[g * 4 + lane]) * swB[i * groupsB + g]));
        }
      }
      return f(f(f(lanes[0] + lanes[1]) + lanes[2]) + lanes[3]);
    });
    const prepareB = (at: number, a: Int8Array, sx: Float32Array) => { I.set(a, at); F.set(sx, (at + nB) / 4); k.interleave(at, at + nB, nB); };
    const aB = activationsB(0), sxB = scalesB(), expectedB = wantB(aB, sxB);
    const productB = (name: string, call: () => unknown) => check(`${name} (7 groups a row)`, call, () => {
      prepareB(xqB, aB, sxB);
      F.fill(-7, outB / 4, outB / 4 + rows);
      call();
      return against((i: number) => F[outB / 4 + i], expectedB);
    });
    prepareB(xqB, aB, sxB);
    await productB("matmul_b1", () => k.mul_mat_vec_b1(outB, xqB, xsB, wB, wsB, nB, 0, rows, 2));
    if (r) {
      await productB("matmul_b1r", () => r!.mul_mat_vec_b1(outB, xqB, xsB, wB, wsB, nB, 0, rows, 2));
      const perTokenB = Array.from({ length: tokens }, (_, t) => { const at = activationsB(t + 1), sc = scalesB(); return { at, sc, expected: wantB(at, sc) }; });
      await check("matmul_b1r_tile (7 groups a row)", () => r.mul_mat_b1(outsB, framesB, framesB + nB, wB, wsB, nB, 0, rows, tokens, 1024, frame, 2), () => {
        perTokenB.forEach(({ at, sc }, t) => prepareB(framesB + t * frame, at, sc));
        F.fill(-7, outsB / 4, outsB / 4 + tokens * 256);
        r.mul_mat_b1(outsB, framesB, framesB + nB, wB, wsB, nB, 0, rows, tokens, 1024, frame, 2);
        for (let t = 0; t < tokens; t++) {
          const wrong = against((i: number) => F[(outsB + t * 1024) / 4 + i], perTokenB[t].expected);
          if (wrong) return `token ${t} ${wrong}`;
        }
        return null;
      });
    }
    // binary_x (the converter's): the bytes and scales of a matrix of binary values
    const count = 40, x = outsB + tokens * 1024 + 4096, packed = x + count * 512, scales = packed + count * 16;
    for (let g = 0; g < count; g++) {
      const d = f(0.01 * (1 + (g % 7)));
      for (let j = 0; j < 128; j++) F[x / 4 + g * 128 + j] = next() & 1 ? d : -d;
    }
    await check("binary_x", () => k.binary_x(packed, scales, x, count * 128), () => {
      U.fill(0xAA, packed, packed + count * 16);
      let bad = k.binary_x(packed, scales, x, count * 128) ? 1 : 0;
      for (let g = 0; g < count; g++) for (let c = 0; c < 16; c++) {
        let wanted = 0;
        for (let bit = 0; bit < 8; bit++) wanted |= (F[x / 4 + g * 128 + 64 * (bit >> 2) + 4 * c + (bit & 3)] < 0 ? 0 : 1) << bit;
        if (U[packed + g * 16 + c] !== wanted) bad++;
      }
      return bad ? `${bad} bytes wrong` : null;
    });
  }

  // ---- ternary_x (the converter's): the bytes and scales of a matrix of ternary values
  {
    const count = 40, x = extra + 65536, packed = x + count * 512, scales = packed + count * 32;
    for (let g = 0; g < count; g++) {
      const d = f(0.01 * (1 + (g % 7)));
      for (let j = 0; j < 128; j++) F[x / 4 + g * 128 + j] = ((next() % 3) - 1) * d;
    }
    const run = () => { U.fill(0xAA, packed, packed + count * 32); return k.ternary_x(packed, scales, x, count * 128); };
    await check("ternary_x", () => k.ternary_x(packed, scales, x, count * 128), () => {
      const refused = run();
      let bad = refused ? 1 : 0;
      for (let g = 0; g < count; g++) for (let b = 0; b < 32; b++) {
        let wanted = 0;
        for (let p = 0; p < 4; p++) wanted |= (Math.sign(F[x / 4 + g * 128 + 4 * b + p]) + 1) << (2 * p);
        if (U[packed + g * 32 + b] !== wanted) bad++;
      }
      return bad ? `${bad} bytes wrong` : null;
    });
  }

  // ---- rotate and unrotate (T237; the review of T233): the same float32 arithmetic written out here, to the bit, with the signs
  // as forward.js hands them over (a sign times 1 / sqrt(block): rotate multiplies by them, unrotate by their size and
  // flips the result's sign bit by theirs)
  {
    const at = extra + 2097152, x = at, signs = at + 16384, out = at + 32768;
    const butterflies = (v: Float32Array, from: number, block: number) => {
      for (let half = 1; half < block; half *= 2) {
        for (let i = 0; i < block; i += 2 * half) {
          for (let j = 0; j < half; j++) {
            const p = v[from + i + j], q = v[from + i + half + j];
            v[from + i + j] = f(p + q);
            v[from + i + half + j] = f(p - q);
          }
        }
      }
    };
    for (const [block, count] of [[1024, 2], [128, 3]]) {
      const len = block * count, scale = f(1 / Math.sqrt(block));
      const input = Float32Array.from({ length: len }, () => f((next() % 20001) / 10000 - 1));
      const given = Float32Array.from({ length: len }, () => f((next() & 1 ? 1 : -1) * scale));
      const rotatedOf = () => {
        const o = Float32Array.from(input, (v, i) => f(v * given[i]));
        for (let b = 0; b < len; b += block) butterflies(o, b, block);
        return o;
      };
      const unrotatedOf = () => {
        const o = Float32Array.from(input, (v, i) => f(v * Math.abs(given[i])));
        for (let b = 0; b < len; b += block) butterflies(o, b, block);
        return o.map((v, i) => (given[i] < 0 ? -v : v));
      };
      for (const [name, kernel, wanted] of [["rotate", k.rotate, rotatedOf], ["unrotate", k.unrotate, unrotatedOf]] as Array<[string, (...args: number[]) => number, () => Float32Array]>) {
        const call = () => { F.set(input, x / 4); F.set(given, signs / 4); kernel(out, x, signs, len, block); };
        await check(`${name} (${count} blocks of ${block})`, call, () => {
          F.fill(-7, out / 4, out / 4 + len + 4);
          call();
          const want = new Uint32Array(wanted().buffer), got = new Uint32Array(memory.buffer, out, len);
          let bad = 0;
          for (let i = 0; i < len; i++) if (got[i] !== want[i]) bad++;
          for (let i = len; i < len + 4; i++) if (F[out / 4 + i] !== -7) bad++;
          return bad ? `${bad} of ${len} values wrong` : null;
        });
      }
    }
  }

  // ---- T648.3: affine_q8, Firefox Translations' int8 affine (fxtranslate's numbers): each activation x · alpha rounded
  // to the even and kept to ±127, the exact integer of (q + 127) times the weights (the kernel takes the 127 back as
  // the rows' shifts), into a float32 once, times unquant, plus the bias. Rows of 385 and 2051 (rests of 1 and 3 after
  // the 16s), one row of x and three, activations past ±127 / alpha and at the halves, weights of ±127 and −128
  {
    const n = 16, alpha = 2.5, unquant = f(1 / (2.5 * 81.25)), at = extra + 6291456;
    const roundEven = (v: number) => { const r = Math.round(v); return Math.abs(v % 1) === 0.5 && r % 2 ? r - 1 : r; };
    for (const [k8, m] of [[385, 1], [2051, 3]]) {
      const w = at, shifts = w + ((n * k8 + 64) & ~15), bias = shifts + n * 4, x = bias + n * 4, xq = x + m * k8 * 4, out = xq + ((m * k8 + 64) & ~15);
      const weights = Int8Array.from({ length: n * k8 }, (_, j) => (j < k8 ? 127 : j < 2 * k8 ? -128 : (next() % 255) - 127));
      const xs = Float32Array.from({ length: m * k8 }, (_, j) =>
        j % 97 === 0 ? 1e6 * (j & 1 ? -1 : 1) : j % 13 === 0 ? f((((next() % 400) - 200) + 0.5) / alpha) : f(((next() % 20001) / 10000 - 1) * 80));
      const sums = Array.from({ length: n }, (_, j) => weights.subarray(j * k8, j * k8 + k8).reduce((s, v) => s + v, 0));
      const biases = Float32Array.from({ length: n }, () => f((next() % 2001) / 1000 - 1));
      const want: number[] = [];
      for (let i = 0; i < m; i++) {
        const q = Array.from({ length: k8 }, (_, c) => Math.min(127, Math.max(-127, roundEven(f(xs[i * k8 + c] * f(alpha))))) + 127);
        for (let j = 0; j < n; j++) {
          let acc = 0;
          for (let c = 0; c < k8; c++) acc += q[c] * weights[j * k8 + c];
          want.push(f(f(unquant * f(acc)) + biases[j]));
        }
      }
      const call = () => {
        I.set(weights, w); N.set(sums.map((v) => 127 * v), shifts / 4); F.set(biases, bias / 4); F.set(xs, x / 4);
        k.affine_q8(out, x, xq, m, k8, w, n, alpha, shifts, unquant, bias);
      };
      await check(`affine_q8 (${m} of ${k8})`, call, () => {
        F.fill(-7, out / 4, out / 4 + m * n + 4);
        call();
        for (let i = 0; i < m * n; i++) if (!Object.is(F[out / 4 + i], want[i])) return `output ${i}: ${F[out / 4 + i]} not ${want[i]}`;
        for (let i = m * n; i < m * n + 4; i++) if (F[out / 4 + i] !== -7) return `wrote past the output`;
        return null;
      });
    }
  }

  // ---- geglu (T261: the gate of a Gemma 3's FFN, gelu(h1) * h3). Its exp is the kernels' own (vexp, four at a time),
  // which is not written out here: it is held to the engine's gelu of the same values (a bias of -0, which changes no
  // value and no zero's sign) times h3 in float32, to the bit, and to the formula in float64 within a millionth (where
  // the kernels' exp is not clamped). 259
  // values: 64 fours and a rest of three, small and large, both zeros, past exp's clamps on either side
  {
    const at = extra + 3145728, count = 259, h1 = at, h3 = at + 2048, zeros = at + 4096, plain = at + 6144, out = at + 8192;
    const edges = [0, -0, 1e-30, -1e-30, 0.5, -0.5, 3, -3, 6, -6, 9.5, -9.5, 12, -12, 44, -44, 88, -88, 200, -200, 3e38, -3e38];
    const first = Float32Array.from({ length: count }, (_, j) => (j < edges.length ? edges[j] : f(((next() % 24001) - 12000) / 1000)));
    const other = Float32Array.from({ length: count }, () => f(((next() % 8001) - 4000) / 1000));
    const call = () => { F.set(first, h1 / 4); F.set(other, h3 / 4); k.geglu(out, h1, h3, count); };
    await check("geglu", call, () => {
      F.fill(-7, out / 4, out / 4 + count + 4);
      call();
      F.fill(-0, zeros / 4, zeros / 4 + count);
      k.gelu(plain, h1, zeros, count);
      const got = new Uint32Array(memory.buffer, out, count);
      let bad = 0;
      for (let j = 0; j < count; j++) {
        const want = f(F[plain / 4 + j] * other[j]);
        if (got[j] !== new Uint32Array(Float32Array.of(want).buffer)[0]) bad++;
        const x = first[j], exact = (x / (1 + Math.exp(-2 * 0.7978845608028654 * (x + 0.044715 * x * x * x)))) * other[j];
        // (but past where the kernels' exp is clamped: -3e38 over 1 + exp(88) is a number, and over infinity it is 0)
        if (Math.abs(x) < 1e6 && !(Math.abs(F[out / 4 + j] - exact) <= 1e-6 * Math.max(1, Math.abs(exact)))) bad++;
      }
      for (let j = count; j < count + 4; j++) if (F[out / 4 + j] !== -7) bad++;
      return bad ? `${bad} of ${count} values wrong` : null;
    });
  }

  // ---- geglu_erf (T342: the gate of a Spark-X2.5's FFN, the exact GELU of h1 times h3). Four at a time is held to the
  // kernel one value at a time (its scalar tail) to the bit, and to the same formula (erf by Abramowitz and Stegun's
  // 7.1.26, llm's gelu_erf()) in float64 within a millionth. The same 259 values as geglu's
  {
    const at = extra + 3145728 + 16384, count = 259, h1 = at, h3 = at + 2048, out = at + 4096, one = at + 6144;
    const edges = [0, -0, 1e-30, -1e-30, 0.5, -0.5, 3, -3, 6, -6, 9.5, -9.5, 12, -12, 13, -13, 44, -44, 88, -88, 200, -200, 3e38, -3e38];
    const first = Float32Array.from({ length: count }, (_, j) => (j < edges.length ? edges[j] : f(((next() % 24001) - 12000) / 1000)));
    const other = Float32Array.from({ length: count }, () => f(((next() % 8001) - 4000) / 1000));
    const call = () => { F.set(first, h1 / 4); F.set(other, h3 / 4); k.geglu_erf(out, h1, h3, count); };
    const formula = (x: number) => {
      const z = Math.min(Math.abs(x) * 0.7071067811865476, 9), t = 1 / (1 + 0.3275911 * z);
      const half = 0.5 * t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-z * z);
      return x * (x >= 0 ? 1 - half : half);
    };
    await check("geglu_erf", call, () => {
      F.fill(-7, out / 4, out / 4 + count + 4);
      call();
      const got = new Uint32Array(memory.buffer, out, count), alone = new Uint32Array(memory.buffer, one, 1);
      let bad = 0;
      for (let j = 0; j < count; j++) {
        k.geglu_erf(one, h1 + 4 * j, h3 + 4 * j, 1);
        if (got[j] !== alone[0]) bad++;
        const x = first[j], exact = formula(x) * other[j];
        if (Math.abs(x) < 1e6 && !(Math.abs(F[out / 4 + j] - exact) <= 1e-6 * Math.max(1, Math.abs(exact)))) bad++;
      }
      for (let j = count; j < count + 4; j++) if (F[out / 4 + j] !== -7) bad++;
      return bad ? `${bad} of ${count} values wrong` : null;
    });
  }

  // ---- reglu2 (T283: the gate of a BitNet's FFN, the square of a ReLU of h1 times h3). Four at a time is held to the
  // kernel one value at a time (its scalar tail) to the bit, and to max(x, 0)² times h3 in float32 (Math.fround after
  // each product: the kernel's two products) to the bit. The same values as geglu_erf's, at places of their own
  {
    const at = extra + 3145728 + 49152, count = 259, h1 = at, h3 = at + 2048, out = at + 4096, one = at + 6144;
    const edges = [0, -0, 1e-30, -1e-30, 0.5, -0.5, 3, -3, 1e19, -1e19, 3e38, -3e38];
    const first = Float32Array.from({ length: count }, (_, j) => (j < edges.length ? edges[j] : f(((next() % 24001) - 12000) / 1000)));
    const other = Float32Array.from({ length: count }, () => f(((next() % 8001) - 4000) / 1000));
    const call = () => { F.set(first, h1 / 4); F.set(other, h3 / 4); k.reglu2(out, h1, h3, count); };
    await check("reglu2", call, () => {
      F.fill(-7, out / 4, out / 4 + count + 4);
      call();
      const got = new Uint32Array(memory.buffer, out, count), alone = new Uint32Array(memory.buffer, one, 1);
      let bad = 0;
      for (let j = 0; j < count; j++) {
        k.reglu2(one, h1 + 4 * j, h3 + 4 * j, 1);
        if (got[j] !== alone[0]) bad++;
        const r = Math.max(first[j], 0), exact = Math.fround(Math.fround(r * r) * other[j]);
        if (!Object.is(F[out / 4 + j], exact) && !(F[out / 4 + j] === 0 && exact === 0)) bad++;
      }
      for (let j = count; j < count + 4; j++) if (F[out / 4 + j] !== -7) bad++;
      return bad ? `${bad} of ${count} values wrong` : null;
    });
  }

  // ---- T612: attention with its scores capped (a Gemma 2's), over float32 keys and values and over float16 ones: two
  // heads of 24 (a rest of 0 after the fours, and the scores' rest of 3) of one key head, 23 positions, scores of -24 to
  // 24 capped by 4. Held to the first call's output to the bit (the arithmetic does not change as the engine compiles it
  // again), and to the formula in float64 within 1e-5 (the float16 cache's keys and values as the kernel reads them)
  {
    const at = extra + 3145728 + 65536, nh = 2, hs = 24, count = 23, cap = 4;
    const q = at, kc = q + 1024, vc = kc + 4096, kh = vc + 4096, vh = kh + 2048, att = vh + 2048, out = att + 1024;
    const H = new Uint16Array(memory.buffer);
    const query = Float32Array.from({ length: nh * hs }, () => f(((next() % 2001) / 1000 - 1) * 2));
    const keys = Float32Array.from({ length: count * hs }, () => f(((next() % 2001) / 1000 - 1) * 2));
    const values = Float32Array.from({ length: count * hs }, () => f((next() % 2001) / 1000 - 1));
    const half = (h: number) => {
      const sign = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
      return e === 0 ? sign * m * 2 ** -24 : sign * (1 + m / 1024) * 2 ** (e - 15);
    };
    F.set(keys, kc / 4);
    F.set(values, vc / 4);
    k.to_f16(kh, kc, count * hs);
    k.to_f16(vh, vc, count * hs);
    for (const [name, kernel, K, V, read] of [["attention_capped", k.flash_attn_capped, kc, vc, (at: number, i: number) => F[at / 4 + i]],
      ["attention_f16_capped", k.flash_attn_f16_capped, kh, vh, (at: number, i: number) => half(H[at / 2 + i])]] as Array<[string, (...args: number[]) => number, number, number, (at: number, i: number) => number]>) {
      const call = () => { F.set(query, q / 4); kernel(out, q, K, V, att, count - 1, nh, 1, hs, 0, nh, cap); };
      call();
      const first = Uint32Array.from(new Uint32Array(memory.buffer, out, nh * hs));
      await check(name, call, () => {
        F.fill(-7, out / 4, out / 4 + nh * hs + 4);
        call();
        const got = new Uint32Array(memory.buffer, out, nh * hs);
        let bad = 0;
        for (let h = 0; h < nh; h++) {
          const scores = Array.from({ length: count }, (_, t) => {
            let sum = 0;
            for (let i = 0; i < hs; i++) sum += query[h * hs + i] * read(K, t * hs + i);
            return cap * Math.tanh(sum / Math.sqrt(hs) / cap);
          });
          const largest = Math.max(...scores), weights = scores.map((s) => Math.exp(s - largest)), total = weights.reduce((a, b) => a + b, 0);
          for (let i = 0; i < hs; i++) {
            let want = 0;
            for (let t = 0; t < count; t++) want += (weights[t] / total) * read(V, t * hs + i);
            if (got[h * hs + i] !== first[h * hs + i] || !(Math.abs(F[out / 4 + h * hs + i] - want) <= 1e-5)) bad++;
          }
        }
        for (let j = nh * hs; j < nh * hs + 4; j++) if (F[out / 4 + j] !== -7) bad++;
        return bad ? `${bad} of ${nh * hs} values wrong` : null;
      });
    }
  }

  // ---- sample (T561: equal tokens at a top-k's border and in the walk by the lower token, as NumPy's, the GPU's and
  // likecpu.ts's): 1000 logits, two of 6 and twenty of 4 at shuffled places (more than the 12 the walk's sort takes by
  // insertion: its quicksort partitions them too), the rest -30; each top-k of 1 to 22 and none, with a random number in
  // the middle of every token's share, held to that token of the order written out here (the more probable first, equal
  // ones by the lower token), with a nucleus of 0.999 and without one
  {
    const at = extra + 3145728 + 32768, count = 1000, logits = at, probs = at + 4096, index = at + 8192;
    const high = [731, 90], equal = Array.from({ length: 20 }, (_, j) => (37 * j + 11) % 990 + 6);
    const values = new Float32Array(count).fill(-30);
    for (const j of high) values[j] = 6;
    for (const j of equal) values[j] = 4;
    const order = [...high.sort((a, b) => a - b), ...equal.sort((a, b) => a - b)];
    const cases: Array<{ topk: number; random: number; token: number }> = [];
    for (const topk of [...Array(order.length + 1).keys()].slice(1).concat(0)) {
      const kept = topk ? order.slice(0, topk) : order, weights = kept.map((j) => Math.exp(values[j] - 6)), total = weights.reduce((a, b) => a + b, 0);
      let before = 0;
      kept.forEach((token, j) => { cases.push({ topk, random: (before + weights[j] / 2) / total, token }); before += weights[j]; });
    }
    const call = () => { F.set(values, logits / 4); k.sample(logits, count, 1, 1, 0.5, probs, index, 3, 0); };
    await check("sample (equal tokens by the lower)", call, () => {
      let bad = 0;
      for (const topp of [1, 0.999]) {
        // (without a top-k and a nucleus the walk is in the order of the tokens: not this one)
        for (const { topk, random, token } of cases.filter((one) => one.topk || topp < 1)) {
          F.set(values, logits / 4);
          if (k.sample(logits, count, 1, topp, random, probs, index, topk, 0) !== token) bad++;
        }
      }
      return bad ? `${bad} draws not the token of the order` : null;
    });
  }

  // ---- dry (T668: DRY's penalty, engine/sampler.py's dry_penalties()): three windows with the penalties counted by
  // hand (tests/unit/test_dry.py's), each after the logits are set again: "5 6 7" three times, carried on by 8 and 9 (base
  // 2, allowed 2: 2 each; 8 a breaker in the second, which is not penalized); "1 2 3" twice with allowed 0 and a base of
  // 1e30, whose exponent is capped at 1 (the caller's dry_cap(); the others by the multiplier alone); 300 of period 3
  // (a box of the Z-algorithm for every shift), the run of 297 before 1 capped at 158 (base 1.75): 0.8 times 1.75 to
  // the 158th multiplied out in float64. The longest runs left 0 after each
  {
    const at = extra + 3145728 + 65536, vocab = 64, logits = at, tokens = at + 1024, breaking = at + 4096, repeats = at + 5120, longest = at + 8192;
    let power = 1;
    for (let e = 0; e < 158; e++) power *= f(1.75);
    const cases: Array<{ written: number[]; breakers: number[]; multiplier: number; base: number; allowed: number; most: number; penalties: Record<number, number> }> = [
      { written: [5, 6, 7, 8, 5, 6, 7, 9, 5, 6, 7], breakers: [], multiplier: 1, base: 2, allowed: 2, most: 128, penalties: { 8: 2, 9: 2 } },
      { written: [5, 6, 7, 8, 5, 6, 7, 9, 5, 6, 7], breakers: [8], multiplier: 1, base: 2, allowed: 2, most: 128, penalties: { 9: 2 } },
      { written: [1, 2, 3, 1, 2, 3], breakers: [], multiplier: 1, base: 1e30, allowed: 0, most: 1, penalties: { 1: f(1e30), 2: 1, 3: 1 } },
      { written: Array.from({ length: 300 }, (_, i) => 1 + (i % 3)), breakers: [], multiplier: 0.8, base: 1.75, allowed: 2, most: 158, penalties: { 1: f(f(0.8) * power) } },
    ];
    const plainLogits = Float32Array.from({ length: vocab }, (_, j) => f((j % 7) - 3.25));
    const run = (one: typeof cases[number]) => {
      F.set(plainLogits, logits / 4);
      N.set(one.written, tokens / 4);
      U.fill(0, breaking, breaking + vocab);
      for (const token of one.breakers) U[breaking + token] = 1;
      k.dry(logits, tokens, one.written.length, breaking, one.multiplier, one.base, one.allowed, one.most, repeats, longest);
    };
    N.fill(0, longest / 4, longest / 4 + vocab);
    await check("dry (runs counted by hand)", () => run(cases[3]), () => {
      let bad = 0;
      for (const one of cases) {
        run(one);
        for (let j = 0; j < vocab; j++) if (F[logits / 4 + j] !== f(plainLogits[j] - (one.penalties[j] ?? 0))) bad++;
        for (let j = 0; j < vocab; j++) if (N[longest / 4 + j] !== 0) bad++;
      }
      return bad ? `${bad} logits or longest runs not the ones counted by hand` : null;
    });
  }

  // ---- what every model runs, as a control: quantize_x (8 bits and 7 with a bias), matmul_q8 and matmul_q8r against float64 sums
  {
    const x = extra + 262144, q = x + n * 4 + 64, s = q + n + 64;
    const v = Float32Array.from({ length: n }, () => ((next() % 2001) - 1000) / 250);
    F.set(v, x / 4);
    for (const [name, bias] of [["quantize_x", 0], ["quantize_x (bias 64)", 64]] as const) {
      await check(name, () => k.quantize_x(q, s, x, n, bias), () => {
        k.quantize_x(q, s, x, n, bias);
        let bad = 0;
        for (let g = 0; g < ng; g++) {
          let top = 0;
          for (let j = 0; j < 32; j++) top = Math.max(top, Math.abs(v[g * 32 + j]));
          const limit = bias ? 63 : 127;
          const scale = f(top / limit);
          if (F[s / 4 + g] !== scale) bad++;
          for (let j = 0; j < 32; j++) {
            const t = f(v[g * 32 + j] / scale);
            let rounded = Math.round(t);
            if (Math.abs(t % 1) === 0.5) rounded = 2 * Math.round(t / 2);  // half to even
            rounded = Math.max(-limit, Math.min(limit, rounded));
            if (I[q + g * 32 + j] !== rounded + bias) bad++;
          }
        }
        return bad ? `${bad} values wrong` : null;
      });
    }
    // an int8 matrix of 64 rows: values -127..127, scales; the activations quantized without a bias (and with one for q8r)
    const m = extra + 524288, ms = m + rows * n + 64, mc = ms + rows * ng * 4 + 64, o = mc + rows * ng * 4 + 64;
    for (let i = 0; i < rows * n; i++) I[m + i] = (next() % 255) - 127;
    for (let g = 0; g < rows * ng; g++) F[ms / 4 + g] = f(1e-3 * (1 + (next() % 100)));
    const exact = (bias: number) => {  // float64 sums of what the kernels' integers and scales say
      const outRows = [];
      for (let i = 0; i < rows; i++) {
        let sum = 0;
        for (let g = 0; g < ng; g++) {
          let dot = 0;
          for (let j = g * 32; j < g * 32 + 32; j++) dot += I[m + i * n + j] * (I[q + j] - bias);
          sum += dot * F[s / 4 + g] * F[ms / 4 + i * ng + g];
        }
        outRows.push(sum);
      }
      return outRows;
    };
    const close = (got: (i: number) => number, wanted: number[]) => {
      const most = wanted.reduce((a, b) => Math.max(a, Math.abs(b)), 0);
      for (let i = 0; i < rows; i++) if (!(Math.abs(got(i) - wanted[i]) <= 3e-6 * most)) return `row ${i}: ${got(i)} not ${wanted[i]}`;
      return null;
    };
    k.quantize_x(q, s, x, n, 0);
    await check("matmul_q8", () => k.mul_mat_vec_q8(o, q, s, m, ms, n, 0, rows), () => {
      F.fill(-7, o / 4, o / 4 + rows);
      k.mul_mat_vec_q8(o, q, s, m, ms, n, 0, rows);
      return close((i: number) => F[o / 4 + i], exact(0));
    });
    // T314: matmul_q8f, the same matrix by the activations as they are (the first position's), to the bit: each product a
    // float32, (p0 + p1) + (p2 + p3) a lane of each half of a group, the halves added, times the group's scale into the
    // lane, the lanes added in order (tests/kernels/int8-check.ts's q8f())
    const unrounded = Array.from({ length: rows }, (_, i) => {
      const lanes = [0, 0, 0, 0];
      for (let g = 0; g < ng; g++) {
        const p = (j: number) => f(I[m + i * n + g * 32 + j] * v[g * 32 + j]);
        for (let lane = 0; lane < 4; lane++) {
          const half = (h: number) => f(f(p(h + lane) + p(h + 4 + lane)) + f(p(h + 8 + lane) + p(h + 12 + lane)));
          lanes[lane] = f(lanes[lane] + f(f(half(0) + half(16)) * F[ms / 4 + i * ng + g]));
        }
      }
      return f(f(f(lanes[0] + lanes[1]) + lanes[2]) + lanes[3]);
    });
    await check("matmul_q8f", () => k.mul_mat_vec_q8_f32(o, x, m, ms, n, 0, rows), () => {
      F.fill(-7, o / 4, o / 4 + rows);
      k.mul_mat_vec_q8_f32(o, x, m, ms, n, 0, rows);
      return against((i: number) => F[o / 4 + i], unrounded);
    });
    if (r) {
      k.quantize_x(q, s, x, n, 64);
      for (let g = 0; g < rows * ng; g++) {  // -64 times the sum of each group's weights
        let sum = 0;
        for (let j = 0; j < 32; j++) sum += I[m + g * 32 + j];
        N[mc / 4 + g] = -64 * sum;
      }
      await check("matmul_q8r", () => r!.mul_mat_vec_q8(o, q, s, m, ms, mc, n, 0, rows), () => {
        F.fill(-7, o / 4, o / 4 + rows);
        r!.mul_mat_vec_q8(o, q, s, m, ms, mc, n, 0, rows);
        return close((i: number) => F[o / 4 + i], exact(64));
      });
    }

    // ---- int6 (what a Safari holds a large model in): quantize6_x's bytes and scales, and matmul_q6 on weights packed as pack6
    // does (24 bytes a group: the low nibbles of values j and j + 16 in byte j, the top bits of k, k + 8, k + 16, k + 24 in byte 16 + k)
    const sixOf = (value: number, inverse: number) => {
      const t = f(value * inverse);
      let rounded = Math.round(t);
      if (Math.abs(t % 1) === 0.5) rounded = 2 * Math.round(t / 2);
      return Math.max(-32, Math.min(31, rounded));
    };
    const packSix = (six: number[]) => {  // 32 values of -32..31 -> 24 bytes
      const b = six.map((value) => value & 63), out6 = new Uint8Array(24);
      for (let j = 0; j < 16; j++) out6[j] = (b[j] & 15) | ((b[j + 16] & 15) << 4);
      for (let kk = 0; kk < 8; kk++) out6[16 + kk] = (b[kk] >> 4) | ((b[kk + 8] >> 4) << 2) | ((b[kk + 16] >> 4) << 4) | ((b[kk + 24] >> 4) << 6);
      return out6;
    };
    const out6 = s + 8192;  // 24 bytes a group, then the scales after them
    await check("quantize6_x", () => k.quantize6_x(out6, out6 + ng * 24, x, n), () => {
      k.quantize6_x(out6, out6 + ng * 24, x, n);
      let bad = 0;
      for (let g = 0; g < ng; g++) {
        let top = 0;
        for (let j = 0; j < 32; j++) top = Math.max(top, Math.abs(v[g * 32 + j]));
        const scale = f(top / 31), inverse = scale > 0 ? f(1 / scale) : 0;
        if (F[(out6 + ng * 24) / 4 + g] !== f(scale * 0.25)) bad++;
        const packed = packSix(Array.from({ length: 32 }, (_, j) => sixOf(v[g * 32 + j], inverse)));
        for (let b = 0; b < 24; b++) if (U[out6 + g * 24 + b] !== packed[b]) bad++;
      }
      return bad ? `${bad} bytes and scales wrong` : null;
    });
    const m6 = extra + 786432, m6s = m6 + rows * ng * 24 + 64, m6c = m6s + rows * ng * 4 + 64, o6 = m6c + rows * ng * 4 + 64;
    const six = Array.from({ length: rows * ng }, () => Array.from({ length: 32 }, () => (next() % 64) - 32));
    six.forEach((group, g) => U.set(packSix(group), m6 + g * 24));
    for (let g = 0; g < rows * ng; g++) F[m6s / 4 + g] = f(1e-3 * (1 + (next() % 100)));
    const exactSix = (bias: number) => Array.from({ length: rows }, (_, i) => {
      let sum = 0;
      for (let g = 0; g < ng; g++) {
        let dot = 0;
        for (let j = 0; j < 32; j++) dot += 4 * six[i * ng + g][j] * (I[q + g * 32 + j] - bias);
        sum += dot * F[s / 4 + g] * F[m6s / 4 + i * ng + g];
      }
      return sum;
    });
    k.quantize_x(q, s, x, n, 0);
    await check("matmul_q6", () => k.mul_mat_vec_q6(o6, q, s, m6, m6s, n, 0, rows), () => {
      F.fill(-7, o6 / 4, o6 / 4 + rows);
      k.mul_mat_vec_q6(o6, q, s, m6, m6s, n, 0, rows);
      return close((i: number) => F[o6 / 4 + i], exactSix(0));
    });
    if (r) {
      k.quantize_x(q, s, x, n, 64);
      k.six_sums(m6c, m6, rows * ng);
      await check("matmul_q6r", () => r!.mul_mat_vec_q6(o6, q, s, m6, m6s, m6c, n, 0, rows), () => {
        F.fill(-7, o6 / 4, o6 / 4 + rows);
        r!.mul_mat_vec_q6(o6, q, s, m6, m6s, m6c, n, 0, rows);
        return close((i: number) => F[o6 / 4 + i], exactSix(64));
      });
    }
  }
  return { relaxed: Boolean(r), results };
}

// runs in the page, on a 64-bit memory (what a model past 4 GiB runs on: the 64-bit builds, their addresses BigInt, as
// jobs.js's addressed() passes them): each kernel's address arguments sit low or above 4 GiB in every combination, and
// the result must be the all-low one. The V8 of Node 24 (13.6) on arm64 read v128.load32_splat and load32_lane at the low
// 32 bits of such an address, which loses the weights' scales of the ternary kernels and the int8 tile's; Chromium 148
// does not. An engine that cannot make a memory this size (WebKit) is skipped.
