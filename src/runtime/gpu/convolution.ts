// gpu/convolution.ts (T545, T568.2): an LFM2's convolution layers on the GPU, a kind of gpu/kinds.ts's table: in a block
// the matrix in (from the normed stream into mixed: B, C and z, 3 dim a token), SHORT_CONV (into xb: h = B × z over the
// rows the layer goes on from, times C) and CONV_STATE (the rows moved on by the block's tokens), the matrix out; a
// token's step the same on a token's vectors; the rows the layers go on from, taps rows of dim a layer, place after
// place, as the CPU keeps them (forward/convolution.ts), and the check of a first layer of this kind.
// (a module of the model's GPU worker, gpu.ts, which a bundler links it into)
import { ENGINE } from "../shaders/engine.ts";
import type { Pass } from "./device.ts";
import { bind, buffer, COPY_DST, COPY_SRC, dispatch, MAP_READ, pipelineOf, STORAGE, uniform, within } from "./device.ts";
import type { GpuKind } from "./kinds.ts";

function assertPositiveInt(value: number, name: string): number {
  if (!Number.isSafeInteger(value) || value <= 0) {
    throw new Error(`${name} must be a positive safe integer, got ${value}`);
  }
  return value;
}

function assertIndexInRange(index: number, length: number, name: string): void {
  if (!Number.isSafeInteger(index) || index < 0 || index >= length) {
    throw new Error(`${name} (${index}) out of bounds [0, ${length})`);
  }
}

export const convolution: GpuKind = {
  matrices: () => ({ mix: ["win"], join: ["wout"] }),
  async block(m) {
    const { plan } = m;
    const convSpec = plan.convolution;
    if (!convSpec) throw new Error("missing convolution plan");
    const B = assertPositiveInt(plan.batch, "plan.batch");
    const dim = assertPositiveInt(plan.dim, "plan.dim");
    const taps = assertPositiveInt(convSpec.taps, "plan.convolution.taps");
    const places = plan.kinds.filter((kind) => kind === "convolution").length;
    if (places <= 0) {
      throw new Error("convolution plan requires at least one convolution layer");
    }
    const groups = Math.ceil(dim / 64);
    const [short, state] = await within(
      Promise.all([ENGINE.SHORT_CONV, ENGINE.CONV_STATE].map((code) => pipelineOf(m, code))),
      "the convolution's shaders",
    );
    const mixedBytes = assertPositiveInt(B * 3 * dim * 4, "convolution mixed buffer bytes");
    const bytes = assertPositiveInt(places * taps * dim * 4, "convolution state buffer bytes");
    const mixed = buffer(m, mixedBytes);
    const rows = buffer(m, bytes, STORAGE | COPY_DST | COPY_SRC);
    return {
      states: [{ buffer: rows, bytes }],
      // a layer's matrix in, its two shaders on the layer's taps and rows (at its place), its matrix out
      layer({ place, product, out }) {
        assertIndexInRange(place, places, "convolution layer place");
        const b = m.block;
        const V = m.weights.vectors;
        if (!b || !V?.conv) throw new Error("missing convolution vectors");
        const shape = uniform(m, new Uint32Array([dim, taps, place * taps * dim, 0]));
        const into = product("win", b.xb, mixed);
        const convolved = bind(m, short, [mixed, V.conv, rows, b.xb, shape, b.step]);
        const moved = bind(m, state, [mixed, rows, shape, b.step]);
        const wout = out("wout", b.xb);
        // (the last layer leaves the convolution alone: the rows are all a prompt's token leaves there)
        return ({ pass, count, last, multiplied, quantized }) => {
          if (!last && (!Number.isSafeInteger(count) || count <= 0)) {
            throw new Error(`convolution dispatch count must be a positive safe integer, got ${count}`);
          }
          multiplied(into);
          if (!last) dispatch(pass, short, convolved, groups, count);
          dispatch(pass, state, moved, groups);
          if (last) return true;
          quantized(b.quantizeXb);
          multiplied(wout);
          return false;
        };
      },
      // T545.2: a token's: the matrix in from the normed stream into a token's mixed, SHORT_CONV and CONV_STATE on the
      // place's taps and rows (as a prompt's block binds them: the rows a block left, its own after), the matrix out
      async tokens({ params, layers }) {
        const token = buffer(m, assertPositiveInt(3 * dim * 4, "convolution token buffer bytes"));
        const mix = layers.map((at) => params(3 * dim, dim, 0, at));
        const wout = params(dim, dim);
        const conv = [...Array(places)].map((_, p) => uniform(m, new Uint32Array([dim, taps, p * taps * dim, 0])));
        return {
          step({ l, place, matrix, plain, joining, normed }) {
            assertIndexInRange(place, places, "convolution token place");
            assertIndexInRange(l, mix.length, "convolution token layer");
            const g = m.tokens;
            const W = m.weights;
            const V = W.vectors;
            const win = W.matrices.win;
            const woutM = W.matrices.wout;
            if (!g || !V?.conv || !win || !woutM) throw new Error("missing convolution token state");
            const winLayer = win.pieces[0]?.layers[place];
            const woutLayer = woutM.pieces[0]?.layers[place];
            if (!winLayer || !woutLayer) throw new Error(`missing convolution matrix layer at place ${place}`);
            const convolved = plain(g.xb, g.u.quantizeNormed, dim);
            return [
              ...normed.norm,
              ...normed.quantize,
              matrix("mix", winLayer, normed.input, mix[l], 3 * dim, [[5, token]]),
              [short, bind(m, short, [token, V.conv, rows, g.xb, conv[place], g.step]), groups, 1],
              [state, bind(m, state, [token, rows, conv[place], g.step]), groups, 1],
              ...convolved.quantize,
              ...joining(V.attentionPost, woutLayer, convolved.input, wout),
            ] satisfies Pass[];
          },
        };
      },
      // T545.2: a first layer of this kind goes on from rows of random numbers, ±1, whose last taps - 1 it reads and moves
      // on by one, its own row last; and it keeps no keys and values. As the CPU has it (convolution.ts): mixed = win · xn,
      // of which B, C and z; h = B × z; C × (taps[0] × rows[1] + ... + taps[taps - 2] × rows[taps - 1] + taps[taps - 1] × h);
      // wout of that. Its rows after: rows[1] to rows[taps - 1], then h
      first(owned) {
        const rows0 = new Float32Array(taps * dim).map(() => Math.random() * 2 - 1);
        m.device.queue.writeBuffer(rows, 0, rows0);
        const readBytes = taps * dim * 4;
        const read = buffer(m, readBytes, MAP_READ | COPY_DST, owned);
        return {
          copies: (encoder) => encoder.copyBufferToBuffer(rows, 0, read, 0, readBytes),
          async then({ xn, matmul, vectorOf, behind, off, largest, line }) {
            await read.mapAsync(MAP_READ);
            let after: Float32Array;
            try {
              after = new Float32Array(read.getMappedRange().slice(0));
            } finally {
              read.unmap();
            }
            const mixedOut = matmul("win", xn);
            const weights = vectorOf("conv");
            if (!weights) throw new Error("missing conv weights");
            if (mixedOut.length < 3 * dim) {
              throw new Error(`mixed convolution projection too short: ${mixedOut.length} < ${3 * dim}`);
            }
            if (weights.length < taps * dim) {
              throw new Error(`convolution weights too short: ${weights.length} < ${taps * dim}`);
            }
            const now = new Float64Array(dim);
            const out = new Float64Array(dim);
            for (let c = 0; c < dim; c++) {
              now[c] = mixedOut[c] * mixedOut[2 * dim + c];
              let sum = 0;
              for (let j = 0; j < taps; j++) {
                sum += weights[j * dim + c] * (j < taps - 1 ? rows0[(j + 1) * dim + c] : now[c]);
              }
              out[c] = mixedOut[dim + c] * sum;
            }
            const o = behind(matmul("wout", out), "attentionPost");
            const moved = after.subarray(0, (taps - 1) * dim).every((value, i) => value === rows0[dim + i]);
            const refScale = largest(now);
            const diff = off(after.subarray((taps - 1) * dim), now);
            const rowOff = refScale === 0 ? (diff === 0 ? 0 : Number.POSITIVE_INFINITY) : diff / refScale;
            const wrong =
              !moved || !Number.isFinite(rowOff) || !(rowOff <= line)
                ? `the first layer's rows are ${moved ? `${rowOff.toExponential(2)} of their largest from JavaScript's (line ${line})` : "not moved on by one"}`
                : null;
            return { o, wrong };
          },
        };
      },
    };
  },
};
