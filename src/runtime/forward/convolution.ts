// forward/convolution.ts (T375.3; the layer is T260's): an LFM2's convolution layers, which keep no keys and values
// but the last taps tokens' rows. llm's short_convolution() has the rule. A kind of layer of
// forward/kinds.ts's table; a module of src/runtime/forward.ts.
//
// Their tensors: a matrix in (win: 3 dim rows), the taps (conv) and a matrix out (wout). Their state is the
// convolution's rows alone, taps of dim values a layer, which position 0 clears.
import type { Kind, Layers } from "./kinds.ts";
import type { Sizes } from "./sizes.ts";

const requirePositiveInt = (value: number, label: string): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1) {
    throw new Error(`${label} must be a positive safe integer, got ${String(value)}.`);
  }
  return value;
};

const requireNonNegativeInt = (value: number, label: string): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${label} must be a non-negative safe integer, got ${String(value)}.`);
  }
  return value;
};

const requireAlignedOffset = (value: number, label: string): number => {
  const offset = requireNonNegativeInt(value, label);
  if (offset % 4 !== 0) {
    throw new Error(`${label} must be 4-byte aligned, got ${offset}.`);
  }
  return offset;
};

const checkedProduct = (a: number, b: number, label: string): number => {
  const product = a * b;
  if (!Number.isSafeInteger(product)) {
    throw new Error(`${label} overflows safe integer bounds.`);
  }
  return product;
};

const requireMemoryRange = (byteLength: number, offset: number, bytes: number, label: string): void => {
  const end = offset + bytes;
  if (offset < 0 || bytes < 0 || !Number.isSafeInteger(end) || end > byteLength) {
    throw new Error(`${label} range [${offset}, ${end}) exceeds room memory (${byteLength} bytes).`);
  }
};

const convolutionNumbers = (sizes: Sizes) => {
  const convolution = sizes?.numbers?.convolution;
  if (!convolution) {
    throw new Error("The plan has a layer that keeps a state, and not the numbers of the layers of its kind.");
  }
  requirePositiveInt(convolution.taps, "convolution.taps");
  return convolution;
};

// the bytes of one layer's rows: the last taps tokens' values before the convolution, dim of them a token
const rowsBytes = (sizes: Sizes): number => {
  const { taps } = convolutionNumbers(sizes);
  const dim = requirePositiveInt(sizes.dim, "sizes.dim");
  return checkedProduct(checkedProduct(taps, dim, "convolution row elements"), 4, "convolution row bytes");
};

// what count of them keep (the bytes of each): their rows
const kept = (sizes: Sizes, count: number): number[] => {
  const layerCount = requireNonNegativeInt(count, "convolution layer count");
  return [checkedProduct(layerCount, rowsBytes(sizes), "convolution state bytes")];
};

export const convolution: Kind = {
  // T568.4: on the GPU (gpu/convolution.ts, T545): its matrices in and out, and its taps, taps rows of dim a layer
  gpu: {
    names: ["win", "wout", "conv"],
    matrices: ["win", "wout"],
    vectors: (sizes) => {
      const { taps } = convolutionNumbers(sizes);
      const dim = requirePositiveInt(sizes.dim, "sizes.dim");
      return { conv: ["conv", checkedProduct(taps, dim, "convolution vector elements")] };
    },
    plan: (sizes) => ({ convolution: { taps: convolutionNumbers(sizes).taps } }),
  },
  // an LFM2's form has a letter a layer: "c" for one of these, "a" for one that attends
  layers: ({ convolution }, count) => {
    const layerCount = requireNonNegativeInt(count, "layer count");
    if (!convolution) return null;
    if (typeof convolution.layers !== "string") {
      throw new Error("Convolution layers specification must be a string.");
    }
    if (convolution.layers.length < layerCount) {
      throw new Error(
        `Convolution layers specification length (${convolution.layers.length}) is shorter than layer count (${layerCount}).`,
      );
    }
    return Array.from({ length: layerCount }, (_, l) => convolution.layers[l] === "c");
  },
  // what the matrix in gives (mixed: the gates B and C and what B multiplies, 3 dim)
  frame(sizes) {
    convolutionNumbers(sizes);
    const dim = requirePositiveInt(sizes.dim, "sizes.dim");
    const mixedBytes = checkedProduct(checkedProduct(3, dim, "convolution mixed elements"), 4, "convolution mixed bytes");
    return { arrays: [["mixed", mixedBytes]] };
  },
  state: kept,
  // T545: the GPU's worker has these layers too, and their rows go up to it and come back (make()'s staging)
  staged: (sizes, count) => kept(sizes, count)[0],
  make({ plan, sizes, k, room, floats, matrix, at, S, matmuls }, count): Layers {
    const layerCount = requireNonNegativeInt(count, "convolution layer count");
    const dim = requirePositiveInt(plan.dim, "plan.dim");
    const sizesDim = requirePositiveInt(sizes.dim, "sizes.dim");
    if (dim !== sizesDim) {
      throw new Error(`Convolution plan.dim (${dim}) does not match sizes.dim (${sizesDim}).`);
    }
    const { taps: tapsCount } = convolutionNumbers(sizes);
    const D = checkedProduct(dim, 4, "convolution row stride");
    const frameStride = requireAlignedOffset(S, "frame stride S");
    const xb = requireAlignedOffset(at.xb, "at.xb");
    const xb2 = requireAlignedOffset(at.xb2, "at.xb2");
    const mixed = requireAlignedOffset(at.mixed, "at.mixed");
    const wout = matrix("wout");
    const taps = requireAlignedOffset(floats("conv"), "conv taps offset");
    const win = matrix("win");
    if (layerCount > 0) {
      if (win === null) throw new Error("Convolution layer requires the 'win' matrix.");
      if (wout === null) throw new Error("Convolution layer requires the 'wout' matrix.");
    }
    const convBytes = rowsBytes(sizes);
    const [totalBytes] = kept(sizes, layerCount);
    const convRows = requireAlignedOffset(room.alloc(totalBytes), "convRows");
    requireMemoryRange(room.U.byteLength, convRows, totalBytes, "convRows");
    if (totalBytes > 0) {
      room.F.fill(0, convRows / 4, (convRows + totalBytes) / 4);
    }
    return {
      // T545: the GPU's worker takes these layers too (gpu/block.ts): a block goes on there from these rows, and gives
      // its own back here (as they lie here)
      staging: {
        bytes: totalBytes,
        put: (to) => {
          const target = requireNonNegativeInt(to, "staging put offset");
          requireMemoryRange(room.U.byteLength, convRows, totalBytes, "convolution state");
          requireMemoryRange(room.U.byteLength, target, totalBytes, "staging put target");
          if (totalBytes > 0) {
            room.U.copyWithin(target, convRows, convRows + totalBytes);
          }
        },
        take: (from) => {
          const source = requireNonNegativeInt(from, "staging take offset");
          requireMemoryRange(room.U.byteLength, source, totalBytes, "staging take source");
          requireMemoryRange(room.U.byteLength, convRows, totalBytes, "convolution state");
          if (totalBytes > 0) {
            room.U.copyWithin(convRows, source, source + totalBytes);
          }
        },
      },
      clear() {
        requireMemoryRange(room.U.byteLength, convRows, totalBytes, "convolution state");
        if (totalBytes > 0) {
          room.F.fill(0, convRows / 4, (convRows + totalBytes) / 4);
        }
      },
      // count tokens through the a-th layer, from xb (the norm of x) into xb2. The two matrices go out once for all the
      // tokens, as an attending layer's; between them a token at a time, for the rows after a token are what the next
      // one reads: the rows move up by one, and the kernel writes this token's (B * z) and the convolution times C over
      // xb. Only this thread touches the rows, outside every phase: a phase that is run again (T120) reads what it read.
      layer: (a) => {
        const layerIndex = requireNonNegativeInt(a, "convolution layer index");
        if (layerIndex >= layerCount) {
          throw new Error(`Convolution layer index ${layerIndex} out of bounds for ${layerCount} layers.`);
        }
        return (tokensCount) => {
          const tokens = requireNonNegativeInt(tokensCount, "token count");
          if (tokens === 0) return;
          const rows = convRows + layerIndex * convBytes;
          requireMemoryRange(room.U.byteLength, rows, convBytes, "convolution layer rows");
          const rowStart = rows / 4;
          const rowEnd = (rows + convBytes) / 4;
          const snapshot = room.F.slice(rowStart, rowEnd);
          try {
            matmuls(xb, tokens, [[win, mixed, frameStride, layerIndex]]);
            const { F } = room;
            for (let t = 0; t < tokens; t++) {
              const stepOffset = checkedProduct(t, frameStride, "token frame offset");
              F.copyWithin(rowStart, (rows + D) / 4, rowEnd);
              k.short_conv(xb + stepOffset, taps + layerIndex * convBytes, rows, mixed + stepOffset, dim, tapsCount);
            }
            matmuls(xb, tokens, [[wout, xb2, frameStride, layerIndex]]);
          } catch (err) {
            if (rows + convBytes <= room.U.byteLength) {
              room.F.set(snapshot, rowStart);
            }
            throw err;
          }
        };
      },
    };
  },
};
