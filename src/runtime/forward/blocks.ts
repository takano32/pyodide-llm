// forward/blocks.ts (T502.2, T1706): what an engine makes once for the kernels of llama.cpp's blocks (T363.5), apart from
// createForward() (engine.ts), which calls it where the model has rows of such a type. A module of src/runtime/forward.ts.

import type { Part, Plan, Tensor } from "../contracts/plan.ts";
import type { Kernels } from "../jobs.ts";
import { BLOCK_TABLES, SPREAD_THREADS, packingOf, spreadBytes } from "../jobs.ts";

const SIGNED_DOTS_SCRATCH_BYTES = 64;
const SIGNED_DOTS_USED_BYTES = 48;

export type BlockTablesKernels = Pick<Kernels, "sb_tables">;
export type RelaxedBlockKernels = Partial<Pick<Kernels, "mul_mat_sb_wide" | "signed_dots">>;

export type BlockTablesParams = {
  k: BlockTablesKernels;
  relaxed: RelaxedBlockKernels | null;
  alloc(bytes: number): number;
  memory: WebAssembly.Memory;
  base: number;
  tensors: Plan["tensors"];
  partsOf(t: Tensor): Part[];
  signed: boolean | undefined;
};

export type BlockTablesResult = {
  tables: number;
  spread: number;
};

function assertByteRange(memory: WebAssembly.Memory, offset: number, bytes: number, label: string): void {
  if (!Number.isSafeInteger(offset) || offset < 0) {
    throw new Error(`Invalid ${label} offset: ${String(offset)}.`);
  }
  if (!Number.isSafeInteger(bytes) || bytes < 0) {
    throw new Error(`Invalid ${label} byte length: ${String(bytes)}.`);
  }
  if (offset + bytes > memory.buffer.byteLength) {
    throw new Error(
      `${label} range [${offset}, ${offset + bytes}) exceeds WebAssembly memory size (${memory.buffer.byteLength} bytes).`,
    );
  }
}

/** T363.5: what the kernels of llama.cpp's blocks read besides a matrix: their tables, made here once of the
 * checkpoint's codebooks; and for the tile of the signed dot product, taken where this engine's relaxed SIMD multiplies
 * signed bytes by signed bytes exactly (every pair of bytes is asked, once: signed, the tests' answer instead), the bytes
 * each thread spreads a row into, for the widest row there is (0: none). alloc() takes the engine's memory. */
export function blockTables({
  k,
  relaxed,
  alloc,
  memory,
  base,
  tensors,
  partsOf,
  signed,
}: BlockTablesParams): BlockTablesResult {
  if (!Number.isSafeInteger(base) || base < 0) {
    throw new Error(`Invalid checkpoint base offset: ${String(base)}.`);
  }
  const codebooks = tensors.codebooks;
  if (!codebooks || !Number.isSafeInteger(codebooks.offset) || codebooks.offset < 0) {
    throw new Error("The kernels of llama.cpp's blocks did not make their tables of this checkpoint.");
  }
  const codebooksAt = base + codebooks.offset;
  if (!Number.isSafeInteger(codebooksAt) || codebooksAt > memory.buffer.byteLength) {
    throw new Error(`Codebooks offset ${String(codebooksAt)} exceeds WebAssembly memory size (${memory.buffer.byteLength} bytes).`);
  }
  const tables = alloc(BLOCK_TABLES);
  assertByteRange(memory, tables, BLOCK_TABLES, "block tables");
  if (k.sb_tables(tables, codebooksAt) !== BLOCK_TABLES) {
    throw new Error("The kernels of llama.cpp's blocks did not make their tables of this checkpoint.");
  }

  let spread = 0;
  if (relaxed?.mul_mat_sb_wide && (signed ?? signedDots(memory, relaxed, alloc(SIGNED_DOTS_SCRATCH_BYTES)))) {
    let widest = 0;
    for (const t of Object.values(tensors)) {
      if (!t || !partsOf(t).some(({ kind }) => packingOf(kind)?.tabled !== undefined)) continue;
      const width = t.shape.length > 0 ? t.shape[t.shape.length - 1] : undefined;
      if (width === undefined || !Number.isSafeInteger(width) || width <= 0) {
        throw new Error(`Invalid tabled tensor row width: ${String(width)}.`);
      }
      if (width > widest) widest = width;
    }
    if (widest > 0) {
      const spreadTotal = SPREAD_THREADS * spreadBytes(widest);
      spread = alloc(spreadTotal);
      assertByteRange(memory, spread, spreadTotal, "block spread scratch");
    }
  }
  return { tables, spread };
}

// Whether the relaxed dot product of this engine multiplies signed bytes by signed bytes exactly, for every pair of
// bytes: what mul_mat_sb_wide needs (kernels/README.md; arm64's does, x86's takes the second for unsigned). at: 48 bytes
function signedDots(memory: WebAssembly.Memory, r: RelaxedBlockKernels, at: number): boolean {
  if (typeof r.signed_dots !== "function") return false;
  assertByteRange(memory, at, SIGNED_DOTS_USED_BYTES, "signed_dots scratch");
  if (at % 4 !== 0) {
    throw new Error(`signed_dots scratch offset must be 4-byte aligned, got ${at}.`);
  }
  const I8 = new Int8Array(memory.buffer);
  const I32 = new Int32Array(memory.buffer);
  const outBase = at / 4 + 8;
  try {
    for (let x = -128; x < 128; x++) {
      for (let y0 = -128; y0 < 128; y0 += 16) {
        let want = 0;
        for (let j = 0; j < 16; j++) {
          I8[at + j] = x;
          I8[at + 16 + j] = y0 + j;
          want += x * (y0 + j);
        }
        r.signed_dots(at + 32, at, at + 16);
        if (I32[outBase] + I32[outBase + 1] + I32[outBase + 2] + I32[outBase + 3] !== want) return false;
      }
    }
    return true;
  } finally {
    // Always wipe temporary probe inputs/outputs from shared WASM scratch memory.
    I8.fill(0, at, at + SIGNED_DOTS_USED_BYTES);
  }
}
