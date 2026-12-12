// shaders/common.ts (T351): what the shaders of every family share: the size of a group of weights, and the Step
// struct that every step of a layer reads.
// A part of src/runtime/shaders.ts, which is the window: everything outside src/runtime/shaders/ imports that file and no part.
// The statements are those of the one file shaders.js was, as they were. A part takes its neighbours' names by static imports (T367.3:
// a bundler links them).

export const GROUP = 32;
// (T379.2) how the weights of a matrix are packed, where a shader's text reads them packed: int8 (four to a u32, a
// scale a group of 32; int6 is widened to it as it goes up, T155) or ternary codes (sixteen to a u32, a scale a group
// of 128, T232). The name of the choice for every maker that has both: the prompt's DP4A tile and a token's DP4A matrix
// (T547.2.4: and Q4_K's blocks of 256, as they are; T547.3.3: and every type of llama.cpp's
// blocks the GPU reads, BLOCK_PACKINGS, in the order of the catalogue: superblocks.ts's SUPERBLOCKS)
export const BLOCK_PACKINGS = ["Q4_K", "Q2_K", "Q3_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "IQ4_XS"] as const;
export type BlockPacking = (typeof BLOCK_PACKINGS)[number];
export type Packing = "int8" | "ternary" | BlockPacking;
const BLOCK_PACKING_SET = new Set<string>(BLOCK_PACKINGS);
export const isBlockPacking = (weights: string): weights is BlockPacking => BLOCK_PACKING_SET.has(weights);
export const mapBlockPackings = <V>(fn: (packing: BlockPacking) => V): Record<BlockPacking, V> => ({
  Q4_K: fn("Q4_K"), Q2_K: fn("Q2_K"), Q3_K: fn("Q3_K"), Q5_K: fn("Q5_K"), Q6_K: fn("Q6_K"),
  IQ2_XXS: fn("IQ2_XXS"), IQ2_XS: fn("IQ2_XS"), IQ2_S: fn("IQ2_S"),
  IQ3_XXS: fn("IQ3_XXS"), IQ3_S: fn("IQ3_S"), IQ1_S: fn("IQ1_S"), IQ1_M: fn("IQ1_M"), IQ4_XS: fn("IQ4_XS"),
});

// the tokens of a request and the position of the first, written once per request: every step of a layer reads it
import { WGSL_MODULES } from "./wgsl-bundle.ts";
const STEP = /struct Step\s*\{[^}]+\}/.exec(WGSL_MODULES.common)?.[0] ?? /* wgsl */ `struct Step { tokens: u32, pos: u32, unused0: u32, unused1: u32 }`;


/** Slice one or more named WGSL `fn` declarations from a bundled `.wgsl` module (T1049). */
function wgslFn(mod: string, ...names: string[]): string {
  const out: string[] = [];
  for (const name of names) {
    const start = mod.indexOf(`fn ${name}(`);
    if (start < 0) continue;
    const end = mod.indexOf("\n}", start);
    if (end >= 0) out.push(mod.slice(start, end + 2));
  }
  return out.length ? `\n${out.join("\n")}` : "";
}


/** Slice one or more named WGSL `struct` declarations from a bundled `.wgsl` module (T1050). */
function wgslStruct(mod: string, ...names: string[]): string {
  const out: string[] = [];
  for (const name of names) {
    const start = mod.indexOf(`struct ${name} {`);
    if (start < 0) continue;
    const end = mod.indexOf("}", start);
    if (end >= 0) out.push(mod.slice(start, end + 1));
  }
  return out.join("\n");
}

/** Slice one or more named WGSL `const` declarations from a bundled `.wgsl` module (T1050). */
function wgslConst(mod: string, ...names: string[]): string {
  const out: string[] = [];
  for (const name of names) {
    const start = mod.indexOf(`const ${name}:`);
    if (start < 0) continue;
    const end = mod.indexOf(";", start);
    if (end >= 0) out.push(mod.slice(start, end + 1));
  }
  return out.length ? `\n${out.join("\n")}` : "";
}

export { wgslFn, wgslStruct, wgslConst,  STEP };
