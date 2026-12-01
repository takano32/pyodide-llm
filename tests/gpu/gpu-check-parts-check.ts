// T357.3: the parts of tests/gpu/gpu-check.ts that need no GPU, no browser and no Pyodide, each by itself on made-up
// numbers. gpu-check itself runs in CI alone (gpu-prompt.yml: WebGPU is not run on the development machine), so until
// this check nothing of it ran anywhere else: a verdict that passed a wrong GPU, or a line of the log that lost a
// column, showed in a run of twenty minutes or not at all.
//   - measures.ts: the worst row, the scale, the KL divergence, on numbers worked by hand;
//   - models.ts: which made-up models an engine runs, and that every name it sorts by is a model;
//   - verdicts.ts: a model's lines and whether they failed, for runs that are as they should be and for runs that are
//     wrong in one thing each (a layer past its line, a NaN, a scale, another token, tokens the GPU did not take), by
//     the arithmetic of the run's form (float32, f16, the packed shaders against Q8); the quantizers' line; the lines of
//     a late GPU, a refused adapter, the shaders remembered, the GPU alone, a weight that is no finite number;
//   - steps.ts: the steps left on the CPU for a reason that is right or not, and a generation's steps as NumPy's and
//     wrong in one thing each;
//   - tables.ts: the tables' columns and rows, a line a run, the seconds;
//   - harness.js: it is a module Node can read, the runtime's files it imports are in this tree, and the one rewriting
//     Dawn's worker thread needs (engines.ts) reaches each of them;
//   - reference.ts's Python, in the native Python with NumPy alone: the cache that rounds to float16 and the matrix
//     that takes its input in 8 bits.
// What it does not run: reference.ts's cases (Pyodide and the engine) and engines.ts (a browser, or Dawn); and no
// number here says that a shader is right.
//
//   node tests/gpu/gpu-check-parts-check.ts      (PYTHON=.venv/bin/python; about a second)
import assert from "node:assert/strict";
import fs from "node:fs";
import { execFileSync } from "node:child_process";
import { parse } from "@babel/parser";
import { runtime } from "../tree.ts";
import { floats, worstRow, worstAt, argmax, logSoftmax, divergence, scaleOff } from "../gpu-check/measures.ts";
import { NAN_MODELS, NAN_CHOICES, SYNTHETIC, DAWN_ONLY, madeUpOn } from "../gpu-check/models.ts";
import { GEN, GPU_LINE, HALF_LINE, K, K_PACKED, K_PACKED_STEPS, K_HALF, NUDGES, REAL_CEILING, SCALE_LINE, TIE } from "../gpu-check/lines.ts";
import { promptsOnGpu, quantizersWrong, modelWrong } from "../gpu-check/verdicts.ts";
import { unbound, stepsRight } from "../gpu-check/steps.ts";
import { layerTables } from "../gpu-check/tables.ts";
import { PYTHON } from "../gpu-check/reference.ts";
import { checks, check, said, b64, numbers, LAYERS, N, KV, VOCAB, HEADER, SIZE, rows, KEYS, VALUES, moved, E16, Q8, LOGITS, GREEDY, greedyRows, GREEDY_KEYS, GREEDY_VALUES, REFERENCE, CASE, CPU, runOf, model, runLine, E16S, Q8S, PROMPT, steps } from "./gpu-check-parts-shared.ts";
import { runMore } from "./gpu-check-parts-more.ts";


await runMore();

console.log(`gpu-check-parts-check: ok (${checks} checks; ${Object.keys(SYNTHETIC).length} made-up models, a made-up case of ${LAYERS} layers and ${N} positions)`);

