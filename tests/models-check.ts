// src/models.ts: every model says where it comes from and under which license (T87). Node alone.
//
//   node tests/models-check.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import { DEFAULT_MODEL, FORMER_IDS, GROUPS, LICENSES, entryOf, LICENSE_TEXTS, MODELS, NOTICES, PAGE_MEMORY, SIX_OF_EIGHT, UNASKED_BYTES, asksBefore, filled, memoryFailure, writesJapanese, memoryWarning, modelBytes, sourceOf, sources, weightsFor } from "../src/models.ts";
import { BINARY_OF_EIGHT } from "../src/models/memory.ts";
import { PYTHON_OVERRIDES } from "../src/runtime/built/facts/overrides.ts";
import { contextOf, keptNames } from "../src/runtime/kept.ts";
import { PLAIN_ROPE, QWEN3_FROM_IM_START, QWEN3_OWN_BOS, qwen35 } from "../src/models/formats.ts";
import { BUILT } from "../src/models/built.ts";
import { HF_JAPANESE } from "../src/models/hf-japanese.ts";
import { HF_JAPANESE_LARGE } from "../src/models/hf-japanese-large.ts";
import { HF_CLASSICS } from "../src/models/hf-classics.ts";
import { HF_FAMILIES } from "../src/models/hf-families.ts";
import { OVERRIDDEN, overridesWrong, used, listed, byId, big, small, qwen, bonsai, largest, binary27, seven, three } from "./models-shared.ts";
import { runMore } from "./models-check-more.ts";


await runMore();

console.log("ok");

