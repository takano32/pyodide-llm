// src/bench.ts: the table a visitor pastes into an issue (T45). A plain module, so this runs in Node alone.
//
//   node tests/bench/bench.ts
//
// T643.13: the asserts are in tests/bench/, a part for each of src/benchmark/tables/'s modules, run here in the order they were
// written in (a part reads by name what an earlier part made; tests/unchanged/unchanged.ts's bench writes down every call to
// src/bench.ts in that order, so the parts are not run alone and not reordered).
import "./rounds.ts";
import "./cpu.ts";
import "./gpu.ts";
import "./layersteps.ts";
import "./generate.ts";
import "./path.ts";
import "./summary.ts";
import "./warnings.ts";
import "./sections.ts";
import "./gpuplan.ts";
import "./ternary.ts";
import "./speed.ts";

console.log("ok");
