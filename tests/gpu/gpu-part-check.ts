// tests/gpu/gpu-part-check.ts (T742): orchestrator for gpu-part/{prompts,alone,fit}.ts.
import { run_prompts } from "../gpu-part/prompts.ts";
import { run_alone } from "../gpu-part/alone.ts";
import { run_fit } from "../gpu-part/fit.ts";

await run_prompts();
await run_alone();
await run_fit();
