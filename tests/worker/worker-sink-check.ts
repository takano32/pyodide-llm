// tests/worker/worker-sink-check.ts (T742): orchestrator for worker-sink/{form,alone}.ts.
import { run_form } from "../worker-sink/form.ts";
import { run_alone } from "../worker-sink/alone.ts";

await run_form();
await run_alone();
