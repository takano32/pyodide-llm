// Shared helpers for page-parts-check (T742).
import { fresh as made } from "../lib/fresh.ts";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { DEFAULT_MODEL, MODELS, asksBefore } from "../../src/models.ts";

export let cases = 0;
export const addCase = (n = 1) => { cases += n; };
export const getCases = () => cases;
export const fresh = (file: string) => made(new URL(`../../src/${file}`, import.meta.url));
// every export that is no function: what the owner holds now
export const held = (module: Record<string, any>) => Object.fromEntries(Object.entries(module).filter(([, value]) => typeof value !== "function").map(([name, value]) =>
  [name, value && typeof value === "object" && !Array.isArray(value) && Object.getPrototypeOf(value) === Object.prototype ? { ...value } : value]));
/** Run `event`, and hold that what the owner holds changed in `changes` and in nothing else. */
export function only(module: Record<string, any>, event: () => any, changes: Record<string, any>, what?: string) {
  const before = held(module);
  const answer = event();
  assert.deepEqual(held(module), { ...before, ...changes }, what);
  cases += 1;
  return answer;
}
export const unassignable = (module: Record<string, any>, what: string) => {
  for (const name of Object.keys(module)) assert.throws(() => { module[name] = 1; }, { name: "TypeError" }, `${what}: ${name} can be assigned from outside its module`);
  cases += 1;
};
// (T511.6: the default is not the first of the list; second and third are two others)
export const first = DEFAULT_MODEL, [second, third] = MODELS.filter((entry) => entry !== first);


export { assert, execFileSync, fileURLToPath, DEFAULT_MODEL, MODELS, asksBefore };
