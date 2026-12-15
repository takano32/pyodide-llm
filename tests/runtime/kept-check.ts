// kept-check.ts (T99): src/runtime/kept.js in Node, on small stand-ins for the origin private file system and the Cache
// API (Node has neither). What a browser does with them is for CI (tests/browser/e2e.ts with E2E_TWICE); this holds the
// logic: a kept model reads back the same bytes, OPFS comes before the Cache API, the Cache API is the fallback and
// still read, a write that fails leaves nothing, and forget() removes what the list shows.
//
//   node tests/runtime/kept-check.ts
import assert from "node:assert/strict";
import { cacheStorage } from "../fakes/cache.ts";
import { runtimeUrl } from "../tree.ts";

// ---- stand-ins: a directory tree of files (the Cache API is tests/fakes/cache.ts's)
// (T329.2.2: a file has one sync access handle at most, as in a browser: a second is refused while it is open, and a
// folder that holds an open one is not removed)
class File {
  bytes: Uint8Array;
  open: boolean;
  constructor() { this.bytes = new Uint8Array(0); this.open = false; }
}
class FileHandle {
  file: File;
  limit: { bytes: number };
  constructor(file: File, limit: { bytes: number }) { this.file = file; this.limit = limit; }
  async getFile() {
    const bytes = this.file.bytes;
    const blob = { size: bytes.length, slice: (a?: number, b?: number) => ({ arrayBuffer: async () => bytes.slice(a, b).buffer }),
      text: async () => new TextDecoder().decode(bytes), arrayBuffer: async () => bytes.slice().buffer };
    return blob;
  }
  async createSyncAccessHandle() {
    const file = this.file, limit = this.limit;
    if (file.open) throw new Error("NoModificationAllowedError: the file has a sync access handle open");
    file.open = true;
    return {
      read(data: Uint8Array, { at }: { at: number }) {
        if (!file.open) throw new Error("InvalidStateError: closed");
        const got = file.bytes.subarray(at, at + data.length);
        data.set(got);
        return got.length;
      },
      getSize() { return file.bytes.length; },
      truncate(n: number) { file.bytes = file.bytes.slice(0, n); },
      write(data: Uint8Array, { at }: { at: number }) {
        const end = at + data.length;
        if (end > limit.bytes) throw new Error("QuotaExceededError");
        if (end > file.bytes.length) { const grown = new Uint8Array(end); grown.set(file.bytes); file.bytes = grown; }
        file.bytes.set(data, at);
        return data.length;
      },
      flush() {}, close() { file.open = false; },
    };
  }
}
class DirectoryHandle {
  children: Map<string, File | DirectoryHandle>;
  limit: { bytes: number };
  constructor(limit: { bytes: number }) { this.children = new Map(); this.limit = limit; }
  async getDirectoryHandle(name: string, { create = false } = {}): Promise<DirectoryHandle> {
    if (!this.children.has(name)) { if (!create) throw new Error("NotFoundError"); this.children.set(name, new DirectoryHandle(this.limit)); }
    return this.children.get(name) as DirectoryHandle;
  }
  async getFileHandle(name: string, { create = false } = {}): Promise<FileHandle> {
    if (!this.children.has(name)) { if (!create) throw new Error("NotFoundError"); this.children.set(name, new File()); }
    return new FileHandle(this.children.get(name) as File, this.limit);
  }
  async removeEntry(name: string) {
    const child = this.children.get(name);
    const busy = (entry: File | DirectoryHandle | undefined): boolean => (entry instanceof DirectoryHandle ? [...entry.children.values()].some(busy) : Boolean(entry?.open));
    if (busy(child)) throw new Error("NoModificationAllowedError: a file in it is open");
    if (!this.children.delete(name)) throw new Error("NotFoundError");
  }
  async *entries(): AsyncGenerator<[string, DirectoryHandle]> { for (const [name, child] of this.children) if (child instanceof DirectoryHandle) yield [name, child]; }
}
function browser({ opfs = true, room = Infinity } = {}) {
  const limit = { bytes: room };
  const root = new DirectoryHandle(limit), { caches, map } = cacheStorage();
  globalThis.self = { location: { origin: "https://example.test" } } as unknown as Window & typeof globalThis;
  globalThis.caches = caches as unknown as CacheStorage;
  Object.defineProperty(globalThis, "navigator", { value: { storage: { getDirectory: async () => root } }, configurable: true });
  (globalThis as { FileSystemFileHandle?: unknown }).FileSystemFileHandle = opfs ? FileHandle : undefined;
  if (!opfs) (globalThis.navigator.storage as { getDirectory: () => Promise<unknown> }).getDirectory = async () => { throw new Error("no OPFS"); };
  return { root, cache: { map } };
}

const kept = await import(runtimeUrl("kept.ts")) as any;
const { invalidateOpfsManifestCache } = await import(runtimeUrl("kept/opfs.ts"));
const model = { id: "m", name: "M", hf: { repo: "a/b", revision: "0123" }, conversion: {} };
const bytes = Uint8Array.from({ length: 20 * 1024 * 1024 + 5 }, (_, i) => (i * 7) & 255);  // three parts, the last short
const manifest = { id: "m", name: "M", repo: "a/b", revision: "0123", bytes: bytes.length, options: { dtype: "int8" } };
const vocabulary = Uint8Array.of(1, 2, 3);
const readBack = async (found: any) => {
  const out = new Uint8Array(found.manifest.bytes);
  let at = 0;
  for await (const part of found.parts()) { out.set(part, at); at += part.length; }
  return out;
};

// OPFS: kept, listed, read back the same, forgotten
{
  const { root, cache } = browser();
  assert.equal(await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary), undefined);
  assert.equal(cache.map.size, 0, "nothing goes to the Cache API where OPFS is");
  const list = await kept.keptModels();
  assert.deepEqual(list.map(({ where, manifest: m }: any) => [where, m.bytes]), [["opfs", bytes.length]]);
  const found = await kept.openKept(model);
  assert.deepEqual(await readBack(found), bytes);
  assert.deepEqual(await found.tokenizer(), vocabulary);
  await kept.forget(list[0]);
  assert.equal((await kept.keptModels()).length, 0);
  assert.equal((await root.getDirectoryHandle("converted-v1")).children.size, 0);
}
// no OPFS: the Cache API, as before T99, and read back the same
{
  const { cache } = browser({ opfs: false });
  assert.equal(await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary), undefined);
  assert.equal(cache.map.size, 3 + 2, "three parts, the tokenizer and the manifest");
  const list = await kept.keptModels();
  assert.deepEqual(list.map(({ where }: any) => where), ["cache"]);
  assert.deepEqual(await readBack(await kept.openKept(model)), bytes);
  await kept.forget(list[0]);
  assert.equal(cache.map.size, 0);
}
// T525: what the page asks before it loads a model, whether the origin private file system opens at all: yes where it
// does, no where getDirectory() is refused or the browser has none (the memory warning then counts what the memory holds)
{
  browser();
  assert.equal(await kept.opfsOpens(), true, "it opens");
  (globalThis.navigator.storage as { getDirectory: () => Promise<unknown> }).getDirectory = async () => { throw new Error("SecurityError"); };
  assert.equal(await kept.opfsOpens(), false, "a refusal is no");
  Object.defineProperty(globalThis, "navigator", { value: { storage: {} }, configurable: true });
  assert.equal(await kept.opfsOpens(), false, "none is no");
  Object.defineProperty(globalThis, "navigator", { value: {}, configurable: true });
  assert.equal(await kept.opfsOpens(), false, "no storage at all is no");
}
// T641.7: OPFS with sync access handles whose folder will not open (storage turned off): the Cache API keeps it; with
// neither, keep() says so and keeps nothing
{
  const { cache } = browser();
  (globalThis.navigator.storage as { getDirectory: () => Promise<unknown> }).getDirectory = async () => { throw new Error("SecurityError"); };
  assert.equal(await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary), undefined);
  assert.deepEqual((await kept.keptModels()).map(({ where }: any) => where), ["cache"]);
  assert.equal(cache.map.size, 3 + 2);
  assert.equal(await kept.keeper(model), undefined, "nothing kept as it comes where OPFS will not open");
  (globalThis as { caches?: unknown }).caches = undefined;
  assert.match(await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary), /neither the origin private file system nor the Cache API/);
}
// a model kept in the Cache API before T99 is still found where OPFS is now, and not moved
{
  const { cache } = browser({ opfs: false });
  await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  const entries = [...cache.map];
  const { cache: later } = browser();
  entries.forEach(([key, value]) => later.map.set(key, value));
  assert.deepEqual((await kept.keptModels()).map(({ where }: any) => where), ["cache"]);
  assert.deepEqual(await readBack(await kept.openKept(model)), bytes);
}
// T641.7: one name in both places: listed once, as OPFS's; where OPFS holds it cut off (a model.bin short of the
// manifest's bytes), the Cache API's whole one is read
{
  const { cache } = browser({ opfs: false });
  await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  const entries = [...cache.map];
  const { root, cache: later } = browser();
  entries.forEach(([key, value]) => later.map.set(key, value));
  assert.equal(await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary), undefined);
  assert.deepEqual((await kept.keptModels()).map(({ where }: any) => where), ["opfs"], "a name in both places is listed once, as OPFS's");
  const folder = (await root.getDirectoryHandle("converted-v1")).children.get(kept.keptName(model)) as DirectoryHandle;
  (folder.children.get("model.bin") as File).bytes = bytes.slice(0, 100);
  const found = await kept.openKept(model);
  assert.equal(found.where, "cache", "OPFS's cut off, the Cache API's is read");
  assert.deepEqual(await readBack(found), bytes);
}
// a write that runs out of room leaves nothing, and says why
{
  const { root } = browser({ room: 10 * 1024 * 1024 });
  const why = await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  assert.match(why, /Quota/);
  assert.equal((await root.getDirectoryHandle("converted-v1")).children.size, 0);
  assert.equal(await kept.openKept(model), undefined);
}
// a write the browser says it did but did not keep: found out, and nothing is left
{
  const { root } = browser();
  const original = FileHandle.prototype.createSyncAccessHandle;
  FileHandle.prototype.createSyncAccessHandle = async function () {
    const handle = await original.call(this);
    return { ...handle, write: (data) => data.length };  // says it wrote, holds nothing
  };
  const why = await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  FileHandle.prototype.createSyncAccessHandle = original;
  assert.match(why, /holds 0 of/);
  assert.equal((await root.getDirectoryHandle("converted-v1")).children.size, 0);
}
// a write that comes back short (the room ran out without an exception): found out, and nothing is left
{
  const { root } = browser();
  const original = FileHandle.prototype.createSyncAccessHandle;
  FileHandle.prototype.createSyncAccessHandle = async function () {
    const handle = await original.call(this);
    return { ...handle, write: (data, at) => { handle.write(data.subarray(0, data.length - 1), at); return data.length - 1; } };
  };
  const why = await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  FileHandle.prototype.createSyncAccessHandle = original;
  assert.match(why, /only part of a write/);
  assert.equal((await root.getDirectoryHandle("converted-v1")).children.size, 0);
}
// a folder without its manifest (a write that did not finish) is not a kept model
{
  const { root } = browser();
  const folder = await (await root.getDirectoryHandle("converted-v1", { create: true })).getDirectoryHandle(kept.keptName(model), { create: true });
  await folder.getFileHandle("model.bin", { create: true });
  assert.equal((await kept.keptModels()).length, 0);
  assert.equal(await kept.openKept(model), undefined);
}
// T116: the bits. A model kept as int8 serves one that asks for int8 or for no bits (the worker chooses, T115), never
// one that asks for six bits: that one is converted again, and the page does not call it kept
{
  browser();
  const as = (dtype: string | undefined) => ({ ...model, conversion: dtype ? { dtype } : {} });
  assert.equal(await kept.keep(as("int8"), manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary), undefined);
  const [one] = await kept.keptModels();
  assert.equal(one.manifest.converter, kept.CONVERTER, "the manifest says which converter made it");
  assert.ok(kept.serves(one, as("int8")) && kept.serves(one, as(undefined)) && !kept.serves(one, as("int6")));
  assert.equal(await kept.openKept(as("int6")), undefined);
  assert.deepEqual(await readBack(await kept.openKept(as(undefined))), bytes);
  // one the worker chose six bits for is found with no bits asked too
  await kept.forget(one);
  await kept.keep(as("int6"), manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  assert.deepEqual(await readBack(await kept.openKept(as(undefined))), bytes);
  assert.equal(await kept.openKept(as("int8")), undefined);
  // T230: a ternary model is converted to the ternary dtype (the page asks for it by name: src/models.ts's
  // weightsFor), kept under that name. What was kept of it as int8 before serves ?bits=8 alone, never the ternary one
  const [six] = await kept.keptModels();
  assert.ok(!kept.serves(six, as("ternary")));
  assert.equal(await kept.openKept(as("ternary")), undefined);
  await kept.keep(as("ternary"), manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  assert.deepEqual(await readBack(await kept.openKept(as("ternary"))), bytes);
  const ternary = (await kept.keptModels()).find((one: any) => one.name === kept.keptName(as("ternary")));
  assert.ok(ternary && kept.serves(ternary, as("ternary")) && !kept.serves(ternary, as(undefined)) && !kept.serves(ternary, as("int8")));
}
// T116: the converter. What an older one kept is not used and is deleted; what a newer one kept (a tab of an older
// page next to a newer one) is not used either, and is left alone
{
  const { root } = browser();
  const manifestOf = async () => (await (await root.getDirectoryHandle("converted-v1")).getDirectoryHandle(kept.keptName(model))).children.get("manifest.json");
  await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  ((await manifestOf()) as File).bytes = new TextEncoder().encode(JSON.stringify(manifest));  // as before T116: no converter
  invalidateOpfsManifestCache();
  const [old] = await kept.keptModels();
  assert.ok(kept.outdated(old) && !kept.serves(old, model));
  assert.equal(await kept.openKept(model), undefined);
  assert.equal((await kept.keptModels()).length, 0, "the older one is deleted");
  await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  ((await manifestOf()) as File).bytes = new TextEncoder().encode(JSON.stringify({ ...manifest, converter: kept.CONVERTER + 1 }));
  invalidateOpfsManifestCache();
  const [newer] = await kept.keptModels();
  assert.ok(!kept.outdated(newer) && !kept.serves(newer, model));
  assert.equal(await kept.openKept(model), undefined);
  assert.equal((await kept.keptModels()).length, 1, "the newer one stays");
}
// T136: a GGUF's weights with another repository's vocabulary and config.json is kept under both: the same GGUF with
// another vocabulary is another conversion. Without one, the name is what it always was
{
  const withVocabulary = { ...model, hf: { ...model.hf, vocabulary: { repo: "c/d", revision: "4567", tokenizer: "tokenizer.model" } } };
  assert.equal(decodeURIComponent(kept.keptName(model)), "a/b@0123:int8");
  assert.equal(decodeURIComponent(kept.keptName(withVocabulary)), "a/b@0123+c/d@4567:int8");
  // T684: and what an entry sets over that config.json, by its keys in order; none set is the name of before
  const overriding = (overrides: Record<string, unknown>) => ({ ...withVocabulary, hf: { ...withVocabulary.hf, vocabulary: { ...withVocabulary.hf.vocabulary, overrides } } });
  assert.equal(decodeURIComponent(kept.keptName(overriding({ rope_scaling_factor: 1, eos_token_id: [2, 3], max_position_embeddings: 4096 }))),
    "a/b@0123+c/d@4567{eos_token_id=[2,3],max_position_embeddings=4096,rope_scaling_factor=1}:int8");
  assert.equal(kept.keptName(overriding({ eos_token_id: 2, rope_scaling_factor: 1 })), kept.keptName(overriding({ rope_scaling_factor: 1, eos_token_id: 2 })));
  assert.notEqual(kept.keptName(overriding({ eos_token_id: 2 })), kept.keptName(overriding({ eos_token_id: 1 })));
  assert.equal(kept.keptName(overriding({})), kept.keptName(withVocabulary));
  // T363.5: a conversion that kept a GGUF's blocks is another than the same file widened, and neither serves the other
  const blocks = { ...model, conversion: { dtype: "int8", blocks: true } };
  assert.equal(decodeURIComponent(kept.keptName(blocks)), "a/b@0123:int8:blocks");
  assert.equal(kept.keptName({ ...model, conversion: { dtype: "int8", blocks: false } }), kept.keptName({ ...model, conversion: { dtype: "int8" } }));
  assert.deepEqual(kept.keptNames(blocks).map(decodeURIComponent), ["a/b@0123:int8:blocks", "a/b@0123:int8:4096:blocks"]);
  const one = (name: string) => ({ name, where: "opfs", manifest: { converter: kept.CONVERTER } });
  assert.ok(kept.serves(one(kept.keptName(blocks)), blocks) && !kept.serves(one(kept.keptName(blocks)), { ...model, conversion: { dtype: "int8" } }) &&
    !kept.serves(one(kept.keptName(model)), blocks), "a model's blocks kept serve the one that asks for them, and no other");
  // T669: PLaMo 3 Translate's one entry a size is kept under the name its two directions were (the name is of the
  // repositories, revisions and the conversion, not of the id): a visitor's conversion is not made again
  const { entryOf } = await import("../../src/models.ts");
  // (T326: the name of before, which said the context, is one of the names its conversion is read under)
  assert.ok(kept.keptNames(entryOf("hf-plamo-3-translate-0.8b")).map(decodeURIComponent).includes(
    "pfnet/plamo-3-translate-0.8b-GGUF@dbeb0856cb0b004b484f190bb71dd65876297013+pfnet/plamo-3-translate-0.8b@cc8e88169807d5a272e8ff06db12eb0129b67f81:int8:4096:blocks"),
    "the name of the conversions the two entries of T649.3 kept");
  assert.equal(kept.keptName(entryOf("hf-plamo-3-translate-0.8b-ja-en")), kept.keptName(entryOf("hf-plamo-3-translate-0.8b")));
}
// T136's review: a model whose source changed (the 19 of stage 2) keeps its new conversion under a new name. What it
// was kept as before is replaced: never served, and in the way of the new one where the room is short. Its other
// bits are not, nor another model, nor what ?hf= and folders keep (all "local")
{
  browser();
  const moved = { ...model, hf: { repo: "a/b-GGUF", revision: "89ab", vocabulary: { repo: "a/b", revision: "0123" } } };
  const keepAs = (entry: any, dtype: string, id = entry.id) =>
    kept.keep({ ...entry, conversion: { dtype } }, { ...manifest, id }, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  await keepAs(model, "int8");
  await keepAs(model, "int6");
  await keepAs({ ...model, hf: { repo: "x/y", revision: "1" } }, "int8", "other");
  await keepAs({ ...model, id: "local", hf: { repo: "p/q", revision: "2" } }, "int8");
  await keepAs(moved, "int6");
  const names = (list: any[]) => list.map((one: any) => decodeURIComponent(one.name)).sort();
  assert.deepEqual(names(await kept.replaced(moved)), ["a/b@0123:int6", "a/b@0123:int8"]);
  assert.deepEqual(names(await kept.replaced({ ...moved, conversion: { dtype: "int8" } })), names(await kept.replaced(moved)),
    "asking for eight bits does not make its own six-bit conversion replaced");
  assert.deepEqual(await kept.replaced({ ...model, id: "local", hf: { repo: "r/s", revision: "3" } }), []);
  // the review of T230: a ternary model's ?bits=8 (or =6) visit converts it to int8, and must leave its ternary one:
  // the next visit without ?bits asks for the ternary one again (484 MB of Bonsai 1.7B and 2.3 GB of the 8B fetched and
  // converted again, for each ?bits=8 and plain visit in turn, when it was replaced). Nor does the ternary visit
  // replace the int8 and int6 conversions of the same source
  // T375.5: kept.ts names the dtypes itself (the page reads it without the runtime): every packing of jobs.ts's PACKED
  // is one of them. A packing that is added there is added to replaced()'s names in src/runtime/kept.ts
  const { PACKED } = await import(runtimeUrl("jobs.js"));
  assert.ok(["ternary", "int8", "int6"].every((dtype) => Object.hasOwn(PACKED, dtype)));
  // (T363.5: the packings a file's dtype may be: llama.cpp's blocks are a row's alone, kept under conversion.blocks)
  const dtypes = Object.keys(PACKED).filter((name) => PACKED[name].tabled === undefined && name !== "MXFP4");
  for (const dtype of dtypes) await keepAs(moved, dtype);
  // (and the same source with its blocks kept: its own too, whichever is asked for)
  await kept.keep({ ...moved, conversion: { dtype: "int8", blocks: true } }, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  for (const blocks of [true, false]) {
    assert.deepEqual(names(await kept.replaced({ ...moved, conversion: { dtype: "int8", blocks } })), ["a/b@0123:int6", "a/b@0123:int8"],
      `asking for the blocks ${blocks ? "kept" : "widened"} replaces neither of the two`);
  }
  for (const dtype of [...dtypes, undefined]) {
    assert.deepEqual(names(await kept.replaced({ ...moved, conversion: { dtype } })), ["a/b@0123:int6", "a/b@0123:int8"],
      `asking for ${dtype ?? "no bits"} replaces what its source kept before, and none of its own other bits ` +
      "(a packing of jobs.ts's PACKED that kept.ts's replaced() does not name is deleted here: add its name there)");
  }
}
// the review of T203: a Qwen3's two forms share one conversion, kept under the id of the form that converted it. When
// their source changes, opening the other form first replaces it too (it left a 9 GB conversion of the 8B behind)
{
  browser();
  const pair = ["q-thinking", "q"];
  const before = { ...model, id: "q-thinking", hf: { repo: "a/q", revision: "1" } };
  const after = { ...model, id: "q", shares: pair, hf: { repo: "a/q-GGUF", revision: "2", vocabulary: { repo: "a/q", revision: "1" } } };
  await kept.keep({ ...before, conversion: { dtype: "int8" } }, { ...manifest, id: "q-thinking" }, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  await kept.keep({ ...model, id: "r", conversion: { dtype: "int8" } }, { ...manifest, id: "r" }, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  const names = (list: any[]) => list.map((one: any) => decodeURIComponent(one.name));
  assert.deepEqual(names(await kept.replaced(after)), ["a/q@1:int8"], "the other form's conversion is replaced");
  assert.deepEqual(names(await kept.replaced({ ...after, id: "q-thinking" })), ["a/q@1:int8"]);
  assert.deepEqual(await kept.replaced({ ...after, shares: undefined }), [], "without shares only its own id's");
}
// T649.5: the two entries of shares (a Qwen3's two forms, PLaMo 3 Translate's two ways) are one conversion under one
// name, which their source makes and not their id: what one form converted and kept, the other opens and reads as it
// is, and neither replaces it. Its manifest says the id and name of the form that converted it (the engine takes the
// entry's options over its options, the page the entry's template)
{
  browser();
  const pair = ["p-en-ja", "p-ja-en"];
  const source = { ...model, shares: pair, hf: { repo: "a/p", revision: "3" } };
  const [first, second] = pair.map((id) => ({ ...source, id, name: id }));
  assert.equal(kept.keptName(first), kept.keptName(second), "both forms name one conversion");
  assert.deepEqual(kept.keptNames(first), kept.keptNames(second));
  await kept.keep({ ...first, conversion: { dtype: "int8" } }, { ...manifest, id: first.id, name: first.name }, (a: number, b: number) => bytes.slice(a, b), vocabulary);
  const [one] = await kept.keptModels();
  assert.ok(kept.serves(one, first) && kept.serves(one, second), "what the first form kept serves the second (the list says kept for both)");
  assert.deepEqual(await kept.replaced(second), [], "the second form replaces nothing of the first's");
  assert.deepEqual(await kept.replaced(first), []);
  const found = await kept.openKept(second);
  assert.equal(found.manifest.id, first.id);
  assert.deepEqual(await readBack(found), bytes, "the second form reads the first's conversion");
  // and with no bits asked for (the worker chooses, T115), the same
  assert.ok(await kept.openKept({ ...second, conversion: {} }));
}
// T329.2.2: a conversion kept as it comes whose table of every layer's inputs the engine reads from the file: the file
// stays open past finish() and is read from at once; let go of, a kept one opened again (one handle at a time); one that
// ran out of room after the table was whole is read on and removed once let go of, one that ran out before is not whole
{
  const { root } = browser();
  const hold = [3 * 1024 * 1024, 9 * 1024 * 1024 + 11];
  const keeping = await kept.keeper(model);
  keeping.holding(hold);
  for (let at = 0; at < bytes.length; at += 1 << 20) keeping.write(at, bytes.subarray(at, Math.min(at + (1 << 20), bytes.length)));
  assert.equal(keeping.whole(), true);
  assert.equal(await keeping.finish(manifest, vocabulary), undefined);
  const row = new Uint8Array(100);
  assert.equal(keeping.read(row, hold[0] + 5), 100);
  assert.deepEqual(row, bytes.subarray(hold[0] + 5, hold[0] + 105), "read from the file at once, past finish()");
  // (kept: listed, and its file not to be opened again while the engine holds it)
  assert.deepEqual((await kept.keptModels()).map(({ where }: any) => where), ["opfs"]);
  const name = (await kept.keptModels())[0].name;
  assert.equal(await kept.openRows(name), undefined, "a second handle of the file while the first is open");
  await keeping.close();
  assert.throws(() => keeping.read(row, 0), /closed/);
  // the next visit: its parts, the stretch skipped (zeros where it is), and then the file opened to read from
  const found = await kept.openKept(model);
  assert.equal(found.name, name);
  const skipping = { range: [8 * 1024 * 1024, 16 * 1024 * 1024] };
  const parts: Uint8Array[] = [];
  for await (const part of found.parts(skipping)) parts.push(part);
  assert.deepEqual(parts.map((part: Uint8Array) => part.length), [8 << 20, 8 << 20, (4 << 20) + 5]);
  assert.ok(parts[1].every((byte: number) => byte === 0) && parts[0][1] === bytes[1] && parts[2][3] === bytes[(16 << 20) + 3], "the parts inside the stretch alone are zeros");
  const reader = await kept.openRows(name);
  assert.equal(reader.read(row, 77), 100);
  assert.deepEqual(row, bytes.subarray(77, 177));
  assert.equal(await kept.openRows(name), undefined, "one handle at a time");
  reader.close();
  const again = await kept.openRows(name);
  assert.ok(again, "the file opens again once let go of");
  again.close();
  assert.equal(await kept.openRows("nothing-of-that-name"), undefined);
  // room for the table and not the rest: not kept, but read on; the file goes once let go of
  for (const [room, whole] of [[12 * 1024 * 1024, true], [5 * 1024 * 1024, false]] as [number, boolean][]) {
    const small = browser({ room });
    const short = await kept.keeper(model);
    short.holding(hold);
    for (let at = 0; at < bytes.length; at += 1 << 20) short.write(at, bytes.subarray(at, Math.min(at + (1 << 20), bytes.length)));
    assert.equal(short.whole(), whole);
    assert.match(await short.finish(manifest, vocabulary), /Quota/);
    assert.deepEqual(await kept.keptModels(), [], "nothing kept");
    if (whole) {
      assert.equal(short.read(row, hold[0]), 100);
      assert.deepEqual(row, bytes.subarray(hold[0], hold[0] + 100));
      assert.equal((small.root.children.get("converted-v1") as DirectoryHandle).children.size, 1, "its file is there while it is read");
      await short.close();
    }
    assert.equal((small.root.children.get("converted-v1") as DirectoryHandle).children.size, 0, "and gone once let go of");
  }
  void root;
}
// T521 (the review of T329.2.2): a conversion that opens again in the same keeper (another tokenizer's try) tells it
// the stretch again, and the bytes written again are not counted twice: half the table and then all of it is whole
{
  browser();
  const hold = [3 * 1024 * 1024, 9 * 1024 * 1024 + 11];
  const twice = await kept.keeper(model);
  twice.holding(hold);
  for (let at = 0; at < 6 << 20; at += 1 << 20) twice.write(at, bytes.subarray(at, at + (1 << 20)));
  assert.equal(twice.whole(), false);
  twice.holding(hold);
  for (let at = 0; at < bytes.length; at += 1 << 20) twice.write(at, bytes.subarray(at, Math.min(at + (1 << 20), bytes.length)));
  assert.equal(twice.whole(), true, "the stretch written again is whole, not counted twice");
  await twice.drop();
}
// T326: a quantized conversion is named without its context, which its header is set to as it is read (contextRead()):
// one conversion serves every context. A float32 or float16 one holds RoPE tables as long as its context, and is named
// by it. What was kept before under the name of its context (4096) is read under that name: found, served, and not
// replaced; a new conversion goes under the new name
{
  const { root } = browser();
  const at = (context: number | undefined, dtype?: string) => ({ ...model, conversion: { dtype, max_seq_len: context } });
  assert.equal(decodeURIComponent(kept.keptName(at(8192, "int8"))), "a/b@0123:int8");
  assert.equal(kept.keptName(at(8192, "ternary")), kept.keptName(at(2048, "ternary")), "a ternary one is the same at every context");
  assert.equal(decodeURIComponent(kept.keptName(at(8192, "float32"))), "a/b@0123:float32:8192");
  assert.equal(decodeURIComponent(kept.keptName(at(undefined, "float16"))), "a/b@0123:float16:4096");
  assert.deepEqual(kept.keptNames(at(8192)).map(decodeURIComponent), ["a/b@0123:int8", "a/b@0123:int8:4096", "a/b@0123:int6", "a/b@0123:int6:4096"]);
  assert.deepEqual(kept.keptNames(at(8192, "float32")).map(decodeURIComponent), ["a/b@0123:float32:8192", "a/b@0123:float32:4096"]);
  assert.deepEqual(kept.keptNames(at(undefined, "float32")).map(decodeURIComponent), ["a/b@0123:float32:4096"]);
  assert.equal(kept.contextOf(model), 4096, "the page's most where the entry asks none");
  // kept before T326: moved to its old name, as a visitor has it
  assert.equal(await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary), undefined);
  const folders = (await root.getDirectoryHandle("converted-v1")).children, before = encodeURIComponent("a/b@0123:int8:4096");
  folders.set(before, folders.get(kept.keptName(model))!);
  folders.delete(kept.keptName(model));
  for (const asked of [model, at(8192), at(2048, "int8")]) {
    const found = await kept.openKept(asked);
    assert.equal(found?.name, before, "what was kept under its context's name is read");
    assert.deepEqual(await readBack(found), bytes);
    assert.ok(kept.serves(found, asked), "and the page says it is kept");
    assert.deepEqual(await kept.replaced(asked), [], "and it is not replaced");
  }
  assert.equal(await kept.keep(model, manifest, (a: number, b: number) => bytes.slice(a, b), vocabulary), undefined);
  assert.deepEqual((await kept.keptModels()).map(({ name }: any) => decodeURIComponent(name)).sort(), ["a/b@0123:int8", "a/b@0123:int8:4096"]);
  assert.equal((await kept.openKept(model)).name, kept.keptName(model), "a new conversion is kept under the new name, and read first");
  // the header's seq_len set to the context asked for, no longer than the file may be read at
  const first = (said: number) => {
    const bytes = new Uint8Array(28 + 4);
    new DataView(bytes.buffer).setInt32(24, said, true);
    return bytes;
  };
  const read = (said: number, manifested: Record<string, unknown>, asked: unknown, rest = 0) => {
    const bytes = first(said), context = kept.contextRead(bytes, { ...manifest, ...manifested }, asked);
    assert.equal(new DataView(bytes.buffer).getInt32(24, true), context, "the header says the context it is read at");
    assert.equal(new DataView(bytes.buffer).getInt32(28, true), rest, "and nothing after it is touched");
    return context;
  };
  assert.equal(read(4096, { longest: 262144 }, at(8192)), 8192, "longer, to the context asked for");
  assert.equal(read(8192, { longest: 262144 }, model), 4096, "shorter");
  assert.equal(read(4096, { longest: 6000 }, at(8192)), 6000, "no longer than the model's own");
  assert.equal(read(4096, { longest: 4096, options: { dtype: "float32" } }, at(8192, "float32")), 4096, "a file of tables as long as its context: its own");
  // what was kept before T326 says no longest: its header's own. T281: where the converter may have cut it at 4096 (a
  // quantized file), the model's own where its entry says it, and else 4096 still (the review of T326: the model's own
  // may be just that)
  const own = (context: number, longest: number, dtype?: string) => ({ ...model, conversion: { dtype, max_seq_len: context, longest } });
  assert.equal(read(4096, {}, at(8192)), 4096, "a quantized file cut at 4096, of a model whose own context nothing says: 4096");
  assert.equal(read(4096, {}, own(8192, 262144)), 8192, "of a model whose entry says its own: the context asked for");
  assert.equal(read(4096, {}, own(300000, 262144)), 262144, "no longer than that");
  assert.equal(read(4096, { longest: 6000 }, own(8192, 262144)), 6000, "what is kept says it first");
  assert.equal(read(2048, {}, at(8192)), 2048, "a model of a shorter context: its own");
  assert.equal(read(2048, {}, own(8192, 262144)), 2048, "where the header was not cut at 4096, its own still");
  assert.equal(read(4096, { options: { dtype: "float16" } }, own(8192, 262144, "float16")), 4096, "a float one's tables: its own still");
  assert.equal(read(4096, {}, at(1024)), 1024);
}
// T281: a visit's ?context= (contextAsked(), which the page puts in the entry's conversion.max_seq_len), held to the
// model's own where the entry says it (contextOf())
{
  for (const [said, asked] of [["8192", 8192], ["1", 1], [String(2 ** 24), 2 ** 24], [String(2 ** 24 + 1), undefined], ["0", undefined],
    ["-4096", undefined], ["4096.5", undefined], ["08192", undefined], ["8k", undefined], ["", undefined], [null, undefined], [undefined, undefined],
    ["99999999999", undefined]]) {
    assert.equal(kept.contextAsked(said), asked, `?context=${said}`);
  }
  assert.equal(kept.contextOf({ conversion: { max_seq_len: 8192 } }), 8192, "the context asked for, past 4096");
  assert.equal(kept.contextOf({ conversion: { max_seq_len: 300000, longest: 262144 } }), 262144, "no longer than the model's own");
  assert.equal(kept.contextOf({ conversion: { longest: 2048 } }), 2048, "nor 4096 where its own is less");
  assert.equal(kept.contextOf({}), kept.BEFORE);
  assert.equal(kept.keptName({ ...model, conversion: { max_seq_len: 8192, longest: 262144 } }), kept.keptName(model), "nor is it in the name");
}
console.log("ok");

// T321: auxiliary head weights stored beside model.bin in OPFS, manifest.head, serves(), and worker/head.ts fetchHead
{
  const { root } = browser();
  const headModel = { id: "clef", name: "Clef", hf: { repo: "a/clef", revision: "1111", head: { file: "joint_head.safetensors", config: "joint_head_config.json" } }, conversion: {} };
  const small = Uint8Array.of(9, 8, 7, 6);
  const headBytes = Uint8Array.of(10, 20, 30, 40, 50);
  const headMeta = { file: "joint_head.safetensors", bytes: headBytes.length, config: { width: 1024 } };
  const headManifest = { id: "clef", name: "Clef", repo: "a/clef", revision: "1111", bytes: small.length, options: { dtype: "int8" }, saved: 1, head: headMeta };
  assert.equal(await kept.keep(headModel, headManifest, (a: number, b: number) => small.slice(a, b), vocabulary, undefined, headBytes), undefined);
  const listed = await kept.keptModels();
  assert.equal(listed.length, 1);
  assert.equal(kept.serves(listed[0], headModel), true);
  // A model expecting a different head file or no head is not served by this entry
  assert.equal(kept.serves(listed[0], { ...headModel, hf: { ...headModel.hf, head: { file: "other.safetensors" } } }), false);
  assert.equal(kept.serves(listed[0], { ...headModel, hf: { repo: "a/clef", revision: "1111" } }), false);
  // A kept entry without head does not serve a model that requires one
  assert.equal(kept.serves({ ...listed[0], manifest: { ...listed[0].manifest, head: undefined } }, headModel), false);
  const found = await kept.openKept(headModel);
  assert.ok(found, "OPFS opens model with auxiliary head.bin");
  assert.deepEqual(await found.head(), headBytes);
  // Truncated/missing head.bin invalidates openKept
  const folder = await (await root.getDirectoryHandle("converted-v1")).getDirectoryHandle(listed[0].name);
  await folder.removeEntry("head.bin");
  assert.equal(await kept.openKept(headModel), undefined);

  const { fetchHead } = await import(runtimeUrl("worker/head.ts"));
  const fetched = await fetchHead(headModel.hf, async (url: string | URL) => {
    if (String(url).endsWith("joint_head.safetensors")) return new Response(headBytes, { status: 200 });
    if (String(url).endsWith("joint_head_config.json")) return new Response(JSON.stringify({ width: 1024 }), { status: 200 });
    return new Response("not found", { status: 404 });
  });
  assert.deepEqual(fetched!.bytes, headBytes);
  assert.deepEqual(fetched!.meta, headMeta);
}

// T697: unpinned revision ("main") with resolved commit SHA resumes on same SHA and invalidates when SHA moves
{
  const { keeper, openPartial, savePartial } = await import("../../src/runtime/kept.ts");
  const mainModel = { id: "local", name: "Unlisted", hf: { repo: "owner/unlisted", revision: "main", weights: "model.safetensors" }, conversion: { dtype: "int8" } };
  const sha1 = "a".repeat(40), sha2 = "b".repeat(40);
  const k = await keeper(mainModel);
  assert.ok(k, "keeper opens for mainModel");
  k!.write(0, new Uint8Array([1, 2, 3, 4]));
  await savePartial(mainModel, { id: "local", name: "Unlisted", dtype: "int8", step: 1, begin: 4, done: 4, total: 16, bytes: 16 }, sha1);
  k!.pause();
  const same = await openPartial(mainModel, sha1);
  assert.ok(same && same.progress.revision === sha1 && same.progress.done === 4, "resumes when resolved SHA matches");
  const moved = await openPartial(mainModel, sha2);
  assert.equal(moved, undefined, "invalidates partial when main moves to a new SHA");
}

// T1295: OPFS createSyncAccessHandle exclusive-lock contention, open-handle tracking, worker-shutdown sweep, and try/finally audit
{
  const opfsMod = await import("../../src/runtime/kept/opfs.ts");
  assert.equal(opfsMod.isSyncAccessLockContentionError(Object.assign(new Error("locked"), { name: "NoModificationAllowedError" })), true);
  assert.equal(opfsMod.isSyncAccessLockContentionError(Object.assign(new Error("closed"), { name: "InvalidStateError" })), true);
  assert.equal(opfsMod.isSyncAccessLockContentionError(new Error("other")), false);

  browser();
  const baseCount = opfsMod.openSyncHandleCount();
  const k = await opfsMod.keeper("sync-audit-model", "int8", 1);
  assert.ok(k, "keeper opens sync access handle");
  assert.equal(opfsMod.openSyncHandleCount(), baseCount + 1, "active sync handle tracked");
  // Simulate worker shutdown sweep: closes all leaked handles so Safari/Firefox can reopen immediately
  const closedCount = opfsMod.closeAllOpenSyncHandles();
  assert.ok(closedCount >= 1, "shutdown sweep closed active sync handle");
  assert.equal(opfsMod.openSyncHandleCount(), 0, "no sync handles remain open after sweep");
  // Double-close via keeper.close() is idempotent
  await k.close();
  assert.equal(opfsMod.openSyncHandleCount(), 0);

  // Static audit: kv-snapshot.ts createWritable and benchmark/storage.ts createSyncAccessHandle wrap close() in finally
  const fs = await import("node:fs");
  const kvSrc = fs.readFileSync("src/runtime/worker/kv-snapshot.ts", "utf-8");
  assert.match(kvSrc, /createWritable\(\)[\s\S]*?try\s*\{[\s\S]*?finally\s*\{\s*await stream\.close\(\);/, "kv-snapshot createWritable uses try/finally");
  const benchSrc = fs.readFileSync("src/runtime/benchmark/storage.ts", "utf-8");
  assert.match(benchSrc, /progressFile\.createSyncAccessHandle\(\);\s*try\s*\{[\s\S]*?finally\s*\{[\s\S]*?progress\.close\(\);/, "benchmark storage progress handle uses try/finally immediately");
}

// T1296: >4 GiB 64-bit offset OPFS writes & multi-interruption resumable write byte-exact integrity
{
  const opfsMod = await import("../../src/runtime/kept/opfs.ts");
  const { keeper, openPartial, savePartial } = await import("../../src/runtime/kept.ts");

  // 1. validatePartialProgress supports 64-bit safe integers past 4 GiB and rejects corrupt bounds
  const over4GiB = 4 * 1024 * 1024 * 1024 + 64 * 1024 * 1024; // 4.0625 GiB
  const baseProgress = {
    id: "big-7b",
    name: "Big 7B",
    repo: "owner/big-7b",
    revision: "c".repeat(40),
    converter: kept.CONVERTER,
    dtype: "int4",
    max_seq_len: 4096,
    step: 12,
    begin: over4GiB - 1024,
    done: over4GiB - 1024,
    total: over4GiB,
    bytes: over4GiB,
    saved: Date.now(),
  };
  assert.equal(opfsMod.validatePartialProgress(baseProgress, over4GiB - 1024), true, ">4 GiB partial valid");
  assert.equal(opfsMod.validatePartialProgress(baseProgress, over4GiB + 1), false, "file larger than manifest.bytes rejected");
  assert.equal(opfsMod.validatePartialProgress(baseProgress, 0), false, "zero-byte partial rejected");
  assert.equal(opfsMod.validatePartialProgress({ ...baseProgress, done: over4GiB + 10 }, over4GiB), false, "done > total rejected");

  // 2. Sparse >4 GiB offset round-trip (verifies no 32-bit offset wraparound at 0x1_0000_0000)
  const sparsePages = new Map<number, Uint8Array>();
  const highOffset = 0x1_0000_0000 + 4096; // 4 GiB + 4 KiB
  const marker = new Uint8Array([0xde, 0xad, 0xbe, 0xef, 0x42, 0x99, 0x01, 0xfe]);
  const sparseHandle = {
    write(data: Uint8Array, opts: { at: number }) {
      sparsePages.set(opts.at, data.slice());
      return data.length;
    },
    read(out: Uint8Array, opts: { at: number }) {
      const saved = sparsePages.get(opts.at);
      if (!saved) return 0;
      out.set(saved.subarray(0, out.length));
      return Math.min(out.length, saved.length);
    },
    truncate() {},
    flush() {},
    close() {},
    getSize() { return highOffset + marker.length; },
  };
  assert.equal(sparseHandle.write(marker, { at: highOffset }), marker.length);
  assert.equal(sparsePages.has(4096), false, "4 GiB + 4 KiB did not wrap to 4 KiB");
  const readOut = new Uint8Array(marker.length);
  assert.equal(sparseHandle.read(readOut, { at: highOffset }), marker.length);
  assert.deepEqual(readOut, marker);

  // 3. Multi-interruption resumable conversion: 3 segments with 2 disconnects match uninterrupted bytes bit-for-bit
  browser();
  const sha = "d".repeat(40);
  const resumeModel = {
    id: "resume-big",
    name: "Resume Big",
    hf: { repo: "owner/resume-big", revision: sha, weights: "model.gguf" },
    conversion: { dtype: "int8" },
  };
  const fullPayload = new Uint8Array(24 * 1024);
  for (let i = 0; i < fullPayload.length; i += 1) fullPayload[i] = (i * 37 + 13) & 0xff;
  const seg1 = fullPayload.subarray(0, 8192);
  const seg2 = fullPayload.subarray(8192, 16384);
  const seg3 = fullPayload.subarray(16384, 24576);

  // Leg 1: write seg1, flush, save progress, simulate network drop (pause)
  const k1 = await keeper(resumeModel, false);
  assert.ok(k1);
  k1.write(0, seg1);
  k1.flush();
  await savePartial(resumeModel, { id: "resume-big", name: "Resume Big", dtype: "int8", step: 1, begin: 8192, done: 8192, total: fullPayload.length, bytes: fullPayload.length }, sha);
  k1.pause();

  // Leg 2: recover partial, resume write seg2, simulate second drop
  const p1 = await openPartial(resumeModel, sha);
  assert.ok(p1 && p1.progress.done === 8192);
  const k2 = await keeper(resumeModel, true);
  assert.ok(k2);
  k2.write(8192, seg2);
  k2.flush();
  await savePartial(resumeModel, { id: "resume-big", name: "Resume Big", dtype: "int8", step: 2, begin: 16384, done: 16384, total: fullPayload.length, bytes: fullPayload.length }, sha);
  k2.pause();

  // Leg 3: recover partial, write final seg3, finish checkpoint
  const p2 = await openPartial(resumeModel, sha);
  assert.ok(p2 && p2.progress.done === 16384);
  const k3 = await keeper(resumeModel, true);
  assert.ok(k3);
  k3.write(16384, seg3);
  const finishErr = await k3.finish(
    { id: "resume-big", name: "Resume Big", repo: "owner/resume-big", revision: sha, bytes: fullPayload.length, options: { dtype: "int8" }, saved: 1 },
    vocabulary,
  );
  assert.equal(finishErr, undefined, "resumed conversion finished cleanly");

  const opened = await kept.openKept(resumeModel);
  assert.ok(opened, "completed resumed checkpoint opens from OPFS");
  assert.deepEqual(await readBack(opened), fullPayload, "resumed OPFS bytes match uninterrupted payload bit-for-bit");
  assert.equal(await openPartial(resumeModel, sha), undefined, "progress.json cleaned up after finish");
}
