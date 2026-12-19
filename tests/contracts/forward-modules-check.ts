// tests/contracts/forward-modules-check.ts (T349): what the type check does not hold of what src/runtime/forward.ts and its
// modules (src/runtime/forward/*.ts) hand one another. Node only, under a second:
//
//   node tests/contracts/forward-modules-check.ts
//
// T368.8: forward is TypeScript, and tsc (tests/types.ts) says what this check said before of a wrong name: a name
// used and declared nowhere, and a name misspelt where createForward() hands a part its things or where the part
// takes them. And that a model on the GPU
// alone is handed no spawn (the syntax of one line here) is tests/gpu/gpu-alone-check.ts's, which makes such an engine
// (T450); that threads.count and onGpu.chosen cannot be assigned, the two parts' own checks'.
// What is left here is what tsc, the build and Node all let pass, each with why:
//   - a ring of imports, and a file of forward/ that the window does not reach (tests/checks/imports.ts's windowed(): the
//     build links a ring without a word, and Node only where a module uses the other's name as it loads);
//   - a part that takes a thing createForward() never hands it, at the top or out of shape, weights, taken, …:
//     optional in the part's type, it is undefined without a word (the names handed are the names taken);
//   - a key createForward() makes of shape, weights, taken, cpuSide, … that no part takes out: a fact carried for
//     nothing, and a correct object to tsc;
//   - a name taken out of a part's object, or said of one (threads.<name>, onGpu.<name>, …), that is not in it, and
//     a member set that has no setter: tsc says the plain mistake, and not one made through a cast, which this reads
//     with the types blanked;
//   - what is read of the two parts' state: threads has three getters and onGpu seven, and one more is state shown
//     that was the part's own (T378.1, T378.2);
//   - that the window links in Node with no export undefined.
// The parser is @babel/parser, which Astro's packages bring.
import assert from "node:assert/strict";
import fs from "node:fs";
import { windowed } from "../checks/imports.ts";
import { treeOf } from "../tree.ts";

type AstNode = Record<string, any> & { type: string };

// (where the runtime is: tests/tree.ts. tests/checks/imports.ts's windowed() reads the window and every file it reaches,
// says a ring, and holds every file of the folder to be reached)
const tree = treeOf();
const linked = windowed("forward.ts", { read: (name: string) => fs.readFileSync(tree.runtime(name), "utf8"), list: (folder: string) => fs.readdirSync(tree.runtime(folder)) as string[], more: ["jobs.ts", "jobs-work.ts", "jobs-packed.ts", "built/facts/architectures.ts", "built/facts/blocks.ts"] } as Parameters<typeof windowed>[1]);  // (T628.1: Python's facts, scripts/python_facts.py)
const modules = linked.there;
const programs = new Map<string, AstNode>([...linked.files].map(([name, { program }]) => [name, program as AstNode]));

const keysOf = (pattern: AstNode, what: string): string[] => pattern.properties.map((property: AstNode) => {
  assert.ok(property.type === "ObjectProperty" && !property.computed && property.key.type === "Identifier", `${what}: a plain name`);
  return property.key.name;
});

// ---- the parts: what the engine hands each is what it takes
const functionOf = (file: string, name: string): AstNode => programs.get(file)!.body.map((node: AstNode) => node.declaration ?? node).find((node: AstNode) => node.type === "FunctionDeclaration" && node.id.name === name)!;
const walk = (node: unknown, visit: (node: AstNode) => void) => {
  if (!node || typeof (node as AstNode).type !== "string") return;
  const cur = node as AstNode;
  visit(cur);
  for (const [key, value] of Object.entries(cur)) {
    if (key === "loc" || key.endsWith("Comments") || !value || typeof value !== "object") continue;
    (Array.isArray(value) ? value : [value]).forEach((child) => walk(child, visit));
  }
};
const membersOf = (object: AstNode) => {
  const members = new Map<string, Set<string>>();
  for (const property of object.properties) {
    if (property.type === "SpreadElement" && property.argument?.type === "ConditionalExpression") {
      for (const branch of [property.argument.consequent, property.argument.alternate]) {
        if (branch?.type === "ObjectExpression") {
          for (const [k, v] of membersOf(branch)) members.set(k, v);
        }
      }
      continue;
    }
    assert.ok(!property.computed && property.key.type === "Identifier", "a part's object: plain names");
    const kinds = members.get(property.key.name) ?? new Set();
    kinds.add(property.type === "ObjectMethod" && property.kind !== "method" ? property.kind : "value");
    members.set(property.key.name, kinds);
  }
  return members;
};
const PARTS: Record<string, string> = { controlArea: "forward/control.ts", softwareThreads: "forward/threads.ts", gpuFit: "forward/gpufit.ts", gpuSide: "forward/gpuside.ts" };
const objects = new Map<string, Map<string, Set<string>>>();  // the name a part's object has in the engine -> its members
const create = functionOf("forward/engine.ts", "createForward");
let handed = 0;
const calls: [string, AstNode, AstNode][] = [], literals = new Map<string, AstNode>();  // T378.2: each part's call, and the objects createForward() makes by name
walk(create, (node: AstNode) => {
  if (node.type === "VariableDeclarator" && node.id.type === "Identifier" && node.init?.type === "ObjectExpression") literals.set(node.id.name, node.init);
});
// T1321: shape and weights descriptors were extracted into buildGpuModelDescriptor() in forward/engine-descriptor.ts
const buildDesc = functionOf("forward/engine-descriptor.ts", "buildGpuModelDescriptor");
if (buildDesc) {
  walk(buildDesc, (node: AstNode) => {
    if (node.type === "VariableDeclarator" && node.id.type === "Identifier" && node.init?.type === "ObjectExpression") literals.set(node.id.name, node.init);
  });
}
walk(create, (node: AstNode) => {
  if (node.type !== "VariableDeclarator" || !node.init) return;
  const call = node.init.type === "CallExpression" && node.init.callee.type === "Identifier" && PARTS[node.init.callee.name] ? node.init : null;
  if (call) {
    const part = call.callee.name, made = functionOf(PARTS[part], part);
    assert.ok(made && made.params.length === 1 && made.params[0].type === "ObjectPattern", `${part} takes one object apart`);
    assert.ok(call.arguments.length === 1 && call.arguments[0].type === "ObjectExpression", `createForward() hands ${part} one object`);
    assert.deepEqual(keysOf(call.arguments[0], part).sort(), keysOf(made.params[0], part).sort(), `what createForward() hands ${part} is what it takes`);
    handed += call.arguments[0].properties.length;
    calls.push([part, made, call]);
    const returned = made.body.body.at(-1);
    assert.ok(returned.type === "ReturnStatement" && returned.argument.type === "ObjectExpression", `${part} returns one object`);
    const members = membersOf(returned.argument);
    if (node.id.type === "Identifier") objects.set(node.id.name, members);
    else keysOf(node.id, part).forEach((name: string) => assert.ok(members.has(name), `createForward() takes ${name} out of ${part}'s object, which has none`));
  } else if (node.id.type === "Identifier" && node.init.type === "ObjectExpression" && node.id.name === "cpuSide") {
    objects.set("cpuSide", membersOf(node.init));
  } else if (node.id.type === "ObjectPattern" && node.init.type === "Identifier" && objects.has(node.init.name)) {
    keysOf(node.id, node.init.name).forEach((name: string) => assert.ok(objects.get(node.init.name)!.has(name), `createForward() takes ${name} out of ${node.init.name}, which has none`));
  }
});
assert.deepEqual([...objects.keys()].sort(), ["control", "cpuSide", "fit", "onGpu", "threads"], "the parts' objects in createForward()");
// T378.2: a part is handed a few things, each an object it takes apart at its top (const { a, b } = shape): every name
// taken out of one is a key createForward() made (a misspelt one is tsc's to say; one that is optional in the type and
// never made is undefined without a word), and every key made is taken by some part (one that no part takes is a fact
// carried for nothing). NOT_HANDED: what a part takes with a default and only a test hands it (none since T455, which
// has createForward() hand gpuSide() its clock)
const NOT_HANDED: Record<string, Record<string, string[]>> = {};
const made = new Map<string, string[]>(), taken = new Map<string, Set<string>>();  // an object of createForward() -> its keys; -> the keys the parts take
let grouped = 0;
for (const [part, declared, call] of calls) {
  const groups = new Map<string, AstNode>(call.arguments[0].properties.map((property: AstNode) => [property.key.name, property.value]));
  for (const statement of declared.body.body) {
    if (statement.type !== "VariableDeclaration") continue;
    for (const { id, init } of statement.declarations) {
      if (id.type !== "ObjectPattern" || init?.type !== "Identifier" || !groups.has(init.name)) continue;
      const value = groups.get(init.name)!, literal = value.type === "Identifier" ? literals.get(value.name) : value.type === "ObjectExpression" ? value : null;
      if (value.type === "Identifier" && objects.has(value.name) && !literal) {
        // (another part's object: softwareThreads()'s, handed to gpuSide())
        keysOf(id, part).forEach((name: string) => assert.ok(objects.get(value.name)!.has(name), `${part} takes ${name} out of ${init.name}, which ${value.name} has not`));
        continue;
      }
      assert.ok(literal, `${part} takes ${init.name} apart, which createForward() makes as an object of its own`);
      const where = value.type === "Identifier" ? value.name : `${part}.${init.name}`, keys = [...membersOf(literal!).keys()];
      made.set(where, keys);
      taken.set(where, taken.get(where) ?? new Set());
      for (const name of keysOf(id, part)) {
        if (NOT_HANDED[part]?.[init.name]?.includes(name)) {
          assert.ok(!keys.includes(name), `${part}'s ${init.name}.${name} is handed by createForward() now: take it off NOT_HANDED`);
          continue;
        }
        assert.ok(keys.includes(name), `${part} takes ${name} out of ${init.name}, which createForward() made without it: undefined`);
        taken.get(where)!.add(name);
        grouped += 1;
      }
    }
  }
  // T459: and the keys a part reads of such an object without taking it apart (threads.ts's kernels.plain): each one
  // createForward() made, and each taken. (A name of the part's own that hides the object would be read as it: no
  // part has one.) Not of another part's object, which tsc holds to that part's type
  for (const [name, value] of groups) {
    const literal = value.type === "Identifier" ? literals.get(value.name) : value.type === "ObjectExpression" ? value : null;
    if (!literal) continue;
    const where = value.type === "Identifier" ? value.name : `${part}.${name}`, keys = [...membersOf(literal!).keys()];
    walk(declared.body, (node: AstNode) => {
      // (kernels?.blocks too, which babel makes an OptionalMemberExpression)
      if (!/^(Optional)?MemberExpression$/.test(node.type) || node.computed || node.object.type !== "Identifier" || node.object.name !== name) return;
      const key = node.property.name;
      assert.ok(keys.includes(key), `${part} reads ${name}.${key}, which createForward() made without it: undefined`);
      made.set(where, keys);
      const read = taken.get(where) ?? new Set();
      if (!read.has(key)) grouped += 1;  // (a name once, however often it is read)
      taken.set(where, read.add(key));
    });
  }
}
// (cpuSide's two getters are read as cpuSide.<name> each time, not taken out once: the places below hold those)
// (T261.4.2: and places(), where each attending layer's keys and values are, called as cpuSide.places())
// T1321/T1322: buildGpuTokensPlan in forward/gpusidehelpers.ts reads shape.* and destructures weights
const helperFn = functionOf("forward/gpusidehelpers.ts", "buildGpuTokensPlan");
if (helperFn) {
  walk(helperFn, (node: AstNode) => {
    if (node.type === "MemberExpression" && node.object?.type === "Identifier" && node.property?.type === "Identifier") {
      const bucket = taken.get(node.object.name);
      if (bucket) bucket.add(node.property.name);
    } else if (node.type === "VariableDeclarator" && node.id?.type === "ObjectPattern" && node.init?.type === "Identifier") {
      const bucket = taken.get(node.init.name);
      if (bucket) keysOf(node.id, "buildGpuTokensPlan").forEach((k: string) => bucket.add(k));
    }
  });
}
const READ_THROUGH: Record<string, string[]> = { cpuSide: ["H", "capacity", "places"] };
for (const [where, keys] of made) {
  const unread = keys.filter((name: string) => !taken.get(where)!.has(name) && !READ_THROUGH[where]?.includes(name));
  assert.deepEqual(unread, [], `createForward() makes ${where} with ${unread}, which no part takes out of it`);
}
assert.deepEqual([...made.keys()].sort(), ["cpuSide", "gpuFit.device", "gpuSide.options", "shape", "softwareThreads.kernels", "taken", "weights"], "the things createForward() hands its parts");
// T378.1, T378.2: the state of the software threads and of the GPU's side has one owner each: what happens is told the
// part by functions named for that, and what is read of it is these getters and no other (that none can be assigned is
// tests/runtime/threads-part-check.ts's and tests/gpu/gpu-part-check.ts's to see, and that each is a member where it is read, tsc's)
const getters = (part: string) => [...objects.get(part)!].filter(([, kinds]) => kinds.has("get")).map(([name]) => name).sort();
assert.deepEqual(getters("threads"), ["count", "lost", "searching", "short"], "what is read of the software threads' state");
assert.deepEqual(getters("onGpu"), ["chosen", "promptTokens", "ready", "sampled", "status", "stepsWhyNot", "whyNot"], "what is read of the GPU's side's state");
// every threads.<name>, onGpu.<name>, fit.<name> and cpuSide.<name> is a member of that object, with a setter where it
// is set. tsc says one that is misspelt, and one set that has no setter (T368.8); these lines are kept for what it
// lets pass: a name said through a cast (the types are blanked here: `(threads as T).cuont` is threads.cuont)
let through = 0;
for (const [name, program] of programs) {
  walk(program, (node: AstNode) => {
    const target = node.type === "AssignmentExpression" ? node.left : node.type === "UpdateExpression" ? node.argument : null;
    for (const [member, set] of [[target, true], [node, false]]) {
      if (member?.type !== "MemberExpression" && member?.type !== "OptionalMemberExpression") continue;
      if (member.object.type !== "Identifier" || !objects.has(member.object.name) || member.computed) continue;
      const kinds = objects.get(member.object.name)!.get(member.property.name);
      assert.ok(kinds, `${name} says ${member.object.name}.${member.property.name}, which is no member of that object: undefined`);
      if (set) assert.ok(kinds!.has("set"), `${name} sets ${member.object.name}.${member.property.name}, which has no setter: nothing is set`);
      else through += 1;
    }
  });
}
console.log(`forward-modules-check: createForward() hands its parts the ${handed} things they take (${grouped} names taken out of ${made.size} of them), ` +
  `and the ${through} places that go through threads, onGpu, fit and cpuSide name members of them; what is read of threads and of onGpu is their getters`);

// ---- T375.3: what the engine hands a kind of layer and the FFN (core), and the arrays of a token's frame
// The kinds (attention.ts, linear.ts, convolution.ts: their make()) and the FFNs (ffn.ts) take core apart where they
// are declared. tsc says a name core has not. What it lets pass: a key of core that none of them takes (a thing
// carried for nothing), and a name taken out of `at` that nobody put in a frame (at is a record of numbers by any
// name: a name that is in no frame is undefined, and every address made of it NaN, without a word). The names of a
// frame are the first strings of the pairs in memory.ts's frameArrays() and in the kinds' frame().
// (the kinds' files are the ones the table's file takes a name of: a new kind's file is read here with no line of this check)
const kindFiles = fs.readFileSync(tree.runtime("forward/kinds.ts"), "utf8").split("\n").map((line: string) => /^import \{[^}]*\} from "\.\/(\w+\.ts)";/.exec(line)?.[1]).filter((file: string | undefined): file is string => Boolean(file)).map((file: string) => `forward/${file}`);
assert.ok(kindFiles.length >= 3, "forward/kinds.ts takes each kind out of a file of its own");
const PARTS_OF_CORE = [...kindFiles, "forward/ffn.ts"];
const coreMade = [...membersOf(literals.get("core")!).keys()], coreTaken = new Set<string>();
assert.ok(coreMade.length, "createForward() makes core as an object");
let parts = 0;
for (const file of PARTS_OF_CORE) {
  walk(programs.get(file), (node: AstNode) => {
    if (!["ObjectMethod", "FunctionDeclaration"].includes(node.type) || node.params[0]?.type !== "ObjectPattern") return;
    const keys = keysOf(node.params[0], file);
    if (!keys.includes("at")) return;  // (frame() takes the plan apart, not core)
    parts += 1;
    for (const name of keys) {
      assert.ok(coreMade.includes(name), `${file} takes ${name} out of core, which createForward() made without it: undefined`);
      coreTaken.add(name);
    }
  });
}
assert.equal(parts, kindFiles.length + 3, "every kind's make() and the three FFNs take core apart");
// (cache: the layers that keep keys and values alone take it; a kind that reads `core.<name>` otherwise is not counted)
assert.deepEqual(coreMade.filter((name) => !coreTaken.has(name)), [], "createForward() makes core with what no kind and no FFN takes out of it");
const framedNames = new Set<string>();
for (const file of ["forward/memory.ts", ...PARTS_OF_CORE]) {
  walk(programs.get(file), (node: AstNode) => {
    if (node.type === "ArrayExpression" && node.elements.length === 2 && node.elements[0]?.type === "StringLiteral") framedNames.add(node.elements[0].value);
  });
}
let framedTaken = 0;
for (const file of ["forward/engine.ts", ...PARTS_OF_CORE]) {
  walk(programs.get(file), (node: AstNode) => {
    const names = node.type === "VariableDeclarator" && node.id.type === "ObjectPattern" && node.init?.type === "Identifier" && node.init.name === "at" ? keysOf(node.id, file)
      : node.type === "MemberExpression" && node.object.type === "Identifier" && node.object.name === "at" && !node.computed ? [node.property.name] : [];
    for (const name of names) {
      assert.ok(framedNames.has(name), `${file} takes ${name} out of a token's frame, where nothing puts an array of that name: undefined`);
      framedTaken += 1;
    }
  });
}
console.log(`forward-modules-check: the kinds of layers and the FFNs take the ${coreMade.length} things of core, and the ${framedTaken} arrays they and the engine take of a token's frame are ` +
  `among the ${framedNames.size} that are put in one`);

// ---- the window links, and exports nothing undefined
const window = await import(tree.runtimeUrl("forward.js"));
for (const [name, value] of Object.entries(window)) assert.notEqual(value, undefined, `forward.js exports ${name} as undefined`);
console.log(`forward-modules-check: forward.js links its ${modules.length} modules and exports ${Object.keys(window).length} names`);

// ---- T1712: createForward() fail-fast boundary guards (layer count, unknown kind, missing blocks kernels, negative bounds)
{
  const { createForward } = window as { createForward: (arg: Record<string, unknown>) => unknown };
  const mem = new WebAssembly.Memory({ initial: 1 });
  const basePlan = {
    dim: 32, hidden_dim: 64, n_layers: 2, n_heads: 2, n_kv_heads: 2, head_size: 16, vocab_size: 16, seq_len: 32,
    widths: { q: 32, kv: 32, rotated: [] },
    layer_norm: false, parallel_residual: false, gated_ffn: true, int8: false, relaxed: false, half_kv: false,
    kv_start: 16, softcap: 0,
    layers: [{ kind: "attention", place: 0, rope: true }, { kind: "attention", place: 1, rope: true }],
    tensors: {},
  };
  assert.throws(
    () => createForward({ memory: mem, base: 0, size: 0, kernels: { plain: null }, plan: { ...basePlan, layers: [basePlan.layers[0]] } }),
    /facts of 1 layers, and the model has 2/,
    "createForward must reject mismatched layer facts length",
  );
  assert.throws(
    () => createForward({ memory: mem, base: 0, size: 0, kernels: { plain: null }, plan: { ...basePlan, layers: [{ kind: "nonexistent_kind", place: 0, rope: false }, basePlan.layers[1]] } }),
    /no layer of the kind "nonexistent_kind"/,
    "createForward must reject unknown layer kind",
  );
  assert.throws(
    () => createForward({
      memory: mem, base: 0, size: 0, kernels: { plain: null },
      plan: { ...basePlan, tensors: { wq: { kind: "Q4_K", offset: 0, scales: 0, shape: [32, 32], group: 256 } } },
    }),
    /without the kernels of llama\.cpp's blocks/,
    "createForward must reject block-quantized tensors when blocks kernels are absent",
  );
  // Invalid base/size must fail cleanly with RangeError (before touching views/alloc)
  const dummyModule = new WebAssembly.Module(new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]));
  assert.throws(
    () => createForward({ memory: mem, base: -1, size: 0, kernels: { plain: dummyModule }, plan: basePlan }),
    /Invalid checkpoint bounds/,
    "createForward must reject negative checkpoint base",
  );
  assert.throws(
    () => createForward({ memory: mem, base: 0, size: Number.NaN, kernels: { plain: dummyModule }, plan: basePlan }),
    /Invalid checkpoint bounds/,
    "createForward must reject NaN checkpoint size",
  );
}

// ---- T1767: forward.ts compileKernels/compileBlocks relaxed fallback, external() bounds guards, and forwardManyLogits() CPU fallback & validation
{
  const { compileKernels, compileBlocks, external, forwardManyLogits } = window as {
    compileKernels: (plain: BufferSource, relaxed?: BufferSource | null, wide?: boolean) => { plain: WebAssembly.Module; relaxed: WebAssembly.Module | null; wide: boolean };
    compileBlocks: (plain: BufferSource, relaxed?: BufferSource | null) => { plain: WebAssembly.Module; relaxed: WebAssembly.Module | null };
    external: (arg: Record<string, unknown>) => { size: number; read(offset: number, length: number): Uint8Array };
    forwardManyLogits: (engine: { forward(t: number, p: number, want: boolean): void; logits(): Float32Array; forwardManyLogits?: (tokens: readonly number[], pos?: number, out?: Float32Array) => Float32Array }, tokens: readonly number[], pos?: number, out?: Float32Array) => Float32Array;
  };
  const validWasm = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
  const badWasm = new Uint8Array([0xde, 0xad, 0xbe, 0xef]);

  // 1) compileKernels & compileBlocks fall back to relaxed=null on invalid relaxed module, and reject invalid plain
  const ck = compileKernels(validWasm, badWasm, true);
  assert.ok(ck.plain instanceof WebAssembly.Module);
  assert.equal(ck.relaxed, null, "invalid relaxed wasm must fall back to null");
  assert.equal(ck.wide, true);
  const cb = compileBlocks(validWasm, badWasm);
  assert.ok(cb.plain instanceof WebAssembly.Module);
  assert.equal(cb.relaxed, null);
  assert.throws(() => compileKernels(badWasm), WebAssembly.CompileError);

  // 2) external() rejects negative/NaN bounds and out-of-range read(), and copies owned slice
  const mem = new WebAssembly.Memory({ initial: 1 });
  new Uint8Array(mem.buffer, 16, 4).set([10, 20, 30, 40]);
  assert.throws(() => external({ memory: mem, base: -1, size: 64, kernels: ck }), /non-negative and finite/);
  assert.throws(() => external({ memory: mem, base: 0, size: Number.NaN, kernels: ck }), /non-negative and finite/);
  const out = external({ memory: mem, base: 16, size: 64, kernels: ck });
  const copy = out.read(0, 4);
  assert.deepEqual([...copy], [10, 20, 30, 40]);
  copy[0] = 99;
  assert.equal(new Uint8Array(mem.buffer)[16], 10, "external.read must return an owned copy");
  assert.throws(() => out.read(-1, 4), /non-negative integers/);
  assert.throws(() => out.read(0, -1), /non-negative integers/);
  assert.throws(() => out.read(0, mem.buffer.byteLength), /out of memory bounds/);

  // 3) forwardManyLogits() CPU fallback, pos validation, undersized out buffer refusal (before mutating engine), and delegation
  const calls: [number, number][] = [];
  let lastTok = 0;
  const cpuEngine = {
    forward(tok: number, pos: number) { calls.push([tok, pos]); lastTok = tok; },
    logits() { return new Float32Array([lastTok, lastTok + 0.5]); },
  };
  assert.throws(() => forwardManyLogits(cpuEngine, [1, 2], -1), /non-negative integer/);
  assert.throws(() => forwardManyLogits(cpuEngine, [1, 2], 1.5), /non-negative integer/);
  assert.throws(() => forwardManyLogits(cpuEngine, [1, 2], 0, new Float32Array(3)), /output buffer too small/);
  assert.equal(calls.length, 0, "undersized output buffer must fail before calling engine.forward");
  const empty = forwardManyLogits(cpuEngine, [], 0);
  assert.equal(empty.length, 0);
  const res = forwardManyLogits(cpuEngine, [3, 7], 5);
  assert.deepEqual(calls, [[3, 5], [7, 6]]);
  assert.deepEqual([...res], [3, 3.5, 7, 7.5]);

  let delegated = 0;
  const fastEngine = {
    ...cpuEngine,
    forwardManyLogits(tokens: readonly number[]) { delegated++; return new Float32Array(tokens.length * 2).fill(42); },
  };
  const fastRes = forwardManyLogits(fastEngine, [1, 2], 0);
  assert.equal(delegated, 1);
  assert.deepEqual([...fastRes], [42, 42, 42, 42]);
  console.log("forward-modules-check: T1767 compileKernels/external/forwardManyLogits guards and fallbacks verified");
}
