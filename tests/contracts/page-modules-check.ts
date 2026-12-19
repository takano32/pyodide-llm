// tests/contracts/page-modules-check.ts (T355): what the type check does not hold of the model page's script, in
// src/pages/index.astro and in its modules (src/page/*.ts); and (T353) the same of /benchmark/'s script, in
// src/pages/benchmark.astro and src/benchmark/*.ts. Node only, under a second:
//
//   node tests/contracts/page-modules-check.ts
//
// T368.8: the modules are TypeScript, and tsc (tests/types.ts) says a name of theirs that is declared nowhere and an
// imported name that is assigned (TS2632; in a page's own script, which tsc does not read, the build refuses the
// assignment). What is left here is what tsc, the build and Node all let pass, each with why:
//   1. every name a file uses is declared in it, imported by it, or a global of a page listed below. The script inside
//      a .astro page is in no program of tsc's, and the build bundles a name that is nowhere without a word (a
//      ReferenceError in the browser, at the moment the line runs; nothing opens the page outside CI's browsers). And
//      in the modules tsc takes for the page's own a name that a page has (prompt, open, status, name, …): a forgotten
//      import of dom.ts's prompt is window.prompt to it;
//   2. the imports go round nowhere (the build links a ring without a word), and the script reaches every file of the
//      folder;
//   3. (T378.5) what the parts hold has owners: the modules that own the page's state (OWNERS, below) each declare
//      their own `export let`s, which the others read by the name they import and never set. No imported name is
//      hidden by a local of the same name (the lines below it read the local, without a word: T367.4's pitfall), and
//      no name is declared at the top of two modules of one page (which of the two a reader means is then a matter of
//      an import's line). The owners read nothing of a page and import no other part, so that Node can import them
//      (tests/contracts/page-parts-check.ts runs what it calls, and no more); every function of an owner is called by another
//      part (an event nobody says is a state that stays as it was); opening.ts runs before any part that reads the
//      model as it loads; and the one object the parts shared (`page`, of state.ts) is not back.
// The types come off with esbuild (with Node's own stripTypeScriptTypes for 3., which renames nothing) and the parser
// is @babel/parser; npm ci installs both for Astro.
// What it does not see: what the page does (tests/browser/e2e.ts, in CI's browsers).
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { transformSync } from "esbuild";
import { parse } from "@babel/parser";
import { namesOf } from "../checks/names.ts";
import { blanked as stripTypeScriptTypes } from "../lib/untyped.ts";

const root = fileURLToPath(new URL("../..", import.meta.url));
// [the page, the folder of its script's modules]
const PAGES: [string, string, string][] = [["index.html", "src/page", "src/page/main.ts"], ["benchmark/index.html", "src/benchmark", "src/benchmark/main.ts"]];
// T378.5: the owners of what a page's script holds, and all they may use without declaring it (nothing of a page)
export const OWNERS: Record<string, string[]> = { "src/page": ["model.ts", "answer.ts"], "src/benchmark": ["running.ts"] };
const OWNERS_GLOBALS = new Set("Boolean Math undefined".split(" "));

// what a page has without declaring it, as far as these files use it (__BUILD__: astro.config.mjs defines it)
const GLOBALS = new Set(("AbortSignal Array AudioContext Boolean Error Event Blob CharacterData HTMLElement HTMLButtonElement HTMLDetailsElement HTMLFormElement HTMLInputElement HTMLProgressElement HTMLSelectElement HTMLTextAreaElement JSON Map Math NaN Number Object Option Promise RegExp Set String URL URLSearchParams Uint32Array Worker __BUILD__ confirm console " +
  "WeakMap WeakSet crypto document fetch globalThis history innerHeight innerWidth localStorage location navigator self sessionStorage setTimeout undefined window " +
  // (/benchmark/'s)
  "SharedArrayBuffer addEventListener clearInterval clearTimeout getSelection performance removeEventListener setInterval " +
  // (T480.1: the page-memory section's, src/benchmark/page-memory.ts)
  "Date DOMException NodeFilter Symbol Text decodeURIComponent AbortController BroadcastChannel CSSStyleSheet ClipboardEvent CustomEvent DataView DragEvent Float32Array HTMLAnchorElement HTMLDialogElement MediaRecorder MutationObserver PerformanceNavigationTiming Reflect TextDecoder TextEncoder Uint8Array WebAssembly atob btoa crossOriginIsolated customElements indexedDB").split(" "));

type PageFileInfo = {
  text: string;
  code: string;
  imports: { from: string; names: string[] }[];
  exported: string[];
};

type NamesInfo = {
  free: Set<string>;
  imported: string[];
  inner: Set<string>;
  kinds: Map<string, string>;
};

/** The page's own module entry: <script type="module" src="/..."></script> in the HTML page. */
export function scriptOf(text: string, PAGE = PAGES[0][0]) {
  const found = /<script\s+type="module"\s+src="\/([^"]+)"><\/script>/.exec(text);
  if (!found || text.split("<script").length !== 2) throw new Error(`${PAGE} has one module <script src="/...">`);
  return found[1];
}

/** name (a path from the root) → { text, code (the types taken off, the imports kept), imports: [{ from, names }] } */
export function pageSources([PAGE, FOLDER, ENTRY]: [string, string, string] = PAGES[0]) {
  const files = new Map<string, PageFileInfo>();
  const html = fs.readFileSync(path.join(root, PAGE), "utf8");
  assert.equal(scriptOf(html, PAGE), ENTRY, `${PAGE} loads ${ENTRY} as its module script`);
  const folder = path.join(root, FOLDER);
  const names = fs.existsSync(folder) ? fs.readdirSync(folder, { withFileTypes: true }).filter((e: { isFile: () => boolean; name: string }) => e.isFile() && !e.name.endsWith(".tsx")).map((e: { isFile: () => boolean; name: string }) => e.name).sort().map((file: string) => `${FOLDER}/${file}`) : [];
  for (const name of names) {
    assert.ok(name.endsWith(".ts"), `${name}: the modules of the page are .ts files`);
    const text = fs.readFileSync(path.join(root, name), "utf8");
    const { code } = transformSync(text, { loader: "ts", sourcefile: name, tsconfigRaw: { compilerOptions: { verbatimModuleSyntax: true } } });
    const program = parse(code, { sourceType: "module" }).program;
    const imports = program.body.filter((statement) => statement.type === "ImportDeclaration").map((statement) => {
      assert.ok(statement.specifiers.every((specifier) => specifier.type === "ImportSpecifier") || !statement.specifiers.length,
        `${name}: this check knows \`import { a } from\` and \`import "…"\``);
      const src = statement.source.value;
      return {
        from: /^\.\.?\//.test(src) ? path.posix.join(path.posix.dirname(name), src) : src,
        names: statement.specifiers.map((specifier) => {
          if (specifier.type !== "ImportSpecifier") throw new Error(`${name}: expected ImportSpecifier`);
          return specifier.imported.type === "Identifier" ? specifier.imported.name : specifier.imported.value;
        }),
      };
    });
    // (the names a file exports: `export const`, `export let`, `export function`)
    const exported = program.body.filter((statement) => statement.type === "ExportNamedDeclaration").flatMap((statement) => {
      const decl = statement.declaration;
      if (!decl) {
        if (statement.specifiers.length > 0) {
          return statement.specifiers.map((s) => (s.exported.type === "Identifier" ? s.exported.name : s.exported.value));
        }
        throw new Error(`${name}: this check knows \`export const\`, \`export let\`, \`export function\` and named re-exports`);
      }
      if (decl.type === "VariableDeclaration") {
        return decl.declarations.map((d) => {
          if (d.id.type !== "Identifier") throw new Error(`${name}: expected Identifier`);
          return d.id.name;
        });
      }
      if (!("id" in decl) || !decl.id || decl.id.type !== "Identifier") throw new Error(`${name}: unexpected export declaration`);
      return [decl.id.name];
    });
    assert.ok(!program.body.some((statement) => /^Export(Default|All)/.test(statement.type)), `${name}: an export this check does not know`);
    files.set(name, { text, code, imports, exported });
  }
  return files;
}

/** A module's text with its types blanked and nothing else changed (Node's own way with a .ts file). */
function written(text: string): string {
  const { emitWarning } = process;
  process.emitWarning = () => {};  // (the function is experimental in Node, and says so every time)
  try {
    return stripTypeScriptTypes(text);
  } finally {
    process.emitWarning = emitWarning;
  }
}

if (import.meta.url === new URL(process.argv[1], "file:").href) for (const [PAGE, FOLDER, ENTRY] of PAGES) {
  const files = pageSources([PAGE, FOLDER, ENTRY]);
  assert.ok(files.size > 1, `${FOLDER}/ has the modules of ${PAGE}'s script`);

  // ---- 1. the names
  let count = 0;
  for (const [name, { code }] of files) {
    const { free } = namesOf(code) as NamesInfo;
    const unknown = [...free].filter((used) => !GLOBALS.has(used));
    const whose = (used: string) => [...files].filter(([, other]) => other.exported.includes(used)).map(([other]) => other);
    assert.deepEqual(unknown, [], `${name} uses ${unknown.map((used) => `${used}${whose(used).length ? ` (exported by ${whose(used)}: not imported)` : ""}`).join(", ")}, ` +
      "which it neither declares nor imports: a ReferenceError in a browser");
    count += free.size;
  }
  console.log(`page-modules-check: ${PAGE}: ${files.size} file${files.size > 1 ? "s" : ""} of the page's script use ${count} names of a page's globals, and nothing they do not declare or import`);

  // ---- 2. no ring, and the script reaches every file
  const reached = new Set<string>(), open: string[] = [];
  const tsxImports = (name: string) => {
    const whole = fs.readFileSync(path.join(root, name), "utf8");
    const { code } = transformSync(whole, { loader: "tsx", sourcefile: name, tsconfigRaw: { compilerOptions: { verbatimModuleSyntax: true } } });
    const out: string[] = [];
    for (const s of parse(code, { sourceType: "module" }).program.body) {
      if (s.type === "ImportDeclaration" && /^\.\.?\//.test(s.source.value)) {
        out.push(path.posix.join(path.posix.dirname(name), s.source.value));
      }
    }
    return out;
  };
  const visitedTsx = new Set<string>();
  (function visit(name: string) {
    assert.ok(!open.includes(name), `the imports go round: ${[...open.slice(open.indexOf(name)), name].join(" → ")}`);
    if (!files.has(name)) {
      if (name.startsWith(`${FOLDER}/`) && name.endsWith(".tsx") && !visitedTsx.has(name) && fs.existsSync(path.join(root, name))) {
        visitedTsx.add(name);
        for (const from of tsxImports(name)) visit(from);
      }
      return;
    }
    if (reached.has(name)) return;
    open.push(name);
    for (const { from } of files.get(name)!.imports) visit(from);
    for (const match of files.get(name)!.code.matchAll(/\bimport\(\s*["'](\.\.?\/[^"']+)["']\s*\)/g)) {
      visit(path.posix.join(path.posix.dirname(name), match[1]));
    }
    open.pop();
    reached.add(name);
  })(ENTRY);
  // T799.2: lazy on-demand modules not statically imported from the page entry
  const LAZY = new Set(["src/page/markdown-enhance.ts", "src/page/shiki-langs.ts", "src/page/asr-panel.ts", "src/page/decide-runtime.ts", "src/page/decide-state.ts", "src/page/embed-bridge.ts", "src/page/embed-element.ts", "src/page/openai-client.ts", "src/page/thermal-badge.ts", "src/page/tool-card.ts", "src/page/chat-windowing.ts", "src/page/prewarm.ts", "src/page/public-api.ts"]);
  assert.deepEqual([...files.keys()].filter((name) => !reached.has(name) && !LAZY.has(name)), [], `files of ${FOLDER}/ that the page's script never imports`);
  console.log(`page-modules-check: the imports go round nowhere; in the order they run: ${[...reached].map((name) => path.posix.basename(name)).join(", ")}`);

  // ---- 3. T378.5: what the parts hold has owners
  // (the types off by Node itself, which leaves every name as it is written: esbuild gives a local that hides an
  // import another name (model2), and the line that reads the wrong one would pass)
  const names = new Map<string, NamesInfo>([...files].map(([name, { text }]) => [name, namesOf(written(text)) as NamesInfo]));
  let taken = 0;
  for (const [name, { imported, inner }] of names) {
    const hidden = imported.filter((one) => inner.has(one));
    assert.deepEqual(hidden, [], `${name} declares ${hidden.join(", ")} inside a function, and imports the same name: the lines below read the local one`);
    taken += imported.length;
  }
  const declaredBy = new Map<string, string>();
  for (const [name, { kinds }] of names) {
    for (const [declared, kind] of kinds) {
      if (kind === "import") continue;
      assert.ok(!declaredBy.has(declared), `${declared} is declared at the top of both ${declaredBy.get(declared)} and ${name}: one name for two things of one page`);
      declaredBy.set(declared, name);
    }
  }
  assert.ok(!files.has(`${FOLDER}/state.ts`) && !declaredBy.has("page"), `${FOLDER}/: the one object the parts shared is back (state.ts, \`page\`): what they hold has owners (${OWNERS[FOLDER].join(", ")})`);
  // (a `page.<name>` left anywhere is a name used and not declared: 1. above says it)
  const lets: string[] = [];
  for (const owner of OWNERS[FOLDER]) {
    const name = `${FOLDER}/${owner}`;
    assert.ok(names.has(name), `${name}, an owner of the page's state, is not there`);
    const { free, kinds } = names.get(name)!;
    const reads = [...free].filter((used) => !OWNERS_GLOBALS.has(used));
    assert.deepEqual(reads, [], `${name} uses ${reads.join(", ")}: an owner of the page's state reads nothing of a page (Node imports it as it is)`);
    const own = [...kinds].filter(([, kind]) => kind === "let").map(([declared]) => declared);
    assert.ok(own.length > 0, `${name} declares no variable: it owns nothing`);
    // (and it takes nothing from a module that reads a page as it loads: its imports are ../models.ts's at most)
    for (const { from } of files.get(name)!.imports) assert.ok(!from.startsWith(`${FOLDER}/`), `${name} imports ${from}: an owner imports no other part of the page's script`);
    lets.push(...own.map((declared) => `${owner}: ${declared}`));
  }
  // every function of an owner is called by another part of the script: an event nobody says is a state that stays as
  // it was, without a word (the worker's ready that no becameReady() follows is a page whose button never comes on)
  const calledIn = (code: string) => {
    const found = new Set<string>();
    (function visit(node: unknown) {
      if (!node || typeof node !== "object") return;
      if (Array.isArray(node)) { node.forEach(visit); return; }
      const rec = node as Record<string, unknown>;
      if (rec.type === "CallExpression" && rec.callee && typeof rec.callee === "object") {
        const callee = rec.callee as Record<string, unknown>;
        if (callee.type === "Identifier" && typeof callee.name === "string") found.add(callee.name);
      }
      for (const key of Object.keys(rec)) if (key !== "loc") visit(rec[key]);
    })(parse(code, { sourceType: "module" }).program);
    return found;
  };
  const owners = OWNERS[FOLDER].map((owner) => `${FOLDER}/${owner}`);
  const called = new Set([...files].filter(([name]) => !owners.includes(name)).flatMap(([, { text }]) => [...calledIn(written(text))]));
  const events = owners.flatMap((name) => [...names.get(name)!.kinds].filter(([, kind]) => kind !== "let" && kind !== "import").map(([declared]) => declared));
  assert.deepEqual(events.filter((event) => !called.has(event)), [], `functions of ${OWNERS[FOLDER].join(", ")} that no other part of the script calls`);
  // (the model page: what the visit opens with is said before any other part reads the model as it loads)
  const order = [...reached];
  for (const [name, { imports }] of files) {
    if (!files.has(`${FOLDER}/opening.ts`) || name === `${FOLDER}/opening.ts` || owners.includes(name)) continue;
    if (!imports.some(({ from, names: taken }) => from === `${FOLDER}/model.ts` && taken.includes("model"))) continue;
    assert.ok(order.indexOf(`${FOLDER}/opening.ts`) < order.indexOf(name), `${name} reads the model and runs before opening.ts says which one the visit opens with`);
  }
  console.log(`page-modules-check: ${lets.length} variables of ${OWNERS[FOLDER].join(" and ")}, each set by its own module alone; ` +
    `${taken} names imported in ${FOLDER}/, none hidden by a local; no top-level name twice; ${events.length} events, each said somewhere`);
}
