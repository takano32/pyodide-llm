// Ambient declarations for Node.js built-ins and test dependencies used by tests/*.ts (T737).
declare module "node:assert/strict" { const a: any; export default a; export const equal: any; export const deepEqual: any; export const ok: any; export const fail: any; export const match: any; export const rejects: any; export const throws: any; export const notEqual: any; export const strictEqual: any; }
declare module "node:assert" { const a: any; export default a; }
declare module "node:child_process" { export const execFile: any; export const execFileSync: any; export const execSync: any; export const spawn: any; export const spawnSync: any; }
declare module "node:crypto" { const c: any; export default c; export const createHash: any; }
declare module "node:fs" { const f: any; export default f; export const readFileSync: any; export const writeFileSync: any; export const existsSync: any; export const readdirSync: any; export const statSync: any; export const mkdirSync: any; export const rmSync: any; export const mkdtempSync: any; export const unlinkSync: any; export const copyFileSync: any; }
declare module "node:http" { const h: any; export default h; export const createServer: any; }
declare module "node:net" { const n: any; export default n; }
declare module "node:os" { const o: any; export default o; export const tmpdir: any; export const cpus: any; }
declare module "node:path" { const p: any; export default p; export const join: any; export const resolve: any; export const dirname: any; export const basename: any; export const extname: any; export const relative: any; export const sep: any; }
declare module "node:process" { const p: any; export default p; }
declare module "node:url" { export const fileURLToPath: any; export const pathToFileURL: any; }
declare module "node:util" { export const parseArgs: any; }
declare module "node:v8" { const v: any; export default v; export const getHeapStatistics: any; export const setFlagsFromString: any; }
declare module "node:vm" { const v: any; export default v; }
declare module "node:worker_threads" { export const Worker: any; export const parentPort: any; export const isMainThread: any; export const workerData: any; }
declare module "node:module" { export const stripTypeScriptTypes: any; export const createRequire: any; export const builtinModules: string[]; export const register: any; }
declare module "pyodide" { export const loadPyodide: any; export const version: any; }
declare module "playwright-core" { export const chromium: any; export const firefox: any; export const webkit: any; }
declare module "selenium-webdriver" { const s: any; export default s; export const Builder: any; export const Browser: any; export const By: any; export const until: any; }
declare module "selenium-webdriver/chrome" { const c: any; export default c; export const Options: any; export const ServiceBuilder: any; }
declare module "selenium-webdriver/chrome.js" { const c: any; export default c; export const Options: any; export const ServiceBuilder: any; }
declare module "esbuild" { export const build: any; export const transform: any; export const transformSync: any; }
declare module "rolldown" { export const rolldown: any; }
declare module "amaro" { export const transformSync: any; }
declare module "*?copy=1" { export * from "../src/runtime/failure.ts"; }
declare var process: any;
declare var Buffer: any;
declare var setImmediate: any;
declare var Float16Array: any;

interface Window {
  __answered?: any;
  __bench?: any;
  __benchmark?: any;
  __coi?: any;
  __draws?: any;
  __early?: any;
  __elapsed?: any;
  __overall?: any;
  __ran?: any;
  __ready?: any;
  __stages?: any;
  __thinking?: any;
  __watching?: any;
  ask?: any;
  harnessReady?: any;
  load?: any;
}

interface Navigator {
  deviceMemory?: number;
}
