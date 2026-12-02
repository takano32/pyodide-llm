// Ambient declarations for non-Node test globals and third-party test dependencies used by tests/**/*.ts.
declare module "pyodide" { export const loadPyodide: any; export const version: any; }
declare module "playwright-core" { export const chromium: any; export const firefox: any; export const webkit: any; }
declare module "selenium-webdriver" { const s: any; export default s; export const Builder: any; export const Browser: any; export const By: any; export const until: any; }
declare module "selenium-webdriver/chrome" { const c: any; export default c; export const Options: any; export const ServiceBuilder: any; }
declare module "selenium-webdriver/chrome.js" { const c: any; export default c; export const Options: any; export const ServiceBuilder: any; }
declare module "esbuild" { export const build: any; export const transform: any; export const transformSync: any; }
declare module "rolldown" { export const rolldown: any; }
declare module "amaro" { export const transformSync: any; }
declare module "*?copy=1" { export * from "../src/runtime/failure.ts"; }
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
