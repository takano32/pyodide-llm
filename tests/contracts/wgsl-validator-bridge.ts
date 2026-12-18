// tests/contracts/wgsl-validator-bridge.ts (T3136.1.1):
// Thin typed bridge from TypeScript contract/unit tests to Python SSOT scripts/validate_wgsl.py.
import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../..", import.meta.url));
const SCRIPT_PATH = path.join(ROOT, "scripts", "validate_wgsl.py");

export interface ShaderItem {
  name: string;
  code: string;
  kind: "shader" | "module";
}

export interface ValidationError {
  name: string;
  message: string;
}

export interface NagaValidationResult {
  errors: ValidationError[];
  validated: number;
  skipped: number;
  subgroupsRevalidated: number;
}

export interface UnusedWgslSymbols {
  unusedFunctions: string[];
  unusedBindings: string[];
}

export interface AuditAllResult {
  total: number;
  shaders: number;
  modules: number;
  f16Shaders: number;
  f16WithoutF32: string[];
  errors: ValidationError[];
}

function invokeBridge<T>(payload: Record<string, unknown>): T {
  const res = spawnSync("python3", [SCRIPT_PATH, "--bridge"], {
    cwd: ROOT,
    input: JSON.stringify(payload),
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  if (res.error) {
    throw res.error;
  }
  if (res.status !== 0) {
    throw new Error(`validate_wgsl.py --bridge failed (exit ${res.status}): ${res.stderr || res.stdout}`);
  }
  return JSON.parse(res.stdout) as T;
}

export function collectAllShaders(): ShaderItem[] {
  return invokeBridge<ShaderItem[]>({ op: "collectAllShaders" });
}

export function stripComments(source: string): string {
  return invokeBridge<string>({ op: "stripComments", source });
}

export function checkSubgroupsExtension(clean: string, kind: "shader" | "module" = "shader"): string[] {
  return invokeBridge<string[]>({ op: "checkSubgroupsExtension", clean, kind });
}

export function stripValidSubgroupsEnable(source: string): string | null {
  return invokeBridge<string | null>({ op: "stripValidSubgroupsEnable", source });
}

export function checkUniformStd140Alignment(clean: string, kind: "shader" | "module" = "shader"): string[] {
  return invokeBridge<string[]>({ op: "checkUniformStd140Alignment", clean, kind });
}

export function checkStorageAliasing(clean: string): string[] {
  return invokeBridge<string[]>({ op: "checkStorageAliasing", clean });
}

export function detectBindGroupStorageAliasing(code: string, boundBuffers: Array<unknown | null>): string[] {
  const ids = new Map<unknown, number>();
  let nextId = 1;
  const serialized = boundBuffers.map((entry) => {
    if (entry === null || entry === undefined) return null;
    const underlying =
      typeof entry === "object" && entry !== null && "buffer" in entry
        ? (entry as { buffer: unknown }).buffer
        : entry;
    let id = ids.get(underlying);
    if (id === undefined) {
      id = nextId++;
      ids.set(underlying, id);
    }
    return id;
  });
  return invokeBridge<string[]>({
    op: "detectBindGroupStorageAliasing",
    code,
    boundBuffers: serialized,
  });
}

export function checkAppleMetalLimits(clean: string, maxInvocations = 256): string[] {
  return invokeBridge<string[]>({ op: "checkAppleMetalLimits", clean, maxInvocations });
}

export function checkAdrenoCompileBudget(
  code: string,
  maxChars = 32768,
  maxForLoops = 32,
  maxFnArrayLen = 256,
): string[] {
  return invokeBridge<string[]>({
    op: "checkAdrenoCompileBudget",
    code,
    maxChars,
    maxForLoops,
    maxFnArrayLen,
  });
}

export function checkD3d12Safety(code: string, maxConstLoopBound = 128): string[] {
  return invokeBridge<string[]>({ op: "checkD3d12Safety", code, maxConstLoopBound });
}

export function findUnusedWgslSymbols(source: string): UnusedWgslSymbols {
  return invokeBridge<UnusedWgslSymbols>({ op: "findUnusedWgslSymbols", source });
}

export function validateStatic(item: ShaderItem): ValidationError[] {
  return invokeBridge<ValidationError[]>({ op: "validateStatic", item });
}

export function validateStaticBatch(items: readonly ShaderItem[]): ValidationError[] {
  return invokeBridge<ValidationError[]>({ op: "validateStaticBatch", items });
}

export function detectNaga(): { bin: string; version: string } | null {
  return invokeBridge<{ bin: string; version: string } | null>({ op: "detectNaga" });
}

export function validateWithNaga(bin: string, items: readonly ShaderItem[]): NagaValidationResult {
  return invokeBridge<NagaValidationResult>({ op: "validateWithNaga", bin, items });
}

export function auditAll(
  check:
    | "validateStatic"
    | "checkAdrenoCompileBudget"
    | "checkAppleMetalLimits"
    | "checkD3d12Safety"
    | "checkStorageAliasing"
    | "checkUniformStd140Alignment",
  options: { maxInvocations?: number } = {},
): AuditAllResult {
  return invokeBridge<AuditAllResult>({ op: "auditAll", check, ...options });
}
