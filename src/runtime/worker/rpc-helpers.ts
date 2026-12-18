// worker/rpc-helpers.ts (T3141.1): Shared typed Pyodide RPC helpers for worker capability handlers.
// Zero `any`, zero type casts, safe PyProxy lifecycle cleanup, and AbortSignal checking.

export type RpcRequestId = string | number;

export type RpcPyProxy = {
  destroy(): void;
  toJs?(options?: { dict_converter?: typeof Object.fromEntries }): unknown;
};

export type RpcPyodideLike = {
  pyimport(name: string): unknown;
  toPy?(value: unknown): RpcPyProxy;
};

export type RpcProgressCallback<TProgress> = (event: TProgress) => void;

export type RpcExecutionOptions<TProgress> = {
  pyodide?: RpcPyodideLike;
  signal?: AbortSignal;
  onProgress?: RpcProgressCallback<TProgress>;
};

export function rpcIsObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

export function rpcErrorText(error: unknown): string {
  if (error instanceof Error && error.message) return error.message;
  if (typeof error === "string" && error.length > 0) return error;
  if (rpcIsObject(error)) {
    const msg = Reflect.get(error, "message");
    if (typeof msg === "string" && msg.length > 0) return msg;
  }
  return String(error);
}

export function rpcCheckAborted(signal?: AbortSignal, label = "RPC operation"): void {
  if (signal?.aborted) {
    const reason = signal.reason;
    const detail = reason !== undefined ? `: ${rpcErrorText(reason)}` : "";
    throw new Error(`${label} aborted${detail}`);
  }
}

export function rpcDestroyProxy(value: unknown): void {
  if (!rpcIsObject(value)) return;
  const destroy = Reflect.get(value, "destroy");
  if (typeof destroy === "function") {
    try {
      Reflect.apply(destroy, value, []);
    } catch (err) {
      console.warn(`rpcDestroyProxy failed (${rpcErrorText(err)})`);
    }
  }
}

export function rpcToJsValue(value: unknown): unknown {
  if (!rpcIsObject(value)) return value;
  const toJs = Reflect.get(value, "toJs");
  if (typeof toJs === "function") {
    return Reflect.apply(toJs, value, [{ dict_converter: Object.fromEntries }]);
  }
  return value;
}

export function rpcToPlainObject(value: unknown): Record<string, unknown> | null {
  const jsValue = rpcToJsValue(value);
  if (!rpcIsObject(jsValue) || Array.isArray(jsValue)) return null;
  return jsValue;
}

export function rpcGetAttr(target: unknown, key: string): unknown {
  if (!rpcIsObject(target)) return undefined;
  return Reflect.get(target, key);
}

export function rpcCallMethod(target: unknown, method: string, args: readonly unknown[] = []): unknown {
  if (!rpcIsObject(target)) {
    throw new Error(`Cannot call ${method} on non-object target.`);
  }
  const fn = Reflect.get(target, method);
  if (typeof fn !== "function") {
    throw new Error(`Python object does not expose callable ${method}.`);
  }
  return Reflect.apply(fn, target, [...args]);
}

export function rpcCallKwargs(
  target: unknown,
  method: string,
  positional: readonly unknown[],
  kwargs: Record<string, unknown>,
): unknown {
  if (!rpcIsObject(target)) {
    throw new Error(`Cannot call ${method} on non-object target.`);
  }
  const fn = Reflect.get(target, method);
  if (typeof fn !== "function") {
    throw new Error(`Python object does not expose callable ${method}.`);
  }
  const callKwargs = Reflect.get(fn, "callKwargs");
  if (typeof callKwargs === "function") {
    return Reflect.apply(callKwargs, fn, [...positional, kwargs]);
  }
  return Reflect.apply(fn, target, [...positional, kwargs]);
}

export function rpcReadString(obj: Record<string, unknown>, key: string, fallback = ""): string {
  const value = Reflect.get(obj, key);
  return typeof value === "string" ? value : fallback;
}

export function rpcReadNumber(obj: Record<string, unknown>, key: string, fallback = 0): number {
  const value = Reflect.get(obj, key);
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

export function rpcReadBoolean(obj: Record<string, unknown>, key: string, fallback = false): boolean {
  const value = Reflect.get(obj, key);
  return typeof value === "boolean" ? value : fallback;
}

export function rpcReadNumberArray(value: unknown): number[] {
  const jsVal = rpcToJsValue(value);
  if (Array.isArray(jsVal)) {
    return jsVal.filter((entry): entry is number => typeof entry === "number" && Number.isFinite(entry));
  }
  if (jsVal instanceof Float32Array) {
    return Array.from(jsVal);
  }
  return [];
}

export function rpcReadStringArray(value: unknown): string[] {
  const jsVal = rpcToJsValue(value);
  if (!Array.isArray(jsVal)) return [];
  return jsVal.filter((entry): entry is string => typeof entry === "string");
}

export function rpcIsValidRequestId(value: unknown): value is RpcRequestId {
  return typeof value === "string" || (typeof value === "number" && Number.isFinite(value));
}

export function rpcAssertPositiveInt(value: number, label: string): void {
  if (!Number.isInteger(value) || value < 1) {
    throw new Error(`${label} must be a positive integer, got ${String(value)}.`);
  }
}

let defaultRpcRuntimeGetter: (() => RpcPyodideLike | undefined) | null = null;
let defaultRpcTargetModelGetter: (() => unknown) | null = null;

export function registerWorkerRpcDefaults(defaults: {
  pyodide?: () => RpcPyodideLike | undefined;
  targetModel?: () => unknown;
}): void {
  defaultRpcRuntimeGetter = defaults.pyodide ?? null;
  defaultRpcTargetModelGetter = defaults.targetModel ?? null;
}

export function resolveDefaultRpcRuntime(): RpcPyodideLike | undefined {
  return defaultRpcRuntimeGetter ? defaultRpcRuntimeGetter() : undefined;
}

export function resolveDefaultRpcTargetModel(): unknown {
  return defaultRpcTargetModelGetter ? defaultRpcTargetModelGetter() : undefined;
}
