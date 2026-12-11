// src/page/multitab-locks.ts (T943.1.2, T943.1.3): Web Locks API exclusive lock wrapper
// for OPFS writes, OPFS GC, and active inference leases, with timeout-bounded safe fallback
// for browsers where navigator.locks is unavailable.

export const LOCK_PREFIX = "pyodide-llm:";
export const OPFS_WRITE_PREFIX = `${LOCK_PREFIX}opfs-write:`;
export const OPFS_GC_LOCK = `${LOCK_PREFIX}opfs-gc`;
export const ACTIVE_INFERENCE_LOCK = `${LOCK_PREFIX}active-inference`;

export interface MinimalLockManager {
  request<T>(
    name: string,
    options: { mode?: "exclusive" | "shared"; ifAvailable?: boolean; signal?: AbortSignal },
    callback: (lock: { name: string } | null) => Promise<T> | T,
  ): Promise<T>;
}

export type LockFallbackReason = "locks-unavailable" | "locks-restricted";

export interface LockOptions {
  timeoutMs?: number;
  locksApi?: MinimalLockManager | null;
  fallbackCoordinator?: FallbackLockCoordinator;
  onFallback?: (reason: LockFallbackReason, error?: unknown) => void;
}

export class LockTimeoutError extends Error {
  readonly lockName: string;
  constructor(lockName: string, timeoutMs: number) {
    super(`Timed out waiting for exclusive lock "${lockName}" after ${timeoutMs}ms`);
    this.name = "LockTimeoutError";
    this.lockName = lockName;
  }
}

export function opfsWriteLockName(modelId: string): string {
  const cleaned = modelId.trim().replace(/[^A-Za-z0-9._:/-]+/g, "_");
  if (!cleaned) {
    throw new Error("modelId must be non-empty");
  }
  return `${OPFS_WRITE_PREFIX}${cleaned}`;
}

interface Waiter {
  resolve: () => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

/** T943.1.3: FIFO exclusive lock queue with timeout fallback when navigator.locks is unavailable */
export class FallbackLockCoordinator {
  private readonly held = new Set<string>();
  private readonly queues = new Map<string, Waiter[]>();

  isHeld(name: string): boolean {
    return this.held.has(name);
  }

  async acquire(name: string, timeoutMs: number): Promise<() => void> {
    if (!this.held.has(name)) {
      this.held.add(name);
      return () => this.release(name);
    }

    await new Promise<void>((resolve, reject) => {
      const queue = this.queues.get(name) ?? [];
      const waiter: Waiter = {
        resolve,
        reject,
        timer: setTimeout(() => {
          const list = this.queues.get(name);
          if (list) {
            const idx = list.indexOf(waiter);
            if (idx >= 0) list.splice(idx, 1);
            if (list.length === 0) this.queues.delete(name);
          }
          reject(new LockTimeoutError(name, timeoutMs));
        }, Math.max(1, timeoutMs)),
      };
      queue.push(waiter);
      this.queues.set(name, queue);
    });

    return () => this.release(name);
  }

  private release(name: string): void {
    const queue = this.queues.get(name);
    if (queue && queue.length > 0) {
      const next = queue.shift();
      if (queue.length === 0) this.queues.delete(name);
      if (next) {
        clearTimeout(next.timer);
        next.resolve();
        return;
      }
    }
    this.held.delete(name);
  }
}

const defaultFallback = new FallbackLockCoordinator();

const RESTRICTED_LOCK_ERROR_NAMES = new Set([
  "SecurityError",
  "NotSupportedError",
  "InvalidStateError",
]);

/** T1292: Detect Web Locks restriction errors (e.g., Safari Private Browsing or opaque origins). */
export function isLocksRestrictionError(err: unknown): boolean {
  if (err && typeof err === "object" && "name" in err) {
    const name = String(err.name);
    if (RESTRICTED_LOCK_ERROR_NAMES.has(name)) return true;
  }
  return false;
}

function getBrowserLocks(onRestricted?: (err: unknown) => void): MinimalLockManager | null {
  try {
    if (typeof navigator !== "undefined" && "locks" in navigator && navigator.locks) {
      return navigator.locks;
    }
  } catch (err) {
    onRestricted?.(err);
    return null;
  }
  return null;
}

/** T943.1.2, T943.1.3 & T1292: Execute `task` under an exclusive lock via Web Locks API or timeout fallback */
export async function withExclusiveLock<T>(
  lockName: string,
  task: () => Promise<T> | T,
  options: LockOptions = {},
): Promise<T> {
  const timeoutMs = options.timeoutMs ?? 15_000;
  let restrictedErr: unknown = undefined;
  let restricted = false;
  const locksApi =
    options.locksApi === undefined
      ? getBrowserLocks((err) => {
          restricted = true;
          restrictedErr = err;
        })
      : options.locksApi;

  if (locksApi) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), Math.max(1, timeoutMs));
    let taskStarted = false;
    try {
      return await locksApi.request(
        lockName,
        { mode: "exclusive", signal: controller.signal },
        async () => {
          clearTimeout(timer);
          taskStarted = true;
          return await task();
        },
      );
    } catch (err) {
      clearTimeout(timer);
      if (controller.signal.aborted) {
        throw new LockTimeoutError(lockName, timeoutMs);
      }
      if (!taskStarted && isLocksRestrictionError(err)) {
        options.onFallback?.("locks-restricted", err);
      } else {
        throw err;
      }
    }
  } else {
    options.onFallback?.(restricted ? "locks-restricted" : "locks-unavailable", restrictedErr);
  }

  const fallback = options.fallbackCoordinator ?? defaultFallback;
  const release = await fallback.acquire(lockName, timeoutMs);
  try {
    return await task();
  } finally {
    release();
  }
}

export function withOpfsWriteLock<T>(
  modelId: string,
  task: () => Promise<T> | T,
  options?: LockOptions,
): Promise<T> {
  return withExclusiveLock(opfsWriteLockName(modelId), task, options);
}

export function withOpfsGcLock<T>(task: () => Promise<T> | T, options?: LockOptions): Promise<T> {
  return withExclusiveLock(OPFS_GC_LOCK, task, options);
}

export function withActiveInferenceLock<T>(
  task: () => Promise<T> | T,
  options?: LockOptions,
): Promise<T> {
  return withExclusiveLock(ACTIVE_INFERENCE_LOCK, task, options);
}
