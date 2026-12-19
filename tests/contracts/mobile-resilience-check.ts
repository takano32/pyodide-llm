// tests/contracts/mobile-resilience-check.ts (T953.3):
// Regression tests for OPFS storage persistence, chat Screen Wake Lock guard (with visibilitychange
// re-acquisition and leak-free release), and WebGPU device.lost bounded recovery + CPU fallback.
import { readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { computePromptHeight, postSubmitKeyboardAction, resetPromptAfterSubmit } from "../../src/page/mobile-ui.ts";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { checkStoragePersistence, inspectStorage, requestStoragePersistence } from "../../src/page/persistence.ts";
import { createChatWakeGuard } from "../../src/page/wake-guard.ts";
import { createGpuRecovery, GPU_RECOVERY_MAX_RETRIES } from "../../src/runtime/forward/gpu-recovery.ts";

// --- T953.3.1: navigator.storage.persist() granted / denied / unsupported + UI formatting ---
{
  // Granted on first request
  let persistCalls = 0;
  let isPersisted = false;
  const grantedStorage = {
    persisted: async () => isPersisted,
    persist: async () => {
      persistCalls += 1;
      isPersisted = true;
      return true;
    },
    estimate: async () => ({ usage: 500_000_000, quota: 10_500_000_000 }),
  };
  assert.equal(await checkStoragePersistence(grantedStorage), "denied");
  assert.equal(await requestStoragePersistence(grantedStorage), "persisted");
  assert.equal(persistCalls, 1);
  // Already persisted -> does not call persist() again
  assert.equal(await requestStoragePersistence(grantedStorage), "persisted");
  assert.equal(persistCalls, 1);

  const summaryGranted = await inspectStorage(420_000_000, grantedStorage);
  assert.equal(summaryGranted.status, "persisted");
  assert.equal(summaryGranted.freeBytes, 10_000_000_000);
  assert.match(summaryGranted.label, /Total: 420 MB/);
  assert.match(summaryGranted.label, /Free: 10\.0 GB/);
  assert.match(summaryGranted.label, /Persistent/);

  // Denied by browser
  const deniedStorage = {
    persisted: async () => false,
    persist: async () => false,
    estimate: async () => ({ usage: 100_000_000, quota: 600_000_000 }),
  };
  assert.equal(await requestStoragePersistence(deniedStorage), "denied");
  const summaryDenied = await inspectStorage(120_000_000, deniedStorage);
  assert.equal(summaryDenied.status, "denied");
  assert.equal(summaryDenied.freeBytes, 500_000_000);
  assert.match(summaryDenied.label, /Free: 500 MB/);
  assert.match(summaryDenied.label, /Not persistent/);

  // Unsupported browser (no navigator.storage)
  assert.equal(await requestStoragePersistence(undefined), "unsupported");
  const summaryUnsupported = await inspectStorage(80_000_000, undefined);
  assert.equal(summaryUnsupported.status, "unsupported");
  assert.match(summaryUnsupported.label, /Persistence unsupported/);

  // Throwing storage APIs degrade cleanly without throwing
  const brokenStorage = {
    persisted: async () => { throw new Error("SecurityError"); },
    persist: async () => { throw new Error("NotAllowedError"); },
    estimate: async () => { throw new Error("QuotaError"); },
  };
  assert.equal(await requestStoragePersistence(brokenStorage), "unsupported");
  const summaryBroken = await inspectStorage(50_000_000, brokenStorage);
  assert.equal(summaryBroken.status, "unsupported");
  assert.equal(summaryBroken.freeBytes, undefined);
}

// --- T953.3.2: Chat Wake Lock multi-reason acquire/release, visibilitychange re-acquire, zero leaks ---
{
  let visibility: DocumentVisibilityState = "visible";
  const listeners = new Set<() => void>();
  const doc = {
    get visibilityState() { return visibility; },
    addEventListener(_type: "visibilitychange", fn: () => void) { listeners.add(fn); },
    removeEventListener(_type: "visibilitychange", fn: () => void) { listeners.delete(fn); },
  };
  const emitVisibility = (next: DocumentVisibilityState) => {
    visibility = next;
    for (const fn of listeners) fn();
  };

  let requested = 0;
  let released = 0;
  const nav = {
    wakeLock: {
      async request(type: "screen") {
        assert.equal(type, "screen");
        requested += 1;
        return {
          async release() { released += 1; },
        };
      },
    },
  };

  const guard = createChatWakeGuard({ document: doc, navigator: nav });
  assert.equal(guard.supported(), true);
  assert.equal(guard.held(), false);

  // Overlapping load + generate keeps a single lock until BOTH are released
  guard.acquire("load");
  await Promise.resolve();
  assert.equal(requested, 1);
  assert.equal(guard.held(), true);

  guard.acquire("generate");
  await Promise.resolve();
  assert.equal(requested, 1);
  assert.deepEqual(guard.activeReasons().sort(), ["generate", "load"]);

  guard.release("load");
  assert.equal(released, 0, "lock must remain held while generate is still active");
  assert.equal(guard.held(), true);

  // Background -> foreground automatically re-acquires while active
  emitVisibility("hidden");
  assert.equal(guard.held(), false);
  emitVisibility("visible");
  await Promise.resolve();
  assert.equal(requested, 2);
  assert.equal(guard.held(), true);

  // Final release drops the lock cleanly
  guard.release("generate");
  assert.equal(released, 1);
  assert.equal(guard.held(), false);
  assert.equal(guard.isActive(), false);

  // Visibility change while inactive must NOT re-acquire
  emitVisibility("hidden");
  emitVisibility("visible");
  await Promise.resolve();
  assert.equal(requested, 2);

  // Pending request released before resolution must drop sentinel immediately (zero leak)
  let resolvePending: ((s: { release(): Promise<void> }) => void) | undefined;
  let pendingReleased = 0;
  const slowGuard = createChatWakeGuard({
    document: doc,
    navigator: {
      wakeLock: {
        request: () => new Promise((resolve) => { resolvePending = resolve; }),
      },
    },
  });
  slowGuard.acquire("convert");
  slowGuard.release("convert");
  resolvePending?.({ async release() { pendingReleased += 1; } });
  await Promise.resolve();
  assert.equal(pendingReleased, 1, "sentinel resolved after release must be released immediately");
  assert.equal(slowGuard.held(), false);
  slowGuard.dispose();

  // Dispose removes listener cleanly
  guard.dispose();
  assert.equal(listeners.size, 0);

  // Unsupported browser & rejected request degrade safely
  const noWakeGuard = createChatWakeGuard({ document: doc, navigator: undefined });
  assert.equal(noWakeGuard.supported(), false);
  noWakeGuard.acquire("generate");
  noWakeGuard.release("generate");
  noWakeGuard.dispose();

  const refusedGuard = createChatWakeGuard({
    document: doc,
    navigator: {
      wakeLock: {
        request: async () => { throw new Error("Battery saver active"); },
      },
    },
  });
  refusedGuard.acquire("load");
  await Promise.resolve();
  assert.equal(refusedGuard.held(), false);
  refusedGuard.dispose();
}

// --- T953.3.3: WebGPU device.lost bounded recovery + CPU fallback ---
{
  // Successful recovery on attempt 1 (and concurrent lost events deduplicated)
  let rebuilds = 0;
  let fallbacks = 0;
  const recovering = createGpuRecovery({
    maxRetries: GPU_RECOVERY_MAX_RETRIES,
    rebuild: async (attempt) => {
      rebuilds += 1;
      await Promise.resolve();
      return attempt === 1;
    },
    onFallback: () => { fallbacks += 1; },
  });
  const [first, dup] = await Promise.all([
    recovering.handleDeviceLost("the GPU was lost (unknown: background suspend)"),
    recovering.handleDeviceLost("the GPU was lost (unknown: duplicate)"),
  ]);
  assert.deepEqual(first, { recovered: true, attempt: 1 });
  assert.deepEqual(dup, { recovered: true, attempt: 1 });
  assert.equal(rebuilds, 1);
  assert.equal(fallbacks, 0);

  // Exhausted retries -> safe CPU fallback notified exactly once
  let failAttempts: number[] = [];
  let fallbackInfo: { reason: string; attempts: number } | undefined;
  const failing = createGpuRecovery({
    maxRetries: 2,
    rebuild: async (attempt) => {
      failAttempts.push(attempt);
      return false;
    },
    onFallback: (reason, attempts) => {
      fallbackInfo = { reason, attempts };
    },
  });
  const outcome = await failing.handleDeviceLost("the GPU was lost (unknown)");
  assert.deepEqual(outcome, {
    recovered: false,
    attempts: 2,
    reason: "the GPU was lost (unknown)",
    fallback: "cpu",
  });
  assert.deepEqual(failAttempts, [1, 2]);
  assert.deepEqual(fallbackInfo, { reason: "the GPU was lost (unknown)", attempts: 2 });

  // Further device.lost after fallback does not retry or double-notify
  const after = await failing.handleDeviceLost("second loss");
  assert.equal(after.recovered, false);
  assert.deepEqual(failAttempts, [1, 2]);
}

// --- Wiring contracts across page & runtime ---
const read = (rel: string) => fs.readFileSync(fileURLToPath(new URL(`../../${rel}`, import.meta.url)), "utf8");
assert.match(read("src/page/receiver.ts"), /requestStoragePersistence/);
assert.match(read("src/page/receiver.ts"), /createChatWakeGuard/);
assert.match(read("src/page/list.ts"), /inspectStorage/);
assert.match(read("src/page/composer.ts"), /loadingAwake\.acquire\("generate"\)/);
assert.match(read("src/page/composer.ts"), /loadingAwake\.release\("generate"\)/);
assert.match(read("src/runtime/gpu/device.ts"), /type: "lost"/);
assert.match(read("src/runtime/forward/gpuside.ts"), /createGpuRecovery/);
assert.match(read("src/runtime/forward/gpuside.ts"), /data\.type === "lost"/);

// T2092: Narrow-mobile 10+ line paste #prompt max-height cap & internal scroll contract
assert.deepEqual(computePromptHeight(280, 68), { heightPx: 68, scrollable: true });
assert.deepEqual(computePromptHeight(280, 52), { heightPx: 52, scrollable: true });
assert.deepEqual(computePromptHeight(36, 68), { heightPx: 36, scrollable: false });
assert.deepEqual(computePromptHeight(120, Number.NaN), { heightPx: 120, scrollable: false });
const domSrc = readFileSync("src/page/dom.ts", "utf8");
assert.ok(domSrc.includes("computePromptHeight"), "dom.ts fit() must clamp height via computePromptHeight");
const chatCss = readProductionChatCssBundle();
assert.ok(chatCss.includes("overscroll-behavior: contain;"), "#prompt must contain internal scroll without rubber-banding page");
assert.ok(chatCss.includes("max-height: 68px;") && chatCss.includes("max-height: 52px;"), "chat.css must cap #prompt on narrow mobile and keyboard-open");

// T2093: Post-submit textarea height reset & mobile virtual keyboard blur/keep-focus policy
assert.equal(postSubmitKeyboardAction({ coarsePointer: true, viewportHeight: 300, submittedViaKeyboard: false }), "blur");
assert.equal(postSubmitKeyboardAction({ coarsePointer: true, viewportHeight: 720, submittedViaKeyboard: false }), "keep-focus");
assert.equal(postSubmitKeyboardAction({ coarsePointer: false, viewportHeight: 300, submittedViaKeyboard: false }), "keep-focus");
assert.equal(postSubmitKeyboardAction({ coarsePointer: true, viewportHeight: 300, submittedViaKeyboard: true }), "keep-focus");

let blurred = false;
let fitted = false;
const fakePrompt = {
  style: { height: "120px", overflowY: "auto" },
  scrollTop: 48,
  blur() { blurred = true; },
};
resetPromptAfterSubmit(fakePrompt, "blur", () => { fitted = true; });
assert.equal(fakePrompt.style.height, "");
assert.equal(fakePrompt.style.overflowY, "hidden");
assert.equal(fakePrompt.scrollTop, 0);
assert.equal(fitted, true);
assert.equal(blurred, true);

const composerSrc = readFileSync("src/page/composer.ts", "utf8");
assert.ok(composerSrc.includes("resetPromptAfterSubmit"), "composer.ts must call resetPromptAfterSubmit on submit");
assert.ok(composerSrc.includes("postSubmitKeyboardAction"), "composer.ts must apply postSubmitKeyboardAction on submit");

console.log("mobile-resilience-check: ok (storage persistence, wake lock guard, WebGPU device.lost recovery + CPU fallback)");
