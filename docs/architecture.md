# Architecture

System layout and runtime boundaries for Pyodide LLM. Contributor rules and pitfalls are in [AGENTS.md](../AGENTS.md) and [docs/agents/](agents/README.md).

## Component Map

| Layer | Paths | Role |
|---|---|---|
| Pages & UI | `index.html`, `benchmark/index.html`, `decide/index.html`, `src/page/`, `src/benchmark/` | Vite 8 MPA pages, Preact + `@preact/signals` state/components, URL-driven config, lazy `marked`/`DOMPurify`/`KaTeX`/`Shiki` |
| Model Catalog | `catalog/models.json`, `catalog/generated/{index,recipes}.json`, `src/models.ts`, `src/models/catalog.ts` | Declarative catalog split at build time into compact index + full recipes |
| SSOT Schema | `schema/{packings,families}.json`, `schema/generated/packings.{py,ts,as}` | Single source of truth for 17 packings and 25 model families across Python, TS, and AssemblyScript |
| Web Worker | `src/runtime/worker.ts`, `src/runtime/worker/`, `src/runtime/kept/`, `src/runtime/{jinja,native-core,pyodide-optional}.ts` | Streaming download, OPFS/Cache persistence, Valibot boundary validation, Pyodide-optional boot routing, lazy Pyodide converter |
| Forward Engine | `src/runtime/forward.ts`, `src/runtime/forward/`, `src/runtime/helper.ts`, `src/runtime/jobs.ts` | TS layer loop over dedicated `WebAssembly.Memory`, dynamic thread tuning, CPU/GPU routing |
| CPU Kernels | `kernels/`, `src/runtime/built/` | AssemblyScript WASM SIMD / relaxed SIMD / Memory64 kernels (`make kernels`) |
| GPU Worker | `src/runtime/gpu.ts`, `src/runtime/gpu/`, `src/runtime/shaders.ts`, `src/runtime/shaders/` | WebGPU worker, `.wgsl` modules bundled via `wgsl-bundle.ts`, per-device shader validation & timing |
| Python Core | `src/python/engine/`, `src/python/convert/`, `scripts/python_archive.py` | Reference engine, streaming HF/GGUF converter, packed into `engine.zip` & `converter.zip` |
| Service Worker | `public/coi.js` | COOP/COEP headers for `SharedArrayBuffer` and offline caching keyed by `_astro/<name>.<hash>.<ext>` |

## Build & Caching Invariants

- Vite 8 (`vite.config.ts`) outputs all hashed assets under `_astro/<name>.<hash>.<ext>` so `public/coi.js`'s `family()` evicts superseded versions cleanly.
- Worker bundles are **not minified** (`minify: false`) to preserve stack traces and license notices (`tests/checks/dist-check.ts`).
- Every runtime/worker dynamic import must be registered in `tests/contracts/updated-check.ts` (`LATER`).

## Memory, Threads & Model Families

- **Memory64 vs 6-bit**: Models exceeding 4 GiB use WebAssembly Memory64 (Chrome/Firefox) or fall back to 6-bit weights on 32-bit browsers (Safari). `footprint()` computes weights + KV cache + activations upfront; KV cache starts at 256 positions and doubles in place.
- **Memory Reuse**: One WebAssembly memory is reused across model switches (Chromium caps concurrent WASM memories per page). Previous GPU workers are released before loading the next model.
- **Hybrid / Stateful Architectures**: Qwen3.5 (Gated DeltaNet linear attention + full attention), LFM2/LFM2.5/LFM3 (short-conv + attention + per-head gates), SmolLM3 (selective no-RoPE layers via `unturned`), StableLM (LayerNorm + partial RoPE), Sparse MoE (Qwen3 MoE, Qwen3.5 MoE, Qwen4, Mixtral, Ergo with OPFS LRU expert paging in `forward/expert-cache.ts`), Qwen Sparse Attention (`sparse_attn`), Gated Residuals (`gated_residual`), N-gram PLE (`ngram_ple`), Ergo double-RMSNorm + per-dim residual gate, and non-generative decision heads (`forwardHidden()`, `schema_record.py`, `joint_head.py`, `pointer_head.py`).
- **Downloading & GGUF**: 2115 of the 2146 Hugging Face entries in the list are fetched as a GGUF (314 as Q8_0, plus ternary PQ2_0/PTQ1_0, 1-bit Q1_0, and 35 llama.cpp K/IQ block models), streamed in 8–16 MiB chunks and persisted in OPFS / Cache API.
- **Tokenizers**: llama2.c BPE, SentencePiece Unigram (with embedded normalizer map), byte-level BPE (`qwen.tiktoken`, GPT-2/SmolLM2/Qwen/Llama 3/Qwen3.5/MiniCPM5), and PLaMo tokenizer.

## Storage, Multi-Tab Locking & Cache Repair

Persistent model checkpoints and partial downloads are stored in OPFS (`converted-v1/<encoded-name>/`) with Cache API (`src/runtime/kept/cache.ts`) and in-memory fallback (`assessInMemoryModelFallback`) for legacy or private-mode browsers.

```mermaid
flowchart TB
  subgraph Page["Page / UI Layer"]
    LIST["src/page/list.ts (UI & Quota)"]
    PERSIST["src/page/persistence.ts (Quota, Ephemeral Warn, Bulk Clear, Keys)"]
    REPAIR["src/page/opfs-repair.ts (Orphan/Broken GC)"]
    SYNC["src/page/multitab-sync.ts (Web Locks & BroadcastChannel)"]
  end

  subgraph Lock["Cross-Tab Coordination"]
    WEBLOCK["navigator.locks (Exclusive OPFS / GC Lock)"]
    BCAST["BroadcastChannel (unload-request / unload-ack)"]
    PROTO["src/python/engine/multitab.py (TabProtocolStateMachine)"]
  end

  subgraph Storage["Worker & Storage Backends"]
    OPFS["src/runtime/kept/opfs.ts (SyncAccessHandle + OpfsManifestCache + O(1) Header Check)"]
    CACHE["src/runtime/kept/cache.ts (8 MiB Chunked Cache API Fallback)"]
    MEM["In-Memory Fallback (512 MiB Soft Cap)"]
  end

  LIST --> PERSIST
  LIST --> OPFS
  REPAIR --> WEBLOCK
  SYNC --> WEBLOCK
  SYNC --> BCAST
  BCAST -. mirrors .-> PROTO
  WEBLOCK --> OPFS
  OPFS -- "OPFS unavailable" --> CACHE
  CACHE -- "Cache API unavailable" --> MEM
```

### Storage & Concurrency Invariants

- **Atomic Commit Order**: `model.bin` and `tokenizer.bin` are written before `manifest.json`; directories lacking a valid `manifest.json` are treated as incomplete/orphan artifacts and reclaimed by `opfs-repair.ts` (`planOpfsGcClient`).
- **O(1) Startup Integrity Check**: `opfs.open()` invokes `verifyCheckpointHeaderAndSize()` to validate exact byte length, 64-byte header magic (GGUF / safetensors / llama2.c, rejecting zero-filled files), and 16-byte tail readability without hashing multi-gigabyte checkpoints.
- **Manifest Listing Cache**: `OpfsManifestCache` caches directory scans with TTL and storage-root isolation, updated incrementally on `keep()` / `forget()` and cleared via `invalidateOpfsManifestCache()`.
- **Multi-Tab Lock & Crash Release**: Exclusive OPFS writes and GC run under `navigator.locks` (`withOpfsWebLock` / `withOpfsGcLock`), so tab crashes or reloads release locks automatically without deadlocking sibling tabs. All `SyncAccessHandle` instances are tracked and closed deterministically on worker shutdown (`closeAllOpenSyncHandles()`).
- **Unified Settings Keys**: `persistence.ts` and `remembered.ts` share the `pyodide-llm:*` namespace (`STORAGE_KEYS`, `REMEMBERED_KEY_SPEC`) with lossless migration (`migrateLegacyStorageKeys`) from unprefixed legacy keys.

### Failure Recovery Runbook

| Symptom / Error | Root Cause | Automatic Mitigation | User / Operator Recovery |
|---|---|---|---|
| `QuotaExceededError` during download or conversion | Browser origin quota exhausted | `ensureOpfsSpace()` rolls back partial writes and evicts LRU unpinned checkpoints (`selectLruEvictions`) | Open Storage panel → delete unused models or run scoped bulk clear (`"temp-only"` / `"all"`) to refresh quota immediately |
| `NoModificationAllowedError` / `InvalidStateError` | Another tab or crashed worker holds an OPFS `SyncAccessHandle` | `withOpfsWebLock` serializes access; `closeAllOpenSyncHandles()` releases handles on unload | Close duplicate tabs running the same model, or reload the tab so Web Locks releases the crashed lock |
| Corrupt `meta.json`, truncated `model.bin`, or zero-filled checkpoint | Interrupted write or browser storage corruption | `verifyCheckpointHeaderAndSize()` rejects broken files on open; `planOpfsGcClient()` isolates `.tmp`/`.part`/`.incomplete` orphans | Run OPFS Repair / GC (`opfs-repair.ts`) or delete the affected model entry and re-download |
| `SecurityError` / low quota (`<= 256 MiB`) | Private/incognito window or blocked OPFS permission | `detectEphemeralStorage()` displays a dismissible non-persistent warning banner (`#ephemeral-storage-banner`) | Switch to a standard window if persistent caching is needed; small models still run ephemerally |
| OPFS & Cache API unavailable (legacy browser) | Older browser lacking `navigator.storage.getDirectory` | `opfsOpens()` returns `false` without throwing; falls back to in-memory execution with `assessInMemoryModelFallback()` size warning | Use models within the recommended RAM ceiling (default 512 MiB, tighter on low-RAM devices) |

## Worker Lifecycle, Memory Placement & Fallback Priority

The inference runtime runs in a dedicated Web Worker (`src/runtime/worker.ts` + `src/runtime/worker/*`) isolated from the UI thread. Boot progress, model switching, memory placement, worker pool degradation, and tab teardown follow deterministic state transitions and fallback ladders.

### Worker State Transitions

```mermaid
stateDiagram-v2
  [*] --> cold
  cold --> pyodide: Boot Worker & load Pyodide
  pyodide --> kernels: Compile WASM SIMD / WebGPU kernels
  kernels --> model: Open OPFS/Cache checkpoint & place weights
  model --> ready: Initialize tokenizer & KV cache
  ready --> generating: start / generate turn
  generating --> ready: EOS / stop / abort
  ready --> switching: Select another model
  switching --> model: Reuse Pyodide + WASM + TokenizerBytesCache (planModelSwitchReuse)
  ready --> teardown: pagehide / beforeunload
  generating --> teardown: pagehide / beforeunload
  teardown --> [*]: GPU destroy → OPFS closeAllOpenSyncHandles → Worker terminate → BroadcastChannel close
```

- **Boot Phase Stepper (`src/page/remaining.ts`)**: `inferBootPhase()` maps worker status messages onto four ordered phases (`pyodide` → `kernels` → `model` → `ready`) rendered via `buildBootPhaseSteps()` / `renderBootPhaseStepperHtml()`.
- **Model-Switch Reuse (`src/runtime/worker/reuse.ts`)**: `planModelSwitchReuse()` keeps the Pyodide runtime, compiled WASM kernels, shared `WebAssembly.Memory` (when capacity fits), and bounded LRU `TokenizerBytesCache` across model switches while rebuilding model-specific weight buffers and KV caches.
- **Deterministic Teardown (`src/page/multitab-sync.ts`)**: `createPagehideCleanup()` executes idempotent, fault-isolated cleanup in strict order — GPU device/buffer release → OPFS `closeAllOpenSyncHandles()` → Worker termination → `BroadcastChannel` close — so a single failing step never leaks downstream resources.

### Memory Placement & Mobile Staging Caps

Placement decisions (`src/runtime/forward/alone.ts`, `src/runtime/forward/aloneplan.ts`, verified by `tests/unit/device-memory-placement-matrix.test.ts`) scale with `navigator.deviceMemory`:

| `deviceMemory` (GiB) | Dual-Copy (`both`) Ceiling (`room`) | Default Placement When Model Fits GPU | CPU→GPU Streaming Staging Window (`gpuOnlyFlowBytes`) |
|---|---|---|---|
| `<= 2` | `1.0 GiB` (`deviceMemory / 2`) | `gpu` (avoids dual CPU+GPU copy) | `16 MiB` (`FLOW_BYTES_MOBILE`) |
| `4` | `2.0 GiB` (`deviceMemory / 2`) | `gpu` for `> 2.0 GiB`; `both` when `<= 2.0 GiB` | `16 MiB` (`FLOW_BYTES_MOBILE`) |
| `8` or unspecified | `6.5 GiB` (`BOTH_ON_8`) | `both` up to `6.5 GiB`; `gpu` above | `32 MiB` (`FLOW_BYTES_MID` at `<= 8 GiB`) / `64 MiB` (`FLOW_BYTES_DEFAULT` above `8 GiB`) |

- **Peak RAM Savings (`measureGpuOnlyPeakRamSavings`)**: Streaming weights directly into GPU buffers under the `gpuOnlyFlowBytes` cap avoids holding a full CPU copy, reducing peak RAM by ~85% on 3B checkpoints and ~93% on 7B checkpoints.
- **Structured Turn Telemetry (`src/page/diagnostics.ts`)**: `InferenceMetricsHistory` records per-turn TTFT, decode tok/s, peak memory, and placement mode in a bounded ring buffer exportable as JSON.

### Fallback Priority Ladders

1. **Compute Backend Priority**: `WebGPU (f16 / f32)` → `WASM Relaxed SIMD` → `WASM SIMD` → `NumPy (Pyodide CPU fallback)`. When WebGPU is unavailable, blocked, or loses its device, execution falls back automatically without requiring a page reload.
2. **WASM Worker Pool Degradation (`src/runtime/worker/pool.ts`)**: When `SharedArrayBuffer` (`crossOriginIsolated`) is available, `spawnWorkerPoolWithDegradation()` walks `buildThreadDegradationLadder()` (`8 → 4 → 2 → 1`) with per-level retry and deterministic cleanup of partially spawned workers before degrading to single-threaded execution.
3. **Storage & Download Resilience (`src/page/offline.ts`, `src/page/persistence.ts`)**: `OPFS` → `Cache API` → in-memory fallback (with RAM ceiling check via `assessInMemoryModelFallback()`). Interrupted downloads auto-resume on `online` and `visibilitychange` via `DownloadAutoResumeController` unless cancelled or deferred by `saveData`.
4. **Unhandled Rejection Recovery (`src/page/support-report.ts`)**: `attachUnhandledRejectionRecovery()` classifies uncaught rejections (`memory` / `storage` / `network` / `gpu` / `unknown`), deduplicates rapid bursts, logs sanitized events to `errorRing`, and presents an accessible reload/dismiss toast (`showRecoveryToast`).
