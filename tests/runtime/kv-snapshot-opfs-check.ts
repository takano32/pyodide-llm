// tests/runtime/kv-snapshot-opfs-check.ts (T910.3.3): E2E verification of OPFS KV snapshot
// save -> restore -> exact generation parity, automatic invalidation & deletion on model/tokenizer
// update, and measured TTFT speedup on a fixed system-prompt workload.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import {
  KV_SNAPSHOT_FOLDER,
  KvSnapshotStore,
  parseKvSnapshotHeader,
  type OpfsDirectoryLike,
  type OpfsFileLike,
} from "../../src/runtime/worker/kv-snapshot.ts";

class MemoryOpfsFile implements OpfsFileLike {
  readonly kind = "file";
  readonly name: string;
  #data = new Uint8Array(0);
  readonly #useSync: boolean;

  constructor(name: string, useSync: boolean) {
    this.name = name;
    this.#useSync = useSync;
  }

  async getFile() {
    const copy = this.#data.slice();
    return {
      size: copy.byteLength,
      async arrayBuffer() {
        return copy.buffer;
      },
    };
  }

  async createWritable() {
    const setData = (next: Uint8Array) => {
      this.#data = next.slice();
    };
    let staged = new Uint8Array(0);
    return {
      async write(data: Uint8Array) {
        staged = data.slice();
      },
      async close() {
        setData(staged);
      },
    };
  }

  createSyncAccessHandle = undefined as OpfsFileLike["createSyncAccessHandle"];

  enableSyncAccess() {
    if (!this.#useSync) return;
    const getData = () => this.#data;
    const setData = (next: Uint8Array) => {
      this.#data = next;
    };
    this.createSyncAccessHandle = async () => ({
      write(bytes: Uint8Array, options: { at: number }) {
        const end = options.at + bytes.byteLength;
        const cur = getData();
        const next = end > cur.byteLength ? new Uint8Array(end) : cur.slice();
        next.set(cur.subarray(0, Math.min(cur.byteLength, next.byteLength)), 0);
        next.set(bytes, options.at);
        setData(next);
        return bytes.byteLength;
      },
      read(bytes: Uint8Array, options: { at: number }) {
        const cur = getData();
        const slice = cur.subarray(options.at, options.at + bytes.byteLength);
        bytes.set(slice, 0);
        return slice.byteLength;
      },
      truncate(size: number) {
        const cur = getData();
        setData(cur.slice(0, size));
      },
      flush() {},
      close() {},
      getSize() {
        return getData().byteLength;
      },
    });
  }
}

class MemoryOpfsDir implements OpfsDirectoryLike {
  readonly #dirs = new Map<string, MemoryOpfsDir>();
  readonly #files = new Map<string, MemoryOpfsFile>();
  readonly #useSync: boolean;

  constructor(useSync = true) {
    this.#useSync = useSync;
  }

  async getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<OpfsDirectoryLike> {
    let dir = this.#dirs.get(name);
    if (!dir) {
      if (!options?.create) throw new Error(`NotFoundError: ${name}`);
      dir = new MemoryOpfsDir(this.#useSync);
      this.#dirs.set(name, dir);
    }
    return dir;
  }

  async getFileHandle(name: string, options?: { create?: boolean }): Promise<OpfsFileLike> {
    let file = this.#files.get(name);
    if (!file) {
      if (!options?.create) throw new Error(`NotFoundError: ${name}`);
      file = new MemoryOpfsFile(name, this.#useSync);
      file.enableSyncAccess();
      this.#files.set(name, file);
    }
    return file;
  }

  async removeEntry(name: string): Promise<void> {
    if (!this.#files.delete(name) && !this.#dirs.delete(name)) {
      throw new Error(`NotFoundError: ${name}`);
    }
  }

  async *keys(): AsyncIterableIterator<string> {
    for (const key of this.#files.keys()) yield key;
  }
}

type PythonE2ePayload = {
  snapshot_b64: string;
  prefix_hash: string;
  n_tokens: number;
  full_output: string;
  cold_ttft_ms: number;
  warm_ttft_ms: number;
  ttft_speedup: number;
  prefix_reused_tokens: number;
};

function runPythonExportAndBenchmark(): PythonE2ePayload {
  const script = `
import base64, json, sys, time
sys.path.insert(0, "src/python")
sys.path.insert(0, "tests")
from conftest import pack_checkpoint, pack_tokenizer, synthetic_weights, tiny_vocab
from engine.kv_cache import compute_prefix_hash
from llm import Llama

config, weights = synthetic_weights(dim=64, hidden_dim=128, n_layers=4, n_heads=4, n_kv_heads=2, vocab_size=320, seq_len=160)
ckpt = pack_checkpoint(config, weights)
tok = pack_tokenizer(tiny_vocab(config["vocab_size"]))

system_prompt = [5 + (i % 40) for i in range(96)]
user_turn = [50, 51, 52, 53]
full_prompt = system_prompt + user_turn

# 1. Cold full prefill baseline
m_cold = Llama(ckpt, tok)
full_out = "".join(m_cold.generate(full_prompt, steps=110, seed=42, temperature=0.0, echo=False, prefix_cache=False))
cold_ttft_ms = m_cold.stats["first_token_seconds"] * 1000.0

# 2. Export fixed system prompt KV snapshot
m_src = Llama(ckpt, tok)
list(m_src.generate(system_prompt, steps=len(system_prompt) + 2, seed=1, temperature=0.0, echo=False))
prefix_len = 1 + len(system_prompt)
blob = m_src.export_kv_snapshot(model_version="v1.0.0", tokenizer_hash="tok_v1", mode="fp32", n_tokens=prefix_len)
prefix_hash = compute_prefix_hash(m_src._kv_tokens[:prefix_len])

# 3. Restore snapshot into fresh model and benchmark warm TTFT
m_warm = Llama(ckpt, tok)
m_warm.load_kv_snapshot(blob, expected_model_version="v1.0.0", expected_tokenizer_hash="tok_v1")
warm_out = "".join(m_warm.generate(full_prompt, steps=110, seed=42, temperature=0.0, echo=False))
warm_ttft_ms = m_warm.stats["first_token_seconds"] * 1000.0
assert warm_out == full_out, f"mismatch: {warm_out!r} != {full_out!r}"

print(json.dumps({
    "snapshot_b64": base64.b64encode(blob).decode("ascii"),
    "prefix_hash": prefix_hash,
    "n_tokens": prefix_len,
    "full_output": full_out,
    "cold_ttft_ms": cold_ttft_ms,
    "warm_ttft_ms": warm_ttft_ms,
    "ttft_speedup": cold_ttft_ms / max(warm_ttft_ms, 1e-6),
    "prefix_reused_tokens": m_warm.stats["prefix_reused_tokens"],
}))
`;
  const raw = execFileSync("python3", ["-c", script], {
    cwd: resolve(process.cwd()),
    encoding: "utf-8",
  });
  return JSON.parse(raw.trim());
}

function verifyRestoredBytesInPython(bytes: Uint8Array, expectedOutput: string): number {
  const script = `
import base64, json, sys
sys.path.insert(0, "src/python")
sys.path.insert(0, "tests")
from conftest import pack_checkpoint, pack_tokenizer, synthetic_weights, tiny_vocab
from llm import Llama

raw = base64.b64decode(sys.stdin.read().strip())
config, weights = synthetic_weights(dim=64, hidden_dim=128, n_layers=4, n_heads=4, n_kv_heads=2, vocab_size=320, seq_len=160)
ckpt = pack_checkpoint(config, weights)
tok = pack_tokenizer(tiny_vocab(config["vocab_size"]))
system_prompt = [5 + (i % 40) for i in range(96)]
full_prompt = system_prompt + [50, 51, 52, 53]

m = Llama(ckpt, tok)
m.load_kv_snapshot(raw, expected_model_version="v1.0.0", expected_tokenizer_hash="tok_v1")
out = "".join(m.generate(full_prompt, steps=110, seed=42, temperature=0.0, echo=False))
print(json.dumps({"out": out, "reused": m.stats["prefix_reused_tokens"]}))
`;
  const raw = execFileSync("python3", ["-c", script], {
    cwd: resolve(process.cwd()),
    encoding: "utf-8",
    input: Buffer.from(bytes).toString("base64"),
  });
  const parsed: { out: string; reused: number } = JSON.parse(raw.trim());
  assert.equal(parsed.out, expectedOutput, "OPFS-restored generation output must match full prefill");
  return parsed.reused;
}

async function main() {
  const py = runPythonExportAndBenchmark();
  const snapshotBytes = new Uint8Array(Buffer.from(py.snapshot_b64, "base64"));

  const header = parseKvSnapshotHeader(snapshotBytes);
  assert.ok(header, "PKVS header must parse");
  assert.equal(header.model_version, "v1.0.0");
  assert.equal(header.tokenizer_hash, "tok_v1");
  assert.equal(header.prefix_hash, py.prefix_hash);
  assert.equal(header.n_tokens, py.n_tokens);

  // Verify both OPFS SyncAccessHandle (Worker) and WritableStream backends
  for (const useSync of [true, false]) {
    const root = new MemoryOpfsDir(useSync);
    const store = new KvSnapshotStore(async () => root);

    // 1. Save to OPFS and verify metadata
    const saved = await store.save("gemma-4-e2b", snapshotBytes);
    assert.equal(saved.prefixHash, py.prefix_hash);
    assert.equal(saved.nTokens, py.n_tokens);
    assert.equal(saved.bytes, snapshotBytes.byteLength);

    // 2. Load from OPFS and verify round-trip Python restore + exact generation parity
    const loaded = await store.load("gemma-4-e2b", py.prefix_hash, {
      modelVersion: "v1.0.0",
      tokenizerHash: "tok_v1",
    });
    assert.ok(loaded, "valid snapshot must load from OPFS");
    assert.equal(loaded.byteLength, snapshotBytes.byteLength);
    const reused = verifyRestoredBytesInPython(loaded, py.full_output);
    assert.equal(reused, py.n_tokens);

    // 3. Auto-invalidation & deletion on model_version update during load()
    const staleOnModel = await store.load("gemma-4-e2b", py.prefix_hash, {
      modelVersion: "v2.0.0",
      tokenizerHash: "tok_v1",
    });
    assert.equal(staleOnModel, null, "stale model_version snapshot must be rejected");
    assert.equal((await store.list("gemma-4-e2b")).length, 0, "stale snapshot must be auto-deleted on load()");

    // 4. Bulk invalidateStale() on tokenizer_hash update
    await store.save("gemma-4-e2b", snapshotBytes);
    assert.equal((await store.list("gemma-4-e2b")).length, 1);
    const deleted = await store.invalidateStale("gemma-4-e2b", {
      modelVersion: "v1.0.0",
      tokenizerHash: "tok_v2",
    });
    assert.equal(deleted.length, 1, "invalidateStale must remove tokenizer-mismatched snapshot");
    assert.equal((await store.list("gemma-4-e2b")).length, 0);
  }

  // 5. Verify TTFT speedup on fixed system prompt (96 tokens cached -> only 4 new tokens prefilled)
  assert.equal(py.prefix_reused_tokens, py.n_tokens);
  assert.ok(
    py.warm_ttft_ms < py.cold_ttft_ms && py.ttft_speedup >= 3.0,
    `expected >=3x TTFT speedup, got cold=${py.cold_ttft_ms.toFixed(2)}ms warm=${py.warm_ttft_ms.toFixed(2)}ms (${py.ttft_speedup.toFixed(2)}x)`,
  );

  console.log(
    `kv-snapshot-opfs-check: ok (folder=${KV_SNAPSHOT_FOLDER}, n_tokens=${py.n_tokens}, bytes=${snapshotBytes.byteLength}, cold_ttft=${py.cold_ttft_ms.toFixed(2)}ms, warm_ttft=${py.warm_ttft_ms.toFixed(2)}ms, speedup=${py.ttft_speedup.toFixed(2)}x)`,
  );
}

await main();
