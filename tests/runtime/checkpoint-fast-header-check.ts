// tests/runtime/checkpoint-fast-header-check.ts (T1309):
// O(1) startup checkpoint header & size verification (truncation detection without full-file hash).
import assert from "node:assert/strict";
import { type SliceableCheckpointFile, verifyCheckpointHeaderAndSize } from "../../src/runtime/kept/opfs.ts";

function makeVirtualHugeFile(
  totalSize: number,
  headBytes: Uint8Array,
  tailBytes: Uint8Array,
  options?: { failTail?: boolean },
): { file: SliceableCheckpointFile; totalBytesRead: () => number } {
  let readCount = 0;
  const file: SliceableCheckpointFile = {
    size: totalSize,
    slice(start = 0, end = totalSize) {
      const s = Math.max(0, start);
      const e = Math.min(totalSize, end);
      const len = Math.max(0, e - s);
      return {
        async arrayBuffer() {
          if (s >= totalSize - tailBytes.byteLength && options?.failTail) {
            throw new Error("simulated truncated tail read");
          }
          readCount += len;
          const out = new Uint8Array(len);
          if (s === 0) {
            out.set(headBytes.subarray(0, Math.min(len, headBytes.byteLength)), 0);
          } else if (e === totalSize) {
            out.set(tailBytes.subarray(0, Math.min(len, tailBytes.byteLength)), 0);
          }
          return out.buffer;
        },
      };
    },
  };
  return { file, totalBytesRead: () => readCount };
}

// 1. Valid 4 GiB GGUF checkpoint passes while reading <= 80 bytes (no full hash)
{
  const FOUR_GIB = 4 * 1024 * 1024 * 1024;
  const head = new Uint8Array(64);
  head.set(new TextEncoder().encode("GGUF"), 0);
  new DataView(head.buffer).setUint32(4, 3, true); // GGUF v3
  const tail = new Uint8Array(16).fill(0x5a);
  const { file, totalBytesRead } = makeVirtualHugeFile(FOUR_GIB, head, tail);

  const res = await verifyCheckpointHeaderAndSize(file, FOUR_GIB);
  assert.equal(res.ok, true);
  assert.equal(res.format, "gguf");
  assert.ok(totalBytesRead() <= 80, `expected O(1) read <= 80 bytes, got ${totalBytesRead()}`);
}

// 2. Valid safetensors checkpoint passes; corrupted header length > file.size fails
{
  const head = new Uint8Array(64);
  new DataView(head.buffer).setUint32(0, 128, true);
  head[8] = 0x7b; // '{'
  const tail = new Uint8Array(16).fill(1);
  const good = makeVirtualHugeFile(4096, head, tail);
  const resGood = await verifyCheckpointHeaderAndSize(good.file, 4096);
  assert.equal(resGood.ok, true);
  assert.equal(resGood.format, "safetensors");

  const badHead = new Uint8Array(64);
  new DataView(badHead.buffer).setUint32(0, 999_999, true); // exceeds 4096 - 8
  badHead[8] = 0x7b;
  const bad = makeVirtualHugeFile(4096, badHead, tail);
  const resBad = await verifyCheckpointHeaderAndSize(bad.file, 4096);
  assert.equal(resBad.ok, false);
  assert.ok(resBad.reason?.startsWith("header_length_exceeds_file"));
}

// 3. Truncated file size mismatch is caught immediately in 0 reads
{
  const head = new Uint8Array(64).fill(1);
  const tail = new Uint8Array(16).fill(1);
  const { file, totalBytesRead } = makeVirtualHugeFile(1024, head, tail);
  const res = await verifyCheckpointHeaderAndSize(file, 2048);
  assert.equal(res.ok, false);
  assert.ok(res.reason?.startsWith("size_mismatch"));
  assert.equal(totalBytesRead(), 0);
}

// 4. All-zero sparse/uninitialized header is rejected
{
  const head = new Uint8Array(64); // all zeros
  const tail = new Uint8Array(16).fill(1);
  const { file } = makeVirtualHugeFile(4096, head, tail);
  const res = await verifyCheckpointHeaderAndSize(file, 4096);
  assert.equal(res.ok, false);
  assert.equal(res.reason, "zero_filled_header");
}

// 5. Tail read failure (truncated backing store) is rejected
{
  const head = new Uint8Array(64);
  head.set(new TextEncoder().encode("ak42"), 0);
  const tail = new Uint8Array(16).fill(1);
  const { file } = makeVirtualHugeFile(4096, head, tail, { failTail: true });
  const res = await verifyCheckpointHeaderAndSize(file, 4096);
  assert.equal(res.ok, false);
  assert.equal(res.reason, "tail_read_failed");
}

console.log("checkpoint-fast-header-check: ok (O(1) GGUF/safetensors/llama2c size + header + tail checks)");
