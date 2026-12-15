// forward/expert-cache.ts (T840.1.2): Fixed-capacity Wasm linear memory LRU cache for OPFS-backed Sparse MoE experts.
// Reads only active Top-K experts synchronously via FileSystemSyncAccessHandle (Rows-compatible reader), keeping
// resident RAM bounded well below the 16 GiB Memory64 ceiling for 30B–60B MoE checkpoints.
import { align } from "./memory.ts";
import type { Room } from "./kinds.ts";

export type ExpertReader = (offset: number, bytes: number, to: number) => void;

export type ExpertSpan = {
  offset: number;
  bytes: number;
  scalesOffset: number;
  scalesBytes: number;
};

export type ExpertIndexEntry = {
  layer: number;
  expert: number;
  w1: ExpertSpan;
  w2: ExpertSpan;
  w3: ExpertSpan;
  b1?: ExpertSpan;
  b2?: ExpertSpan;
  b3?: ExpertSpan;
};

export type CachedExpertAddrs = {
  w1: number;
  w1Scales: number;
  w2: number;
  w2Scales: number;
  w3: number;
  w3Scales: number;
  b1?: number;
  b2?: number;
  b3?: number;
};

export type ExpertCacheStats = {
  hits: number;
  misses: number;
  evictions: number;
  prefetches: number;
  hitRate: number;
  resident: number;
  capacity: number;
  budgetBytes: number;
};

type SlotRecord = {
  slot: number;
  addrs: CachedExpertAddrs;
};

function entrySlotBytes(entry: ExpertIndexEntry): number {
  return (
    align(entry.w1.bytes) + align(entry.w1.scalesBytes) +
    align(entry.w2.bytes) + align(entry.w2.scalesBytes) +
    align(entry.w3.bytes) + align(entry.w3.scalesBytes) +
    (entry.b1 ? align(entry.b1.bytes) + align(entry.b1.scalesBytes) : 0) +
    (entry.b2 ? align(entry.b2.bytes) + align(entry.b2.scalesBytes) : 0) +
    (entry.b3 ? align(entry.b3.bytes) + align(entry.b3.scalesBytes) : 0)
  );
}

/** Fixed-capacity LRU cache of MoE experts paged synchronously from OPFS into Wasm linear memory. */
export class ExpertLruCache {
  private readonly ownerRoom: Room;
  private readonly experts: number;
  private readonly capacity: number;
  private readonly slotBytes: number;
  private readonly poolBase: number;
  private readonly reader: ExpertReader;
  private readonly index = new Map<number, ExpertIndexEntry>();
  private readonly resident = new Map<number, SlotRecord>();
  private readonly freeSlots: number[] = [];
  private readonly lastPicked = new Map<number, number[]>();
  private hits = 0;
  private misses = 0;
  private evictions = 0;
  private prefetches = 0;

  constructor(opts: {
    room: Room;
    reader: ExpertReader;
    experts: number;
    entries: readonly ExpertIndexEntry[];
    maxSlots: number;
  }) {
    if (opts.maxSlots < 1) throw new Error("ExpertLruCache requires maxSlots >= 1.");
    if (opts.entries.length === 0) throw new Error("ExpertLruCache requires at least one expert index entry.");
    this.ownerRoom = opts.room;
    this.experts = opts.experts;
    this.capacity = Math.min(opts.maxSlots, opts.entries.length);
    this.reader = opts.reader;

    let maxBytes = 0;
    for (const entry of opts.entries) {
      const key = entry.layer * this.experts + entry.expert;
      this.index.set(key, entry);
      const need = entrySlotBytes(entry);
      if (need > maxBytes) maxBytes = need;
    }
    this.slotBytes = align(maxBytes);
    this.poolBase = opts.room.alloc(this.capacity * this.slotBytes);
    for (let s = this.capacity - 1; s >= 0; s--) this.freeSlots.push(s);
  }

  isBackedBy(room: Room): boolean {
    return this.ownerRoom === room;
  }

  get(layer: number, expert: number): CachedExpertAddrs {
    const key = layer * this.experts + expert;
    const hit = this.resident.get(key);
    if (hit) {
      this.hits += 1;
      // Refresh LRU position (Map preserves insertion order; delete + set moves to MRU tail)
      this.resident.delete(key);
      this.resident.set(key, hit);
      return hit.addrs;
    }

    const entry = this.index.get(key);
    if (!entry) throw new Error(`Expert index has no entry for layer=${layer}, expert=${expert}.`);
    this.misses += 1;

    let slot: number;
    const popped = this.freeSlots.pop();
    if (popped !== undefined) {
      slot = popped;
    } else {
      const oldestKey = this.resident.keys().next().value;
      if (oldestKey === undefined) throw new Error("ExpertLruCache state corrupted: no free or resident slots.");
      const evicted = this.resident.get(oldestKey);
      if (!evicted) throw new Error("ExpertLruCache state corrupted: missing evicted slot.");
      this.resident.delete(oldestKey);
      this.evictions += 1;
      slot = evicted.slot;
    }

    let cursor = this.poolBase + slot * this.slotBytes;
    const loadSpan = (span: ExpertSpan): [number, number] => {
      const valAt = cursor;
      if (span.bytes > 0) this.reader(span.offset, span.bytes, valAt);
      cursor += align(span.bytes);
      const scaleAt = span.scalesBytes > 0 ? cursor : 0;
      if (span.scalesBytes > 0) this.reader(span.scalesOffset, span.scalesBytes, scaleAt);
      cursor += align(span.scalesBytes);
      return [valAt, scaleAt];
    };

    const [w1, w1Scales] = loadSpan(entry.w1);
    const [w2, w2Scales] = loadSpan(entry.w2);
    const [w3, w3Scales] = loadSpan(entry.w3);
    const b1 = entry.b1 ? loadSpan(entry.b1)[0] : 0;
    const b2 = entry.b2 ? loadSpan(entry.b2)[0] : 0;
    const b3 = entry.b3 ? loadSpan(entry.b3)[0] : 0;
    const addrs: CachedExpertAddrs = {
      w1, w1Scales, w2, w2Scales, w3, w3Scales,
      ...(b1 ? { b1 } : {}), ...(b2 ? { b2 } : {}), ...(b3 ? { b3 } : {}),
    };
    this.resident.set(key, { slot, addrs });
    return addrs;
  }

  /** T885.2.2: Record the active Top-K experts chosen for `layer` to guide next-layer prefetching. */
  recordPicked(layer: number, picked: ArrayLike<number>): void {
    const copy: number[] = [];
    for (let i = 0; i < picked.length; i++) copy.push(picked[i]);
    this.lastPicked.set(layer, copy);
  }

  /** T885.2.2: Return the last active experts for `layer` (used as hot-expert prefetch candidates). */
  hotExperts(layer: number): number[] {
    return this.lastPicked.get(layer) ?? [];
  }

  /** T878.2: Prefetch predicted hot experts for `layer` into the LRU cache without counting hits/misses. */
  prefetchLayer(layer: number, experts: readonly number[]): number {
    let loaded = 0;
    const limit = Math.min(experts.length, this.capacity);
    for (let i = 0; i < limit; i++) {
      const expert = experts[i];
      const key = layer * this.experts + expert;
      if (this.resident.has(key) || !this.index.has(key)) continue;
      const entry = this.index.get(key);
      if (!entry) continue;
      let slot: number;
      const popped = this.freeSlots.pop();
      if (popped !== undefined) {
        slot = popped;
      } else {
        const oldestKey = this.resident.keys().next().value;
        if (oldestKey === undefined) break;
        const evicted = this.resident.get(oldestKey);
        if (!evicted) break;
        this.resident.delete(oldestKey);
        this.evictions += 1;
        slot = evicted.slot;
      }
      let cursor = this.poolBase + slot * this.slotBytes;
      const loadSpan = (span: ExpertSpan): [number, number] => {
        const valAt = cursor;
        if (span.bytes > 0) this.reader(span.offset, span.bytes, valAt);
        cursor += align(span.bytes);
        const scaleAt = span.scalesBytes > 0 ? cursor : 0;
        if (span.scalesBytes > 0) this.reader(span.scalesOffset, span.scalesBytes, scaleAt);
        cursor += align(span.scalesBytes);
        return [valAt, scaleAt];
      };
      const [w1, w1Scales] = loadSpan(entry.w1);
      const [w2, w2Scales] = loadSpan(entry.w2);
      const [w3, w3Scales] = loadSpan(entry.w3);
      const b1 = entry.b1 ? loadSpan(entry.b1)[0] : 0;
      const b2 = entry.b2 ? loadSpan(entry.b2)[0] : 0;
      const b3 = entry.b3 ? loadSpan(entry.b3)[0] : 0;
      this.resident.set(key, {
        slot,
        addrs: {
          w1, w1Scales, w2, w2Scales, w3, w3Scales,
          ...(b1 ? { b1 } : {}), ...(b2 ? { b2 } : {}), ...(b3 ? { b3 } : {}),
        },
      });
      this.prefetches += 1;
      loaded += 1;
    }
    return loaded;
  }

  stats(): ExpertCacheStats {
    const total = this.hits + this.misses;
    return {
      hits: this.hits,
      misses: this.misses,
      evictions: this.evictions,
      prefetches: this.prefetches,
      hitRate: total > 0 ? this.hits / total : 0,
      resident: this.resident.size,
      capacity: this.capacity,
      budgetBytes: this.capacity * this.slotBytes,
    };
  }
}

/** T878.2: Compute recommended ExpertLruCache slot count bounded by memory budget, floored at topK. */
export function recommendExpertSlots(opts: {
  budgetBytes: number;
  slotBytes: number;
  totalExperts: number;
  topK: number;
}): number {
  const safeSlot = Math.max(1, align(opts.slotBytes));
  const affordable = Math.floor(Math.max(0, opts.budgetBytes) / safeSlot);
  const floor = Math.max(1, opts.topK);
  return Math.max(floor, Math.min(opts.totalExperts, affordable));
}
