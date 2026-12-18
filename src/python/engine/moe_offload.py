"""T3138.3.2: Sparse MoE + MLA OPFS streaming offload & active-expert prefetch planner/runtime.

Provides:
- ``MlaLatentKvSizer``: MLA compressed latent KV cache sizing vs GQA baseline and max-seq-len planning.
- ``LruExpertResidencyCache``: strict memory-budgeted LRU expert residency cache with pinning and telemetry.
- ``RouterPrefetchQueue``: router-predicted active-expert prefetch queue with deduplication and priority ordering.
- ``OpfsMoeOffloadRuntime``: integrated OPFS streaming offload runtime coordinating MLA KV sizing,
  LRU expert residency, router-predicted prefetching, and strict memory budget enforcement.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np

from engine.mla import MlaConfig

ExpertKey = tuple[int, int]  # (layer_idx, expert_idx)
KvDType = Literal["float32", "float16", "q8_0"]

_DTYPE_BYTES: Final[dict[str, float]] = {
    "float32": 4.0,
    "fp32": 4.0,
    "float16": 2.0,
    "fp16": 2.0,
    "q8_0": 34.0 / 32.0,
}

__all__ = [
    "ExpertKey",
    "ExpertResidencyEntry",
    "LruExpertResidencyCache",
    "MlaLatentKvReport",
    "MlaLatentKvSizer",
    "MoeOffloadPlan",
    "OpfsMoeOffloadRuntime",
    "PrefetchRequest",
    "RouterPrefetchQueue",
]


def _require_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _dtype_bytes(dtype: str) -> float:
    key = str(dtype).strip().lower()
    if key not in _DTYPE_BYTES:
        raise ValueError(f"Unsupported KV cache dtype {dtype!r}; expected one of {sorted(_DTYPE_BYTES)}")
    return _DTYPE_BYTES[key]


@dataclass(frozen=True)
class MlaLatentKvReport:
    """Memory sizing summary for MLA compressed latent KV cache vs standard GQA."""

    n_layers: int
    seq_len: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    dtype: str
    mla_bytes: int
    gqa_baseline_bytes: int
    bytes_saved: int
    compression_ratio: float


class MlaLatentKvSizer:
    """Computes MLA compressed latent KV cache footprint and max sequence capacity."""

    def __init__(
        self,
        n_layers: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        *,
        dtype: KvDType = "float16",
    ) -> None:
        self.n_layers = _require_int(n_layers, "n_layers", min_value=1)
        self.kv_lora_rank = _require_int(kv_lora_rank, "kv_lora_rank", min_value=1)
        self.qk_rope_head_dim = _require_int(qk_rope_head_dim, "qk_rope_head_dim", min_value=1)
        self.dtype = dtype
        self._elem_bytes = _dtype_bytes(dtype)
        self.slot_dim = self.kv_lora_rank + self.qk_rope_head_dim

    @classmethod
    def from_config(cls, cfg: MlaConfig, n_layers: int, *, dtype: KvDType = "float16") -> MlaLatentKvSizer:
        return cls(n_layers, cfg.kv_lora_rank, cfg.qk_rope_head_dim, dtype=dtype)

    def bytes_per_token(self) -> int:
        return int(round(self.n_layers * self.slot_dim * self._elem_bytes))

    def mla_bytes(self, seq_len: int) -> int:
        s = _require_int(seq_len, "seq_len", min_value=0)
        return int(round(self.n_layers * s * self.slot_dim * self._elem_bytes))

    def gqa_baseline_bytes(self, seq_len: int, n_kv_heads: int, head_dim: int) -> int:
        s = _require_int(seq_len, "seq_len", min_value=0)
        h = _require_int(n_kv_heads, "n_kv_heads", min_value=0)
        d = _require_int(head_dim, "head_dim", min_value=0)
        return int(round(self.n_layers * s * 2 * h * d * self._elem_bytes))

    def max_seq_len_for_budget(self, kv_budget_bytes: int) -> int:
        budget = _require_int(kv_budget_bytes, "kv_budget_bytes", min_value=0)
        per_tok = self.bytes_per_token()
        return budget // per_tok if per_tok > 0 else 0

    def report(self, seq_len: int, *, n_kv_heads: int = 0, head_dim: int = 0) -> MlaLatentKvReport:
        mla_b = self.mla_bytes(seq_len)
        gqa_b = self.gqa_baseline_bytes(seq_len, n_kv_heads, head_dim)
        saved = max(0, gqa_b - mla_b)
        ratio = (1.0 - (mla_b / float(gqa_b))) if gqa_b > 0 else 0.0
        return MlaLatentKvReport(
            n_layers=self.n_layers,
            seq_len=seq_len,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            dtype=self.dtype,
            mla_bytes=mla_b,
            gqa_baseline_bytes=gqa_b,
            bytes_saved=saved,
            compression_ratio=ratio,
        )


@dataclass
class ExpertResidencyEntry:
    layer_idx: int
    expert_idx: int
    size_bytes: int
    payload: Any
    pinned: bool = False
    hits: int = 0
    prefetched: bool = False


class LruExpertResidencyCache:
    """Memory-budgeted LRU residency cache for streamed MoE expert weights."""

    def __init__(self, budget_bytes: int) -> None:
        self.budget_bytes = _require_int(budget_bytes, "budget_bytes", min_value=1)
        self._entries: OrderedDict[ExpertKey, ExpertResidencyEntry] = OrderedDict()
        self._used_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.prefetch_hits: int = 0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    @property
    def available_bytes(self) -> int:
        return max(0, self.budget_bytes - self._used_bytes)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / float(total)) if total > 0 else 0.0

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def contains(self, layer_idx: int, expert_idx: int) -> bool:
        return (layer_idx, expert_idx) in self._entries

    def get(self, layer_idx: int, expert_idx: int, *, record_stats: bool = True) -> Any | None:
        key: ExpertKey = (_require_int(layer_idx, "layer_idx"), _require_int(expert_idx, "expert_idx"))
        entry = self._entries.get(key)
        if entry is None:
            if record_stats:
                self.misses += 1
            return None
        self._entries.move_to_end(key)
        if record_stats:
            self.hits += 1
            if entry.prefetched and entry.hits == 0:
                self.prefetch_hits += 1
            entry.hits += 1
        return entry.payload

    def evict_to_fit(self, needed_bytes: int) -> list[ExpertKey]:
        needed = _require_int(needed_bytes, "needed_bytes", min_value=0)
        if needed > self.budget_bytes:
            raise MemoryError(
                f"Expert size {needed} B exceeds total cache budget {self.budget_bytes} B"
            )
        evicted: list[ExpertKey] = []
        if self._used_bytes + needed <= self.budget_bytes:
            return evicted
        for key in list(self._entries.keys()):
            if self._used_bytes + needed <= self.budget_bytes:
                break
            entry = self._entries[key]
            if entry.pinned:
                continue
            del self._entries[key]
            self._used_bytes -= entry.size_bytes
            self.evictions += 1
            evicted.append(key)
        if self._used_bytes + needed > self.budget_bytes:
            raise MemoryError(
                f"Cannot fit {needed} B into cache budget {self.budget_bytes} B "
                f"(pinned/active usage {self._used_bytes} B)"
            )
        return evicted

    def put(
        self,
        layer_idx: int,
        expert_idx: int,
        payload: Any,
        size_bytes: int,
        *,
        pinned: bool = False,
        prefetched: bool = False,
    ) -> list[ExpertKey]:
        key: ExpertKey = (_require_int(layer_idx, "layer_idx"), _require_int(expert_idx, "expert_idx"))
        sz = _require_int(size_bytes, "size_bytes", min_value=1)
        if key in self._entries:
            old = self._entries.pop(key)
            self._used_bytes -= old.size_bytes
        evicted = self.evict_to_fit(sz)
        self._entries[key] = ExpertResidencyEntry(
            layer_idx=key[0],
            expert_idx=key[1],
            size_bytes=sz,
            payload=payload,
            pinned=pinned,
            prefetched=prefetched,
        )
        self._used_bytes += sz
        return evicted

    def remove(self, layer_idx: int, expert_idx: int) -> bool:
        key: ExpertKey = (layer_idx, expert_idx)
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        self._used_bytes -= entry.size_bytes
        return True

    def clear(self, *, keep_pinned: bool = False) -> None:
        if not keep_pinned:
            self._entries.clear()
            self._used_bytes = 0
            return
        for key in list(self._entries.keys()):
            if not self._entries[key].pinned:
                entry = self._entries.pop(key)
                self._used_bytes -= entry.size_bytes

    def resident_keys(self) -> list[ExpertKey]:
        return list(self._entries.keys())

    def telemetry(self) -> dict[str, Any]:
        return {
            "budget_bytes": self.budget_bytes,
            "used_bytes": self._used_bytes,
            "available_bytes": self.available_bytes,
            "resident_count": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate,
            "evictions": self.evictions,
            "prefetch_hits": self.prefetch_hits,
        }


@dataclass(frozen=True)
class PrefetchRequest:
    layer_idx: int
    expert_idx: int
    score: float
    estimated_bytes: int = 0


class RouterPrefetchQueue:
    """Router-predicted active-expert prefetch queue with score prioritization & deduplication."""

    def __init__(self, max_queue_size: int = 32) -> None:
        self.max_queue_size = _require_int(max_queue_size, "max_queue_size", min_value=1)
        self._queue: dict[ExpertKey, PrefetchRequest] = {}
        self.enqueued: int = 0
        self.skipped_resident: int = 0
        self.completed: int = 0
        self.dropped_overflow: int = 0

    def __len__(self) -> int:
        return len(self._queue)

    def predict_top_experts(
        self,
        router_logits: Sequence[float] | np.ndarray[Any, Any],
        top_k: int,
        *,
        prefetch_extra: int = 0,
    ) -> list[tuple[int, float]]:
        logits = np.asarray(router_logits, dtype=np.float32).reshape(-1)
        if logits.size == 0 or not bool(np.all(np.isfinite(logits))):
            raise ValueError("router_logits must be a non-empty finite 1D array")
        k = _require_int(top_k, "top_k", min_value=1)
        extra = _require_int(prefetch_extra, "prefetch_extra", min_value=0)
        count = min(int(logits.size), k + extra)
        shifted = logits - np.max(logits)
        probs = np.exp(shifted)
        probs /= np.sum(probs)
        order = np.argsort(-probs, kind="stable")[:count]
        return [(int(eid), float(probs[int(eid)])) for eid in order]

    def enqueue(
        self,
        layer_idx: int,
        expert_idx: int,
        score: float,
        *,
        estimated_bytes: int = 0,
        resident_keys: set[ExpertKey] | LruExpertResidencyCache | None = None,
    ) -> bool:
        key: ExpertKey = (_require_int(layer_idx, "layer_idx"), _require_int(expert_idx, "expert_idx"))
        if resident_keys is not None and key in resident_keys:
            self.skipped_resident += 1
            return False
        req = PrefetchRequest(
            layer_idx=key[0],
            expert_idx=key[1],
            score=float(score),
            estimated_bytes=_require_int(estimated_bytes, "estimated_bytes", min_value=0),
        )
        if key in self._queue:
            if req.score > self._queue[key].score:
                self._queue[key] = req
            return True
        if len(self._queue) >= self.max_queue_size:
            worst_key = min(self._queue, key=lambda k: self._queue[k].score)
            if req.score <= self._queue[worst_key].score:
                self.dropped_overflow += 1
                return False
            del self._queue[worst_key]
            self.dropped_overflow += 1
        self._queue[key] = req
        self.enqueued += 1
        return True

    def pop_next(self) -> PrefetchRequest | None:
        if not self._queue:
            return None
        best_key = max(self._queue, key=lambda k: self._queue[k].score)
        return self._queue.pop(best_key)

    def clear(self) -> None:
        self._queue.clear()


@dataclass(frozen=True)
class MoeOffloadPlan:
    total_budget_bytes: int
    mla_kv_bytes: int
    overhead_bytes: int
    expert_cache_budget_bytes: int
    expert_size_bytes: int
    max_resident_experts: int
    fits_active_topk: bool


class OpfsMoeOffloadRuntime:
    """Integrated Sparse MoE + MLA OPFS streaming offload and prefetch runtime."""

    def __init__(
        self,
        total_budget_bytes: int,
        *,
        mla_sizer: MlaLatentKvSizer | None = None,
        seq_len: int = 0,
        overhead_bytes: int = 0,
        max_queue_size: int = 32,
        loader: Callable[[int, int], tuple[Any, int]] | None = None,
    ) -> None:
        self.total_budget_bytes = _require_int(total_budget_bytes, "total_budget_bytes", min_value=1)
        self.overhead_bytes = _require_int(overhead_bytes, "overhead_bytes", min_value=0)
        self.mla_sizer = mla_sizer
        self.seq_len = _require_int(seq_len, "seq_len", min_value=0)
        self.mla_kv_bytes = mla_sizer.mla_bytes(self.seq_len) if mla_sizer is not None else 0
        expert_budget = self.total_budget_bytes - self.mla_kv_bytes - self.overhead_bytes
        if expert_budget <= 0:
            raise MemoryError(
                f"MLA KV ({self.mla_kv_bytes} B) + overhead ({self.overhead_bytes} B) "
                f"exceeds total budget ({self.total_budget_bytes} B)"
            )
        self.cache = LruExpertResidencyCache(expert_budget)
        self.prefetch_queue = RouterPrefetchQueue(max_queue_size=max_queue_size)
        self._loader = loader
        self.opfs_reads: int = 0
        self.opfs_bytes_read: int = 0

    def plan(self, expert_size_bytes: int, top_k: int = 1) -> MoeOffloadPlan:
        exp_sz = _require_int(expert_size_bytes, "expert_size_bytes", min_value=1)
        k = _require_int(top_k, "top_k", min_value=1)
        max_res = self.cache.budget_bytes // exp_sz
        return MoeOffloadPlan(
            total_budget_bytes=self.total_budget_bytes,
            mla_kv_bytes=self.mla_kv_bytes,
            overhead_bytes=self.overhead_bytes,
            expert_cache_budget_bytes=self.cache.budget_bytes,
            expert_size_bytes=exp_sz,
            max_resident_experts=max_res,
            fits_active_topk=max_res >= k,
        )

    def predict_and_enqueue(
        self,
        layer_idx: int,
        router_logits: Sequence[float] | np.ndarray[Any, Any],
        top_k: int,
        *,
        prefetch_extra: int = 1,
        estimated_expert_bytes: int = 0,
    ) -> list[tuple[int, float]]:
        predicted = self.prefetch_queue.predict_top_experts(
            router_logits, top_k, prefetch_extra=prefetch_extra
        )
        for expert_idx, score in predicted:
            self.prefetch_queue.enqueue(
                layer_idx,
                expert_idx,
                score,
                estimated_bytes=estimated_expert_bytes,
                resident_keys=self.cache,
            )
        return predicted

    def drain_prefetch(self, max_items: int | None = None) -> list[ExpertKey]:
        """Materialize queued experts from OPFS into the LRU cache within budget."""
        if self._loader is None:
            raise RuntimeError("No OPFS expert loader configured on OpfsMoeOffloadRuntime")
        limit = _require_int(max_items, "max_items", min_value=0) if max_items is not None else len(self.prefetch_queue)
        loaded: list[ExpertKey] = []
        while len(loaded) < limit:
            req = self.prefetch_queue.pop_next()
            if req is None:
                break
            if self.cache.contains(req.layer_idx, req.expert_idx):
                continue
            payload, size_bytes = self._loader(req.layer_idx, req.expert_idx)
            self.opfs_reads += 1
            self.opfs_bytes_read += int(size_bytes)
            self.cache.put(req.layer_idx, req.expert_idx, payload, int(size_bytes), prefetched=True)
            self.prefetch_queue.completed += 1
            loaded.append((req.layer_idx, req.expert_idx))
        return loaded

    def acquire_expert(self, layer_idx: int, expert_idx: int) -> Any:
        """Return resident expert payload, streaming from OPFS on cache miss."""
        cached = self.cache.get(layer_idx, expert_idx, record_stats=True)
        if cached is not None:
            return cached
        if self._loader is None:
            raise RuntimeError("No OPFS expert loader configured on OpfsMoeOffloadRuntime")
        payload, size_bytes = self._loader(layer_idx, expert_idx)
        self.opfs_reads += 1
        self.opfs_bytes_read += int(size_bytes)
        self.cache.put(layer_idx, expert_idx, payload, int(size_bytes), prefetched=False)
        return payload

    def total_resident_bytes(self) -> int:
        return self.mla_kv_bytes + self.overhead_bytes + self.cache.used_bytes

    def telemetry(self) -> dict[str, Any]:
        return {
            "total_budget_bytes": self.total_budget_bytes,
            "total_resident_bytes": self.total_resident_bytes(),
            "mla_kv_bytes": self.mla_kv_bytes,
            "overhead_bytes": self.overhead_bytes,
            "opfs_reads": self.opfs_reads,
            "opfs_bytes_read": self.opfs_bytes_read,
            "cache": self.cache.telemetry(),
            "prefetch_queue": {
                "pending": len(self.prefetch_queue),
                "enqueued": self.prefetch_queue.enqueued,
                "completed": self.prefetch_queue.completed,
                "skipped_resident": self.prefetch_queue.skipped_resident,
                "dropped_overflow": self.prefetch_queue.dropped_overflow,
            },
        }
