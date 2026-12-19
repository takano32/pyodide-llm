"""T3160.2.1: Consolidated pure memory-budget, OPFS eviction, and MoE active-expert prefetch planner.

Unifies the pure planning, sizing, pressure-check, LRU eviction, resume-validation,
and MoE active-expert OPFS prefetch scheduling logic mirrored by:
- ``src/runtime/forward/memory.ts`` (and ``memory-policy.ts``)
- ``src/runtime/kept/opfs.ts`` (and ``opfs-plan.ts``)

Strictly stdlib-only and side-effect free (no I/O, no subprocess calls).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

__all__ = [
    "CONTROL_BYTES",
    "DEFAULT_OPFS_HEADROOM_BYTES",
    "KV_Q8_HIGH_FP16_BYTES",
    "KV_Q8_LONG_CONTEXT_SEQ_LEN",
    "KV_Q8_LOW_DEVICE_MEMORY_GIB",
    "KV_Q8_LOW_MAX_BUFFER_BYTES",
    "PAGES_32",
    "PAGES_64",
    "PAGE_BYTES",
    "RESUME_MAX_AGE_MS",
    "WASM32_HEAP_LIMIT_2G",
    "WASM32_HEAP_LIMIT_4G",
    "WASM32_SAFETY_HEADROOM",
    "WASM64_HEAP_LIMIT",
    "WASM64_MIN_OS_RESERVE",
    "WASM64_RAM_CRITICAL_RATIO",
    "WASM64_RAM_WARN_RATIO",
    "CheckpointFormat",
    "EvictionCandidate",
    "EvictionPlan",
    "ExpertCacheTelemetry",
    "ExpertSlabKey",
    "ExpertSlabSpec",
    "HybridKvMemoryBreakdown",
    "KvCacheMode",
    "KvQ8Decision",
    "KvQ8Thresholds",
    "MemoryGrowFallbackPlan",
    "MemoryLeakSnapshot",
    "MemoryLeakTracker",
    "MemoryResourceKind",
    "MoEActiveExpertOpfsPlanner",
    "OpfsQuotaEstimate",
    "PrefetchQueueItem",
    "PrefetchSchedule",
    "Wasm32FitResult",
    "Wasm32FitStatus",
    "Wasm64PressureLevel",
    "Wasm64PressureResult",
    "align_bytes",
    "automatic_dtype",
    "check_wasm32_heap_fit",
    "check_wasm64_memory_pressure",
    "classify_checkpoint_header",
    "estimate_opfs_space",
    "format_bytes_human",
    "hybrid_kv_memory_bytes",
    "kv_bytes_for_mode",
    "moe_offload_resident_bytes",
    "needs_wide",
    "past_wide",
    "plan_memory_grow_fallback",
    "predict_active_experts",
    "select_lru_evictions",
    "should_use_kv_q8_0",
    "validate_partial_progress",
]

PAGE_BYTES: Final[int] = 65536
PAGES_32: Final[int] = 65536
PAGES_64: Final[int] = 262144
CONTROL_BYTES: Final[int] = 8192

WASM32_HEAP_LIMIT_2G: Final[int] = 2 * 1024 * 1024 * 1024
WASM32_HEAP_LIMIT_4G: Final[int] = PAGES_32 * PAGE_BYTES
WASM32_SAFETY_HEADROOM: Final[int] = 128 * 1024 * 1024

WASM64_HEAP_LIMIT: Final[int] = PAGES_64 * PAGE_BYTES
WASM64_RAM_WARN_RATIO: Final[float] = 0.65
WASM64_RAM_CRITICAL_RATIO: Final[float] = 0.85
WASM64_MIN_OS_RESERVE: Final[int] = 1536 * 1024 * 1024

KV_Q8_LOW_MAX_BUFFER_BYTES: Final[int] = 1024 * 1024 * 1024
KV_Q8_LOW_DEVICE_MEMORY_GIB: Final[float] = 4.0
KV_Q8_LONG_CONTEXT_SEQ_LEN: Final[int] = 4096
KV_Q8_HIGH_FP16_BYTES: Final[int] = 128 * 1024 * 1024

DEFAULT_OPFS_HEADROOM_BYTES: Final[int] = 64 * 1024 * 1024
RESUME_MAX_AGE_MS: Final[int] = 30 * 24 * 60 * 60 * 1000

KvCacheMode = Literal["fp32", "fp16", "q8_0"]
MemoryResourceKind = Literal["wasm", "sab", "gpu"]
Wasm32FitStatus = Literal["ok", "near_limit", "exceeds_limit"]
Wasm64PressureLevel = Literal["safe", "warn", "critical", "exceeds_limit"]
CheckpointFormat = Literal["llama2c", "gguf", "safetensors", "raw"]
ExpertSlabKey = tuple[int, int]  # (layer_idx, expert_idx)


def _require_non_neg_int(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be int, got bool")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _require_pos_int(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be int, got bool")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def _format_gib(num_bytes: float) -> str:
    return f"{num_bytes / float(1024**3):.2f}"


def _format_mib(num_bytes: float) -> int:
    return max(0, round(num_bytes / float(1024**2)))


def align_bytes(n: int, to: int = 64) -> int:
    """Round byte count ``n`` up to the nearest multiple of ``to``."""
    _require_non_neg_int(n, "n")
    _require_pos_int(to, "to")
    return ((n + to - 1) // to) * to


def needs_wide(size: int, after: int) -> bool:
    """Return True if control + checkpoint + forward footprint exceeds 32-bit WASM (4 GiB)."""
    if size < 0 or after < 0:
        return True
    return CONTROL_BYTES + size + after > PAGES_32 * PAGE_BYTES


def past_wide(size: int, after: int) -> bool:
    """Return True if control + checkpoint + forward footprint exceeds 64-bit WASM (16 GiB)."""
    if size < 0 or after < 0:
        return True
    return CONTROL_BYTES + size + after > PAGES_64 * PAGE_BYTES


def automatic_dtype(int8_bytes: int, after_bytes: int, wide: bool) -> Literal["int8", "int6"]:
    """Pick default quantized dtype matching ``memory.ts`` ``automaticDtype``."""
    return "int8" if (wide or not needs_wide(int8_bytes, after_bytes)) else "int6"


def moe_offload_resident_bytes(total_bytes: int, expert_bytes: int, cache_budget_bytes: int) -> int:
    """Resident Wasm RAM bytes when inactive MoE experts stay on OPFS and active experts use an LRU cache."""
    clamped_expert = max(0, min(expert_bytes, total_bytes))
    return max(0, total_bytes - clamped_expert) + max(0, cache_budget_bytes)


@dataclass(frozen=True)
class MemoryGrowFallbackPlan:
    current_threads: int
    next_threads: int
    can_reduce_threads: bool
    current_mib: float
    requested_mib: float
    exceeds_maximum: bool
    notice: str


def plan_memory_grow_fallback(
    *,
    current_threads: int,
    current_pages: int,
    requested_pages: int,
    max_pages: int | None = None,
    wide: bool = False,
) -> MemoryGrowFallbackPlan:
    """Compute safe thread-count reduction and diagnostic message on WebAssembly.Memory.grow OOM."""
    cur_threads = max(1, int(current_threads))
    can_reduce = cur_threads > 1
    next_threads = max(1, cur_threads // 2) if can_reduce else 1
    current_mib = round(((current_pages * PAGE_BYTES) / float(1024 * 1024)) * 10.0) / 10.0
    requested_mib = round(((requested_pages * PAGE_BYTES) / float(1024 * 1024)) * 10.0) / 10.0
    exceeds_max = max_pages is not None and (current_pages + requested_pages > max_pages)
    mode = "wasm64" if wide else "wasm32"
    action = (
        f"reducing helper threads {cur_threads} -> {next_threads}"
        if can_reduce
        else "running single-threaded; close other tabs or choose a smaller model/context"
    )
    notice = (
        f"WebAssembly memory.grow ({mode}) failed at {current_mib} MiB "
        f"(+{requested_mib} MiB requested): {action}."
    )
    return MemoryGrowFallbackPlan(
        current_threads=cur_threads,
        next_threads=next_threads,
        can_reduce_threads=can_reduce,
        current_mib=current_mib,
        requested_mib=requested_mib,
        exceeds_maximum=exceeds_max,
        notice=notice,
    )


@dataclass(frozen=True)
class KvQ8Thresholds:
    low_max_buffer_bytes: int = KV_Q8_LOW_MAX_BUFFER_BYTES
    low_device_memory_gib: float = KV_Q8_LOW_DEVICE_MEMORY_GIB
    long_context_seq_len: int = KV_Q8_LONG_CONTEXT_SEQ_LEN
    high_fp16_kv_bytes: int = KV_Q8_HIGH_FP16_BYTES


@dataclass(frozen=True)
class KvQ8Decision:
    use_q8: bool
    mode: KvCacheMode
    reason: str
    fp16_bytes: int
    q8_bytes: int
    saved_bytes: int


def kv_bytes_for_mode(
    n_layers: int,
    n_kv_heads: int,
    head_size: int,
    seq_len: int,
    mode: KvCacheMode,
) -> int:
    """Exact K+V bytes for a model configuration under FP32, FP16, or block-32 Q8_0."""
    _require_non_neg_int(n_layers, "n_layers")
    _require_non_neg_int(n_kv_heads, "n_kv_heads")
    _require_non_neg_int(head_size, "head_size")
    _require_non_neg_int(seq_len, "seq_len")
    if mode == "fp32":
        per_vec = head_size * 4
    elif mode == "fp16":
        per_vec = head_size * 2
    else:
        per_vec = math.ceil(head_size / 32) * 34
    return 2 * n_layers * n_kv_heads * seq_len * per_vec


@dataclass(frozen=True)
class HybridKvMemoryBreakdown:
    total_layers: int
    attending_layers: int
    constant_memory_layers: int
    kv_bytes: int
    kv_bytes_per_token: int
    recurrent_state_bytes: int
    total_bytes: int


def hybrid_kv_memory_bytes(
    *,
    layer_kinds: Sequence[str],
    n_kv_heads: int,
    head_size: int,
    seq_len: int,
    mode: KvCacheMode,
    layer_windows: Sequence[int] | None = None,
    recurrent_state_bytes: int = 0,
) -> HybridKvMemoryBreakdown:
    """Exact KV cache + O(1) recurrent state bytes for hybrid Attention + RNN/SSM/Conv models."""
    _require_non_neg_int(n_kv_heads, "n_kv_heads")
    _require_non_neg_int(head_size, "head_size")
    _require_non_neg_int(seq_len, "seq_len")
    _require_non_neg_int(recurrent_state_bytes, "recurrent_state_bytes")
    if layer_windows is not None and len(layer_windows) != len(layer_kinds):
        raise ValueError("layer_windows length must match layer_kinds")

    if mode == "fp32":
        per_vec = head_size * 4
    elif mode == "fp16":
        per_vec = head_size * 2
    else:
        per_vec = math.ceil(head_size / 32) * 34 if head_size > 0 else 0

    bytes_per_layer_token = 2 * n_kv_heads * per_vec
    attending_layers = 0
    constant_memory_layers = 0
    kv_total = 0
    unbounded_attending = 0

    for idx, kind in enumerate(layer_kinds):
        if kind == "attention":
            attending_layers += 1
            win = layer_windows[idx] if layer_windows is not None else 0
            if win < 0:
                raise ValueError(f"invalid window ({win}) at layer {idx}")
            effective_len = min(seq_len, win) if win > 0 else seq_len
            if win == 0:
                unbounded_attending += 1
            kv_total += bytes_per_layer_token * effective_len
        else:
            constant_memory_layers += 1

    return HybridKvMemoryBreakdown(
        total_layers=len(layer_kinds),
        attending_layers=attending_layers,
        constant_memory_layers=constant_memory_layers,
        kv_bytes=kv_total,
        kv_bytes_per_token=unbounded_attending * bytes_per_layer_token,
        recurrent_state_bytes=recurrent_state_bytes,
        total_bytes=kv_total + recurrent_state_bytes,
    )


def should_use_kv_q8_0(
    *,
    n_layers: int,
    n_kv_heads: int,
    head_size: int,
    seq_len: int,
    max_buffer_size: int | None = None,
    device_memory_gib: float | None = None,
    force_kv_mode: KvCacheMode | None = None,
    thresholds: KvQ8Thresholds | None = None,
) -> KvQ8Decision:
    """Decide whether to enable block-32 Q8_0 KV cache on low-memory devices or long contexts."""
    fp16_bytes = kv_bytes_for_mode(n_layers, n_kv_heads, head_size, seq_len, "fp16")
    q8_bytes = kv_bytes_for_mode(n_layers, n_kv_heads, head_size, seq_len, "q8_0")
    saved_bytes = max(0, fp16_bytes - q8_bytes)

    if force_kv_mode == "q8_0":
        return KvQ8Decision(True, "q8_0", "forced-q8_0", fp16_bytes, q8_bytes, saved_bytes)
    if force_kv_mode in ("fp16", "fp32"):
        return KvQ8Decision(False, force_kv_mode, f"forced-{force_kv_mode}", fp16_bytes, q8_bytes, saved_bytes)

    cfg = thresholds if thresholds is not None else KvQ8Thresholds()
    if head_size < 32 or head_size % 32 != 0:
        return KvQ8Decision(
            False, "fp16", f"head-size-not-block32 ({head_size})", fp16_bytes, q8_bytes, saved_bytes
        )
    if max_buffer_size is not None and max_buffer_size > 0 and max_buffer_size < cfg.low_max_buffer_bytes:
        reason = (
            f"low-max-buffer ({_format_mib(max_buffer_size)} MiB < "
            f"{_format_mib(cfg.low_max_buffer_bytes)} MiB)"
        )
        return KvQ8Decision(True, "q8_0", reason, fp16_bytes, q8_bytes, saved_bytes)
    if (
        device_memory_gib is not None
        and math.isfinite(device_memory_gib)
        and device_memory_gib > 0
        and device_memory_gib <= cfg.low_device_memory_gib
    ):
        reason = f"low-device-memory ({device_memory_gib} GiB <= {cfg.low_device_memory_gib} GiB)"
        return KvQ8Decision(True, "q8_0", reason, fp16_bytes, q8_bytes, saved_bytes)
    if seq_len >= cfg.long_context_seq_len:
        reason = f"long-context ({seq_len} >= {cfg.long_context_seq_len})"
        return KvQ8Decision(True, "q8_0", reason, fp16_bytes, q8_bytes, saved_bytes)
    if fp16_bytes >= cfg.high_fp16_kv_bytes:
        reason = (
            f"high-kv-footprint ({_format_mib(fp16_bytes)} MiB >= "
            f"{_format_mib(cfg.high_fp16_kv_bytes)} MiB)"
        )
        return KvQ8Decision(True, "q8_0", reason, fp16_bytes, q8_bytes, saved_bytes)
    return KvQ8Decision(False, "fp16", "within-fp16-budget", fp16_bytes, q8_bytes, saved_bytes)


@dataclass(frozen=True)
class Wasm32FitResult:
    status: Wasm32FitStatus
    fits: bool
    required_bytes: int
    limit_bytes: int
    remaining_bytes: int
    headroom_bytes: int
    message: str | None


def check_wasm32_heap_fit(
    size: int,
    after: int,
    *,
    limit_bytes: int = WASM32_HEAP_LIMIT_4G,
    headroom_bytes: int = WASM32_SAFETY_HEADROOM,
    has_memory64: bool = False,
    shared: bool = False,
) -> Wasm32FitResult:
    """Pre-flight 32-bit WASM heap fit check against 2 GiB / 4 GiB ceilings."""
    _require_non_neg_int(size, "size")
    _require_non_neg_int(after, "after")
    _require_pos_int(limit_bytes, "limit_bytes")
    _require_non_neg_int(headroom_bytes, "headroom_bytes")

    base_bytes = CONTROL_BYTES if shared else 64
    required_bytes = base_bytes + size + after
    remaining_bytes = limit_bytes - required_bytes

    if required_bytes > limit_bytes:
        hint = (
            "Use a 64-bit WebAssembly memory or choose a smaller / more quantized model."
            if has_memory64
            else "Choose a smaller or more quantized model (such as int6/Q4_K), or switch to a browser with 64-bit WebAssembly memory (Chrome or Firefox)."
        )
        msg = (
            f"This model needs {_format_gib(required_bytes)} GiB, which exceeds the "
            f"{_format_gib(limit_bytes)} GiB 32-bit WebAssembly heap limit. {hint}"
        )
        return Wasm32FitResult("exceeds_limit", False, required_bytes, limit_bytes, remaining_bytes, headroom_bytes, msg)
    if remaining_bytes < headroom_bytes:
        msg = (
            f"memory: {_format_gib(required_bytes)} GiB is within {_format_mib(remaining_bytes)} MiB "
            f"of the {_format_gib(limit_bytes)} GiB 32-bit WebAssembly heap limit "
            f"(recommended safety margin: {_format_mib(headroom_bytes)} MiB); tab instability or OOM may occur."
        )
        return Wasm32FitResult("near_limit", True, required_bytes, limit_bytes, remaining_bytes, headroom_bytes, msg)
    return Wasm32FitResult("ok", True, required_bytes, limit_bytes, remaining_bytes, headroom_bytes, None)


@dataclass(frozen=True)
class Wasm64PressureResult:
    level: Wasm64PressureLevel
    required_bytes: int
    device_memory_bytes: int | None
    ratio: float | None
    headroom_bytes: int | None
    message: str | None


def check_wasm64_memory_pressure(
    size: int,
    after: int,
    *,
    device_memory_gib: float | None = None,
    shared: bool = False,
    warn_ratio: float = WASM64_RAM_WARN_RATIO,
    critical_ratio: float = WASM64_RAM_CRITICAL_RATIO,
    min_os_reserve_bytes: int = WASM64_MIN_OS_RESERVE,
) -> Wasm64PressureResult:
    """Evaluate OS physical memory pressure when loading a model on 64-bit WASM."""
    _require_non_neg_int(size, "size")
    _require_non_neg_int(after, "after")
    if not math.isfinite(warn_ratio) or warn_ratio <= 0.0 or warn_ratio > 1.0:
        raise ValueError(f"invalid warn_ratio ({warn_ratio})")
    if not math.isfinite(critical_ratio) or critical_ratio < warn_ratio or critical_ratio > 1.0:
        raise ValueError(f"invalid critical_ratio ({critical_ratio})")
    _require_non_neg_int(min_os_reserve_bytes, "min_os_reserve_bytes")

    base_bytes = CONTROL_BYTES if shared else 64
    required_bytes = base_bytes + size + after
    has_dev = device_memory_gib is not None and math.isfinite(device_memory_gib) and device_memory_gib > 0.0
    device_memory_bytes = int(round(device_memory_gib * float(1024**3))) if (has_dev and device_memory_gib is not None) else None
    ratio = (required_bytes / float(device_memory_bytes)) if device_memory_bytes is not None else None
    headroom_bytes = (device_memory_bytes - required_bytes) if device_memory_bytes is not None else None

    if required_bytes > WASM64_HEAP_LIMIT:
        msg = (
            f"memory64: {_format_gib(required_bytes)} GiB exceeds the "
            f"{_format_gib(WASM64_HEAP_LIMIT)} GiB 64-bit WebAssembly page limit."
        )
        return Wasm64PressureResult("exceeds_limit", required_bytes, device_memory_bytes, ratio, headroom_bytes, msg)

    if device_memory_bytes is not None and ratio is not None and headroom_bytes is not None:
        pct = round(ratio * 100.0)
        if ratio >= critical_ratio or headroom_bytes < min_os_reserve_bytes:
            msg = (
                f"memory64: critical OS RAM pressure — model needs {_format_gib(required_bytes)} GiB "
                f"({pct}% of reported {_format_gib(device_memory_bytes)} GiB RAM, leaving "
                f"{_format_gib(max(0, headroom_bytes))} GiB); high risk of OS swap thrashing or tab OOM kill."
            )
            return Wasm64PressureResult("critical", required_bytes, device_memory_bytes, ratio, headroom_bytes, msg)
        if ratio >= warn_ratio:
            msg = (
                f"memory64: model needs {_format_gib(required_bytes)} GiB "
                f"({pct}% of reported {_format_gib(device_memory_bytes)} GiB RAM); "
                "close other tabs or use a smaller quantized model if the device slows down."
            )
            return Wasm64PressureResult("warn", required_bytes, device_memory_bytes, ratio, headroom_bytes, msg)
        return Wasm64PressureResult("safe", required_bytes, device_memory_bytes, ratio, headroom_bytes, None)

    if required_bytes > WASM32_HEAP_LIMIT_4G:
        msg = (
            f"memory64: model needs {_format_gib(required_bytes)} GiB (>4 GiB) and device RAM is unreported; "
            "at least 8 GiB physical RAM is recommended."
        )
        return Wasm64PressureResult("warn", required_bytes, None, None, None, msg)
    return Wasm64PressureResult("safe", required_bytes, None, None, None, None)


@dataclass(frozen=True)
class MemoryLeakSnapshot:
    live_count: int
    live_bytes: int
    peak_bytes: int
    peak_live_count: int
    released_before_realloc_violations: int
    by_kind: dict[MemoryResourceKind, int]


class MemoryLeakTracker:
    """Deterministic allocation/release tracker for verifying zero leaks across model switches."""

    def __init__(self) -> None:
        self._live: dict[str, tuple[MemoryResourceKind, int]] = {}
        self._live_bytes = 0
        self._peak_bytes = 0
        self._peak_live_count = 0
        self._violations = 0

    def allocate(self, resource_id: str, kind: MemoryResourceKind, num_bytes: int) -> None:
        _require_non_neg_int(num_bytes, "num_bytes")
        if resource_id in self._live:
            self._violations += 1
        self._live[resource_id] = (kind, num_bytes)
        self._live_bytes = sum(entry[1] for entry in self._live.values())
        if self._live_bytes > self._peak_bytes:
            self._peak_bytes = self._live_bytes
        if len(self._live) > self._peak_live_count:
            self._peak_live_count = len(self._live)

    def release(self, resource_id: str) -> bool:
        existing = self._live.pop(resource_id, None)
        if existing is None:
            return False
        self._live_bytes -= existing[1]
        return True

    def snapshot(self) -> MemoryLeakSnapshot:
        by_kind: dict[MemoryResourceKind, int] = {"wasm": 0, "sab": 0, "gpu": 0}
        for kind, _ in self._live.values():
            by_kind[kind] += 1
        return MemoryLeakSnapshot(
            live_count=len(self._live),
            live_bytes=self._live_bytes,
            peak_bytes=self._peak_bytes,
            peak_live_count=self._peak_live_count,
            released_before_realloc_violations=self._violations,
            by_kind=by_kind,
        )


# ---- OPFS quota, LRU eviction, resume journal & header checks ----


@dataclass(frozen=True)
class EvictionCandidate:
    name: str
    bytes: int
    saved: int


@dataclass(frozen=True)
class EvictionPlan:
    evict: tuple[EvictionCandidate, ...]
    reclaimed_bytes: int
    remaining_deficit: int
    sufficient_after_eviction: bool


@dataclass(frozen=True)
class OpfsQuotaEstimate:
    available: float
    quota: float
    usage: float
    sufficient: bool
    deficit: int
    message: str | None


def format_bytes_human(num_bytes: int) -> str:
    """Format byte counts matching ``opfs.ts`` human-readable storage messages."""
    _require_non_neg_int(num_bytes, "num_bytes")
    gib = 1024 * 1024 * 1024
    mib = 1024 * 1024
    if num_bytes >= gib:
        return f"{num_bytes / float(gib):.2f} GiB"
    return f"{math.ceil(num_bytes / float(mib))} MiB"


def estimate_opfs_space(
    needed_bytes: int,
    *,
    quota_bytes: float | None,
    usage_bytes: float | None = 0.0,
    headroom_bytes: int = DEFAULT_OPFS_HEADROOM_BYTES,
) -> OpfsQuotaEstimate:
    """Compute OPFS free-space estimate and deficit message from storage quota/usage."""
    quota = float(quota_bytes) if (quota_bytes is not None and math.isfinite(quota_bytes)) else math.inf
    usage = float(usage_bytes) if (usage_bytes is not None and math.isfinite(usage_bytes)) else 0.0
    if not math.isfinite(quota):
        return OpfsQuotaEstimate(math.inf, math.inf, usage, True, 0, None)
    headroom = headroom_bytes if headroom_bytes >= 0 else DEFAULT_OPFS_HEADROOM_BYTES
    available = max(0.0, quota - usage)
    safe_needed = max(0, needed_bytes)
    required = safe_needed + headroom
    deficit = int(max(0.0, math.ceil(required - available)))
    sufficient = deficit == 0
    msg = (
        None
        if sufficient
        else (
            f"OPFS storage short by {format_bytes_human(deficit)} "
            f"(need {format_bytes_human(int(required))}, available {format_bytes_human(int(available))})."
        )
    )
    return OpfsQuotaEstimate(available, quota, usage, sufficient, deficit, msg)


def select_lru_evictions(
    candidates: Sequence[EvictionCandidate],
    deficit_bytes: int,
    *,
    protect: Sequence[str] = (),
) -> EvictionPlan:
    """Pick least-recently-saved cached models to evict until ``deficit_bytes`` is covered."""
    if deficit_bytes <= 0:
        return EvictionPlan((), 0, 0, True)
    protected = frozenset(protect)
    eligible = sorted(
        (c for c in candidates if c.name not in protected and c.bytes > 0),
        key=lambda c: (c.saved, -c.bytes),
    )
    evict: list[EvictionCandidate] = []
    reclaimed = 0
    for item in eligible:
        if reclaimed >= deficit_bytes:
            break
        evict.append(item)
        reclaimed += item.bytes
    remaining = max(0, deficit_bytes - reclaimed)
    return EvictionPlan(tuple(evict), reclaimed, remaining, remaining == 0)


def validate_partial_progress(
    *,
    begin: int,
    done: int,
    total: int,
    total_bytes: int,
    model_file_size: int,
) -> bool:
    """Verify partial resume metadata and backing ``model.bin`` size (64-bit safe above 4 GiB)."""
    if model_file_size <= 0 or begin < 0 or done < 0 or total <= 0 or total_bytes < 0:
        return False
    if done > total:
        return False
    return not (total_bytes > 0 and model_file_size > total_bytes)


def classify_checkpoint_header(
    head: bytes,
    file_size: int,
    expected_bytes: int,
) -> tuple[bool, str | None, CheckpointFormat]:
    """O(1) checkpoint header classifier mirroring ``verifyCheckpointHeaderAndSize``."""
    if expected_bytes <= 0:
        return (False, "invalid_expected_size", "raw")
    if file_size != expected_bytes:
        return (False, f"size_mismatch:{file_size}!={expected_bytes}", "raw")
    if len(head) >= 16 and all(b == 0 for b in head):
        return (False, "zero_filled_header", "raw")
    if len(head) >= 4:
        magic_le = int.from_bytes(head[0:4], "little")
        magic_ascii = head[0:4]
        if magic_ascii == b"GGUF":
            if len(head) >= 8:
                version = int.from_bytes(head[4:8], "little")
                if version < 1 or version > 10:
                    return (False, f"invalid_gguf_version:{version}", "gguf")
            return (True, None, "gguf")
        if magic_le == 0x616B3432 or magic_ascii == b"ak42":
            return (True, None, "llama2c")
        if len(head) >= 10 and head[8] == 0x7B:
            header_json_len = int.from_bytes(head[0:8], "little")
            if header_json_len < 2 or header_json_len > file_size - 8:
                return (False, f"header_length_exceeds_file:{header_json_len}", "safetensors")
            return (True, None, "safetensors")
    return (True, None, "raw")


# ---- MoE active-expert OPFS prefetch planner ----


@dataclass(frozen=True)
class ExpertSlabSpec:
    layer_idx: int
    expert_idx: int
    offset_bytes: int
    size_bytes: int


@dataclass(frozen=True)
class PrefetchQueueItem:
    layer_idx: int
    expert_idx: int
    score: float
    size_bytes: int
    predicted_by_layer: int
    priority: int


@dataclass(frozen=True)
class PrefetchSchedule:
    scheduled: tuple[PrefetchQueueItem, ...]
    dropped_over_budget: tuple[ExpertSlabKey, ...]
    already_resident: tuple[ExpertSlabKey, ...]
    evict_before_fetch: tuple[ExpertSlabKey, ...]
    scheduled_bytes: int
    projected_used_bytes: int
    budget_bytes: int


@dataclass(frozen=True)
class ExpertCacheTelemetry:
    hits: int
    misses: int
    prefetch_hits: int
    prefetch_misses: int
    evictions: int
    used_bytes: int
    budget_bytes: int
    pinned_bytes: int
    hit_rate: float
    prefetch_hit_rate: float


@dataclass
class _ResidentSlab:
    key: ExpertSlabKey
    size_bytes: int
    pinned: bool = False
    prefetched: bool = False
    served_hits: int = 0


def predict_active_experts(router_logits: Sequence[float], top_k: int) -> tuple[tuple[int, float], ...]:
    """Select deterministic top-k active expert indices from router logits.

    Breaks exact ties by ascending expert index (matching ``moe-tiebreak-determinism-t1063``).
    """
    _require_pos_int(top_k, "top_k")
    if not router_logits:
        return ()
    ranked = sorted(
        ((idx, float(score)) for idx, score in enumerate(router_logits)),
        key=lambda pair: (-pair[1], pair[0]),
    )
    return tuple(ranked[: min(top_k, len(ranked))])


class MoEActiveExpertOpfsPlanner:
    """Budget-bounded LRU/pinning OPFS slab cache & top-k prefetch scheduler for MoE experts.

    Enforces the strict invariant ``used_bytes <= budget_bytes`` across all admissions
    and prefetch schedules, while accounting for hits, misses, prefetch hits, prefetch
    misses (evicted before being accessed or never accessed), and evictions.
    """

    def __init__(self, budget_bytes: int) -> None:
        self.budget_bytes = _require_pos_int(budget_bytes, "budget_bytes")
        self._resident: OrderedDict[ExpertSlabKey, _ResidentSlab] = OrderedDict()
        self._used_bytes = 0
        self._hits = 0
        self._misses = 0
        self._prefetch_hits = 0
        self._prefetch_misses = 0
        self._evictions = 0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    @property
    def pinned_bytes(self) -> int:
        return sum(slab.size_bytes for slab in self._resident.values() if slab.pinned)

    @property
    def resident_keys(self) -> tuple[ExpertSlabKey, ...]:
        return tuple(self._resident.keys())

    def contains(self, layer_idx: int, expert_idx: int) -> bool:
        return (layer_idx, expert_idx) in self._resident

    def pin(self, layer_idx: int, expert_idx: int) -> bool:
        slab = self._resident.get((layer_idx, expert_idx))
        if slab is None:
            return False
        slab.pinned = True
        return True

    def unpin(self, layer_idx: int, expert_idx: int) -> bool:
        slab = self._resident.get((layer_idx, expert_idx))
        if slab is None:
            return False
        slab.pinned = False
        return True

    def unpin_layer(self, layer_idx: int) -> int:
        count = 0
        for slab in self._resident.values():
            if slab.key[0] == layer_idx and slab.pinned:
                slab.pinned = False
                count += 1
        return count

    def _evict_for(self, needed_bytes: int) -> tuple[ExpertSlabKey, ...]:
        if needed_bytes > self.budget_bytes:
            raise MemoryError(
                f"Slab size {needed_bytes} B exceeds cache budget {self.budget_bytes} B"
            )
        evicted: list[ExpertSlabKey] = []
        if self._used_bytes + needed_bytes <= self.budget_bytes:
            return ()
        for key in list(self._resident.keys()):
            if self._used_bytes + needed_bytes <= self.budget_bytes:
                break
            slab = self._resident[key]
            if slab.pinned:
                continue
            del self._resident[key]
            self._used_bytes -= slab.size_bytes
            self._evictions += 1
            if slab.prefetched and slab.served_hits == 0:
                self._prefetch_misses += 1
            evicted.append(key)
        if self._used_bytes + needed_bytes > self.budget_bytes:
            raise MemoryError(
                f"Cannot fit {needed_bytes} B into budget {self.budget_bytes} B "
                f"(pinned/active usage {self._used_bytes} B)"
            )
        return tuple(evicted)

    def admit(
        self,
        layer_idx: int,
        expert_idx: int,
        size_bytes: int,
        *,
        pinned: bool = False,
        prefetched: bool = False,
    ) -> tuple[ExpertSlabKey, ...]:
        """Insert or refresh an expert slab in the LRU cache, enforcing ``used_bytes <= budget_bytes``."""
        _require_non_neg_int(layer_idx, "layer_idx")
        _require_non_neg_int(expert_idx, "expert_idx")
        sz = _require_pos_int(size_bytes, "size_bytes")
        key: ExpertSlabKey = (layer_idx, expert_idx)
        existing = self._resident.pop(key, None)
        if existing is not None:
            self._used_bytes -= existing.size_bytes
        evicted = self._evict_for(sz)
        self._resident[key] = _ResidentSlab(
            key=key,
            size_bytes=sz,
            pinned=pinned,
            prefetched=prefetched,
            served_hits=0,
        )
        self._used_bytes += sz
        return evicted

    def access(
        self,
        layer_idx: int,
        expert_idx: int,
        size_bytes: int,
        *,
        pinned: bool = False,
    ) -> bool:
        """Record a demand access for ``(layer_idx, expert_idx)``.

        Returns True on cache hit (promoting to MRU), False on miss (admitting the slab).
        """
        key: ExpertSlabKey = (layer_idx, expert_idx)
        slab = self._resident.get(key)
        if slab is not None:
            self._resident.move_to_end(key)
            self._hits += 1
            if slab.prefetched and slab.served_hits == 0:
                self._prefetch_hits += 1
            slab.served_hits += 1
            if pinned:
                slab.pinned = True
            return True
        self._misses += 1
        self.admit(layer_idx, expert_idx, size_bytes, pinned=pinned, prefetched=False)
        return False

    def plan_prefetch(
        self,
        target_layer: int,
        router_logits: Sequence[float],
        *,
        top_k: int,
        slab_sizes: Mapping[ExpertSlabKey, int] | None = None,
        default_slab_bytes: int = 0,
        predicted_by_layer: int | None = None,
        max_queue_bytes: int | None = None,
    ) -> PrefetchSchedule:
        """Build a pure, non-mutating, budget-bounded prefetch schedule for ``target_layer``.

        Simulated LRU eviction respects pinned slabs and guarantees that
        ``projected_used_bytes <= budget_bytes`` for the returned schedule.
        """
        _require_non_neg_int(target_layer, "target_layer")
        top = predict_active_experts(router_logits, top_k)
        source_layer = predicted_by_layer if predicted_by_layer is not None else max(0, target_layer - 1)
        queue_cap = self.budget_bytes if max_queue_bytes is None else min(self.budget_bytes, max(0, max_queue_bytes))

        # Simulate LRU state without mutating self._resident
        sim_order: list[tuple[ExpertSlabKey, int, bool]] = [
            (slab.key, slab.size_bytes, slab.pinned) for slab in self._resident.values()
        ]
        sim_used = self._used_bytes
        sim_keys: set[ExpertSlabKey] = {entry[0] for entry in sim_order}

        scheduled: list[PrefetchQueueItem] = []
        dropped: list[ExpertSlabKey] = []
        already_resident: list[ExpertSlabKey] = []
        evict_before: list[ExpertSlabKey] = []
        scheduled_bytes = 0

        for priority, (expert_idx, score) in enumerate(top):
            key: ExpertSlabKey = (target_layer, expert_idx)
            if key in sim_keys:
                already_resident.append(key)
                continue
            size = slab_sizes.get(key, default_slab_bytes) if slab_sizes is not None else default_slab_bytes
            if size <= 0 or size > self.budget_bytes or scheduled_bytes + size > queue_cap:
                dropped.append(key)
                continue

            # Compute unpinned LRU victims needed to make room
            temp_used = sim_used
            victims: list[int] = []
            for pos, (_, v_size, v_pinned) in enumerate(sim_order):
                if temp_used + size <= self.budget_bytes:
                    break
                if v_pinned:
                    continue
                victims.append(pos)
                temp_used -= v_size

            if temp_used + size > self.budget_bytes:
                dropped.append(key)
                continue

            for pos in reversed(victims):
                v_key, _, _ = sim_order.pop(pos)
                sim_keys.discard(v_key)
                evict_before.append(v_key)

            sim_used = temp_used + size
            # Mark scheduled items protected within this batch so lower-priority
            # items cannot evict higher-priority prefetches from the same schedule.
            sim_order.append((key, size, True))
            sim_keys.add(key)
            scheduled_bytes += size
            scheduled.append(
                PrefetchQueueItem(
                    layer_idx=target_layer,
                    expert_idx=expert_idx,
                    score=score,
                    size_bytes=size,
                    predicted_by_layer=source_layer,
                    priority=priority,
                )
            )

        return PrefetchSchedule(
            scheduled=tuple(scheduled),
            dropped_over_budget=tuple(dropped),
            already_resident=tuple(already_resident),
            evict_before_fetch=tuple(evict_before),
            scheduled_bytes=scheduled_bytes,
            projected_used_bytes=sim_used,
            budget_bytes=self.budget_bytes,
        )

    def commit_prefetch(self, schedule: PrefetchSchedule) -> tuple[ExpertSlabKey, ...]:
        """Apply a computed ``PrefetchSchedule`` into the resident slab cache."""
        all_evicted: list[ExpertSlabKey] = []
        for item in schedule.scheduled:
            key: ExpertSlabKey = (item.layer_idx, item.expert_idx)
            if key in self._resident:
                continue
            evicted = self.admit(item.layer_idx, item.expert_idx, item.size_bytes, prefetched=True)
            all_evicted.extend(evicted)
        return tuple(all_evicted)

    def telemetry(self) -> ExpertCacheTelemetry:
        total_access = self._hits + self._misses
        total_prefetch_outcomes = self._prefetch_hits + self._prefetch_misses
        return ExpertCacheTelemetry(
            hits=self._hits,
            misses=self._misses,
            prefetch_hits=self._prefetch_hits,
            prefetch_misses=self._prefetch_misses,
            evictions=self._evictions,
            used_bytes=self._used_bytes,
            budget_bytes=self.budget_bytes,
            pinned_bytes=self.pinned_bytes,
            hit_rate=(self._hits / float(total_access)) if total_access > 0 else 0.0,
            prefetch_hit_rate=(
                (self._prefetch_hits / float(total_prefetch_outcomes))
                if total_prefetch_outcomes > 0
                else 0.0
            ),
        )

    def reset(self) -> None:
        self._resident.clear()
        self._used_bytes = 0
        self._hits = 0
        self._misses = 0
        self._prefetch_hits = 0
        self._prefetch_misses = 0
        self._evictions = 0
