"""T3157.3.2: Pure placement, conversion, fallback, and shard-routing state machines.

Separates non-I/O decision logic from:
- src/runtime/forward/gpuside.ts
- src/runtime/forward/alone.ts
- src/runtime/forward/engine.ts
- src/runtime/worker/convert.ts
- src/runtime/worker/weights.ts

Strictly stdlib-only with zero circular imports, zero runtime assertions,
zero pyright ignores, and zero ruff suppressions.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final, Literal

GIB: Final[int] = 1 << 30
BOTH_ON_8_BYTES: Final[int] = int(6.5 * GIB)
DEFAULT_DEVICE_MEMORY_GIB: Final[float] = 4.0
BETTER_MARGIN: Final[float] = 1.05
MAX_GGUF_SPLIT_COUNT: Final[int] = 1024
BINDS_AT_BYTES: Final[int] = 256
DEFAULT_GPU_BLOCK: Final[int] = 32
DEFAULT_BATCH: Final[int] = 8
PROGRESS_THROTTLE_KEPT_MS: Final[float] = 100.0
PROGRESS_THROTTLE_CONVERT_MS: Final[float] = 250.0
SPEED_WARMUP_MS: Final[float] = 1000.0
JOURNAL_INTERVAL_MS: Final[float] = 5000.0

PlacementMode = Literal["both", "gpu", "cpu"]
Side = Literal["cpu", "gpu"] | None
KeyKind = Literal["plain", "ternary", "blocks"]
LoadStage = Literal[
    "idle",
    "probing_cache",
    "downloading",
    "converting",
    "allocating",
    "constructing",
    "persisting",
    "ready",
    "paused_partial",
    "loading_cpu_fallback",
    "aborted",
    "failed",
]
ConversionEvent = Literal[
    "probe_cache",
    "cache_hit",
    "cache_miss",
    "begin_convert",
    "allocate",
    "construct",
    "persist",
    "complete",
    "pause_partial",
    "gpu_lost_reload_cpu",
    "abort",
    "fail",
    "reset",
]
GpuSideState = Literal[
    "disabled",
    "initializing",
    "ready",
    "recovering",
    "cpu_fallback",
    "lost_direct",
    "released",
]
GpuReplyStatus = Literal["done", "stalled", "failed"]
GpuReplyAction = Literal[
    "accept",
    "stop_stalled",
    "stop_failed",
    "stop_unfinite_keys",
    "stop_not_finite_logits",
    "throw_outside_vocab",
    "stop_sampled_few",
    "stop_sampled_outside",
]
KeptErrorAction = Literal["rethrow", "convert_fresh"]
LoadErrorKind = Literal[
    "abort",
    "gpu_only_lost",
    "oom_browser_limit",
    "oom_wasm32_unsupported",
    "blocks_simd_only",
    "evicted_cache",
    "fatal",
]

_SPLIT_GGUF_RE: Final[re.Pattern[str]] = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_MMPROJ_RE: Final[re.Pattern[str]] = re.compile(r"mmproj", re.IGNORECASE)
_IMATRIX_RE: Final[re.Pattern[str]] = re.compile(r"^imatrix", re.IGNORECASE)

_ALLOWED_CONVERSION_TRANSITIONS: Final[dict[tuple[LoadStage, ConversionEvent], LoadStage]] = {
    ("idle", "probe_cache"): "probing_cache",
    ("idle", "begin_convert"): "downloading",
    ("idle", "abort"): "aborted",
    ("probing_cache", "cache_hit"): "allocating",
    ("probing_cache", "cache_miss"): "downloading",
    ("probing_cache", "gpu_lost_reload_cpu"): "loading_cpu_fallback",
    ("probing_cache", "abort"): "aborted",
    ("probing_cache", "fail"): "failed",
    ("downloading", "begin_convert"): "converting",
    ("downloading", "allocate"): "allocating",
    ("downloading", "pause_partial"): "paused_partial",
    ("downloading", "gpu_lost_reload_cpu"): "loading_cpu_fallback",
    ("downloading", "abort"): "aborted",
    ("downloading", "fail"): "failed",
    ("converting", "allocate"): "allocating",
    ("converting", "construct"): "constructing",
    ("converting", "pause_partial"): "paused_partial",
    ("converting", "gpu_lost_reload_cpu"): "loading_cpu_fallback",
    ("converting", "abort"): "aborted",
    ("converting", "fail"): "failed",
    ("allocating", "construct"): "constructing",
    ("allocating", "gpu_lost_reload_cpu"): "loading_cpu_fallback",
    ("allocating", "abort"): "aborted",
    ("allocating", "fail"): "failed",
    ("constructing", "persist"): "persisting",
    ("constructing", "complete"): "ready",
    ("constructing", "gpu_lost_reload_cpu"): "loading_cpu_fallback",
    ("constructing", "abort"): "aborted",
    ("constructing", "fail"): "failed",
    ("persisting", "complete"): "ready",
    ("persisting", "abort"): "aborted",
    ("persisting", "fail"): "failed",
    ("loading_cpu_fallback", "probe_cache"): "probing_cache",
    ("loading_cpu_fallback", "begin_convert"): "downloading",
    ("loading_cpu_fallback", "allocate"): "allocating",
    ("loading_cpu_fallback", "abort"): "aborted",
    ("loading_cpu_fallback", "fail"): "failed",
    ("paused_partial", "begin_convert"): "downloading",
    ("paused_partial", "abort"): "aborted",
}


def normalize_device_memory_gib(raw: float | int | None) -> float:
    """Normalize navigator.deviceMemory to a positive finite GiB value (default 4.0)."""
    if isinstance(raw, bool) or raw is None:
        return DEFAULT_DEVICE_MEMORY_GIB
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        return DEFAULT_DEVICE_MEMORY_GIB
    return val


def placement_room_bytes(device_memory_gib: float | int | None) -> float:
    """Compute allowed total placement bytes for a reported device memory size."""
    mem = normalize_device_memory_gib(device_memory_gib)
    if mem >= 8.0:
        return float(BOTH_ON_8_BYTES)
    return (mem * float(GIB)) / 2.0


@dataclass(frozen=True)
class PlacementDecision:
    """Output of weights placement selection (mirrors forward/alone.ts Place)."""

    mode: PlacementMode
    room_bytes: float
    gpu_room_bytes: float | None
    device_memory_gib: float


def decide_weights_placement(
    *,
    cpu_bytes: int | float,
    gpu_bytes: int | float,
    gpu_only_bytes: int | float | None = None,
    device_memory_gib: float | int | None = None,
    eligible: bool = False,
    forced: bool = False,
) -> PlacementDecision:
    """Select whether weights live on both CPU+GPU, GPU alone, or CPU."""
    mem = normalize_device_memory_gib(device_memory_gib)
    room = placement_room_bytes(mem)
    cpu_f = float(cpu_bytes)
    gpu_f = float(gpu_bytes)
    if forced and eligible:
        return PlacementDecision(
            mode="gpu",
            room_bytes=room,
            gpu_room_bytes=None,
            device_memory_gib=mem,
        )
    if cpu_f + gpu_f <= room:
        return PlacementDecision(
            mode="both",
            room_bytes=room,
            gpu_room_bytes=room - cpu_f,
            device_memory_gib=mem,
        )
    gpu_only_f = float(gpu_only_bytes) if gpu_only_bytes is not None else math.inf
    if eligible and (mem >= 8.0 or gpu_only_f + gpu_f <= room):
        return PlacementDecision(
            mode="gpu",
            room_bytes=room,
            gpu_room_bytes=room - cpu_f,
            device_memory_gib=mem,
        )
    return PlacementDecision(
        mode="cpu",
        room_bytes=room,
        gpu_room_bytes=room - cpu_f,
        device_memory_gib=mem,
    )


def translate_offset_for_holes(offset: int, holes: Sequence[tuple[int, int]]) -> int:
    """Translate a checkpoint byte offset after removing sorted/disjoint [start, end) holes."""
    at = offset
    for start, end in holes:
        if end <= offset:
            at -= end - start
    return at


@dataclass(frozen=True)
class AloneVerdict:
    """Comparative CPU vs GPU timing verdict for GPU-only models."""

    cpu_faster: bool
    cpu_ms: float
    gpu_ms: float


def evaluate_alone_verdict(
    *,
    size_bytes: float,
    layer_weights: float,
    cpu_gbps: float | None = None,
    cpu_prompt_gmacs: float | None = None,
    gpu_step_ms: float | None = None,
    gpu_prompt_ms: float | None = None,
    usage_prompt: float = 1.0,
    usage_written: float = 1.0,
    better_margin: float = BETTER_MARGIN,
) -> AloneVerdict:
    """Evaluate whether CPU is faster than GPU-alone beyond ``better_margin``."""
    parts: list[tuple[float, float, float]] = []
    if (
        cpu_gbps is not None
        and math.isfinite(cpu_gbps)
        and cpu_gbps > 0.0
        and gpu_step_ms is not None
        and math.isfinite(gpu_step_ms)
        and gpu_step_ms > 0.0
    ):
        parts.append((usage_written, size_bytes / (cpu_gbps * 1e6), gpu_step_ms))
    if (
        cpu_prompt_gmacs is not None
        and math.isfinite(cpu_prompt_gmacs)
        and cpu_prompt_gmacs > 0.0
        and gpu_prompt_ms is not None
        and math.isfinite(gpu_prompt_ms)
        and gpu_prompt_ms > 0.0
    ):
        parts.append((usage_prompt, layer_weights / (cpu_prompt_gmacs * 1e6), gpu_prompt_ms))
    on_cpu = sum(n * cpu_ms for n, cpu_ms, _ in parts)
    on_gpu = sum(n * gpu_ms for n, _, gpu_ms in parts)
    return AloneVerdict(
        cpu_faster=bool(parts) and on_cpu < better_margin * on_gpu,
        cpu_ms=on_cpu,
        gpu_ms=on_gpu,
    )


def key_kind_of(gpu_as: str | None, *, is_blocks: bool = False) -> KeyKind:
    """Select which WebGPU shader cache key governs a model's verdict."""
    if gpu_as == "ternary":
        return "ternary"
    if is_blocks:
        return "blocks"
    return "plain"


def alone_verdict_holds(
    *,
    saved_key: str | None,
    current_key: str | None,
    saved_gbps: float | None,
    current_gbps: float | None,
    saved_prompt_gmacs: float | None,
    current_prompt_gmacs: float | None,
) -> bool:
    """Return True if a persisted GPU-alone CPU-faster verdict is still valid."""
    if not saved_key or not current_key or saved_key != current_key:
        return False
    if current_gbps is None and current_prompt_gmacs is None:
        return False
    return saved_gbps == current_gbps and saved_prompt_gmacs == current_prompt_gmacs


def should_run_packed(*, has_js_kernels: bool, disabled_switches: Sequence[str]) -> bool:
    """Return True when the load executes on SIMD int8 kernels (packed GGUF blocks allowed)."""
    return has_js_kernels and not any(s in ("kernels", "int8") for s in disabled_switches)


def select_conversion_dtype(
    *,
    requested_dtype: str | None,
    int8_bytes: int,
    after_bytes: int,
    wasm32_limit_bytes: int,
    has_memory64: bool,
    has_forward_module: bool,
) -> str:
    """Select conversion dtype when none is explicitly requested."""
    if requested_dtype:
        return requested_dtype
    if not has_forward_module or has_memory64:
        return "int8"
    if int8_bytes + after_bytes <= wasm32_limit_bytes:
        return "int8"
    return "int6"


def decide_keep_as_is(
    *,
    has_keeper: bool,
    is_direct: bool,
    has_hole: bool,
    resumable: bool,
    final_dtype: str,
    kept_dtype: str,
) -> bool:
    """Return True when an already-open OPFS keeper handle should be finalized directly."""
    return has_keeper and (is_direct or has_hole or (resumable and final_dtype == kept_dtype))


@dataclass(frozen=True)
class BackendSelection:
    """Selected execution backend configuration for forward/engine.ts."""

    use_gpu_wrapper: bool
    use_half_kv: bool
    use_relaxed_simd: bool
    use_wide_memory: bool
    label: str


def format_cpu_backend_label(
    *,
    is_int8: bool,
    has_tabled_blocks: bool,
    wo_kind: str | None,
    wo_has_layers: bool,
    use_relaxed: bool,
    use_wide: bool,
) -> str:
    """Format the human-readable CPU SIMD backend status string."""
    if is_int8:
        if has_tabled_blocks:
            said = "llama.cpp's blocks"
        elif wo_kind and not wo_has_layers and wo_kind != "f32":
            said = wo_kind
        else:
            said = "int8"
        label = f"SIMD kernels, {said}{', relaxed SIMD' if use_relaxed else ''}"
    else:
        label = "SIMD kernels, float32"
    if use_wide:
        label = f"{label}, 64-bit memory"
    return label


def select_backend_plan(
    *,
    has_gpu_factory: bool,
    plan_half_kv: bool,
    explicit_half_keys: bool | None,
    shared_memory: bool,
    kv_heads: int,
    heads: int,
    is_int8: bool,
    plan_relaxed: bool,
    has_relaxed_kernel: bool,
    use_wide: bool,
    has_tabled_blocks: bool,
    wo_kind: str | None = None,
    wo_has_layers: bool = False,
) -> BackendSelection:
    """Compute unified backend feature flags and status label."""
    use_half_kv = plan_half_kv and (
        explicit_half_keys if explicit_half_keys is not None else (shared_memory and kv_heads >= heads)
    )
    use_relaxed = is_int8 and plan_relaxed and has_relaxed_kernel
    label = format_cpu_backend_label(
        is_int8=is_int8,
        has_tabled_blocks=has_tabled_blocks,
        wo_kind=wo_kind,
        wo_has_layers=wo_has_layers,
        use_relaxed=use_relaxed,
        use_wide=use_wide,
    )
    return BackendSelection(
        use_gpu_wrapper=has_gpu_factory,
        use_half_kv=use_half_kv,
        use_relaxed_simd=use_relaxed,
        use_wide_memory=use_wide,
        label=label,
    )


def decide_gpu_prompt_block(
    *,
    gpu_on: bool,
    forced_side: Side,
    always: bool,
    block_faster: bool | None,
    recheck_gpu: bool,
    written: int,
    gpu_block: int = DEFAULT_GPU_BLOCK,
    batch: int = DEFAULT_BATCH,
) -> int:
    """Return prompt chunk size handed to prompt() (gpu_block vs batch)."""
    if not gpu_on or forced_side == "cpu":
        return batch
    if always or forced_side == "gpu":
        return gpu_block
    if block_faster is True or (block_faster is not None and recheck_gpu and written == 0):
        return gpu_block
    return batch


def decide_gpu_step_route(
    *,
    tokens_on: bool,
    gpu_on: bool,
    forced_side: Side,
    always: bool,
    searching_threads: bool,
    token_recheck: Side,
    step_faster: bool | None,
) -> Literal["gpu", "cpu"]:
    """Decide whether generation token steps run on GPU or CPU."""
    if not tokens_on or not gpu_on or forced_side == "cpu":
        return "cpu"
    if always or forced_side == "gpu":
        return "gpu"
    if searching_threads:
        return "cpu"
    if token_recheck == "gpu":
        return "gpu"
    if token_recheck == "cpu":
        return "cpu"
    return "gpu" if step_faster else "cpu"


def decide_kept_error_action(*, aborted: bool, gpu_only_gone: bool) -> KeptErrorAction:
    """Decide whether a kept-cache read error aborts/reloads or triggers fresh conversion."""
    if aborted or gpu_only_gone:
        return "rethrow"
    return "convert_fresh"


def classify_gpu_reply(
    *,
    reply: GpuReplyStatus,
    direct: bool = False,
    not_finite_logits: bool = False,
    sampled: int | None = None,
    requested: int | None = None,
    outside_vocab: bool = False,
    staging_finite: bool = True,
) -> GpuReplyAction:
    """Classify the outcome of a synchronous GPU prompt/token request."""
    if reply == "stalled":
        return "stop_stalled"
    if reply == "failed":
        return "stop_failed"
    if not_finite_logits:
        return "throw_outside_vocab" if direct else "stop_not_finite_logits"
    if sampled is not None and requested is not None and not (1 <= sampled <= requested):
        return "stop_sampled_few"
    if outside_vocab:
        return "throw_outside_vocab" if direct else "stop_sampled_outside"
    if not direct and not staging_finite:
        return "stop_unfinite_keys"
    return "accept"


@dataclass(frozen=True)
class SplitGgufShard:
    """Parsed split GGUF shard filename (``*-00001-of-0000N.gguf``)."""

    prefix: str
    shard_no: int
    split_count: int
    filename: str


@dataclass(frozen=True)
class SplitGgufRoute:
    """Canonical shard load routing plan."""

    first_weight: str | None
    shards: tuple[str, ...] = ()


def parse_split_gguf_filename(name: str) -> SplitGgufShard | None:
    """Parse ``*-00001-of-0000N.gguf`` shard filename; return None for non-split files."""
    if not name or "\x00" in name or "\r" in name or "\n" in name:
        raise ValueError(f"Invalid GGUF filename: {name!r}.")
    match = _SPLIT_GGUF_RE.match(name)
    if match is None:
        return None
    prefix = match.group(1)
    shard_no = int(match.group(2))
    split_count = int(match.group(3))
    if not prefix.strip():
        raise ValueError(f"Invalid split GGUF filename {name!r}: prefix is empty.")
    if split_count < 1 or split_count > MAX_GGUF_SPLIT_COUNT:
        raise ValueError(
            f"Invalid split GGUF filename {name!r}: shard count {split_count} "
            f"must be in 1..{MAX_GGUF_SPLIT_COUNT}."
        )
    if shard_no < 1 or shard_no > split_count:
        raise ValueError(
            f"Invalid split GGUF filename {name!r}: shard number {shard_no} "
            f"is out of range for count {split_count}."
        )
    return SplitGgufShard(
        prefix=prefix,
        shard_no=shard_no,
        split_count=split_count,
        filename=name,
    )


def expected_split_gguf_shards(name: str) -> tuple[str, ...] | None:
    """Return canonical ordered shard names implied by ``name`` when ``split_count >= 2``."""
    parsed = parse_split_gguf_filename(name)
    if parsed is None or parsed.split_count < 2:
        return None
    return tuple(
        f"{parsed.prefix}-{i:05d}-of-{parsed.split_count:05d}.gguf"
        for i in range(1, parsed.split_count + 1)
    )


def validate_split_gguf_shards(
    filenames: Sequence[str],
    *,
    require_order: bool = False,
) -> tuple[str, ...]:
    """Validate completeness and consistency of split-GGUF shards and return 1..N order."""
    if not filenames:
        raise ValueError("Split GGUF shard filename list must not be empty.")
    parsed_list: list[SplitGgufShard] = []
    for name in filenames:
        parsed = parse_split_gguf_filename(name)
        if parsed is None:
            raise ValueError(
                f"Filename {name!r} does not match split GGUF pattern *-00001-of-0000N.gguf."
            )
        parsed_list.append(parsed)
    expected_prefix = parsed_list[0].prefix
    expected_count = parsed_list[0].split_count
    seen: dict[int, str] = {}
    for item in parsed_list:
        if item.prefix.lower() != expected_prefix.lower():
            raise ValueError(
                f"Mismatched split GGUF prefix: expected {expected_prefix!r}, "
                f"got {item.prefix!r} in {item.filename!r}."
            )
        if item.split_count != expected_count:
            raise ValueError(
                f"Mismatched split GGUF shard count in {item.filename!r}: "
                f"expected {expected_count}, got {item.split_count}."
            )
        prior = seen.get(item.shard_no)
        if prior is not None:
            raise ValueError(
                f"Duplicate split GGUF shard number {item.shard_no}: "
                f"{item.filename!r} and {prior!r}."
            )
        seen[item.shard_no] = item.filename
    missing = [
        f"{expected_prefix}-{i:05d}-of-{expected_count:05d}.gguf"
        for i in range(1, expected_count + 1)
        if i not in seen
    ]
    if missing:
        raise ValueError(f"Missing split GGUF shard(s): {', '.join(missing)}.")
    if require_order:
        for idx, item in enumerate(parsed_list):
            if item.shard_no != idx + 1:
                actual = ", ".join(str(p.shard_no) for p in parsed_list)
                raise ValueError(
                    f"Out-of-order split GGUF shards: expected 1..{expected_count}, got [{actual}]."
                )
    return tuple(seen[i] for i in range(1, expected_count + 1))


def resolve_split_gguf_plan(
    weights_name: str | None,
    available_files: Sequence[str] | None = None,
) -> SplitGgufRoute:
    """Resolve and validate split-GGUF shard routing for conversion."""
    by_lower = (
        {name.lower(): name for name in available_files}
        if available_files is not None
        else None
    )
    if isinstance(weights_name, str):
        expected = expected_split_gguf_shards(weights_name)
        if expected is None:
            return SplitGgufRoute(first_weight=weights_name)
        if by_lower is not None:
            matched: list[str] = []
            missing: list[str] = []
            for shard in expected:
                found = by_lower.get(shard.lower())
                if found is not None:
                    matched.append(found)
                else:
                    missing.append(shard)
            if missing:
                raise ValueError(f"Missing split GGUF shard(s): {', '.join(missing)}.")
            return SplitGgufRoute(first_weight=matched[0], shards=tuple(matched))
        return SplitGgufRoute(first_weight=expected[0], shards=expected)
    if available_files is not None:
        split_files = [
            name
            for name in available_files
            if not _MMPROJ_RE.search(name)
            and not _IMATRIX_RE.search(name)
            and _SPLIT_GGUF_RE.match(name) is not None
        ]
        if split_files:
            ordered = validate_split_gguf_shards(split_files, require_order=False)
            if len(ordered) >= 2:
                return SplitGgufRoute(first_weight=ordered[0], shards=ordered)
    return SplitGgufRoute(first_weight=weights_name)


def should_emit_progress(
    now_ms: float,
    last_emit_ms: float,
    interval_ms: float,
    *,
    done_edge: bool = False,
) -> bool:
    """Return True when a progress update should be posted to the main thread."""
    if done_edge:
        return True
    return now_ms - last_emit_ms >= interval_ms


def compute_throughput_bps(
    now_ms: float,
    first_at_ms: float,
    arrived_bytes: int,
    first_bytes: int,
    *,
    warmup_ms: float = SPEED_WARMUP_MS,
) -> float | None:
    """Compute smoothed download throughput in bytes/second after warmup window."""
    if first_at_ms <= 0.0 or now_ms <= first_at_ms + warmup_ms:
        return None
    elapsed_ms = now_ms - first_at_ms
    if elapsed_ms <= 0.0:
        return None
    return ((arrived_bytes - first_bytes) / elapsed_ms) * 1000.0


def should_persist_partial(
    now_ms: float,
    last_journal_ms: float,
    *,
    interval_ms: float = JOURNAL_INTERVAL_MS,
) -> bool:
    """Return True when conversion resume journal state should be flushed."""
    return now_ms - last_journal_ms >= interval_ms


def should_pause_partial(
    *,
    aborted: bool,
    has_keeper: bool,
    done: int,
    total: int,
) -> bool:
    """Return True when a failed conversion should pause its partial OPFS handle for resume."""
    return not aborted and has_keeper and done > 0 and done < total


def classify_load_error(
    message: str,
    *,
    error_name: str = "",
    aborted: bool = False,
    gpu_only_gone: bool = False,
) -> LoadErrorKind:
    """Classify worker load/conversion errors for retry, fallback, or user reporting."""
    if aborted or error_name == "AbortError":
        return "abort"
    if gpu_only_gone:
        return "gpu_only_lost"
    lower = message.lower()
    if "16 gb at most" in lower or "too large for a web page" in lower:
        return "oom_browser_limit"
    if "more than 4 gb of memory" in lower or "no 64-bit" in lower:
        return "oom_wasm32_unsupported"
    if "simd kernels only" in lower:
        return "blocks_simd_only"
    if "could not read what is kept" in lower or "could not open what is kept" in lower:
        return "evicted_cache"
    return "fatal"


@dataclass
class ConversionStateMachine:
    """Deterministic state machine for worker model loading & conversion stages."""

    stage: LoadStage = "idle"
    history: list[LoadStage] = field(default_factory=lambda: ["idle"])
    error_kind: LoadErrorKind | None = None
    fallback_reason: str | None = None
    can_resume: bool = False

    def transition(
        self,
        event: ConversionEvent,
        *,
        error_kind: LoadErrorKind | None = None,
        reason: str | None = None,
    ) -> LoadStage:
        """Apply ``event`` and return the next validated stage."""
        if event == "reset":
            self.stage = "idle"
            self.history.append("idle")
            self.error_kind = None
            self.fallback_reason = None
            self.can_resume = False
            return self.stage
        key = (self.stage, event)
        if key not in _ALLOWED_CONVERSION_TRANSITIONS:
            raise ValueError(f"Invalid conversion transition: stage={self.stage!r}, event={event!r}.")
        next_stage = _ALLOWED_CONVERSION_TRANSITIONS[key]
        self.stage = next_stage
        self.history.append(next_stage)
        if next_stage == "paused_partial":
            self.can_resume = True
        elif next_stage == "ready":
            self.can_resume = False
            self.error_kind = None
        if next_stage == "loading_cpu_fallback" and reason is not None:
            self.fallback_reason = reason
        if error_kind is not None:
            self.error_kind = error_kind
        return next_stage


@dataclass
class GpuSideStateMachine:
    """Deterministic state machine for WebGPU execution side & bounded recovery."""

    has_gpu_factory: bool
    direct: bool = False
    max_recovery_attempts: int = 2
    state: GpuSideState = field(init=False)
    recovery_attempts: int = 0
    reason: str | None = None

    def __post_init__(self) -> None:
        self.state = "initializing" if self.has_gpu_factory else "disabled"

    def start(self, *, unfit_reason: str | None = None) -> GpuSideState:
        """Start GPU worker or fall back immediately when model/device is unfit."""
        if not self.has_gpu_factory:
            self.state = "disabled"
            return self.state
        if unfit_reason is not None:
            return self.stop(unfit_reason)
        self.state = "initializing"
        return self.state

    def mark_ready(self) -> GpuSideState:
        """Mark the GPU worker ready for prompt/token execution."""
        if self.state in ("initializing", "recovering"):
            self.state = "ready"
            self.recovery_attempts = 0
        return self.state

    def handle_device_lost(self, reason: str) -> Literal["reload_cpu", "recover", "fallback_cpu"]:
        """Handle an unexpected WebGPU device loss event."""
        self.reason = reason
        if self.direct:
            self.state = "lost_direct"
            return "reload_cpu"
        if self.recovery_attempts < self.max_recovery_attempts:
            self.recovery_attempts += 1
            self.state = "recovering"
            return "recover"
        self.state = "cpu_fallback"
        return "fallback_cpu"

    def stop(self, reason: str) -> GpuSideState:
        """Transition permanently to CPU fallback (or lost_direct for GPU-only models)."""
        self.reason = reason
        self.state = "lost_direct" if self.direct else "cpu_fallback"
        return self.state

    def release(self) -> GpuSideState:
        """Mark the GPU controller released."""
        self.state = "released"
        return self.state


__all__ = [
    "AloneVerdict",
    "BETTER_MARGIN",
    "BINDS_AT_BYTES",
    "BOTH_ON_8_BYTES",
    "BackendSelection",
    "ConversionEvent",
    "ConversionStateMachine",
    "DEFAULT_BATCH",
    "DEFAULT_DEVICE_MEMORY_GIB",
    "DEFAULT_GPU_BLOCK",
    "GIB",
    "GpuReplyAction",
    "GpuReplyStatus",
    "GpuSideState",
    "GpuSideStateMachine",
    "JOURNAL_INTERVAL_MS",
    "KeptErrorAction",
    "KeyKind",
    "LoadErrorKind",
    "LoadStage",
    "MAX_GGUF_SPLIT_COUNT",
    "PROGRESS_THROTTLE_CONVERT_MS",
    "PROGRESS_THROTTLE_KEPT_MS",
    "PlacementDecision",
    "PlacementMode",
    "SPEED_WARMUP_MS",
    "Side",
    "SplitGgufRoute",
    "SplitGgufShard",
    "alone_verdict_holds",
    "classify_gpu_reply",
    "classify_load_error",
    "compute_throughput_bps",
    "decide_gpu_prompt_block",
    "decide_gpu_step_route",
    "decide_keep_as_is",
    "decide_kept_error_action",
    "decide_weights_placement",
    "evaluate_alone_verdict",
    "expected_split_gguf_shards",
    "format_cpu_backend_label",
    "key_kind_of",
    "normalize_device_memory_gib",
    "parse_split_gguf_filename",
    "placement_room_bytes",
    "resolve_split_gguf_plan",
    "select_backend_plan",
    "select_conversion_dtype",
    "should_emit_progress",
    "should_pause_partial",
    "should_persist_partial",
    "should_run_packed",
    "translate_offset_for_holes",
    "validate_split_gguf_shards",
]
