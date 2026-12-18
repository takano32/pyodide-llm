# convert/gguf_split.py (T3098): pure-Python split-GGUF shard metadata, filename validation,
# and multi-shard tensor index merging helper. Keeps single-file gguf_header.py unchanged.
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from convert.gguf_header import BufferLike, gguf_read

SPLIT_GGUF_RE: Final[re.Pattern[str]] = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
MAX_GGUF_SPLIT_COUNT: Final[int] = 1024

SPLIT_KEY_NO: Final[str] = "split.no"
SPLIT_KEY_COUNT: Final[str] = "split.count"
SPLIT_KEY_TENSORS_COUNT: Final[str] = "split.tensors.count"


@dataclass(frozen=True, slots=True)
class SplitFilename:
    """Parsed components of a `*-00001-of-0000N.gguf` shard filename."""

    prefix: str
    shard_no: int  # 1-based shard number from filename
    split_count: int  # total shard count N from filename
    filename: str


@dataclass(frozen=True, slots=True)
class SplitMetadata:
    """Parsed GGUF `split.*` metadata from a single shard header."""

    split_no: int  # 0-based shard index (`split.no`)
    split_count: int  # total shard count (`split.count`)
    tensors_count: int | None  # optional total tensor count across all shards (`split.tensors.count`)


@dataclass(frozen=True, slots=True)
class SplitShardHeader:
    """Parsed header information for one shard in an ordered split-GGUF set."""

    shard_index: int  # 0-based position in the canonical ordered shard list
    filename: str | None
    metadata: dict[str, Any]
    tensors: dict[str, dict[str, Any]]
    data_base: int
    split: SplitMetadata | None


@dataclass(frozen=True, slots=True)
class SplitTensorEntry:
    """Merged tensor index record pointing into its owning shard."""

    name: str
    type: int
    shape: list[int]
    shard_index: int
    local_offset: int
    data_base: int
    filename: str | None

    @property
    def file_offset(self) -> int:
        """Byte offset from the start of the owning shard file."""
        return self.data_base + self.local_offset


@dataclass(frozen=True, slots=True)
class MergedSplitGGUF:
    """Combined view over one or more ordered GGUF shard headers."""

    metadata: dict[str, Any]
    tensors: dict[str, SplitTensorEntry]
    shards: tuple[SplitShardHeader, ...]
    split_count: int
    tensors_count: int

    def locate(self, name: str) -> tuple[int, int]:
        """Return `(shard_index, local_offset)` for `name`."""
        entry = self.tensors[name]
        return entry.shard_index, entry.local_offset


def _require_non_bool_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Invalid {label}: expected integer, got {value!r}.")
    return value


def parse_split_filename(name: str) -> SplitFilename | None:
    """Parse a `*-00001-of-0000N.gguf` shard filename.

    Returns `None` for non-split filenames (such as `model.gguf`).
    Raises `ValueError` when the filename matches the split pattern with invalid
    bounds (empty prefix, `split_count < 1`, `shard_no < 1`, `shard_no > split_count`,
    or `split_count > MAX_GGUF_SPLIT_COUNT`).
    """
    if not isinstance(name, str) or not name or "\x00" in name or "\n" in name or "\r" in name:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"Invalid GGUF filename: {name!r}.")
    match = SPLIT_GGUF_RE.match(name)
    if not match:
        return None
    prefix, shard_str, count_str = match.group(1), match.group(2), match.group(3)
    if not prefix.strip():
        raise ValueError(f"Invalid split GGUF filename {name!r}: prefix is empty.")
    shard_no = int(shard_str)
    split_count = int(count_str)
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
    return SplitFilename(prefix=prefix, shard_no=shard_no, split_count=split_count, filename=name)


def expected_split_filenames(name: str) -> list[str]:
    """Return the full ordered list of shard filenames implied by `name`."""
    parsed = parse_split_filename(name)
    if parsed is None:
        raise ValueError(f"Filename {name!r} does not match split GGUF pattern *-00001-of-0000N.gguf.")
    return [f"{parsed.prefix}-{idx:05d}-of-{parsed.split_count:05d}.gguf" for idx in range(1, parsed.split_count + 1)]


def parse_split_metadata(metadata: Mapping[str, Any]) -> SplitMetadata | None:
    """Parse `split.no`, `split.count`, and optional `split.tensors.count` from GGUF metadata.

    Returns `None` when none of the `split.*` keys are present (single-file GGUF).
    Raises `ValueError` when the metadata is partial, non-integer, or out of range.
    """
    has_no = SPLIT_KEY_NO in metadata
    has_count = SPLIT_KEY_COUNT in metadata
    has_tensors_count = SPLIT_KEY_TENSORS_COUNT in metadata
    if not (has_no or has_count or has_tensors_count):
        return None
    if not (has_no and has_count):
        missing = [k for k, present in ((SPLIT_KEY_NO, has_no), (SPLIT_KEY_COUNT, has_count)) if not present]
        raise ValueError(f"Incomplete split GGUF metadata: missing {', '.join(missing)}.")
    split_no = _require_non_bool_int(metadata[SPLIT_KEY_NO], SPLIT_KEY_NO)
    split_count = _require_non_bool_int(metadata[SPLIT_KEY_COUNT], SPLIT_KEY_COUNT)
    if split_count < 1 or split_count > MAX_GGUF_SPLIT_COUNT:
        raise ValueError(f"Invalid {SPLIT_KEY_COUNT} value {split_count}: must be in 1..{MAX_GGUF_SPLIT_COUNT}.")
    if split_no < 0 or split_no >= split_count:
        raise ValueError(f"Invalid {SPLIT_KEY_NO} value {split_no} for {SPLIT_KEY_COUNT}={split_count}.")
    tensors_count: int | None = None
    if has_tensors_count:
        tensors_count = _require_non_bool_int(metadata[SPLIT_KEY_TENSORS_COUNT], SPLIT_KEY_TENSORS_COUNT)
        if tensors_count < 0:
            raise ValueError(f"Invalid {SPLIT_KEY_TENSORS_COUNT} value {tensors_count}: must be >= 0.")
    return SplitMetadata(split_no=split_no, split_count=split_count, tensors_count=tensors_count)


def validate_split_filenames(filenames: Sequence[str], *, require_order: bool = True) -> list[str]:
    """Validate that `filenames` form a complete, consistent split-GGUF shard sequence."""
    if not filenames:
        raise ValueError("Split GGUF shard filename list must not be empty.")
    parsed_list: list[SplitFilename] = []
    for name in filenames:
        parsed = parse_split_filename(name)
        if parsed is None:
            raise ValueError(f"Filename {name!r} does not match split GGUF pattern *-00001-of-0000N.gguf.")
        parsed_list.append(parsed)

    expected_prefix = parsed_list[0].prefix
    expected_count = parsed_list[0].split_count
    seen: dict[int, str] = {}
    for item in parsed_list:
        if item.prefix != expected_prefix:
            raise ValueError(
                f"Mismatched split GGUF prefix: expected {expected_prefix!r}, got {item.prefix!r} in {item.filename!r}."
            )
        if item.split_count != expected_count:
            raise ValueError(
                f"Mismatched split GGUF shard count in {item.filename!r}: "
                f"expected {expected_count}, got {item.split_count}."
            )
        if item.shard_no in seen:
            raise ValueError(f"Duplicate split GGUF shard number {item.shard_no}: {item.filename!r} and {seen[item.shard_no]!r}.")
        seen[item.shard_no] = item.filename

    missing = [idx for idx in range(1, expected_count + 1) if idx not in seen]
    if missing:
        missing_names = [f"{expected_prefix}-{idx:05d}-of-{expected_count:05d}.gguf" for idx in missing]
        raise ValueError(f"Missing split GGUF shard(s): {', '.join(missing_names)}.")

    actual_order = [item.shard_no for item in parsed_list]
    if require_order and actual_order != list(range(1, expected_count + 1)):
        raise ValueError(
            f"Out-of-order split GGUF shards: expected 1..{expected_count}, got {actual_order}."
        )
    return [f"{expected_prefix}-{idx:05d}-of-{expected_count:05d}.gguf" for idx in range(1, expected_count + 1)]


def merge_split_gguf_headers(
    headers: Sequence[tuple[dict[str, Any], dict[str, dict[str, Any]], int]],
    *,
    filenames: Sequence[str] | None = None,
    require_order: bool = True,
) -> MergedSplitGGUF:
    """Validate and merge tensor index tables across ordered GGUF shard headers.

    Each element of `headers` is the `(metadata, tensors, data_base)` tuple returned by
    `gguf_read()`. Single-file GGUF inputs (1 header without `split.*` metadata) pass
    through unchanged with every tensor mapped to `(shard_index=0, local_offset=offset)`.
    """
    if not headers:
        raise ValueError("Cannot merge empty GGUF shard header sequence.")
    if filenames is not None and len(filenames) != len(headers):
        raise ValueError(
            f"Mismatched shard count: got {len(headers)} header(s) and {len(filenames)} filename(s)."
        )

    parsed_names: list[SplitFilename | None] = (
        [parse_split_filename(name) for name in filenames]
        if filenames is not None
        else [None] * len(headers)
    )
    if filenames is not None:
        any_split_name = any(p is not None for p in parsed_names)
        if any_split_name:
            if not all(p is not None for p in parsed_names):
                bad = [name for name, p in zip(filenames, parsed_names, strict=True) if p is None]
                raise ValueError(f"Mixed split and non-split GGUF filenames: {', '.join(bad)}.")
            validate_split_filenames(filenames, require_order=require_order)

    parsed_splits = [parse_split_metadata(meta) for meta, _, _ in headers]
    any_split_meta = any(s is not None for s in parsed_splits)

    # Single-file GGUF fast path: zero split metadata and no multi-shard filename pattern.
    if len(headers) == 1 and not any_split_meta and parsed_names[0] is None:
        meta0, tensors0, base0 = headers[0]
        fname0 = filenames[0] if filenames is not None else None
        shard0 = SplitShardHeader(
            shard_index=0,
            filename=fname0,
            metadata=meta0,
            tensors=tensors0,
            data_base=base0,
            split=None,
        )
        merged_single = {
            tname: SplitTensorEntry(
                name=tname,
                type=int(info["type"]),
                shape=list(info["shape"]),
                shard_index=0,
                local_offset=int(info["offset"]),
                data_base=base0,
                filename=fname0,
            )
            for tname, info in tensors0.items()
        }
        return MergedSplitGGUF(
            metadata=meta0,
            tensors=merged_single,
            shards=(shard0,),
            split_count=1,
            tensors_count=len(merged_single),
        )

    if any_split_meta and not all(s is not None for s in parsed_splits):
        missing_idxs = [idx for idx, s in enumerate(parsed_splits) if s is None]
        raise ValueError(f"Missing split GGUF metadata (split.no / split.count) in shard index(es): {missing_idxs}.")

    # Build items with canonical ordering key.
    raw_items: list[tuple[int, str | None, dict[str, Any], dict[str, dict[str, Any]], int, SplitMetadata | None]] = []
    for idx, ((meta, tensors, base), s_meta, p_name) in enumerate(
        zip(headers, parsed_splits, parsed_names, strict=True)
    ):
        fname = filenames[idx] if filenames is not None else None
        if s_meta is not None and p_name is not None:
            if s_meta.split_count != p_name.split_count:
                raise ValueError(
                    f"Shard {fname!r} metadata split.count={s_meta.split_count} "
                    f"does not match filename count {p_name.split_count}."
                )
            if s_meta.split_no != p_name.shard_no - 1:
                raise ValueError(
                    f"Shard {fname!r} metadata split.no={s_meta.split_no} "
                    f"does not match filename shard number {p_name.shard_no} (expected split.no={p_name.shard_no - 1})."
                )
        order_key = s_meta.split_no if s_meta is not None else (p_name.shard_no - 1 if p_name is not None else idx)
        raw_items.append((order_key, fname, meta, tensors, base, s_meta))

    expected_count: int | None = None
    expected_tensors_count: int | None = None
    seen_nos: set[int] = set()
    for order_key, fname, _meta, _tensors, _base, s_meta in raw_items:
        label = repr(fname) if fname is not None else f"index {order_key}"
        if s_meta is not None:
            if expected_count is None:
                expected_count = s_meta.split_count
            elif s_meta.split_count != expected_count:
                raise ValueError(
                    f"Mismatched split.count in shard {label}: expected {expected_count}, got {s_meta.split_count}."
                )
            if s_meta.tensors_count is not None:
                if expected_tensors_count is None:
                    expected_tensors_count = s_meta.tensors_count
                elif s_meta.tensors_count != expected_tensors_count:
                    raise ValueError(
                        f"Mismatched split.tensors.count in shard {label}: "
                        f"expected {expected_tensors_count}, got {s_meta.tensors_count}."
                    )
        if order_key in seen_nos:
            raise ValueError(f"Duplicate split GGUF shard index {order_key} ({label}).")
        seen_nos.add(order_key)

    if expected_count is None:
        first_name = parsed_names[0]
        expected_count = first_name.split_count if first_name is not None else len(raw_items)

    missing_nos = [idx for idx in range(expected_count) if idx not in seen_nos]
    if missing_nos:
        raise ValueError(
            f"Missing split GGUF shard(s) for split.count={expected_count}: missing split.no {missing_nos}."
        )
    if len(raw_items) != expected_count:
        raise ValueError(
            f"Mismatched split GGUF shard count: expected {expected_count} shard(s), got {len(raw_items)}."
        )

    actual_order = [item[0] for item in raw_items]
    if require_order and actual_order != list(range(expected_count)):
        raise ValueError(
            f"Out-of-order split GGUF shards: expected split.no order {list(range(expected_count))}, got {actual_order}."
        )
    if not require_order:
        raw_items.sort(key=lambda item: item[0])

    ordered_shards: list[SplitShardHeader] = []
    merged_tensors: dict[str, SplitTensorEntry] = {}
    for shard_idx, (_order_key, fname, meta, tensors, base, s_meta) in enumerate(raw_items):
        ordered_shards.append(
            SplitShardHeader(
                shard_index=shard_idx,
                filename=fname,
                metadata=meta,
                tensors=tensors,
                data_base=base,
                split=s_meta,
            )
        )
        for tname, info in tensors.items():
            if tname in merged_tensors:
                existing = merged_tensors[tname]
                raise ValueError(
                    f"Duplicate tensor {tname!r} across split GGUF shards "
                    f"{existing.shard_index} and {shard_idx}."
                )
            merged_tensors[tname] = SplitTensorEntry(
                name=tname,
                type=int(info["type"]),
                shape=list(info["shape"]),
                shard_index=shard_idx,
                local_offset=int(info["offset"]),
                data_base=base,
                filename=fname,
            )

    if expected_tensors_count is not None and len(merged_tensors) != expected_tensors_count:
        raise ValueError(
            f"Split GGUF tensor count mismatch: metadata split.tensors.count={expected_tensors_count}, "
            f"merged {len(merged_tensors)} tensor(s)."
        )

    return MergedSplitGGUF(
        metadata=ordered_shards[0].metadata,
        tensors=merged_tensors,
        shards=tuple(ordered_shards),
        split_count=expected_count,
        tensors_count=len(merged_tensors),
    )


def read_split_gguf_headers(
    buffers: Sequence[BufferLike],
    *,
    filenames: Sequence[str] | None = None,
    require_order: bool = True,
) -> MergedSplitGGUF:
    """Parse one or more raw GGUF shard header buffers and merge their tensor indices."""
    parsed = [gguf_read(buf) for buf in buffers]
    return merge_split_gguf_headers(parsed, filenames=filenames, require_order=require_order)


def locate_tensor(merged: MergedSplitGGUF, name: str) -> tuple[int, int]:
    """Return `(shard_index, local_offset)` for `name` within a merged split GGUF."""
    return merged.locate(name)
