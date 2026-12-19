"""WASM binary size ceiling & shared/plain structural parity contract tests (T3155.3.1).

Guards all 20 built `.wasm` binaries in `src/runtime/built/` (and `dist/_astro/` when present):
- Tight per-binary and total `.wasm` byte ceilings (~5% headroom over post-optimization sizes).
- `blockkernel_relaxed` family ceiling locking in the ~133.7 KB (-30.5%) reduction from
  deduplicating `tile.ts`'s tail-token fallback (`./token` -> `./token_relaxed`).
- Exact 3-byte `shared` vs `plain` structural parity across all 10 pairs: every byte outside
  the `env.memory` import section descriptor (shared + maximum flags) must be identical.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILT_DIR = ROOT / "src" / "runtime" / "built"
DIST_ASTRO_DIR = ROOT / "dist" / "_astro"
TILE_SRC_PATH = ROOT / "kernels" / "blocks" / "tile.ts"

# Per-binary raw byte ceilings for all 20 .wasm modules (~5-6% headroom over optimized builds).
WASM_RAW_CEILINGS: dict[str, int] = {
    "blockkernel_plain.wasm": 43_500,
    "blockkernel_shared.wasm": 43_500,
    "blockkernel_plain64.wasm": 44_200,
    "blockkernel_shared64.wasm": 44_200,
    "blockkernel_relaxed_plain.wasm": 80_000,
    "blockkernel_relaxed_shared.wasm": 80_000,
    "blockkernel_relaxed_plain64.wasm": 81_500,
    "blockkernel_relaxed_shared64.wasm": 81_500,
    "ceilings_plain.wasm": 1_024,
    "ceilings_shared.wasm": 1_024,
    "ceilings_relaxed_plain.wasm": 1_024,
    "ceilings_relaxed_shared.wasm": 1_024,
    "simdkernel_plain.wasm": 46_000,
    "simdkernel_shared.wasm": 46_000,
    "simdkernel_plain64.wasm": 46_800,
    "simdkernel_shared64.wasm": 46_800,
    "simdkernel_relaxed_plain.wasm": 16_800,
    "simdkernel_relaxed_shared.wasm": 16_800,
    "simdkernel_relaxed_plain64.wasm": 17_000,
    "simdkernel_relaxed_shared64.wasm": 17_000,
}

# Total ceilings across the 20 .wasm binaries (pre-T3155.3.1: 844,964 B raw / 178,053 B gzip;
# post-T3155.3.1: 711,254 B raw / 156,413 B gzip).
TOTAL_WASM_RAW_CEILING = 750_000
TOTAL_WASM_GZIP_CEILING = 165_000

# Dedicated ceiling for the 4 blockkernel_relaxed_*.wasm binaries (pre: 438,886 B; post: 305,176 B).
BLOCKKERNEL_RELAXED_TOTAL_CEILING = 325_000

PLAIN_SHARED_PAIRS: tuple[tuple[str, str, bool], ...] = (
    ("blockkernel_plain.wasm", "blockkernel_shared.wasm", False),
    ("blockkernel_plain64.wasm", "blockkernel_shared64.wasm", True),
    ("blockkernel_relaxed_plain.wasm", "blockkernel_relaxed_shared.wasm", False),
    ("blockkernel_relaxed_plain64.wasm", "blockkernel_relaxed_shared64.wasm", True),
    ("simdkernel_plain.wasm", "simdkernel_shared.wasm", False),
    ("simdkernel_plain64.wasm", "simdkernel_shared64.wasm", True),
    ("simdkernel_relaxed_plain.wasm", "simdkernel_relaxed_shared.wasm", False),
    ("simdkernel_relaxed_plain64.wasm", "simdkernel_relaxed_shared64.wasm", True),
    ("ceilings_plain.wasm", "ceilings_shared.wasm", False),
    ("ceilings_relaxed_plain.wasm", "ceilings_relaxed_shared.wasm", False),
)

# Expected env.memory import section payloads (section size + count + "env" + "memory" + limits)
EXPECTED_PLAIN_MEM32 = bytes.fromhex("0f0103656e76066d656d6f7279020001")
EXPECTED_SHARED_MEM32 = bytes.fromhex("120103656e76066d656d6f7279020301808004")
EXPECTED_PLAIN_MEM64 = bytes.fromhex("0f0103656e76066d656d6f7279020401")
EXPECTED_SHARED_MEM64 = bytes.fromhex("120103656e76066d656d6f7279020701808010")


def _read_uleb(data: bytes, pos: int) -> tuple[int, int]:
    val = shift = 0
    while True:
        b = data[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        shift += 7
        if not (b & 0x80):
            return val, pos


def _parse_section_map(data: bytes) -> dict[int, bytes]:
    assert data[:4] == b"\x00asm", "Invalid WASM magic header"
    pos = 8
    sections: dict[int, bytes] = {}
    while pos < len(data):
        sec_id = data[pos]
        pos += 1
        size, pos = _read_uleb(data, pos)
        sections[sec_id] = data[pos : pos + size]
        pos += size
    return sections


def test_built_wasm_inventory_and_per_binary_ceilings() -> None:
    found = sorted(p.name for p in BUILT_DIR.glob("*.wasm"))
    expected = sorted(WASM_RAW_CEILINGS.keys())
    assert found == expected, f"Unexpected .wasm inventory: {found} != {expected}"
    assert len(found) == 20

    total_raw = 0
    total_gz = 0
    relaxed_block_total = 0

    for name, ceiling in WASM_RAW_CEILINGS.items():
        data = (BUILT_DIR / name).read_bytes()
        assert data[:4] == b"\x00asm", f"{name} missing WASM magic"
        raw = len(data)
        gz = len(gzip.compress(data, compresslevel=9))
        assert raw <= ceiling, f"{name}: {raw} B exceeds ceiling {ceiling} B (+{raw - ceiling} B)"
        total_raw += raw
        total_gz += gz
        if name.startswith("blockkernel_relaxed_"):
            relaxed_block_total += raw

    assert relaxed_block_total <= BLOCKKERNEL_RELAXED_TOTAL_CEILING, (
        f"blockkernel_relaxed family {relaxed_block_total} B exceeds ceiling {BLOCKKERNEL_RELAXED_TOTAL_CEILING} B"
    )
    assert total_raw <= TOTAL_WASM_RAW_CEILING, (
        f"total .wasm raw size {total_raw} B exceeds ceiling {TOTAL_WASM_RAW_CEILING} B"
    )
    assert total_gz <= TOTAL_WASM_GZIP_CEILING, (
        f"total .wasm gzip size {total_gz} B exceeds ceiling {TOTAL_WASM_GZIP_CEILING} B"
    )


@pytest.mark.parametrize(("plain_name", "shared_name", "is_wasm64"), PLAIN_SHARED_PAIRS)
def test_shared_vs_plain_exact_three_byte_structural_parity(
    plain_name: str,
    shared_name: str,
    is_wasm64: bool,
) -> None:
    plain = (BUILT_DIR / plain_name).read_bytes()
    shared = (BUILT_DIR / shared_name).read_bytes()

    assert len(shared) - len(plain) == 3, (
        f"{plain_name} ({len(plain)} B) vs {shared_name} ({len(shared)} B): expected +3 B shared memory delta"
    )

    # Find exact differing slice between plain and shared
    pref = 0
    while pref < min(len(plain), len(shared)) and plain[pref] == shared[pref]:
        pref += 1
    suf = 0
    while suf < min(len(plain) - pref, len(shared) - pref) and plain[-1 - suf] == shared[-1 - suf]:
        suf += 1

    plain_diff = plain[pref : len(plain) - suf]
    shared_diff = shared[pref : len(shared) - suf]

    # The only difference must lie inside the env.memory import section
    expected_plain = EXPECTED_PLAIN_MEM64 if is_wasm64 else EXPECTED_PLAIN_MEM32
    expected_shared = EXPECTED_SHARED_MEM64 if is_wasm64 else EXPECTED_SHARED_MEM32
    assert expected_plain in plain and expected_shared in shared
    assert plain[:pref] == shared[:pref]
    assert plain[len(plain) - suf :] == shared[len(shared) - suf :]
    assert len(shared_diff) - len(plain_diff) == 3

    # Every non-import section (especially type, function, export, code) must be byte-for-byte identical
    plain_secs = _parse_section_map(plain)
    shared_secs = _parse_section_map(shared)
    assert set(plain_secs.keys()) == set(shared_secs.keys())
    for sec_id in plain_secs:
        if sec_id == 2:  # import section carries the shared memory flags + max pages
            continue
        assert plain_secs[sec_id] == shared_secs[sec_id], (
            f"{plain_name} vs {shared_name}: section {sec_id} diverged"
        )


def test_tile_uses_token_relaxed_for_tail_fallback() -> None:
    """Guard against re-importing non-relaxed ./token in tile.ts (~33.2 KB x 4 bloat)."""
    src = TILE_SRC_PATH.read_text(encoding="utf-8")
    assert 'from "./token_relaxed"' in src, "kernels/blocks/tile.ts must import mul_mat_vec_sb from ./token_relaxed"
    assert 'from "./token"' not in src, "kernels/blocks/tile.ts must not import non-relaxed ./token"


def test_dist_astro_wasm_matches_built_when_present() -> None:
    if not DIST_ASTRO_DIR.exists():
        pytest.skip("dist/_astro not built")
    dist_wasms = sorted(DIST_ASTRO_DIR.glob("*.wasm"))
    if not dist_wasms:
        pytest.skip("no .wasm files in dist/_astro")

    assert len(dist_wasms) == len(WASM_RAW_CEILINGS)
    total_dist = 0
    matched_names: set[str] = set()
    for p in dist_wasms:
        # Strip Vite content hash: <stem>.<hash>.wasm -> <stem>.wasm
        m = re.match(r"^(.+)\.[^.]+\.wasm$", p.name)
        assert m is not None, f"Unexpected dist WASM filename format: {p.name}"
        canonical = f"{m.group(1)}.wasm"
        assert canonical in WASM_RAW_CEILINGS, f"Unbudgeted dist WASM binary: {p.name}"
        matched_names.add(canonical)
        dist_bytes = p.read_bytes()
        built_bytes = (BUILT_DIR / canonical).read_bytes()
        assert dist_bytes == built_bytes, f"{p.name} differs from src/runtime/built/{canonical}"
        total_dist += len(dist_bytes)

    assert matched_names == set(WASM_RAW_CEILINGS.keys())
    assert total_dist <= TOTAL_WASM_RAW_CEILING
