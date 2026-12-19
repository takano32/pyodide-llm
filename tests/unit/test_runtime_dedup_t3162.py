"""Runtime duplicate-block ratchet (T3162.2.2).

Pure in-process line-window duplicate scanner (zero subprocess calls) over the
three `src/runtime/` deduplication targets:
1. `src/runtime/benchmark/gpu/generatecheck.ts` <-> `src/runtime/gpu/tokenforms.ts`
   (shared `gpuCheck*` helpers in `src/runtime/gpu/pipeline-cache.ts`)
2. `src/runtime/forward/*.ts` stateful layers
   (shared validation, `matvecAdd`, and `withRoomStateSnapshot` in `src/runtime/forward/classic-ops.ts`)
3. `src/runtime/shaders/*.ts` (excluding generated `wgsl-bundle.ts`)
   (shared `f32ToF16Bits`/`readPackedHalf` in `halves.ts`, `kvQuantAttnLikeCpu` in `kv-q8-0.ts`,
   `matvecMlx4` in `mlx4.ts`, `K_SCALES_WGSL` in `superblocks.ts`,
   `applyLogitPenalty`/`notFiniteAndGreedyGuard` in `sample.ts`, and
   `DP4A_MAIN_HEAD`/`DP4A_TILE_LOAD`/`dp4aReduceTotals` in `fused.ts`)
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME_SRC = ROOT / "src" / "runtime"

# Exact post-T3162.2.2 measured ceilings (ratchets: must not grow).
MAX_GPU_CHECK_DUP_BLOCKS = 0  # down from 2 (window >= 6)
MAX_FORWARD_DUP_BLOCKS = 4  # down from 35 (window >= 8)
MAX_SHADERS_CROSS_DUP_BLOCKS = 1  # down from 10 (window >= 8)
MAX_SHADERS_SAME_FILE_DUP_BLOCKS = 0  # down from 6 (window >= 12)


def _norm_line(raw: str) -> str:
    s = raw.strip()
    if not s or s.startswith(("//", "*", "/*")):
        return ""
    return s


def _find_duplicate_blocks(
    paths: list[Path],
    *,
    min_lines: int,
    include_same_file: bool,
) -> list[tuple[int, str, int, int, str, int, int]]:
    file_lines: dict[str, list[tuple[int, str]]] = {}
    for path in paths:
        rel = path.relative_to(ROOT).as_posix()
        normed: list[tuple[int, str]] = []
        for lineno, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            n = _norm_line(raw)
            if n:
                normed.append((lineno, n))
        file_lines[rel] = normed

    windows: dict[tuple[str, ...], list[tuple[str, int]]] = defaultdict(list)
    for rel, lines in file_lines.items():
        for i in range(len(lines) - min_lines + 1):
            key = tuple(lines[j][1] for j in range(i, i + min_lines))
            windows[key].append((rel, i))

    pair_hits: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for occs in windows.values():
        if len(occs) < 2:
            continue
        for a in range(len(occs)):
            for b in range(a + 1, len(occs)):
                f1, i1 = occs[a]
                f2, i2 = occs[b]
                if not include_same_file and f1 == f2:
                    continue
                if f1 == f2 and abs(i1 - i2) < min_lines:
                    continue
                if (f1, i1) > (f2, i2):
                    f1, i1, f2, i2 = f2, i2, f1, i1
                pair_hits[(f1, f2)].append((i1, i2))

    blocks: list[tuple[int, str, int, int, str, int, int]] = []
    for (f1, f2), pairs in sorted(pair_hits.items()):
        pair_set = set(pairs)
        visited: set[tuple[int, int]] = set()
        for i1, i2 in sorted(pairs):
            if (i1, i2) in visited or (i1 - 1, i2 - 1) in pair_set:
                continue
            length = min_lines
            cur1, cur2 = i1, i2
            visited.add((cur1, cur2))
            while (cur1 + 1, cur2 + 1) in pair_set:
                cur1 += 1
                cur2 += 1
                visited.add((cur1, cur2))
                length += 1
            s1, e1 = file_lines[f1][i1][0], file_lines[f1][i1 + length - 1][0]
            s2, e2 = file_lines[f2][i2][0], file_lines[f2][i2 + length - 1][0]
            blocks.append((length, f1, s1, e1, f2, s2, e2))

    blocks.sort(reverse=True)
    return blocks


def test_generatecheck_tokenforms_dedup_ratchet() -> None:
    """`generatecheck.ts` and `tokenforms.ts` must share GPU sampler check helpers with 0 duplicate blocks."""
    paths = [
        RUNTIME_SRC / "benchmark" / "gpu" / "generatecheck.ts",
        RUNTIME_SRC / "gpu" / "tokenforms.ts",
    ]
    blocks = _find_duplicate_blocks(paths, min_lines=6, include_same_file=False)
    assert len(blocks) <= MAX_GPU_CHECK_DUP_BLOCKS, (
        f"generatecheck.ts <-> tokenforms.ts duplicate blocks grew above {MAX_GPU_CHECK_DUP_BLOCKS}: {blocks}"
    )


def test_forward_stateful_layers_dedup_ratchet() -> None:
    """`src/runtime/forward/*.ts` cross-file duplicate blocks must stay at or below the T3162.2.2 ceiling."""
    paths = sorted((RUNTIME_SRC / "forward").glob("*.ts"))
    blocks = _find_duplicate_blocks(paths, min_lines=8, include_same_file=False)
    assert len(blocks) <= MAX_FORWARD_DUP_BLOCKS, (
        f"src/runtime/forward/ duplicate blocks grew above {MAX_FORWARD_DUP_BLOCKS} to {len(blocks)}: {blocks[:10]}"
    )


def test_shaders_dedup_ratchet() -> None:
    """`src/runtime/shaders/*.ts` cross-file and same-file duplicate blocks must stay at or below ceiling."""
    paths = [p for p in sorted((RUNTIME_SRC / "shaders").glob("*.ts")) if p.name != "wgsl-bundle.ts"]
    cross = _find_duplicate_blocks(paths, min_lines=8, include_same_file=False)
    same = _find_duplicate_blocks(paths, min_lines=12, include_same_file=True)
    assert len(cross) <= MAX_SHADERS_CROSS_DUP_BLOCKS, (
        f"src/runtime/shaders/ cross-file duplicate blocks grew above {MAX_SHADERS_CROSS_DUP_BLOCKS}: {cross[:10]}"
    )
    assert len(same) <= MAX_SHADERS_SAME_FILE_DUP_BLOCKS, (
        f"src/runtime/shaders/ same-file duplicate blocks grew above {MAX_SHADERS_SAME_FILE_DUP_BLOCKS}: {same[:10]}"
    )


def test_shared_leaf_helpers_present() -> None:
    """Extracted shared helpers live in existing leaf modules (0 new `.ts` files)."""
    checks = [
        (RUNTIME_SRC / "gpu" / "pipeline-cache.ts", "export function gpuCheckWalk("),
        (RUNTIME_SRC / "forward" / "classic-ops.ts", "export function withRoomStateSnapshot("),
        (RUNTIME_SRC / "forward" / "classic-ops.ts", "export function matvecAdd("),
        (RUNTIME_SRC / "shaders" / "halves.ts", "export function f32ToF16Bits("),
        (RUNTIME_SRC / "shaders" / "kv-q8-0.ts", "export function kvQuantAttnLikeCpu("),
        (RUNTIME_SRC / "shaders" / "sample.ts", "export const applyLogitPenalty"),
        (RUNTIME_SRC / "shaders" / "fused.ts", "export const DP4A_MAIN_HEAD"),
    ]
    for path, needle in checks:
        text = path.read_text(encoding="utf-8")
        assert needle in text, f"Expected shared helper `{needle}` in {path.relative_to(ROOT).as_posix()}"
