"""Contract tests for T3155.2.2: cross-chunk module duplication ceilings in dist/_astro/*.js."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIST_ASTRO = ROOT / "dist" / "_astro"
VITE_CONFIG = ROOT / "vite.config.ts"

REGION_START_RE = re.compile(r"^//#region (.+)$", re.MULTILINE)
REGION_END_RE = re.compile(r"^//#endregion$", re.MULTILINE)
TS_COMMENT_OR_STRING_RE = re.compile(
    r"/\*[\s\S]*?\*/|//[^\n]*|'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|`(?:\\.|[^`\\])*`"
)

# Baseline before T3155.2.2:
#   - 38 duplicated //#region modules across dist/_astro/*.js
#   - 81 extra module copies
#   - 690,690 wasted bytes (excluding the largest copy of each module)
# After T3155.2.2 worker shared chunk deduplication (keeping gpu.<hash>.js self-contained):
#   - 32 duplicated modules (all 32 have one copy in gpu.<hash>.js)
#   - 33 extra module copies
#   - ~319,678 wasted bytes
# T3160.1.3 wired src/runtime/gpu/timing.ts into both benchmark-gpu and self-contained gpu (+1 module/copy).
MAX_DUPLICATED_MODULES = 33
MAX_EXTRA_MODULE_COPIES = 34
MAX_WASTED_BYTES = 340_000

# Key modules capped at <= 2 copies (shared worker chunk + self-contained gpu.<hash>.js).
MAX_TWO_COPY_MODULES: tuple[str, ...] = (
    "src/runtime/shaders/wgsl-bundle.ts",
    "src/runtime/gpu/pipeline-cache.ts",
    "src/runtime/failure.ts",
    "src/runtime/forward/sparse-attn.ts",
    "src/runtime/shaders/moe.ts",
    "src/runtime/shaders/mxfp4.ts",
    "src/runtime/shaders/sparse-attn.ts",
    "src/runtime/shaders/superblocks.ts",
    "src/runtime/shaders/attention.ts",
    "src/runtime/shaders/attentionvec.ts",
    "src/runtime/shaders/sample.ts",
    "src/runtime/shaders/engine.ts",
)

# Non-GPU shared modules must not be duplicated across worker chunks at all (<= 1 copy).
SINGLE_COPY_MODULES: tuple[str, ...] = (
    "src/runtime/jobs.ts",
    "src/runtime/built/facts/blocks.ts",
    "src/runtime/built.ts",
    "src/runtime/updated.ts",
    "src/runtime/forward/classic-ops.ts",
    "src/runtime/forward/ergo.ts",
    "src/runtime/shaders/vit.ts",
)


def _scan_dist_regions() -> dict[str, list[tuple[str, int]]]:
    assert DIST_ASTRO.is_dir(), (
        f"Missing build output directory {DIST_ASTRO}; run `npm run build` first."
    )
    js_files = sorted(DIST_ASTRO.glob("*.js"))
    assert js_files, f"No .js files found in {DIST_ASTRO}; run `npm run build` first."

    mod_to_chunks: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for path in js_files:
        text = path.read_text(encoding="utf-8")
        if "//#region " not in text:
            continue
        for match in REGION_START_RE.finditer(text):
            module_name = match.group(1).strip()
            end_match = REGION_END_RE.search(text, match.end())
            region_bytes = (end_match.end() - match.start()) if end_match is not None else 0
            mod_to_chunks[module_name].append((path.name, region_bytes))
    return dict(mod_to_chunks)


def test_cross_chunk_duplicate_module_ceilings() -> None:
    mod_to_chunks = _scan_dist_regions()
    assert mod_to_chunks, "Expected unminified worker chunks with //#region markers in dist/_astro/"

    duplicated = {mod: chunks for mod, chunks in mod_to_chunks.items() if len(chunks) > 1}
    extra_copies = sum(len(chunks) - 1 for chunks in duplicated.values())
    wasted_bytes = sum(
        sum(size for _, size in sorted(chunks, key=lambda item: -item[1])[1:])
        for chunks in duplicated.values()
    )

    assert len(duplicated) <= MAX_DUPLICATED_MODULES, (
        f"Duplicated module count regressed: {len(duplicated)} > {MAX_DUPLICATED_MODULES}. "
        f"Modules: {sorted(duplicated)}"
    )
    assert extra_copies <= MAX_EXTRA_MODULE_COPIES, (
        f"Extra cross-chunk module copies regressed: {extra_copies} > {MAX_EXTRA_MODULE_COPIES}."
    )
    assert wasted_bytes <= MAX_WASTED_BYTES, (
        f"Cross-chunk wasted bytes regressed: {wasted_bytes:,} > {MAX_WASTED_BYTES:,}."
    )


def test_key_shared_modules_stay_at_or_below_cap() -> None:
    mod_to_chunks = _scan_dist_regions()

    for module_name in MAX_TWO_COPY_MODULES:
        chunks = mod_to_chunks.get(module_name, [])
        assert chunks, f"Expected {module_name} to appear in built dist/_astro/*.js chunks"
        assert len(chunks) <= 2, (
            f"{module_name} duplicated across {len(chunks)} chunks (cap 2): "
            f"{[name for name, _ in chunks]}"
        )

    for module_name in SINGLE_COPY_MODULES:
        chunks = mod_to_chunks.get(module_name, [])
        assert chunks, f"Expected {module_name} to appear in built dist/_astro/*.js chunks"
        assert len(chunks) <= 1, (
            f"{module_name} must not be duplicated across worker chunks (cap 1): "
            f"{[name for name, _ in chunks]}"
        )


def test_vite_config_worker_shared_chunks_and_ts_hygiene() -> None:
    assert VITE_CONFIG.is_file(), f"Missing {VITE_CONFIG}"
    text = VITE_CONFIG.read_text(encoding="utf-8")

    assert "workerSharedChunks" in text
    assert "codeSplitting:" in text
    assert "minifyInternalExports: false" in text

    # Strict TS hygiene in vite.config.ts code (excluding comments/strings): 0 any, 0 !, 0 casts.
    code_only = TS_COMMENT_OR_STRING_RE.sub(" ", text)
    assert re.search(r":\s*any\b", code_only) is None, "vite.config.ts must not use `any`"
    assert re.search(r"\w!\.", code_only) is None, "vite.config.ts must not use non-null assertions"
    assert re.search(r"\bas\s+\w+", code_only) is None, "vite.config.ts must not use `as` casts"
