"""T3163.2.1: Regression ratchet for splitting the 4 large Layer 3 UI modules.

Guards:
- Line-count ceilings for the 4 entry modules (<= 450 lines each).
- Existence and line-count ceilings for all extracted submodules under src/page/.
- Strict TypeScript & DOM hygiene across all 15 files (0 innerHTML assignments,
  0 @ts-ignore/@ts-expect-error/@ts-nocheck, 0 explicit `any`).
- Preservation of AbortController `{ signal }` cleanup in src/page/audio.ts.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE_DIR = ROOT / "src" / "page"

ENTRY_MODULE_CEILINGS: dict[str, int] = {
    "src/page/mobile-ui.ts": 450,
    "src/page/audio.ts": 450,
    "src/page/markdown-enhance.ts": 450,
    "src/page/voice.ts": 450,
}

SUBMODULE_CEILINGS: dict[str, int] = {
    "src/page/mobile-ui-geometry.ts": 350,
    "src/page/mobile-ui-scroll.ts": 180,
    "src/page/mobile-ui-lifecycle.ts": 220,
    "src/page/audio-constraints.ts": 200,
    "src/page/audio-recorder.ts": 330,
    "src/page/audio-level-meter.ts": 180,
    "src/page/audio-pcm.ts": 240,
    "src/page/audio-ui-dom.ts": 280,
    "src/page/markdown/enhance-types.ts": 60,
    "src/page/voice-tts.ts": 400,
    "src/page/voice-env.ts": 140,
}

ALL_SPLIT_FILES: dict[str, int] = {
    **ENTRY_MODULE_CEILINGS,
    **SUBMODULE_CEILINGS,
}

INNER_HTML_ASSIGN_RE = re.compile(r"\.innerHTML\s*=")
TS_DIRECTIVE_RE = re.compile(r"@ts-(?:ignore|expect-error|nocheck)\b")
ANY_ANNOTATION_RE = re.compile(r":\s*any\b|\bas\s+any\b|<any>")


def _line_count(rel_path: str) -> int:
    path = ROOT / rel_path
    assert path.is_file(), f"Missing split module: {rel_path}"
    return len(path.read_text(encoding="utf-8").splitlines())


def test_entry_modules_within_450_line_ceiling() -> None:
    violations: list[str] = []
    for rel_path, ceiling in ENTRY_MODULE_CEILINGS.items():
        lines = _line_count(rel_path)
        if lines > ceiling:
            violations.append(f"{rel_path}: {lines} lines > ceiling {ceiling}")
    assert not violations, "Entry module line-count ceiling exceeded:\n" + "\n".join(violations)


def test_extracted_submodules_exist_and_within_ceilings() -> None:
    violations: list[str] = []
    for rel_path, ceiling in SUBMODULE_CEILINGS.items():
        lines = _line_count(rel_path)
        if lines > ceiling:
            violations.append(f"{rel_path}: {lines} lines > ceiling {ceiling}")
    assert not violations, "Submodule line-count ceiling exceeded:\n" + "\n".join(violations)


def test_split_modules_preserve_strict_ts_and_dom_hygiene() -> None:
    violations: list[str] = []
    for rel_path in ALL_SPLIT_FILES:
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        if INNER_HTML_ASSIGN_RE.search(text):
            violations.append(f"{rel_path}: contains .innerHTML = assignment")
        if TS_DIRECTIVE_RE.search(text):
            violations.append(f"{rel_path}: contains @ts-ignore/@ts-expect-error/@ts-nocheck")
        if ANY_ANNOTATION_RE.search(text):
            violations.append(f"{rel_path}: contains explicit `any`")
    assert not violations, "Hygiene violations in split UI modules:\n" + "\n".join(violations)


def test_entry_modules_reexport_extracted_submodules() -> None:
    mobile_src = (ROOT / "src/page/mobile-ui.ts").read_text(encoding="utf-8")
    for sub in ("./mobile-ui-geometry.ts", "./mobile-ui-scroll.ts", "./mobile-ui-lifecycle.ts"):
        assert sub in mobile_src, f"src/page/mobile-ui.ts must import/re-export {sub}"

    audio_src = (ROOT / "src/page/audio.ts").read_text(encoding="utf-8")
    for sub in (
        "./audio-constraints.ts",
        "./audio-recorder.ts",
        "./audio-level-meter.ts",
        "./audio-pcm.ts",
        "./audio-ui-dom.ts",
    ):
        assert sub in audio_src, f"src/page/audio.ts must import/re-export {sub}"
    assert "AbortController" in audio_src, "src/page/audio.ts must retain AbortController cleanup"

    md_src = (ROOT / "src/page/markdown-enhance.ts").read_text(encoding="utf-8")
    assert "./markdown/enhance-types.ts" in md_src, "src/page/markdown-enhance.ts must use ./markdown/enhance-types.ts"

    voice_src = (ROOT / "src/page/voice.ts").read_text(encoding="utf-8")
    for sub in ("./voice-tts.ts", "./voice-env.ts"):
        assert sub in voice_src, f"src/page/voice.ts must import/re-export {sub}"
