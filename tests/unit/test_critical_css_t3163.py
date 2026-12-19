"""Regression tests for T3163.1.1: deferring initially-hidden CSS out of chat-critical.css.

Baseline measurements before T3163.1.1:
- Expanded src/styles/chat-critical.css raw source: 44,098 bytes
- Built dist/_astro/main.*.css minified bundle:     33,213 bytes

After T3163.1.1:
- Expanded src/styles/chat-critical.css raw source: 27,741 bytes (-16,357 B / -37.1%)
- Built dist/_astro/main.*.css minified bundle:     20,325 bytes (-12,888 B / -38.8%)
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STYLES_DIR = ROOT / "src" / "styles"
DIST_ASTRO_DIR = ROOT / "dist" / "_astro"

IMPORT_RE = re.compile(r'@import\s+["\']([^"\']+)["\']\s*;')

CRITICAL_RAW_BYTE_CEILING = 30_000
MAIN_CSS_MINIFIED_BYTE_CEILING = 23_000


def expand_css(entry: Path, seen: set[Path] | None = None) -> str:
    """Recursively inline local @import rules for a stylesheet."""
    visited = set() if seen is None else seen
    resolved = entry.resolve()
    if resolved in visited:
        return ""
    visited.add(resolved)
    text = resolved.read_text(encoding="utf-8")

    def _replace(match: re.Match[str]) -> str:
        target = (resolved.parent / match.group(1)).resolve()
        return expand_css(target, visited)

    return IMPORT_RE.sub(_replace, text)


def test_chat_critical_import_graph_defers_drawer_and_overlays() -> None:
    critical_barrel = (STYLES_DIR / "chat-critical.css").read_text(encoding="utf-8")
    panels_css = (STYLES_DIR / "chat" / "panels.css").read_text(encoding="utf-8")
    chat_barrel = (STYLES_DIR / "chat.css").read_text(encoding="utf-8")

    assert '@import "./chat/drawer.css";' not in critical_barrel
    assert '@import "./chat/panels.css";' not in critical_barrel
    assert '@import "./chat/overlays.css";' not in critical_barrel

    assert '@import "./overlays.css";' in panels_css
    assert '@import "./drawer.css";' in panels_css

    # chat.css must continue to re-export both critical and deferred partials for contract tests
    for partial in ("./chat/base.css", "./chat/messages.css", "./chat/composer.css", "./chat/drawer.css", "./chat/panels.css", "./chat/mobile.css"):
        assert f'@import "{partial}";' in chat_barrel


def test_expanded_chat_critical_stays_below_reduced_byte_ceiling() -> None:
    expanded = expand_css(STYLES_DIR / "chat-critical.css")
    byte_size = len(expanded.encode("utf-8"))
    assert byte_size <= CRITICAL_RAW_BYTE_CEILING, (
        f"Expanded chat-critical.css grew to {byte_size} bytes (ceiling: {CRITICAL_RAW_BYTE_CEILING} bytes)"
    )

    # Deferred initially-hidden / post-inference selectors must not leak back into critical CSS
    for deferred_selector in (
        ".history-drawer",
        ".attach-sheet-title",
        ".attach-action-btn",
        ".code-block-wrap",
        ".katex-display",
        ".md-table-wrap",
        ".bench-title",
        ".quick-translate-btn",
        ".first-inference-hint",
        "#structured-tools",
        ".offline-banner",
    ):
        assert deferred_selector not in expanded or (
            deferred_selector == ".history-drawer" and "@media (display-mode: standalone)" in expanded
        ), f"Deferred selector {deferred_selector} leaked into critical CSS"


def test_critical_css_retains_initial_paint_mobile_and_a11y_guards() -> None:
    expanded = expand_css(STYLES_DIR / "chat-critical.css")
    for required in (
        ":focus-visible",
        ".history-toggle",
        "body.keyboard-open",
        "@media (max-width: 640px) and (max-height: 440px)",
        '.sheet[data-popover-fallback="true"]:not([data-open="true"])',
        "#vision[hidden]",
        ".scroll-to-bottom-btn[hidden]",
        ".branch-bar[data-has-response=\"false\"]",
    ):
        assert required in expanded, f"Critical CSS missing initial-paint guard: {required}"


def test_deferred_panels_bundle_contains_moved_rules() -> None:
    deferred_expanded = expand_css(STYLES_DIR / "chat" / "panels.css")
    for moved_selector in (
        ".history-drawer",
        ".offline-banner",
        ".sheet::backdrop",
        ".attach-sheet-title",
        ".attach-action-btn",
        "#load[open] > #load-stats",
        ".scroll-to-bottom-btn",
        "#structured-tools",
        ".markdown .code-block-wrap",
        ".markdown .katex-display",
        ".markdown .md-table-wrap",
        ".bench-title",
        ".quick-translate-btn",
        ".first-inference-hint",
        ".branch-bar button",
        '#rag-bar[data-has-items="true"]',
    ):
        assert moved_selector in deferred_expanded, f"Deferred panels.css graph missing moved rule: {moved_selector}"


def test_built_main_css_stays_below_reduced_byte_ceiling() -> None:
    if not DIST_ASTRO_DIR.is_dir():
        pytest.skip('dist/_astro not built yet')
    main_css_files = sorted(DIST_ASTRO_DIR.glob("main.*.css"))
    panels_css_files = sorted(DIST_ASTRO_DIR.glob("panels.*.css"))
    assert main_css_files, "Expected built dist/_astro/main.*.css bundle"
    assert panels_css_files, "Expected built dist/_astro/panels.*.css bundle"

    main_css = main_css_files[0].read_text(encoding="utf-8")
    panels_css = panels_css_files[0].read_text(encoding="utf-8")

    main_bytes = len(main_css.encode("utf-8"))
    assert main_bytes <= MAIN_CSS_MINIFIED_BYTE_CEILING, (
        f"Built {main_css_files[0].name} grew to {main_bytes} bytes (ceiling: {MAIN_CSS_MINIFIED_BYTE_CEILING} bytes)"
    )

    for moved_selector in (".attach-sheet-title", ".code-block-wrap", ".bench-title", ".quick-translate-btn", ".offline-banner"):
        assert moved_selector not in main_css, f"Built main.css unexpectedly contains deferred selector {moved_selector}"
        assert moved_selector in panels_css, f"Built panels.css missing deferred selector {moved_selector}"
