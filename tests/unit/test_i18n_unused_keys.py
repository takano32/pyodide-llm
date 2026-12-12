"""Contract tests for EN/JA i18n key parity and unused translation key detection (T1479)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCALES_DIR = ROOT / "src" / "page" / "locales"
EN_LOCALE = LOCALES_DIR / "en.ts"
JA_LOCALE = LOCALES_DIR / "ja.ts"

SCAN_SUFFIXES = frozenset({".ts", ".tsx", ".html"})
LOCALE_KEY_RE = re.compile(r"""^\s*['"]([a-zA-Z0-9_.-]+)['"]\s*:""", re.MULTILINE)
TEMPLATE_PREFIX_RE = re.compile(r"""`([a-zA-Z0-9_.-]+\.)\$\{""")

# Baseline of keys currently unreferenced across src/, index.html, decide/, and benchmark/.
# New unused keys fail the test; removing or wiring up any key below requires shrinking this set.
KNOWN_UNUSED_KEYS: frozenset[str] = frozenset(
    {
        "bench.modelLabel",
        "bench.storageLabel",
        "bench.title",
        "chat.clear",
        "chat.compareToggle",
        "chat.diagnosticsToggle",
        "chat.settings",
        "chat.stop",
        "decide.run",
        "decide.title",
        "nav.decide",
        "status.error",
        "status.generating",
        "status.loadingModel",
        "status.progress",
        "status.ready",
    }
)


def parse_locale_keys(locale_path: Path) -> list[str]:
    """Extract all translation keys from a TypeScript locale catalog file."""
    text = locale_path.read_text(encoding="utf-8")
    return LOCALE_KEY_RE.findall(text)


def iter_scan_files(root: Path = ROOT) -> list[Path]:
    """Collect .ts, .tsx, and .html files under src/, index.html, decide/, benchmark/ excluding locales."""
    locales_resolved = (root / "src" / "page" / "locales").resolve()
    files: list[Path] = []
    index_html = root / "index.html"
    if index_html.is_file():
        files.append(index_html)
    for rel_dir in ("src", "decide", "benchmark"):
        base = root / rel_dir
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in SCAN_SUFFIXES:
                continue
            if path.resolve().is_relative_to(locales_resolved):
                continue
            files.append(path)
    return files


def find_unused_i18n_keys(
    keys: Iterable[str],
    files: Iterable[Path],
    *,
    dynamic_prefixes: Iterable[str] = (),
) -> set[str]:
    """Return translation keys not referenced literally or via a dynamic template prefix."""
    corpus_parts: list[str] = []
    detected_prefixes: set[str] = set(dynamic_prefixes)
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        corpus_parts.append(text)
        detected_prefixes.update(TEMPLATE_PREFIX_RE.findall(text))
    corpus = "\n".join(corpus_parts)

    unused: set[str] = set()
    for key in keys:
        if any(key.startswith(prefix) for prefix in detected_prefixes):
            continue
        if f'"{key}"' in corpus or f"'{key}'" in corpus or f"`{key}`" in corpus:
            continue
        unused.add(key)
    return unused


def test_en_and_ja_locale_key_parity() -> None:
    en_keys = parse_locale_keys(EN_LOCALE)
    ja_keys = parse_locale_keys(JA_LOCALE)

    assert en_keys, f"No translation keys parsed from {EN_LOCALE}"
    assert len(en_keys) == len(set(en_keys)), "Duplicate keys found in en.ts"
    assert len(ja_keys) == len(set(ja_keys)), "Duplicate keys found in ja.ts"

    en_set = set(en_keys)
    ja_set = set(ja_keys)
    missing_in_ja = sorted(en_set - ja_set)
    missing_in_en = sorted(ja_set - en_set)
    assert en_set == ja_set, (
        f"EN/JA locale key mismatch: missing_in_ja={missing_in_ja}, missing_in_en={missing_in_en}"
    )


def test_no_new_unused_i18n_keys() -> None:
    en_keys = parse_locale_keys(EN_LOCALE)
    scan_files = iter_scan_files(ROOT)
    assert scan_files, "Expected source/HTML files to scan for i18n key references"

    unused = find_unused_i18n_keys(en_keys, scan_files)
    new_unused = sorted(unused - KNOWN_UNUSED_KEYS)
    assert not new_unused, f"New unused i18n keys detected: {new_unused}"

    stale_baseline = sorted(KNOWN_UNUSED_KEYS - unused)
    assert not stale_baseline, (
        f"KNOWN_UNUSED_KEYS contains keys that are now referenced or removed; prune them: {stale_baseline}"
    )


def test_unused_key_detector_catches_unused_and_respects_dynamic_prefixes(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text('<button data-i18n="chat.send">Send</button>\n', encoding="utf-8")
    src_dir = tmp_path / "src" / "page"
    locales_dir = src_dir / "locales"
    locales_dir.mkdir(parents=True)
    (locales_dir / "en.ts").write_text(
        'export const en = {\n  "chat.send": "Send",\n  "orphan.key": "Orphan",\n};\n',
        encoding="utf-8",
    )
    (src_dir / "app.ts").write_text(
        'const mode = "webgpu";\nconst msg = t(`hint.firstInference.${mode}`);\nconst label = t("nav.chat");\n',
        encoding="utf-8",
    )

    files = iter_scan_files(tmp_path)
    assert all("locales" not in p.parts for p in files)

    keys = [
        "chat.send",
        "nav.chat",
        "hint.firstInference.webgpu",
        "hint.firstInference.cpuSingle",
        "orphan.key",
    ]
    assert find_unused_i18n_keys(keys, files) == {"orphan.key"}
