"""Dependency audit & unpinned-latest policy gate for package.json (T1434)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG_JSON = ROOT / "package.json"

# Packages referenced via CLI binary name or implicit TypeScript @types resolution
IMPLICIT_OR_BIN_ALIASES: dict[str, tuple[str, ...]] = {
    "@biomejs/biome": ("biome",),
    "@types/node": ('"node"',),
    "@types/dompurify": ("dompurify",),
    "@types/katex": ("katex",),
    "assemblyscript": ("asc", "assemblyscript"),
    "typescript": ("tsc", "typescript"),
}


def _repo_text_corpus() -> str:
    chunks: list[str] = []
    for pat in ("src/**/*", "tests/**/*", "scripts/**/*", "kernels/**/*", ".github/**/*", "*.ts", "*.json", "Makefile"):
        for path in ROOT.glob(pat):
            if not path.is_file() or path.name == "package-lock.json":
                continue
            if any(part in path.parts for part in ("node_modules", ".git", "dist", ".tmp", "built")):
                continue
            chunks.append(path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def test_all_dependencies_follow_unpinned_latest_policy() -> None:
    pkg = json.loads(PKG_JSON.read_text(encoding="utf-8"))
    deps: dict[str, str] = pkg.get("dependencies", {})
    dev_deps: dict[str, str] = pkg.get("devDependencies", {})

    assert not (set(deps) & set(dev_deps)), f"Duplicate packages across deps & devDeps: {set(deps) & set(dev_deps)}"
    pinned = {k: v for k, v in {**deps, **dev_deps}.items() if v != "latest"}
    assert pinned == {}, f"Dependencies must stay unpinned ('latest'), found pinned: {pinned}"


def test_every_dev_dependency_is_referenced() -> None:
    pkg = json.loads(PKG_JSON.read_text(encoding="utf-8"))
    dev_deps: dict[str, str] = pkg.get("devDependencies", {})
    # Exclude package.json itself from corpus so self-listing does not count
    corpus = _repo_text_corpus().replace(PKG_JSON.read_text(encoding="utf-8"), "")
    scripts_text = json.dumps(pkg.get("scripts", {}))
    searchable = corpus + "\n" + scripts_text

    unused: list[str] = []
    for name in sorted(dev_deps):
        tokens = (name, *IMPLICIT_OR_BIN_ALIASES.get(name, ()))
        if not any(tok in searchable for tok in tokens):
            unused.append(name)
    assert unused == [], f"Unused devDependencies detected in package.json: {unused}"
