from __future__ import annotations

import json
from pathlib import Path

from scripts.bundle_size_report import (
    collect_dist_sizes,
    diff_snapshots,
    logical_chunk_name,
    main,
    render_markdown_summary,
)


def test_logical_chunk_name_strips_vite_hashes() -> None:
    assert logical_chunk_name("_astro/main.8tTUfxrz.js") == "_astro/main.js"
    assert logical_chunk_name("_astro/katex.C9iWkyHN.css") == "_astro/katex.css"
    assert logical_chunk_name("index.html") == "index.html"


def test_collect_diff_and_render_markdown(tmp_path: Path) -> None:
    dist_a = tmp_path / "dist_a"
    (dist_a / "_astro").mkdir(parents=True)
    (dist_a / "index.html").write_text("<html><body>v1</body></html>", encoding="utf-8")
    (dist_a / "_astro" / "main.AAAA1111.js").write_text("console.log('v1');", encoding="utf-8")
    (dist_a / "_astro" / "main.BBBB2222.css").write_text("body{color:black}", encoding="utf-8")

    snap_a = collect_dist_sizes(dist_a)
    assert snap_a["totals"]["files"] == 3
    assert "_astro/main.js" in snap_a["chunks"]
    assert snap_a["chunks"]["_astro/main.js"]["gzip"] > 0

    dist_b = tmp_path / "dist_b"
    (dist_b / "_astro").mkdir(parents=True)
    (dist_b / "index.html").write_text("<html><body>v1</body></html>", encoding="utf-8")
    (dist_b / "_astro" / "main.CCCC3333.js").write_text("console.log('v2' + 'x'.repeat(200));", encoding="utf-8")
    (dist_b / "_astro" / "extra.DDDD4444.js").write_text("export const x = 1;", encoding="utf-8")

    snap_b = collect_dist_sizes(dist_b)
    diff = diff_snapshots(snap_a, snap_b)
    by_chunk = {e["chunk"]: e for e in diff["entries"]}
    assert by_chunk["_astro/main.js"]["status"] == "changed"
    assert by_chunk["_astro/extra.js"]["status"] == "added"
    assert by_chunk["_astro/main.css"]["status"] == "removed"
    assert by_chunk["index.html"]["status"] == "unchanged"

    md = render_markdown_summary(snap_b, diff=diff)
    assert "## Bundle Size Report (`dist/`)" in md
    assert "### Changed Chunks" in md
    assert "`_astro/main.js`" in md
    assert "`_astro/extra.js`" in md

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    base_json = tmp_path / "base.json"
    base_json.write_text(json.dumps(snap_a), encoding="utf-8")
    rc = main(["--dist", str(dist_b), "--baseline", str(base_json), "--out", str(out_json), "--markdown", str(out_md)])
    assert rc == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["totals"]["files"] == 3
    assert "Changed Chunks" in out_md.read_text(encoding="utf-8")
