"""T3155.2.3: Unit tests for safe WGSL comment & whitespace minification in `scripts/build_wgsl.py`."""

from __future__ import annotations

from pathlib import Path

from scripts import build_wgsl, validate_wgsl


def test_minify_wgsl_strips_line_and_block_comments_and_whitespace() -> None:
    sample = """
    // @module demo
    /* Leading block comment
       spanning multiple lines
       /* nested WGSL block comment */
       still inside outer comment */

    struct Params {
        n: u32,   // element count
        scale: f32,
    }

    @group(0)   @binding(0) var<uniform> params: Params;
    @group(0) @binding(1) var<storage, read_write> out: array<f32>;

    @compute @workgroup_size(64, 1, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let/*inline*/idx = gid.x;
        if (idx >= params.n) {
            return;
        }
        let val = f32(idx) / 2.0 + params.scale * 3.0 - 1.0;
        out[idx] = val; // store result
    }
    """
    minified = build_wgsl.minify_wgsl(sample)

    assert len(minified) < len(sample)
    assert "//" not in minified
    assert "/*" not in minified
    assert "*/" not in minified
    assert "\n\n" not in minified
    for line in minified.splitlines():
        assert line == line.strip()
        assert "  " not in line

    # Critical WGSL syntax and token boundaries preserved.
    assert "struct Params {" in minified
    assert "@group(0) @binding(0) var<uniform> params: Params;" in minified
    assert "@group(0) @binding(1) var<storage, read_write> out: array<f32>;" in minified
    assert "@compute @workgroup_size(64, 1, 1)" in minified
    assert "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {" in minified
    assert "let idx = gid.x;" in minified
    assert "let val = f32(idx) / 2.0 + params.scale * 3.0 - 1.0;" in minified
    assert "out[idx] = val;" in minified


def test_minify_wgsl_preserves_token_boundaries_and_operators() -> None:
    sample = "let a = x/y; /* multi\nline */ let b = a >> 1u; let c = vec2<vec2<f32>>();"
    minified = build_wgsl.minify_wgsl(sample)
    assert minified == "let a = x/y;\nlet b = a >> 1u; let c = vec2<vec2<f32>>();"


def test_minify_wgsl_all_repo_modules_reduce_bytes_and_stay_valid() -> None:
    wgsl_files = sorted(build_wgsl.WGSL_DIR.glob("*.wgsl"))
    assert len(wgsl_files) >= 25

    total_raw_bytes = 0
    total_min_bytes = 0

    for wgsl_file in wgsl_files:
        raw = wgsl_file.read_text(encoding="utf-8")
        minified = build_wgsl.minify_wgsl(raw)

        raw_bytes = len(raw.encode("utf-8"))
        min_bytes = len(minified.encode("utf-8"))
        total_raw_bytes += raw_bytes
        total_min_bytes += min_bytes

        assert min_bytes > 0, f"{wgsl_file.name} minified to empty"
        assert min_bytes < raw_bytes, f"{wgsl_file.name} did not shrink ({min_bytes} >= {raw_bytes})"
        assert "//" not in minified, f"{wgsl_file.name} retained line comment"
        assert "/*" not in minified, f"{wgsl_file.name} retained block comment"

        # Static WGSL structural validation passes on the minified shader module.
        struct_errors = validate_wgsl.validate_static(
            {
                "name": wgsl_file.name,
                "code": f"// @module {wgsl_file.stem}\n{minified}",
                "kind": "module",
            }
        )
        assert struct_errors == [], f"{wgsl_file.name} failed structural validation: {struct_errors}"

    assert total_min_bytes < total_raw_bytes


def test_build_wgsl_applies_minification_without_modifying_source_files(tmp_path: Path) -> None:
    wgsl_dir = tmp_path / "wgsl"
    wgsl_dir.mkdir()
    original_src = "// @module sample\n/* header */\nfn sample(x: f32) -> f32 {\n    return   x * 2.0;\n}\n"
    src_path = wgsl_dir / "sample.wgsl"
    src_path.write_text(original_src, encoding="utf-8")

    bundle_path = tmp_path / "wgsl-bundle.ts"
    modules, nbytes = build_wgsl.build_wgsl_bundle(
        check_only=False,
        wgsl_dir=wgsl_dir,
        bundle_path=bundle_path,
    )

    assert modules == ["sample"]
    assert nbytes > 0
    # Source .wgsl file on disk remains untouched.
    assert src_path.read_text(encoding="utf-8") == original_src

    bundle_text = bundle_path.read_text(encoding="utf-8")
    assert "// @module sample" not in bundle_text
    assert "/* header */" not in bundle_text
    assert "return x * 2.0;" in bundle_text
