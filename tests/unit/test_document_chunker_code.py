"""T1263: Structure-aware code (Python/TS/Rust/Markdown) chunking and overlap boundary tests."""
from __future__ import annotations

import pytest
from engine.document_chunker import (
    chunk_structured_code,
    detect_source_kind,
    find_structural_boundaries,
)


def test_detect_source_kind() -> None:
    assert detect_source_kind("engine/rag.py") == "python"
    assert detect_source_kind("src/page/audio.ts") == "typescript"
    assert detect_source_kind("src/App.tsx") == "typescript"
    assert detect_source_kind("crates/simd/src/lib.rs") == "rust"
    assert detect_source_kind("docs/README.md") == "markdown"
    assert detect_source_kind("notes.txt") == "plain"


def test_python_decorator_and_function_boundaries_not_split_mid_def() -> None:
    code = (
        "import math\n\n"
        "@staticmethod\n"
        "def alpha(x: int) -> int:\n"
        "    total = 0\n"
        "    for i in range(x):\n"
        "        total += i\n"
        "    return total\n\n"
        "async def beta(name: str) -> str:\n"
        "    return f'hello {name}'\n\n"
        "class Gamma:\n"
        "    def run(self) -> int:\n"
        "        return 42\n"
    )
    bounds = find_structural_boundaries(code, "python")
    assert [sym for _, sym in bounds] == ["alpha", "beta", "Gamma"]
    # Decorator @staticmethod stays attached to alpha
    assert code[bounds[0][0] :].startswith("@staticmethod\ndef alpha")

    chunks = chunk_structured_code(code, filename="sample.py", chunk_size=140, overlap=0)
    assert len(chunks) >= 2
    assert any("@staticmethod\ndef alpha" in c.text and "return total" in c.text for c in chunks)
    assert any("class Gamma:" in c.text and "return 42" in c.text for c in chunks)
    assert all(c.kind == "python" for c in chunks)
    assert all(1 <= c.start_line <= c.end_line for c in chunks)


def test_typescript_and_rust_structural_boundaries() -> None:
    ts_code = (
        "export interface Config {\n  maxTokens: number;\n}\n\n"
        "export async function loadModel(url: string): Promise<void> {\n"
        "  await fetch(url);\n"
        "}\n\n"
        "export const formatRate = (n: number) => `${n.toFixed(1)} tok/s`;\n"
    )
    ts_bounds = find_structural_boundaries(ts_code, "typescript")
    assert [sym for _, sym in ts_bounds] == ["Config", "loadModel", "formatRate"]
    ts_chunks = chunk_structured_code(ts_code, filename="loader.ts", chunk_size=100, overlap=20)
    assert len(ts_chunks) >= 2
    assert all(c.kind == "typescript" for c in ts_chunks)

    rs_code = (
        "pub struct KernelConfig {\n    pub block_size: usize,\n}\n\n"
        "pub fn quantize_q4(data: &[f32]) -> Vec<u8> {\n"
        "    data.iter().map(|v| (*v as u8)).collect()\n"
        "}\n\n"
        "impl KernelConfig {\n"
        "    pub fn default_size() -> usize { 64 }\n"
        "}\n"
    )
    rs_bounds = find_structural_boundaries(rs_code, "rust")
    assert [sym for _, sym in rs_bounds] == ["KernelConfig", "quantize_q4", "KernelConfig"]
    rs_chunks = chunk_structured_code(rs_code, filename="quant.rs", chunk_size=110, overlap=0)
    assert len(rs_chunks) >= 2
    assert any("pub fn quantize_q4" in c.text and ".collect()" in c.text for c in rs_chunks)


def test_markdown_headings_ignore_comments_inside_fenced_code_blocks() -> None:
    md = (
        "# Architecture\n\n"
        "Overview paragraph.\n\n"
        "```python\n"
        "# Not a markdown heading!\n"
        "def inside_fence():\n"
        "    return 1\n"
        "```\n\n"
        "## WebGPU Kernels\n\n"
        "Details about quantized GEMV kernels.\n\n"
        "### Mobile Memory Budget\n\n"
        "Limits for 4GB and 8GB devices.\n"
    )
    bounds = find_structural_boundaries(md, "markdown")
    assert [sym for _, sym in bounds] == ["Architecture", "WebGPU Kernels", "Mobile Memory Budget"]

    chunks = chunk_structured_code(md, filename="guide.md", chunk_size=130, overlap=0)
    assert len(chunks) >= 2
    # Fenced block stays intact inside the Architecture section chunk
    arch_chunks = [c for c in chunks if "```python" in c.text]
    assert len(arch_chunks) == 1
    assert "# Not a markdown heading!" in arch_chunks[0].text
    assert "```" in arch_chunks[0].text.split("```python", 1)[1]


def test_oversized_function_subdivision_and_overlap_invariants() -> None:
    lines = ["def huge_fn(x: int) -> int:"] + [f"    x += {i}  # step {i}" for i in range(40)] + ["    return x"]
    code = "\n".join(lines) + "\n"
    chunks = chunk_structured_code(code, filename="big.py", chunk_size=200, overlap=50)
    assert len(chunks) >= 3
    for i in range(len(chunks) - 1):
        assert chunks[i + 1].start_char > chunks[i].start_char
        assert chunks[i + 1].start_char < chunks[i].end_char, "consecutive chunks must overlap"
        assert chunks[i].end_char - chunks[i + 1].start_char <= 50, "overlap must not exceed configured limit"
        assert chunks[i].symbol == "huge_fn"
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == len(lines)


def test_chunk_structured_code_edge_cases() -> None:
    assert chunk_structured_code("   \n\n  ", filename="empty.py") == []
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_structured_code("def a(): pass", chunk_size=0)
    with pytest.raises(ValueError, match="overlap"):
        chunk_structured_code("def a(): pass", chunk_size=100, overlap=100)
