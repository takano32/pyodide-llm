import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernels"))
import build as kernel_build


def test_simdkernel_so_deterministic_reproducible_build(tmp_path: Path) -> None:
    """T1102: simdkernel.so is a platform-independent WASM dylink.0 side module; rebuilds must be bit-identical."""
    out_a = tmp_path / "run_a" / "simdkernel.so"
    out_b = tmp_path / "run_b" / "simdkernel.so"
    out_a.parent.mkdir(parents=True, exist_ok=True)
    out_b.parent.mkdir(parents=True, exist_ok=True)

    source = ROOT / "kernels" / "kernel.ts"
    kernel_build.side_module(source, out_a, "simd", use_wasm_opt=True)
    kernel_build.side_module(source, out_b, "simd", use_wasm_opt=True)

    bytes_a = out_a.read_bytes()
    bytes_b = out_b.read_bytes()
    sha_a = hashlib.sha256(bytes_a).hexdigest()
    sha_b = hashlib.sha256(bytes_b).hexdigest()
    assert sha_a == sha_b, f"Non-deterministic simdkernel.so build: {sha_a} != {sha_b}"

    # Verify it also matches the checked-in / built artifact in src/runtime/built/
    built_so = ROOT / "src" / "runtime" / "built" / "simdkernel.so"
    if built_so.exists():
        built_sha = hashlib.sha256(built_so.read_bytes()).hexdigest()
        assert sha_a == built_sha, f"Rebuilt simdkernel.so drifted from src/runtime/built/simdkernel.so ({sha_a} != {built_sha})"

    # Structural invariants: valid WASM magic, dylink.0 first custom section, no data section (id 11)
    assert bytes_a[:4] == b"\x00asm"
    sections = kernel_build.parse_sections(bytes_a)
    assert sections and sections[0][1] == "custom:dylink.0"
    section_ids = [sec_id for sec_id, _, _ in sections]
    assert 11 not in section_ids, "simdkernel.so must not contain a data section (id 11)"

    # Budget compliance
    spec = kernel_build.KERNEL_BUDGETS["simdkernel.so"]
    assert len(bytes_a) <= spec.raw_bytes
