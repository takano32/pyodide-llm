"""T3140.2.2: Automated audit of kernels/ sources, build reproducibility, and WASM-vs-NumPy parity.

Audits all files under `kernels/` for:
- Build reproducibility & canonical target ordering (`kernels/build.py`)
- Zero static data segments (section id 11) and zero forbidden std-math / assert constructs
- SIMD tail boundary safety & memory alignment conventions
- Numerical parity of compiled `quick_gelu`, `xielu`, `mamba2_scan`, and `alibi_bias`
  against Python's reference implementations in `src/python/engine/`.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
KERNELS_DIR = ROOT / "kernels"
BUILT_DIR = ROOT / "src" / "runtime" / "built"
PYTHON_SRC = ROOT / "src" / "python"

if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

from engine.classic_ops import alibi_bias as py_alibi_bias
from engine.classic_ops import alibi_slopes as py_alibi_slopes
from engine.classic_ops import xielu as py_xielu
from engine.mamba2 import _ssd_step_core as py_ssd_step_core
from engine.mmproj_vision import _quick_gelu as py_quick_gelu


def _load_build_module() -> Any:
    spec = importlib.util.spec_from_file_location("kernels_build_t3140", KERNELS_DIR / "build.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_audit_all_kernels_sources_and_build_reproducibility() -> None:
    all_files = sorted(p for p in KERNELS_DIR.rglob("*") if p.is_file())
    assert len(all_files) >= 33, f"Expected >=33 files under kernels/, found {len(all_files)}"

    ts_files = [p for p in all_files if p.suffix == ".ts" and p.name != "wasm64.ts"]
    assert len(ts_files) >= 30

    for path in ts_files:
        text = path.read_text(encoding="utf-8")
        code = "\n".join(line.split("//")[0] for line in text.splitlines())
        rel = path.relative_to(ROOT)
        assert not re.search(r"\bassert\s*\(", code), f"{rel} must not use assert()"
        assert not re.search(r"\bmemory\.data\s*\(", code), f"{rel} must not use memory.data()"
        assert not re.search(r"\bMathf\.(exp|log|sin|cos|tan|tanh|pow)\s*\(", code), (
            f"{rel} must not use std Mathf transcendental tables"
        )

    kernel_window = (KERNELS_DIR / "kernel.ts").read_text(encoding="utf-8")
    for sym in ("quick_gelu", "xielu", "mamba2_scan", "alibi_bias"):
        assert sym in kernel_window, f"kernels/kernel.ts missing export {sym}"

    build_mod = _load_build_module()
    targets_a = build_mod.build_targets()
    targets_b = build_mod.build_targets()
    assert targets_a == targets_b
    assert len(targets_a) == 21
    assert len({t.out_name for t in targets_a}) == 21

    # Verify built binaries have no forbidden data sections (id 11) and pass size budgets
    wasm_path = BUILT_DIR / "simdkernel_plain.wasm"
    so_path = BUILT_DIR / "simdkernel.so"
    if wasm_path.exists() and so_path.exists():
        for binary in (wasm_path, so_path):
            sec_ids = [sec_id for sec_id, _, _ in build_mod.parse_sections(binary.read_bytes())]
            assert 11 not in sec_ids, f"{binary.name} contains forbidden data section (id 11)"
        summary = build_mod.check_budgets(BUILT_DIR)
        assert summary["total_bytes"] <= build_mod.TOTAL_RAW_BUDGET


def test_wasm_kernels_match_python_numpy_references() -> None:
    wasm_path = BUILT_DIR / "simdkernel_plain.wasm"
    if not wasm_path.exists():
        pytest.skip("simdkernel_plain.wasm not built in src/runtime/built/")

    # Deterministic test inputs with non-multiple-of-4 lengths to exercise SIMD + scalar tails
    rng = np.random.default_rng(3140)
    x_act = np.array([-8.5, -2.25, -0.5, -1e-7, 0.0, 0.15, 1.25, 3.5, 9.0, -1.1, 2.75], dtype=np.float32)

    alpha_p, alpha_n, beta, eps = 0.8, 0.6, 0.5, -1e-6
    ref_quick_gelu = py_quick_gelu(x_act)
    ref_xielu = py_xielu(x_act, alpha_p=alpha_p, alpha_n=alpha_n, beta=beta, eps=eps)

    # Mamba-2 single-step reference (H=4, G=2, P=3, N=7 -> 4 SIMD + 3 tail)
    n_heads, n_groups, head_dim, state_size = 4, 2, 3, 7
    state_in = rng.standard_normal((n_heads, head_dim, state_size)).astype(np.float32) * 0.5
    x_m2 = rng.standard_normal((n_heads, head_dim)).astype(np.float32)
    b_g = rng.standard_normal((n_groups, state_size)).astype(np.float32) * 0.5
    c_g = rng.standard_normal((n_groups, state_size)).astype(np.float32) * 0.5
    dt_m2 = np.linspace(0.05, 0.20, n_heads, dtype=np.float32)
    a_m2 = -np.linspace(0.4, 1.2, n_heads, dtype=np.float32)
    d_m2 = np.linspace(0.1, 0.4, n_heads, dtype=np.float32)

    state_ref = state_in.copy()
    repeat = n_heads // n_groups
    b_h = np.repeat(b_g, repeat, axis=0)
    c_h = np.repeat(c_g, repeat, axis=0)
    ref_m2_out = py_ssd_step_core(x_m2, b_h, c_h, dt_m2, a_m2, d_m2, state_ref)

    # ALiBi reference for seq_len=11 (8 SIMD + 3 tail), query at pos=10 (last row)
    alibi_nh, alibi_count, alibi_qpos = 6, 11, 10
    slopes = py_alibi_slopes(alibi_nh)
    base_scores = rng.standard_normal((alibi_nh, alibi_count)).astype(np.float32)
    ref_alibi_mat = py_alibi_bias(alibi_nh, alibi_count, causal=True)
    ref_alibi_scores = base_scores + ref_alibi_mat[:, alibi_qpos, :]

    payload = {
        "x_act": x_act.tolist(),
        "alpha_p": alpha_p,
        "alpha_n": alpha_n,
        "beta": beta,
        "eps": eps,
        "m2": {
            "state": state_in.ravel().tolist(),
            "x": x_m2.ravel().tolist(),
            "b": b_g.ravel().tolist(),
            "c": c_g.ravel().tolist(),
            "dt": dt_m2.tolist(),
            "a": a_m2.tolist(),
            "d": d_m2.tolist(),
            "n_heads": n_heads,
            "head_dim": head_dim,
            "state_size": state_size,
            "n_groups": n_groups,
        },
        "alibi": {
            "scores": base_scores.ravel().tolist(),
            "slopes": slopes.tolist(),
            "q_pos": alibi_qpos,
            "count": alibi_count,
            "nh": alibi_nh,
        },
    }

    node_script = """
const fs = require("node:fs");
(async () => {
  const wasmBytes = fs.readFileSync(process.argv[1]);
  const data = JSON.parse(fs.readFileSync(0, "utf8"));
  const memory = new WebAssembly.Memory({ initial: 4 });
  const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });
  const exp = instance.exports;
  const buf = memory.buffer;

  // 1. quick_gelu & xielu
  const nAct = data.x_act.length;
  new Float32Array(buf, 0, nAct).set(data.x_act);
  exp.quick_gelu(256, 0, nAct);
  exp.xielu(512, 0, nAct, data.alpha_p, data.alpha_n, data.beta, data.eps);
  const quickGeluOut = Array.from(new Float32Array(buf, 256, nAct));
  const xieluOut = Array.from(new Float32Array(buf, 512, nAct));

  // 2. mamba2_scan
  const m = data.m2;
  const outOff = 1024, stateOff = 2048, nextOff = 4096, xOff = 6144, bOff = 7168, cOff = 8192;
  const dtOff = 9216, aOff = 9472, dOff = 9728;
  new Float32Array(buf, stateOff, m.state.length).set(m.state);
  new Float32Array(buf, xOff, m.x.length).set(m.x);
  new Float32Array(buf, bOff, m.b.length).set(m.b);
  new Float32Array(buf, cOff, m.c.length).set(m.c);
  new Float32Array(buf, dtOff, m.dt.length).set(m.dt);
  new Float32Array(buf, aOff, m.a.length).set(m.a);
  new Float32Array(buf, dOff, m.d.length).set(m.d);
  exp.mamba2_scan(
    outOff, stateOff, nextOff, xOff, bOff, cOff, dtOff, aOff, dOff,
    m.n_heads, m.head_dim, m.state_size, m.n_groups
  );
  const m2Out = Array.from(new Float32Array(buf, outOff, m.x.length));
  const m2State = Array.from(new Float32Array(buf, nextOff, m.state.length));

  // 3. alibi_bias
  const al = data.alibi;
  const scoresOff = 12288, slopesOff = 16384;
  new Float32Array(buf, scoresOff, al.scores.length).set(al.scores);
  new Float32Array(buf, slopesOff, al.slopes.length).set(al.slopes);
  exp.alibi_bias(scoresOff, slopesOff, al.q_pos, al.count, 0, al.nh);
  const alibiOut = Array.from(new Float32Array(buf, scoresOff, al.scores.length));

  process.stdout.write(JSON.stringify({ quickGeluOut, xieluOut, m2Out, m2State, alibiOut }));
})();
"""
    proc = subprocess.run(
        ["node", "-e", node_script, str(wasm_path)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    got = json.loads(proc.stdout)

    np.testing.assert_allclose(np.asarray(got["quickGeluOut"], dtype=np.float32), ref_quick_gelu, rtol=1e-5, atol=2e-5)
    np.testing.assert_allclose(np.asarray(got["xieluOut"], dtype=np.float32), ref_xielu, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(
        np.asarray(got["m2Out"], dtype=np.float32).reshape(n_heads, head_dim),
        ref_m2_out,
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        np.asarray(got["m2State"], dtype=np.float32).reshape(n_heads, head_dim, state_size),
        state_ref,
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        np.asarray(got["alibiOut"], dtype=np.float32).reshape(alibi_nh, alibi_count),
        ref_alibi_scores,
        rtol=1e-6,
        atol=1e-6,
    )
