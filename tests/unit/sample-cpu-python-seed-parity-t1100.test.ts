import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "vitest";

const ROOT = resolve(import.meta.dirname, "..", "..");

type SampleExports = {
  argmax: (x: number, n: number) => number;
  penalize: (logits: number, tokens: number, count: number, penalty: number, presence: number) => void;
  sample: (
    logits: number,
    n: number,
    temperature: number,
    topp: number,
    random: number,
    probs: number,
    index: number,
    topk: number,
    minp: number,
  ) => number;
};

type CaseResult = {
  name: string;
  logits: number[];
  history: number[];
  temperature: number;
  topp: number;
  top_k: number;
  min_p: number;
  repetition_penalty: number;
  presence_penalty: number;
  u: number;
  numpy_token: number;
  cpu_ref_token: number;
};

type PythonReport = {
  cases: CaseResult[];
  mirostat_run1: number[];
  mirostat_run2: number[];
  nonfinite_rejected: boolean;
};

function findPython(): string {
  const venv = resolve(ROOT, ".venv", "bin", "python3");
  return existsSync(venv) ? venv : "python3";
}

describe("T1100: kernels/kernel/sample.ts CPU sampling vs Python sampler.py same-seed parity", () => {
  it("draws identical tokens across greedy, top-k, top-p, min-p, penalties, and Mirostat v2 determinism", async () => {
    const pyScript = `
import json, math, sys
sys.path.insert(0, ${JSON.stringify(resolve(ROOT, "src", "python"))})
import numpy as np
from engine.sampler import NumpySampler, Sampling, NOT_FINITE
from engine.sampler_cpu import penalize_like_cpu, sample_like_cpu

class RecordingRng:
    def __init__(self, seed):
        self._rng = np.random.default_rng(seed)
        self.last = 0.0
    def random(self):
        v = float(self._rng.random())
        self.last = v
        return v

sampler = NumpySampler()
vocab = 256
rng_logits = np.random.default_rng(1100)
base_logits = rng_logits.normal(0.0, 2.5, size=vocab).astype(np.float32)
# Inject exact ties to verify tie-breaking parity (lower token id first)
base_logits[12] = base_logits[7]
base_logits[42] = base_logits[19]

configs = [
    ("greedy", dict(temperature=0.0, topp=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0), []),
    ("top_k_10", dict(temperature=0.8, topp=1.0, top_k=10, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0), []),
    ("top_k_40", dict(temperature=1.0, topp=1.0, top_k=40, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0), []),
    ("top_p_085", dict(temperature=0.9, topp=0.85, top_k=0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0), []),
    ("min_p_008", dict(temperature=0.9, topp=1.0, top_k=0, min_p=0.08, repetition_penalty=1.0, presence_penalty=0.0), []),
    ("combined_k_p_minp_pen", dict(temperature=0.75, topp=0.9, top_k=24, min_p=0.05, repetition_penalty=1.15, presence_penalty=0.4), [3, 7, 12, 7, 19]),
]

cases = []
for idx, (name, cfg, history) in enumerate(configs):
    s = Sampling(**cfg)
    rec = RecordingRng(5000 + idx)
    draw = sampler.drawing(s, rec)
    l1 = base_logits.copy()
    tok_np = int(draw(l1, history, history))
    u = rec.last

    l2 = base_logits.copy()
    if history:
        penalize_like_cpu(l2, history, cfg["repetition_penalty"], cfg["presence_penalty"])
    tok_ref = int(sample_like_cpu(l2, cfg["temperature"], cfg["topp"], u, cfg["top_k"], cfg["min_p"]))
    cases.append({
        "name": name,
        "logits": [float(v) for v in base_logits],
        "history": history,
        "temperature": cfg["temperature"],
        "topp": cfg["topp"],
        "top_k": cfg["top_k"],
        "min_p": cfg["min_p"],
        "repetition_penalty": cfg["repetition_penalty"],
        "presence_penalty": cfg["presence_penalty"],
        "u": u,
        "numpy_token": tok_np,
        "cpu_ref_token": tok_ref,
    })

# Mirostat v2 same-seed multi-step determinism
m_cfg = Sampling(temperature=0.8, mirostat_mode=2, mirostat_tau=4.5, mirostat_eta=0.1)
def run_mirostat(seed):
    r = np.random.default_rng(seed)
    d = sampler.drawing(m_cfg, r)
    out = []
    hist = []
    for step in range(8):
        l = (base_logits + np.float32(step * 0.07)).copy()
        t = int(d(l, hist, hist))
        out.append(t)
        hist.append(t)
    return out

m1 = run_mirostat(7777)
m2 = run_mirostat(7777)

# Non-finite rejection check
nonfinite_rejected = True
for bad_val in (np.nan, np.inf):
    bad = base_logits.copy()
    bad[5] = bad_val
    d = sampler.drawing(Sampling(temperature=0.8, topp=0.9), np.random.default_rng(1))
    try:
        d(bad, [], [])
        nonfinite_rejected = False
    except ValueError as exc:
        if NOT_FINITE not in str(exc):
            nonfinite_rejected = False

print(json.dumps({
    "cases": cases,
    "mirostat_run1": m1,
    "mirostat_run2": m2,
    "nonfinite_rejected": nonfinite_rejected,
}))
`;

    const raw = execFileSync(findPython(), ["-c", pyScript], { encoding: "utf8" });
    const report = JSON.parse(raw) as PythonReport;

    assert.deepEqual(report.mirostat_run1, report.mirostat_run2, "Mirostat v2 same-seed sequence must be deterministic");
    assert.equal(report.mirostat_run1.length, 8);
    assert.equal(report.nonfinite_rejected, true, "Python NumpySampler must reject NaN/+Inf logits");

    const wasmBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "simdkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 4 });
    const exp = (await WebAssembly.instantiate(wasmBytes, { env: { memory } })).instance
      .exports as unknown as SampleExports;

    const logitsOff = 1024;
    const tokensOff = 4096;
    const probsOff = 8192;
    const indexOff = 16384;
    const buf = memory.buffer;

    for (const c of report.cases) {
      assert.equal(c.numpy_token, c.cpu_ref_token, `${c.name}: NumpySampler vs sample_like_cpu mismatch`);
      const n = c.logits.length;
      new Float32Array(buf, logitsOff, n).set(c.logits);
      if (c.history.length > 0) {
        new Int32Array(buf, tokensOff, c.history.length).set(c.history);
        exp.penalize(logitsOff, tokensOff, c.history.length, c.repetition_penalty, c.presence_penalty);
      }
      const wasmTok =
        c.temperature === 0
          ? exp.argmax(logitsOff, n)
          : exp.sample(logitsOff, n, c.temperature, c.topp, c.u, probsOff, indexOff, c.top_k, c.min_p);
      assert.equal(
        wasmTok,
        c.numpy_token,
        `${c.name}: WASM sample (${wasmTok}) != Python NumpySampler (${c.numpy_token})`,
      );
    }

    // Verify WASM sample returns -1 on NaN, +Inf, and all -Inf
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY]) {
      const arr = new Float32Array(buf, logitsOff, 32);
      arr.fill(0.5);
      arr[9] = bad;
      assert.equal(exp.sample(logitsOff, 32, 0.8, 0.9, 0.5, probsOff, indexOff, 0, 0), -1);
    }
    const allNegInf = new Float32Array(buf, logitsOff, 32);
    allNegInf.fill(Number.NEGATIVE_INFINITY);
    assert.equal(exp.sample(logitsOff, 32, 0.8, 0.9, 0.5, probsOff, indexOff, 0, 0), -1);
  });
});
