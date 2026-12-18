# tests/suite/light.sh (T746): light test suite profile.
run_light_suite() {
pytest_args=(tests -q)
if python -c "import xdist" >/dev/null 2>&1; then
  pytest_args+=(-n auto)
fi
if [ -n "${PYTEST_EXTRA_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  pytest_args+=(${PYTEST_EXTRA_ARGS})
fi
part "unit tests of the engine" python -m pytest "${pytest_args[@]}"
# the ledger: TASKS.md keeps the tasks still moving and a table of contents made from their headings, docs/tasks/ the done ones
part "the ledger's tables of contents" python tests/ledger.py --check
part "the task ledger and commit prefix contract (T1382)" node tests/contracts/task-ledger-check.ts
part "strict Content-Security-Policy contract (T2801)" node tests/contracts/csp-check.ts
part "static hygiene, suppression, and innerHTML/eval audit (T3149.1.3)" node tests/contracts/t3149-static-hygiene-check.ts
part "no orphaned *-check.ts files (T3135.2)" node tests/contracts/orphan-checks-check.ts
if command -v ruff >/dev/null 2>&1; then part "Python lint (ruff)" ruff check src/python scripts tests; fi
part "shell scripts syntax (bash -n)" bash -c 'find tests -name "*.sh" -print0 | xargs -0 -n1 bash -n'
if command -v pyright >/dev/null 2>&1; then part "Python types (pyright)" pyright; fi
# T639.11: the ctypes signatures Python gives the SIMD kernels (engine/kernels.py) against the kernels' AssemblyScript
# declarations (and the built simdkernel.so's export types): an argument's type, their number, a kernel that is not there
part "the kernels' ctypes signatures" python tests/kernels/kernel_signatures.py
# T401 (1): an entry's bos and its format go together (no fetch: the entries' text and a second copy of the token in
# front of each format; the real apply_chat_template is tests/eval/format_check.py's, the full suite's: T266)
part "the entries' bos and formats" node tests/contracts/bos-check.ts

# Node alone: the benchmark's tables (T45), the table CI writes (T82), the list, the kept models, the service worker...
part "unit tests of the page's modules" page_modules

# the page resolves the latest Pyodide release when it is opened, so test against that one
part "the latest Pyodide" npm install --no-save pyodide@latest
part "smoke test" node tests/smoke.ts
part "pure-Python wheel in standalone Pyodide (T917)" node tests/contracts/pyodide-wheel-check.ts
# T229: the kernels of Qwen3.5's linear attention against the same arithmetic in JavaScript (under a second)
part "the delta rule's kernels" node tests/kernels/delta-check.ts
# T260: the kernel of an LFM2's convolution layer against the same arithmetic in JavaScript and in NumPy, to the bit
# (under a second)
part "the convolution layer's kernel" node tests/kernels/conv-check.ts
# T230, T231: the kernels of the ternary weights against the same arithmetic in JavaScript, to the bit (under a second)
part "the ternary weights' kernels" node tests/kernels/ternary-check.ts
# T644.1: the int8 and int6 kernels every token of the default model takes (matmul_q8r, its tile, matmul_q6r, matmul_q8,
# matmul_q6, their corrections and quantize_x) against the same arithmetic in JavaScript in the same order, to the bit
# (under a second)
part "the int8 kernels" node tests/kernels/int8-check.ts
# T363.4: the kernels of llama.cpp's blocks (Underdog Saluki's weights as its GGUF has them) against the same arithmetic
# in JavaScript, to the bit, and the reading against the converter's own (one call of Python); every build, and each as
# Liftoff alone and TurboFan alone compile it (about 4 seconds)
part "the kernels of llama.cpp's blocks" node tests/kernels/blocks-check.ts
# T363.5: the page's forward pass on small models whose matrices are kept as llama.cpp's blocks (a type for each layer:
# Underdog Saluki's shape, and blocks beside rows of other kinds), on the real kernels: every call of the blocks' kernels
# held to the plan and to the model of the kernels, the logits to the engine in NumPy's, and the same logits to the bit
# without relaxed SIMD, with either tile, after a block, on a 64-bit memory and on software threads (about 14 seconds)
part "the forward pass on llama.cpp's blocks" node tests/kernels/blocks-forward-check.ts
# T237: the kernels of the rotated basis against the same arithmetic in JavaScript, to the bit (under a second)
part "the rotated basis's kernels" node tests/kernels/rotate-check.ts
# T243 (the review): the look at the GPU's float16 keys and values, finite_f16, on the four builds of the kernels forward.js
# instantiates: every half at every place of a 16-byte line, the rest after the eights (no engine's kvDim leaves one), a bad
# half just outside the run, an address above 4 GiB (a few seconds)
part "the finite look at float16" node tests/kernels/finite-check.ts
part "keys and values that were not finite, in a float16 cache" node tests/kernels/unfinite-check.ts
# T229 (the review): a Qwen3.5 was not put on a GPU where an adapter is there (no adapter of CI's reaches gpuUnfit's lines);
# T271.2: its prompts are the GPU's now, its worker started with a plan of its linear-attention layers (a few seconds)
qwen35_goes_to_the_gpu() {
  mkdir -p .tmp
  python tests/make/make_qwen35.py .tmp/made-up-qwen35-int8 int8
  node tests/gpu/gpu-hybrid-check.ts .tmp/made-up-qwen35-int8
  # (T568.4: and one whose key heads are wider than the GPU's delta rule takes stays on the CPU, as its kind says)
  python tests/make/make_qwen35.py .tmp/made-up-qwen35-past int8 past
  node tests/gpu/gpu-hybrid-check.ts .tmp/made-up-qwen35-past
}
part "a Qwen3.5 where a GPU adapter is" qwen35_goes_to_the_gpu
# T260: nor was an LFM2, whose convolution layers had no shader; T545: its prompts are the GPU's now, its worker started with
# a plan of its layers' kinds and places, its taps and rows (a few seconds)
lfm2_goes_to_the_gpu() {
  python tests/make/make_lfm2.py .tmp/made-up-lfm2-int8 int8
  node tests/gpu/gpu-hybrid-check.ts .tmp/made-up-lfm2-int8
}
part "an LFM2 where a GPU adapter is" lfm2_goes_to_the_gpu
# T315: forward.js on a made-up LFM2 (float32, int8, four taps), a Qwen3.5 (int8) and a ternary hybrid (Ternary Bonsai 2
# 27B's shape) against NumPy, on a shared memory: the full suite's made-up checks of these, cut to what keeps a broken
# convolution or linear-attention layer off the site. Eleven of the fifteen ways to break the LFM2's forward.js that
# T260's review tried were let through by this suite before and failed only the full one (about 18 seconds)
# (the folders' names must hold "made-up": forward-check holds a made-up model to its own lines by that, and a real
# model's lines would fail these)
made_up_forward() {
  mkdir -p .tmp
  python tests/make/make_lfm2.py .tmp/made-up-lfm2-float32 float32
  python tests/make/make_lfm2.py .tmp/made-up-lfm2-int8 int8
  python tests/make/make_lfm2.py .tmp/made-up-lfm2-four-int8 int8 four
  python tests/make/make_qwen35.py .tmp/made-up-qwen35-int8 int8
  python tests/make/make_ternary.py .tmp/made-up-ternary-hybrid ternary hybrid
  node tests/runtime/forward-check.ts .tmp/made-up-lfm2-float32 .tmp/made-up-lfm2-int8 .tmp/made-up-lfm2-four-int8 .tmp/made-up-qwen35-int8 .tmp/made-up-ternary-hybrid --rounds 1 --positions 128
}
part "forward.js against NumPy, made-up LFM2, Qwen3.5 and ternary models" made_up_forward
# T634: the binary dtype's kernels on forward.js: a made-up 1-bit model (a Qwen3, and a hybrid in a rotated basis) as
# binary and as ternary is the same logits to the bit, a token at a time and after a block; and the binary one against
# NumPy
binary_same() {
  mkdir -p .tmp
  python tests/make/make_ternary.py .tmp/made-up-binary-qwen3 binary qwen3
  python tests/make/make_ternary.py .tmp/made-up-binary-qwen3-ternary ternary qwen3 signs
  python tests/make/make_ternary.py .tmp/made-up-binary-rotated binary rotated
  python tests/make/make_ternary.py .tmp/made-up-binary-rotated-ternary ternary rotated signs
  node tests/kernels/binary-same-check.ts .tmp/made-up-binary-qwen3-ternary .tmp/made-up-binary-qwen3
  node tests/kernels/binary-same-check.ts .tmp/made-up-binary-rotated-ternary .tmp/made-up-binary-rotated
  node tests/runtime/forward-check.ts .tmp/made-up-binary-qwen3 --rounds 1 --positions 64
}
part "a binary model on forward.js: the ternary one's logits to the bit" binary_same
# T261: a Gemma 3 was kept off the GPU here; T261.4: its prompts are the GPU's now, its worker started with a plan of what
# it has besides (a few seconds)
gemma3_goes_to_the_gpu() {
  python tests/make/make_gemma3.py .tmp/made-up-gemma3-int8 int8
  node tests/gpu/gpu-hybrid-check.ts .tmp/made-up-gemma3-int8
}
part "a Gemma 3 where a GPU adapter is" gemma3_goes_to_the_gpu
# T510's review: a window one position off showed in no logit of the made-up Gemma 3 (windows of 48 and 300) nor of the
# Gemma 4's long one, whose greedy text soon repeats one token: --varied reads every token in turn (the one position
# off: logits 3.4 and 0.56 apart, 3.7 for the Gemma 4's, against 6e-6 to 2e-5 of a right one; about 25 seconds).
# T660: and the Gemma 4's shared one, whose last layers read the window of another layer's keys and values (theirs one
# position off: 4.3 apart, against 1.4e-3 of a right one under the line of NumPy's own jitter; about 20 seconds more)
windows_of_a_made_up_gemma() {
  mkdir -p .tmp
  python tests/make/make_gemma3.py .tmp/made-up-gemma3-float32 float32
  python tests/make/make_gemma3.py .tmp/made-up-gemma3-long-float32 float32 long
  python tests/make/make_gemma4.py .tmp/made-up-gemma4-long-float32 float32 long
  python tests/make/make_gemma4.py .tmp/made-up-gemma4-shared-float32 float32 shared
  node tests/runtime/forward-check.ts .tmp/made-up-gemma3-float32 .tmp/made-up-gemma3-long-float32 .tmp/made-up-gemma4-long-float32 .tmp/made-up-gemma4-shared-float32 --varied --rounds 1 --positions 400
}
part "forward.js against NumPy, the windows of a made-up Gemma 3 and Gemma 4 on a text of every token" windows_of_a_made_up_gemma
# T342: a Spark-X2.5 (T344: whose prompts and steps are the GPU's now: the plan its worker is started with says its
# exact GELU, its gate of each head and its windows; a few seconds)
spark_on_the_gpu() {
  python tests/make/make_spark.py .tmp/made-up-spark-int8 int8
  node tests/gpu/gpu-hybrid-check.ts .tmp/made-up-spark-int8
}
part "a Spark-X2.5 where a GPU adapter is" spark_on_the_gpu
# T612: nor a Gemma 2, whose capped scores no shader has: a reason of its own (a few seconds)
gemma2_stays_on_the_cpu() {
  python tests/make/make_gemma2.py .tmp/made-up-gemma2-int8 int8
  node tests/gpu/gpu-hybrid-check.ts .tmp/made-up-gemma2-int8
}
part "a Gemma 2 where a GPU adapter is" gemma2_stays_on_the_cpu
# T357.3: the tool that checks the GPU in CI (tests/gpu/gpu-check.ts), run from its arguments to its exit with a stand-in
# for Dawn that gives no device: NumPy's answers, the plans, the server, the worker threads, the harness's runs on the
# CPU, the verdicts and the tables, on three made-up models. No shader runs (about ten seconds, Pyodide's start)
part "the GPU's check without a GPU" node tests/gpu/gpu-check-dry-check.ts
# T357.4: the three tools that hold the engine to transformers in CI (tests/reference/reference_llama.py, reference_qwen35.py,
# reference_lfm2.py), run from their arguments to their exit with stand-ins for torch and transformers that answer with
# the engine itself: the made-up models, the conversions, the lines, the states, the long text, every fault, and that a
# transformers the engine is not within the line of is said to be so. Nothing is held to transformers (about 20 seconds)
part "the reference tools without torch" python tests/reference/reference_dry.py
# T217 (the review of T201): attention's softmax where its largest score decides something (two positions far above
# the rest): a largest that leaves positions out, which forward-check's line cannot see (under a second)
part "attention's largest score" node tests/kernels/attention-check.ts
# T458: the engine tells the GPU's side what happened (run() where the CPU wrote, forward() each step timed, a generation
# begun) on forward.js's real CPU pass of llm-jp-3 150M with a made-up GPU's worker: a GPU far faster, its prompts and its
# steps (gpu-default-check --quick; the whole check is the full suite's), about 20 seconds. Each of the four ways to
# forget failed only the full check before
part "what the engine tells the GPU's side" node tests/gpu/gpu-default-check.ts --quick
# T483: the three windows of a worker (the model's, its GPU's, /benchmark/'s GPU's) await nothing before their receiver
# is set: a module worker's first message is lost where they do (under a second)
part "the workers' receivers come first" node tests/contracts/receivers-check.ts
part "f16 clamp & f32 RMSNorm audit (T1054)" node tests/contracts/f16-clamp-audit-check.ts
part "all .wgsl modules Dawn smoke contract" node tests/gpu/dawn-wgsl-smoke-check.ts --static-only
part "kv_q8_0_attn online softmax parity (64/128/256)" node tests/gpu/kv-q8-0-dawn-check.ts --cpu-only
part "SIMD plain vs relaxed unified parity (T1088)" node tests/kernels/simd-relaxed-parity-check.ts
part "SharedArrayBuffer Atomics.wait/notify deadlock recovery (T1089)" node tests/runtime/atomics-recovery-check.ts
part "WASM kernel exports & forward signature parity gate (T1090)" node tests/contracts/kernel-exports-parity-check.ts
node tests/contracts/pyodide-buffer-safety-check.ts
part "stateful kernels 2048-step drift & 32/64-bit parity (T1092)" node tests/kernels/stateful-drift-check.ts
# T3135.2: Python-backed contract, runtime, GPU, and kernel checks
LIGHT_PY_CHECKS=(
  tests/contracts/catalog-check.ts
  tests/contracts/catalog-update-check.ts
  tests/contracts/hf-links-check.ts
  tests/contracts/history-check.ts
  tests/contracts/llama4-check.ts
  tests/contracts/mla-check.ts
  tests/contracts/rwkv7-check.ts
  tests/gpu/extended-kernels-1-check.ts
  tests/gpu/extended-kernels-2-check.ts
  tests/gpu/gpu-vision-runner-check.ts
  tests/gpu/shaders-extended-blocks-parity-check.ts
  tests/gpu/video-vision-check.ts
  tests/gpu/worker-vision-webgpu-check.ts
  tests/kernels/kv-q8-0-check.ts
  tests/kernels/mxfp4-wasm-check.ts
  tests/runtime/ergo-moe-check.ts
  tests/runtime/ergo-residual-check.ts
  tests/runtime/gated-residual-check.ts
  tests/runtime/kv-snapshot-opfs-check.ts
  tests/runtime/moe-forward-check.ts
  tests/runtime/ngram-ple-check.ts
  tests/runtime/sparse-attn-check.ts
)
part "Python-backed contract, runtime, GPU, and kernel checks (T3135.2)" run_parallel_node "${LIGHT_PY_CHECKS[@]}"
# T1012: enforce bundle gzip budget & lazy-chunk isolation whenever dist/ is built
if [ -d dist/_astro ]; then part "bundle size and lazy-chunk budget (T1012)" node tests/checks/bundle-budget-check.ts; fi

}
