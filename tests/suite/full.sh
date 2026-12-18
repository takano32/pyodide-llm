# tests/suite/full.sh (T746, split for parallel CI in T3000): full test suite profile (heavier forward/threads/format checks).

run_full_core() {
  # T262's review: every workflow job has a time limit and every step that installs a browser or runs apt has its own (and
  # apt's time-outs set first): the rule that was a sentence in AGENTS.md. Not the deploy's: a missing limit cannot break the
  # page, and the deploy's suite is what keeps a broken page off the site (T193); the next full suite says it (under a second)
  part "the workflows' time limits" node tests/checks/workflows-check.ts
  # T346: the files past the size a file should have, said every night (never a failure)
  part "the sizes of the files" node tests/unchanged/unchanged.ts sizes
  # T678: the latest Pyodide's Unicode against the one engine.tokenizer's UNNORMALIZED was made against (T663), said on a
  # line that starts with "suite: warning:" (what tests/checks/ci.ts shows of tests.yml), never failed (a few seconds)
  part "the latest Pyodide's Unicode" node tests/runtime/pyodide-unicode.ts
  # T438: a built script that changes is named again by every file that names it, to the page's scripts (what T367.4's
  # "the site was updated" rests on): the site built once, and once with each named script touched (about 3 minutes)
  part "a changed file's namers named again" node tests/checks/names-follow-check.ts
  # T93: the forward pass of src/runtime/forward.js against NumPy's, on the site's models (the line is for 128 positions)
  part "forward.js against NumPy" node tests/runtime/forward-check.ts --rounds 1 --positions 128
  part "forward.js against NumPy, not shared" node tests/runtime/forward-check.ts stories260K tiny-lm --rounds 1 --positions 128 --plain
  # T130: a shared memory refused for a model whose float32 keys and values would not fit: float16 on a plain memory
  part "forward.js against NumPy, float16 on a plain memory" node tests/runtime/forward-check.ts tiny-lm llm-jp-3-150m --rounds 1 --positions 128 --plain --half-keys
  # T101: the 64-bit memory and its kernels
  part "forward.js against NumPy, 64-bit" node tests/runtime/forward-check.ts stories260K tiny-lm --rounds 1 --positions 128 --wide
  # T148: the default choice of the GPU or the CPU for a prompt's blocks, with a made-up GPU's worker
  part "the GPU or the CPU by default" node tests/gpu/gpu-default-check.ts
  part "the software threads" node tests/runtime/threads-check.ts
  # T3135.2: exhaustive kernel tail Python parity checks
  local -a kernel_tail_parity_checks=(
    tests/kernels/binary-tail-python-parity-check.ts
    tests/kernels/fp16-tail-python-parity-check.ts
    tests/kernels/iq1_s-tail-python-parity-check.ts
    tests/kernels/iq2_xxs-tail-python-parity-check.ts
    tests/kernels/iq3_xxs-tail-python-parity-check.ts
    tests/kernels/iq4_nl-tail-python-parity-check.ts
    tests/kernels/iq4_xs-tail-python-parity-check.ts
    tests/kernels/mxfp4-tail-python-parity-check.ts
    tests/kernels/q4_0-tail-python-parity-check.ts
    tests/kernels/q4_1-tail-python-parity-check.ts
    tests/kernels/q4_k-tail-python-parity-check.ts
    tests/kernels/q5_0-tail-python-parity-check.ts
    tests/kernels/q5_k-tail-python-parity-check.ts
    tests/kernels/q6-tail-python-parity-check.ts
    tests/kernels/q6_k-tail-python-parity-check.ts
    tests/kernels/q8-tail-python-parity-check.ts
    tests/kernels/q8_0-tail-python-parity-check.ts
    tests/kernels/ternary-tail-python-parity-check.ts
  )
  part "kernel tail Python parity checks (T3135.2)" run_parallel_node "${kernel_tail_parity_checks[@]}"
}

run_full_families_a() {
  # T229: a made-up Qwen3.5 (hybrid attention; no real one is small enough for the build)
  made_up_qwen35() {
    mkdir -p .tmp
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-float32 float32
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-float16 float16
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-int8 int8
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-int6 int6
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-state int8 state
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-wide-float32 float32 wide
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-wide-int8 int8 wide
    for memory in "" --plain --wide; do
      node tests/runtime/forward-check.ts .tmp/made-up-qwen35-float32 .tmp/made-up-qwen35-float16 .tmp/made-up-qwen35-int8 .tmp/made-up-qwen35-int6 .tmp/made-up-qwen35-state .tmp/made-up-qwen35-wide-float32 .tmp/made-up-qwen35-wide-int8 --rounds 1 --positions 128 $memory
    done
    node tests/runtime/forward-check.ts .tmp/made-up-qwen35-wide-int8 --rounds 1 --positions 128 --plain --half-keys
    node tests/runtime/forward-check.ts .tmp/made-up-qwen35-int8 .tmp/made-up-qwen35-int6 .tmp/made-up-qwen35-state --without relaxed --rounds 1 --positions 128
  }
  part "forward.js against NumPy, a made-up Qwen3.5" made_up_qwen35
  part "the software threads, a made-up Qwen3.5" node tests/runtime/threads-check.ts .tmp/made-up-qwen35-float32 .tmp/made-up-qwen35-int8 .tmp/made-up-qwen35-state --rounds 1
  part "the software threads, a made-up Qwen3.5 above 4 GiB" node tests/runtime/threads-check.ts .tmp/made-up-qwen35-int8 .tmp/made-up-qwen35-state --wide --high --rounds 1 --positions 24

  # T230, T231: made-up ternary models
  made_up_ternary() {
    mkdir -p .tmp
    for kind in qwen3 own hybrid rotated rotated-tied; do python tests/make/make_ternary.py .tmp/made-up-ternary-$kind ternary $kind; done
    for memory in "" --plain --wide "--without relaxed"; do
      node tests/runtime/forward-check.ts .tmp/made-up-ternary-qwen3 .tmp/made-up-ternary-own .tmp/made-up-ternary-hybrid .tmp/made-up-ternary-rotated .tmp/made-up-ternary-rotated-tied --rounds 1 --positions 128 $memory
    done
  }
  part "forward.js against NumPy, made-up ternary models" made_up_ternary
  part "the software threads, made-up ternary models" node tests/runtime/threads-check.ts .tmp/made-up-ternary-qwen3 .tmp/made-up-ternary-rotated --rounds 1
  part "the software threads, made-up ternary models with the sums in int16" node tests/runtime/threads-check.ts .tmp/made-up-ternary-qwen3 .tmp/made-up-ternary-hybrid --rounds 1 --pairs on

  # T237: the same made-up Qwen3.5 folded into a rotated basis
  made_up_rotated() {
    python tests/make/make_qwen35.py .tmp/made-up-rotated-float32 float32 small rotated
    python tests/make/make_qwen35.py .tmp/made-up-rotated-int8 int8 small rotated
    python tests/make/make_qwen35.py .tmp/made-up-rotated-state int8 state rotated
    for memory in "" --plain --wide; do
      node tests/runtime/forward-check.ts .tmp/made-up-rotated-float32 .tmp/made-up-rotated-int8 .tmp/made-up-rotated-state --rounds 1 --positions 128 $memory
    done
  }
  part "forward.js against NumPy, a made-up Qwen3.5 in a rotated basis" made_up_rotated
  part "the software threads, a made-up Qwen3.5 in a rotated basis" node tests/runtime/threads-check.ts .tmp/made-up-rotated-float32 .tmp/made-up-rotated-int8 --rounds 1

  # T260: a made-up LFM2
  made_up_lfm2() {
    mkdir -p .tmp
    for dtype in float32 float16 int8 int6; do python tests/make/make_lfm2.py .tmp/made-up-lfm2-$dtype $dtype; done
    for shape in own four; do
      python tests/make/make_lfm2.py .tmp/made-up-lfm2-$shape-float32 float32 $shape
      python tests/make/make_lfm2.py .tmp/made-up-lfm2-$shape-int8 int8 $shape
    done
    for memory in "" --plain --wide; do
      node tests/runtime/forward-check.ts .tmp/made-up-lfm2-float32 .tmp/made-up-lfm2-float16 .tmp/made-up-lfm2-int8 .tmp/made-up-lfm2-int6 .tmp/made-up-lfm2-own-float32 .tmp/made-up-lfm2-own-int8 .tmp/made-up-lfm2-four-float32 .tmp/made-up-lfm2-four-int8 --rounds 1 --positions 128 $memory
    done
    node tests/runtime/forward-check.ts .tmp/made-up-lfm2-int8 .tmp/made-up-lfm2-int6 .tmp/made-up-lfm2-own-int8 .tmp/made-up-lfm2-four-int8 --without relaxed --rounds 1 --positions 128
  }
  part "forward.js against NumPy, a made-up LFM2" made_up_lfm2
  part "the software threads, a made-up LFM2" node tests/runtime/threads-check.ts .tmp/made-up-lfm2-float32 .tmp/made-up-lfm2-int8 .tmp/made-up-lfm2-four-int8 --rounds 1
  part "the software threads, a made-up LFM2 above 4 GiB" node tests/runtime/threads-check.ts .tmp/made-up-lfm2-int8 .tmp/made-up-lfm2-four-int8 --wide --high --rounds 1 --positions 24
}

run_full_families_b() {
  # T261: a made-up Gemma 3
  made_up_gemma3() {
    mkdir -p .tmp
    for dtype in float32 float16 int8 int6; do python tests/make/make_gemma3.py .tmp/made-up-gemma3-$dtype $dtype; done
    for shape in own long; do
      python tests/make/make_gemma3.py .tmp/made-up-gemma3-$shape-float32 float32 $shape
      python tests/make/make_gemma3.py .tmp/made-up-gemma3-$shape-int8 int8 $shape
    done
    for memory in "" --plain --wide; do
      node tests/runtime/forward-check.ts .tmp/made-up-gemma3-float32 .tmp/made-up-gemma3-float16 .tmp/made-up-gemma3-int8 .tmp/made-up-gemma3-int6 .tmp/made-up-gemma3-own-float32 .tmp/made-up-gemma3-own-int8 --rounds 1 --positions 128 $memory
      node tests/runtime/forward-check.ts .tmp/made-up-gemma3-long-float32 .tmp/made-up-gemma3-long-int8 --rounds 1 --positions "$([ -z "$memory" ] && echo 960 || echo 400)" $memory
    done
    node tests/runtime/forward-check.ts .tmp/made-up-gemma3-int8 .tmp/made-up-gemma3-int6 .tmp/made-up-gemma3-own-int8 --without relaxed --rounds 1 --positions 128
  }
  part "forward.js against NumPy, a made-up Gemma 3" made_up_gemma3
  part "the software threads, a made-up Gemma 3" node tests/runtime/threads-check.ts .tmp/made-up-gemma3-float32 .tmp/made-up-gemma3-int8 .tmp/made-up-gemma3-own-int8 --rounds 1

  # T612: a made-up Gemma 2
  made_up_gemma2() {
    mkdir -p .tmp
    for dtype in float32 float16 int8 int6; do python tests/make/make_gemma2.py .tmp/made-up-gemma2-$dtype $dtype; done
    for dtype in float32 int8; do python tests/make/make_gemma2.py .tmp/made-up-gemma2-own-$dtype $dtype own; done
    for memory in "" --plain --wide; do
      node tests/runtime/forward-check.ts .tmp/made-up-gemma2-float32 .tmp/made-up-gemma2-float16 .tmp/made-up-gemma2-int8 .tmp/made-up-gemma2-int6 .tmp/made-up-gemma2-own-float32 .tmp/made-up-gemma2-own-int8 --rounds 1 --positions 128 $memory
    done
    node tests/runtime/forward-check.ts .tmp/made-up-gemma2-int8 .tmp/made-up-gemma2-own-int8 --without relaxed --rounds 1 --positions 128
  }
  part "forward.js against NumPy, a made-up Gemma 2" made_up_gemma2
  part "the software threads, a made-up Gemma 2" node tests/runtime/threads-check.ts .tmp/made-up-gemma2-float32 .tmp/made-up-gemma2-int8 .tmp/made-up-gemma2-own-int8 --rounds 1

  # T331.2: a made-up Gemma 4
  made_up_gemma4() {
    mkdir -p .tmp
    for dtype in float32 float16 int8 int6; do python tests/make/make_gemma4.py .tmp/made-up-gemma4-$dtype $dtype; done
    for shape in own long shared; do
      python tests/make/make_gemma4.py .tmp/made-up-gemma4-$shape-float32 float32 $shape
      python tests/make/make_gemma4.py .tmp/made-up-gemma4-$shape-int8 int8 $shape
    done
    for dtype in float32 float16 int8 int6; do python tests/make/make_gemma4.py .tmp/made-up-gemma4-embedded-$dtype $dtype embedded; done
    for memory in "" --plain --wide; do
      node tests/runtime/forward-check.ts .tmp/made-up-gemma4-float32 .tmp/made-up-gemma4-float16 .tmp/made-up-gemma4-int8 .tmp/made-up-gemma4-int6 .tmp/made-up-gemma4-own-float32 .tmp/made-up-gemma4-own-int8 .tmp/made-up-gemma4-shared-float32 .tmp/made-up-gemma4-shared-int8 --rounds 1 --positions 128 $memory
      node tests/runtime/forward-check.ts .tmp/made-up-gemma4-embedded-float32 .tmp/made-up-gemma4-embedded-float16 .tmp/made-up-gemma4-embedded-int8 .tmp/made-up-gemma4-embedded-int6 --rounds 1 --positions 128 $memory
      node tests/runtime/forward-check.ts .tmp/made-up-gemma4-long-float32 .tmp/made-up-gemma4-long-int8 --rounds 1 --positions "$([ -z "$memory" ] && echo 960 || echo 400)" $memory
    done
    node tests/runtime/forward-check.ts .tmp/made-up-gemma4-int8 .tmp/made-up-gemma4-int6 .tmp/made-up-gemma4-own-int8 .tmp/made-up-gemma4-shared-int8 .tmp/made-up-gemma4-embedded-int8 --without relaxed --rounds 1 --positions 128
  }
  part "forward.js against NumPy, a made-up Gemma 4" made_up_gemma4
  part "the software threads, a made-up Gemma 4" node tests/runtime/threads-check.ts .tmp/made-up-gemma4-float32 .tmp/made-up-gemma4-int8 .tmp/made-up-gemma4-own-int8 .tmp/made-up-gemma4-shared-int8 .tmp/made-up-gemma4-embedded-int8 --rounds 1

  # T342: a made-up Spark-X2.5
  made_up_spark() {
    mkdir -p .tmp
    for dtype in float32 float16 int8 int6; do python tests/make/make_spark.py .tmp/made-up-spark-$dtype $dtype; done
    for shape in own long; do
      python tests/make/make_spark.py .tmp/made-up-spark-$shape-float32 float32 $shape
      python tests/make/make_spark.py .tmp/made-up-spark-$shape-int8 int8 $shape
    done
    for memory in "" --plain --wide; do
      node tests/runtime/forward-check.ts .tmp/made-up-spark-float32 .tmp/made-up-spark-float16 .tmp/made-up-spark-int8 .tmp/made-up-spark-int6 .tmp/made-up-spark-own-float32 .tmp/made-up-spark-own-int8 --rounds 1 --positions 128 $memory
      node tests/runtime/forward-check.ts .tmp/made-up-spark-long-float32 .tmp/made-up-spark-long-int8 --rounds 1 --positions "$([ -z "$memory" ] && echo 960 || echo 400)" $memory
    done
    node tests/runtime/forward-check.ts .tmp/made-up-spark-int8 .tmp/made-up-spark-int6 .tmp/made-up-spark-own-int8 --without relaxed --rounds 1 --positions 128
  }
  part "forward.js against NumPy, a made-up Spark-X2.5" made_up_spark
  part "the software threads, a made-up Spark-X2.5" node tests/runtime/threads-check.ts .tmp/made-up-spark-float32 .tmp/made-up-spark-int8 .tmp/made-up-spark-own-int8 --rounds 1

  # T255: a made-up SmolLM3
  made_up_smollm3() {
    mkdir -p .tmp
    for dtype in float32 float16 int8 int6; do python tests/make/make_smollm3.py .tmp/made-up-smollm3-$dtype $dtype; done
    for memory in "" --plain --wide; do
      node tests/runtime/forward-check.ts .tmp/made-up-smollm3-float32 .tmp/made-up-smollm3-float16 .tmp/made-up-smollm3-int8 .tmp/made-up-smollm3-int6 --rounds 1 --positions 128 $memory
    done
    node tests/runtime/forward-check.ts .tmp/made-up-smollm3-int8 .tmp/made-up-smollm3-int6 --without relaxed --rounds 1 --positions 128
  }
  part "forward.js against NumPy, a made-up SmolLM3" made_up_smollm3

  # T233 / T364: 27B and Saluki dry-run tools
  part "the 27B's tool, on a made-up model" env STAGES=dry bash tests/page/page_27b.sh
  part "Saluki's tool, on a made-up model" env STAGES=dry bash tests/page/page_saluki.sh
}

run_full_unicode() {
  # T206: the pre-tokenizers against the real ones at every code point (about 90 s, too long for the deploy)
  part "the pre-tokenizers at every code point" env EVERY_CODE_POINT=1 python -m pytest tests/unit/test_bytebpe.py -q -k every_character
  # T663: the NFC and NFKC at every code point, against the tokenizers library's (about 10 s)
  part "the normalizers at every code point" env EVERY_CODE_POINT=1 python -m pytest tests/unit/test_tokenizer.py -q -k every_code_point
}

run_full_formats() {
  # T266: the ids the page sends for every Hugging Face entry of the list against the real apply_chat_template
  part "the formats against the real ones" formats "$@"
}

run_full_suite() {
  run_full_core
  run_full_families_a
  run_full_families_b
  run_full_unicode
  run_full_formats
}
