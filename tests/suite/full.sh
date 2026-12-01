# tests/suite/full.sh (T746): full test suite profile (heavier forward/threads/format checks).
run_full_suite() {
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
  # T229: a made-up Qwen3.5 (hybrid attention; no real one is small enough for the build): float32 to NumPy's numbers,
  # int8 within the line of a made-up model, one with a state as large as a real model's for the memory after the
  # checkpoint against footprint(); on a shared memory, a plain one and a 64-bit one
  # (the review: and the float16 and six-bit files, which the page opens too: a Safari keeps a 4B in six bits)
  made_up_qwen35() {
    mkdir -p .tmp
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-float32 float32
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-float16 float16
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-int8 int8
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-int6 int6
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-state int8 state
    # heads of 256, as every real Qwen3.5 has (the others' are 32 and 64); a plain memory with float16 keys and values too, which
    # a 4B or a 9B keeps past 4 GiB: the attention kernels on heads that wide
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-wide-float32 float32 wide
    python tests/make/make_qwen35.py .tmp/made-up-qwen35-wide-int8 int8 wide
    for memory in "" --plain --wide; do
      node tests/runtime/forward-check.ts .tmp/made-up-qwen35-float32 .tmp/made-up-qwen35-float16 .tmp/made-up-qwen35-int8 .tmp/made-up-qwen35-int6 .tmp/made-up-qwen35-state .tmp/made-up-qwen35-wide-float32 .tmp/made-up-qwen35-wide-int8 --rounds 1 --positions 128 $memory
    done
    node tests/runtime/forward-check.ts .tmp/made-up-qwen35-wide-int8 --rounds 1 --positions 128 --plain --half-keys
    # Safari's path, with no relaxed SIMD (8-bit activations: matmul_q8 and matmul_q6), where a 4B is held in six bits
    node tests/runtime/forward-check.ts .tmp/made-up-qwen35-int8 .tmp/made-up-qwen35-int6 .tmp/made-up-qwen35-state --without relaxed --rounds 1 --positions 128
  }
  part "forward.js against NumPy, a made-up Qwen3.5" made_up_qwen35
  # T230, T231: made-up ternary models (the real ones are too large for the build): the shape of Ternary Bonsai 1.7B,
  # the same with a classifier of its own and outlier channels, a hybrid one as Ternary Bonsai 2 27B is, and that one
  # in a rotated basis (T237), as the 27B's file is, and that with the embedding as the classifier (version 2 of the
  # basis: the review of T237); on a
  # shared memory, a plain one and a 64-bit one, and without relaxed SIMD (matmul_t2, the same numbers to the bit)
  made_up_ternary() {
    mkdir -p .tmp
    for kind in qwen3 own hybrid rotated rotated-tied; do python tests/make/make_ternary.py .tmp/made-up-ternary-$kind ternary $kind; done
    for memory in "" --plain --wide "--without relaxed"; do
      node tests/runtime/forward-check.ts .tmp/made-up-ternary-qwen3 .tmp/made-up-ternary-own .tmp/made-up-ternary-hybrid .tmp/made-up-ternary-rotated .tmp/made-up-ternary-rotated-tied --rounds 1 --positions 128 $memory
    done
  }
  part "forward.js against NumPy, made-up ternary models" made_up_ternary
  # T237: the same made-up Qwen3.5 folded into a rotated basis (Ternary Bonsai 2 27B's): forward.js turns every
  # matrix's input and the embedding's rows back, to NumPy's numbers
  made_up_rotated() {
    python tests/make/make_qwen35.py .tmp/made-up-rotated-float32 float32 small rotated
    python tests/make/make_qwen35.py .tmp/made-up-rotated-int8 int8 small rotated
    python tests/make/make_qwen35.py .tmp/made-up-rotated-state int8 state rotated
    for memory in "" --plain --wide; do
      node tests/runtime/forward-check.ts .tmp/made-up-rotated-float32 .tmp/made-up-rotated-int8 .tmp/made-up-rotated-state --rounds 1 --positions 128 $memory
    done
  }
  part "forward.js against NumPy, a made-up Qwen3.5 in a rotated basis" made_up_rotated
  # T260: a made-up LFM2 (convolution layers among attention layers; no real one is small enough for the build): float32
  # and float16 to NumPy's numbers, int8 and six bits within the line of a made-up model, the prompt in blocks to the
  # bit, a position out of turn refused, the memory after the checkpoint against footprint(); the 350M's order of
  # layers, the 230M's with a classifier of its own, and four taps; on a shared memory, a plain one and a 64-bit one,
  # and without relaxed SIMD (Safari's path)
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
  # T261: a made-up Gemma 3 (a norm behind the attention and the FFN, a GELU in the gate, local layers; no real one is
  # small enough for the build): float32 and float16 to NumPy's numbers, int8 and six bits within the line of a made-up
  # model, the prompt in blocks to the bit, the memory after the checkpoint against footprint(); a window of 48
  # positions and one of 5 within the 128 compared, and one of 300 past where the cache first grows (400 positions); on a
  # shared memory, a plain one and a 64-bit one, and without relaxed SIMD (Safari's path). T510.1: the local layers keep
  # their window alone, in a ring of the window and a block, 316 positions for the window of 300 (21 for the one of 5,
  # six times round in 128): on the shared memory to 960 positions, three times round, with blocks across its seam.
  # (T510: the windows of 48 and 300 on a text of every token in turn are read in the light suite, above)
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
  # T612: a made-up Gemma 2 (a Gemma 3's layers without the norms of the heads, its attention's scores and its logits
  # capped): the capped attention's kernels, of float32 keys (the grouped-query one) and of float16 (own, a key for
  # every head, on the shared memory), against NumPy; on a shared memory, a plain one and a 64-bit one, and without
  # relaxed SIMD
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
  # T331.2: a made-up Gemma 4 (a Gemma 3's layers, the full-attention ones with heads twice as wide, turned in part by the
  # whole head's angles; the heads of v normalized, a number every layer ends with, the logits capped): as the Gemma 3
  # above, each shape of tests/make/make_gemma4.py (T330.2: shared, its last layers reading others' keys and values; T329.2:
  # embedded, and an embedding of every layer, in every dtype)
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
  # T342: a made-up Spark-X2.5 (local layers that turn their whole heads, the others a quarter of each; a gate of each
  # head's output; the exact GELU): as the Gemma 3 above, each shape of tests/make/make_spark.py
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
  # T255: a made-up SmolLM3 (every fourth layer's q and k not turned by RoPE; the real one is too large for the build):
  # float32 and float16 to NumPy's numbers, int8 and six bits within the line of a made-up model, the prompt in blocks
  # to the bit; on a shared memory, a plain one and a 64-bit one, and without relaxed SIMD (Safari's path)
  made_up_smollm3() {
    mkdir -p .tmp
    for dtype in float32 float16 int8 int6; do python tests/make/make_smollm3.py .tmp/made-up-smollm3-$dtype $dtype; done
    for memory in "" --plain --wide; do
      node tests/runtime/forward-check.ts .tmp/made-up-smollm3-float32 .tmp/made-up-smollm3-float16 .tmp/made-up-smollm3-int8 .tmp/made-up-smollm3-int6 --rounds 1 --positions 128 $memory
    done
    node tests/runtime/forward-check.ts .tmp/made-up-smollm3-int8 .tmp/made-up-smollm3-int6 --without relaxed --rounds 1 --positions 128
  }
  part "forward.js against NumPy, a made-up SmolLM3" made_up_smollm3
  # T148: the default choice of the GPU or the CPU for a prompt's blocks, with a made-up GPU's worker
  part "the GPU or the CPU by default" node tests/gpu/gpu-default-check.ts
  part "the software threads" node tests/runtime/threads-check.ts
  # T229: the value heads of a linear-attention layer's delta rule shared out among the threads, to the bit, and a thread
  # that stops in the middle of one (the review: its state is written beside the old one, so the phase can be run again)
  part "the software threads, a made-up Qwen3.5" node tests/runtime/threads-check.ts .tmp/made-up-qwen35-float32 .tmp/made-up-qwen35-int8 .tmp/made-up-qwen35-state --rounds 1
  # and with every address above 4 GiB (--wide --high), where a Qwen3.5 4B or 9B keeps its states and its tensors of the linear layers
  part "the software threads, a made-up Qwen3.5 above 4 GiB" node tests/runtime/threads-check.ts .tmp/made-up-qwen35-int8 .tmp/made-up-qwen35-state --wide --high --rounds 1 --positions 24
  part "the software threads, made-up ternary models" node tests/runtime/threads-check.ts .tmp/made-up-ternary-qwen3 .tmp/made-up-ternary-rotated --rounds 1
  # T686: and with the ternary products' sums in int16 (matmul_t2x, x86's form) taken whatever the device: to the bit
  # with any count, and against an engine that does not take them
  part "the software threads, made-up ternary models with the sums in int16" node tests/runtime/threads-check.ts .tmp/made-up-ternary-qwen3 .tmp/made-up-ternary-hybrid --rounds 1 --pairs on
  part "the software threads, a made-up Qwen3.5 in a rotated basis" node tests/runtime/threads-check.ts .tmp/made-up-rotated-float32 .tmp/made-up-rotated-int8 --rounds 1
  # T260: an LFM2's matrices shared out among the threads, to the bit, a thread that stops in the middle of a phase (the
  # convolution's rows are this thread's alone, outside every phase), and with every address above 4 GiB
  part "the software threads, a made-up LFM2" node tests/runtime/threads-check.ts .tmp/made-up-lfm2-float32 .tmp/made-up-lfm2-int8 .tmp/made-up-lfm2-four-int8 --rounds 1
  part "the software threads, a made-up LFM2 above 4 GiB" node tests/runtime/threads-check.ts .tmp/made-up-lfm2-int8 .tmp/made-up-lfm2-four-int8 --wide --high --rounds 1 --positions 24
  # T261: and a made-up Gemma 3, whose local layers hand each token's heads the cache from its window's first position on
  part "the software threads, a made-up Gemma 3" node tests/runtime/threads-check.ts .tmp/made-up-gemma3-float32 .tmp/made-up-gemma3-int8 .tmp/made-up-gemma3-own-int8 --rounds 1
  # T612: and a made-up Gemma 2, whose heads' jobs are the capped attention's
  part "the software threads, a made-up Gemma 2" node tests/runtime/threads-check.ts .tmp/made-up-gemma2-float32 .tmp/made-up-gemma2-int8 .tmp/made-up-gemma2-own-int8 --rounds 1
  # T331.2: and a made-up Gemma 4, whose layers' heads and FFN are of two widths
  part "the software threads, a made-up Gemma 4" node tests/runtime/threads-check.ts .tmp/made-up-gemma4-float32 .tmp/made-up-gemma4-int8 .tmp/made-up-gemma4-own-int8 .tmp/made-up-gemma4-shared-int8 .tmp/made-up-gemma4-embedded-int8 --rounds 1
  part "the software threads, a made-up Spark-X2.5" node tests/runtime/threads-check.ts .tmp/made-up-spark-float32 .tmp/made-up-spark-int8 .tmp/made-up-spark-own-int8 --rounds 1
  # T233's review: the tool that holds Ternary Bonsai 2 27B to its references (tests/page/page_27b.sh) is run when the model's
  # computation may have changed, which is seldom, and a tool that is seldom run goes out of step with forward.js unseen. Its
  # dry stage runs a made-up model of the 27B's kind through the comparison, the long prompt, the speed and the memory, the
  # engine broken on purpose where it must be caught (a minute, no download)
  part "the 27B's tool, on a made-up model" env STAGES=dry bash tests/page/page_27b.sh
  # T364: the same for Underdog Saluki 27B's tool (tests/page/page_saluki.sh), which shares tests/page/page-27b.ts with it: a made-up
  # model of llama.cpp's blocks through the reference's NumPy pass, both conversions and every mode (a minute)
  part "Saluki's tool, on a made-up model" env STAGES=dry bash tests/page/page_saluki.sh
  # T206: the pre-tokenizers against the real ones at every code point (about 90 s, too long for the deploy)
  part "the pre-tokenizers at every code point" env EVERY_CODE_POINT=1 python -m pytest tests/unit/test_bytebpe.py -q -k every_character
  # T663: the NFC and NFKC at every code point, against the tokenizers library's (about 10 s)
  part "the normalizers at every code point" env EVERY_CODE_POINT=1 python -m pytest tests/unit/test_tokenizer.py -q -k every_code_point
  # T266: the ids the page sends for every Hugging Face entry of the list against the real apply_chat_template
  # (tests/eval/format_check.py: config.json, the tokenizers and the heads of the weights by Range, no weights; DIFF and STALE
  # fail, KNOWN, LENIENT and UNMEASURED say theirs). Needs the reference tools (tests.yml installs them for the full
  # suite: transformers, protobuf, and numba for PLaMo's tokenizer in .tmp/numba-site)
  part "the formats against the real ones" formats
}
