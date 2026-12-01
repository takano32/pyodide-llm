#!/usr/bin/env bash
# tests/suite.sh (T193): the tests of deploy.yml and tests.yml, in one place so that a branch's tests.yml runs the very
# steps the deploy runs (the deploy runs on main only).
#
#   bash tests/suite.sh light   what keeps a broken page off the site: the engine's pytest, the page's modules in Node,
#                               the smoke test on the latest Pyodide (the deploy runs this one, and tests.yml by default)
#   bash tests/suite.sh full    and the heavier checks: forward.js against NumPy (shared, --plain, --wide), the default
#                               choice of the GPU or the CPU (gpu-default-check) and the software threads (tests.yml
#                               every night, and with full=true)
#
# The owner, 2026-09-27: "たまーにフルテストする感じでコミットたくさんあるときは軽くしたい". Needs what `make models
# kernels` makes and the Python packages of the workflows; the build is the workflow's own step.
set -euo pipefail
suite=${1:-}
case "$suite" in
  light | full) ;;
  *) echo "usage: bash tests/suite.sh light|full (not '$suite')" >&2; exit 2 ;;
esac
echo "suite: $suite, starting"
# T384: no test waits forever. One run of the full suite stood still for 88 minutes after a test's last line with nothing
# in the log to say where (run 38024999470). Every node of the suite has a limit (TEST_LIMIT seconds, 30 minutes: the
# longest test takes about ten); at the limit tests/limited.ts prints where the test stood and what kept it alive, and
# kills it, which fails the suite.
node() {
  # (T584: with RUNTIME=bun, the tests Bun cannot run are left out, each with a line that says so: TASKS.md's T585)
  if [ "${RUNTIME:-node}" = bun ] && [ -n "${BUN_LEAVES[$1]:-}" ]; then echo "$1: left out with Bun (${BUN_LEAVES[$1]})"; return 0; fi
  command "${RUNTIME:-node}" tests/limited.ts "${TEST_LIMIT:-1800}" "$@"
}
# T584: what Bun (1.4.4) cannot run, and why
declare -A BUN_LEAVES=(
  [tests/memory-check.ts]="its WebAssembly memory grows by a copy, about a second a time for a 1.8 GB model: past the limit"
  [tests/blocks-forward-check.ts]="its 64-bit WebAssembly memory is off (BUN_JSC_useWasmMemory64), and on a shared one posted to a worker arrives 32-bit: oven-sh/bun#45739"
)
# T266: a Python script with a limit, as node() has (tests/limited.ts runs Node alone): at the limit faulthandler prints
# where every thread stood and exits 1. FORMATS_LIMIT seconds, 30 minutes (the job's limit is 90)
python_limited() {
  local seconds=$1
  shift
  python -c 'import faulthandler, os, runpy, sys
faulthandler.dump_traceback_later(int(sys.argv[1]), exit=True)
sys.argv = sys.argv[2:]
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name="__main__")' "$seconds" "$@"
}
formats() {
  # (the downloads in .tmp, transformers' own files too: nothing under $HOME)
  HF_HOME="$PWD/.tmp/hf" PYTHONPATH="$PWD/.tmp/numba-site${PYTHONPATH:+:$PYTHONPATH}" \
    python_limited "${FORMATS_LIMIT:-1800}" tests/format_check.py .tmp/format-check
}
# each part's name and seconds, for the log (tests/ci.ts reads the lines that start with "suite:" and "--- ")
part() {
  local name=$1 began=$SECONDS
  shift
  echo "--- $name"
  "$@"
  echo "--- $name: $((SECONDS - began)) s"
}

part "unit tests of the engine" python -m pytest tests -q
# the ledger: TASKS.md keeps the tasks still moving and a table of contents made from their headings, docs/tasks/ the done ones
part "the ledger's tables of contents" python tests/ledger.py --check
if command -v ruff >/dev/null 2>&1; then part "Python lint (ruff)" ruff check src/python scripts tests/unit; fi
if command -v pyright >/dev/null 2>&1; then part "Python types (pyright)" pyright; fi
# T639.11: the ctypes signatures Python gives the SIMD kernels (engine/kernels.py) against the kernels' AssemblyScript
# declarations (and the built simdkernel.so's export types): an argument's type, their number, a kernel that is not there
part "the kernels' ctypes signatures" python tests/kernel_signatures.py
# T401 (1): an entry's bos and its format go together (no fetch: the entries' text and a second copy of the token in
# front of each format; the real apply_chat_template is tests/format_check.py's, the full suite's: T266)
part "the entries' bos and formats" node tests/bos-check.ts

# Node alone: the benchmark's tables (T45), the table CI writes (T82), the list, the kept models, the service worker...
page_modules() {
  node tests/bench/bench.ts
  node tests/page-memory.ts
  node tests/wake.ts
  node tests/summary-check.ts
  node tests/models-check.ts
  # T309: the families the page and README say a repository may be of, and README's numbers of the list's entries,
  # held to the converter's table (scripts/python_facts.py's families) and to the list
  node tests/docs-check.ts
  # T367.1: where in a tree what is (tests/tree.ts, tests/tree.py and their one rule), on made-up trees of every layout
  # the tools are to read; and the one reader of how a file takes its neighbours' names (tests/imports.ts), on made-up texts
  node tests/tree-check.ts
  node tests/imports-check.ts
  # T391.6: the server of the site and the end of a tool, which every tool that drives a browser shares (tests/serving.ts,
  # tests/leave.ts): no browser, a made-up folder, a close that never returns (a second or so)
  node tests/serving-check.ts
  # T357.5: the stand-ins the checks below run the product on (tests/fakes/: the Cache API, fetch, a Worker's face, the
  # clock of a token, Pyodide's proxies and a generator's face), each by itself: what each does as the thing it stands
  # for, which a check that uses it leans on without saying (under a second)
  node tests/fakes-check.ts
  # T357.6: the Node tools' one place for fetching (tests/fetching.ts: a file held to its length, asked for again where
  # another try may mend it, not where the server refused) on a server of this machine; and through it and Python's
  # (tests/fetching.py) the text of Wikipedia and the files gguf.yml compares (a second or so; nothing leaves the machine)
  node tests/fetching-check.ts
  # T679: which run of deploy.yml `node tests/ci.ts deploy` waits for (tests/ci-runs.ts: the push's before a dispatch's,
  # the run the job "again" started when main moved on or the call came late), on made-up lists of runs (under a second)
  node tests/ci-check.ts
  # T690's review: the wait of tests/ci.ts as a process, with a `gh` of its own that is 404 for a run just dispatched (about 6 s;
  # nothing leaves the machine)
  node tests/ci-wait-check.ts
  # T368.1: the type check of what a browser runs (tsc --noEmit on three programs: the pages' scripts, the runtime's
  # TypeScript, the Service Worker as the JavaScript it is), that a type's import is said as one, and the count of the
  # anys that are written (T473: no more than there are now); T368.8: and that a name a file of the runtime uses without
  # declaring or importing it is an ambient name the runtime means (the one thing of a wrong name that tsc lets pass).
  # Then the tool that says whether two builds are the same code (tests/dist-same.ts, the proof of a step that only
  # adds types) and what blanks a .ts file's types for the tools, on made-up builds and texts; and (T481) the tool that
  # says whether the sources of two commits are the same code by their syntax trees (tests/same-syntax.ts: what a
  # bundler prints away, a shorthand opened, a number written otherwise), on made-up texts
  node tests/types.ts
  node tests/dist-same-check.ts
  node tests/same-syntax-check.ts
  # T368.2: the shapes that cross a line as plain objects are types (src/runtime/contracts/): what reads them for the
  # checks that hold each to its two ends (plan-keys-check, worker-modules-check and worker-sink-check, below), on
  # made-up types; that those files hold types alone and are read with `import type`; and the conduct's requests held
  # to the tuples conduct.py yields and to the answerers
  node tests/contracts-check.ts
  # T367.3.1: what is asked of a build (tests/dist-check.ts, run on the build itself after `npm run build`) and how a
  # tool reads a module of a build (tests/bundle.ts), on made-up builds
  node tests/dist-rules-check.ts
  # T367.2: the site's Python as two archives (scripts/python_archive.py): what goes in and that the same sources give the same
  # bytes, that they hold what the tools walk and place, and the worker's way with them (a stand-in of Pyodide, and Pyodide)
  node tests/python-archive-check.ts
  # T367.4: what says "the site was updated while this page was open", with stand-ins of a fetch (404, the 500s, a line
  # that dropped, no answer), and, in the sources, what becomes of each file that is asked for later (under a second)
  # T380.1: how a failure is carried and told apart (src/runtime/failure.ts): a Failure and its kinds, what is read of
  # whatever else is thrown (Python's exceptions as Pyodide hands them over, a memory that ran out in its three shapes,
  # a thing that is no error), and that the sources put no mark on an Error in another way (under a second)
  node tests/failure-check.ts
  # T380.1: the table of why a model is not on the GPU (src/runtime/forward/reasons.ts): every sentence whole, one
  # cause one sentence, written nowhere else, and read by forward.ts's parts, the GPU's worker and the pages alone
  node tests/reasons-check.ts
  # T477: forward/paths.ts, what /benchmark/ times of the model page's own path, alone: a stand-in of the engine and
  # a made-up clock (the sides in turn, the warm-up left out, a GPU's side not taken whole, the threads' search) (under a second)
  node tests/paths-check.ts
  # T380.2: every place that catches a failure and tells nobody (tests/silent.ts reads them off the syntax trees),
  # held to a table of why it may; one that is written without a row fails, and is told the ways out (under a second)
  node tests/silent-check.ts
  node tests/updated-check.ts
  # T439: what the worker tells the page where it goes on, slower, without a file of its build that is gone (stand-ins)
  node tests/worker/worker-outdated-check.ts
  node tests/ladder-check.ts
  node tests/kept-check.ts
  node tests/coi-js-check.ts
  node tests/gpu/gpu-choice-check.ts
  # T366: the device's key holds the WGSL a device is given and no function's source: one character more in any piece of
  # the engine's shaders moves it, and a formatter's, a minifier's or a bundler's way with the file does not (about 15 s)
  node tests/device-key-check.ts
  # T351: what tsc does not hold of the names shaders.ts (the window) and its modules (src/runtime/shaders/) hand one
  # another: each module comes after those it takes from, and the window exports every name the modules export where
  # they are declared (the tools read the window as JavaScript: a name dropped is undefined there without a word)
  node tests/shaders-modules-check.ts
  # T379.1: the catalogue of the engine's shaders (shaders/engine.ts) by itself: its rows in the recorded order (the
  # order is the device's key), every combination of each maker's choices, no text twice, ENGINE the rows by name, and
  # the key the fold of the rows (under a second)
  node tests/shaders-catalogue-check.ts
  # T225's review: /benchmark/'s layer check against devices that round the cache's float16 as WGSL lets them (about 10 s)
  node tests/layer-check.ts
  node tests/worker/worker-sink-check.ts
  # T129: where fetching and loading meet in worker.js, on made-up fetches and a fast clock (a few seconds)
  node tests/worker/worker-check.ts
  # T464 (out of it): the place of the weights, /benchmark/'s shared memory, what is thrown and is no Error, a stop during
  # a run and the GPU lost under one, on the same harness (a few seconds)
  node tests/worker/worker-memory-check.ts
  # T357: what a conversion asks of huggingface.co, in order, for every kind of source the page converts (one file, shards, a
  # GGUF alone and with another repository's vocabulary, the tokenizer's candidates, the optional files), on a made-up hub
  # and a converter's stand-in, against tests/fixtures/conversion-fetches.json (T374.2.1: by the real conduct in Pyodide
  # and the worker's loop that answers it: about five seconds)
  node tests/worker/worker-fetches-check.ts
  # T374.2.1: the worker's loop that answers a conversion's conduct, alone (a stand-in generator, no Pyodide): every kind
  # of request, a file that is not there, failures and cancelled loads, every proxy let go, and T403's file handle
  node tests/worker/worker-conduct-check.ts
  # T374.4: what the Node tools that convert a model answer the same conduct with (tests/conducting.ts), alone: a
  # stand-in generator, a folder under .tmp/, no Pyodide (under a second)
  node tests/conducting-check.ts
  # T350, T378.3: what tsc does not hold of the worker and its modules (src/runtime/worker/): no imported name hidden
  # by a local, no top-level name twice (one name in the one context the two checks above run them in); T368.2: the
  # messages' types have nothing that nobody writes or reads, and every message posted says its type to tsc
  node tests/worker/worker-modules-check.ts
  # T378.3: what the worker's modules hold has owners: request.js (what the page asked for with a load) as the module
  # it is, and loaded.js (the model loaded now) on a stand-in of Pyodide and of a model: no model, no network
  node tests/worker/worker-parts-check.ts
  # T462: the worker's start (runtime.ts's init()) run whole: the version of Pyodide, its loader by its URL, engine.zip,
  # the kernels for Python, forward.ts's kernels, and NumPy where forward.ts does not come (a made-up Pyodide; a second)
  node tests/worker/worker-init-check.ts
  # T349: what tsc does not hold of what forward.ts and its modules (src/runtime/forward/) hand one another: no ring of
  # imports, a part takes nothing createForward() never hands it, every key made of shape, weights, … is taken by a
  # part, and what is read of the two parts' state is their getters
  node tests/forward-modules-check.ts
  # T357: the plan Python hands forward.js and the plan forward.js hands the GPU's worker, each held to both of its ends:
  # a key written and read nowhere, or read and never written (undefined without a word), for one made-up model of every
  # layout and dtype (under a second); T375.2: and the one plan written by hand, /benchmark/'s made-up
  # model's (src/runtime/benchmark/madeup.ts), held to the plan Python makes for the same header
  node tests/plan-keys-check.ts
  # T622: a token's frame as createForward() lays it out from the plan, held array by array to the one footprint()
  # counts from the header and the form (forward/memory.ts's frameOf()), every architecture and kind of layer (a second)
  node tests/frame-check.ts
  # T355: the names the model page's script (src/pages/index.astro and src/page/) and /benchmark/'s use: declared,
  # imported, or a page's globals (the .astro scripts are in no program of tsc's, the build does not say a name that
  # is nowhere, and tsc takes a page's own names for the modules'); T378.5: what the parts hold has owners (model.ts,
  # answer.ts, running.ts): no imported name hidden by a local, no top-level name twice, and the owners read nothing
  # of a page
  node tests/page-modules-check.ts
  # T378.5: the owners of the pages' state each by itself, imported by Node as the modules they are (model.ts, answer.ts,
  # running.ts: what each event changes and nothing else), and the model a visit opens with (opening.ts, a process a visit)
  node tests/page-parts-check.ts
  # T556: what an answer's Markdown makes with the latest marked (from jsDelivr, as the page takes it), before DOMPurify:
  # what is drawn, and what is said as text (the model's HTML, links, images). The browser's part: markdown-in-browser.ts
  node tests/markdown-check.ts
  # T505.3: which file of a repository nobody listed is its model (src/page/repository.ts: safetensors, else the best
  # GGUF by the order of the quantizations, else the owner's sentence), on made-up lists and on real ones' names
  node tests/repository-check.ts
  # T353: what tsc does not hold of /benchmark/'s GPU worker (src/runtime/benchmark/gpu.ts) and its modules: no ring of
  # imports, every field of the object the steps share used, every message posted says its type, a message as the
  # window's onmessage is set answered once; and the names the tables' modules (src/benchmark/tables/, JavaScript) use
  node tests/bench/bench-modules-check.ts
  # T642.17's review: which shaders /benchmark/'s GPU worker offers by what a device has (shader-f16, subgroups, WGSL's
  # subgroup_id and packed dot), its steps run on a WebGPU that computes nothing, each of 8 cases in a process of its own
  node tests/bench/bench-features-check.ts
  # T301's review: the GPU step "info" where there is no navigator.gpu, no adapter, a request that throws or a device that is
  # refused (none here, or failed: the section's state), a process each
  node tests/bench/bench-info-check.ts
  # T263: the GPU step "nan" and its reading on made-up devices (one that carries a NaN, one that makes it 0, one whose
  # max() drops it, one whose pack2x16float() clamps, one that folds x != x, one without shader-f16), a process each
  node tests/bench/bench-nan-check.ts
  # T352, T378.4: what tsc does not hold of the model's GPU worker (src/runtime/gpu.ts) and its modules (src/runtime/gpu/):
  # its state's owners (model, stopping and lost are hidden nowhere and read where a function runs; every field of the
  # model's record is set in its owner's file and read somewhere), every message posted says its type, and messages as
  # the window's receiver is set played once, in order (the worker runs only where there is a GPU)
  node tests/gpu/gpu-modules-check.ts
  # T378.4: the parts of that worker that hold its state, each by itself on a WebGPU that writes down what it is asked
  # and computes nothing: device.js's record and its end, weights.js's (and a checkpoint that comes in stretches, for a
  # model on the GPU alone), block.js's (the cache grown, a block's dispatches and answer) (under a second)
  node tests/gpu/gpu-worker-parts-check.ts
  # T465.1: forms.ts choosing a prompt's attention and tiled forms on that WebGPU, whose checks' dispatches are answered
  # as the shaders would (tests/fakes/gpu-answers.ts): every form right, and each check refusing an answer a little off
  # (about 15 s)
  node tests/gpu/gpu-forms-check.ts
  # T465.3, T465.4: the same of a generated token's forms: its attention (tokenattention.ts) and its layer (tokenforms.ts)
  # (about 55 s)
  node tests/gpu/gpu-tokens-check.ts
  # T642.11: reference.ts, the JavaScript a token's check holds the GPU to, by itself against gpu_answers.py's NumPy:
  # a matrix's rows (int8, ternary, Q4_K) as they are and quantized, the norms, GELU (about 10 s)
  node tests/gpu/gpu-reference-check.ts
  # T465.5: start.ts's start() whole on it: ready with every form chosen, a token's forms wrong, no attention right (about 12 s)
  node tests/gpu/gpu-start-check.ts
  # T357.3: the parts of the tool that checks the GPU in CI (tests/gpu/gpu-check.ts, which runs there alone), each by itself
  # on made-up numbers: its measures, which made-up models an engine runs, a model's verdict and its steps' for runs as
  # they should be and wrong in one thing each, the tables, that the harness is a module whose imports are files of this
  # tree, the references' two classes in the native Python (under a second)
  node tests/gpu/gpu-check-parts-check.ts
  # T130's review, on forward.js's createForward() with kernels that do nothing: the KV cache grows in place without losing a
  # byte, and footprint() holds what is allocated (a few seconds); T223's: the search for the software threads on noisy times
  node tests/memory-check.ts
  node tests/thread-search-check.ts
  # T378.1: the software threads' part (forward/threads.js) by itself, with stand-ins for its neighbours: what the engine
  # tells it (a count to use, a search, a generation, a token, a stop) changes what it says, in any order (under a second)
  node tests/threads-part-check.ts
  # T378.2: the GPU's side (forward/gpuside.js) by itself the same way: a stand-in of the GPU's worker that answers on this
  # thread, a clock the test moves, two pages of memory: what the engine tells it (a generation, a prompt, a step, where
  # the CPU wrote, a side, a let-go) and every way a request is refused (under a second)
  node tests/gpu/gpu-part-check.ts
  # T450: an engine on the GPU alone made in Node (kernels that do nothing, the GPU's stand-in): it starts no software
  # thread whatever is asked, its blocks and steps go to the GPU, and a token on the CPU loses it (under two seconds)
  node tests/gpu/gpu-alone-check.ts
  # T375.2: forward.ts reads what a model's layers are from the facts of Python's plan and from no architecture's name:
  # its createForward() on the kernels against the reference in NumPy (the native Python), for small float32 models of
  # the five architectures and of three whose facts are no architecture's pair (RMSNorms with GPT-2's FFN, LayerNorms
  # with a gated one, a Llama RoPE turns no layer of); and a plan without its layers' facts is refused (under a second)
  node tests/plan-facts-check.ts
  # T375.3: the parts the engine chooses as it is made, each by itself with stand-ins: the three kinds of layers, the two
  # FFNs and the cache of the keys and values (what goes out of a step, in what order and where; what position 0 clears)
  node tests/layer-parts-check.ts
  # T641.2: the readers of a model's tensors (forward/tensors.ts) by themselves, on a checkpoint the test writes by hand:
  # every kind of the file widened, the matrices as the kernels take them, the embedding's rows, the outlier columns
  node tests/tensors-check.ts
  # T375.4: the two tables of jobs.ts (the kinds of jobs; how a matrix's weights are packed) by themselves, with kernels
  # that write down their calls: every kind's call, tile and blocks, the warm-up, and each packing against Python's
  # registry of the dtypes (under a second)
  node tests/kernel-registry-check.ts
  # T375.5: what sizes a model before it is loaded, by the same tables as the engine: the architectures' lines, a
  # model's sizes of its header and form, footprint() with a table of kinds written in the test, and the GPU's side of
  # it (stand-ins alone; under a second)
  node tests/sizes-check.ts
  # T102, T103, T317: JSPI / WebNN / MLX 4-bit shader unit checks
  node tests/jspi-check.ts
  node tests/webnn-check.ts
  node tests/mlx4-shader-check.ts
}
part "unit tests of the page's modules" page_modules

# the page resolves the latest Pyodide release when it is opened, so test against that one
part "the latest Pyodide" npm install --no-save pyodide@latest
part "smoke test" node tests/smoke.ts
# T229: the kernels of Qwen3.5's linear attention against the same arithmetic in JavaScript (under a second)
part "the delta rule's kernels" node tests/delta-check.ts
# T260: the kernel of an LFM2's convolution layer against the same arithmetic in JavaScript and in NumPy, to the bit
# (under a second)
part "the convolution layer's kernel" node tests/conv-check.ts
# T230, T231: the kernels of the ternary weights against the same arithmetic in JavaScript, to the bit (under a second)
part "the ternary weights' kernels" node tests/ternary-check.ts
# T644.1: the int8 and int6 kernels every token of the default model takes (matmul_q8r, its tile, matmul_q6r, matmul_q8,
# matmul_q6, their corrections and quantize_x) against the same arithmetic in JavaScript in the same order, to the bit
# (under a second)
part "the int8 kernels" node tests/int8-check.ts
# T363.4: the kernels of llama.cpp's blocks (Underdog Saluki's weights as its GGUF has them) against the same arithmetic
# in JavaScript, to the bit, and the reading against the converter's own (one call of Python); every build, and each as
# Liftoff alone and TurboFan alone compile it (about 4 seconds)
part "the kernels of llama.cpp's blocks" node tests/blocks-check.ts
# T363.5: the page's forward pass on small models whose matrices are kept as llama.cpp's blocks (a type for each layer:
# Underdog Saluki's shape, and blocks beside rows of other kinds), on the real kernels: every call of the blocks' kernels
# held to the plan and to the model of the kernels, the logits to the engine in NumPy's, and the same logits to the bit
# without relaxed SIMD, with either tile, after a block, on a 64-bit memory and on software threads (about 14 seconds)
part "the forward pass on llama.cpp's blocks" node tests/blocks-forward-check.ts
# T237: the kernels of the rotated basis against the same arithmetic in JavaScript, to the bit (under a second)
part "the rotated basis's kernels" node tests/rotate-check.ts
# T243 (the review): the look at the GPU's float16 keys and values, finite_f16, on the four builds of the kernels forward.js
# instantiates: every half at every place of a 16-byte line, the rest after the eights (no engine's kvDim leaves one), a bad
# half just outside the run, an address above 4 GiB (a few seconds)
part "the finite look at float16" node tests/finite-check.ts
part "keys and values that were not finite, in a float16 cache" node tests/unfinite-check.ts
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
  node tests/forward-check.ts .tmp/made-up-lfm2-float32 .tmp/made-up-lfm2-int8 .tmp/made-up-lfm2-four-int8 .tmp/made-up-qwen35-int8 .tmp/made-up-ternary-hybrid --rounds 1 --positions 128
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
  node tests/binary-same-check.ts .tmp/made-up-binary-qwen3-ternary .tmp/made-up-binary-qwen3
  node tests/binary-same-check.ts .tmp/made-up-binary-rotated-ternary .tmp/made-up-binary-rotated
  node tests/forward-check.ts .tmp/made-up-binary-qwen3 --rounds 1 --positions 64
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
  node tests/forward-check.ts .tmp/made-up-gemma3-float32 .tmp/made-up-gemma3-long-float32 .tmp/made-up-gemma4-long-float32 .tmp/made-up-gemma4-shared-float32 --varied --rounds 1 --positions 400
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
part "attention's largest score" node tests/attention-check.ts
# T458: the engine tells the GPU's side what happened (run() where the CPU wrote, forward() each step timed, a generation
# begun) on forward.js's real CPU pass of llm-jp-3 150M with a made-up GPU's worker: a GPU far faster, its prompts and its
# steps (gpu-default-check --quick; the whole check is the full suite's), about 20 seconds. Each of the four ways to
# forget failed only the full check before
part "what the engine tells the GPU's side" node tests/gpu/gpu-default-check.ts --quick
# T483: the three windows of a worker (the model's, its GPU's, /benchmark/'s GPU's) await nothing before their receiver
# is set: a module worker's first message is lost where they do (under a second)
part "the workers' receivers come first" node tests/receivers-check.ts

if [ "$suite" = full ]; then
  # T262's review: every workflow job has a time limit and every step that installs a browser or runs apt has its own (and
  # apt's time-outs set first): the rule that was a sentence in AGENTS.md. Not the deploy's: a missing limit cannot break the
  # page, and the deploy's suite is what keeps a broken page off the site (T193); the next full suite says it (under a second)
  part "the workflows' time limits" node tests/workflows-check.ts
  # T346: the files past the size a file should have, said every night (never a failure)
  part "the sizes of the files" node tests/unchanged/unchanged.ts sizes
  # T678: the latest Pyodide's Unicode against the one engine.tokenizer's UNNORMALIZED was made against (T663), said on a
  # line that starts with "suite: warning:" (what tests/ci.ts shows of tests.yml), never failed (a few seconds)
  part "the latest Pyodide's Unicode" node tests/pyodide-unicode.ts
  # T438: a built script that changes is named again by every file that names it, to the page's scripts (what T367.4's
  # "the site was updated" rests on): the site built once, and once with each named script touched (about 3 minutes)
  part "a changed file's namers named again" node tests/names-follow-check.ts
  # T93: the forward pass of src/runtime/forward.js against NumPy's, on the site's models (the line is for 128 positions)
  part "forward.js against NumPy" node tests/forward-check.ts --rounds 1 --positions 128
  part "forward.js against NumPy, not shared" node tests/forward-check.ts stories260K tiny-lm --rounds 1 --positions 128 --plain
  # T130: a shared memory refused for a model whose float32 keys and values would not fit: float16 on a plain memory
  part "forward.js against NumPy, float16 on a plain memory" node tests/forward-check.ts tiny-lm llm-jp-3-150m --rounds 1 --positions 128 --plain --half-keys
  # T101: the 64-bit memory and its kernels
  part "forward.js against NumPy, 64-bit" node tests/forward-check.ts stories260K tiny-lm --rounds 1 --positions 128 --wide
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
      node tests/forward-check.ts .tmp/made-up-qwen35-float32 .tmp/made-up-qwen35-float16 .tmp/made-up-qwen35-int8 .tmp/made-up-qwen35-int6 .tmp/made-up-qwen35-state .tmp/made-up-qwen35-wide-float32 .tmp/made-up-qwen35-wide-int8 --rounds 1 --positions 128 $memory
    done
    node tests/forward-check.ts .tmp/made-up-qwen35-wide-int8 --rounds 1 --positions 128 --plain --half-keys
    # Safari's path, with no relaxed SIMD (8-bit activations: matmul_q8 and matmul_q6), where a 4B is held in six bits
    node tests/forward-check.ts .tmp/made-up-qwen35-int8 .tmp/made-up-qwen35-int6 .tmp/made-up-qwen35-state --without relaxed --rounds 1 --positions 128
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
      node tests/forward-check.ts .tmp/made-up-ternary-qwen3 .tmp/made-up-ternary-own .tmp/made-up-ternary-hybrid .tmp/made-up-ternary-rotated .tmp/made-up-ternary-rotated-tied --rounds 1 --positions 128 $memory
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
      node tests/forward-check.ts .tmp/made-up-rotated-float32 .tmp/made-up-rotated-int8 .tmp/made-up-rotated-state --rounds 1 --positions 128 $memory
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
      node tests/forward-check.ts .tmp/made-up-lfm2-float32 .tmp/made-up-lfm2-float16 .tmp/made-up-lfm2-int8 .tmp/made-up-lfm2-int6 .tmp/made-up-lfm2-own-float32 .tmp/made-up-lfm2-own-int8 .tmp/made-up-lfm2-four-float32 .tmp/made-up-lfm2-four-int8 --rounds 1 --positions 128 $memory
    done
    node tests/forward-check.ts .tmp/made-up-lfm2-int8 .tmp/made-up-lfm2-int6 .tmp/made-up-lfm2-own-int8 .tmp/made-up-lfm2-four-int8 --without relaxed --rounds 1 --positions 128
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
      node tests/forward-check.ts .tmp/made-up-gemma3-float32 .tmp/made-up-gemma3-float16 .tmp/made-up-gemma3-int8 .tmp/made-up-gemma3-int6 .tmp/made-up-gemma3-own-float32 .tmp/made-up-gemma3-own-int8 --rounds 1 --positions 128 $memory
      node tests/forward-check.ts .tmp/made-up-gemma3-long-float32 .tmp/made-up-gemma3-long-int8 --rounds 1 --positions "$([ -z "$memory" ] && echo 960 || echo 400)" $memory
    done
    node tests/forward-check.ts .tmp/made-up-gemma3-int8 .tmp/made-up-gemma3-int6 .tmp/made-up-gemma3-own-int8 --without relaxed --rounds 1 --positions 128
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
      node tests/forward-check.ts .tmp/made-up-gemma2-float32 .tmp/made-up-gemma2-float16 .tmp/made-up-gemma2-int8 .tmp/made-up-gemma2-int6 .tmp/made-up-gemma2-own-float32 .tmp/made-up-gemma2-own-int8 --rounds 1 --positions 128 $memory
    done
    node tests/forward-check.ts .tmp/made-up-gemma2-int8 .tmp/made-up-gemma2-own-int8 --without relaxed --rounds 1 --positions 128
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
      node tests/forward-check.ts .tmp/made-up-gemma4-float32 .tmp/made-up-gemma4-float16 .tmp/made-up-gemma4-int8 .tmp/made-up-gemma4-int6 .tmp/made-up-gemma4-own-float32 .tmp/made-up-gemma4-own-int8 .tmp/made-up-gemma4-shared-float32 .tmp/made-up-gemma4-shared-int8 --rounds 1 --positions 128 $memory
      node tests/forward-check.ts .tmp/made-up-gemma4-embedded-float32 .tmp/made-up-gemma4-embedded-float16 .tmp/made-up-gemma4-embedded-int8 .tmp/made-up-gemma4-embedded-int6 --rounds 1 --positions 128 $memory
      node tests/forward-check.ts .tmp/made-up-gemma4-long-float32 .tmp/made-up-gemma4-long-int8 --rounds 1 --positions "$([ -z "$memory" ] && echo 960 || echo 400)" $memory
    done
    node tests/forward-check.ts .tmp/made-up-gemma4-int8 .tmp/made-up-gemma4-int6 .tmp/made-up-gemma4-own-int8 .tmp/made-up-gemma4-shared-int8 .tmp/made-up-gemma4-embedded-int8 --without relaxed --rounds 1 --positions 128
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
      node tests/forward-check.ts .tmp/made-up-spark-float32 .tmp/made-up-spark-float16 .tmp/made-up-spark-int8 .tmp/made-up-spark-int6 .tmp/made-up-spark-own-float32 .tmp/made-up-spark-own-int8 --rounds 1 --positions 128 $memory
      node tests/forward-check.ts .tmp/made-up-spark-long-float32 .tmp/made-up-spark-long-int8 --rounds 1 --positions "$([ -z "$memory" ] && echo 960 || echo 400)" $memory
    done
    node tests/forward-check.ts .tmp/made-up-spark-int8 .tmp/made-up-spark-int6 .tmp/made-up-spark-own-int8 --without relaxed --rounds 1 --positions 128
  }
  part "forward.js against NumPy, a made-up Spark-X2.5" made_up_spark
  # T255: a made-up SmolLM3 (every fourth layer's q and k not turned by RoPE; the real one is too large for the build):
  # float32 and float16 to NumPy's numbers, int8 and six bits within the line of a made-up model, the prompt in blocks
  # to the bit; on a shared memory, a plain one and a 64-bit one, and without relaxed SIMD (Safari's path)
  made_up_smollm3() {
    mkdir -p .tmp
    for dtype in float32 float16 int8 int6; do python tests/make/make_smollm3.py .tmp/made-up-smollm3-$dtype $dtype; done
    for memory in "" --plain --wide; do
      node tests/forward-check.ts .tmp/made-up-smollm3-float32 .tmp/made-up-smollm3-float16 .tmp/made-up-smollm3-int8 .tmp/made-up-smollm3-int6 --rounds 1 --positions 128 $memory
    done
    node tests/forward-check.ts .tmp/made-up-smollm3-int8 .tmp/made-up-smollm3-int6 --without relaxed --rounds 1 --positions 128
  }
  part "forward.js against NumPy, a made-up SmolLM3" made_up_smollm3
  # T148: the default choice of the GPU or the CPU for a prompt's blocks, with a made-up GPU's worker
  part "the GPU or the CPU by default" node tests/gpu/gpu-default-check.ts
  part "the software threads" node tests/threads-check.ts
  # T229: the value heads of a linear-attention layer's delta rule shared out among the threads, to the bit, and a thread
  # that stops in the middle of one (the review: its state is written beside the old one, so the phase can be run again)
  part "the software threads, a made-up Qwen3.5" node tests/threads-check.ts .tmp/made-up-qwen35-float32 .tmp/made-up-qwen35-int8 .tmp/made-up-qwen35-state --rounds 1
  # and with every address above 4 GiB (--wide --high), where a Qwen3.5 4B or 9B keeps its states and its tensors of the linear layers
  part "the software threads, a made-up Qwen3.5 above 4 GiB" node tests/threads-check.ts .tmp/made-up-qwen35-int8 .tmp/made-up-qwen35-state --wide --high --rounds 1 --positions 24
  part "the software threads, made-up ternary models" node tests/threads-check.ts .tmp/made-up-ternary-qwen3 .tmp/made-up-ternary-rotated --rounds 1
  # T686: and with the ternary products' sums in int16 (matmul_t2x, x86's form) taken whatever the device: to the bit
  # with any count, and against an engine that does not take them
  part "the software threads, made-up ternary models with the sums in int16" node tests/threads-check.ts .tmp/made-up-ternary-qwen3 .tmp/made-up-ternary-hybrid --rounds 1 --pairs on
  part "the software threads, a made-up Qwen3.5 in a rotated basis" node tests/threads-check.ts .tmp/made-up-rotated-float32 .tmp/made-up-rotated-int8 --rounds 1
  # T260: an LFM2's matrices shared out among the threads, to the bit, a thread that stops in the middle of a phase (the
  # convolution's rows are this thread's alone, outside every phase), and with every address above 4 GiB
  part "the software threads, a made-up LFM2" node tests/threads-check.ts .tmp/made-up-lfm2-float32 .tmp/made-up-lfm2-int8 .tmp/made-up-lfm2-four-int8 --rounds 1
  part "the software threads, a made-up LFM2 above 4 GiB" node tests/threads-check.ts .tmp/made-up-lfm2-int8 .tmp/made-up-lfm2-four-int8 --wide --high --rounds 1 --positions 24
  # T261: and a made-up Gemma 3, whose local layers hand each token's heads the cache from its window's first position on
  part "the software threads, a made-up Gemma 3" node tests/threads-check.ts .tmp/made-up-gemma3-float32 .tmp/made-up-gemma3-int8 .tmp/made-up-gemma3-own-int8 --rounds 1
  # T612: and a made-up Gemma 2, whose heads' jobs are the capped attention's
  part "the software threads, a made-up Gemma 2" node tests/threads-check.ts .tmp/made-up-gemma2-float32 .tmp/made-up-gemma2-int8 .tmp/made-up-gemma2-own-int8 --rounds 1
  # T331.2: and a made-up Gemma 4, whose layers' heads and FFN are of two widths
  part "the software threads, a made-up Gemma 4" node tests/threads-check.ts .tmp/made-up-gemma4-float32 .tmp/made-up-gemma4-int8 .tmp/made-up-gemma4-own-int8 .tmp/made-up-gemma4-shared-int8 .tmp/made-up-gemma4-embedded-int8 --rounds 1
  part "the software threads, a made-up Spark-X2.5" node tests/threads-check.ts .tmp/made-up-spark-float32 .tmp/made-up-spark-int8 .tmp/made-up-spark-own-int8 --rounds 1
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
  # (tests/format_check.py: config.json, the tokenizers and the heads of the weights by Range, no weights; DIFF and STALE
  # fail, KNOWN, LENIENT and UNMEASURED say theirs). Needs the reference tools (tests.yml installs them for the full
  # suite: transformers, protobuf, and numba for PLaMo's tokenizer in .tmp/numba-site)
  part "the formats against the real ones" formats
fi
echo "suite: $suite passed in $SECONDS s"
