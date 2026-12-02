# tests/suite/page_modules.sh (T746): Node-only unit/contract checks for page, worker, GPU, and shader modules.
page_modules() {
  node tests/bench/bench.ts
  node tests/runtime/page-memory.ts
  node tests/lib/wake.ts
  node tests/contracts/summary-check.ts
  node tests/contracts/models-check.ts
  # T309: the families the page and README say a repository may be of, and README's numbers of the list's entries,
  # held to the converter's table (scripts/python_facts.py's families) and to the list
  node tests/checks/docs-check.ts
  # T367.1: where in a tree what is (tests/tree.ts, tests/tree.py and their one rule), on made-up trees of every layout
  # the tools are to read; and the one reader of how a file takes its neighbours' names (tests/checks/imports.ts), on made-up texts
  node tests/checks/tree-check.ts
  node tests/checks/imports-check.ts
  # T391.6: the server of the site and the end of a tool, which every tool that drives a browser shares (tests/lib/serving.ts,
  # tests/lib/leave.ts): no browser, a made-up folder, a close that never returns (a second or so)
  node tests/contracts/serving-check.ts
  # T357.5: the stand-ins the checks below run the product on (tests/fakes/: the Cache API, fetch, a Worker's face, the
  # clock of a token, Pyodide's proxies and a generator's face), each by itself: what each does as the thing it stands
  # for, which a check that uses it leans on without saying (under a second)
  node tests/contracts/fakes-check.ts
  # T357.6: the Node tools' one place for fetching (tests/lib/fetching.ts: a file held to its length, asked for again where
  # another try may mend it, not where the server refused) on a server of this machine; and through it and Python's
  # (tests/lib/fetching.py) the text of Wikipedia and the files gguf.yml compares (a second or so; nothing leaves the machine)
  node tests/contracts/fetching-check.ts
  # T679: which run of deploy.yml `node tests/checks/ci.ts deploy` waits for (tests/checks/ci-runs.ts: the push's before a dispatch's,
  # the run the job "again" started when main moved on or the call came late), on made-up lists of runs (under a second)
  node tests/checks/ci-check.ts
  # T690's review: the wait of tests/checks/ci.ts as a process, with a `gh` of its own that is 404 for a run just dispatched (about 6 s;
  # nothing leaves the machine)
  node tests/checks/ci-wait-check.ts
  # T368.1: the type check of what a browser runs (tsc --noEmit on three programs: the pages' scripts, the runtime's
  # TypeScript, the Service Worker as the JavaScript it is), that a type's import is said as one, and the count of the
  # anys that are written (T473: no more than there are now); T368.8: and that a name a file of the runtime uses without
  # declaring or importing it is an ambient name the runtime means (the one thing of a wrong name that tsc lets pass).
  # Then the tool that says whether two builds are the same code (tests/checks/dist-same.ts, the proof of a step that only
  # adds types) and what blanks a .ts file's types for the tools, on made-up builds and texts; and (T481) the tool that
  # says whether the sources of two commits are the same code by their syntax trees (tests/checks/same-syntax.ts: what a
  # bundler prints away, a shorthand opened, a number written otherwise), on made-up texts
  node tests/types.ts
  node tests/checks/dist-same-check.ts
  node tests/checks/same-syntax-check.ts
  # T368.2: the shapes that cross a line as plain objects are types (src/runtime/contracts/): what reads them for the
  # checks that hold each to its two ends (plan-keys-check, worker-modules-check and worker-sink-check, below), on
  # made-up types; that those files hold types alone and are read with `import type`; and the conduct's requests held
  # to the tuples conduct.py yields and to the answerers
  node tests/contracts/contracts-check.ts
  # T367.3.1: what is asked of a build (tests/checks/dist-check.ts, run on the build itself after `npm run build`) and how a
  # tool reads a module of a build (tests/lib/bundle.ts), on made-up builds
  node tests/checks/dist-rules-check.ts
  # T367.2: the site's Python as two archives (scripts/python_archive.py): what goes in and that the same sources give the same
  # bytes, that they hold what the tools walk and place, and the worker's way with them (a stand-in of Pyodide, and Pyodide)
  node tests/contracts/python-archive-check.ts
  # T367.4: what says "the site was updated while this page was open", with stand-ins of a fetch (404, the 500s, a line
  # that dropped, no answer), and, in the sources, what becomes of each file that is asked for later (under a second)
  # T380.1: how a failure is carried and told apart (src/runtime/failure.ts): a Failure and its kinds, what is read of
  # whatever else is thrown (Python's exceptions as Pyodide hands them over, a memory that ran out in its three shapes,
  # a thing that is no error), and that the sources put no mark on an Error in another way (under a second)
  node tests/contracts/failure-check.ts
  # T380.1: the table of why a model is not on the GPU (src/runtime/forward/reasons.ts): every sentence whole, one
  # cause one sentence, written nowhere else, and read by forward.ts's parts, the GPU's worker and the pages alone
  node tests/contracts/reasons-check.ts
  # T477: forward/paths.ts, what /benchmark/ times of the model page's own path, alone: a stand-in of the engine and
  # a made-up clock (the sides in turn, the warm-up left out, a GPU's side not taken whole, the threads' search) (under a second)
  node tests/contracts/paths-check.ts
  # T380.2: every place that catches a failure and tells nobody (tests/checks/silent.ts reads them off the syntax trees),
  # held to a table of why it may; one that is written without a row fails, and is told the ways out (under a second)
  node tests/checks/silent-check.ts
  node tests/contracts/updated-check.ts
  # T439: what the worker tells the page where it goes on, slower, without a file of its build that is gone (stand-ins)
  node tests/worker/worker-outdated-check.ts
  node tests/runtime/ladder-check.ts
  node tests/runtime/kept-check.ts
  node tests/contracts/coi-js-check.ts
  node tests/gpu/gpu-choice-check.ts
  # T366: the device's key holds the WGSL a device is given and no function's source: one character more in any piece of
  # the engine's shaders moves it, and a formatter's, a minifier's or a bundler's way with the file does not (about 15 s)
  node tests/contracts/device-key-check.ts
  # T351: what tsc does not hold of the names shaders.ts (the window) and its modules (src/runtime/shaders/) hand one
  # another: each module comes after those it takes from, and the window exports every name the modules export where
  # they are declared (the tools read the window as JavaScript: a name dropped is undefined there without a word)
  node tests/contracts/shaders-modules-check.ts
  # T379.1: the catalogue of the engine's shaders (shaders/engine.ts) by itself: its rows in the recorded order (the
  # order is the device's key), every combination of each maker's choices, no text twice, ENGINE the rows by name, and
  # the key the fold of the rows (under a second)
  node tests/contracts/shaders-catalogue-check.ts
  # T225's review: /benchmark/'s layer check against devices that round the cache's float16 as WGSL lets them (about 10 s)
  node tests/runtime/layer-check.ts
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
  # T374.4: what the Node tools that convert a model answer the same conduct with (tests/lib/conducting.ts), alone: a
  # stand-in generator, a folder under .tmp/, no Pyodide (under a second)
  node tests/contracts/conducting-check.ts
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
  node tests/contracts/forward-modules-check.ts
  # T357: the plan Python hands forward.js and the plan forward.js hands the GPU's worker, each held to both of its ends:
  # a key written and read nowhere, or read and never written (undefined without a word), for one made-up model of every
  # layout and dtype (under a second); T375.2: and the one plan written by hand, /benchmark/'s made-up
  # model's (src/runtime/benchmark/madeup.ts), held to the plan Python makes for the same header
  node tests/contracts/plan-keys-check.ts
  # T622: a token's frame as createForward() lays it out from the plan, held array by array to the one footprint()
  # counts from the header and the form (forward/memory.ts's frameOf()), every architecture and kind of layer (a second)
  node tests/runtime/frame-check.ts
  # T355: the names the model page's script (index.html / src/page/main.ts and src/page/) and /benchmark/'s (benchmark/index.html / src/benchmark/main.ts) use: declared,
  # imported, or a page's globals (the page scripts are checked here too, as the build does not say a name that
  # is nowhere, and tsc takes a page's own names for the modules'); T378.5: what the parts hold has owners (model.ts,
  # answer.ts, running.ts): no imported name hidden by a local, no top-level name twice, and the owners read nothing
  # of a page
  node tests/contracts/page-modules-check.ts
  # T378.5: the owners of the pages' state each by itself, imported by Node as the modules they are (model.ts, answer.ts,
  # running.ts: what each event changes and nothing else), and the model a visit opens with (opening.ts, a process a visit)
  node tests/contracts/page-parts-check.ts
  # T556: what an answer's Markdown makes with the latest marked (from jsDelivr, as the page takes it), before DOMPurify:
  # what is drawn, and what is said as text (the model's HTML, links, images). The browser's part: markdown-in-browser.ts
  node tests/contracts/markdown-check.ts
  # T505.3: which file of a repository nobody listed is its model (src/page/repository.ts: safetensors, else the best
  # GGUF by the order of the quantizations, else the owner's sentence), on made-up lists and on real ones' names
  node tests/contracts/repository-check.ts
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
  node tests/runtime/memory-check.ts
  node tests/runtime/thread-search-check.ts
  # T378.1: the software threads' part (forward/threads.js) by itself, with stand-ins for its neighbours: what the engine
  # tells it (a count to use, a search, a generation, a token, a stop) changes what it says, in any order (under a second)
  node tests/runtime/threads-part-check.ts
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
  node tests/contracts/plan-facts-check.ts
  # T375.3: the parts the engine chooses as it is made, each by itself with stand-ins: the three kinds of layers, the two
  # FFNs and the cache of the keys and values (what goes out of a step, in what order and where; what position 0 clears)
  node tests/runtime/layer-parts-check.ts
  # T641.2: the readers of a model's tensors (forward/tensors.ts) by themselves, on a checkpoint the test writes by hand:
  # every kind of the file widened, the matrices as the kernels take them, the embedding's rows, the outlier columns
  node tests/runtime/tensors-check.ts
  # T375.4: the two tables of jobs.ts (the kinds of jobs; how a matrix's weights are packed) by themselves, with kernels
  # that write down their calls: every kind's call, tile and blocks, the warm-up, and each packing against Python's
  # registry of the dtypes (under a second)
  node tests/kernels/kernel-registry-check.ts
  # T375.5: what sizes a model before it is loaded, by the same tables as the engine: the architectures' lines, a
  # model's sizes of its header and form, footprint() with a table of kinds written in the test, and the GPU's side of
  # it (stand-ins alone; under a second)
  node tests/contracts/sizes-check.ts
  # T102, T103, T317: JSPI / WebNN / MLX 4-bit shader unit checks
  node tests/contracts/jspi-check.ts
  node tests/contracts/webnn-check.ts
  node tests/runtime/mlx4-shader-check.ts
}
