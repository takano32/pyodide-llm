

.PHONY: run models models-parallel kernels python codegen catalog wgsl clean
.SECONDARY:
.DELETE_ON_ERROR:

# Parallelism for batch model conversion (`make models-parallel` or `make -j$(MODELS_JOBS) models`, T1155)
MODELS_JOBS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)

TINYLLAMAS = https://huggingface.co/karpathy/tinyllamas/resolve/main
TINY_LM = https://huggingface.co/sbintuitions/tiny-lm/resolve/main
LLM_JP = https://huggingface.co/llm-jp/llm-jp-3-150m/resolve/main

# No binary is committed: every model is downloaded, converted and quantized here, also when the site is deployed.
# The larger models are distributed as int8; the unquantized originals (*.f32, *.f16) can be selected as well.
# T653: but llm-jp-3-150m's and stories42M's, which the page takes from Hugging Face (catalog/models.json): the site
# is smaller by 450 MiB (stories42M.f32 is still fetched here, for its int8)
CHECKPOINTS = llm-jp-3-150m.bin tiny-lm.bin stories15M.bin stories42M.bin stories3_5M-v4k.bin stories260K.bin \
              tiny-lm.f16 stories15M.f32
TOKENIZERS = llm-jp-3-150m.tokenizer.bin tiny-lm.tokenizer.bin tokenizer.bin tok4096.bin tok512.bin

# http://localhost:8080/pyodide-llm/
run:	models kernels node_modules
	npm run dev

# public/models/ is what the page fetches: the checkpoints are cut into parts of 8 MiB, which worker.js downloads
# in parallel
models:	public/models/.done

models-parallel:
	$(MAKE) -j$(MODELS_JOBS) models

# (and the Makefile: a checkpoint taken out of CHECKPOINTS goes from public/models/ too)
# T1155: stage into public/models.tmp and swap atomically so failures never leave partial public/models/ behind
public/models/.done:	$(CHECKPOINTS) $(TOKENIZERS) translations/.done Makefile
	rm -rf public/models.tmp && mkdir -p public/models.tmp
	(set -e; \
		for f in $(CHECKPOINTS); do split -b 8388608 -d -a 3 $$f public/models.tmp/$$f.; done; \
		cp $(TOKENIZERS) tiny-lm.LICENSE.txt public/models.tmp/; \
		for d in translations/*/; do mkdir -p public/models.tmp/$$d; \
			for f in $$d*.bin; do split -b 8388608 -d -a 3 $$f public/models.tmp/$$f.; done; \
			cp $$d*.spm public/models.tmp/$$d; done; \
		cp translations/LICENSE.txt public/models.tmp/translations/; \
		touch public/models.tmp/.done) || { rm -rf public/models.tmp; exit 1; }
	rm -rf public/models && mv public/models.tmp public/models

# T648.5: Mozilla's Firefox Translations models, their vocabularies and shortlists (fetch_translations.py names each
# file with its address, length and sha256, and makes a folder of each model: en-ja-3.0, ja-en-3.0, ja-en-3.1)
translations/.done:	scripts/fetch_translations.py LICENSE
	python3 scripts/fetch_translations.py translations
	touch $@

# The Python that makes a model: the two windows and every part under them (T434: the families' files and the
# engine's parts were not named, and a change to one of them left the old models in place)
MODEL_PYTHON = src/python/llama2_convert.py src/python/llm.py \
	$(wildcard src/python/convert/*.py src/python/convert/families/*.py src/python/engine/*.py)
# (defined before the rules that name it: make expands a rule's prerequisites as it reads the rule; T628.1's review)

# The WASM SIMD kernels that llm.py loads with ctypes, compiled by AssemblyScript (no binary is committed).
# T628.1: and the facts of the Python that the TypeScript reads before any Python runs (python_facts.py), made here
# because everything that runs the TypeScript makes the kernels first (the deploy: `make models kernels`, then the checks)
kernels:	src/runtime/built/simdkernel.so src/runtime/built/facts/.made
	node tests/contracts/kernel-exports-parity-check.ts

src/runtime/built/facts/.made:	scripts/python_facts.py $(MODEL_PYTHON)
	python3 scripts/python_facts.py
	touch $@

# (every source of kernels/ is a prerequisite, read off the folder: a file the rule did not name left the old kernels in
# src/runtime/built/ when it changed, and the checks then tested those, and nothing said so; T644.4. kernel.ts is the
# window over kernel/*.ts, T356; blocks.ts and blocks_relaxed.ts over blocks/*.ts, T363.4)
KERNEL_SOURCES = $(wildcard kernels/*.ts kernels/*/*.ts) kernels/build.py
src/runtime/built/simdkernel.so:	$(KERNEL_SOURCES) node_modules
	python3 kernels/build.py src/runtime/built

# The site's Python (src/python/) as two archives, engine.zip and converter.zip, which the worker fetches whole and
# unpacks in Pyodide (python_archive.py, T367.2; no binary is committed). Built every time it is asked for: it takes a
# tenth of a second, and an archive older than its sources is then nowhere. `npm run build` and `npm run dev` build
# them first (package.json).
python:
	python3 scripts/python_archive.py

# Generated catalog split (catalog/generated/{index,recipes}.json) and WGSL module bundle (src/runtime/shaders/wgsl-bundle.ts).
codegen:	catalog wgsl

catalog:	catalog/generated/index.json catalog/generated/recipes.json

catalog/generated/index.json catalog/generated/recipes.json &:	catalog/models.json scripts/build_catalog_split.py
	python3 scripts/build_catalog_split.py

wgsl:	src/runtime/shaders/wgsl-bundle.ts

src/runtime/shaders/wgsl-bundle.ts:	$(wildcard src/runtime/shaders/wgsl/*.wgsl) scripts/build_wgsl.py
	python3 scripts/build_wgsl.py

# int8, 3.5x smaller than float32 (quantize.py)
%.bin:	%.f32 scripts/quantize.py $(MODEL_PYTHON)
	(python3 scripts/quantize.py $< $@.tmp && mv $@.tmp $@) || { rm -f $@.tmp; exit 1; }

# Hugging Face checkpoints: scripts/convert_hf.py writes <out>.bin and <out>.tokenizer.bin
llm-jp-3-150m/model.safetensors:
	mkdir -p llm-jp-3-150m
	(set -e; for f in config.json tokenizer.json model.safetensors; do \
		wget -q -O llm-jp-3-150m/$$f.tmp $(LLM_JP)/$$f && mv llm-jp-3-150m/$$f.tmp llm-jp-3-150m/$$f; \
	done) || { rm -f llm-jp-3-150m/*.tmp; exit 1; }

# llm-jp-3-150m keeps its whole context of 4096 tokens: the engine lets the KV cache (200 MB at that length) grow
# with the text instead of reserving it.
# scripts/convert_hf.py writes int8 directly (the same bytes as float32 followed by scripts/quantize.py, without the 600 MB between)
CONVERTER = scripts/convert_hf.py $(MODEL_PYTHON)

llm-jp-3-150m.bin llm-jp-3-150m.tokenizer.bin &:	llm-jp-3-150m/model.safetensors $(CONVERTER)
	python3 scripts/convert_hf.py llm-jp-3-150m llm-jp-3-150m int8 4096 || { rm -f llm-jp-3-150m.bin llm-jp-3-150m.tokenizer.bin; exit 1; }

# tiny-lm is published as bfloat16, so float16 is its original precision
tiny-lm/pytorch_model.bin:
	mkdir -p tiny-lm
	(set -e; for f in config.json spiece.model LICENSE pytorch_model.bin; do \
		wget -q -O tiny-lm/$$f.tmp $(TINY_LM)/$$f && mv tiny-lm/$$f.tmp tiny-lm/$$f; \
	done) || { rm -f tiny-lm/*.tmp; exit 1; }

tiny-lm.bin tiny-lm.tokenizer.bin tiny-lm.LICENSE.txt &:	tiny-lm/pytorch_model.bin $(CONVERTER)
	(python3 scripts/convert_hf.py tiny-lm tiny-lm int8 && cp tiny-lm/LICENSE tiny-lm.LICENSE.txt) || { rm -f tiny-lm.bin tiny-lm.tokenizer.bin tiny-lm.LICENSE.txt; exit 1; }

tiny-lm.f16:	tiny-lm/pytorch_model.bin $(CONVERTER)
	(python3 scripts/convert_hf.py tiny-lm tiny-lm-f16 float16 && mv tiny-lm-f16.bin tiny-lm.f16 && rm -f tiny-lm-f16.tokenizer.bin) || { rm -f tiny-lm-f16.bin tiny-lm-f16.tokenizer.bin tiny-lm.f16; exit 1; }

stories15M.f32 stories42M.f32:
	(wget -q -O $@.tmp $(TINYLLAMAS)/$(basename $@).bin && mv $@.tmp $@) || { rm -f $@.tmp; exit 1; }

stories260K.bin tok512.bin:
	(wget -q -O $@.tmp $(TINYLLAMAS)/stories260K/$@ && mv $@.tmp $@) || { rm -f $@.tmp; exit 1; }

stories3_5M-v4k.bin tok4096.bin:
	(wget -q -O $@.tmp https://huggingface.co/ellishg/tinyllamas/resolve/main/$@ && mv $@.tmp $@) || { rm -f $@.tmp; exit 1; }

tokenizer.bin:
	(wget -q -O $@.tmp https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin && mv $@.tmp $@) || { rm -f $@.tmp; exit 1; }

node_modules:	package-lock.json
	npm ci

clean:
	rm -f *.bin *.f32 *.f16 *.tmp tiny-lm.LICENSE.txt
	rm -rf public/models public/models.tmp src/runtime/built dist tiny-lm llm-jp-3-150m translations node_modules
