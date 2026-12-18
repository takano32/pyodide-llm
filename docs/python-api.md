# `pyodide_llm` Python API Reference

`pyodide-llm` is packaged as a Pure Python Wheel (`pyodide_llm-*-py3-none-any.whl`) with a single runtime dependency (`numpy>=1.24`) and PEP 561 typing (`py.typed`). It runs identically in CPython 3.11+, standalone Pyodide, and JupyterLite.

## Installation

### Local CPython

```bash
pip install .
# or build a Pure Python Wheel:
pip wheel --no-build-isolation --no-deps . -w dist-wheel/
pip install dist-wheel/pyodide_llm-0.1.0-py3-none-any.whl
```

### Pyodide / JupyterLite

```python
import micropip
await micropip.install("https://<your-host>/pyodide_llm-0.1.0-py3-none-any.whl")
```

## 3-Line Quickstart

```python
import pyodide_llm

model = pyodide_llm.load("model.bin", "tokenizer.bin")
print(model.generate("Once upon a time", max_tokens=64))
```

## Public API Reference

All public symbols are exported in `pyodide_llm.__all__`:

| Symbol | Role |
|---|---|
| `load(checkpoint, tokenizer=None, **options) -> Model` | Load a `Model` from file paths, raw `bytes`/`memoryview`, or an existing `engine.model.Llama` instance. |
| `Model.generate(prompt="", *, max_tokens=128, temperature=0.0, topp=0.9, repetition_penalty=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, seed=None, echo=False, json_schema=None, **extra) -> str` | Run generation and return the full output string. When `json_schema` is passed, applies JSON Schema grammar logit masking. |
| `Model.stream(prompt="", ...) -> Iterator[str]` | Stream generated text chunks token-by-token. |
| `Model.decide(record, *, head_kind="grammar", enforce_schema=True, json_schema=None, temperature=0.0, max_tokens=256, fallback_unconstrained=False, **kwargs) -> dict` | Evaluate a structured decision record using JSON Schema constrained sampling (`"grammar"`), `"joint"`, or `"pointer"` head. |
| `generate(model, prompt="", **kwargs) -> str` | Functional alias for `Model.generate`. |
| `stream(model, prompt="", **kwargs) -> Iterator[str]` | Functional alias for `Model.stream`. |
| `load_translator(model_data, source_vocab=None, target_vocab=None, *, shortlist=None, kernels=None) -> TranslatorSession` | Load a Marian translation session from paths/bytes or wrap an existing `engine.translation.Translator`. |
| `translate(translator, text) -> str` | Translate `text` via a `TranslatorSession` or compatible translator. |
| `decide(model, record, **kwargs) -> dict` | Functional alias for `Model.decide`. |
| `JsonSchemaGrammar`, `VocabIndex`, `allowed_token_mask`, `SchemaError` | Low-level incremental JSON Schema parser and vocabulary logit-mask utilities. |
| `NumpySampler`, `Sampling` | Reference NumPy sampler and immutable sampling configuration. |

## JupyterLite / Pyodide Notebook Example

```python
import micropip
await micropip.install(["numpy", "https://<your-host>/pyodide_llm-0.1.0-py3-none-any.whl"])

from pyodide.http import pyfetch
import pyodide_llm

ckpt = await (await pyfetch("https://<your-host>/models/tiny-lm.bin")).bytes()
tok = await (await pyfetch("https://<your-host>/models/tokenizer.bin")).bytes()

model = pyodide_llm.load(ckpt, tok)
for chunk in model.stream("Hello from JupyterLite:", max_tokens=32, temperature=0.7):
    print(chunk, end="", flush=True)
```

### Structured JSON Schema Output

```python
result = pyodide_llm.decide(
    model,
    {
        "state": {"ticket": "Refund request after 14 days"},
        "questions": [
            {"name": "action", "type": "choice", "options": ["Approve refund", "Request details", "Escalate"]},
            {"name": "escalate", "type": "noul"},
        ],
    },
    head_kind="grammar",
    enforce_schema=True,
)
print(result["parsed"], result["valid"])
```

## Troubleshooting

- **CORS errors when fetching `.whl` or `.bin` files in JupyterLite**: Host the wheel and model files with `Access-Control-Allow-Origin: *` (or on the same origin as JupyterLite).
- **`ModuleNotFoundError: No module named 'numpy'` in Pyodide**: Load `numpy` first (`await pyodide.loadPackage("numpy")` or include `"numpy"` in `micropip.install(...)`).
- **Memory limits in 32-bit Pyodide WASM**: Keep in-memory checkpoints under ~500 MB per notebook kernel when running pure NumPy in Pyodide; for multi-GB models, use the main WebGPU/WASM web runtime at `https://takano32.github.io/pyodide-llm/`.
- **`SchemaError` in `decide()`**: Verify every property defines a valid JSON Schema `type`, non-empty `enum`, or `anyOf`, or pass `fallback_unconstrained=True` to receive an explicit fallback payload instead of raising.

## Embeddings, Reranking, and Seq2Seq APIs (T3144.1)

- `pyodide_llm.embed(texts, *, model=None, dim=256, normalize=True)` — local L2-normalized embeddings (model-backed or offline hash fallback).
- `pyodide_llm.rerank(query, documents, *, model=None, top_k=None, dim=256)` — cross-encoder or cosine reranking.
- `pyodide_llm.seq2seq(model, source, *, max_new_tokens=64, forced_bos_token_id=None)` — local encoder-decoder generation for T5/BART/Marian.
