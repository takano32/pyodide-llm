# CLI (`python -m pyodide_llm`)

`pyodide-llm` provides a unified pure-Python CLI backed by the same `src/python/` engine and converter used in the browser. It automatically detects a locally built `simdkernel.so` (or `PYODIDE_LLM_KERNEL`) and falls back to pure NumPy when no compatible native kernel is present.

## Subcommands

| Subcommand | Purpose | Example |
|---|---|---|
| `chat` | Single-turn, stdin-piped, or interactive streaming generation | `python -m pyodide_llm chat -m model.bin -t tokenizer.bin -p "Hello"` |
| `translate` | Single text or line-by-line stdin batch translation (Marian) | `cat input.txt \| python -m pyodide_llm translate -m model.bin --src-vocab spm.model --batch` |
| `convert` | Convert a Hugging Face `safetensors` directory or inspect a `.gguf` file | `python -m pyodide_llm convert -i ./hf-model -o ./out/model --dtype int8` |
| `eval` | Structured JSON / decision evaluation (JSON or JSONL via file or stdin) | `cat cases.jsonl \| python -m pyodide_llm eval -m model.bin -t tokenizer.bin -i - --json` |

## Common Options

- `--json`: Emit machine-readable JSON on stdout (`{"ok": true, "command": "...", ...}` on success, `{"ok": false, "error": "...", "code": N}` on error).
- `--kernel PATH`: Explicit path to `simdkernel.so`.
- `--no-kernel`: Force pure-NumPy backend.

## Pipe & Automation Examples

```bash
# Single prompt from stdin with JSON output
echo "Summarize WebGPU in one sentence." \
  | python -m pyodide_llm chat -m models/tiny.bin -t models/tiny.tokenizer.bin --max-tokens 64 --json

# Batch line-by-line translation from stdin
printf "Hello world\nGood morning\n" \
  | python -m pyodide_llm translate -m models/en-ja.bin --src-vocab models/spm.model --batch --json

# Structured decision JSONL evaluation from stdin
cat decisions.jsonl \
  | python -m pyodide_llm eval -m models/tiny.bin -t models/tiny.tokenizer.bin -i - --head grammar --json
```

## Exit Codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | Runtime error |
| `2` | Invalid arguments or input validation error |
| `3` | Model, tokenizer, schema, or input file not found |

## Additional Subcommands (T3144.1)

- `pyodide-llm embed --text "..." [--json] [--dim 256]`
- `pyodide-llm rerank --query "..." --doc "..." [--top-k N] [--json]`
- `pyodide-llm seq2seq --model m.bin --src-vocab v.spm --text "..." [--json]`
