# OpenAI-Compatible API Facade (`chat.completions`)

`pyodide-llm` provides a thin OpenAI-compatible `chat.completions` facade in both the browser TypeScript client (`src/page/openai-client.ts`) and Python (`src/python/engine/openai_compat.py`) so existing scripts and apps can drop in local WebGPU/WASM inference without coupling to internal Worker messages.

## Browser Usage (`createLocalClient`)

```ts
import { createLocalClient } from "./src/page/openai-client";

const client = createLocalClient({
  worker: modelWorker,
  model: "qwen2.5-0.5b",
});

// Non-streaming
const completion = await client.chat.completions.create({
  messages: [
    { role: "system", content: "Answer concisely." },
    { role: "user", content: "What is WebGPU?" },
  ],
  temperature: 0.2,
  max_tokens: 128,
});
console.log(completion.choices[0]?.message.content, completion.usage);

// Streaming with AbortSignal
const controller = new AbortController();
for await (const chunk of client.chat.completions.create({
  messages: [{ role: "user", content: "Write a haiku about WASM." }],
  stream: true,
  signal: controller.signal,
})) {
  const text = chunk.choices[0]?.delta.content;
  if (text) process.stdout.write(text);
}
```

## Python Usage (`engine.openai_compat`)

```python
from engine.openai_compat import (
    format_chat_completion,
    iter_chat_chunks,
    messages_to_prompt,
    normalize_chat_request,
)

req = normalize_chat_request({
    "model": "local",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 64,
    "stream": True,
})
prompt = messages_to_prompt(req.messages)
kwargs = req.to_generate_kwargs()

# Non-streaming response
response = format_chat_completion("Hi!", model=req.model, prompt_tokens=4, completion_tokens=2)

# Streaming delta chunks
chunks = list(iter_chat_chunks(["Hi", "!"], model=req.model))
```

## Error Codes

Errors are normalized to OpenAI-style `{ error: { message, type, param, code } }`:

| `code` | HTTP-like `status` | Meaning |
|---|---|---|
| `invalid_request_error` | `400` | Missing/invalid `messages`, out-of-range parameters |
| `context_length_exceeded` | `400` | Prompt + generation exceeds model `seq_len` |
| `model_not_ready` | `400` | Inference requested before a model finished loading |
| `request_aborted` | `499` | Cancelled via `AbortSignal` (posts `{ type: "stop" }` to Worker) |
| `internal_error` | `500` | Unexpected Worker or runtime failure |
