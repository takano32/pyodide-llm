// tests/contracts/jinja-check.ts (T794.1): verifies pure-TS @huggingface/jinja rendering across major families.
import assert from "node:assert/strict";
import { renderChatTemplate } from "../../src/runtime/jinja.ts";

const chatml =
  "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
const outChatml = renderChatTemplate(chatml, [
  { role: "system", content: "You are concise." },
  { role: "user", content: "Hi" },
]);
assert.equal(outChatml, "<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");

const llama3 =
  "{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}";
const outLlama3 = renderChatTemplate(llama3, [{ role: "user", content: "Hello" }], { bosToken: "<|begin_of_text|>" });
assert.equal(outLlama3, "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");

const qwenThink =
  "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if not enable_thinking %}<think>\n\n</think>\n\n{% endif %}{% endif %}";
const noThink = renderChatTemplate(qwenThink, [{ role: "user", content: "2+2?" }], { enableThinking: false });
const withThink = renderChatTemplate(qwenThink, [{ role: "user", content: "2+2?" }], { enableThinking: true });
assert.ok(noThink.includes("<think>\n\n</think>"));
assert.ok(!withThink.includes("<think>\n\n</think>"));

console.log("jinja-check: ok (pure-TS @huggingface/jinja templates verified across ChatML, Llama 3, and Qwen thinking)");
