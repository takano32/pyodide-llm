"""tests/unit/test_chat_template_precedence_t1158.py (T1158): Unit tests for precedence and fallback
between GGUF embedded `tokenizer.chat_template`, external `tokenizer_config.json`, and `chat_template.jinja`.
"""

from __future__ import annotations

import json

from convert.conduct_sources import says_a_template
from convert.gguf_tokenizer import gguf_tokenizer
from convert.template import model_answer_end, model_turn, one_turn_template, template_of

CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

LLAMA3_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n{{ message['content'] }}<|eot_id|>"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
)


def test_gguf_embedded_chat_template_works_standalone() -> None:
    meta = {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.tokens": ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"],
        "tokenizer.ggml.token_type": [3, 3, 3, 3, 3],
        "tokenizer.ggml.merges": [],
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 4,
        "tokenizer.chat_template": CHATML_TEMPLATE,
    }
    tok_bin, opts, cfg, controls, _added = gguf_tokenizer(meta, 5)
    assert len(tok_bin) > 0
    assert opts["pretokenizer"] == "qwen"
    assert "<|im_start|>" in controls
    assert cfg["chat_template"] == CHATML_TEMPLATE
    assert template_of(cfg) == CHATML_TEMPLATE

    rendered_turn, _ = model_turn(cfg)
    assert rendered_turn is not None
    assert "<|im_start|>user" in rendered_turn
    assert "<|im_start|>assistant" in rendered_turn
    assert model_answer_end(cfg) == "<|im_end|>\n"


def test_explicit_chat_template_jinja_overrides_config_template() -> None:
    cfg = {"chat_template": CHATML_TEMPLATE, "bos_token": "<s>", "eos_token": "<|eot_id|>"}
    assert template_of(cfg, chat_template=LLAMA3_TEMPLATE) == LLAMA3_TEMPLATE

    turn = one_turn_template(json.dumps(cfg), chat_template=LLAMA3_TEMPLATE)
    assert turn is not None
    assert "<|start_header_id|>user<|end_header_id|>" in turn
    assert "<|im_start|>" not in turn


def test_missing_or_empty_external_template_falls_back_to_gguf_or_config() -> None:
    cfg = {"chat_template": CHATML_TEMPLATE}
    assert template_of(cfg, chat_template=None) == CHATML_TEMPLATE
    assert template_of(cfg, chat_template="") == CHATML_TEMPLATE

    # Invalid JSON tokenizer_config with explicit chat_template.jinja still renders via fallback
    turn = one_turn_template("not-valid-json", chat_template=CHATML_TEMPLATE)
    assert turn is not None
    assert "<|im_start|>user" in turn

    # Neither config nor external template -> None without error
    assert template_of({}) is None
    assert one_turn_template(None, chat_template=None) is None


def test_says_a_template_detects_presence_in_tokenizer_config() -> None:
    assert says_a_template(json.dumps({"chat_template": CHATML_TEMPLATE})) is True
    assert says_a_template(json.dumps({"chat_template": ""})) is False
    assert says_a_template(json.dumps({})) is False
    assert says_a_template(None) is False
