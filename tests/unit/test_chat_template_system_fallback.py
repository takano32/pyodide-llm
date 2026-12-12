# tests/unit/test_chat_template_system_fallback.py (T1371)
from __future__ import annotations

import pytest
from convert.template import render_messages_safe

GEMMA_NO_SYSTEM_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "{{ raise_exception('System role not supported') }}"
    "{% endif %}"
    "{% set role = 'model' if message['role'] == 'assistant' else message['role'] %}"
    "<start_of_turn>{{ role }}\n{{ message['content'] | trim }}<end_of_turn>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)

SILENT_DROP_SYSTEM_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] != 'system' %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}\n"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)

CHATML_SYSTEM_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


@pytest.mark.parametrize("empty_prompt", ["", "   ", "\n\t  ", None])
def test_empty_system_prompt_is_omitted_without_template_error(empty_prompt):
    msgs = [{"role": "user", "content": "Hello"}]
    text, strategy = render_messages_safe(
        GEMMA_NO_SYSTEM_TEMPLATE,
        {"bos_token": "<bos>"},
        msgs,
        system_prompt=empty_prompt,
    )
    assert strategy == "omitted_empty"
    assert text == "<bos><start_of_turn>user\nHello<end_of_turn>\n<start_of_turn>model\n"


def test_gemma_no_system_role_falls_back_to_folding_into_first_user_turn():
    msgs = [
        {"role": "user", "content": "Explain WebGPU."},
        {"role": "assistant", "content": "WebGPU is a modern GPU API."},
        {"role": "user", "content": "Give one example."},
    ]
    text, strategy = render_messages_safe(
        GEMMA_NO_SYSTEM_TEMPLATE,
        {"bos_token": "<bos>"},
        msgs,
        system_prompt="Answer concisely in Japanese.",
    )
    assert strategy == "folded_into_user"
    assert "<start_of_turn>user\nAnswer concisely in Japanese.\n\nExplain WebGPU.<end_of_turn>" in text
    assert "<start_of_turn>model\nWebGPU is a modern GPU API.<end_of_turn>" in text
    assert text.endswith("<start_of_turn>model\n")


def test_silent_drop_template_falls_back_to_user_fold():
    msgs = [{"role": "user", "content": "Hi"}]
    text, strategy = render_messages_safe(
        SILENT_DROP_SYSTEM_TEMPLATE,
        {},
        msgs,
        system_prompt="You are a careful reviewer.",
    )
    assert strategy == "folded_into_user"
    assert "You are a careful reviewer.\n\nHi" in text


def test_chatml_native_system_role_preserved():
    msgs = [{"role": "user", "content": "Hello"}]
    text, strategy = render_messages_safe(
        CHATML_SYSTEM_TEMPLATE,
        {},
        msgs,
        system_prompt="Be concise.",
    )
    assert strategy == "native"
    assert text == (
        "<|im_start|>system\nBe concise.<|im_end|>\n"
        "<|im_start|>user\nHello<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_inline_empty_system_message_in_history_is_stripped():
    msgs = [
        {"role": "system", "content": "   "},
        {"role": "user", "content": "Ping"},
    ]
    text, strategy = render_messages_safe(
        GEMMA_NO_SYSTEM_TEMPLATE,
        {"bos_token": "<bos>"},
        msgs,
        system_prompt="",
    )
    assert strategy == "omitted_empty"
    assert text == "<bos><start_of_turn>user\nPing<end_of_turn>\n<start_of_turn>model\n"
