# tests/unit/test_chat_template_multimodal.py (T1374)
from __future__ import annotations

import pytest
from convert.template import (
    count_multimodal_placeholders,
    normalize_multimodal_messages,
    render_messages_safe,
)

TEMPLATES = {
    "gemma3": (
        "{{ bos_token }}"
        "{% for m in messages %}"
        "<start_of_turn>{{ 'model' if m['role'] == 'assistant' else m['role'] }}\n"
        "{{ m['content'] | trim }}<end_of_turn>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
    ),
    "gemma4": (
        "<|turn>user\n"
        "{% for m in messages %}{{ m['content'] }}{% endfor %}"
        "<turn|>\n{% if add_generation_prompt %}<|turn>model\n{% endif %}"
    ),
    "qwen2.5-vl": (
        "{% for m in messages %}"
        "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    ),
    "llama4": (
        "{% for m in messages %}"
        "<|header_start|>{{ m['role'] }}<|header_end|>\n\n{{ m['content'] }}<|eot|>"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|header_start|>assistant<|header_end|>\n\n{% endif %}"
    ),
}


@pytest.mark.parametrize("family", ["gemma3", "gemma4", "qwen2.5-vl", "llama4"])
def test_multimodal_image_audio_video_placeholders_consistent(family: str):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "audio"},
                {"type": "video"},
                {"type": "text", "text": "Summarize all attachments."},
            ],
        }
    ]
    normalized, expected_counts = normalize_multimodal_messages(messages, family)
    assert expected_counts == {"image": 2, "audio": 1, "video": 1}

    rendered_text, strategy = render_messages_safe(
        TEMPLATES[family],
        {"bos_token": "<bos>"},
        normalized,
        system_prompt="",
    )
    assert strategy == "omitted_empty"
    assert "Summarize all attachments." in rendered_text
    assert count_multimodal_placeholders(rendered_text, family) == expected_counts


def test_multimodal_unknown_family_and_type_rejected():
    with pytest.raises(ValueError, match="Unsupported multimodal template family"):
        normalize_multimodal_messages([], "unknown-vlm")

    with pytest.raises(ValueError, match="Unsupported multimodal content type"):
        normalize_multimodal_messages(
            [{"role": "user", "content": [{"type": "hologram"}]}],
            "qwen2.5-vl",
        )
