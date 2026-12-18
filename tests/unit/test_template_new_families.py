"""T3120: Chat template verification for new model families.

Covers Cohere, GLM-4, EXAONE, InternLM, Kimi, MiniMax, VLM, and Audio templates,
including multimodal placeholders (<image>, <video>, <audio>), tools,
enable_thinking, reasoning_effort, and documents.
"""
from __future__ import annotations

import pytest
from convert.template import (
    count_multimodal_placeholders,
    model_answer_end,
    normalize_multimodal_messages,
    one_turn_template,
    render_messages_safe,
    rendered,
    scope_of,
)

NEW_FAMILY_TEMPLATES = {
    "cohere": {
        "bos_token": "<BOS_TOKEN>",
        "eos_token": "<|END_OF_TURN_TOKEN|>",
        "chat_template": (
            "{{ bos_token }}"
            "{% if documents %}"
            "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>"
            "{% for doc in documents %}[{{ doc.title }}] {{ doc.text }}\n{% endfor %}"
            "<|END_OF_TURN_TOKEN|>"
            "{% endif %}"
            "{% for message in messages %}"
            "{% if message['role'] == 'system' %}"
            "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>{{ message['content'] }}<|END_OF_TURN_TOKEN|>"
            "{% elif message['role'] == 'user' %}"
            "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>{{ message['content'] }}<|END_OF_TURN_TOKEN|>"
            "{% elif message['role'] == 'assistant' %}"
            "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>{{ message['content'] }}<|END_OF_TURN_TOKEN|>"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>{% endif %}"
        ),
        "expected_one_turn": (
            "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>{prompt}<|END_OF_TURN_TOKEN|>"
            "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"
        ),
        "expected_answer_end": "<|END_OF_TURN_TOKEN|>",
    },
    "glm4": {
        "bos_token": "",
        "eos_token": "<|user|>",
        "chat_template": (
            "[gMASK]<sop>"
            "{%- if tools %}"
            "<|system|>\nYou have access to the following tools:\n"
            "{%- for tool in tools %}\n{{ tool | tojson(ensure_ascii=False) }}{%- endfor %}"
            "{%- endif %}"
            "{%- for message in messages %}"
            "<|{{ message['role'] }}|>\n{{ message['content'] }}"
            "{%- endfor %}"
            "{%- if add_generation_prompt %}"
            "<|assistant|>\n"
            "{%- if enable_thinking is defined and not enable_thinking %}<think>\n</think>\n{%- endif %}"
            "{%- endif %}"
        ),
        "expected_one_turn": "[gMASK]<sop><|user|>\n{prompt}<|assistant|>",
        "expected_answer_end": "",
    },
    "exaone": {
        "bos_token": "[|endofturn|]",
        "eos_token": "[|endofturn|]",
        "chat_template": (
            "{% for message in messages %}"
            "{% if message['role'] == 'system' %}[|system|]{{ message['content'] }}[|endofturn|]\n"
            "{% elif message['role'] == 'user' %}[|user|]{{ message['content'] }}\n"
            "{% elif message['role'] == 'assistant' %}[|assistant|]{{ message['content'] }}[|endofturn|]\n"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}[|assistant|]"
            "{% if enable_thinking is defined and enable_thinking %}<thought>\n{% endif %}"
            "{% endif %}"
        ),
        "expected_one_turn": "[|user|]{prompt}\n[|assistant|]",
        "expected_answer_end": "[|endofturn|]\n",
    },
    "internlm": {
        "bos_token": "<s>",
        "eos_token": "<|im_end|>",
        "chat_template": (
            "{{ bos_token }}"
            "{% for message in messages %}"
            "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        ),
        "expected_one_turn": "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        "expected_answer_end": "<|im_end|>\n",
    },
    "kimi": {
        "bos_token": "",
        "eos_token": "<|im_end|>",
        "chat_template": (
            "{%- if tools %}"
            "<|im_system|>tool_declare<|im_middle|>{{ tools | tojson(ensure_ascii=False) }}<|im_end|>"
            "{%- endif %}"
            "{%- for message in messages %}"
            "{%- if message['role'] == 'system' %}"
            "<|im_system|>system<|im_middle|>{{ message['content'] }}<|im_end|>"
            "{%- elif message['role'] == 'user' %}"
            "<|im_user|>user<|im_middle|>{{ message['content'] }}<|im_end|>"
            "{%- elif message['role'] == 'assistant' %}"
            "<|im_assistant|>assistant<|im_middle|>{{ message['content'] }}<|im_end|>"
            "{%- endif %}"
            "{%- endfor %}"
            "{%- if add_generation_prompt %}<|im_assistant|>assistant<|im_middle|>{%- endif %}"
        ),
        "expected_one_turn": "<|im_user|>user<|im_middle|>{prompt}<|im_end|><|im_assistant|>assistant<|im_middle|>",
        "expected_answer_end": "<|im_end|>",
    },
    "minimax": {
        "bos_token": "",
        "eos_token": "]~b]",
        "chat_template": (
            "{%- if reasoning_effort is defined %}"
            "]~!b[]~b]system\nreasoning_effort: {{ reasoning_effort }}[e~[\n"
            "{%- endif %}"
            "{%- for message in messages %}"
            "]~b]{{ message['role'] }}\n{{ message['content'] }}[e~[\n"
            "{%- endfor %}"
            "{%- if add_generation_prompt %}]~b]assistant\n{%- endif %}"
        ),
        "expected_one_turn": "]~b]user\n{prompt}[e~[]~b]assistant",
        "expected_answer_end": "[e~[",
    },
    "vlm": {
        "bos_token": "",
        "eos_token": "</s>",
        "chat_template": (
            "{% for message in messages %}"
            "<|{{ message['role'] }}|>\n"
            "{% if message['content'] is string %}{{ message['content'] }}"
            "{% else %}{% for item in message['content'] %}"
            "{% if item['type'] == 'image' %}<image>"
            "{% elif item['type'] == 'video' %}<video>"
            "{% elif item['type'] == 'audio' %}<audio>"
            "{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}"
            "{% endfor %}{% endif %}\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
        ),
        "expected_one_turn": "<|user|>\n{prompt}<|assistant|>\n",
        "expected_answer_end": "",
    },
    "audio": {
        "bos_token": "",
        "eos_token": "<|im_end|>",
        "chat_template": (
            "{% for message in messages %}"
            "<|im_start|>{{ message['role'] }}\n"
            "{% if message['content'] is string %}{{ message['content'] }}"
            "{% else %}{% for item in message['content'] %}"
            "{% if item['type'] == 'audio' %}<audio>"
            "{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}"
            "{% endfor %}{% endif %}<|im_end|>\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        ),
        "expected_one_turn": "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        "expected_answer_end": "<|im_end|>\n",
    },
}


@pytest.mark.parametrize("family", sorted(NEW_FAMILY_TEMPLATES))
def test_new_family_one_turn_and_answer_end(family: str):
    spec = NEW_FAMILY_TEMPLATES[family]
    cfg = {
        "bos_token": spec["bos_token"],
        "eos_token": spec["eos_token"],
        "chat_template": spec["chat_template"],
    }
    assert one_turn_template(cfg) == spec["expected_one_turn"]
    assert model_answer_end(cfg) == spec["expected_answer_end"]


@pytest.mark.parametrize("family", ["vlm", "audio", "glm4v", "internvl"])
def test_new_multimodal_placeholder_families(family: str):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "video"},
                {"type": "audio"},
                {"type": "text", "text": "Describe every input."},
            ],
        }
    ]
    normalized, expected_counts = normalize_multimodal_messages(messages, family)
    assert expected_counts == {"image": 1, "audio": 1, "video": 1}

    tpl = NEW_FAMILY_TEMPLATES["vlm"]["chat_template"]
    rendered_text, strategy = render_messages_safe(tpl, {}, normalized)
    assert strategy == "omitted_empty"
    assert "Describe every input." in rendered_text
    assert count_multimodal_placeholders(rendered_text, family) == expected_counts


def test_vlm_and_audio_list_content_direct_render():
    vlm_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "video"},
                {"type": "audio"},
                {"type": "text", "text": "Compare them."},
            ],
        }
    ]
    out = rendered(NEW_FAMILY_TEMPLATES["vlm"]["chat_template"], scope_of({}, vlm_msgs, True))
    assert "<image><video><audio>Compare them." in out
    assert count_multimodal_placeholders(out, "vlm") == {"image": 1, "audio": 1, "video": 1}

    audio_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "audio"},
                {"type": "text", "text": "Transcribe this clip."},
            ],
        }
    ]
    audio_out = rendered(NEW_FAMILY_TEMPLATES["audio"]["chat_template"], scope_of({}, audio_msgs, True))
    assert "<audio>Transcribe this clip." in audio_out


def test_tools_rendering_on_glm4_and_kimi():
    tools = [{"name": "get_weather", "description": "天気取得", "parameters": {"city": "東京"}}]
    msgs = [{"role": "user", "content": "東京の天気は？"}]

    glm_out, glm_strategy = render_messages_safe(
        NEW_FAMILY_TEMPLATES["glm4"]["chat_template"],
        {},
        msgs,
        tools=tools,
    )
    assert glm_strategy == "omitted_empty"
    assert '"name": "get_weather"' in glm_out
    assert '"description": "天気取得"' in glm_out

    kimi_out = rendered(
        NEW_FAMILY_TEMPLATES["kimi"]["chat_template"],
        scope_of({}, msgs, True, tools=tools),
    )
    assert "<|im_system|>tool_declare<|im_middle|>" in kimi_out
    assert '"city": "東京"' in kimi_out


def test_enable_thinking_scope_and_rendering():
    msgs = [{"role": "user", "content": "Solve 12 * 13"}]

    # Undefined by default so Jinja `is defined` stays False
    default_scope = scope_of({}, msgs, True)
    assert "enable_thinking" not in default_scope

    glm_tpl = NEW_FAMILY_TEMPLATES["glm4"]["chat_template"]
    glm_default, _ = render_messages_safe(glm_tpl, {}, msgs)
    glm_off, _ = render_messages_safe(glm_tpl, {}, msgs, enable_thinking=False)
    glm_on, _ = render_messages_safe(glm_tpl, {}, msgs, enable_thinking=True)
    assert "<think>\n</think>" not in glm_default
    assert "<think>\n</think>" in glm_off
    assert "<think>\n</think>" not in glm_on

    exaone_tpl = NEW_FAMILY_TEMPLATES["exaone"]["chat_template"]
    exaone_default, _ = render_messages_safe(exaone_tpl, {}, msgs)
    exaone_on, _ = render_messages_safe(exaone_tpl, {}, msgs, enable_thinking=True)
    assert "<thought>\n" not in exaone_default
    assert "<thought>\n" in exaone_on


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_reasoning_effort_scope_and_rendering(effort: str):
    msgs = [{"role": "user", "content": "Prove it."}]
    minimax_tpl = NEW_FAMILY_TEMPLATES["minimax"]["chat_template"]

    default_scope = scope_of({}, msgs, True)
    assert "reasoning_effort" not in default_scope

    out_default, _ = render_messages_safe(minimax_tpl, {}, msgs)
    assert "reasoning_effort:" not in out_default

    out_effort, _ = render_messages_safe(minimax_tpl, {}, msgs, reasoning_effort=effort)
    assert f"reasoning_effort: {effort}" in out_effort


def test_cohere_documents_and_strftime_now():
    docs = [{"title": "Guide", "text": "Use WebGPU."}]
    msgs = [{"role": "user", "content": "How to accelerate?"}]
    cohere_out, _ = render_messages_safe(
        NEW_FAMILY_TEMPLATES["cohere"]["chat_template"],
        {"bos_token": "<BOS_TOKEN>"},
        msgs,
        documents=docs,
    )
    assert "[Guide] Use WebGPU." in cohere_out

    dated_tpl = (
        "{{ bos_token }}<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>"
        "Today: {{ strftime_now('%d %b %Y') }}<|END_OF_TURN_TOKEN|>"
        "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>{{ messages[0]['content'] }}<|END_OF_TURN_TOKEN|>"
    )
    assert one_turn_template({"bos_token": "<BOS_TOKEN>", "chat_template": dated_tpl}) == (
        "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>Today: {date:%d %b %Y}<|END_OF_TURN_TOKEN|>"
        "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>{prompt}<|END_OF_TURN_TOKEN|>"
    )
