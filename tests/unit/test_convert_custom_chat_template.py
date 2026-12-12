"""T1592: Unit tests for manual custom chat template overrides, validation, precedence, and rendering."""
from __future__ import annotations

from pathlib import Path

import pytest
from convert.template import (
    MAX_TEMPLATE_CHARS,
    MAX_TEMPLATE_DEPTH,
    load_custom_chat_template,
    model_answer_end,
    model_turn,
    one_turn_template,
    render_messages_safe,
    resolve_chat_template,
    template_of,
)

CHATML_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

NO_SYSTEM_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}"
    "[{{ message['role'] }}] {{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}[assistant] {% endif %}"
)

BROKEN_JINJA = "{% for m in messages %}{{ m.content"


def test_custom_override_takes_precedence_over_broken_bundled_templates(tmp_path: Path) -> None:
    broken_cfg = {
        "bos_token": "<|bos|>",
        "eos_token": "<|im_end|>",
        "chat_template": BROKEN_JINJA,
    }
    # Without override, broken bundled template yields None
    assert one_turn_template(broken_cfg, chat_template=BROKEN_JINJA) is None
    assert model_answer_end(broken_cfg, chat_template=BROKEN_JINJA) is None

    # Inline string override wins over both broken tokenizer_config and broken chat_template.jinja
    resolved_inline = resolve_chat_template(
        broken_cfg,
        chat_template=BROKEN_JINJA,
        custom_template=CHATML_TEMPLATE,
    )
    assert resolved_inline == CHATML_TEMPLATE
    assert template_of(broken_cfg, BROKEN_JINJA, custom_template=CHATML_TEMPLATE) == CHATML_TEMPLATE

    # BOS is stripped in one_turn_template so inference does not duplicate BOS
    turn_inline = one_turn_template(broken_cfg, BROKEN_JINJA, custom_template=CHATML_TEMPLATE)
    assert turn_inline == "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    assert model_answer_end(broken_cfg, BROKEN_JINJA, custom_template=CHATML_TEMPLATE) == "<|im_end|>\n"

    # File-based override also wins over broken bundled templates and corrupted JSON tokenizer_config
    tpl_file = tmp_path / "custom_chatml.jinja"
    tpl_file.write_text(CHATML_TEMPLATE, encoding="utf-8")

    turn_file = one_turn_template("{broken json", BROKEN_JINJA, custom_template_file=tpl_file)
    assert turn_file == "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    full_turn, bos = model_turn(broken_cfg, BROKEN_JINJA, custom_template_file=tpl_file)
    assert bos == "<|bos|>"
    assert full_turn == "<|bos|><|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def test_file_based_custom_template_loading_and_unicode(tmp_path: Path) -> None:
    jp_template = (
        "{% for m in messages %}"
        "【{{ m['role'] }}】{{ m['content'] }}<|end|>"
        "{% endfor %}"
        "{% if add_generation_prompt %}【assistant】{% endif %}"
    )
    tpl_file = tmp_path / "jp_custom.jinja"
    tpl_file.write_text(jp_template, encoding="utf-8")

    assert load_custom_chat_template(tpl_file) == jp_template
    assert load_custom_chat_template(str(tpl_file), from_file=True) == jp_template
    assert resolve_chat_template({}, custom_template=tpl_file) == jp_template
    assert template_of({}, chat_template=tpl_file) == jp_template

    turn = one_turn_template({}, custom_template_file=tpl_file)
    assert turn == "【user】{prompt}<|end|>【assistant】"
    assert model_answer_end({}, custom_template_file=tpl_file) == "<|end|>"


def test_custom_template_validation_errors(tmp_path: Path) -> None:
    # Missing file
    with pytest.raises(FileNotFoundError, match="Custom chat template file not found"):
        load_custom_chat_template(tmp_path / "missing.jinja")

    # Directory instead of file
    with pytest.raises(ValueError, match="not a file"):
        load_custom_chat_template(tmp_path)

    # Non-UTF-8 file
    bad_utf8 = tmp_path / "bad_utf8.jinja"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x80")
    with pytest.raises(ValueError, match="not valid UTF-8"):
        load_custom_chat_template(bad_utf8)

    # Empty / whitespace-only string and file
    with pytest.raises(ValueError, match="must not be empty"):
        load_custom_chat_template("   \n\t  ")
    empty_file = tmp_path / "empty.jinja"
    empty_file.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="must not be empty"):
        load_custom_chat_template(empty_file)

    # Broken Jinja syntax
    with pytest.raises(ValueError, match="Invalid custom chat template syntax"):
        load_custom_chat_template(BROKEN_JINJA)

    # Forbidden introspection attribute
    with pytest.raises(ValueError, match="forbidden attribute"):
        load_custom_chat_template("{{ ''.__class__.__mro__ }}")

    # Oversized template
    with pytest.raises(ValueError, match="exceeds limit"):
        load_custom_chat_template("a" * (MAX_TEMPLATE_CHARS + 1))

    # Excessive nesting depth
    deep = "{% if true %}" * (MAX_TEMPLATE_DEPTH + 1) + "x" + "{% endif %}" * (MAX_TEMPLATE_DEPTH + 1)
    with pytest.raises(ValueError, match="nesting depth exceeds limit"):
        load_custom_chat_template(deep)

    # Both custom_template and custom_template_file provided
    valid_file = tmp_path / "ok.jinja"
    valid_file.write_text(CHATML_TEMPLATE, encoding="utf-8")
    with pytest.raises(ValueError, match="not both"):
        resolve_chat_template({}, custom_template=CHATML_TEMPLATE, custom_template_file=valid_file)

    # Invalid non-string type
    with pytest.raises(ValueError, match="must be a string or file path"):
        load_custom_chat_template(12345)  # type: ignore[arg-type]


def test_custom_template_inference_rendering_compatibility(tmp_path: Path) -> None:
    chatml_file = tmp_path / "chatml.jinja"
    chatml_file.write_text(CHATML_TEMPLATE, encoding="utf-8")
    loaded_chatml = resolve_chat_template({"chat_template": BROKEN_JINJA}, custom_template_file=chatml_file)
    assert loaded_chatml is not None

    specials = {"bos_token": "<|bos|>", "eos_token": "<|im_end|>"}
    rendered_native, strategy_native = render_messages_safe(
        loaded_chatml,
        specials,
        [{"role": "user", "content": "Hello"}],
        system_prompt="Be concise.",
    )
    assert strategy_native == "native"
    assert rendered_native == (
        "<|bos|><|im_start|>system\nBe concise.<|im_end|>\n"
        "<|im_start|>user\nHello<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    # Custom template without system role falls back cleanly to folding system into user message
    no_sys_file = tmp_path / "no_sys.jinja"
    no_sys_file.write_text(NO_SYSTEM_TEMPLATE, encoding="utf-8")
    loaded_no_sys = resolve_chat_template({}, custom_template_file=no_sys_file)
    assert loaded_no_sys is not None

    rendered_folded, strategy_folded = render_messages_safe(
        loaded_no_sys,
        {},
        [{"role": "user", "content": "Summarize this."}],
        system_prompt="Reply in Japanese.",
    )
    assert strategy_folded == "folded_into_user"
    assert rendered_folded == "[user] Reply in Japanese.\n\nSummarize this.\n[assistant] "
