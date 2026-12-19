# The chat templates of models: one user turn of a model's own template, rendered by jinja2 as transformers'
# apply_chat_template renders it, given back as the format the page fills (T73, T127, T269, T397).
#
# T640.14: jinja2 is what renders, as NumPy is what computes: the build and the tests have it installed, and the
# page's worker loads Pyodide's package before it converts and fails as it fails without NumPy where it does not
# come. Where jinja2 cannot be imported, a conversion that reads a template raises (jinja_environment()): it does not
# go on without the format.
from __future__ import annotations

import functools
import json
import os
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast


class Unsupported(Exception):
    """A date format the page's filled() cannot write (date_format())."""


# T924.1.2: DoS & sandbox escape guards for untrusted chat_template.jinja inputs
MAX_TEMPLATE_CHARS = 131_072
MAX_TEMPLATE_DEPTH = 32
MAX_LOOP_STEPS = 10_000
_FORBIDDEN_ATTRS = frozenset({
    "__class__", "__mro__", "__subclasses__", "__globals__", "__builtins__", "__import__",
    "__code__", "__closure__", "__dict__", "__init__", "__new__", "__reduce__", "__reduce_ex__",
    "func_globals", "func_code", "gi_frame", "gi_code", "cr_frame", "ag_frame", "f_globals", "f_locals", "f_builtins",
})
_BLOCK_TAG_RE = re.compile(r"\{%-?\s*(if|for|macro|call|filter|with|block|generation|endif|endfor|endmacro|endcall|endfilter|endwith|endblock|endgeneration)\b")
_FORBIDDEN_SOURCE_RE = re.compile(r"\b(?:" + "|".join(sorted(_FORBIDDEN_ATTRS)) + r")\b")


def validate_template_source(template: Any) -> None:
    """Reject oversized, overly nested, or introspection-probing Jinja templates before parsing."""
    if not isinstance(template, str):
        raise ValueError("chat template must be a string.")
    if len(template) > MAX_TEMPLATE_CHARS:
        raise ValueError(f"chat template length {len(template)} exceeds limit {MAX_TEMPLATE_CHARS}.")
    forbidden = _FORBIDDEN_SOURCE_RE.search(template)
    if forbidden:
        raise ValueError(f"chat template references forbidden attribute {forbidden.group(0)!r}.")
    depth = 0
    for match in _BLOCK_TAG_RE.finditer(template):
        tag = match.group(1)
        if tag.startswith("end"):
            depth = max(0, depth - 1)
        else:
            depth += 1
            if depth > MAX_TEMPLATE_DEPTH:
                raise ValueError(f"chat template nesting depth exceeds limit {MAX_TEMPLATE_DEPTH}.")


DAY = "\x00day"  # in the scope: the day strftime_now() writes, instead of {date:format} (see one_turn())
# two days that differ in every field strftime_now() may write, the first and the last of a year
CHECK_DAYS = [time.strptime(day, "%Y-%m-%d %H:%M:%S") for day in ("2025-01-01 00:00:00", "2026-12-31 23:59:59")]


def date_format(form: str) -> str:
    """A format of strftime_now() that the page's filled() can write on the day the prompt is sent, or Unsupported."""
    directives = form.replace("%%", "").split("%")[1:]  # what follows each %: the ones filled() knows
    if "}" in form or not all(directive[:1] and directive[0] in "dmYybBaAHMS" for directive in directives):
        raise Unsupported(f"the date format {form!r}")
    return form


@functools.cache
def jinja_environment() -> Any:
    """jinja2's environment as transformers makes it for apply_chat_template (utils/chat_template_utils.py: sandboxed
    and immutable, trim_blocks and lstrip_blocks, the loop controls, {% generation %}, its tojson and
    raise_exception). Raises ImportError where jinja2 is not there to import (T640.14). Asked once: the import is a
    third of a second in Pyodide, and only a conversion with a template pays it (functools.cache: cache_clear() asks
    again)."""
    import jinja2
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message: str) -> Any:
        raise jinja2.exceptions.TemplateError(message)

    def tojson(
        value: Any,
        ensure_ascii: bool = False,
        indent: int | str | None = None,
        separators: tuple[str, str] | None = None,
        sort_keys: bool = False,
    ) -> str:
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    class Generation(Extension):
        """{% generation %} ... {% endgeneration %}, which transformers adds to mark what the assistant wrote: the
        body as it is"""

        def __init__(self, environment: Any) -> None:
            super().__init__(environment)
            self.tags = {"generation"}

        def parse(self, parser: Any) -> Any:
            line = next(parser.stream).lineno
            from jinja2 import nodes as jinja_nodes
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return jinja_nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(line)

        def _body(self, caller: Any) -> Any:
            return caller()

    class _SafeSandboxedEnvironment(ImmutableSandboxedEnvironment):
        def is_safe_attribute(self, obj: Any, attr: str, value: Any) -> bool:
            attr_obj: object = cast(object, attr)
            if attr in _FORBIDDEN_ATTRS or (isinstance(attr_obj, str) and attr_obj.startswith("_")):
                return False
            return super().is_safe_attribute(obj, attr, value)

    def bounded_range(*args: int) -> range:
        r = range(*args)
        if len(r) > MAX_LOOP_STEPS:
            raise jinja2.exceptions.TemplateError(f"range() size {len(r)} exceeds loop step limit {MAX_LOOP_STEPS}.")
        return r

    environment: Any = _SafeSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols, Generation])
    environment.filters["tojson"] = tojson
    environment.globals["raise_exception"] = raise_exception
    environment.globals["range"] = bounded_range
    return environment


def rendered(template: str, scope: Mapping[str, Any]) -> str:
    """The template with the names of scope, by jinja2. scope is one_turn()'s: the tokens the tokenizer does not name
    are left out, as transformers passes only those it has (special_tokens_map), and strftime_now() writes
    {date:format} or the day under DAY."""
    validate_template_source(template)
    environment = jinja_environment()
    day: time.struct_time | None = scope.get(DAY)
    names = {name: value for name, value in scope.items()
             if name != DAY and not (name.endswith("_token") and value == "")}

    def now(form: str) -> str:
        return "{date:" + date_format(form) + "}" if day is None else time.strftime(date_format(form), day)

    return str(environment.from_string(template).render(**names, strftime_now=now))


def config_token(config: Any, name: str) -> str:
    """The text of a token a tokenizer_config.json names (bos_token ...): a string, or {"content": ...}; "" for none."""
    token: Any = cast(dict[str, Any], config).get(name) if isinstance(config, dict) else None
    token = cast(dict[str, Any], token).get("content") if isinstance(token, dict) else token
    return token if isinstance(token, str) else ""


def load_custom_chat_template(
    override: str | os.PathLike[str],
    *,
    from_file: bool = False,
) -> str:
    """T1592: Load and validate a manual custom chat template override from a string or file path."""
    import jinja2

    override_obj: object = cast(object, override)
    if isinstance(override_obj, os.PathLike) or from_file:
        if not isinstance(override_obj, (str, os.PathLike)):
            raise ValueError("Custom chat template file path must be a string or PathLike.")
        file_path = Path(cast(str | os.PathLike[str], override_obj))
        if not file_path.exists():
            raise FileNotFoundError(f"Custom chat template file not found: {file_path}")
        if not file_path.is_file():
            raise ValueError(f"Custom chat template path is not a file: {file_path}")
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Custom chat template file is not valid UTF-8: {file_path}") from exc
    elif isinstance(override_obj, str):
        text = override_obj
    else:
        raise ValueError("Custom chat template must be a string or file path.")

    if not text.strip():
        raise ValueError("Custom chat template must not be empty.")
    validate_template_source(text)
    try:
        jinja_environment().from_string(text)
    except jinja2.exceptions.TemplateSyntaxError as exc:
        raise ValueError(f"Invalid custom chat template syntax: {exc}") from exc
    return text


def resolve_chat_template(
    config: Any,
    chat_template: str | os.PathLike[str] | None = None,
    *,
    custom_template: str | os.PathLike[str] | None = None,
    custom_template_file: str | os.PathLike[str] | None = None,
) -> str | None:
    """T1592: Resolve the active chat template with manual override taking precedence over bundled templates."""
    if custom_template is not None and custom_template_file is not None:
        raise ValueError("Specify either custom_template or custom_template_file, not both.")
    if custom_template_file is not None:
        return load_custom_chat_template(custom_template_file, from_file=True)
    if custom_template is not None:
        return load_custom_chat_template(custom_template, from_file=isinstance(custom_template, os.PathLike))
    if isinstance(chat_template, os.PathLike):
        return load_custom_chat_template(chat_template, from_file=True)
    cfg: dict[str, Any] = cast(dict[str, Any], config) if isinstance(config, dict) else {}
    template: Any = chat_template or cfg.get("chat_template")
    if isinstance(template, list):  # some models publish several; the first is the chat one
        template_list = cast(list[Any], template)
        template = cast(dict[str, Any], template_list[0]).get("template") if template_list and isinstance(template_list[0], dict) else None
    return template if isinstance(template, str) and template.strip() else None


def one_turn_template(
    tokenizer_config: Any,
    chat_template: str | os.PathLike[str] | None = None,
    *,
    custom_template: str | os.PathLike[str] | None = None,
    custom_template_file: str | os.PathLike[str] | None = None,
) -> str | None:
    """The template of one user turn from a tokenizer_config.json, or None when there is none this can read.
    chat_template: the text of chat_template.jinja, where the repository has one (T127: transformers now saves the
    template there rather than in tokenizer_config.json, and reads it first); the tokens it names are still the
    tokenizer_config's."""
    try:
        config: Any = json.loads(tokenizer_config) if isinstance(tokenizer_config, (str, bytes)) else tokenizer_config
    except ValueError:
        config = None
    has_override = custom_template is not None or custom_template_file is not None
    if not isinstance(config, dict):
        if not chat_template and not has_override:
            return None
        config = {}
    turn, bos = model_turn(
        config,
        chat_template,
        custom_template=custom_template,
        custom_template_file=custom_template_file,
    )
    # generate() starts every run with the BOS token already: one written by the template would be a second one
    return turn[len(bos):] if turn and bos and turn.startswith(bos) else turn


def model_turn(
    config: Any,
    chat_template: str | os.PathLike[str] | None = None,
    *,
    custom_template: str | os.PathLike[str] | None = None,
    custom_template_file: str | os.PathLike[str] | None = None,
) -> tuple[str | None, str]:
    """(one user turn of a model's own template, whole: with the BOS where the template writes it; the text of the BOS
    its tokenizer names, "" for none). The turn is None where there is no template this can read. config: a
    tokenizer_config.json, read (a dict; anything else is one that says nothing)."""
    cfg: dict[str, Any] = cast(dict[str, Any], config) if isinstance(config, dict) else {}
    bos = config_token(cfg, "bos_token")
    template = template_of(
        cfg,
        chat_template,
        custom_template=custom_template,
        custom_template_file=custom_template_file,
    )
    return (one_turn(template, named_tokens(cfg)) if template else None), bos


def model_answer_end(
    config: Any,
    chat_template: str | os.PathLike[str] | None = None,
    *,
    custom_template: str | os.PathLike[str] | None = None,
    custom_template_file: str | os.PathLike[str] | None = None,
) -> str | None:
    """T524: what a model's own template writes right after an answer (answer_end()), or None where there is no
    template this can read. config, chat_template: as model_turn() takes them."""
    cfg: dict[str, Any] = cast(dict[str, Any], config) if isinstance(config, dict) else {}
    template = template_of(
        cfg,
        chat_template,
        custom_template=custom_template,
        custom_template_file=custom_template_file,
    )
    return answer_end(template, named_tokens(cfg)) if template else None


def template_of(
    config: Any,
    chat_template: str | os.PathLike[str] | None = None,
    *,
    custom_template: str | os.PathLike[str] | None = None,
    custom_template_file: str | os.PathLike[str] | None = None,
) -> str | None:
    """The text of a model's chat template: manual override, else chat_template.jinja's, else tokenizer_config.json's; None for none."""
    return resolve_chat_template(
        config,
        chat_template,
        custom_template=custom_template,
        custom_template_file=custom_template_file,
    )


def named_tokens(config: Any) -> dict[str, str]:
    """The tokens transformers gives a template by their names (special_tokens_map): a template may write the pad
    token."""
    names = ("bos_token", "eos_token", "unk_token", "pad_token", "sep_token", "cls_token", "mask_token")
    return {name: config_token(config, name) for name in names}


def scope_of(
    specials: Mapping[str, str],
    messages: Sequence[Mapping[str, Any]],
    generation: bool,
    *,
    tools: Any = None,
    enable_thinking: bool | None = None,
    reasoning_effort: Any = None,
    documents: Any = None,
) -> dict[str, Any]:
    """The names a template is rendered with, as transformers' apply_chat_template passes them."""
    scope: dict[str, Any] = {
        "messages": messages,
        "add_generation_prompt": generation,
        "bos_token": specials.get("bos_token", ""),
        "eos_token": specials.get("eos_token", ""),
        **{name: token for name, token in specials.items() if token and name not in ("bos_token", "eos_token")},
        "tools": tools,
        "tools_json": None,
        "documents": documents,
    }
    if enable_thinking is not None:
        scope["enable_thinking"] = bool(enable_thinking)
    if reasoning_effort is not None:
        scope["reasoning_effort"] = reasoning_effort
    return scope


def answer_end(
    template: str,
    specials: Mapping[str, str],
    mark: str = "\x00prompt\x00",
    answer: str = "\x00answer\x00",
) -> str | None:
    """T524: the text a template writes right after an assistant's message that ends a conversation, rendered as
    transformers renders one to train on (no generation prompt): where a turn of the model's ends, the token the
    model writes when its answer is done (a Gemma 4's <turn|>, a ChatML's <|im_end|>, a harmony template's <|return|>,
    which is not the <|end|> after its analysis). "" where the answer ends the text; None where the template raises
    for it, or does not write the answer once as it was given. Raises ImportError where jinja2 is not there."""
    jinja_environment()  # (outside the try: a converter without jinja2 does not go on as if there were no template)
    try:
        text = rendered(template, scope_of(specials, [{"role": "user", "content": mark},
                                                      {"role": "assistant", "content": answer}], False))
    except Exception:  # (an unwritable date, and whatever a template raises of a conversation it does not take)
        return None
    return text.split(answer, 1)[1] if text.count(answer) == 1 else None


def one_turn(template: str, specials: Mapping[str, str], mark: str = "\x00prompt\x00") -> str | None:
    """The template of one user turn, as src/models.ts writes it: the text around a {prompt}.

    specials: the tokenizer's special tokens, for bos_token and eos_token. Returns None when the template raises for
    one turn or writes what filled() cannot fill, and then the caller keeps the format it has. Raises ImportError
    where jinja2 is not there (T640.14).
    """
    jinja_environment()  # (outside the try: a converter without jinja2 does not go on as if there were no template)
    scope = scope_of(specials, [{"role": "user", "content": mark}], True)
    try:
        text = rendered(template, dict(scope))
        # strftime_now() is written {date:format}, which the page fills with the day it sends the prompt. That holds
        # where the template only writes the date; one that reckons with it (yesterday's date from today's day of
        # the month) would come out otherwise, so the two are compared on two days, and it gives up where they differ
        days = CHECK_DAYS if "{date:" in text else []

        def fill(day: time.struct_time) -> str:
            return re.sub(r"\{date:([^}]*)\}", lambda found: time.strftime(found.group(1), day), text)

        if any(fill(day) != rendered(template, {**scope, DAY: day}) for day in days):
            return None
    except Exception:  # (an unwritable date, and whatever a template raises of one turn)
        return None
    if text.count(mark) != 1:
        return None
    # T138: a template that trims what was typed ({{ message['content'] | trim }}) says so as {prompt:trim}, which the
    # page's filled() trims: rendered once more with spaces around the mark, it either keeps them or drops both.
    # (Whether the spaces are there is no test: RakutenAI's writes "USER: " and " ASSISTANT:" around a trimmed one)
    try:
        spaced = rendered(template, {**scope, "messages": [{"role": "user", "content": f" {mark} "}]})
    except Exception:
        return None
    if spaced == text.replace(mark, f" {mark} "):
        return text.replace(mark, "{prompt}")
    if spaced == text:
        return text.replace(mark, "{prompt:trim}")
    return None  # it drops one of the two, or changes more than that: nothing filled() would do


def _fold_system_into_user(messages: Sequence[Mapping[str, Any]], system_text: str) -> list[dict[str, Any]]:
    """Merge system instructions into the first user message for templates without system-role support."""
    folded = [dict(m) for m in messages if m.get("role") != "system"]
    if not system_text:
        return folded
    for msg in folded:
        if msg.get("role") == "user":
            existing = str(msg.get("content", ""))
            msg["content"] = f"{system_text}\n\n{existing}" if existing else system_text
            return folded
    return [{"role": "user", "content": system_text}, *folded]


def render_messages_safe(
    template: str,
    specials: Mapping[str, str],
    messages: Sequence[Mapping[str, Any]],
    system_prompt: str = "",
    add_generation_prompt: bool = True,
    *,
    tools: Any = None,
    enable_thinking: bool | None = None,
    reasoning_effort: Any = None,
    documents: Any = None,
) -> tuple[str, str]:
    """T1371: Render a chat template safely with optional custom system prompt.

    - Empty / whitespace-only system prompts are omitted cleanly without injecting a blank system turn.
    - Templates that raise TemplateError on role=='system' (e.g. Gemma 2/3) or silently drop the system
      prompt fall back to folding the system prompt into the first user message.

    Returns (rendered_text, strategy) where strategy is one of:
      "omitted_empty", "native", "folded_into_user".
    """
    import jinja2

    jinja_environment()
    normalized = [dict(m) for m in messages]
    sys_parts: list[str] = []
    non_system: list[dict[str, Any]] = []
    for msg in normalized:
        if msg.get("role") == "system":
            part = str(msg.get("content", "")).strip()
            if part:
                sys_parts.append(part)
        else:
            non_system.append(msg)

    sp_obj: object = cast(object, system_prompt)
    custom = (sp_obj or "").strip() if isinstance(sp_obj, str) else ""
    if custom:
        sys_parts.insert(0, custom)
    merged_system = "\n\n".join(sys_parts)

    if not merged_system:
        text = rendered(
            template,
            scope_of(
                specials,
                non_system,
                add_generation_prompt,
                tools=tools,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                documents=documents,
            ),
        )
        return text, "omitted_empty"

    with_system: list[dict[str, Any]] = [{"role": "system", "content": merged_system}, *non_system]
    try:
        native = rendered(
            template,
            scope_of(
                specials,
                with_system,
                add_generation_prompt,
                tools=tools,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                documents=documents,
            ),
        )
        if merged_system in native:
            return native, "native"
    except jinja2.exceptions.TemplateError:
        pass

    folded = _fold_system_into_user(non_system, merged_system)
    fallback_text = rendered(
        template,
        scope_of(
            specials,
            folded,
            add_generation_prompt,
            tools=tools,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            documents=documents,
        ),
    )
    return fallback_text, "folded_into_user"


# T1374: Model-family multimodal placeholder tokens for chat templates (image / audio / video)
MULTIMODAL_PLACEHOLDERS: dict[str, dict[str, str]] = {
    "gemma3": {
        "image": "<start_of_image>",
        "audio": "<start_of_audio>",
        "video": "<start_of_video>",
    },
    "gemma4": {
        "image": "<|image|>",
        "audio": "<|audio|>",
        "video": "<|video|>",
    },
    "qwen2.5-vl": {
        "image": "<|vision_start|><|image_pad|><|vision_end|>",
        "audio": "<|audio_bos|><|AUDIO|><|audio_eos|>",
        "video": "<|vision_start|><|video_pad|><|vision_end|>",
    },
    "llama4": {
        "image": "<|image|>",
        "audio": "<|audio|>",
        "video": "<|video|>",
    },
    "vlm": {
        "image": "<image>",
        "audio": "<audio>",
        "video": "<video>",
    },
    "audio": {
        "image": "<image>",
        "audio": "<audio>",
        "video": "<video>",
    },
    "glm4v": {
        "image": "<|begin_of_image|><|image|><|end_of_image|>",
        "audio": "<|audio|>",
        "video": "<|begin_of_video|><|video|><|end_of_video|>",
    },
    "internvl": {
        "image": "<image>",
        "audio": "<audio>",
        "video": "<video>",
    },
}


def normalize_multimodal_messages(
    messages: Sequence[Mapping[str, Any]],
    family: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Expand structured multimodal content lists into model-family placeholder strings for Jinja templates."""
    key = family.lower()
    if key not in MULTIMODAL_PLACEHOLDERS:
        raise ValueError(f"Unsupported multimodal template family: {family!r}")
    table = MULTIMODAL_PLACEHOLDERS[key]
    out: list[dict[str, Any]] = []
    counts = {"image": 0, "audio": 0, "video": 0}
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for item in cast(list[Any], content):
                if not isinstance(item, dict):
                    parts.append(str(item))
                    continue
                item_dict = cast(dict[str, Any], item)
                kind = str(item_dict.get("type", "text"))
                if kind == "text":
                    parts.append(str(item_dict.get("text", "")))
                elif kind in table:
                    parts.append(table[kind])
                    counts[kind] += 1
                else:
                    raise ValueError(f"Unsupported multimodal content type: {kind!r}")
            out.append({**msg, "content": "".join(parts)})
        else:
            out.append(dict(msg))
    return out, counts


def count_multimodal_placeholders(rendered_text: str, family: str) -> dict[str, int]:
    """Count rendered multimodal placeholders per modality for a given model family."""
    key = family.lower()
    if key not in MULTIMODAL_PLACEHOLDERS:
        raise ValueError(f"Unsupported multimodal template family: {family!r}")
    table = MULTIMODAL_PLACEHOLDERS[key]
    return {modality: rendered_text.count(token) for modality, token in table.items()}

__all__ = [
    "CHECK_DAYS",
    "DAY",
    "MAX_LOOP_STEPS",
    "MAX_TEMPLATE_CHARS",
    "MAX_TEMPLATE_DEPTH",
    "MULTIMODAL_PLACEHOLDERS",
    "Unsupported",
    "answer_end",
    "config_token",
    "count_multimodal_placeholders",
    "date_format",
    "jinja_environment",
    "load_custom_chat_template",
    "model_answer_end",
    "model_turn",
    "named_tokens",
    "normalize_multimodal_messages",
    "one_turn",
    "one_turn_template",
    "render_messages_safe",
    "rendered",
    "resolve_chat_template",
    "scope_of",
    "template_of",
    "validate_template_source",
]
