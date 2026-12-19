# How a model's text begins, where its answer stops and which tokens its format writes as one (T640.1): rules of
# config.json, the vocabulary (convert/vocabulary.py's Vocabulary) and the chat template alone, with no weights. And
# the options the engine gets, from those and the stream's form.
from __future__ import annotations

import math
import struct
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple, TypeGuard, cast

from engine.layers import RMS_EPS
from engine.layout import FORM

from convert.config import rotary_dim
from convert.families import family_of
from convert.template import config_token, model_answer_end, model_turn
from convert.tokenizer import piece_ids


class Beginning(NamedTuple):
    """bos: the token every text begins with. stop_tokens: where an answer stops. template: the format of one turn as
    the engine takes it (None for none). specials: the tokens the engine reads as one wherever they are written, the
    longest first (empty for none)."""
    bos: int
    stop_tokens: list[int]
    template: str | None
    specials: list[str]


def _is_non_negative_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _encode_utf8(text: str) -> bytes | None:
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        return None


def _extract_str_tokens(tokens: object, name: str) -> list[str]:
    if tokens is None:
        return []
    if isinstance(tokens, (str, bytes, bytearray)) or not isinstance(tokens, Iterable):
        raise TypeError(f"{name} must be an iterable of strings or None, got {type(tokens).__name__}")
    return [token for token in cast(Iterable[object], tokens) if isinstance(token, str)]


def _safe_piece_ids(tokenizer: object, vocab_size: int) -> dict[bytes, int]:
    tok_buf: Any = tokenizer
    if not isinstance(tokenizer, (bytes, bytearray, memoryview)):
        raise TypeError(f"vocabulary.tokenizer must be bytes-like, got {type(tokenizer).__name__}")
    buf = memoryview(tok_buf)
    total_len = len(buf)
    if total_len < 4:
        raise ValueError(f"Truncated tokenizer.bin: expected at least 4-byte header, got {total_len} bytes")
    offset = 4
    for token_idx in range(vocab_size):
        if offset + 8 > total_len:
            raise ValueError(
                f"Truncated tokenizer.bin at token {token_idx}/{vocab_size}: "
                f"need 8 header bytes at offset {offset}, only {total_len - offset} remaining"
            )
        (length,) = struct.unpack_from("<i", buf, offset + 4)
        if length < 0:
            raise ValueError(f"Corrupted tokenizer.bin at token {token_idx}: negative piece length {length}")
        if offset + 8 + length > total_len:
            raise ValueError(
                f"Truncated tokenizer.bin at token {token_idx}/{vocab_size}: "
                f"piece length {length} exceeds remaining {total_len - (offset + 8)} bytes"
            )
        offset += 8 + length
    return piece_ids(tok_buf, vocab_size)


def turn_head(
    turn: str | None,
    named: str | None,
    tokens: Iterable[object] | None,
    options: Mapping[str, Any] | None,
    ids: Mapping[bytes, int] | None,
) -> tuple[str | None, int | None, str | None]:
    """T264: (the format of one turn as the engine takes it, the id of the token every text then begins with, or
    None where that stays the BOS, and that token's text) of a model's own turn (model_turn()'s), so that the page
    sends the ids of transformers' apply_chat_template for it, which puts nothing in front of what the template
    writes. generate() begins every text with the engine's BOS, so where the turn begins with the BOS the
    tokenizer names, the format is what follows it (as before T264). Where it begins with another of the tokens
    the engine reads as one (tokens: the special ones and the added ones; a Qwen's or a Hermes 3's <|im_start|>),
    that token is the engine's BOS for this model and the format is what follows it: none of the tokenizer's own
    stands in front (a Qwen3 of 8 billion parameters was 178% worse with its <|endoftext|> there, a Hermes 3 13
    to 15%). Where it begins with text, the BOS stays in front as it was: the engine begins with a token, and the
    first one of a text is no fixed one.
    And it stays as it was where taking the token off would change how the rest is read: a sentencepiece
    tokenizer puts its dummy prefix before the first text and not before the text after a special token, so text
    that followed the token would be read as the first. Unless that is no other reading: every stretch is
    prefixed ("every"), or every one that does not begin with a space ("wanting") and what follows the token is
    the template's own text, which does not; or no stretch is ("never": T400's sarashina2.2 and CAT-Translate).
    options: the tokenizer's, as the engine gets them. ids: piece_ids() of
    the tokenizer.bin."""
    if turn is None or turn == "":
        return turn, None, None
    if not isinstance(cast(object, turn), str):
        raise TypeError(f"turn must be a str or None, got {type(turn).__name__}")
    if named is not None and not isinstance(cast(object, named), str):
        raise TypeError(f"named must be a str or None, got {type(named).__name__}")
    if options is not None and not isinstance(cast(object, options), Mapping):
        raise TypeError(f"options must be a mapping or None, got {type(options).__name__}")
    if ids is not None and not isinstance(cast(object, ids), Mapping):
        raise TypeError(f"ids must be a mapping or None, got {type(ids).__name__}")

    if named and turn.startswith(named):
        return turn[len(named):], None, None

    token_list = _extract_str_tokens(tokens, "tokens")
    opts: Mapping[str, Any] = options if options is not None else {}
    id_map: Mapping[bytes, int] = ids if ids is not None else {}

    heads: list[str] = []
    for token in token_list:
        if not token or not turn.startswith(token):
            continue
        encoded = _encode_utf8(token)
        if encoded is None or encoded not in id_map:
            continue
        if _is_non_negative_int(id_map[encoded]):
            heads.append(token)
    if not heads:
        return turn, None, None

    head = max(heads, key=len)
    rest = turn[len(head):]
    prefixed = opts.get("prefixed")
    read_the_same = opts.get("tokenizer_kind") == "bytebpe" or prefixed in ("every", "never") \
        or (prefixed == "wanting" and rest[:1] not in ("", " ") and not rest.startswith("{prompt")) \
        or any(rest.startswith(token) for token in token_list if token)
    head_bytes = _encode_utf8(head)
    if head_bytes is None:
        return turn, None, None
    return (rest, id_map[head_bytes], head) if read_the_same else (turn, None, None)


def beginning_and_stops(
    config: Mapping[str, Any],
    vocabulary: Any,
    chat_template: str | None = None,
    headless: str | None = None,
) -> Beginning:
    """The Beginning of a model: config.json (as the conversion reads it), its Vocabulary and the text of its
    chat_template.jinja where there is one (T127). headless (T505.2): what to refuse a model with whose template
    begins with no token of its own (a GGUF that names no BOS: nothing else says what its texts begin with)."""
    if not isinstance(cast(object, config), Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    if vocabulary is None:
        raise TypeError("vocabulary must not be None")
    if chat_template is not None and not isinstance(cast(object, chat_template), str):
        raise TypeError(f"chat_template must be a str or None, got {type(chat_template).__name__}")
    if headless is not None and not isinstance(cast(object, headless), str):
        raise TypeError(f"headless must be a str or None, got {type(headless).__name__}")

    vocab_size = config.get("vocab_size")
    if not _is_non_negative_int(vocab_size) or vocab_size <= 0:
        raise ValueError(f"config['vocab_size'] must be a positive integer, got {vocab_size!r}")

    for attr in ("tokenizer", "options", "described", "specials", "added", "bos", "dropped"):
        if not hasattr(vocabulary, attr):
            raise TypeError(f"vocabulary is missing required attribute {attr!r}")

    raw_described = vocabulary.described
    if raw_described is not None and not isinstance(raw_described, Mapping):
        raise TypeError(f"vocabulary.described must be a mapping or None, got {type(raw_described).__name__}")
    said_config: dict[str, Any] = dict(cast(Mapping[str, Any], raw_described)) if raw_described is not None else {}

    raw_options = vocabulary.options
    if raw_options is not None and not isinstance(raw_options, Mapping):
        raise TypeError(f"vocabulary.options must be a mapping or None, got {type(raw_options).__name__}")
    vocab_options: Mapping[str, Any] = cast(Mapping[str, Any], raw_options) if raw_options is not None else {}

    raw_dropped = vocabulary.dropped
    if raw_dropped is not None and not isinstance(raw_dropped, Mapping):
        raise TypeError(f"vocabulary.dropped must be a mapping or None, got {type(raw_dropped).__name__}")
    dropped: Mapping[Any, Any] = cast(Mapping[Any, Any], raw_dropped) if raw_dropped is not None else {}

    specials = _extract_str_tokens(vocabulary.specials, "vocabulary.specials")
    added = _extract_str_tokens(vocabulary.added, "vocabulary.added")
    vocab_bos = vocabulary.bos

    own = config.get("bos_token_id", 1)
    # (the BOS the tokenizer names and config.json's, where each says one: the 1 of a config.json that has no such
    # key is a guess, T264)
    bos_valid = _is_non_negative_int(vocab_bos)
    own_valid = _is_non_negative_int(own)
    said: list[int] = [
        *([vocab_bos] if bos_valid else []),
        *([own] if "bos_token_id" in config and own_valid and own != vocab_bos else []),
    ]
    bos: int = vocab_bos if bos_valid else (own if own_valid else 1)

    eos = config.get("eos_token_id", 2)
    if isinstance(eos, (list, tuple)):
        eos_ids = [token for token in cast(Iterable[object], eos) if _is_non_negative_int(token)]
    elif _is_non_negative_int(eos):
        eos_ids = [eos]
    else:
        eos_ids = []

    # the format of one turn, from the model's own chat_template (T73). src/models.ts wins when it has one
    ids = _safe_piece_ids(vocabulary.tokenizer, vocab_size)
    rendered_turn, turn_format = model_turn(said_config, chat_template)
    template, head, mark = turn_head(rendered_turn, turn_format, [*specials, *added], vocab_options, ids)
    if headless and head is None:
        raise ValueError(headless)
    # the answer stops at the BOS, and at config.json's where that is another (T143). Not at the token the template
    # begins with (T264's head), though it is the engine's BOS then: it says where a message begins, not where the
    # answer ends. A harmony model (llm-jp-4) writes <|end|><|start|>assistant<|channel|>final<|message|> after its
    # analysis, and stopped there before its answer (the review of T369); what ends an answer is what the model's own
    # files name, the EOSes.
    # A BOS that nothing names and the template does not begin with is no token of this model's to stop at: token 1
    # of a byte-level vocabulary is '"' (NeoHorse-1's config.json has no bos_token_id, and its answers ended at
    # their first quotation mark through ?hf=)
    # (T400: also where the template does not begin with a token of its own: a guessed 1 that nothing names was a
    # stop token there, which a model with no template read stopped at too)
    stop: list[int] = [token for token in [*said, *eos_ids] if _is_non_negative_int(token)]
    # And at the EOS the tokenizer names, where that is a token of its own and another than config.json's (T369): a
    # Qwen3.5's config.json says <|endoftext|> and its tokenizer <|im_end|>, which is what ends a turn of its chat
    # template; transformers' generate() stops at either. Without it an answer went on past <|im_end|> to the mark
    # of the next turn
    ending_text = config_token(said_config, "eos_token")
    ending_bytes = _encode_utf8(ending_text) if isinstance(cast(object, ending_text), str) and ending_text else None
    ending = ids.get(ending_bytes) if ending_bytes is not None else None  # (no name is no piece: the padding's are empty)
    if _is_non_negative_int(ending) and ending not in stop:
        stop.append(ending)
    # T524: and at the token the model's own template writes right after an answer, where that is one of the
    # tokens the engine reads as one: what ends a turn of the model's (a Gemma 4's <turn|>, which neither its
    # config.json nor its tokenizer names: ?hf= wrote two to five of them after each answer). Not where it is the
    # token every text begins with (T264's head: it says where a message begins)
    end = model_answer_end(said_config, chat_template)
    marks: list[str] = []
    if isinstance(end, str) and end:
        for token in [*specials, *added]:
            if not token or not end.startswith(token):
                continue
            encoded = _encode_utf8(token)
            if encoded is not None and encoded in ids:
                marks.append(token)
    closing_bytes = _encode_utf8(max(marks, key=len)) if marks else None
    closing = ids.get(closing_bytes) if closing_bytes is not None else None
    if _is_non_negative_int(closing) and closing != head and closing not in stop:
        stop.append(closing)
    # T509: an added token past the model's last row is left out (with_a_row()), which is right only where nothing
    # of the model's uses it: a BOS or a stop token of no row, or one the format writes (spelled out letter by letter
    # then, the token being no special of the engine's), is a model that would convert and then write nonsense
    tokens = {"bos_token": config_token(said_config, "bos_token"), "eos_token": config_token(said_config, "eos_token")}
    for token_id, text in dropped.items():
        text_str = text if isinstance(text, str) else ""
        uses = [
            ("every text begins with it", ("bos_token_id" in config and own_valid and token_id == own) or (bool(text_str) and text_str == tokens["bos_token"])),
            ("the answers stop at it", token_id in eos_ids or (bool(text_str) and text_str == tokens["eos_token"])),
            ("the chat format writes it", bool(text_str) and (text_str in (template or "") or text_str in (end or ""))),
        ]
        use = next((label for label, matched in uses if matched), None)
        if use:
            raise ValueError(f"This tokenizer.json has {text} past the model's vocabulary of "
                             f"{vocab_size}, and {use}.")
    bos = bos if head is None else head
    # the special tokens the template writes stand for their token; spelled out they would be a dozen tokens each.
    # The added tokens that are not special, wherever they are written (T143). The longest first, so that one that
    # begins another never cuts it short
    # (and the one the format began with, T264: it is the BOS now, and still one token where a visitor types it)
    written_set = {special for special in specials if special and template and (special in template or special == mark)}
    written = sorted(written_set | {token for token in added if token}, key=lambda token: (-len(token), token))
    return Beginning(bos if _is_non_negative_int(bos) else 1, stop, template, written)


def options_of(
    form: Mapping[str, Any],
    dtype: str,
    config: Mapping[str, Any],
    vocabulary: Any,
    beginning: Beginning,
) -> dict[str, Any]:
    """What the engine gets (Llama()'s options) of a model converted: the stream's form and the dtype it stores,
    config.json (as the conversion reads it), the Vocabulary's options and the Beginning."""
    if not isinstance(cast(object, form), Mapping):
        raise TypeError(f"form must be a mapping, got {type(form).__name__}")
    if not isinstance(cast(object, dtype), str):
        raise TypeError(f"dtype must be a str, got {type(dtype).__name__}")
    if not dtype.strip():
        raise ValueError("dtype must be a non-empty string")
    if not isinstance(cast(object, config), Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    if vocabulary is None or not isinstance(getattr(vocabulary, "options", None), Mapping):
        raise TypeError("vocabulary must provide a mapping 'options' attribute")
    if not isinstance(cast(object, beginning), Beginning):
        raise TypeError(f"beginning must be a Beginning instance, got {type(beginning).__name__}")

    raw_theta = config.get("rope_theta", 10000.0)
    if raw_theta is None:
        rope_theta = 10000.0
    elif isinstance(raw_theta, bool) or not isinstance(raw_theta, (int, float)):
        raise ValueError(f"config['rope_theta'] must be a positive finite number, got {raw_theta!r}")
    else:
        rope_theta = float(raw_theta)
        if not math.isfinite(rope_theta) or rope_theta <= 0:
            raise ValueError(f"config['rope_theta'] must be a positive finite number, got {raw_theta!r}")

    options: dict[str, Any] = {
        **vocabulary.options,
        "dtype": dtype,
        "rope_theta": rope_theta,
        "bos": beginning.bos,
        "stop_tokens": beginning.stop_tokens,
    }
    # the form: bias and arch always (as since T64 and T65), the rest only where it is not the default, so that
    # the options of every model before T124 stay what they were (convert/version.py's CONVERTER)
    for key, value in form.items():
        if key in ("bias", "arch"):
            options[key] = value
        elif key in FORM:
            if value != FORM[key]:
                options[key] = value
        else:
            raise ValueError(f"Unknown form key: {key!r}")
    if beginning.template:
        options["template"] = beginning.template
    if beginning.specials:
        options["specials"] = beginning.specials
    raw_eps = config.get("rms_norm_eps")
    # a GGUF says it in float32 (1e-5 is 9.99999974e-06 there): six digits are what config.json writes
    eps = (
        float(f"{raw_eps:.6g}")
        if isinstance(raw_eps, (int, float)) and not isinstance(raw_eps, bool) and math.isfinite(raw_eps) and raw_eps > 0
        else RMS_EPS
    )
    family = family_of(config)
    if family.rms_norm and eps != RMS_EPS:
        # T124: the epsilon of RMSNorm, where it is not the engine's 1e-5 (Qwen2.5 and Qwen3: 1e-6, which moved
        # Qwen3 0.6B's perplexity by 0.12%). Only where it differs, like qk_norm and head_dim
        options["rms_norm_eps"] = float(eps)
    rope_scaling = config.get("rope_scaling")
    if rope_scaling is not None:
        if not isinstance(rope_scaling, Mapping):
            raise TypeError(f"config['rope_scaling'] must be a mapping or None, got {type(rope_scaling).__name__}")
        if rope_scaling:
            # the int8 file has no RoPE tables: the engine makes them, and needs the scaling for that (Llama 3)
            options["rope_scaling"] = dict(cast(Mapping[str, Any], rope_scaling))
    if family.partly:
        # GPT-NeoX and Qwen3.5 turn part of every head: the file does not say how much
        options["rotary"] = rotary_dim(config)
    # and what only its family says (T255: a SmolLM3's layers that RoPE leaves alone; a GPT-NeoX's branches)
    options.update(family.options(config))
    return options
