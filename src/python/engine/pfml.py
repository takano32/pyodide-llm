"""engine/pfml.py (T665, T1657): the request of PLaMo 3 Translate, PFML3, put together from its parts: the language to
translate into, the language of the text (or none: the model tells), the form of a Japanese translation, a context,
a glossary, the pairs translated before and the text. The order is the official chat_template.jinja's (the GGUF
repositories' and the original ones'): dataset, context, the pairs, glossary, input, output. It takes the form of
tanakh/plamo-translate-desktop's crate pfml (3d69a116c45a8116159f1a405311a59039ec4b95: none of its lines; the table
of languages is the model card's, as is theirs).

The marks (<|plamo:tag|> ...) are their tokens, and every text between them is read literally (Tokenizer.encode's
literal): a <|plamo:tag|> that a person typed is its characters, where the template refuses such a text and a text
handed to the tokenizer whole would make it the mark. A text without one is the ids the template's text is read as:
PLaMo's tokenizer cuts a text around every <|plamo:…|> and searches each stretch alone (tests/unit/test_pfml.py, and by
hand against the template and PLaMo's own tokenizer: tests/runtime/pfml_check.py).

What comes back follows the BOS (<|plamo:bos|>, 1), which the engine puts in front of every prompt itself, as it
does a format's. The values are Python's: a page's arrays would be unwrapped where they come in (engine/proxy.py)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Protocol, TypeGuard, cast

__all__ = [
    "EASY_ALIAS",
    "EASY_JAPANESE",
    "FORMED",
    "FORMS",
    "LANGUAGES",
    "MAX_PFML_PAIRS",
    "MAX_PFML_TEXT_CHARS",
    "MAX_PFML_TOTAL_CHARS",
    "PfmlTokenizer",
    "mark",
    "pfml_pieces",
    "pfml_tokens",
    "written",
]

# the 53 languages of PLaMo 3 Translate's model card, in its order: the code the request says, its English name and
# its own
LANGUAGES: Final[dict[str, tuple[str, str]]] = {
    "ja": ("Japanese", "日本語"), "en": ("English", "English"), "zh-hans": ("Chinese (Simplified)", "简体中文"),
    "zh-hant": ("Chinese (Traditional)", "繁體中文"), "ko": ("Korean", "한국어"), "ar": ("Arabic", "العربية"),
    "az": ("Azerbaijani", "Azərbaycan dili"), "be": ("Belarusian", "Беларуская"), "bg": ("Bulgarian", "Български"),
    "bn": ("Bengali", "বাংলা"), "ca": ("Catalan", "Català"), "ceb": ("Cebuano", "Cebuano"), "de": ("German", "Deutsch"),
    "es": ("Spanish", "Español"), "et": ("Estonian", "Eesti"), "eu": ("Basque", "Euskara"), "fa": ("Persian", "فارسی"),
    "fr": ("French", "Français"), "gu": ("Gujarati", "ગુજરાતી"), "he": ("Hebrew", "עברית"), "hi": ("Hindi", "हिन्दी"),
    "hr": ("Croatian", "Hrvatski"), "hu": ("Hungarian", "Magyar"), "hy": ("Armenian", "Հայերեն"),
    "id": ("Indonesian", "Bahasa Indonesia"), "it": ("Italian", "Italiano"), "jv": ("Javanese", "Basa Jawa"),
    "ka": ("Georgian", "ქართული"), "kk": ("Kazakh", "Қазақ тілі"), "km": ("Khmer", "ខ្មែរ"),
    "lt": ("Lithuanian", "Lietuvių"), "lv": ("Latvian", "Latviešu"), "ml": ("Malayalam", "മലയാളം"),
    "mr": ("Marathi", "मराठी"), "ms": ("Malay", "Bahasa Melayu"), "my": ("Burmese", "မြန်မာ"), "ne": ("Nepali", "नेपाली"),
    "nl": ("Dutch", "Nederlands"), "pa": ("Punjabi", "ਪੰਜਾਬੀ"), "pl": ("Polish", "Polski"), "ru": ("Russian", "Русский"),
    "si": ("Sinhala", "සිංහල"), "sk": ("Slovak", "Slovenčina"), "sl": ("Slovenian", "Slovenščina"),
    "sr": ("Serbian", "Српски"), "sw": ("Swahili", "Kiswahili"), "ta": ("Tamil", "தமிழ்"), "te": ("Telugu", "తెలుగు"),
    "th": ("Thai", "ไทย"), "tl": ("Tagalog", "Tagalog"), "ur": ("Urdu", "اردو"), "uz": ("Uzbek", "Oʻzbekcha"),
    "vi": ("Vietnamese", "Tiếng Việt"),
}
# easy Japanese, which the card does not list (tanakh's calls it experimental): PFML3 writes it ja-easy (the template
# says so since 2026-11-07, the model repository's 2c6192f7; its first release wrote ja(easy)), and the template
# takes ja(easy) as an alias of it, as this does
EASY_JAPANESE: Final[str] = "ja-easy"
EASY_ALIAS: Final[str] = "ja(easy)"
# the forms of a translation into Japanese (only "ja": not easy Japanese), plain (だ・である) and polite (です・ます)
FORMS: Final[tuple[str, str]] = ("plain", "polite")
# the language whose translation may have a form
FORMED: Final[str] = "ja"

# Resource / memory safety bounds for a single PFML3 request (T1657).
MAX_PFML_TEXT_CHARS: Final[int] = 1_000_000
MAX_PFML_PAIRS: Final[int] = 10_000
MAX_PFML_TOTAL_CHARS: Final[int] = 4_000_000

_FORBIDDEN_MARK_CHARS: Final[frozenset[str]] = frozenset({"<", ">", "|"})


class PfmlTokenizer(Protocol):
    """Minimal tokenizer interface required by ``pfml_tokens``."""

    index: Mapping[bytes, int]

    def encode(self, text: str, *, literal: bool = False) -> Sequence[int]: ...


def _is_non_negative_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _normalize_pairs(
    pairs: Sequence[tuple[str, str]] | None,
    label: str,
) -> tuple[tuple[object, object], ...]:
    if pairs is None:
        return ()
    raw_pairs = cast(object, pairs)
    if isinstance(raw_pairs, (str, bytes, bytearray)) or not isinstance(raw_pairs, Sequence):
        raise ValueError(f"The {label} must be a sequence of two-text pairs.")
    if len(pairs) > MAX_PFML_PAIRS:
        raise ValueError(f"The {label} exceeds the maximum of {MAX_PFML_PAIRS} pairs.")
    normalized: list[tuple[object, object]] = []
    for pair in pairs:
        raw_pair = cast(object, pair)
        if not isinstance(raw_pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("A pair of the history or of the glossary is two texts.")
        normalized.append((pair[0], pair[1]))
    return tuple(normalized)


def mark(name: str) -> str:
    """the piece of one of PFML3's marks (tag, msg, key, val, index, item)"""
    raw_name = cast(object, name)
    if not isinstance(raw_name, str) or not raw_name or not raw_name.strip():
        raise ValueError("Mark name must be a non-empty string.")
    if any(ch.isspace() or ch in _FORBIDDEN_MARK_CHARS or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
        raise ValueError(f"Invalid PFML mark name {name!r}.")
    try:
        name.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"Invalid PFML mark name {name!r}: contains invalid Unicode surrogates.") from exc
    return f"<|plamo:{name}|>"


def written(value: object, said: str, empty: bool = False) -> None:
    """refuses what is not a text, or (unless empty) is only whitespace"""
    raw_said = cast(object, said)
    if not isinstance(raw_said, str) or not raw_said:
        raise ValueError("Field description must be a non-empty string.")
    if not isinstance(value, str):
        raise ValueError(f"{said[0].upper()}{said[1:]} is a text, not {value!r}.")
    if not empty and not value.strip():
        raise ValueError(f"{said[0].upper()}{said[1:]} is empty.")
    if len(value) > MAX_PFML_TEXT_CHARS:
        raise ValueError(f"{said[0].upper()}{said[1:]} exceeds the maximum length of {MAX_PFML_TEXT_CHARS} characters.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{said[0].upper()}{said[1:]} contains invalid Unicode surrogates.") from exc


def pfml_pieces(
    text: str,
    target: str,
    source: str | None = None,
    form: str | None = None,
    context: str | None = None,
    glossary: Sequence[tuple[str, str]] | None = (),
    history: Sequence[tuple[str, str]] | None = (),
) -> list[tuple[bool, str]]:
    """The request as its pieces in order: (True, a mark's piece) or (False, a text). text: what to translate;
    target and source: codes of LANGUAGES (or EASY_JAPANESE, or its alias EASY_ALIAS; source None: not said); form:
    one of FORMS, into Japanese only (None: the model's own choice); context: a text about the whole (None or empty:
    none); glossary: (a term, its translation) pairs; history: (a text, its translation) pairs translated before, the earliest first.
    What the template refuses is refused here too, in its order (the pairs' texts and the text, the languages, the
    context, the form, the glossary), but for a mark written in a text (read literally), and a language the card does
    not list."""
    history_pairs = _normalize_pairs(history, "history")
    glossary_pairs = _normalize_pairs(glossary, "glossary")

    said_texts: list[tuple[object, str]] = [
        (each, f"translated pair {i + 1}") for i, pair in enumerate(history_pairs) for each in pair
    ] + [(text, "the text")]
    glossary_texts: list[tuple[object, str]] = [
        (each, f"glossary pair {i + 1}") for i, pair in enumerate(glossary_pairs) for each in pair
    ]
    for value, said in said_texts:
        written(value, said)

    if cast(object, target) is None:
        raise ValueError("A translation needs the language to translate into.")
    norm_target: object = cast(object, EASY_JAPANESE if target == EASY_ALIAS else target)
    norm_source: object = cast(object, EASY_JAPANESE if source == EASY_ALIAS else source)
    for code, said in ((norm_target, "target"), (norm_source, "source")):
        if code is not None and (not isinstance(code, str) or (code != EASY_JAPANESE and code not in LANGUAGES)):
            raise ValueError(
                f"The {said} language {code!r} is not one PLaMo 3 Translate knows "
                f"({', '.join(LANGUAGES)} or {EASY_JAPANESE})."
            )
    if not isinstance(norm_target, str):
        raise ValueError(f"Target language must be a string, got {type(norm_target).__name__}")
    if norm_source is not None and not isinstance(norm_source, str):
        raise ValueError(f"Source language must be a string or None, got {type(norm_source).__name__}")

    if context is not None:
        written(context, "the context", empty=True)
    raw_form = cast(object, form)
    if raw_form is not None and (not isinstance(raw_form, str) or raw_form not in FORMS or norm_target != FORMED):
        raise ValueError(f"A form is one of {', '.join(FORMS)}, and only a translation into {FORMED} has one.")
    for value, said in glossary_texts:
        written(value, said)

    tag, msg, key, val = mark("tag"), mark("msg"), mark("key"), mark("val")

    def element(name: str, body: str | None = None, **attributes: str) -> list[tuple[bool, str]]:
        said_pieces: list[tuple[bool, str]] = [(True, tag), (False, name)]
        for attribute, attr_value in attributes.items():
            said_pieces += [(True, key), (False, attribute), (True, val), (False, attr_value)]
        return said_pieces + [(True, msg)] + ([(False, body)] if body else [])

    source_said: dict[str, str] = {"lang": norm_source} if norm_source is not None else {}
    pieces: list[tuple[bool, str]] = element("dataset", "translation")
    if context:
        pieces += element("context", context)
    for said_str, translation_str in history_pairs:
        if not (isinstance(said_str, str) and isinstance(translation_str, str)):
            raise ValueError("Translation history entries must be (str, str) pairs")
        pieces += element("input", said_str, **source_said) + element("output", translation_str, lang=norm_target)
    if glossary_pairs:
        pieces += [(True, tag), (False, "glossary")]
        index_mark, item_mark = mark("index"), mark("item")
        for term_str, translation_str in glossary_pairs:
            if not (isinstance(term_str, str) and isinstance(translation_str, str)):
                raise ValueError("Glossary entries must be (str, str) pairs")
            pieces += [(True, index_mark), (False, term_str), (True, item_mark), (False, translation_str)]
    pieces += element("input", text, **source_said)
    pieces += element("output", lang=norm_target, **({"form": form} if form is not None else {}))

    total_chars = sum(len(piece) for _, piece in pieces)
    if total_chars > MAX_PFML_TOTAL_CHARS:
        raise ValueError(f"PFML request exceeds the maximum total length of {MAX_PFML_TOTAL_CHARS} characters.")
    return pieces


def pfml_tokens(
    tokenizer: PfmlTokenizer,
    text: str,
    target: str,
    *,
    source: str | None = None,
    form: str | None = None,
    context: str | None = None,
    glossary: Sequence[tuple[str, str]] | None = (),
    history: Sequence[tuple[str, str]] | None = (),
) -> list[int]:
    """The request's ids (after the BOS) in the tokenizer of a PLaMo 3 (a "plamo" one): each mark its token, each text
    read literally. Keyword arguments mirror ``pfml_pieces()``."""
    raw_index: object = getattr(tokenizer, "index", None)
    encode = getattr(tokenizer, "encode", None)
    if not isinstance(raw_index, Mapping) or not callable(encode):
        raise ValueError("Tokenizer must provide an index mapping and a callable encode() method.")
    index = cast(Mapping[bytes, object], raw_index)

    tokens: list[int] = []
    for marked, piece in pfml_pieces(
        text,
        target,
        source=source,
        form=form,
        context=context,
        glossary=glossary,
        history=history,
    ):
        if marked:
            token = index.get(piece.encode("utf-8"))
            if token is None:
                raise ValueError(f"This vocabulary has no {piece}: not PLaMo's.")
            if not _is_non_negative_int(token):
                raise ValueError(f"Invalid token id {token!r} for mark {piece}.")
            tokens.append(token)
        else:
            raw_encoded: object = encode(piece, literal=True)
            if isinstance(raw_encoded, (str, bytes, bytearray)) or not isinstance(raw_encoded, Sequence):
                raise ValueError(f"Tokenizer encode() must return a sequence of non-negative token ids, got {raw_encoded!r}.")
            encoded = cast(Sequence[object], raw_encoded)
            for tok in encoded:
                if not _is_non_negative_int(tok):
                    raise ValueError(f"Tokenizer encode() returned invalid token id {tok!r}.")
                tokens.append(tok)
    return tokens
