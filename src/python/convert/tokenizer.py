# The tokenizer's conversion: tokenizer.json (Unigram, byte-level BPE, a sentencepiece BPE model written out, WordPiece,
# WordLevel) and sentencepiece models to tokenizer.bin and the options the engine needs.
import json
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, cast

from engine.tokenizer import CHARSMAP, UNMATCHABLE_WRITE_SCORE, normalize_piece_spaces

UNMATCHABLE = UNMATCHABLE_WRITE_SCORE  # T1380: single source of truth shared with engine.tokenizer


class Later(ValueError):
    """T257: what a tokenizer.json that writes out a sentencepiece BPE model with its dummy prefix (a Llama
    tokenizer's: a Mistral's, CAT-Translate 7B's) is put off with while the model's other tokenizers are still to be
    tried (Conversion(last=False), which is how convert.conduct asks for each candidate). Before which stretches of
    text the prefix stands is not the file's alone to say: transformers reads it off tokenizer_config.json's legacy
    (T308), a tokenizer.json written by an older transformers prepends to all of them whatever that says, and the
    model's own file, with its scores, is what the list's models of this kind were held to the real tokenizers with.
    Read where no other tokenizer is there, or none that can be read. One without the prefix (a Gemma's) has no such
    question, and is read at once: the model's own file read here would get a prefix it has not.
    T659: nor is one with added tokens its model's vocabulary lacks (Phi-3 mini's turn marks, <|user|> to <|end|>, which
    its tokenizer.model has not): read at once, or refused with Only."""


class Only(ValueError):
    """T659: the refusal of a tokenizer.json with added tokens its model's vocabulary lacks (marks_past()), whose own
    words it carries. No other tokenizer of the model is tried after it: the model's own file would read the
    conversation's marks as text, and the model would write on past its answer."""


def marks_past(tokenizer: Mapping[str, Any], vocab_size: int) -> list[str]:
    """T659: the added tokens of a tokenizer.json that its model's own vocabulary has not and the model has a row for:
    the marks a chat template writes (Phi-3 mini's 32000 to 32010, past the 32000 pieces of its tokenizer.model), which
    the model's other tokenizers lack. An added token past the model's last row is none of its (with_a_row())."""
    vocab = tokenizer["model"]["vocab"]
    if not isinstance(vocab, dict):  # (a Unigram's is a list of [piece, score]: its pieces have no ids to lack)
        return []
    own = set(cast(dict[str, Any], vocab).values())
    return [token["content"] for token in tokenizer.get("added_tokens", [])
            if token.get("id") not in own and isinstance(token.get("id"), int) and token["id"] < vocab_size]


def tokenizer_bin(
    pieces: Iterable[tuple[str, float, bool]],
    vocab_size: int,
    spaces: bool = True,
    charsmap: bytes | bytearray | memoryview = b"",
) -> bytes:
    """llama2.c's tokenizer.bin from (text, score, matchable) pieces. spaces: a sentencepiece vocabulary writes a space
    as U+2581, which the engine's pieces spell " ". A byte-level one writes it as its byte's character (Ġ), and a
    U+2581 there is an added token's own (DeepSeek's <｜begin▁of▁sentence｜>), kept as it is (T143). charsmap: a
    sentencepiece model's precompiled_charsmap, its normalizer, which goes after the pieces (T216; llm's
    Charsmap reads it, and llama2.c's reader stops at the last piece)."""
    rows = [(score if matchable else UNMATCHABLE, normalize_piece_spaces(text, spaces))
            for text, score, matchable in pieces]
    if len(rows) > vocab_size:
        raise ValueError(f"The tokenizer has {len(rows)} pieces, but the model has a vocabulary of {vocab_size}.")
    # A model can have a few more embedding rows than the tokenizer has pieces (padding to a round number). Many
    # more means the tokenizer of another model, which would convert fine and then write nonsense.
    if len(rows) < 0.9 * vocab_size:
        raise ValueError(f"The tokenizer has {len(rows)} pieces, but the model has a vocabulary of {vocab_size}: "
                         f"they do not belong together.")
    rows += [(UNMATCHABLE, b"")] * (vocab_size - len(rows))
    out = [struct.pack("<i", max(len(text) for _, text in rows))]
    out += [struct.pack("<fi", score, len(text)) + text for score, text in rows]
    if charsmap:
        out.append(CHARSMAP + struct.pack("<I", len(charsmap)) + bytes(charsmap))
    return b"".join(out)


def tokenizer_kind_of(tokenizer: Mapping[str, Any]) -> str:
    """What kind of model this tokenizer.json holds. The oldest ones (GPT-2's own, version 1.0) have no "type",
    and are told apart by what they carry: merges for a BPE, a list of (piece, score) for a Unigram."""
    model = tokenizer["model"]
    if "type" in model:
        return str(model["type"])
    return "BPE" if "merges" in model else "Unigram"


def _validate_dict_vocab(tokenizer: Mapping[str, Any], kind: str) -> tuple[dict[int, str], str | None, int | None]:
    """Validate a dict-backed tokenizer.json vocabulary (WordPiece / WordLevel) and return (texts, unk_token, unk_id)."""
    model = tokenizer["model"]
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"This {kind} tokenizer.json has a missing or empty vocab.")
    vocab_dict = cast(dict[Any, Any], vocab)
    texts: dict[int, str] = {}
    for token_text, token_id in vocab_dict.items():
        if not isinstance(token_text, str) or isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError(f"This {kind} tokenizer.json has an invalid vocab entry: {token_text!r}: {token_id!r}.")
        if token_id in texts:
            raise ValueError(f"This {kind} tokenizer.json maps duplicate id {token_id} to both {texts[token_id]!r} and {token_text!r}.")
        texts[token_id] = token_text
    added_ids: dict[str, int] = {}
    for token in tokenizer.get("added_tokens", []):
        tid = token.get("id")
        content = token.get("content")
        if isinstance(tid, int) and not isinstance(tid, bool) and isinstance(content, str):
            texts.setdefault(tid, content)
            added_ids.setdefault(content, tid)
    unk_token = model.get("unk_token")
    unk_id: int | None = None
    if unk_token is not None:
        if not isinstance(unk_token, str) or not unk_token:
            raise ValueError(f"This {kind} tokenizer.json has an invalid unk_token: {unk_token!r}.")
        if unk_token in vocab_dict:
            unk_id = int(vocab_dict[unk_token])
        elif unk_token in added_ids:
            unk_id = added_ids[unk_token]
        else:
            raise ValueError(f"This {kind} tokenizer.json names unk_token {unk_token!r} which is not in vocab.")
    return texts, unk_token, unk_id


def _validate_wordpiece_params(model: Mapping[str, Any]) -> tuple[str, int]:
    """Validate optional WordPiece parameters and return (continuing_subword_prefix, max_input_chars_per_word)."""
    prefix = model.get("continuing_subword_prefix", "##")
    if not isinstance(prefix, str):
        raise ValueError(f"This WordPiece tokenizer.json has an invalid continuing_subword_prefix: {prefix!r}.")
    max_chars = model.get("max_input_chars_per_word", 100)
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError(f"This WordPiece tokenizer.json has an invalid max_input_chars_per_word: {max_chars!r}.")
    return prefix, max_chars


def _dict_vocab_pieces(tokenizer: Mapping[str, Any], kind: str) -> Iterator[tuple[str, float, bool]]:
    texts, unk_token, _ = _validate_dict_vocab(tokenizer, kind)
    special = {token["content"] for token in tokenizer.get("added_tokens", []) if token.get("special")}
    for tid in range(max(texts) + 1):
        text = texts.get(tid)
        if text is None:
            raise ValueError(f"This tokenizer.json has no piece with id {tid}.")
        matchable = text not in special and text != unk_token
        yield text, 0.0 if matchable else UNMATCHABLE, matchable


def tokenizer_json_wordpiece_pieces(tokenizer: Mapping[str, Any]) -> Iterator[tuple[str, float, bool]]:
    """T3117: WordPiece (BERT, E5, MPNet) vocabulary pieces from tokenizer.json."""
    _validate_wordpiece_params(tokenizer["model"])
    yield from _dict_vocab_pieces(tokenizer, "WordPiece")


def tokenizer_json_wordlevel_pieces(tokenizer: Mapping[str, Any]) -> Iterator[tuple[str, float, bool]]:
    """T3117: WordLevel vocabulary pieces from tokenizer.json."""
    yield from _dict_vocab_pieces(tokenizer, "WordLevel")


def tokenizer_json_pieces(tokenizer: Mapping[str, Any]) -> Iterator[tuple[str, float, bool]]:
    kind = tokenizer_kind_of(tokenizer)
    if kind == "BPE":
        yield from tokenizer_json_bpe_pieces(tokenizer)
        return
    if kind == "WordPiece":
        yield from tokenizer_json_wordpiece_pieces(tokenizer)
        return
    if kind == "WordLevel":
        yield from tokenizer_json_wordlevel_pieces(tokenizer)
        return
    if kind != "Unigram":
        raise ValueError(f"This tokenizer.json is a {kind} model: only Unigram, byte-level BPE, WordPiece, and "
                         f"WordLevel ones are supported (or a sentencepiece tokenizer.model).")
    special = {token["content"] for token in tokenizer["added_tokens"] if token["special"]}
    for tid, (text, score) in enumerate(tokenizer["model"]["vocab"]):
        is_byte = len(text) == 6 and text.startswith("<0x") and text.endswith(">")
        yield text, float(score), not (is_byte or text in special or tid == tokenizer["model"].get("unk_id"))


def with_a_row(
    pieces: list[tuple[str, float, bool]],
    tokenizer: Mapping[str, Any],
    vocab_size: int,
) -> list[tuple[str, float, bool]]:
    """T257: the pieces of a tokenizer.json (tokenizer_json_pieces()'s) that the model has a row for. An added token
    past the model's last row is no token of this model: a text-only Gemma 3 names <image_soft_token> one past its
    vocabulary of 262,144, the token of the models that see. Only where the tokenizer's own vocabulary fits: a model
    with fewer rows than that is another's (tokenizer_bin() refuses it)."""
    own = tokenizer["model"]["vocab"]
    fits = isinstance(own, dict) and max(cast(dict[str, int], own).values(), default=0) < vocab_size
    return pieces[:vocab_size] if fits else pieces


def tokenizer_json_bpe_pieces(tokenizer: Mapping[str, Any]) -> Iterator[tuple[str, float, bool]]:
    """Hugging Face's byte-level BPE (GPT-2, SmolLM2, Qwen). The pieces are written in the byte <-> character
    table, and the score is minus the rank of the merge that makes the piece: the engine merges the best-scoring
    pair, which is then the same as applying the merge with the lowest rank. A piece no merge makes (a single
    character, an added token) never starts a merge, so it is not matchable.
    T257: and a sentencepiece BPE model written out (written_out()), whose pieces are sentencepiece's own text and
    get the same scores, once its merges are known to be ones the engine follows (merged_by_text())."""
    model = tokenizer["model"]
    ranks: dict[str, float] = {}
    merges: list[list[str]] = [merge if isinstance(merge, list) else merge.split(" ") for merge in model["merges"]]
    for rank, (left, right) in enumerate(merges):
        ranks.setdefault(left + right, -float(rank))
    texts: dict[int, str] = {int(tid): str(text) for text, tid in model["vocab"].items()}
    for token in tokenizer["added_tokens"]:
        texts.setdefault(int(token["id"]), str(token["content"]))
    if written_out(tokenizer):
        merged_by_text(set(texts.values()), merges)
    special = {token["content"] for token in tokenizer["added_tokens"] if token["special"]}
    for tid in range(max(texts) + 1):
        text = texts.get(tid)
        if text is None:
            raise ValueError(f"This tokenizer.json has no piece with id {tid}.")
        yield text, ranks.get(text, UNMATCHABLE), text in ranks and text not in special


def _is_lowercased(normalizer: Any) -> bool:
    """Return True if the normalizer applies Lowercase or BertNormalizer(lowercase=True)."""
    steps: list[Any] = [normalizer or {}]
    while steps:
        step = steps.pop()
        if not isinstance(step, dict):
            continue
        step_dict = cast(dict[str, Any], step)
        steps += step_dict.get("normalizers") or []
        if step_dict.get("type") == "Lowercase":
            return True
        if step_dict.get("type") == "BertNormalizer" and step_dict.get("lowercase") is True:
            return True
    return False


def tokenizer_json_options(tokenizer: Mapping[str, Any]) -> dict[str, Any]:
    """What the engine has to know about this tokenizer: Llama(tokenizer_kind=, nfkc=, nfc=, pretokenizer=). A
    "Precompiled" normalizer is sentencepiece's own map, which goes into tokenizer.bin (tokenizer_json_charsmap)."""
    normalizer: dict[str, Any] = tokenizer.get("normalizer") or {}
    normalizers = json.dumps(normalizer)
    nfkc = '"NFKC"' in normalizers
    nfc = '"NFC"' in normalizers
    # T400: a Lowercase normalizer lowers the text before the model reads it (the engine lowers it before anything
    # else, as T265's do_lower_case of a sentencepiece model). T3117: also honor BertNormalizer(lowercase=True).
    lowered: dict[str, Any] = {"lowercase": True} if _is_lowercased(normalizer) else {}
    kind = tokenizer_kind_of(tokenizer)
    if kind == "WordPiece":
        _, _, unk_id = _validate_dict_vocab(tokenizer, "WordPiece")
        prefix, max_chars = _validate_wordpiece_params(tokenizer["model"])
        return {
            "tokenizer_kind": "wordpiece",
            "nfkc": nfkc,
            "nfc": nfc,
            "pretokenizer": word_pretokenizer_name(tokenizer.get("pre_tokenizer"), default="bert"),
            **lowered,
            **({"unknown": unk_id} if unk_id is not None else {}),
            **({"continuing_subword_prefix": prefix} if prefix != "##" else {}),
            **({"max_input_chars_per_word": max_chars} if max_chars != 100 else {}),
        }
    if kind == "WordLevel":
        _, _, unk_id = _validate_dict_vocab(tokenizer, "WordLevel")
        return {
            "tokenizer_kind": "wordlevel",
            "nfkc": nfkc,
            "nfc": nfc,
            "pretokenizer": word_pretokenizer_name(tokenizer.get("pre_tokenizer"), default="whitespace"),
            **lowered,
            **({"unknown": unk_id} if unk_id is not None else {}),
        }
    if kind != "BPE":
        # T635: where the spaces are written as "▁" and nothing puts one before the first text either (a Metaspace
        # that never prepends, a normalizer that only writes the spaces as "▁"), the engine puts it nowhere: "never"
        spaced = metaspaced(tokenizer)
        prefixed: str | bool = prefixed_texts(tokenizer) or ("never" if not spaced and spaces_written(tokenizer) else False)
        return {"tokenizer_kind": "unigram", "nfkc": nfkc, **({"prefixed": prefixed} if prefixed else {}), **lowered,
                **({"spaced": True} if spaced else {})}
    if written_out(tokenizer):
        return written_out_options(tokenizer)
    pre_spec = tokenizer.get("pre_tokenizer")
    add_prefix = bytelevel_add_prefix_space(pre_spec)
    return {"tokenizer_kind": "bytebpe", "nfkc": nfkc, "nfc": nfc,
            "pretokenizer": pretokenizer_name(pre_spec),
            "ignore_merges": bool(tokenizer["model"].get("ignore_merges")),
            **({"spaced": True} if add_prefix else {}), **lowered}


# T257: a sentencepiece BPE model written out as a tokenizer.json (a Gemma's, CAT-Translate 7B's, a Llama 2's): a "BPE"
# whose pieces are sentencepiece's, with U+2581 for the space, and whose merges are every way to join two pieces into a
# third, in the order of the model's scores. Nothing splits the text: the normalizer makes each space a U+2581 and the
# merges run over the whole of it, as sentencepiece's do.
SPACE_WRITTEN: dict[str, Any] = {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}  # the normalizer's step
PREPENDED: dict[str, Any] = {"type": "Prepend", "prepend": "\u2581"}  # and the dummy prefix, where the model has one
# a Gemma's pre_tokenizer: it would cut the text after each space, of which the normalizer has left none
SPLIT_AT_SPACES: dict[str, Any] = {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False}


def written_out(tokenizer: Mapping[str, Any]) -> bool:
    """Whether a BPE tokenizer.json is a sentencepiece model written out, by how it reads a text: a normalizer of the
    two steps above and nothing else (the space one of them), and no pre_tokenizer or a Gemma's. Any other is a
    byte-level BPE or one the engine does not know (pretokenizer_name() says which)."""
    normalizer: dict[str, Any] = tokenizer.get("normalizer") or {}
    steps: list[Any] = normalizer.get("normalizers", [normalizer]) if normalizer.get("type") == "Sequence" else [normalizer]
    return bool(SPACE_WRITTEN in steps and all(step in (SPACE_WRITTEN, PREPENDED) for step in steps)
                and (tokenizer.get("pre_tokenizer") or SPLIT_AT_SPACES) == SPLIT_AT_SPACES)


def written_out_options(tokenizer: Mapping[str, Any]) -> dict[str, Any]:
    """The engine's options for a sentencepiece BPE model written out: llama2.c's BPE ("bpe": the pieces' scores are
    minus the ranks of their merges, tokenizer_json_bpe_pieces()), with the dummy prefix before every stretch of text
    where the normalizer prepends it (a Llama tokenizer's file: CAT-Translate 7B's) and before none where it does not
    (a Gemma's). A character the vocabulary lacks is spelled with the byte pieces, as the engine's BPE spells it: the
    model must say so (byte_fallback) and have all 256, but for an ASCII byte whose character is a piece of its own
    (T612.2: Gemma 2's has no <0x09>, its tab being piece 226), which nothing spells with its byte. Its other ways (a
    piece taken whole before the merges, marks at the edges of a word, merges dropped at random) are none of
    sentencepiece's."""
    model = tokenizer["model"]
    vocab = model["vocab"]
    if not model.get("byte_fallback") or not all(f"<0x{byte:02X}>" in vocab or (byte < 0x80 and chr(byte) in vocab)
                                                  for byte in range(256)):
        raise ValueError("This tokenizer.json spells a character it lacks in a way the engine does not know.")
    if model.get("ignore_merges") or model.get("dropout") or model.get("continuing_subword_prefix") or model.get("end_of_word_suffix"):
        raise ValueError("This tokenizer.json merges its pieces in a way the engine does not know.")
    return {"tokenizer_kind": "bpe", "prefixed": prefixed_texts(tokenizer) or "never"}


def merged_by_text(pieces: set[str], merges: Sequence[Sequence[str]]) -> None:
    """T257: refuses the merges that the engine's BPE would not follow. The engine joins two pieces wherever what they
    spell together is a piece, the one with the best score first (llama2.c's, which is sentencepiece's); a
    tokenizer.json joins the pairs its merges name, the first-named first. The two are one where every way to spell
    a piece with two pieces is a merge, which is how a sentencepiece model is written out (transformers'
    SentencePieceExtractor lists them all, by the score of what they make): held to here, since a pair the merges
    lack would be joined by the engine all the same. And no piece is written with a space: the engine's pieces spell
    U+2581 so, and the two would be one piece. pieces: the texts of all of them (a set), merges: the pairs in order."""
    named = {(left, right) for left, right in merges}
    if any(" " in piece for piece in pieces) or not all(left in pieces and right in pieces and left + right in pieces for left, right in named) \
            or any(piece[:cut] in pieces and piece[cut:] in pieces and (piece[:cut], piece[cut:]) not in named
                   for piece in pieces for cut in range(1, len(piece))) \
            or read_otherwise(merges):
        raise ValueError("This tokenizer.json merges its pieces in a way the engine does not know.")


def read_otherwise(merges: Sequence[Sequence[str]]) -> str | None:
    """T509: a text the engine's BPE reads otherwise than the merges do, or None. The engine joins the pair whose piece
    has the best score, minus the rank of the first merge that makes the piece (tokenizer_json_bpe_pieces()); the
    merges join the pair of the lowest rank. The two choose one pair wherever the merges of a piece are next to each
    other, as a sentencepiece model's are where no two pieces have one score. Where they are not (pieces of one score:
    the extractor puts their merges in the order of their left parts' length), a merge m that comes after another
    piece's first merge can stand next to a merge n of that piece in a text (n's right part is m's left one, or n's
    left part m's right one) that the merges join first and the engine after m: held to the three pieces' text, read
    both ways. A Gemma's runs of line breaks, spaces and tabs (87 pieces of one score) are read alike, and a
    made-up vocabulary of four neighbouring scores made one is not (tests/unit/test_spelled_bpe.py). Only those three
    pieces, so a vocabulary that reads a text of four pieces or more otherwise, and every text of three alike, can get
    through (the review of T509: 8 of 150 random vocabularies of a, b and c, none of the real ones)."""
    first: dict[str, int] = {}
    starts = [False] * len(merges)
    for rank, (left, right) in enumerate(merges):
        if left + right not in first:
            first[left + right], starts[rank] = rank, True
    before: list[int] = []
    count = 0  # before[rank]: how many pieces' first merges come before it
    for start in starts:
        before.append(count)
        count += start
    # the merges m (u, v) that come after another piece's first merge, by u and by v
    by_left: dict[str, list[int]] = {}
    by_right: dict[str, list[int]] = {}
    for rank, (left, right) in enumerate(merges):
        if before[rank] > before[first[left + right]] + 1:
            by_left.setdefault(left, []).append(rank)
            by_right.setdefault(right, []).append(rank)
    if not by_left:
        return None
    texts: set[str] = set()
    for rank, (left, right) in enumerate(merges):  # n
        for late in by_left.get(right, ()):  # n is (x, u): the text x u v
            if rank < late and first[left + right] > first[merges[late][0] + merges[late][1]]:
                texts.add(left + right + merges[late][1])
        for late in by_right.get(left, ()):  # n is (v, w): the text u v w
            if rank < late and first[left + right] > first[merges[late][0] + merges[late][1]]:
                texts.add(merges[late][0] + left + right)
    ranks = {(left, right): rank for rank, (left, right) in reversed(list(enumerate(merges)))}

    def engines(left: str, right: str) -> int | None:
        return first[left + right] if (left, right) in ranks else None

    def merges_own(left: str, right: str) -> int | None:
        return ranks.get((left, right))

    return next((text for text in sorted(texts) if joined(text, engines) != joined(text, merges_own)), None)


def joined(text: str, rank: Callable[[str, str], int | None]) -> list[str]:
    """text's characters joined by BPE: the pair of the lowest rank(left, right) first (None: no merge), the first of
    equal ones"""
    pieces = list(text)
    while True:
        best = min(((r, at) for at, (left, right) in enumerate(zip(pieces, pieces[1:], strict=False))
                    if (r := rank(left, right)) is not None), default=None)
        if best is None:
            return pieces
        pieces[best[1]:best[1] + 2] = [pieces[best[1]] + pieces[best[1] + 1]]


def prefixed_texts(tokenizer: Mapping[str, Any]) -> str | bool:
    """T308: which stretches of text this tokenizer.json puts sentencepiece's "▁" before, besides the first: the text
    after a special token too (the tokenizers library normalizes and pre-tokenizes each stretch between two added
    tokens on its own). "every": a normalizer that prepends it (Prepend) or replaces the start of the text with it (a
    Replace of a pattern that ends in ^: llm-jp's "(?<!\n)^"). "wanting": a Metaspace pre-tokenizer that always
    prepends, which leaves a stretch that begins with a space as it is. False: neither. Said to the engine as
    Llama(prefixed=), only where it is one of the two (each as the tokenizers library does it: tests/unit/test_prefixed.py);
    where it is neither, no Metaspace puts "▁" before the first text (metaspaced()) and the spaces are written as "▁"
    (spaces_written()), the converter says "never" (T635: tokenizer_json_options())."""
    steps: list[dict[str, Any]] = [tokenizer.get("normalizer") or {}, tokenizer.get("pre_tokenizer") or {}]
    found: set[str] = set()
    while steps:
        step = steps.pop()
        steps += [*(step.get("normalizers") or []), *(step.get("pretokenizers") or [])]
        kind = step.get("type")
        pattern: dict[str, Any] = step.get("pattern") or {}
        if (kind == "Prepend" and step.get("prepend") == "▁") or \
                (kind == "Replace" and step.get("content") == "▁" and str(pattern.get("Regex", "")).endswith("^")):
            found.add("every")
        # (before prepend_scheme the key was add_prefix_space, which prepended to every stretch as "always" does)
        if kind == "Metaspace" and step.get("prepend_scheme", "always" if step.get("add_prefix_space", True) else "never") == "always":
            found.add("wanting")
    return "every" if "every" in found else "wanting" if found else False


def metaspaced(tokenizer: Mapping[str, Any]) -> bool:
    """T400 (3): whether this tokenizer.json puts its dummy prefix with a Metaspace pre-tokenizer (prepend_scheme
    "always" or "first"), which leaves a text that begins with a space as it is, the first text too (Llama(spaced=)).
    sentencepiece's own model puts "▁" before the first text whatever it begins with, as the engine does unless told."""
    steps: list[dict[str, Any]] = [tokenizer.get("normalizer") or {}, tokenizer.get("pre_tokenizer") or {}]
    while steps:
        step = steps.pop()
        steps += [*(step.get("normalizers") or []), *(step.get("pretokenizers") or [])]
        if step.get("type") == "Metaspace" and \
                step.get("prepend_scheme", "always" if step.get("add_prefix_space", True) else "never") in ("always", "first"):
            return True
    return False


def spaces_written(tokenizer: Mapping[str, Any]) -> bool:
    """T635: whether this tokenizer.json writes the spaces of a text as sentencepiece's "▁" (a Metaspace pre-tokenizer,
    whatever its prepend_scheme, or a normalizer that replaces " " with it). One that does not ({}: the made-up ones of
    the tests) is not read as the tokenizers library reads it anyway (the engine's pieces spell "▁" as a space), and
    keeps the dummy prefix before the first text it always had."""
    steps: list[dict[str, Any]] = [tokenizer.get("normalizer") or {}, tokenizer.get("pre_tokenizer") or {}]
    while steps:
        step = steps.pop()
        steps += [*(step.get("normalizers") or []), *(step.get("pretokenizers") or [])]
        pattern: dict[str, Any] = step.get("pattern") or {}
        if step.get("type") == "Metaspace" or (step.get("type") == "Replace" and step.get("content") == "\u2581"
                                               and " " in (pattern.get("String"), pattern.get("Regex"))):
            return True
    return False


def described_options(config: Mapping[str, Any]) -> dict[str, Any]:
    """What a sentencepiece model's tokenizer_config.json says of how its text is read, which the model's own file does
    not (config: read, a dict), as Llama()'s options and only where it is so.
    lowercase (T265): do_lower_case, which transformers' slow tokenizers apply before sentencepiece sees the text
    (rinna's japanese-gpt2: a vocabulary without capital Latin letters).
    prefixed (T308): a Llama tokenizer that is legacy (said, or not said: transformers' default) puts the dummy prefix
    before the text after a special token as well, unless that text begins with a space ("wanting": transformers
    makes a Metaspace that always prepends of it, and tests/eval/format_check.py holds the list's two to that); with legacy
    false, before the first text only."""
    legacy = str(config.get("tokenizer_class", "")).startswith("LlamaTokenizer") and config.get("legacy", True) is not False
    return {**({"lowercase": True} if config.get("do_lower_case") is True else {}), **({"prefixed": "wanting"} if legacy else {})}


def piece_ids(tokenizer: bytes | bytearray | memoryview, vocab_size: int) -> dict[bytes, int]:
    """{a piece's text as the engine has it (bytes): its id, the first of equal pieces} of a tokenizer.bin: what
    Tokenizer.encode() looks a special token up in."""
    ids: dict[bytes, int] = {}
    offset = 4
    for tid in range(vocab_size):
        (length,) = struct.unpack_from("<i", tokenizer, offset + 4)
        ids.setdefault(bytes(tokenizer[offset + 8:offset + 8 + length]), tid)
        offset += 8 + length
    return ids


def tokenizer_json_charsmap(tokenizer: Mapping[str, Any]) -> bytes:
    """The precompiled_charsmap of a tokenizer.json's "Precompiled" normalizer (sentencepiece's, T216), or b""."""
    import base64
    steps: list[dict[str, Any]] = [tokenizer.get("normalizer") or {}]
    while steps:
        step = steps.pop()
        steps += step.get("normalizers") or []
        if step.get("type") == "Precompiled" and step.get("precompiled_charsmap"):
            return base64.b64decode(step["precompiled_charsmap"])
    return b""


# The engine writes these out by hand (llm.pretokenize), so only the patterns it knows are accepted.
PRETOKENIZERS: dict[str, str] = {
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+": "llama3",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+": "qwen",
    # T229: Qwen3.5's takes the combining marks into the word
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+": "qwen35",
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s": "lfm25",
}


# T254: MiniCPM5's two Splits (openbmb/MiniCPM5-1B's tokenizer.json): the numbers cut off three at a time, then Llama
# 3's pattern with \p{N}+ on each piece, and a ByteLevel that splits no more. llm.pretokenize's "minicpm5"
# T340: Spark-X2.5's three (XHToken/Spark-X2.5-1.7B's tokenizer.json): the numbers three at a time, the ideographs and
# the kana, and a pattern of letters, punctuation and symbols; then Digits(individual_digits) and the ByteLevel.
# llm.pretokenize's "spark2_5". Each with the steps that follow its Splits, by their types
STAGED_PRETOKENIZERS: dict[tuple[str, ...], tuple[str, tuple[str, ...]]] = {
    (r"\p{N}{1,3}",
     r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"):
        ("minicpm5", ("ByteLevel",)),
    (r"\p{N}{1,3}", "[一-龥぀-ゟ゠-ヿ]+",
     r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^""" + "\r\n" + r"""\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+|["""
     + "\r\n" + r"""]|\s+(?!\S)|\s+"""): ("spark2_5", ("Digits", "ByteLevel")),
    # T611: Mistral's Tekken (cyberagent/Mistral-Nemo-Japanese-Instruct-2408's tokenizer.json, as Mistral Nemo's): one
    # Split whose letters are told apart by their cases, and a ByteLevel that splits no more. pretokenize's "tekken"
    (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}"
     r"\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",):
        ("tekken", ("ByteLevel",)),
    # T256: GPT-4o's (o200k's: microsoft/Phi-4-mini-instruct's and kakaocorp/kanana-2-3b-instruct's tokenizer.json),
    # Tekken's with a contraction after each word and the numbers three at a time. pretokenize's "gpt4o"
    (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
     r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
     r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",): ("gpt4o", ("ByteLevel",)),
    ("[\r\n]",
     r"\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
     r"\s?[!-/:-~！-／：-～‘-‟　-。]+",
     r"\s+$",
     "[一-龥ࠀ-一가-\ud7ff]+"): ("deepseek-coder", ("Digits", "ByteLevel")),
}
# T256: the names whose one pattern matches every character (each is a letter, a number, white space, or of
# [^\s\p{L}\p{N}]), so that nothing lies between two of its matches: a Split of it that keeps the matches and removes
# what is between (Removed with invert, as Phi-4 mini's tokenizer.json has it) cuts the pieces an Isolated one does
WHOLE = ("gpt4o",)


def isolating(step: Mapping[str, Any], name: str) -> bool:
    """Whether a Split keeps every match of its pattern as a piece of its own, and what lies between two as well: an
    Isolated one that matches what its pattern says (no invert), or, for a name of WHOLE, a Removed one with invert."""
    return (step.get("behavior"), bool(step.get("invert"))) in (("Isolated", False),) + ((("Removed", True),) if name in WHOLE else ())


def word_pretokenizer_name(spec: Mapping[str, Any] | None, default: str = "bert") -> str:
    """T3117: map WordPiece / WordLevel pre_tokenizer configs to engine pretokenizer names."""
    if not spec:
        return default
    steps: list[Mapping[str, Any]] = spec.get("pretokenizers", [spec]) if spec.get("type") == "Sequence" else [spec]
    kinds = [step.get("type") for step in steps]
    allowed = {"BertPreTokenizer", "Whitespace", "WhitespaceSplit", "Punctuation"}
    if not kinds or not all(kind in allowed for kind in kinds):
        raise ValueError(f"This tokenizer.json splits text in a way the engine does not know: {kinds}")
    if "BertPreTokenizer" in kinds or "Punctuation" in kinds:
        return "bert"
    return "whitespace"


def bytelevel_add_prefix_space(spec: Mapping[str, Any] | None) -> bool:
    """T3117: return True if a standalone ByteLevel pre_tokenizer enables add_prefix_space."""
    if not spec:
        return False
    steps: list[Mapping[str, Any]] = spec.get("pretokenizers", [spec]) if spec.get("type") == "Sequence" else [spec]
    if any(step.get("type") == "Split" for step in steps):
        return False
    return any(step.get("type") == "ByteLevel" and bool(step.get("add_prefix_space")) for step in steps)


def pretokenizer_name(spec: Mapping[str, Any] | None) -> str:
    steps: list[Mapping[str, Any]] = spec.get("pretokenizers", [spec]) if spec else []
    kinds = [step["type"] for step in steps]
    patterns = [step["pattern"].get("Regex") for step in steps if step["type"] == "Split"]
    if tuple(patterns) in STAGED_PRETOKENIZERS:
        # every Split keeps what it matches as a piece of its own (isolating()), the steps after them are those of the
        # name (T340: a Digits splits every digit off), and the ByteLevel last does not split again or put a space in
        # front
        name, after = STAGED_PRETOKENIZERS[tuple(patterns)]
        plain = all(isolating(step, name) for step in steps if step["type"] == "Split")
        non_split = [step for step in steps if step["type"] != "Split"]
        non_split_kinds = [step["type"] for step in non_split]
        order_ok = kinds == ["Split"] * len(patterns) + list(after) or (
            name == "deepseek-coder" and non_split_kinds == list(after) and kinds[-1] == "ByteLevel"
        )
        if plain and order_ok \
                and all(step.get("individual_digits") is True for step in non_split if step["type"] == "Digits") \
                and non_split[-1].get("use_regex") is False and not non_split[-1].get("add_prefix_space"):
            return name
        raise ValueError(f"This tokenizer.json splits text in a way the engine does not know: {steps}")
    if patterns:
        if len(patterns) > 1 or patterns[0] not in PRETOKENIZERS:
            raise ValueError(f"This tokenizer.json splits text in a way the engine does not know: {patterns}")
        return PRETOKENIZERS[patterns[0]]
    if "ByteLevel" not in kinds or not all(kind in ("ByteLevel", "Digits") for kind in kinds):
        raise ValueError(f"This tokenizer.json splits text in a way the engine does not know: {kinds}")
    digits = [step for step in steps if step["type"] == "Digits"]
    if digits and not all(step.get("individual_digits") for step in digits):
        raise ValueError("This tokenizer.json groups digits in a way the engine does not know.")
    use_regex = all(step.get("use_regex", True) for step in steps if step["type"] == "ByteLevel")
    if not use_regex:
        return "none" if not digits else "gpt2-digits"
    return "gpt2-digits" if digits else "gpt2"



from convert.tokenizer_sp import (
    protobuf_fields as protobuf_fields,
)
from convert.tokenizer_sp import (
    sentencepiece_charsmap as sentencepiece_charsmap,
)
from convert.tokenizer_sp import (
    sentencepiece_options as sentencepiece_options,
)
from convert.tokenizer_sp import (
    sentencepiece_pieces as sentencepiece_pieces,
)
from convert.tokenizer_sp import (
    sentencepiece_specials as sentencepiece_specials,
)
