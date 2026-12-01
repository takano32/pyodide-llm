# convert/tokenizer_sp.py (T774): SentencePiece protobuf readers split from convert/tokenizer.py.
# The tokenizer's conversion: tokenizer.json (Unigram, byte-level BPE, a sentencepiece BPE model written out) and
# sentencepiece models to tokenizer.bin and the options the engine needs.
import struct

UNMATCHABLE = -1e9  # control, unknown and byte pieces must never match user text: llm.py skips such scores



def protobuf_fields(data):
    """Yield (field number, value) of one protobuf message; nested messages come back as bytes."""
    i = 0

    def varint():
        nonlocal i
        value = shift = 0
        while True:
            byte = data[i]
            i += 1
            value |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                return value

    while i < len(data):
        key = varint()
        field, wire_type = key >> 3, key & 7
        if wire_type == 0:
            yield field, varint()
        elif wire_type == 1:
            yield field, data[i:i + 8]
            i += 8
        elif wire_type == 2:
            size = varint()
            yield field, data[i:i + size]
            i += size
        elif wire_type == 5:
            yield field, data[i:i + 4]
            i += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")


def sentencepiece_pieces(model):
    """(text, score, matchable) of a sentencepiece model (spiece.model, tokenizer.model), given as bytes."""
    NORMAL, USER_DEFINED = 1, 4
    for field, value in protobuf_fields(model):
        if field == 1:  # ModelProto.pieces
            piece = dict(protobuf_fields(value))
            score = struct.unpack("<f", piece[2])[0] if 2 in piece else 0.0
            yield piece.get(1, b"").decode("utf-8"), score, piece.get(3, NORMAL) in (NORMAL, USER_DEFINED)


def sentencepiece_specials(model):
    """The control pieces of a sentencepiece model (<s>, </s>, sarashina's <|user|>): the special tokens a chat
    template writes between the turns. The engine's search of the vocabulary never finds them, so a template read
    from the model (T127) needs them named; without, "</s>" became four tokens of text."""
    CONTROL = 3
    specials = []
    for field, value in protobuf_fields(model):
        if field == 1:
            piece = dict(protobuf_fields(value))
            if piece.get(3) == CONTROL and piece.get(1):
                specials.append(piece[1].decode("utf-8"))
    return specials


def sentencepiece_charsmap(model):
    """A sentencepiece model's normalizer: its normalizer_spec's precompiled_charsmap (T216), b"" for none (identity:
    Llama's, Mistral's)."""
    for field, value in protobuf_fields(model):
        if field == 3:  # normalizer_spec
            return bytes(dict(protobuf_fields(value)).get(2, b""))
    return b""


def sentencepiece_options(model):
    """Llama(tokenizer_kind=, collapse=, unknown=) from the pieces and the trainer and normalizer specs of a
    sentencepiece model. Its normalizer is its own map, in tokenizer.bin (sentencepiece_charsmap, T216).

    prefixed (T400): "never" where the normalizer adds no dummy prefix (add_dummy_prefix false: sarashina2.2's and
    CAT-Translate's), as T257 says it of a Gemma's: no "▁" before the first text either.
    collapse: remove_extra_whitespaces, runs of spaces made one and the ends trimmed. Said only where on: rinna's
    models are nmt_nfkc with it (and no byte pieces to spell a newline with), Llama's and Mistral's identity without
    it, tiny-lm's nfkc without it (the review of T126). unknown: the id of the unknown piece, for a model without byte
    pieces (rinna's): a character the vocabulary lacks is that piece, as in sentencepiece, and not bytes spelled with
    whatever pieces happen to be at byte + 3."""
    UNIGRAM, BPE = 1, 2
    UNKNOWN, BYTE = 2, 6
    kind, collapse, dummy = UNIGRAM, True, True  # sentencepiece's own defaults
    unknown, spelled, index = None, False, 0
    for field, value in protobuf_fields(model):
        if field == 1:  # a piece: its type
            piece_type = dict(protobuf_fields(value)).get(3, 1)
            unknown = index if piece_type == UNKNOWN and unknown is None else unknown
            spelled |= piece_type == BYTE
            index += 1
        elif field == 2:  # trainer_spec.model_type
            kind = dict(protobuf_fields(value)).get(3, UNIGRAM)
        elif field == 3:  # normalizer_spec: its add_dummy_prefix and remove_extra_whitespaces
            spec = dict(protobuf_fields(value))
            dummy, collapse = bool(spec.get(3, 1)), bool(spec.get(4, 1))
    if kind not in (UNIGRAM, BPE):
        raise ValueError("This sentencepiece model is neither unigram nor BPE.")
    return {"tokenizer_kind": "unigram" if kind == UNIGRAM else "bpe", **({"collapse": True} if collapse else {}),
            **({"unknown": unknown} if unknown is not None and not spelled else {}), **({} if dummy else {"prefixed": "never"})}
