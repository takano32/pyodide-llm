# Encode -> decode round trips, on a synthetic vocabulary and on the real ones `make models` fetches.
import math
import os
import random
import re
import struct
import unicodedata

import pytest
from conftest import checkpoint_vocab_size, detokenize, model_file, pack_tokenizer, tiny_tokenizer
from llm import BYTE_CHARS, Tokenizer, pretokenize

TEXTS = [
    "hello world",
    "これからの流行りは、猫です",   # Japanese
    "sushi \U0001f363 and \U0001f363\U0001f363",                 # emoji, outside the vocabulary
    "\U00030EDE ಠ_ಠ",                                  # rare characters, byte fallback only
    "tabs\tand\nnewlines  and   spaces",
    "a",
    "éèê",
]


def roundtrip(tokenizer, text):
    tokens = tokenizer.encode(text)
    assert tokens, "encode produced nothing"
    return detokenize(tokenizer, tokens)


@pytest.mark.parametrize("kind", ["bpe", "unigram"])
@pytest.mark.parametrize("text", TEXTS)
def test_synthetic_roundtrip(kind, text):
    tokenizer = tiny_tokenizer(kind=kind)
    assert roundtrip(tokenizer, text) == text


@pytest.mark.parametrize("kind", ["bpe", "unigram"])
def test_nfkc_normalizes(kind):
    tokenizer = tiny_tokenizer(kind=kind, nfkc=True)
    assert roundtrip(tokenizer, "Ａ") == unicodedata.normalize("NFKC", "Ａ") == "A"


# T663: what the tokenizers library (0.23.3) makes of these, where Python's NFC and NFKC of Unicode 16 make another
UNNORMALIZED_TEXTS = {"\u089b\u17d2": ("NFC", "\u089b\u17d2"),  # (Python: U+17D2's class 9 before U+089B's 230)
                      "\u0344\u1ac3": ("NFC", "\u0308\u0301\u1ac3"),  # U+0344 is decomposed all the same
                      "x\u0e49\u1715y": ("NFC", "x\u0e49\u1715y"),
                      "\U00011935\U00011930": ("NFC", "\U00011935\U00011930"),  # (Python: U+11938)
                      "q\u0301\u0316\u1ac3\u0301\u0316": ("NFC", "q\u0316\u0301\u1ac3\u0316\u0301"),
                      "\u32ff": ("NFKC", "\u32ff"),  # ㋿ (Python: 令和)
                      "\uff21\u32ff\u337b": ("NFKC", "A\u32ff\u5e73\u6210")}  # Ａ㋿㍻


@pytest.mark.parametrize("text", UNNORMALIZED_TEXTS)
def test_the_normalizers_are_the_tokenizers_librarys(text):
    from engine.tokenizer import normalized_as_read
    form, want = UNNORMALIZED_TEXTS[text]
    assert normalized_as_read(text, form) == want
    assert unicodedata.normalize(form, text) != want  # (Python's own)
    tokenizer = tiny_tokenizer(kind="unigram", nfkc=form == "NFKC")
    tokenizer.nfc = form == "NFC"
    assert tokenizer.normalized(text) == want


# 1,112,064 code points, five texts each, for NFC and NFKC: the full suite's (tests/suite.sh full, EVERY_CODE_POINT=1)
@pytest.mark.skipif(not os.environ.get("EVERY_CODE_POINT"), reason="EVERY_CODE_POINT=1: tests/suite.sh full runs it")
@pytest.mark.parametrize("form", ["NFC", "NFKC"])
def test_every_code_point_is_normalized_as_the_tokenizers_library_does(form):
    """T663: each code point alone, between marks of the classes 230 and 220 after a letter, before two marks of
    the classes 1 and 230, and decomposed: as the real normalizer makes them. The code points a newer Python's Unicode
    has that the library's Unicode has not go into engine.tokenizer's UNNORMALIZED (one named here for a composition is
    the composite: its decomposition's first code point goes in)."""
    normalizers = pytest.importorskip("tokenizers.normalizers", reason="pip install tokenizers to check against the real one")
    from engine.tokenizer import UNNORMALIZED_UNICODE, normalized_as_read
    real = getattr(normalizers, form)()

    def placed(char):
        # (and the character's own decompositions: the first half of a composition is a code point that only the second
        # half beside it shows, as U+11935 beside U+11930)
        return f"{char}|q́{char}̖|{char}̴̀|{unicodedata.normalize('NFD', char)}|{unicodedata.normalize('NFKD', char)}|"

    codes = [code for code in range(0x110000) if not 0xD800 <= code < 0xE000]
    wrong = []
    for start in range(0, len(codes), 4096):
        chunk = "".join(placed(chr(code)) for code in codes[start:start + 4096])
        if real.normalize_str(chunk) != normalized_as_read(chunk, form):
            wrong += [code for code in codes[start:start + 4096]
                      if real.normalize_str(placed(chr(code))) != normalized_as_read(placed(chr(code)), form)] or [codes[start]]
    # (T678: a Python of another Unicode than the table's is said with the cause and what to do)
    moved = unicodedata.unidata_version != UNNORMALIZED_UNICODE
    assert not wrong, (f"{form}: {len(wrong)} code points normalized otherwise than by the tokenizers library (Python's "
                       f"Unicode {unicodedata.unidata_version}): " + ", ".join(f"U+{code:04X}" for code in wrong[:40]) +
                       (f". The table was made against Unicode {UNNORMALIZED_UNICODE}: put these into engine.tokenizer's "
                        "UNNORMALIZED and its UNNORMALIZED_UNICODE moves to this Python's" if moved else ""))


def test_byte_fallback_spells_out_unknown_characters():
    tokenizer = tiny_tokenizer(kind="bpe")
    tokens = tokenizer.encode("\U0001f363")
    # four bytes, none of which is a real piece
    assert [tokenizer.vocab[token] for token in tokens[1:]] == [b"<0xF0>", b"<0x9F>", b"<0x8D>", b"<0xA3>"]


def test_unigram_prefers_the_longest_well_scored_piece():
    tokenizer = tiny_tokenizer(kind="unigram")
    # " 流行り" scores better than " " + "流" + "行" + "り"
    assert [tokenizer.vocab[token] for token in tokenizer.encode("流行り")] == [" 流行り".encode()]


def test_scores_below_the_unmatchable_threshold_are_never_used():
    tokenizer = tiny_tokenizer(kind="unigram")
    unmatchable = {i for i, score in enumerate(tokenizer.scores) if score <= Tokenizer.UNMATCHABLE}
    tokens = tokenizer.encode("hello world")
    assert not unmatchable.intersection(tokens)


# --------------------------------------------------------------------------- the real vocabularies

def real_tokenizer(name, vocab_size, kind="bpe"):
    """A tokenizer.bin of `make models`: tiny-lm's has its sentencepiece model's map after the pieces (T216)"""
    return Tokenizer(model_file(name).read_bytes(), vocab_size, kind=kind)


@pytest.mark.parametrize("text", TEXTS)
def test_llama2_bpe_roundtrip(text):
    tokenizer = real_tokenizer("tokenizer.bin", checkpoint_vocab_size("stories15M.bin"))
    assert roundtrip(tokenizer, text) == text


@pytest.mark.parametrize("text", TEXTS)
def test_tok512_bpe_roundtrip(text):
    tokenizer = real_tokenizer("tok512.bin", checkpoint_vocab_size("stories260K.bin"))
    assert roundtrip(tokenizer, text) == text


@pytest.mark.parametrize("text", TEXTS)
def test_tiny_lm_unigram_roundtrip(text):
    tokenizer = real_tokenizer("tiny-lm.tokenizer.bin", checkpoint_vocab_size("tiny-lm.bin"), kind="unigram")
    assert roundtrip(tokenizer, text) == unicodedata.normalize("NFKC", text)


def test_llama2_bpe_matches_sentencepiece_on_a_known_sentence():
    tokenizer = real_tokenizer("tokenizer.bin", checkpoint_vocab_size("stories15M.bin"))
    # the ids llama2.c prints for this prompt (vocabulary of Llama 2)
    assert tokenizer.encode("Once upon a time") == [9038, 2501, 263, 931]


def test_special_tokens_inside_a_prompt_become_their_token():
    tokenizer = tiny_tokenizer("bpe")
    end = tokenizer.index[b"</s>"]
    tokens = tokenizer.encode("hello</s>\nworld", ("</s>",))
    assert tokens.count(end) == 1
    before, after = tokens[:tokens.index(end)], tokens[tokens.index(end) + 1:]
    assert before == tokenizer.encode("hello")
    # no dummy space after a special token: "\nworld", not " \nworld"
    assert after == tokenizer.encode("x\nworld")[len(tokenizer.encode("x")):]
    # without being told, the engine spells the same characters out
    assert end not in tokenizer.encode("hello</s>\nworld")
    assert tokenizer.encode("hello", ("</s>",)) == tokenizer.encode("hello")


def test_the_specials_are_cut_at_the_longest_written_there():
    """T509: the trie of longest_written() cuts a text where one alternation of the words, the longest first, cuts it
    (re takes the first alternative that matches), on made-up words that begin one another and texts of them"""
    from engine.tokenizer import longest_written
    rng = random.Random(509)
    for _ in range(300):
        words = list({"".join(rng.choice("<a>b|") for _ in range(rng.randint(1, 6))) for _ in range(rng.randint(1, 12))})
        longest_first = re.compile("(" + "|".join(map(re.escape, sorted(words, key=lambda word: (-len(word), word)))) + ")")
        trie = re.compile("(" + longest_written(words) + ")")
        for text in ["".join(rng.choice("<a>b|x") for _ in range(rng.randint(0, 30))) for _ in range(20)]:
            assert trie.split(text) == longest_first.split(text), (words, text)


# ---------------------------------------------------------- the definitions, on made-up vocabularies (T200)
# encode_bpe() keeps the pairs in a heap from one merge to the next (T207), and encode_unigram() tries a piece at i only as far
# as the reach of text[i:i + 2]. Both must give what the plain definitions below give (the engine's own loops before
# T200), with ties, a piece written twice, unmatchable scores, NaN and characters the vocabulary lacks. A roundtrip
# does not see a wrong segmentation (any segmentation decodes to the text), and "Once upon a time" has four tokens.

def bpe_by_definition(tokenizer, text):
    """llama2.c's encode(): the characters' tokens (their bytes where the vocabulary lacks them), then the best pair
    merged again and again, the first of equal scores, and no pair that scores -1e10 or less"""
    tokens = []
    for char in text:
        piece = char.encode("utf-8")
        if piece in tokenizer.index:
            tokens.append(tokenizer.index[piece])
        elif tokenizer.unknown is not None:
            tokens += [] if tokens[-1:] == [tokenizer.unknown] else [tokenizer.unknown]
        else:
            tokens += [tokenizer.byte_tokens[byte] for byte in piece]
    while True:
        best = (-1e10, -1, -1)
        for i in range(len(tokens) - 1):
            id = tokenizer.index.get(tokenizer.vocab[tokens[i]] + tokenizer.vocab[tokens[i + 1]])
            if id is not None and tokenizer.scores[id] > best[0]:
                best = (tokenizer.scores[id], i, id)
        if best[1] == -1:
            return tokens
        tokens[best[1]:best[1] + 2] = [best[2]]


def unigram_by_definition(tokenizer, text):
    """the segmentation of the best total score, every piece up to the longest tried at every position"""
    longest = max(len(piece.decode("utf-8", "ignore")) for piece in tokenizer.vocab)
    n = len(text)
    best, back = [0.0] + [-math.inf] * n, [None] * (n + 1)
    for i in range(n):
        if best[i] == -math.inf:
            continue
        for j in range(i + 1, min(n, i + longest) + 1):
            id = tokenizer.index.get(text[i:j].encode("utf-8"))
            if id is not None and tokenizer.scores[id] > Tokenizer.UNMATCHABLE and best[i] + tokenizer.scores[id] > best[j]:
                best[j], back[j] = best[i] + tokenizer.scores[id], (i, [id])
        if back[i + 1] is None or back[i + 1][0] != i:  # a character the vocabulary lacks
            score = best[i] + tokenizer.unknown_score
            if score > best[i + 1]:
                spelled = [tokenizer.unknown] if tokenizer.unknown is not None else \
                    [tokenizer.byte_tokens[byte] for byte in text[i].encode("utf-8")]
                best[i + 1], back[i + 1] = score, (i, spelled)
    tokens, j = [], n
    while j > 0:
        i, ids = back[j]
        tokens[:0] = [] if tokenizer.unknown is not None and ids == [tokenizer.unknown] and tokens[:1] == ids else ids
        j = i
    return tokens


def made_up(seed, kind):
    """a vocabulary of a few characters (one to four bytes) and pieces of them, with scores that tie"""
    rng = random.Random(seed)
    letters = rng.sample(["a", "b", "c", " ", "é", "日", "本", "\U0001f600"], rng.randrange(2, 7))
    scores = [0.0, -1.0, -1.0, -2.0, -3.0, -1e10, -2e10, float("nan"), float("-inf")]
    rows = [(-1e9, b"<0x%02X>" % byte) for byte in range(256)]  # byte pieces, unmatchable as the converter writes them
    rows += [(0.0, letters[0].encode("utf-8"))] + [(rng.choice(scores), ch.encode("utf-8")) for ch in letters[1:]
                                                   if rng.random() < 0.8]
    for _ in range(rng.randrange(3, 50)):
        piece = "".join(rng.choices(letters, k=rng.randrange(2, 7))).encode("utf-8")
        rows.append((rng.choice(scores) if rng.random() < 0.5 else -float(rng.randrange(6)), piece))
    rows += [(rng.choice(scores), rows[rng.randrange(256, len(rows))][1]) for _ in range(3)]  # pieces written twice
    tokenizer = Tokenizer(pack_tokenizer(rows), len(rows), kind=kind, unknown=rng.choice([None, 256]))
    return tokenizer, letters + ["x"], rng


@pytest.mark.parametrize("kind", ["bpe", "unigram"])
def test_made_up_vocabularies_follow_the_definition(kind):
    by_definition = bpe_by_definition if kind == "bpe" else unigram_by_definition
    for seed in range(300):
        tokenizer, letters, rng = made_up(seed, kind)
        encode = tokenizer.encode_bpe if kind == "bpe" else tokenizer.encode_unigram
        for _ in range(25):
            text = "".join(rng.choices(letters, k=rng.randrange(0, 30)))
            assert encode(text) == by_definition(tokenizer, text), (seed, text)



# T639.4: the byte-level BPE's merges, against the plain definition its loop was before it shared encode_bpe()'s heap

def bytebpe_by_definition(tokenizer, text):
    """Hugging Face's byte-level BPE as the engine reads it: each word of the pre-tokenizer apart, its bytes as the
    characters of the byte <-> character table, a word the vocabulary has as one token where ignore_merges is said,
    the characters it lacks left out, then the best pair merged again and again, the first of equal scores, and no
    pair that scores Tokenizer.UNMATCHABLE (-1e8) or less (the converter's -1e9 for an added token never merges)"""
    index = {}
    for i, piece in enumerate(tokenizer.vocab):
        index.setdefault(piece.decode("utf-8"), i)
    tokens = []
    for part in pretokenize(text, tokenizer.pretokenizer):
        word = "".join(BYTE_CHARS[byte] for byte in part.encode("utf-8"))
        if tokenizer.ignore_merges and word in index:
            tokens.append(index[word])
            continue
        symbols = [char for char in word if char in index]
        while True:
            best = (Tokenizer.UNMATCHABLE, -1)
            for i in range(len(symbols) - 1):
                id = index.get(symbols[i] + symbols[i + 1])
                if id is not None and tokenizer.scores[id] > best[0]:
                    best = (tokenizer.scores[id], i)
            if best[1] == -1:
                break
            symbols[best[1]:best[1] + 2] = [symbols[best[1]] + symbols[best[1] + 1]]
        tokens += [index[symbol] for symbol in symbols]
    return tokens


def made_up_bytes(seed):
    """a byte-level vocabulary of the bytes of a few characters (some of them lacking) and pieces of them, with
    scores that tie, scores between -1e10 and -1e8 (where the two loops' lines were apart), and pieces written twice"""
    rng = random.Random(seed)
    letters = rng.sample(["a", "b", "c", " ", "  ", "é", "日", "本", "\U0001f600", "1", "'s"], rng.randrange(2, 8))
    chars = sorted({BYTE_CHARS[byte] for letter in letters for byte in letter.encode("utf-8")})
    scores = [0.0, -1.0, -1.0, -2.0, -3.0, -1e9, -1e8, -1e10, float("nan"), float("-inf")]
    rows = [(rng.choice(scores), char.encode("utf-8")) for char in chars if rng.random() < 0.85]
    for _ in range(rng.randrange(3, 60)):
        piece = "".join(rng.choices(chars, k=rng.randrange(2, 7))).encode("utf-8")
        rows.append((rng.choice(scores) if rng.random() < 0.5 else -float(rng.randrange(6)), piece))
    rows += [(rng.choice(scores), rows[rng.randrange(len(rows))][1]) for _ in range(3)]  # pieces written twice
    tokenizer = Tokenizer(pack_tokenizer(rows), len(rows), kind="bytebpe", ignore_merges=rng.random() < 0.5)
    return tokenizer, letters + ["x"], rng


def test_made_up_byte_level_vocabularies_follow_the_definition():
    for seed in range(300):
        tokenizer, letters, rng = made_up_bytes(seed)
        for _ in range(25):
            text = "".join(rng.choices(letters, k=rng.randrange(0, 30)))
            assert tokenizer.encode_bytebpe(text) == bytebpe_by_definition(tokenizer, text), (seed, text)

# ------------------------------------------------------------------ a sentencepiece model's normalizer (T126, T216)
# a map as rinna's nmt_nfkc ones go (part of it): newlines, tabs, U+2581 and a few more a space, control characters
# dropped, NFKC (a two-character key: the longest one wins)
NMT_LIKE = {**{chr(code): " " for code in (0x09, 0x0A, 0x0C, 0x0D, 0x200B, 0x2581, 0x3000)},
            **{chr(code): "" for code in (0x01, 0x1F, 0x7F)}, "ｶﾞ": "ガ", "ｶ": "カ", "Ａ": "A", "ａ": "a"}


def sentencepiece(normalizer, spelled=False):
    """A sentencepiece unigram model with no byte pieces, as rinna's are, and piece 13 a word: byte + 3 for a
    newline, which is what the engine spelled one with before it read the normalizer (rinna's 13 is った).
    spelled: with a byte piece, as Llama's, Mistral's and tiny-lm's have them (256 of them there)."""
    from make_hf_fixture import field
    NORMAL, UNKNOWN, CONTROL, BYTE = 1, 2, 3, 6
    words = ["▁", "▁a", "▁b", "a", "b", "▁x", "x", "y", "z", "c", "った"]
    pieces = [("[UNK]", UNKNOWN), ("<s>", CONTROL), ("</s>", CONTROL)] + [(word, NORMAL) for word in words]
    pieces += [("<0x0A>", BYTE)] if spelled else []
    assert pieces[13][0] == "った"
    model = b"".join(field(1, field(1, text.encode()) + field(2, -1.0 - i / 10) + field(3, kind))
                     for i, (text, kind) in enumerate(pieces))
    return model + field(2, field(3, 1)) + field(3, normalizer), len(pieces)


def vocabulary(model, size):
    """tokenizer.bin as the converter writes it for a sentencepiece model, its normalizer after the pieces"""
    from llama2_convert import sentencepiece_charsmap, sentencepiece_pieces, tokenizer_bin
    return tokenizer_bin(sentencepiece_pieces(model), size, charsmap=sentencepiece_charsmap(model))


def test_an_nmt_normalizer_makes_newlines_and_tabs_spaces_and_one_space_of_many():
    """The review of T126: rinna's three models are nmt_nfkc with remove_extra_whitespaces, and a newline was
    written as token 13 (った in japanese-gpt-1b) where sentencepiece writes ▁. T216: the model's own map, in
    tokenizer.bin, says which characters go and which become a space (rinna's gpt2 small keeps control characters)."""
    from conftest import charsmap
    from llama2_convert import sentencepiece_options, sentencepiece_pieces, tokenizer_bin
    from make_hf_fixture import field
    # remove_extra_whitespaces unset: true, sentencepiece's default
    model, size = sentencepiece(field(1, b"nmt_nfkc") + field(2, charsmap(NMT_LIKE)))
    options = sentencepiece_options(model)
    assert options == {"tokenizer_kind": "unigram", "collapse": True, "unknown": 0}
    tokenizer = Tokenizer(vocabulary(model, size), size, kind="unigram", collapse=True, unknown=0)
    pieces = lambda text: [tokenizer.vocab[token].decode() for token in tokenizer.encode(text)]
    for text in ["a\nb", "a\tb", "a  b", " a\r\n\n b ", "a​b", "a\x01\nb", "a▁b", "ａ b"]:
        assert pieces(text) == [" a", " b"], text
    assert pieces("\n") == [] and pieces("x　y") == [" x", " ", "y"]
    # characters the vocabulary lacks: the unknown piece, one for a run of them, as sentencepiece writes them
    assert pieces("a\U00020BB7\U00020BB7b") == [" a", "[UNK]", "b"] and pieces("a \U00020BB7 b") == [" a", " ", "[UNK]", " b"]
    # a control character the map keeps (rinna's gpt2 small) is one the vocabulary lacks
    assert pieces("a\x02b") == [" a", "[UNK]", "b"]
    bpe = Tokenizer(vocabulary(model, size), size, kind="bpe", collapse=True, unknown=0)  # rinna's 1B is BPE
    assert [bpe.vocab[token].decode() for token in bpe.encode("a\U00020BB7\U00020BB7\nb")] == [" a", "[UNK]", " b"]
    # the longest key wins, and a character no key begins with stays
    assert tokenizer.charsmap.replaced("ｶﾞｶＡé\x01") == "ガカAé"
    before = Tokenizer(tokenizer_bin(sentencepiece_pieces(model), size), size, kind="unigram")
    assert before.charsmap is None and 13 in before.encode("a\nb"), "without the normalizer: byte + 3"


def test_the_unknown_piece_is_written_as_nothing():
    """T267: rinna's japanese-gpt2 xsmall draws its unknown piece (one in five answers). transformers' text-generation
    pipeline decodes with skip_special_tokens, and writes nothing for it (5.16.1: "富士山は、 mas" for 富士山は、 <unk>
    ▁mas; its decode()'s own default writes "<unk>", sentencepiece's " ⁇ "): the engine writes nothing either, by
    the ids, and the token after it keeps its space as the pipeline's does. A tokenizer that names no unknown piece
    (a sentencepiece model with byte pieces: the converter does not name it; a byte-level BPE's) writes every piece
    as before."""
    from llama2_convert import sentencepiece_options, sentencepiece_pieces, tokenizer_bin
    model, size = sentencepiece(b"")
    options = sentencepiece_options(model)
    assert options["unknown"] == 0
    tokenizer = Tokenizer(vocabulary(model, size), size, kind=options["tokenizer_kind"], unknown=options["unknown"])
    a, b, x = (tokenizer.index[piece.encode()] for piece in (" a", " b", "x"))
    UNK, BOS = 0, 1
    assert [tokenizer.decode(BOS, token) for token in (UNK, a)] == [b"", b"a"]
    assert detokenize(tokenizer, [a, UNK, b, UNK, UNK, x]) == "a bx"
    assert detokenize(tokenizer, [UNK, a, b]) == " a b"  # (the space comes off after the BOS alone)
    # with byte pieces no unknown piece is named, and every token is written as its piece
    spelled, size = sentencepiece(b"", spelled=True)
    assert "unknown" not in sentencepiece_options(spelled)
    plain = Tokenizer(tokenizer_bin(sentencepiece_pieces(spelled), size), size, kind="unigram")
    assert [plain.decode(BOS, token) for token in (UNK, a)] == [b"[UNK]", b"a"]
    # a byte-level BPE writes a piece "<unk>" as its text
    rows = [(0.0, b"<unk>"), (0.0, b"a"), (0.0, b"b")]  # (a and b are their own characters in the byte table)
    bytes_level = Tokenizer(pack_tokenizer(rows), len(rows), kind="bytebpe")
    assert bytes_level.unknown is None and detokenize(bytes_level, [1, 0, 2]) == "a<unk>b"


def test_an_identity_normalizer_without_collapsing_changes_nothing():
    """Llama's and Mistral's tokenizer.model: identity, no map, remove_extra_whitespaces off; tiny-lm's: nfkc, off.
    T216: a model's name says nothing: its map (none with identity) is its normalizer."""
    from conftest import charsmap
    from llama2_convert import sentencepiece_charsmap, sentencepiece_options
    from make_hf_fixture import field
    nfkc = charsmap({"Ａ": "A"})
    for normalizer, map in ((field(1, b"identity") + field(4, 0), b""), (field(1, b"nfkc") + field(2, nfkc) + field(4, 0), nfkc)):
        model, size = sentencepiece(normalizer, spelled=True)
        assert sentencepiece_options(model) == {"tokenizer_kind": "unigram"} and sentencepiece_charsmap(model) == map
        data = vocabulary(model, size)
        assert data.endswith(b"charsmap" + struct.pack("<I", len(map)) + map) if map else b"charsmap" not in data
        tokenizer = Tokenizer(data, size, kind="unigram")
        assert tokenizer.normalized("Ａ") == ("A" if map else "Ａ")


def test_u2581_in_the_text_is_a_space():
    """T216: sentencepiece writes a space as U+2581 before it looks the pieces up, so a U+2581 the text has is a space
    to it (Llama 2, tiny-lm, llm-jp); the engine spelled it as a character the vocabulary lacks. remove_extra_whitespaces
    sees spaces only, so it does not collapse U+2581 unless the normalizer made it a space first (nmt: rinna's)."""
    from conftest import charsmap
    from make_hf_fixture import field
    for normalizer, settings, first in ((field(1, b"identity") + field(4, 0), {}, False),
                                        (field(1, b"nfkc") + field(2, charsmap({"Ａ": "A"})) + field(4, 0), {}, False),
                                        (field(1, b"nmt_nfkc") + field(2, charsmap(NMT_LIKE)), {"collapse": True, "unknown": 0}, True),
                                        (field(1, b"identity"), {"collapse": True}, False)):
        model, size = sentencepiece(normalizer, spelled=True)
        data = vocabulary(model, size)
        collapsed = (lambda text: re.sub(" {2,}", " ", text).strip(" ")) if settings.get("collapse") else (lambda text: text)
        for kind in ("bpe", "unigram"):
            tokenizer = Tokenizer(data, size, kind=kind, **settings)
            plain = Tokenizer(data, size, kind=kind, **{**settings, "collapse": False})
            for text in ["a▁b", "▁a", "▁", "a▁▁b", "a ▁b", "a  ▁  b", "x▁",
                         "▁▁x▁ ▁y", " ▁ "]:
                # an nmt_ map makes U+2581 a space before the collapse; otherwise the collapse leaves it alone
                spaced = collapsed(text.replace("▁", " ")) if first else collapsed(text).replace("▁", " ")
                assert tokenizer.encode(text) == plain.encode(spaced), (settings, kind, text)
    llama = real_tokenizer("tokenizer.bin", checkpoint_vocab_size("stories15M.bin"))
    assert llama.encode("Once▁upon a▁time") == [9038, 2501, 263, 931]
    tiny = real_tokenizer("tiny-lm.tokenizer.bin", checkpoint_vocab_size("tiny-lm.bin"), kind="unigram")
    assert tiny.encode("▁日本▁語") == tiny.encode(" 日本 語")


def test_the_conversion_hands_the_normalizer_to_the_engine():
    """T72's lesson: what the file does not say reaches the engine through the conversion (the options, and the
    model's map in tokenizer.bin: T216)"""
    import json
    import struct

    import llama2_convert
    from conftest import charsmap, synthetic_weights
    from llm import Llama
    from make_hf_fixture import field
    from test_convert import hugging_face, safetensors_file

    settings, weights = synthetic_weights()
    tensors, published = hugging_face(settings, weights, True)
    file = safetensors_file(tensors)
    size = struct.unpack("<Q", file[:8])[0]
    model, pieces = sentencepiece(field(1, b"nmt_nfkc") + field(2, charsmap(NMT_LIKE)))
    model += b"".join(field(1, field(1, f"▁w{i}".encode()) + field(2, -9.0) + field(3, 1)) for i in range(settings["vocab_size"] - pieces))
    conversion = llama2_convert.Conversion(file[8:8 + size].decode(), 8 + size, json.dumps(published), model,
                                           "tokenizer.model", dtype="float32", max_seq_len=settings["seq_len"], start=8 + size)
    conversion.feed(file[8 + size:])
    conversion.finish()
    assert conversion.options["collapse"] and conversion.options["unknown"] == 0
    assert bytes(conversion.tokenizer).endswith(charsmap(NMT_LIKE))
    options = {key: value for key, value in conversion.options.items() if key != "dtype"}
    llama = Llama(bytes(conversion.checkpoint), bytes(conversion.tokenizer), **options)
    assert llama.tokenizer.encode("a\n\tb") == llama.tokenizer.encode("a b")
    # a tokenizer.bin with the map is still one of this checkpoint's vocabulary (the page's folder of llama2.c files)
    from llm import check_tokenizer
    header = struct.unpack_from("<7i", bytes(conversion.checkpoint))
    check_tokenizer(bytes(conversion.tokenizer), header)
    with pytest.raises(ValueError, match="not a llama2.c tokenizer.bin"):
        check_tokenizer(bytes(conversion.tokenizer)[:-1], header)


def test_the_maps_of_real_models_normalize_as_sentencepiece_does():
    """T216: a map sentencepiece's trainer writes (its nfkc and nmt_nfkc, the three maps of the list's models are of
    these), at every character of the BMP between two letters: the engine's text is sentencepiece's own normalize()."""
    spm = pytest.importorskip("sentencepiece", reason="pip install sentencepiece to check against the real one")
    import io

    from conftest import CORPUS
    from llama2_convert import sentencepiece_charsmap, sentencepiece_options, sentencepiece_pieces, tokenizer_bin
    texts = [f"a{chr(code)}b" for code in range(1, 0x10000) if not 0xD800 <= code < 0xE000]
    texts += ["ｶﾞｷﾞ ﾊﾟ", "①②③ ㍿ ﬁ", "ḯ ǘ Ḉ", "é̈ ậ", "～〜", "\x7f\x01a\x1f", "  前後に空白  ", "改行\nを含む\tタブ"]
    for rule in ("nfkc", "nmt_nfkc"):
        out = io.BytesIO()
        spm.SentencePieceTrainer.train(sentence_iterator=iter(CORPUS.splitlines() * 8), model_writer=out, vocab_size=300,
                                       hard_vocab_limit=False, character_coverage=1.0, normalization_rule_name=rule)
        model = out.getvalue()
        real = spm.SentencePieceProcessor(model_proto=model)
        size = real.get_piece_size()
        options = sentencepiece_options(model)
        mine = Tokenizer(tokenizer_bin(sentencepiece_pieces(model), size, charsmap=sentencepiece_charsmap(model)), size,
                         kind=options["tokenizer_kind"], **{key: value for key, value in options.items() if key != "tokenizer_kind"})
        assert mine.charsmap is not None, rule
        # sentencepiece writes the dummy prefix and every space as U+2581
        wrong = [text for text in texts if real.normalize(text) != ("▁" + mine.normalized(text)).replace(" ", "▁")]
        assert not wrong, f"{rule}: {len(wrong)} of {len(texts)} differ, as {[hex(ord(t[1])) if len(t) == 3 else t for t in wrong[:8]]}"
        sentences = [line for line in CORPUS.splitlines() if line] + texts[-8:]
        assert [mine.encode(text) for text in sentences] == [real.encode(text) for text in sentences], rule


def test_a_map_whose_offsets_take_darts_clones_long_form():
    """The review of T216: Darts-clone keeps an offset of 2^21 or more shifted right by 8, and says so with bit 9
    (DoubleArrayBuilderUnit::set_offset). The list's maps are far smaller (under 60,000 units), so no test took that
    path: this map's root has its children past 2^21 (Z -> x and Q -> y). Where sentencepiece is installed, it reads
    the same map inside a model the same way."""
    from llm import Charsmap
    B = 1 << 21
    units = [0] * (B + 768)  # sentencepiece takes whole blocks of 256 units
    units[0] = (B << 2) | 0x200  # the root's offset 0 ^ B, in the long form
    for label, below, value in ((ord("Z"), B + 256, 0), (ord("Q"), B + 512, 2)):
        child = B ^ label
        units[child] = label | 0x100 | ((child ^ below) << 10)
        units[below] = (1 << 31) | value
    array = struct.pack(f"<{len(units)}I", *units)
    blob = struct.pack("<I", len(array)) + array + b"x\0y\0"
    assert Charsmap(blob).replaced("aZQbZ") == "axybx"
    try:
        import sentencepiece as spm
    except ImportError:
        return
    from make_hf_fixture import field
    NORMAL, UNKNOWN, CONTROL = 1, 2, 3
    pieces = [("<unk>", UNKNOWN), ("<s>", CONTROL), ("</s>", CONTROL), ("▁", NORMAL), ("a", NORMAL), ("b", NORMAL),
              ("x", NORMAL), ("y", NORMAL)]
    model = b"".join(field(1, field(1, text.encode()) + field(2, -1.0 - i / 10) + field(3, kind))
                     for i, (text, kind) in enumerate(pieces))
    model += field(2, field(3, 1)) + field(3, field(1, b"nmt_nfkc") + field(2, blob))
    assert spm.SentencePieceProcessor(model_proto=model).normalize("aZQbZ") == "▁axybx"


def walked(charsmap, text):
    """Charsmap.replaced() before T222: the walk from every character, the reference of the skip"""
    data, units, out, i = text.encode("utf-8"), charsmap.units, [], 0
    offset = lambda unit: (unit >> 10) << ((unit & 0x200) >> 6)
    root, size = offset(units[0]), len(units)
    while i < len(data):
        node, longest, value = root, 0, 0
        for j in range(i, len(data)):
            node ^= data[j]
            if node >= size or units[node] & 0x800000FF != data[j]:
                break
            unit = units[node]
            node ^= offset(unit)
            if unit & 0x100:
                longest, value = j + 1 - i, units[node] & 0x7FFFFFFF
        if longest:
            out.append(charsmap.texts[value:charsmap.texts.index(b"\0", value)])
            i += longest
        else:
            length = 1 if data[i] < 0xC0 else 2 if data[i] < 0xE0 else 3 if data[i] < 0xF0 else 4
            out.append(data[i:i + length])
            i += length
    return b"".join(out).decode("utf-8")


def test_the_skip_to_where_a_key_may_begin_changes_no_text():
    """T222: replaced() walks the array only from the bytes a key may begin with and keeps the text between as it is.
    Its text is the walk's from every character, for the maps at hand: tiny-lm's (`make models`), sentencepiece's nfkc
    and nmt_nfkc (the kinds of the list's three maps: tiny-lm's and rinna's), two small ones and Darts-clone's long
    form; on every character of the BMP (and some beyond) between letters, the characters the map changes in random
    runs with letters and marks around them, and text that has no key at all."""
    from conftest import CORPUS, ROOT, charsmap
    from llm import Charsmap
    maps = {"NMT_LIKE": Charsmap(charsmap(NMT_LIKE)), "one key": Charsmap(charsmap({"Ａ": "A"}))}
    B = 1 << 21  # test_a_map_whose_offsets_take_darts_clones_long_form's map
    units = [0] * (B + 768)
    units[0] = (B << 2) | 0x200
    for label, below, value in ((ord("Z"), B + 256, 0), (ord("Q"), B + 512, 2)):
        child = B ^ label
        units[child] = label | 0x100 | ((child ^ below) << 10)
        units[below] = (1 << 31) | value
    array = struct.pack(f"<{len(units)}I", *units)
    maps["long form"] = Charsmap(struct.pack("<I", len(array)) + array + b"x\0y\0")
    if (ROOT / "tiny-lm.tokenizer.bin").exists():
        tiny = Tokenizer((ROOT / "tiny-lm.tokenizer.bin").read_bytes(), checkpoint_vocab_size("tiny-lm.bin"), kind="unigram")
        maps["tiny-lm"] = tiny.charsmap
    try:
        import io

        import sentencepiece as spm
        from llama2_convert import sentencepiece_charsmap
        for rule in ("nfkc", "nmt_nfkc"):
            out = io.BytesIO()
            spm.SentencePieceTrainer.train(sentence_iterator=iter(CORPUS.splitlines() * 8), model_writer=out, vocab_size=300,
                                           hard_vocab_limit=False, character_coverage=1.0, normalization_rule_name=rule)
            maps[rule] = Charsmap(sentencepiece_charsmap(out.getvalue()))
    except ImportError:
        pass
    characters = [chr(code) for code in [*range(1, 0xD800), *range(0xE000, 0x10000), *range(0x10000, 0x40000, 7)]]
    between = ["".join(f"a{c}b" for c in characters[at:at + 64]) for at in range(0, len(characters), 64)]
    randomly = random.Random(222)
    for name, map in maps.items():
        assert map is not None, name
        # the characters the map changes, with letters and combining marks: where keys of several characters are
        changed = [c for c in characters[:0x3400] if walked(map, c) != c]
        pool = changed + list("aAzZQ 1\n\t") + ["́", "゙", "゚", "ﾞ", "ﾟ", "ｶ", "ﾊ", "é", "日本"]
        texts = between + ["", "abc", "日本語の文。", "\U0001F600", "a" * 300, CORPUS]
        texts += ["".join(randomly.choice(pool) for _ in range(randomly.randrange(1, 24))) for _ in range(20000)]
        wrong = [text for text in texts if map.replaced(text) != walked(map, text)]
        assert not wrong, f"{name}: {len(wrong)} of {len(texts)} differ, as {wrong[:3]!r}"
        print(f"{name}: {len(texts)} texts the same, {len(changed)} characters changed")


# ---- T1353: BPE / Unigram / ByteBPE / GGUF special-token (added_tokens) atomic protection

def test_t1353_bpe_unigram_bytebpe_added_special_tokens_never_split():
    from convert.tokenizer import tokenizer_bin, tokenizer_json_pieces

    specials = ("<|im_start|>", "<|im_end|>", "<|tool_call|>", "<|tool_call_end|>")
    # 1. Byte-level BPE tokenizer.json with overlapping & tool-calling added_tokens
    vocab = {
        "<": 0, "|": 1, "i": 2, "m": 3, "_": 4, "s": 5, "t": 6, "a": 7, "r": 8, ">": 9,
        "e": 10, "n": 11, "d": 12, "o": 13, "l": 14, "c": 15, "h": 16, "u": 17, "Ġ": 18,
        "hi": 19, "<|": 20,
    }
    added = [
        {"id": 21, "content": "<|im_start|>", "special": True},
        {"id": 22, "content": "<|im_end|>", "special": True},
        {"id": 23, "content": "<|tool_call|>", "special": True},
        {"id": 24, "content": "<|tool_call_end|>", "special": True},
    ]
    bpe_json = {
        "model": {"type": "BPE", "vocab": vocab, "merges": ["h i", "< |"]},
        "added_tokens": added,
        "pre_tokenizer": {"type": "ByteLevel"},
    }
    pieces = list(tokenizer_json_pieces(bpe_json))
    for tok_entry in added:
        text, _score, matchable = pieces[tok_entry["id"]]
        assert text == tok_entry["content"]
        assert matchable is False, f"Special token {text} must not be matchable in BPE"

    tok_bpe = Tokenizer(tokenizer_bin(pieces, len(pieces), spaces=False), len(pieces), kind="bytebpe")
    prompt = "<|im_start|>hi<|tool_call|>hi<|tool_call_end|><|im_end|>"
    ids = tok_bpe.encode(prompt, specials=specials)
    assert ids[0] == 21
    assert 23 in ids and 24 in ids and ids[-1] == 22
    # Overlapping prefix must resolve to atomic <|tool_call_end|> (24), never <|tool_call|> + "_end|>"
    assert ids.count(23) == 1 and ids.count(24) == 1

    # 2. Unigram tokenizer.json with special added_tokens
    uni_vocab = [
        ["<unk>", 0.0], ["▁", -1.0], ["h", -1.0], ["i", -1.0], ["▁hi", -0.5],
        ["<|im_start|>", 0.0], ["<|im_end|>", 0.0], ["<|tool_call|>", 0.0], ["<|tool_call_end|>", 0.0],
    ]
    uni_added = [
        {"id": 5, "content": "<|im_start|>", "special": True},
        {"id": 6, "content": "<|im_end|>", "special": True},
        {"id": 7, "content": "<|tool_call|>", "special": True},
        {"id": 8, "content": "<|tool_call_end|>", "special": True},
    ]
    uni_json = {
        "model": {"type": "Unigram", "unk_id": 0, "vocab": uni_vocab},
        "added_tokens": uni_added,
    }
    uni_pieces = list(tokenizer_json_pieces(uni_json))
    for tok_entry in uni_added:
        assert uni_pieces[tok_entry["id"]][2] is False
    tok_uni = Tokenizer(tokenizer_bin(uni_pieces, len(uni_pieces), spaces=True), len(uni_pieces), kind="unigram")
    uni_ids = tok_uni.encode(prompt, specials=specials)
    assert uni_ids[0] == 5 and 7 in uni_ids and 8 in uni_ids and uni_ids[-1] == 6

    # 3. Classic BPE (SentencePiece-style) with specials
    sp_pieces = [
        ("<unk>", 0.0, False), ("▁", -1.0, True), ("h", -1.0, True), ("i", -1.0, True), ("▁hi", -0.5, True),
        ("<|im_start|>", 0.0, False), ("<|im_end|>", 0.0, False), ("<|tool_call|>", 0.0, False), ("<|tool_call_end|>", 0.0, False),
    ]
    tok_sp = Tokenizer(tokenizer_bin(sp_pieces, len(sp_pieces), spaces=True), len(sp_pieces), kind="bpe")
    sp_ids = tok_sp.encode(prompt, specials=specials)
    assert sp_ids[0] == 5 and 7 in sp_ids and 8 in sp_ids and sp_ids[-1] == 6

    # 4. T3117: WordPiece tokenizer.json protects special added_tokens as non-matchable
    wp_json = {
        "model": {"type": "WordPiece", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "[CLS]": 1, "hi": 2}},
        "added_tokens": [{"id": 1, "content": "[CLS]", "special": True}],
    }
    wp_pieces = list(tokenizer_json_pieces(wp_json))
    assert wp_pieces[0][2] is False and wp_pieces[1][2] is False and wp_pieces[2][2] is True
    tok_wp = Tokenizer(tokenizer_bin(wp_pieces, len(wp_pieces), spaces=False), len(wp_pieces), kind="wordpiece", pretokenizer="bert", unknown=0)
    assert tok_wp.encode("[CLS] hi", specials=("[CLS]",)) == [1, 2]


def test_t1353_gguf_tokenizer_protects_control_special_tokens():
    from convert.gguf_tokenizer import gguf_tokenizer

    tokens = ["<unk>", "<s>", "</s>", "h", "i", "hi", "<", "|", "<|", "<|assistant|>", "<|end|>"]
    # GGUF token types: 1=NORMAL, 2=UNKNOWN, 3=CONTROL
    token_types = [2, 3, 3, 1, 1, 1, 1, 1, 1, 3, 3]
    meta = {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "gpt2",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": ["h i", "< |"],
        "tokenizer.ggml.token_type": token_types,
    }
    data, options, _config, specials, added = gguf_tokenizer(meta, len(tokens))
    assert "<|assistant|>" in specials and "<|end|>" in specials
    assert added == []
    tok = Tokenizer(data, len(tokens), kind=options["tokenizer_kind"])
    ids = tok.encode("<|assistant|>hi<|end|>", specials=tuple(specials))
    assert ids[0] == 9 and ids[-1] == 10
    assert ids.count(9) == 1 and ids.count(10) == 1


def _make_byte_fallback_tokenizer(kind: str):
    """Build a synthetic Tokenizer of the given kind containing full 256 byte-fallback tokens."""
    from convert.tokenizer import tokenizer_bin
    from engine.pretokenize import BYTE_CHARS

    pieces = [("<unk>", 0.0, False), ("<s>", 0.0, False), ("</s>", 0.0, False)]
    if kind == "bytebpe":
        pieces.extend((BYTE_CHARS[b], -float(b + 1), True) for b in range(256))
        data = tokenizer_bin(pieces, len(pieces), spaces=False)
        return Tokenizer(data, len(pieces), kind="bytebpe", pretokenizer="gpt2")
    if kind == "plamo":
        pieces.extend((f"<0x{b:02X}>", -float(b + 1), True) for b in range(256))
        data = tokenizer_bin(pieces, len(pieces), spaces=False)
        return Tokenizer(data, len(pieces), kind="plamo")
    # bpe / unigram (SentencePiece-style <0xXX> byte fallback)
    pieces.extend((f"<0x{b:02X}>", -float(b + 1), True) for b in range(256))
    data = tokenizer_bin(pieces, len(pieces), spaces=True)
    return Tokenizer(data, len(pieces), kind=kind)


def test_t1354_multibyte_utf8_streaming_decode_zero_fffd_all_kinds():
    """T1354: multi-byte Japanese kanji, 4-byte emoji, ZWJ emoji, combining chars split across
    single-byte fallback tokens must never emit U+FFFD during streaming decode in any tokenizer kind."""
    samples = [
        "漢字テスト日本語",
        "🚀😀🎉𠮷",
        "👨‍👩‍👧‍👦🇯🇵",
        "がéà̧",
        "Mix: 東京🗼2026年 (が) 👨‍👩‍👧‍👦 OK!",
    ]
    for kind in ("bpe", "unigram", "bytebpe", "plamo"):
        tok = _make_byte_fallback_tokenizer(kind)
        for sample in samples:
            raw_bytes = sample.encode("utf-8")
            # Every single UTF-8 byte becomes its own byte-fallback token (ID = 3 + byte_val)
            token_ids = [3 + b for b in raw_bytes]
            chunks = list(tok.decode_stream(token_ids, bos=1))
            for ch in chunks:
                assert "\ufffd" not in ch, f"U+FFFD in chunk for kind={kind}: {ch!r}"
            assert "".join(chunks) == sample, f"Mismatch for kind={kind}: {''.join(chunks)!r} != {sample!r}"


def test_t1354_partial_multibyte_split_boundaries_and_eof_resilience():
    """T1354: arbitrary multi-byte split boundaries (1+3, 2+2, 3+1) emit zero U+FFFD;
    genuinely truncated invalid UTF-8 at EOF flushes U+FFFD cleanly without raising."""
    from convert.tokenizer import tokenizer_bin
    from engine.pretokenize import BYTE_CHARS

    # Construct ByteBPE tokens splitting 4-byte 🚀 (F0 9F 9A 80) into 2+2 and 1+3 chunks
    rocket = "🚀".encode()
    kanji = "漢".encode()
    p_2a = "".join(BYTE_CHARS[b] for b in rocket[:2])
    p_2b = "".join(BYTE_CHARS[b] for b in rocket[2:])
    p_1a = BYTE_CHARS[rocket[0]]
    p_3b = "".join(BYTE_CHARS[b] for b in rocket[1:])
    k_1 = BYTE_CHARS[kanji[0]]
    k_2 = "".join(BYTE_CHARS[b] for b in kanji[1:])
    pieces = [
        ("<unk>", 0.0, False), ("<s>", 0.0, False), ("</s>", 0.0, False),
        (p_2a, -1.0, True), (p_2b, -2.0, True), (p_1a, -3.0, True), (p_3b, -4.0, True),
        (k_1, -5.0, True), (k_2, -6.0, True),
    ]
    data = tokenizer_bin(pieces, len(pieces), spaces=False)
    tok = Tokenizer(data, len(pieces), kind="bytebpe", pretokenizer="gpt2")

    # 2+2 split, 1+3 split, and 1+2 kanji split
    chunks = list(tok.decode_stream([3, 4, 5, 6, 7, 8], bos=1))
    assert all("\ufffd" not in c for c in chunks)
    assert "".join(chunks) == "🚀🚀漢"

    # Truncated UTF-8 sequence at EOF (only first 2 bytes of 🚀) flushes U+FFFD at EOF without crashing
    eof_chunks = list(tok.decode_stream([3], bos=1))
    assert "".join(eof_chunks) == "\ufffd"
