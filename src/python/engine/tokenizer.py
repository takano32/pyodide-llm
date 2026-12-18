# engine/tokenizer.py: BPE / Unigram / SentencePiece tokenizer (T706: pre-tokenization & normalization split to engine/pretokenize.py).
import codecs
import heapq
import math
import re
from collections.abc import Callable
from typing import Any, NamedTuple

from engine.pretokenize import (  # noqa: F401
    BOS,
    BYTE_CHARS,
    CHAR_BYTES,
    CHAR_CLASSES,
    CHARSMAP,
    CONTRACTED,
    DIGITS,
    GPT4O_CLASSES,
    GPT4O_LETTERS,
    KANJI_KANA,
    MAX_TOKEN_BYTES,
    MAX_VOCAB_SIZE,
    MIXED_STAGES,
    PATTERNS,
    PLAMO_CONTROL,
    PLAMO_CUT,
    PLAMO_SPECIAL,
    PLAMO_UNKNOWN,
    PRETOKENIZER_REGISTRY,
    SETTINGS,
    SPACES,
    SPARK_CLASSES,
    STAGED,
    STAGES,
    SUPPORTED_PRETOKENIZERS,
    TEKKEN_CLASSES,
    THREES,
    UNNORMALIZED,
    UNNORMALIZED_UNICODE,
    WHITE_SPACE,
    CharClasses,
    Charsmap,
    GptFourClasses,
    SparkClasses,
    TekkenClasses,
    Unreplaced,
    byte_chars,
    charsmap_after,
    isolated,
    letter,
    longest_written,
    mark,
    normalized_as_read,
    number,
    pieces_of,
    plamo_breaks,
    pretokenize,
    replacements,
    strippings,
)
from engine.proxy import plain

_SINGLE_BYTE: tuple[bytes, ...] = tuple(bytes((b,)) for b in range(256))


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
# T1380: Shared score written by converter for non-matchable pieces (strictly between UNMERGED=-1e10 and UNMATCHABLE=-1e8)
UNMATCHABLE_WRITE_SCORE = -1e9


def normalize_piece_spaces(text: str, spaces: bool) -> bytes:
    """T1380: Shared SentencePiece U+2581 -> ASCII space normalization + UTF-8 encoding."""
    return (text.replace("\u2581", " ") if spaces else text).encode("utf-8")


class Tokenizer:
    """llama2.c's tokenizer.bin: sentencepiece pieces with their scores.

    kind="bpe" merges the best-scoring adjacent pair, like llama2.c (Llama 2 vocabulary; and a sentencepiece BPE model
    written out as a tokenizer.json, whose converter writes minus the rank of a piece's merge as its score: T257);
    kind="unigram" picks the segmentation with the best total score (sentencepiece unigram models);
    kind="bytebpe" is Hugging Face's byte-level BPE (GPT-2, SmolLM2, Qwen). It merges by the rank of the merge
    that makes the piece, which is the same loop as "bpe" (merged()) because the converter writes minus the rank as
    the score; only it does not merge a pair into a piece that scores UNMATCHABLE or less. Its vocabulary is written
    in the byte <-> character table above, so the pieces are plain text.
    """

    UNMATCHABLE = -1e8  # scripts/convert_hf.py gives control and byte pieces a score below this
    # llama2.c's line: "bpe" merges a pair that scores above it (an unmatchable piece's -1e9 too). Not UNMATCHABLE
    # (T509): a sentencepiece model's own normal pieces may score -1e9 (a Mistral vocabulary's runs of spaces), and
    # sentencepiece merges them
    UNMERGED = -1e10

    def __init__(self, data, vocab_size, kind="bpe", nfkc=False, nfc=False, pretokenizer="gpt2", ignore_merges=False,
                 collapse=False, unknown=None, lowercase=False, prefixed=False, spaced=False, breaks=None, replaced=None,
                 stripped=None, continuing_subword_prefix="##", max_input_chars_per_word=100):
        if kind not in TOKENIZER_KINDS:
            raise ValueError(f"Unsupported tokenizer kind: {kind!r} (the engine reads {', '.join(TOKENIZER_KINDS)})")
        # T639.4: what the kind does, from its row of TOKENIZER_KINDS, taken apart once (encode() and decode() read it)
        self.kind, (self.encoding, self.decoding, self.prefixes, self.spaces, made, self.literally) = kind, TOKENIZER_KINDS[kind]
        self.nfkc, self.nfc, self.pretokenizer = nfkc, nfc, pretokenizer
        # T265: the text is made lower case before anything else (rinna's japanese-gpt2: tokenizer_config.json's
        # do_lower_case, with a vocabulary that has no capital Latin letter, each of which was <unk> without it)
        self.lowercase = lowercase
        # T308: sentencepiece's dummy prefix stands before the text after a special token too, not only before the
        # first text. "every": before every such stretch (a tokenizer.json whose normalizer begins each with "▁":
        # llm-jp-4's). "wanting": before every one that does not begin with a space already (a Metaspace that always
        # prepends, which is what transformers makes of a legacy Llama tokenizer: zephyr's, EuroLLM's). False: none
        # besides the first. T257: "never": not before the first either (a Gemma's sentencepiece model has no dummy
        # prefix), and decode() takes no space off the beginning of what was written
        if prefixed not in (False, "every", "wanting", "never"):
            raise ValueError(f"Unsupported prefixed: {prefixed!r} (the stretches of text the dummy prefix stands before: every, wanting or never)")
        self.prefixed = prefixed
        # T400 (3): a Metaspace pre-tokenizer (a tokenizer.json's) puts no "▁" before the first text either where that
        # text begins with a space already (the space is its "▁"); sentencepiece itself puts it there whatever the text
        # begins with (a tokenizer.model's, the engine's way where spaced is not said)
        self.spaced = spaced
        # T649.1: where a "plamo" tokenizer cuts a text before its search, besides the <|plamo:…|> it writes: around a
        # run of so many spaces or more ({"spaces": n}) and of one character so many times or more ({"repeats": n}),
        # tokenizer_config.json's break_around_consecutive_spaces_threshold and break_around_repeated_chars_threshold
        # (T649.3: a dict of the page's options, a JsProxy in Pyodide: unwrapped as every other one, engine/proxy.py)
        self.breaks = plamo_breaks(plain(breaks) or {})
        self.cuts = {}  # cut()'s, of the specials it was asked for (a few)
        self.contained = {}  # containing()'s (T668), of the characters it was asked for
        # T617: strings the model reads in place of others, written in every text encode() is given before anything
        # else, and turned back in what it writes (Unreplaced, which generate() makes where there are any): rinna's
        # japanese-gpt-neox instruction models read "<NL>" for a newline, which their vocabulary has not
        self.replaced = replacements(replaced)
        # T258: the specials that take in the whitespace on their right and on their left, as the real tokenizers'
        # added tokens with rstrip and lstrip do (Phi-3's <|user|>, <|end|> and <|assistant|> eat the newline the
        # template writes after them): strippings()
        self.right, self.left = strippings(stripped)
        # (and the pieces of those on the right, for the token a text follows: as cut() spells a special)
        self.right_pieces = frozenset(normalize_piece_spaces(s, self.spaces) for s in self.right)
        self.collapse = collapse  # a sentencepiece model's remove_extra_whitespaces: see normalized()
        # a sentencepiece model without byte pieces (rinna's) writes a character it lacks as its unknown piece, a run
        # of them as one; the others spell it in bytes
        self.unknown = unknown
        self.ignore_merges = ignore_merges
        self.continuing_subword_prefix = continuing_subword_prefix
        self.max_input_chars_per_word = max_input_chars_per_word
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size <= 0 or vocab_size > MAX_VOCAB_SIZE:
            raise ValueError(f"Invalid vocab_size {vocab_size!r}: must be between 1 and {MAX_VOCAB_SIZE}.")
        self.vocab, self.scores, offset = [], [], 4
        for _, (score, piece, offset) in zip(range(vocab_size), pieces_of(data), strict=False):  # noqa: B007
            self.vocab.append(piece)
            self.scores.append(score)
        if len(self.vocab) != vocab_size:
            raise ValueError(f"This tokenizer.bin holds {len(self.vocab)} whole pieces, not the {vocab_size} of the vocabulary.")
        # T216: the sentencepiece model's own normalizer, where the converter put it after the pieces
        charsmap, _ = charsmap_after(data, offset)
        self.charsmap = None if charsmap is None else Charsmap(charsmap)
        # first occurrence wins, like list.index() in llama2.py
        self.index = {}
        for i, piece in enumerate(self.vocab):
            self.index.setdefault(piece, i)
        # raw byte tokens look like b"<0x0A>"; they spell out whatever the vocabulary lacks
        self.byte_tokens = [self.index.get(b"<0x%02X>" % byte, byte + 3) for byte in range(256)]
        self.text_index, self.pieces, self.reach = {}, {}, {}
        self._decoded_bytes: dict[int, bytes] = {}
        if made:
            made(self)
        self.unknown_score = min(score for score in self.scores if score > self.UNMATCHABLE) - 10.0

    def encode(self, text, specials=(), after=None, literal=False):
        """specials: pieces such as "</s>" that stand for their token wherever they are written (a chat template
        puts them between the turns). As plain text they would be spelled out letter by letter. after (T258): the
        token the text follows (the BOS the engine begins with), which takes in the whitespace the text begins with
        where it is a special that strips on its right. literal (T665): no control piece written in the text stands
        for its token, where the kind's own search would take it (PLaMo's reads <|plamo:tag|> as its token whether it
        is named a special or not): what a person typed, put between the specials of a format piece by piece
        (engine/pfml.py). A kind whose row has no such reading (literally None) refuses it, as do specials with it."""
        if literal and (self.literally is None or specials):
            raise ValueError(f"A {self.kind} tokenizer reads no text literally" if self.literally is None
                             else "A text read literally has no specials.")
        if _SURROGATE_RE.search(text):
            text = _SURROGATE_RE.sub("\ufffd", text)
        encoding = self.literally if literal else self.encoding
        tokens, first = [], True
        for said, read in self.replaced:
            text = text.replace(said, read)
        pattern, pieces = self.cut(tuple(specials)) if specials else (None, {})
        parts = pattern.split(text) if pattern is not None else [text]
        if self.right or self.left:
            parts = self.stripped(parts, after)
        for part in parts:
            if part in pieces:
                tokens.append(self.index[pieces[part]])
            elif part and (part := self.normalized(part)):
                # sentencepiece's dummy prefix: the model saw every text start with a space (but not the text after a
                # special token, unless its tokenizer puts one there as well: prefixed, T308; and a model without the
                # prefix saw none, T257). A byte-level vocabulary has none: it spells the space as a character
                if self.prefixes and self.prefixed != "never" and ((first and not (self.spaced and part.startswith(" "))) or self.prefixed == "every"
                                                                   or (self.prefixed and not part.startswith(" "))):
                    part = " " + part
                assert encoding is not None
                tokens += encoding(self, part)
            first = False
        return tokens

    def encode_batch(self, texts, specials=(), after=None, literal=False):
        """T1228: encode a batch of texts while compiling specials once and minimizing intermediate copies."""
        if literal and (self.literally is None or specials):
            raise ValueError(
                f"A {self.kind} tokenizer reads no text literally"
                if self.literally is None
                else "A text read literally has no specials."
            )
        spec_tuple = tuple(specials) if specials else ()
        if spec_tuple:
            self.cut(spec_tuple)
        return [self.encode(text, specials=spec_tuple, after=after, literal=literal) for text in texts]

    def stripped(self, parts, after):
        """T258: the parts of a text cut at its specials (text, special, text, …), with the whitespace taken off the
        text after a special that strips on its right and before one that strips on its left, as the real tokenizers
        take it into the added token. after: the token in front of the text (see encode())."""
        parts = list(parts)
        if after is not None and 0 <= after < len(self.vocab) and self.vocab[after] in self.right_pieces:
            parts[0] = parts[0].lstrip(WHITE_SPACE)
        for i in range(1, len(parts), 2):
            if parts[i] in self.right:
                parts[i + 1] = parts[i + 1].lstrip(WHITE_SPACE)
            if parts[i] in self.left:
                parts[i - 1] = parts[i - 1].rstrip(WHITE_SPACE)
        return parts

    def cut(self, specials):
        """(the pattern that cuts a text at these specials, {a special: its piece as the vocabulary spells it}), made
        once for a tuple of them (T257: a Gemma 3 has 6,406 added tokens, and writing the pattern out for each text
        took 2 ms). Where several begin at a place, the longest is taken (longest_written()), whatever their order. A
        sentencepiece vocabulary's pieces spell U+2581 as a space (the converter's tokenizer_bin()), a special's
        among them (a Gemma 3's runs of U+2581)."""
        if specials not in self.cuts:
            spelled = (lambda special: special.replace("\u2581", " ")) if self.spaces else (lambda special: special)
            if len(self.cuts) >= 16:  # (a run asks for its model's specials and for each mark of a thought, a few tuples)
                self.cuts.clear()
            non_empty = tuple(
                _SURROGATE_RE.sub("\ufffd", special) if _SURROGATE_RE.search(special) else special
                for special in specials
                if special
            )
            if not non_empty:
                self.cuts[specials] = (None, {})
            else:
                self.cuts[specials] = (
                    re.compile("(" + longest_written(non_empty) + ")"),
                    {special: spelled(special).encode("utf-8") for special in non_empty},
                )
        return self.cuts[specials]

    def containing(self, characters):
        """T668: the tokens whose text holds one of these characters (a tuple of them; DRY's sequence breakers), as
        llama.cpp reads them: each token decoded alone, a special as its text, a byte token as its byte. Once for a
        tuple: the whole vocabulary is walked."""
        if characters not in self.contained:
            if len(self.contained) >= 16:
                self.contained.clear()
            wanted = [character.encode("utf-8") for character in characters]
            held = frozenset()
            if wanted:
                # (each token decoded once, not once for a character: with the four of the default that was four
                # times the 0.4 s of a 107,520-piece vocabulary, native)
                spelled = (self.decode(None, token) for token in range(len(self.vocab)))
                held = frozenset(token for token, text in enumerate(spelled) if any(character in text for character in wanted))
            self.contained[characters] = held
        return self.contained[characters]

    def normalized(self, text):
        """The text as the model's normalizer makes it: a sentencepiece model's own map (charsmap, T216: nmt_nfkc makes
        tabs, newlines and a few more characters a space, and drops or keeps the other control characters, as each
        model's map says), NFKC or NFC (a tokenizer.json's), and collapse: sentencepiece's remove_extra_whitespaces,
        runs of spaces one and none at either end. Without them a newline was spelled with byte + 3 in a vocabulary
        with no byte pieces: rinna's った (the review of T126). lowercase (T265) comes first, as transformers' slow
        tokenizers lower the text before sentencepiece sees it."""
        if self.lowercase:
            text = text.lower()
        if self.charsmap:
            text = self.charsmap.replaced(text)
        if self.nfkc:
            text = normalized_as_read(text, "NFKC")
        if self.nfc:
            text = normalized_as_read(text, "NFC")
        if self.collapse:
            text = re.sub(" {2,}", " ", text).strip(" ")
        if self.spaces:
            # sentencepiece writes a space as U+2581, so one written in the text is a space too (after the collapse,
            # which sees spaces only; an nmt_ map made it one before). The pieces here spell it " " (T216)
            text = text.replace("\u2581", " ")
        return text

    def encode_bpe(self, text):
        # First encode every individual character; a character the vocabulary lacks becomes its UTF-8 bytes
        tokens = []
        for char in text:
            piece = char.encode("utf-8")
            if piece in self.index:
                tokens.append(self.index[piece])
            elif self.unknown is not None:
                tokens += [] if tokens[-1:] == [self.unknown] else [self.unknown]  # a run of them is one
            else:
                tokens.extend(self.byte_tokens[byte] for byte in piece)
        return self.merged(tokens, [self.vocab[token] for token in tokens], self.index, self.UNMERGED)

    def merged(self, tokens, pieces, index, floor):
        """The tokens with the best consecutive pair merged each iteration, according to the scores in vocab_scores
        (the first of equal scores), as long as a pair scores above floor. pieces: the tokens' pieces as index spells
        them (bytes for "bpe", the byte-level BPE's text for "bytebpe": T639.4, which merged in a loop of its own
        that looked at every pair after each merge)."""
        # The pairs wait in a heap by (minus the score, where the pair's left piece began), so the best and
        # the first of equal ones comes out first; a merge pushes the two pairs next to it, and the pairs it ended
        # are left in the heap and passed over when they come out (stamp: a piece's stamp changes when it merges).
        # T200 had the scores in a list and took the best with max() and index(): 0.17 s for 1000 tokens (T207).
        # The pieces are a list linked by after and before, the first one never goes (a merge keeps the left piece).
        count = len(tokens)
        after, before, stamp, waiting = list(range(1, count + 1)), list(range(-1, count - 1)), [0] * count, []

        def pair(k, m):
            """the pieces k and m joined, if they merge: (minus the score, k, m, their stamps, the token)"""
            id = index.get(pieces[k] + pieces[m])
            if id is not None and self.scores[id] > floor:
                return -self.scores[id], k, m, stamp[k], stamp[m], id

        waiting.extend(joined for k in range(count - 1) if (joined := pair(k, k + 1)))
        heapq.heapify(waiting)
        while waiting:
            _, k, m, stamp_k, stamp_m, id = heapq.heappop(waiting)
            if stamp[k] != stamp_k or stamp[m] != stamp_m:
                continue  # a merge has changed one of the two since
            tokens[k], pieces[k] = id, pieces[k] + pieces[m]
            stamp[k] += 1
            stamp[m] += 1
            after[k] = after[m]
            if after[k] < count:
                before[after[k]] = k
            for left, right in ((before[k], k), (k, after[k])):  # the pairs with the merged piece
                if left >= 0 and right < count and (joined := pair(left, right)):
                    heapq.heappush(waiting, joined)
        merged, k = [], 0
        while k < count:
            merged.append(tokens[k])
            k = after[k]
        return merged

    def encode_bytebpe(self, text):
        # ByteLevel(add_prefix_space=True) prepends a space when the text does not start with one.
        if self.spaced and text and not text.startswith(" "):
            text = " " + text
        # The pre-tokenizer keeps merges inside a word: the pieces never cross from a word into the next.
        tokens = []
        for part in pretokenize(text, self.pretokenizer):
            word = part.encode("utf-8").decode("latin-1").translate(BYTE_CHARS)  # each byte as its character
            if self.ignore_merges and word in self.text_index:
                # Llama 3: a piece the vocabulary has is that one token, whatever the merges would make of it
                tokens.append(self.text_index[word])
                continue
            # a byte the vocabulary lacks (SmolLM2 has no piece for 21 of them: 0x04, 0xF1, ...) is left out, and its
            # neighbours may then merge, as Hugging Face's BPE does without byte_fallback or an unk_token (T215)
            symbols = [char for char in word if char in self.text_index]
            tokens += self.merged([self.text_index[symbol] for symbol in symbols], symbols, self.text_index,
                                  self.UNMATCHABLE)
        return tokens

    def text_pieces(self):
        """byte-level pieces are text, and the merging works on that text rather than on bytes"""
        for i, piece in enumerate(self.vocab):
            self.text_index.setdefault(piece.decode("utf-8", "replace"), i)

    def unigram_pieces(self):
        """the Viterbi search's pieces as text, each the token index finds for it (the first of equal pieces), those
        it can match only, and how long such a piece that begins with two given characters can be (T200)"""
        for piece, i in self.index.items():
            try:
                text = piece.decode("utf-8")
            except UnicodeDecodeError:
                continue  # no text encodes to it
            if self.scores[i] > self.UNMATCHABLE:
                self.pieces[text] = i
                if len(text) > 1 and self.reach.get(text[:2], 0) < len(text):
                    self.reach[text[:2]] = len(text)

    def encode_unigram(self, text):
        # Viterbi: best[j] is the best total score of any segmentation of text[:j]. The pieces that begin at i are
        # no longer than the reach of text[i:i + 2] (one character where no longer piece begins with those two) (T200)
        n, pieces, scores, reach = len(text), self.pieces, self.scores, self.reach
        best = [0.0] + [-math.inf] * n
        back: list[tuple[int, int | tuple[int, ...]] | None] = [None] * (n + 1)
        for i in range(n):
            here = best[i]
            if here == -math.inf:
                continue
            for j in range(i + 1, min(n, i + reach.get(text[i:i + 2], 1)) + 1):
                id = pieces.get(text[i:j])
                if id is not None and here + scores[id] > best[j]:
                    best[j], back[j] = here + scores[id], (i, id)
            # a character the vocabulary lacks becomes its UTF-8 bytes, at a penalty
            prev = back[i + 1]
            if prev is None or prev[0] != i:
                score = best[i] + self.unknown_score
                if score > best[i + 1]:
                    spelled: int | tuple[int, ...] = (
                        self.unknown
                        if self.unknown is not None
                        else tuple(self.byte_tokens[byte] for byte in text[i].encode("utf-8"))
                    )
                    best[i + 1], back[i + 1] = score, (i, spelled)
        # T1228: build reversed in O(N) then reverse once instead of O(N^2) tokens[:0] copies
        rev_tokens: list[int] = []
        j = len(text)
        unk = self.unknown
        while j > 0:
            step = back[j]
            assert step is not None
            i, ids = step
            if isinstance(ids, int):
                if unk is None or ids != unk or not rev_tokens or rev_tokens[-1] != unk:
                    rev_tokens.append(ids)
            else:
                rev_tokens.extend(reversed(ids))
            j = i
        rev_tokens.reverse()
        return rev_tokens

    def plamo_pieces(self):
        """T649.1: the unigram search's pieces (unigram_pieces()), and each token's score as PLaMo's search adds it up:
        an integer, round(score * 1e4) (the scores are written with four decimals at most, and float32 holds them to
        less than half of that last decimal: the converter checks)"""
        self.unigram_pieces()
        self.points = [round(score * 1e4) for score in self.scores]
        # T665: and the pieces a literal text is searched with: those but the control pieces, each of which has
        # PLAMO_CONTROL in it (the 59 of PLaMo 3's tokenizer.jsonl: <|plamo:tag|> ..., and <|plamo:begin_,
        # <|plamo:end_ and :plamo|>, which its search finds in a text as any piece; none of its others has "plamo")
        self.literal_pieces = {text: id for text, id in self.pieces.items() if not PLAMO_CONTROL.search(text)}

    def encode_plamo(self, text, pieces=None):
        """T649.1: PLaMo's own tokenizer (tokenization_plamo.py's, which this takes the form of; none of its lines):
        the text is cut around every <|plamo:…|> written in it, and then around the runs breaks says, and each stretch
        between two cuts is searched alone (PLaMo writes U+EE00 at the cuts, a piece of score 0 that it then leaves
        out: one written in the text is left out too). The search is a Viterbi of the integer scores (points) made from
        the end of the stretch: at each place, the pieces that begin there are tried from the longest down, and one is
        taken only where it is strictly better, so of equal totals the longest first piece wins (unigram's search,
        made from the beginning, takes the longest last piece instead). A character no piece begins with costs
        PLAMO_UNKNOWN, whatever it is, and is spelled in the bytes of its UTF-8."""
        text = PLAMO_SPECIAL.sub(PLAMO_CUT + r"\1" + PLAMO_CUT, text)
        if self.breaks is not None:
            text = self.breaks.sub(PLAMO_CUT + r"\1" + PLAMO_CUT, text)
        tokens = []
        for stretch in text.split(PLAMO_CUT):
            tokens += self.plamo_search(stretch, self.pieces if pieces is None else pieces)
        return tokens

    def encode_plamo_literally(self, text):
        """T665: the text as encode_plamo() reads it, cut at the same places, but searched without the control pieces
        (literal_pieces): a <|plamo:tag|> written in it is its characters, as one PLaMo has no piece of (<|plamo:x|>)
        is in PLaMo's own tokenizer, and so is a <|plamo:begin_"""
        return self.encode_plamo(text, self.literal_pieces)

    def plamo_search(self, text, pieces):
        n, points, reach = len(text), self.points, self.reach
        cost = [0] * (n + 1)
        taken: list[tuple[int, int | None] | None] = [None] * n  # the least cost from a place to the end, and (length, token) there
        for i in range(n - 1, -1, -1):
            best, take = None, None
            for j in range(min(n, i + reach.get(text[i:i + 2], 1)), i, -1):
                id = pieces.get(text[i:j])
                if id is not None and (best is None or cost[j] - points[id] < best):
                    best, take = cost[j] - points[id], (j - i, id)
            if best is None or cost[i + 1] + PLAMO_UNKNOWN < best:
                best, take = cost[i + 1] + PLAMO_UNKNOWN, (1, None)
            cost[i], taken[i] = best, take
        tokens, i = [], 0
        while i < n:
            step = taken[i]
            assert step is not None
            length, id = step
            tokens += [id] if id is not None else [self.byte_tokens[byte] for byte in text[i].encode("utf-8")]
            i += length
        return tokens

    def byte_trie_pieces(self):
        """T3096: Build a raw byte trie (nested dict mapping byte -> child dict, key -1 -> token_id)
        for matchable pieces in insertion order (first occurrence wins)."""
        trie: dict[int, Any] = {}
        for piece, i in self.index.items():
            if self.scores[i] <= self.UNMATCHABLE or not piece:
                continue
            node = trie
            for b in piece:
                nxt = node.get(b)
                if nxt is None:
                    nxt = {}
                    node[b] = nxt
                node = nxt
            node.setdefault(-1, i)
        self._byte_trie = trie

    def encode_rwkv(self, text):
        """T3096: RWKV greedy longest-match Trie tokenization over UTF-8 bytes."""
        raw = text.encode("utf-8")
        trie = getattr(self, "_byte_trie", None)
        if trie is None:
            self.byte_trie_pieces()
            trie = self._byte_trie
        n = len(raw)
        tokens: list[int] = []
        i = 0
        while i < n:
            node = trie
            last_id = None
            last_end = i
            j = i
            while j < n:
                nxt = node.get(raw[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                tid = node.get(-1)
                if tid is not None:
                    last_id = tid
                    last_end = j
            if last_id is not None:
                tokens.append(last_id)
                i = last_end
            else:
                tokens.append(self.unknown if self.unknown is not None else self.byte_tokens[raw[i]])
                i += 1
        return tokens

    def encode_plamo2(self, text):
        """T3096: PLaMo2 Byte-Trie Viterbi tokenization over UTF-8 bytes (maximizes total piece score)."""
        raw = text.encode("utf-8")
        trie = getattr(self, "_byte_trie", None)
        if trie is None:
            self.byte_trie_pieces()
            trie = self._byte_trie
        n = len(raw)
        if n == 0:
            return []
        scores = self.scores
        best = [0.0] * (n + 1)
        taken: list[tuple[int, int] | None] = [None] * n
        for i in range(n - 1, -1, -1):
            node = trie
            cur_best = -math.inf
            cur_take: tuple[int, int] | None = None
            j = i
            while j < n:
                nxt = node.get(raw[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                tid = node.get(-1)
                if tid is not None:
                    cand = best[j] + scores[tid]
                    if cand > cur_best:
                        cur_best = cand
                        cur_take = (j, tid)
            fb_score = best[i + 1] + self.unknown_score
            if cur_take is None or fb_score > cur_best:
                fb_id = self.unknown if self.unknown is not None else self.byte_tokens[raw[i]]
                cur_best = fb_score
                cur_take = (i + 1, fb_id)
            best[i] = cur_best
            taken[i] = cur_take
        tokens: list[int] = []
        i = 0
        while i < n:
            step = taken[i]
            assert step is not None
            next_i, tid = step
            tokens.append(tid)
            i = next_i
        return tokens

    def decode(self, prev_token, token, bos=1):
        # T267: the unknown piece (a model's without byte pieces: rinna's) is written as nothing, as transformers'
        # text-generation pipeline writes it (decode()'s skip_special_tokens, True there). The token is still the
        # model's: in the history, the counts and the next token's decoding (no dummy prefix comes off after it)
        if token == self.unknown:
            return b""
        return self.decoding(self, prev_token, token, bos)

    def decode_stream(self, tokens, bos=1):
        """T1354: incrementally decode a token stream to UTF-8 strings without emitting U+FFFD on split
        multi-byte sequences across byte-fallback tokens; flushes any trailing bytes at EOF."""
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        prev = bos
        for token in tokens:
            chunk = decoder.decode(self.decode(prev, token, bos))
            prev = token
            if chunk:
                yield chunk
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail

    def decode_batch(self, tokens, bos=1):
        """T1228: bulk-decode a token sequence into a UTF-8 string in a single byte join pass."""
        pieces: list[bytes] = []
        prev = bos
        unk = self.unknown
        decoding = self.decoding
        for token in tokens:
            if token != unk:
                piece = decoding(self, prev, token, bos)
                if piece:
                    pieces.append(piece)
            prev = token
        return b"".join(pieces).decode("utf-8", errors="replace")

    def decode_safe(self, tokens, bos=1, *, keep_whitespace=True):
        """T1378: Decode tokens and strip NUL / unsafe control characters."""
        return sanitize_decoded_text(self.decode_batch(tokens, bos=bos), keep_whitespace=keep_whitespace)

    def decode_bytes(self, prev_token, token, bos):
        # back through the byte <-> character table; a piece that is not written in it (an added token such as
        # <|im_end|>) is its own text
        cached = self._decoded_bytes.get(token)
        if cached is not None:
            return cached
        piece = self.vocab[token]
        text = piece.decode("utf-8", "replace")
        decoded = bytes(CHAR_BYTES[char] for char in text) if all(char in CHAR_BYTES for char in text) else piece
        self._decoded_bytes[token] = decoded
        return decoded

    def encode_wordpiece(self, text):
        """WordPiece greedy longest-match encoding (BERT / E5 / MPNet)."""
        tokens = []
        unk = self.unknown
        prefix = self.continuing_subword_prefix
        max_chars = self.max_input_chars_per_word
        for word in pretokenize(text, self.pretokenizer):
            if len(word) > max_chars:
                if unk is not None:
                    tokens.append(unk)
                continue
            start, sub_tokens, is_bad = 0, [], False
            while start < len(word):
                end, cur_id = len(word), None
                while start < end:
                    substr = word[start:end] if start == 0 else prefix + word[start:end]
                    idx = self.index.get(substr.encode("utf-8"))
                    if idx is not None and self.scores[idx] > self.UNMATCHABLE:
                        cur_id = idx
                        break
                    end -= 1
                if cur_id is None:
                    is_bad = True
                    break
                sub_tokens.append(cur_id)
                start = end
            if is_bad:
                if unk is not None:
                    tokens.append(unk)
            else:
                tokens.extend(sub_tokens)
        return tokens

    def decode_wordpiece(self, prev_token, token, bos):
        piece = self.vocab[token]
        prefix = self.continuing_subword_prefix.encode("utf-8")
        if prefix and piece.startswith(prefix):
            return piece[len(prefix):]
        if prev_token is not None and prev_token != bos:
            return b" " + piece
        return piece

    def encode_wordlevel(self, text):
        """WordLevel direct dictionary lookup encoding."""
        tokens = []
        unk = self.unknown
        for word in pretokenize(text, self.pretokenizer):
            idx = self.index.get(word.encode("utf-8"))
            if idx is not None and self.scores[idx] > self.UNMATCHABLE:
                tokens.append(idx)
            elif unk is not None:
                tokens.append(unk)
        return tokens

    def decode_wordlevel(self, prev_token, token, bos):
        piece = self.vocab[token]
        if prev_token is not None and prev_token != bos:
            return b" " + piece
        return piece

    def decode_pieces(self, prev_token, token, bos):
        piece = self.vocab[token]
        # Following the first token, sentencepiece decoder strips the leading whitespace (the dummy prefix)
        if self.prefixes and prev_token == bos and piece.startswith(b" ") and self.prefixed != "never":
            piece = piece[1:]
        # Some tokens designate raw bytes, and look like b"<0x0A>"
        if len(piece) == 6 and piece.startswith(b"<0x") and piece.endswith(b">"):
            piece = _SINGLE_BYTE[int(piece[3:5], 16)]
        return piece


class Kind(NamedTuple):
    """T639.4: one of the Tokenizer's kinds, which it takes apart once when it is made"""
    encode: Callable  # (tokenizer, a stretch of normalized text) -> its tokens
    decode: Callable  # (tokenizer, the token before, the token, bos) -> the token's bytes
    prefixes: bool  # sentencepiece's dummy prefix may stand before a stretch of text (prefixed and spaced say where)
    spaces: bool  # U+2581 is a space, in the text and in a special's spelling: the pieces spell it " " (T216)
    made: Callable | None  # (tokenizer) makes the kind's own index of the pieces, once
    # T665: (tokenizer, a stretch) -> its tokens with no control piece matched (encode()'s literal), or None: the kind
    # has no such reading (a PLaMo format's literal text is the only one asked for)
    literally: Callable | None = None


# the kinds a tokenizer.bin is read as (the converter's tokenizer_kind): a kind that is added is a row here and the
# Tokenizer's methods it names
TOKENIZER_KINDS = {
    "bpe": Kind(Tokenizer.encode_bpe, Tokenizer.decode_pieces, True, True, None),
    "unigram": Kind(Tokenizer.encode_unigram, Tokenizer.decode_pieces, True, True, Tokenizer.unigram_pieces),
    "bytebpe": Kind(Tokenizer.encode_bytebpe, Tokenizer.decode_bytes, False, False, Tokenizer.text_pieces),
    # T649.1: PLaMo's tokenizer.jsonl (the converter's plamo()): no dummy prefix, a space is a space
    "plamo": Kind(Tokenizer.encode_plamo, Tokenizer.decode_pieces, False, False, Tokenizer.plamo_pieces,
                  Tokenizer.encode_plamo_literally),
    # T3096: RWKV greedy longest-match byte Trie and PLaMo2 Byte-Trie Viterbi
    "rwkv": Kind(Tokenizer.encode_rwkv, Tokenizer.decode_pieces, False, False, Tokenizer.byte_trie_pieces),
    "plamo2": Kind(Tokenizer.encode_plamo2, Tokenizer.decode_pieces, False, False, Tokenizer.byte_trie_pieces),
    # T3117: WordPiece (BERT/E5/MPNet) and WordLevel tokenizers
    "wordpiece": Kind(Tokenizer.encode_wordpiece, Tokenizer.decode_wordpiece, False, False, None),
    "wordlevel": Kind(Tokenizer.encode_wordlevel, Tokenizer.decode_wordlevel, False, False, None)}


_ANSI_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_CTRL_KEEP_WS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_CTRL_ALL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def sanitize_decoded_text(text: str, *, keep_whitespace: bool = True) -> str:
    """T1378: Strip NUL, ANSI escape sequences, and unsafe C0/C1 control characters from decoded output."""
    cleaned = _ANSI_CSI_RE.sub("", text)
    pattern = _CTRL_KEEP_WS_RE if keep_whitespace else _CTRL_ALL_RE
    return pattern.sub("", cleaned)


def sanitize_for_log(text: str, max_chars: int = 256) -> str:
    """T1378: Escape all control chars and ANSI sequences for safe diagnostic/console log output."""
    limit = max(1, int(max_chars))
    escaped = _CTRL_ALL_RE.sub(lambda m: f"\\x{ord(m.group(0)):02x}", text)
    if len(escaped) > limit:
        return escaped[: max(1, limit - 3)] + "..."
    return escaped

__all__ = [
    "Kind",
    "SUPPORTED_PRETOKENIZERS",
    "TOKENIZER_KINDS",
    "Tokenizer",
    "UNMATCHABLE_WRITE_SCORE",
    "normalize_piece_spaces",
    "sanitize_decoded_text",
    "sanitize_for_log",
]
