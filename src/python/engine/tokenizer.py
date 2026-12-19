# engine/tokenizer.py: BPE / Unigram / SentencePiece tokenizer (T706: pre-tokenization & normalization split to engine/pretokenize.py;
# T3161.1.3: DP/trie/BPE/WordPiece algorithms & sanitization split to engine/tokenizer_algorithms.py).
import codecs
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple, TypeVar, cast

from engine.pretokenize import (
    BOS as BOS,
)
from engine.pretokenize import (
    BYTE_CHARS as BYTE_CHARS,
)
from engine.pretokenize import (
    CHAR_BYTES as CHAR_BYTES,
)
from engine.pretokenize import (
    CHAR_CLASSES as CHAR_CLASSES,
)
from engine.pretokenize import (
    CHARSMAP as CHARSMAP,
)
from engine.pretokenize import (
    CONTRACTED as CONTRACTED,
)
from engine.pretokenize import (
    DIGITS as DIGITS,
)
from engine.pretokenize import (
    GPT4O_CLASSES as GPT4O_CLASSES,
)
from engine.pretokenize import (
    GPT4O_LETTERS as GPT4O_LETTERS,
)
from engine.pretokenize import (
    KANJI_KANA as KANJI_KANA,
)
from engine.pretokenize import (
    MAX_TOKEN_BYTES as MAX_TOKEN_BYTES,
)
from engine.pretokenize import (
    MAX_VOCAB_SIZE as MAX_VOCAB_SIZE,
)
from engine.pretokenize import (
    MIXED_STAGES as MIXED_STAGES,
)
from engine.pretokenize import (
    PATTERNS as PATTERNS,
)
from engine.pretokenize import (
    PLAMO_CONTROL as PLAMO_CONTROL,
)
from engine.pretokenize import (
    PLAMO_CUT as PLAMO_CUT,
)
from engine.pretokenize import (
    PLAMO_SPECIAL as PLAMO_SPECIAL,
)
from engine.pretokenize import (
    PLAMO_UNKNOWN as PLAMO_UNKNOWN,
)
from engine.pretokenize import (
    PRETOKENIZER_REGISTRY as PRETOKENIZER_REGISTRY,
)
from engine.pretokenize import (
    SETTINGS as SETTINGS,
)
from engine.pretokenize import (
    SPACES as SPACES,
)
from engine.pretokenize import (
    SPARK_CLASSES as SPARK_CLASSES,
)
from engine.pretokenize import (
    STAGED as STAGED,
)
from engine.pretokenize import (
    STAGES as STAGES,
)
from engine.pretokenize import (
    SUPPORTED_PRETOKENIZERS as SUPPORTED_PRETOKENIZERS,
)
from engine.pretokenize import (
    TEKKEN_CLASSES as TEKKEN_CLASSES,
)
from engine.pretokenize import (
    THREES as THREES,
)
from engine.pretokenize import (
    UNNORMALIZED as UNNORMALIZED,
)
from engine.pretokenize import (
    UNNORMALIZED_UNICODE as UNNORMALIZED_UNICODE,
)
from engine.pretokenize import (
    WHITE_SPACE as WHITE_SPACE,
)
from engine.pretokenize import (
    CharClasses as CharClasses,
)
from engine.pretokenize import (
    Charsmap as Charsmap,
)
from engine.pretokenize import (
    GptFourClasses as GptFourClasses,
)
from engine.pretokenize import (
    SparkClasses as SparkClasses,
)
from engine.pretokenize import (
    TekkenClasses as TekkenClasses,
)
from engine.pretokenize import (
    Unreplaced as Unreplaced,
)
from engine.pretokenize import (
    byte_chars as byte_chars,
)
from engine.pretokenize import (
    charsmap_after as charsmap_after,
)
from engine.pretokenize import (
    isolated as isolated,
)
from engine.pretokenize import (
    letter as letter,
)
from engine.pretokenize import (
    longest_written as longest_written,
)
from engine.pretokenize import (
    mark as mark,
)
from engine.pretokenize import (
    normalized_as_read as normalized_as_read,
)
from engine.pretokenize import (
    number as number,
)
from engine.pretokenize import (
    pieces_of as pieces_of,
)
from engine.pretokenize import (
    plamo_breaks as plamo_breaks,
)
from engine.pretokenize import (
    pretokenize as pretokenize,
)
from engine.pretokenize import (
    replacements as replacements,
)
from engine.pretokenize import (
    strippings as strippings,
)
from engine.proxy import plain
from engine.tokenizer_algorithms import (
    build_byte_trie,
    encode_plamo2_dp,
    encode_rwkv_trie,
    encode_unigram_dp,
    encode_wordlevel_words,
    encode_wordpiece_words,
    merge_bpe_tokens,
    plamo_dp_search,
)
from engine.tokenizer_algorithms import (
    normalize_piece_spaces as normalize_piece_spaces,
)
from engine.tokenizer_algorithms import (
    sanitize_decoded_text as sanitize_decoded_text,
)
from engine.tokenizer_algorithms import (
    sanitize_for_log as sanitize_for_log,
)

_PieceT = TypeVar("_PieceT", bytes, str)

_SINGLE_BYTE: tuple[bytes, ...] = tuple(bytes((b,)) for b in range(256))


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
# T1380: Shared score written by converter for non-matchable pieces (strictly between UNMERGED=-1e10 and UNMATCHABLE=-1e8)
UNMATCHABLE_WRITE_SCORE = -1e9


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
    UNMERGED = -1e10

    points: list[int]
    literal_pieces: dict[str, int]
    _byte_trie: dict[int, Any]

    def __init__(
        self,
        data: bytes | bytearray | memoryview,
        vocab_size: int,
        kind: str = "bpe",
        nfkc: bool = False,
        nfc: bool = False,
        pretokenizer: str = "gpt2",
        ignore_merges: bool = False,
        collapse: bool = False,
        unknown: int | None = None,
        lowercase: bool = False,
        prefixed: bool | str = False,
        spaced: bool = False,
        breaks: Any = None,
        replaced: Any = None,
        stripped: Any = None,
        continuing_subword_prefix: str = "##",
        max_input_chars_per_word: int = 100,
    ) -> None:
        if kind not in TOKENIZER_KINDS:
            raise ValueError(f"Unsupported tokenizer kind: {kind!r} (the engine reads {', '.join(TOKENIZER_KINDS)})")
        self.kind, (self.encoding, self.decoding, self.prefixes, self.spaces, made, self.literally) = kind, TOKENIZER_KINDS[kind]
        self.nfkc, self.nfc, self.pretokenizer = nfkc, nfc, pretokenizer
        self.lowercase = lowercase
        if prefixed not in (False, "every", "wanting", "never"):
            raise ValueError(f"Unsupported prefixed: {prefixed!r} (the stretches of text the dummy prefix stands before: every, wanting or never)")
        self.prefixed = prefixed
        self.spaced = spaced
        self.breaks = plamo_breaks(plain(breaks) or {})
        self.cuts: dict[tuple[str, ...], tuple[re.Pattern[str] | None, dict[str, bytes]]] = {}
        self.contained: dict[tuple[str, ...], frozenset[int]] = {}
        self.replaced = replacements(replaced)
        self.right, self.left = strippings(stripped)
        self.right_pieces = frozenset(normalize_piece_spaces(s, self.spaces) for s in self.right)
        self.collapse = collapse
        self.unknown = unknown
        self.ignore_merges = ignore_merges
        self.continuing_subword_prefix = continuing_subword_prefix
        self.max_input_chars_per_word = max_input_chars_per_word
        vocab_obj: object = cast(object, vocab_size)
        if not isinstance(vocab_obj, int) or isinstance(vocab_obj, bool) or vocab_obj <= 0 or vocab_obj > MAX_VOCAB_SIZE:
            raise ValueError(f"Invalid vocab_size {vocab_size!r}: must be between 1 and {MAX_VOCAB_SIZE}.")
        self.vocab: list[bytes] = []
        self.scores: list[float] = []
        offset = 4
        for _, (score, piece, next_offset) in zip(range(vocab_size), pieces_of(data), strict=False):
            self.vocab.append(piece)
            self.scores.append(score)
            offset = next_offset
        if len(self.vocab) != vocab_size:
            raise ValueError(f"This tokenizer.bin holds {len(self.vocab)} whole pieces, not the {vocab_size} of the vocabulary.")
        charsmap, _ = charsmap_after(data, offset)
        self.charsmap = None if charsmap is None else Charsmap(charsmap)
        self.index: dict[bytes, int] = {}
        for i, piece in enumerate(self.vocab):
            self.index.setdefault(piece, i)
        self.byte_tokens = [self.index.get(b"<0x%02X>" % byte, byte + 3) for byte in range(256)]
        self.text_index: dict[str, int] = {}
        self.pieces: dict[str, int] = {}
        self.reach: dict[str, int] = {}
        self._decoded_bytes: dict[int, bytes] = {}
        if made:
            made(self)
        self.unknown_score = min(score for score in self.scores if score > self.UNMATCHABLE) - 10.0

    def encode(
        self,
        text: str,
        specials: Iterable[str] = (),
        after: int | None = None,
        literal: bool = False,
    ) -> list[int]:
        """Encode ``text`` into token IDs, handling specials, stripping, normalization, and literal mode."""
        if literal and (self.literally is None or specials):
            raise ValueError(f"A {self.kind} tokenizer reads no text literally" if self.literally is None
                             else "A text read literally has no specials.")
        if _SURROGATE_RE.search(text):
            text = _SURROGATE_RE.sub("\ufffd", text)
        encoding = self.literally if literal else self.encoding
        tokens: list[int] = []
        first = True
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
                if self.prefixes and self.prefixed != "never" and ((first and not (self.spaced and part.startswith(" "))) or self.prefixed == "every"
                                                                   or (self.prefixed and not part.startswith(" "))):
                    part = " " + part
                if encoding is None:
                    raise RuntimeError("Tokenizer encoding function is not initialized")
                tokens += encoding(self, part)
            first = False
        return tokens

    def encode_batch(
        self,
        texts: Iterable[str],
        specials: Iterable[str] = (),
        after: int | None = None,
        literal: bool = False,
    ) -> list[list[int]]:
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

    def stripped(self, parts: Sequence[str], after: int | None) -> list[str]:
        """T258: strip whitespace adjacent to specials configured with rstrip/lstrip."""
        out = list(parts)
        if after is not None and 0 <= after < len(self.vocab) and self.vocab[after] in self.right_pieces:
            out[0] = out[0].lstrip(WHITE_SPACE)
        for i in range(1, len(out), 2):
            if out[i] in self.right:
                out[i + 1] = out[i + 1].lstrip(WHITE_SPACE)
            if out[i] in self.left:
                out[i - 1] = out[i - 1].rstrip(WHITE_SPACE)
        return out

    def cut(self, specials: tuple[str, ...]) -> tuple[re.Pattern[str] | None, dict[str, bytes]]:
        """Compile and cache the regex splitting text at ``specials`` (longest match wins)."""
        if specials not in self.cuts:
            spelled: Callable[[str], str] = (lambda special: special.replace("\u2581", " ")) if self.spaces else (lambda special: special)
            if len(self.cuts) >= 16:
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

    def containing(self, characters: tuple[str, ...]) -> frozenset[int]:
        """T668: return tokens whose decoded text contains any character in ``characters``."""
        if characters not in self.contained:
            if len(self.contained) >= 16:
                self.contained.clear()
            wanted = [character.encode("utf-8") for character in characters]
            held: frozenset[int] = frozenset()
            if wanted:
                spelled = (self.decode(None, token) for token in range(len(self.vocab)))
                held = frozenset(token for token, text in enumerate(spelled) if any(character in text for character in wanted))
            self.contained[characters] = held
        return self.contained[characters]

    def normalized(self, text: str) -> str:
        """Apply lowercase, SentencePiece charsmap, NFKC/NFC, whitespace collapse, and U+2581 mapping."""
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
            text = text.replace("\u2581", " ")
        return text

    def encode_bpe(self, text: str) -> list[int]:
        tokens: list[int] = []
        for char in text:
            piece = char.encode("utf-8")
            if piece in self.index:
                tokens.append(self.index[piece])
            elif self.unknown is not None:
                tokens += [] if tokens[-1:] == [self.unknown] else [self.unknown]
            else:
                tokens.extend(self.byte_tokens[byte] for byte in piece)
        return self.merged(tokens, [self.vocab[token] for token in tokens], self.index, self.UNMERGED)

    def merged(
        self,
        tokens: list[int],
        pieces: list[_PieceT],
        index: Mapping[_PieceT, int],
        floor: float,
    ) -> list[int]:
        """Merge consecutive token pairs with the highest score above ``floor``."""
        return merge_bpe_tokens(tokens, pieces, index, self.scores, floor)

    def encode_bytebpe(self, text: str) -> list[int]:
        if self.spaced and text and not text.startswith(" "):
            text = " " + text
        tokens: list[int] = []
        for part in pretokenize(text, self.pretokenizer):
            word = part.encode("utf-8").decode("latin-1").translate(BYTE_CHARS)
            if self.ignore_merges and word in self.text_index:
                tokens.append(self.text_index[word])
                continue
            symbols = [char for char in word if char in self.text_index]
            tokens += self.merged([self.text_index[symbol] for symbol in symbols], symbols, self.text_index, self.UNMATCHABLE)
        return tokens

    def text_pieces(self) -> None:
        """Build the text index for byte-level BPE pieces."""
        for i, piece in enumerate(self.vocab):
            self.text_index.setdefault(piece.decode("utf-8", "replace"), i)

    def unigram_pieces(self) -> None:
        """Build matchable text pieces and 2-char reach table for Unigram Viterbi."""
        for piece, i in self.index.items():
            try:
                text = piece.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if self.scores[i] > self.UNMATCHABLE:
                self.pieces[text] = i
                if len(text) > 1 and self.reach.get(text[:2], 0) < len(text):
                    self.reach[text[:2]] = len(text)

    def encode_unigram(self, text: str) -> list[int]:
        return encode_unigram_dp(
            text, self.pieces, self.scores, self.reach, self.unknown, self.unknown_score, self.byte_tokens
        )

    def plamo_pieces(self) -> None:
        """T649.1: prepare Unigram pieces, integer points, and literal-mode pieces for PLaMo."""
        self.unigram_pieces()
        self.points = [round(score * 1e4) for score in self.scores]
        self.literal_pieces = {text: tid for text, tid in self.pieces.items() if not PLAMO_CONTROL.search(text)}

    def encode_plamo(self, text: str, pieces: Mapping[str, int] | None = None) -> list[int]:
        """T649.1: PLaMo tokenization splitting around control tags and break runs."""
        text = PLAMO_SPECIAL.sub(PLAMO_CUT + r"\1" + PLAMO_CUT, text)
        if self.breaks is not None:
            text = self.breaks.sub(PLAMO_CUT + r"\1" + PLAMO_CUT, text)
        tokens: list[int] = []
        for stretch in text.split(PLAMO_CUT):
            tokens += self.plamo_search(stretch, self.pieces if pieces is None else pieces)
        return tokens

    def encode_plamo_literally(self, text: str) -> list[int]:
        """T665: PLaMo tokenization without matching control pieces."""
        return self.encode_plamo(text, self.literal_pieces)

    def plamo_search(self, text: str, pieces: Mapping[str, int]) -> list[int]:
        return plamo_dp_search(text, pieces, self.points, self.reach, self.byte_tokens)

    def byte_trie_pieces(self) -> None:
        """T3096: Build a raw byte trie for matchable pieces in insertion order."""
        self._byte_trie = build_byte_trie(self.index, self.scores, self.UNMATCHABLE)

    def encode_rwkv(self, text: str) -> list[int]:
        """T3096: RWKV greedy longest-match Trie tokenization over UTF-8 bytes."""
        trie: dict[int, Any] | None = getattr(self, "_byte_trie", None)
        if trie is None:
            self.byte_trie_pieces()
            trie = self._byte_trie
        return encode_rwkv_trie(text.encode("utf-8"), trie, self.unknown, self.byte_tokens)

    def encode_plamo2(self, text: str) -> list[int]:
        """T3096: PLaMo2 Byte-Trie Viterbi tokenization over UTF-8 bytes."""
        trie: dict[int, Any] | None = getattr(self, "_byte_trie", None)
        if trie is None:
            self.byte_trie_pieces()
            trie = self._byte_trie
        return encode_plamo2_dp(
            text.encode("utf-8"), trie, self.scores, self.unknown, self.unknown_score, self.byte_tokens
        )

    def decode(self, prev_token: int | None, token: int, bos: int = 1) -> bytes:
        if token == self.unknown:
            return b""
        return self.decoding(self, prev_token, token, bos)

    def decode_stream(self, tokens: Iterable[int], bos: int = 1) -> Iterator[str]:
        """T1354: incrementally decode a token stream to UTF-8 strings."""
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        prev: int | None = bos
        for token in tokens:
            chunk = decoder.decode(self.decode(prev, token, bos))
            prev = token
            if chunk:
                yield chunk
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail

    def decode_batch(self, tokens: Iterable[int], bos: int = 1) -> str:
        """T1228: bulk-decode a token sequence into a UTF-8 string in a single byte join pass."""
        pieces: list[bytes] = []
        prev: int | None = bos
        unk = self.unknown
        decoding = self.decoding
        for token in tokens:
            if token != unk:
                piece = decoding(self, prev, token, bos)
                if piece:
                    pieces.append(piece)
            prev = token
        return b"".join(pieces).decode("utf-8", errors="replace")

    def decode_safe(self, tokens: Iterable[int], bos: int = 1, *, keep_whitespace: bool = True) -> str:
        """T1378: Decode tokens and strip NUL / unsafe control characters."""
        return sanitize_decoded_text(self.decode_batch(tokens, bos=bos), keep_whitespace=keep_whitespace)

    def decode_bytes(self, prev_token: int | None, token: int, bos: int) -> bytes:
        cached = self._decoded_bytes.get(token)
        if cached is not None:
            return cached
        piece = self.vocab[token]
        text = piece.decode("utf-8", "replace")
        decoded = bytes(CHAR_BYTES[char] for char in text) if all(char in CHAR_BYTES for char in text) else piece
        self._decoded_bytes[token] = decoded
        return decoded

    def encode_wordpiece(self, text: str) -> list[int]:
        """WordPiece greedy longest-match encoding (BERT / E5 / MPNet)."""
        return encode_wordpiece_words(
            text,
            self.pretokenizer,
            self.index,
            self.scores,
            self.UNMATCHABLE,
            self.unknown,
            self.continuing_subword_prefix,
            self.max_input_chars_per_word,
        )

    def decode_wordpiece(self, prev_token: int | None, token: int, bos: int) -> bytes:
        piece = self.vocab[token]
        prefix = self.continuing_subword_prefix.encode("utf-8")
        if prefix and piece.startswith(prefix):
            return piece[len(prefix) :]
        if prev_token is not None and prev_token != bos:
            return b" " + piece
        return piece

    def encode_wordlevel(self, text: str) -> list[int]:
        """WordLevel direct dictionary lookup encoding."""
        return encode_wordlevel_words(text, self.pretokenizer, self.index, self.scores, self.UNMATCHABLE, self.unknown)

    def decode_wordlevel(self, prev_token: int | None, token: int, bos: int) -> bytes:
        piece = self.vocab[token]
        if prev_token is not None and prev_token != bos:
            return b" " + piece
        return piece

    def decode_pieces(self, prev_token: int | None, token: int, bos: int) -> bytes:
        piece = self.vocab[token]
        if self.prefixes and prev_token == bos and piece.startswith(b" ") and self.prefixed != "never":
            piece = piece[1:]
        if len(piece) == 6 and piece.startswith(b"<0x") and piece.endswith(b">"):
            piece = _SINGLE_BYTE[int(piece[3:5], 16)]
        return piece


class Kind(NamedTuple):
    """T639.4: one of the Tokenizer's kinds, which it takes apart once when it is made."""

    encode: Callable[[Tokenizer, str], list[int]]
    decode: Callable[[Tokenizer, int | None, int, int], bytes]
    prefixes: bool
    spaces: bool
    made: Callable[[Tokenizer], None] | None
    literally: Callable[[Tokenizer, str], list[int]] | None = None


TOKENIZER_KINDS: dict[str, Kind] = {
    "bpe": Kind(Tokenizer.encode_bpe, Tokenizer.decode_pieces, True, True, None),
    "unigram": Kind(Tokenizer.encode_unigram, Tokenizer.decode_pieces, True, True, Tokenizer.unigram_pieces),
    "bytebpe": Kind(Tokenizer.encode_bytebpe, Tokenizer.decode_bytes, False, False, Tokenizer.text_pieces),
    "plamo": Kind(Tokenizer.encode_plamo, Tokenizer.decode_pieces, False, False, Tokenizer.plamo_pieces,
                  Tokenizer.encode_plamo_literally),
    "rwkv": Kind(Tokenizer.encode_rwkv, Tokenizer.decode_pieces, False, False, Tokenizer.byte_trie_pieces),
    "plamo2": Kind(Tokenizer.encode_plamo2, Tokenizer.decode_pieces, False, False, Tokenizer.byte_trie_pieces),
    "wordpiece": Kind(Tokenizer.encode_wordpiece, Tokenizer.decode_wordpiece, False, False, None),
    "wordlevel": Kind(Tokenizer.encode_wordlevel, Tokenizer.decode_wordlevel, False, False, None),
}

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
