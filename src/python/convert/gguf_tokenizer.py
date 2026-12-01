# convert/gguf_tokenizer.py (T774): GGUF tokenizer extraction split from convert/gguf.py.
# GGUF as a source (T74): the header's metadata and tensor table shown as a safetensors-like header, what llama.cpp
# wrote differently put back, and the checks against the original's config.json. What a family's GGUF is called, says
# and holds otherwise than another's is the family's (convert/families/, T359), looked up by general.architecture.


from convert.tokenizer import UNMATCHABLE, tokenizer_bin

# A GGUF file holds what config.json, tokenizer.json and model.safetensors hold, in one. What is read of it is what the
# families of convert/families/ that name a GGUF architecture need (FAMILIES, by their gguf), in the types of
# convert/readers.py's SOURCES; tests/eval/gguf_check.py is the separate reference this is held to.

GGUF_PRETOKENIZERS = {"gpt-2": "gpt2", "gpt2": "gpt2", "smollm": "gpt2-digits", "qwen2": "qwen", "llama-bpe": "llama3",
                      "qwen35": "qwen35", "granite-docling": "gpt2", "minicpm5": "minicpm5", "lfm2": "llama3",
                      "smaug-bpe": "llama3", "deepseek-r1-qwen": "qwen", "spark2_5": "spark2_5",
                      "tekken": "tekken", "gpt-4o": "gpt4o", "kanana2": "gpt4o"}

GGUF_NFC = ("qwen2", "qwen35", "deepseek-r1-qwen")

GGUF_IGNORE_MERGES = ("llama-bpe", "smaug-bpe", "tekken", "kanana2")

def gguf_tokenizer(metadata, vocab_size):
    """tokenizer.bin, the engine's options, the tokenizer_config and the special tokens of a GGUF's vocabulary, of the
    kinds of GGUF_VOCABULARIES (tokenizer.ggml.model: a byte-level BPE one, gpt2, or a sentencepiece BPE one, llama)."""
    model = metadata.get("tokenizer.ggml.model")
    tokens, kinds = metadata.get("tokenizer.ggml.tokens", []), metadata.get("tokenizer.ggml.token_type", [])
    kind = lambda id: kinds[id] if id < len(kinds) else 1
    read = GGUF_VOCABULARIES.get(model)
    found = read and read(metadata, tokens, kind)
    if not found:
        raise ValueError(f"This GGUF has a {model} vocabulary: only byte-level BPE ones (gpt2) are supported.")
    pieces, options, spaces = found
    special = lambda key: tokens[metadata[key]] if isinstance(metadata.get(key), int) and metadata[key] < len(tokens) else ""
    config = {"chat_template": metadata.get("tokenizer.chat_template"), "bos_token": special("tokenizer.ggml.bos_token_id"),
              "eos_token": special("tokenizer.ggml.eos_token_id")}
    # the added tokens tokenizer.json does not call special are llama.cpp's user-defined ones (type 4). (A
    # sentencepiece model has none to add: its user-defined pieces are matchable, as its own file's are)
    controls, added = ([text for id, text in enumerate(tokens) if id < len(kinds) and kinds[id] == type] for type in (3, 4))
    return tokenizer_bin(pieces, vocab_size, spaces=spaces), options, config, controls, [] if spaces else added

def gguf_bytebpe(metadata, tokens, kind):
    """(the pieces, the engine's options, False: a space is no U+2581) of a GGUF's byte-level BPE vocabulary, split as
    its tokenizer.ggml.pre says: one of GGUF_PRETOKENIZERS, or it is refused. T505.3: and so is one that does not say
    (the owner, 2026-10-13): llama.cpp reads such a file as "default", which splits as no model of these does (the
    GGUF of a Llama 3 or a Qwen made before the key was there would be split as a GPT-2's, and answer badly without a
    word)."""
    pre = metadata.get("tokenizer.ggml.pre", "default")
    if pre not in GGUF_PRETOKENIZERS:
        raise ValueError(f"This GGUF splits text as {pre}, which the engine does not know.")
    ranks = {}
    for rank, merge in enumerate(metadata.get("tokenizer.ggml.merges", [])):
        left, right = merge.split(" ")
        ranks.setdefault(left + right, -float(rank))
    # what tokenizer.json calls special: llama.cpp's control tokens (type 3). Its padding up to the vocabulary's size
    # ([PAD151665] ..., type 5, unused) is text no piece of tokenizer.json has: empty, as the safetensors path pads (T143)
    pieces = [("" if kind(id) == 5 else text, ranks.get(text, UNMATCHABLE), text in ranks and kind(id) != 3)
              for id, text in enumerate(tokens)]
    # Qwen's tokenizer.json normalizes to NFC, which a GGUF does not say: the page's safetensors path does it
    options = {"tokenizer_kind": "bytebpe", "nfkc": False, "nfc": pre in GGUF_NFC, "pretokenizer": GGUF_PRETOKENIZERS[pre],
               "ignore_merges": pre in GGUF_IGNORE_MERGES}
    return pieces, options, False

NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6


def sentencepiece_bpe(metadata):
    """T505.2: whether a GGUF's sentencepiece vocabulary (tokenizer.ggml.model "llama") is one the engine reads as
    llama2.c's BPE (merge the pair whose piece scores highest), which is how llama.cpp reads every such vocabulary.
    The GGUF does not say what the model was: a sentencepiece BPE model scores a piece by minus the number of its
    merge, so its normal pieces' scores are whole numbers and nearly all different (a Mistral 7B's 31,741: 31,727
    different ones). A Unigram model's are logarithms, and merged as a BPE's would be another tokenizer; a vocabulary
    converted from a tokenizer.json has no scores at all (TheBloke's TinyLlama: every score 0; llm-jp's: -1000), and
    its merges are anyone's guess. Those are left refused, and so is one that puts no space before the text
    (add_space_prefix false: the engine's sentencepiece reading always does)."""
    tokens, kinds = metadata.get("tokenizer.ggml.tokens", []), metadata.get("tokenizer.ggml.token_type", [])
    scores = metadata.get("tokenizer.ggml.scores", [])
    if not (len(tokens) == len(kinds) == len(scores)) or metadata.get("tokenizer.ggml.add_space_prefix", True) is not True:
        return False
    # T505.3: a vocabulary that comes with its normalizer (sentencepiece's precompiled_charsmap) normalizes otherwise
    # than by identity, and nothing here reads that map from a GGUF
    if metadata.get("tokenizer.ggml.precompiled_charsmap"):
        return False
    normal = [score for score, kind in zip(scores, kinds, strict=False) if kind == NORMAL]
    return bool(normal) and all(float(score).is_integer() for score in normal) and 2 * len(set(normal)) > len(normal)

def gguf_sentencepiece(metadata, tokens, kind):
    """(the pieces, the engine's options, True: a space is written U+2581) of a GGUF's sentencepiece BPE vocabulary
    (None for one that sentencepiece_bpe() does not take for one), which holds the model's pieces, scores and types as
    they are: the same tokenizer.bin as the model's own file gives (convert/tokenizer.py's sentencepiece_pieces() and
    sentencepiece_options()). What a GGUF does not hold is the
    model's normalizer (its precompiled_charsmap): identity, as llama.cpp reads it and as a Llama's and a Mistral's
    is. collapse and unknown: sentencepiece_options()'s, from llama.cpp's key and from the types of the pieces.
    The dummy prefix stands before the first text alone, as for a model whose tokenizer_config.json says nothing else
    (T308's "prefixed", which a GGUF cannot say). llama.cpp puts it before the text after every special token too;
    that was held to two real files: a Mistral 7B v0.2's ids are the original's either way, and a v0.3's (whose
    [INST] is a token) are the original tokenizer's of the same text without it and not with it (a space twice)."""
    if not sentencepiece_bpe(metadata):
        return None
    scores = metadata["tokenizer.ggml.scores"]
    pieces = [(text, float(scores[id]), kind(id) in (NORMAL, USER_DEFINED)) for id, text in enumerate(tokens)]
    types = [kind(id) for id in range(len(tokens))]
    unknown = types.index(UNKNOWN) if UNKNOWN in types and BYTE not in types else None
    options = {"tokenizer_kind": "bpe", **({"collapse": True} if metadata.get("tokenizer.ggml.remove_extra_whitespaces") is True else {}),
               **({"unknown": unknown} if unknown is not None else {})}
    return pieces, options, True

GGUF_VOCABULARIES = {"gpt2": gguf_bytebpe, "llama": gguf_sentencepiece}
