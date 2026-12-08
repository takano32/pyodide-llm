# The conduct of one conversion (T374.1): which files a model needs, in which order, how much of each head, which
# tokenizer is tried next and where the chat template comes from. It asks and is answered; it fetches nothing itself.
# No I/O, no event loop and no JavaScript in here: whoever drives it (the worker's loop from T374.2 on, a test's
# dictionary, a tool's folder) gets a request from next() or send(answer) and sends the answer back.
#
#   steps = conduct(hf, dtype=..., sink=..., quantize_rows=..., readers=...)
#   request = next(steps)
#   while request[0] not in ("done", "missing"):
#       request = steps.send(answer_to(request))
#
# What is asked (where: "weights", the repository of the weights, or "vocabulary", the original's, which is asked
# only of a model that names one; a folder of the visitor's disk is one place, asked by the same names, T374.2.2):
#
#   ("text", where, name)                    the file's text, or None where the file is not there
#   ("bytes", where, name)                   the file's bytes, or None
#   ("range", where, name, begin, end)       (the bytes [begin, end), fewer where the file ends first; the size of the
#                                            whole file, or None where the answer does not know it), or None where
#                                            the file is not there
#   ("size", where, name)                    the size of the whole file (asked only after a range that did not say it)
#   ("stream", where, name, begin, end, before, total, feed)
#                                            the bytes [begin, end), in the order of the file, cut into parts as the
#                                            answerer likes: each part goes to feed(part), which returns the share
#                                            converted so far. Answered (with None) once the last part is fed.
#                                            before and total are for whoever tells of the progress: of total bytes,
#                                            before are in when this stream begins. Asked for even where nothing is
#                                            left to stream (begin = end): whether there is anything to fetch is the
#                                            answerer's to see
#   ("done", conversion)                     the end: the conversion, finished (its checkpoint or what its sink took,
#                                            its options and its tokenizer)
#   ("missing", where, name)                 the other end: a file the conversion cannot do without is not there
#
# "Not there" is an answer (a 404): the conduct goes on to the next candidate, or ends with "missing" and leaves the
# words to whoever knows the place. Every other failure (the line, a refusal of the server, a cancelled load) is the
# answerer's, who stops asking: close() the generator. A file the converter cannot read is an exception of the
# converter's, as it was.
#
# The large bytes pass as they did, and not through here: the answerer hands each part to the conversion's feed()
# itself, and what comes out goes to the sink. Nothing of the conduct runs for a part (T374.2.1: a part costs what
# it did before there was a conduct, by the same call), and nothing is known here of how the parts are cut, tried
# again, kept or cancelled.
#
# No byte of the weights is asked for twice (T374.3): a head that is not all there is asked for from where the bytes in
# hand end, and joined here; and the tensors that came with a GGUF's head (its first request is 2 MiB, its head often
# less) are fed to the conversion from here, in a few pieces, before the stream is asked for from where they end.
import json
import re
from collections.abc import Callable
from typing import Any, NamedTuple

from convert.conversion import Conversion
from convert.gguf import Incomplete, gguf_agrees, gguf_model, gguf_read, gguf_weights, rope_freqs_values
from convert.mlx import is_mlx_quantized, mlx_to_safetensors_bytes
from convert.sources import joined_shards
from convert.tokenizer import Later, Only

# how much of a file's beginning is asked for first: the JSON header of a safetensors file is a few dozen kilobytes
HEAD = 512 * 1024
# a GGUF's head holds its vocabulary, a few megabytes: asked for in pieces that grow until the converter reads all of it
GGUF_HEAD, GGUF_GROWS = 4 * HEAD, 4
# and no more pieces than this (the last would end past any file: the bound is for an answerer that says a size its
# file has not)
GGUF_PIECES = 16
# the tensors that came with a head go to the conversion in pieces no larger than the first part of a stream (the
# worker's is 8 MiB): what converting a piece takes of the memory is what a part takes
AHEAD = 16 * HEAD
# The tokenizers of a model that names none, in the order they are tried: the first that is there and that the
# converter can read. The one list of them (T374.2.3): a repository nobody has looked at (?hf=), a folder of the
# visitor's disk and the build's directories (scripts/convert_hf.py) all name none and get these. Only the page's look into a
# folder, which comes before there is a Pyodide to ask, keeps the names as well (TOKENIZERS of src/page/folder.ts):
# tests/worker/worker-fetches-check.ts holds that list to this one. A name that ends in .json is read as a tokenizer.json,
# any other as a sentencepiece model (Conversion)
# (T360: tests/browser/e2e.ts's MAY_BE_MISSING holds these names too, the files a repository may not have: a name added here
# goes there as well, or WebKit's 404 of it fails the e2e)
TOKENIZERS = ("tokenizer.json", "tokenizer.model", "spiece.model")


class Lost(Exception):
    """A file that is needed is not there: (where, name)."""


class Another(Exception):
    """This is not that kind of source: the next row of SOURCES is tried. reason: what stands where no row takes it."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class Weights(NamedTuple):
    """What a row of SOURCES found: the safetensors-like header (text) and where its tensors begin, as Conversion()
    takes them; the streams to feed, one after another: (name, begin, end); before and total: see "stream" above.
    conversion: made already, where the head held the configuration and the vocabulary as well (a GGUF alone).
    ahead: the bytes of the file from base on that are in hand already (T374.3: they came with the head), which the
    conversion is fed before any stream; the first stream begins where they end, and before counts them."""
    header: Any
    base: int
    streams: list
    before: int
    total: int
    conversion: Any = None
    ahead: Any = b""


def vocabulary_of(hf):
    return hf.get("vocabulary") or None


# T684: the keys of the vocabulary's config.json an entry of the list may set over it (hf.vocabulary.overrides: a GGUF
# that is not quite the model of its vocabulary's config.json, PLaMo 3 NICT's base with Translate's files, T657), by
# config.json's own spelling, and the kind of value each takes. A table, not any key: a key set over config.json
# changes what the converter makes without a word, and one misspelt would be read by no one. None of these is one that
# transformers 5's rope_parameters holds, which normalize() reads over the old names each time it runs (a rope_theta
# set here would be undone there). The kinds: see OVERRIDDEN. A key added is a row here; the type the list writes it
# by is made of this table (scripts/python_facts.py's overrides)
OVERRIDES = {"max_position_embeddings": "count", "rope_scaling_factor": "number", "eos_token_id": "tokens"}


def integral(value):
    return isinstance(value, int) and not isinstance(value, bool)


# (a whole number above 0; a number above 0; a token's id, or a list of one id or more)
OVERRIDDEN = {"count": lambda value: integral(value) and value > 0,
              "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0,
              "tokens": lambda value: (integral(value) and value >= 0) or (
                  isinstance(value, list) and bool(value) and all(integral(one) and one >= 0 for one in value))}


def overridden(config, overrides):
    """config.json's text with what an entry of the list sets over it (T684), once, before anything reads it: the
    GGUF's agreement with it (gguf_agrees()), the conversion and its options all read what this returns. The text as
    it was where nothing is set. ValueError, by its name, for a key OVERRIDES has not or a value not of its kind."""
    if not overrides:
        return config
    for key, value in overrides.items():
        if key not in OVERRIDES:
            raise ValueError(f"The list sets {key} over config.json, which is not one of the keys it may set "
                             f"({', '.join(OVERRIDES)}).")
        if not OVERRIDDEN[OVERRIDES[key]](value):
            raise ValueError(f"The list sets {key} over config.json to {value!r}, which is not a {OVERRIDES[key]}.")
    try:
        original = json.loads(config)
    except ValueError:
        raise ValueError("config.json is not JSON.") from None
    if not isinstance(original, dict):
        raise ValueError("config.json is not the configuration of a model.")
    return json.dumps({**original, **overrides})


def place_of(hf):
    """Where config.json, the tokenizer and the template are: the original's repository, where the model names one."""
    return "vocabulary" if vocabulary_of(hf) else "weights"


def is_gguf(hf):
    w = hf["weights"]
    if isinstance(w, (list, tuple)):
        return len(w) > 0 and all(str(item).lower().endswith(".gguf") for item in w)
    return str(w).lower().endswith(".gguf")


def needed(request):
    """The answer to a request for a file there must be."""
    answer = yield request
    if answer is None:
        raise Lost(request[1], request[2])
    return answer


def beginning(where, name, end):
    """(the first end bytes of a file, the size of the whole file)."""
    data, size = yield from needed(("range", where, name, 0, end))
    if not size or size != size:  # (None, 0, or the NaN JavaScript makes of a header that is not there)
        size = yield ("size", where, name)
    return data, int(size)


def joined(data, more):
    """data with more after it, in one bytearray made at its full size. (more: an answer's bytes, in Pyodide a
    JavaScript Uint8Array, which every answerer gives: copied once, straight into its place. T418: to_py() and a join held a third copy of it, the third piece
    of a 9 MiB head grew Pyodide's heap by 69 MiB that way and by 37 this one)"""
    javascript = hasattr(more, "assign_to")
    out = bytearray(len(data) + (more.length if javascript else len(more)))
    out[:len(data)] = data
    if javascript:
        more.assign_to(memoryview(out)[len(data):])
    else:
        out[len(data):] = more
    return out


def whole(data):
    return joined(b"", data)


def safetensors_head(name):
    """(the JSON header of a safetensors file, where its tensors begin, the size of the file). The file begins with 8
    bytes that say how long the header is."""
    data, size = yield from beginning("weights", name, HEAD)
    data = whole(data)
    length = int.from_bytes(data[:8], "little") if len(data) >= 8 else -1
    if not 2 <= length <= 100e6:
        raise ValueError("This is not a safetensors file.")
    base = 8 + length
    if len(data) < min(base, size):
        # T374.3: the rest of the header alone. (Nothing of a file that ended before the header it says it has: a
        # range that begins past the end is no answer but a refusal, and what the converter says of the header is why)
        data = joined(data, (yield from needed(("range", "weights", name, len(data), base)))[0])
    return data[8:base].decode("utf-8", "replace"), base, size


def gguf_head(name, read):
    """(read(head) of a GGUF's beginning, that beginning, the size of the file): asked for in pieces that end ever
    further (2 MiB, 8, 32, ...) until read() has all of the head (Incomplete until then; and for good where a piece
    ended at the file's end or past it). Each piece is asked for from where the bytes in hand end (T374.3), and the
    beginning returned is all of them: the head, and what of the tensors came with it."""
    want = GGUF_HEAD
    data, size = yield from beginning("weights", name, want)
    data = whole(data)
    for _ in range(GGUF_PIECES):
        try:
            return read(data), data, size
        except Incomplete:
            if want >= size and len(data) >= size:
                raise
        want *= GGUF_GROWS
        # (the size was said with the first piece)
        data = joined(data, (yield from needed(("range", "weights", name, len(data), want)))[0])
    raise Incomplete()


def weights_after_head(name, header, base, data, size, conversion=None):
    """The Weights of one GGUF whose beginning (data) is in hand: what follows its head there is fed from here, and
    the rest of the file streamed. (The head may be read whole from fewer bytes than base: the tensors begin at a
    multiple of 32, and what stands before that is padding. Nothing is in hand then, and the stream begins at base.)
    T419: the bytes in hand are held to the size the answerer says, so that no stream begins after its end: a file
    said to be shorter than what came is fed what the size allows (and one shorter than its head says, nothing: the
    conversion then says that the file ended before its tensors)."""
    held = min(len(data), size)
    at = max(held, base)
    return Weights(header, base, [(name, at, max(at, size))], at, max(at, size), conversion, memoryview(data)[base:held])


SPLIT_GGUF_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def split_gguf_names(name):
    """T841.2/T878.1: return ordered shard filenames for explicit list weights: [...] or *-00001-of-0000N.gguf (N >= 2)."""
    if isinstance(name, (list, tuple)):
        items = [str(item) for item in name]
        return items if len(items) >= 2 else None
    m = SPLIT_GGUF_RE.match(str(name))
    if not m:
        return None
    prefix, _part, total_s = m.group(1), int(m.group(2)), int(m.group(3))
    if total_s < 2:
        return None
    return [f"{prefix}-{i:05d}-of-{total_s:05d}.gguf" for i in range(1, total_s + 1)]


def gguf_shards(names, config=None, make=None):
    """T841.2: read headers of all split GGUF shards, merge their tensor tables with cumulative data offsets,
    and return a single concatenated Weights stream."""
    shards = []
    for shard_name in names:
        parsed, data, size = yield from gguf_head(shard_name, gguf_read)
        shards.append((shard_name, parsed, data, size))
    metadata_0, _tensors_0, base_0 = shards[0][1]
    data_0, size_0 = shards[0][2], shards[0][3]
    merged_tensors = {}
    cursor = 0
    for _shard_name, (_meta, tensors, shard_base), _data, shard_size in shards:
        for tname, info in tensors.items():
            merged_tensors[tname] = {**info, "offset": info["offset"] + cursor}
        cursor += max(0, shard_size - shard_base)

    held_0 = min(len(data_0), size_0)
    at_0 = max(held_0, base_0)
    streams = [(names[0], at_0, max(at_0, size_0))]
    for shard_name, (_meta, _tensors, shard_base), _data, shard_size in shards[1:]:
        streams.append((shard_name, shard_base, max(shard_base, shard_size)))
    ahead = memoryview(data_0)[base_0:held_0]
    total_bytes = len(ahead) + sum(end - begin for _, begin, end in streams)

    if config is None:
        table = rope_freqs_values(data_0, merged_tensors, base_0, metadata_0)
        conversion = Conversion.from_gguf_parts(metadata_0, merged_tensors, 0, **(make or {}), table=table)
        return Weights(None, 0, streams, len(ahead), total_bytes, conversion, ahead)
    header, own = gguf_model(metadata_0, merged_tensors, 0, rope_freqs=True)
    gguf_agrees(own, json.loads(config))
    return Weights(json.dumps(header), 0, streams, len(ahead), total_bytes, None, ahead)


def gguf_alone(hf, config, make):
    """T74/T841.2/T878.1: a GGUF (single or split shards) holds configuration and vocabulary before its tensors."""
    shards = split_gguf_names(hf["weights"])
    if shards:
        return (yield from gguf_shards(shards, config=None, make=make))
    single = str(hf["weights"][0]) if isinstance(hf["weights"], (list, tuple)) else hf["weights"]
    conversion, data, size = yield from gguf_head(single, lambda head: Conversion.from_gguf(head, **make))
    return weights_after_head(single, None, conversion.base, data, size, conversion)


def gguf_with_vocabulary(hf, config, make):
    """T136/T841.2/T878.1: the GGUF's header as a safetensors one, once the original's config.json agrees with it."""
    shards = split_gguf_names(hf["weights"])
    if shards:
        return (yield from gguf_shards(shards, config=config, make=make))
    single = str(hf["weights"][0]) if isinstance(hf["weights"], (list, tuple)) else hf["weights"]
    (header, base), data, size = yield from gguf_head(single, lambda head: gguf_weights(head, config))
    return weights_after_head(single, header, base, data, size)


def one_file(hf, config, make):
    try:
        header, base, size = yield from safetensors_head(hf["weights"])
    except (Lost, ValueError) as error:
        raise Another(error) from None
    # T698: MLX 4-bit affine safetensors (e.g. mlx-community/clef-flash-4bit) -> dequantize via convert.mlx
    try:
        cfg = json.loads(config) if config else None
        hdr = json.loads(header) if header else None
    except Exception:
        cfg, hdr = None, None
    if is_mlx_quantized(cfg, hdr):
        q = (cfg or {}).get("quantization") or {}
        raw = yield from needed(("bytes", "weights", hf["weights"]))
        plain = mlx_to_safetensors_bytes(raw, group_size=int(q.get("group_size", 64)), bits=int(q.get("bits", 4)))
        n = int.from_bytes(plain[:8], "little")
        plain_base = 8 + n
        plain_header = plain[8:plain_base].decode("utf-8")
        return Weights(plain_header, plain_base, [], 0, len(plain) - plain_base, ahead=plain[plain_base:])
    return Weights(header, base, [(hf["weights"], base, size)], base, size)


def shards_of(index):
    """The files model.safetensors.index.json names, in the order of their names, which is the order they are fed in
    (T105). None of them for an index that says none."""
    try:
        names = json.loads(index)["weight_map"].values()
    except (ValueError, TypeError, KeyError, AttributeError):
        return []
    # (the order of JavaScript's sort(), which the worker's was: by UTF-16 code units)
    return sorted({name for name in names if isinstance(name, str)}, key=lambda name: name.encode("utf-16-be", "surrogatepass"))


def several(files):
    """T105: the shards' headers joined into the header of one file made of their data one after another. Each shard
    is then fed from its own base, the next after it."""
    heads = []
    for name in files:
        heads.append((yield from safetensors_head(name)))  # noqa: PERF401
    header, lengths = joined_shards([head[0] for head in heads])
    streams = [(name, base, base + int(length)) for name, (_, base, _), length in zip(files, heads, lengths, strict=False)]
    return Weights(header, 0, streams, 0, sum(end - begin for _, begin, end in streams))


def indexed(hf, config, make):
    """A model without its one file is split over several (model-00001-of-00002.safetensors, ...), or published under
    the name of a shard though there is only one (T78): the index says which."""
    index = yield ("text", "weights", f"{hf['weights']}.index.json")
    files = shards_of(index) if index else []
    if not files:
        raise Another(None)
    if len(files) == 1:
        header, base, size = yield from safetensors_head(files[0])
        return Weights(header, base, [(files[0], base, size)], base, size)
    return (yield from several(files))


class Source(NamedTuple):
    """A kind of source. takes(hf): whether the model as it is listed may be of this kind, before anything is asked.
    opened(hf, config, make): a generator that asks for the head of the weights and returns Weights, or raises
    Another where what was answered says it is not this kind. alone: nothing but the weights is asked for (config
    is None then)."""
    title: str
    takes: Callable
    opened: Callable
    alone: bool = False


# The kinds of source, in the order they are tried. To add one: a row here and its opened() above.
SOURCES = (
    Source("a GGUF alone", lambda hf: is_gguf(hf) and not vocabulary_of(hf), gguf_alone, alone=True),
    Source("a GGUF with the vocabulary of another repository", lambda hf: bool(vocabulary_of(hf)), gguf_with_vocabulary),
    Source("one safetensors file", lambda hf: not is_gguf(hf) and not vocabulary_of(hf), one_file),
    Source("the safetensors files its index names", lambda hf: not is_gguf(hf) and not vocabulary_of(hf), indexed),
)


def says_a_template(tokenizer_config):
    """Whether tokenizer_config.json has a chat template (as the worker told: whatever JavaScript calls true)."""
    def no_json(constant):  # (NaN and Infinity, which Python's reader takes and JavaScript's does not)
        raise ValueError(constant)

    try:
        template = json.loads(tokenizer_config, parse_constant=no_json).get("chat_template")
    except (ValueError, AttributeError):
        return False
    return template is not None and template is not False and template != 0 and template != ""


def candidates_of(hf):
    named = (vocabulary_of(hf) or {}).get("tokenizer") or hf.get("tokenizer")
    return [named] if isinstance(named, str) else list(named or TOKENIZERS)


def tokenized(hf, weights, config, make):
    """Conversion() with the template of the model, where it publishes one, and the first tokenizer of the candidates
    that is there and that the converter can read (a tokenizer.json that writes out a sentencepiece model with its
    dummy prefix after the others: T257)."""
    place = place_of(hf)
    # The format of one turn (T73). An optional file: a model without one keeps the format its item has
    tokenizer_config = (yield ("text", place, "tokenizer_config.json")) or ""
    # T127: newer repositories keep the template in chat_template.jinja instead. Asked for only where
    # tokenizer_config.json has none: most repositories have no such file, and WebKit reports each 404 as an error
    chat_template = None if says_a_template(tokenizer_config) else (yield ("text", place, "chat_template.jinja")) or None
    # Where no candidate will do, the converter's refusal of one that is there says why; a file that is not there is
    # said only where no other was there either (T144)
    refusal = missing = later = None

    def converted(tokenizer, candidate, last):
        return Conversion(weights.header, weights.base, config, tokenizer, candidate, start=weights.base,
                          tokenizer_config=tokenizer_config, chat_template=chat_template, last=last, **make)

    for candidate in candidates_of(hf):
        tokenizer = yield ("bytes", place, candidate)
        if tokenizer is None:
            missing = missing or Lost(place, candidate)
            continue
        try:
            return converted(tokenizer, candidate, False)
        except Later:
            # T257: a tokenizer.json that writes out a sentencepiece BPE model with its dummy prefix, which the
            # model's own file comes before (a Llama's, a Mistral's: read as it was). Read where no candidate after
            # it will do (CAT-Translate 7B: no such file)
            later = later or (tokenizer, candidate)
        except Only as error:
            # T659: a tokenizer.json whose added tokens (the format's marks) the model's other tokenizers lack: its
            # refusal is the one said, and no other is read in its place. A plain ValueError past here: the worker
            # tells a visitor the sentence of a ValueError by Pyodide's type of the exception, "Only" is none
            text = str(error)
            clause = "(its tokenizer.model, which lacks the marks of the format, is not read in its place)"
            raise ValueError(f"{text[:-1]} {clause}." if text.endswith(".") else f"{text} {clause}") from None
        except Exception as error:  # (whatever it was refused with: the next candidate may do)
            refusal = refusal or error
    if later:
        return converted(*later, True)
    err = refusal or missing
    assert err is not None
    raise err


def opened(hf, make):
    """(the conversion of a model, fed what is in hand of its tensors; the streams to feed it next; before and total,
    see Weights): by the first row of SOURCES that takes it."""
    rows = [row for row in SOURCES if row.takes(hf)]
    config = None if rows[0].alone else (yield from needed(("text", place_of(hf), hf.get("config") or "config.json")))
    # (T684: what the list sets over the vocabulary's config.json, before the weights are held to it)
    config = overridden(config, (vocabulary_of(hf) or {}).get("overrides"))
    reason = None
    for row in rows:
        try:
            weights = yield from row.opened(hf, config, make)
            break
        except Another as other:
            reason = reason or other.reason
    else:
        assert reason is not None
        raise reason
    conversion = weights.conversion or (yield from tokenized(hf, weights, config, make))
    ahead, streams, before = weights.ahead, weights.streams, weights.before
    resume = make.get("resume")
    if resume is not None:
        # T137: skip ahead bytes and stream ranges already converted before resume["begin"], advancing progress `before`
        to_skip = max(0, int(resume["begin"]) - weights.base)
        if to_skip > 0:
            cut_ahead = min(to_skip, len(ahead))
            ahead = ahead[cut_ahead:]
            to_skip -= cut_ahead
        trimmed = []
        for name, begin, end in streams:
            length = end - begin
            if to_skip >= length:
                to_skip -= length
                before += length
                continue
            if to_skip > 0:
                begin += to_skip
                before += to_skip
                to_skip = 0
            trimmed.append((name, begin, end))
        streams = trimmed
    # T374.3: what came with the head, a few pieces at most (not a stream's parts: nothing here runs for those), and
    # then let go of
    for at in range(0, len(ahead), AHEAD):
        conversion.feed(ahead[at:at + AHEAD])
    return conversion, streams, before, weights.total


def conduct(hf, **make):
    """The whole conversion of one model, as a generator of requests (see the top of the file).
    hf: {"weights": the name of the file, "config": config.json's name (or none), "tokenizer": a name or the names to
    try (or none: TOKENIZERS), "vocabulary": {"tokenizer": ..., "overrides": {a key of OVERRIDES: its value}, T684}
    where the vocabulary is another repository's (T136)}.
    Names only: where the files are (a repository, a folder) is the answerer's to know.
    make: what Conversion() takes besides the files (dtype, max_seq_len, sink, quantize_rows, readers)."""
    on_state = make.pop("on_state", None)
    try:
        conversion, streams, before, total = yield from opened(hf, make)
    except Lost as lost:
        yield ("missing", *lost.args)
        return
    def feed_with_state(part):
        share = conversion.feed(part)
        if on_state is not None:
            on_state(conversion.stream.state)
        return share
    feed_fn = feed_with_state if on_state is not None else conversion.feed
    for name, begin, end in streams:
        yield ("stream", "weights", name, begin, end, before, total, feed_fn)
        before += end - begin
    conversion.finish()
    yield ("done", conversion)
