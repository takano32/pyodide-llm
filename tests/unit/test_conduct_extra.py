"""Continuation of test_conduct.py (split for T712)."""
import json
import struct

import pytest
from conduct_hub import (
    THREE,
    File,
    Hub,
    MiB,
    StandIn,
    answer,
    answered,
    gguf,
    safetensors,
)
from convert import conduct as conducting
from convert.conduct import SOURCES, TOKENIZERS, conduct, shards_of
from test_conduct import (
    CONFIG,
    HF,
    REVISION,
    repository,
    requests_of,
)


def test_a_refused_tokenizer_is_followed_by_the_next_candidate(monkeypatch):
    hf = {**HF, "tokenizer": ["tokenizer.json", "tokenizer.model", "spiece.model"]}
    told, last, stand_in = requests_of(repository({"tokenizer.json": "unreadable", "spiece.model": "a sentencepiece model"}), hf, monkeypatch)
    assert [request for request in told if request[0] == "bytes"] == [("bytes", "weights", name) for name in hf["tokenizer"]]
    assert last[0] == "done"
    assert "tokenizer.json of 10 bytes" in stand_in.handed[0] and stand_in.handed[0].endswith(": refused")
    assert "spiece.model of 21 bytes" in stand_in.handed[1]
    # the first that will do is the last asked for
    told, _, _ = requests_of(repository({"tokenizer.model": "a sentencepiece model", "spiece.model": "another"}), hf, monkeypatch)
    assert [request[2] for request in told if request[0] == "bytes"] == ["tokenizer.json"]


def test_where_no_tokenizer_will_do_the_refusal_says_why_and_else_the_first_missing_one(monkeypatch):
    hf = {**HF, "tokenizer": ["tokenizer.model", "tokenizer.json", "spiece.model"]}
    # a refusal of one that is there comes before a file that is not (T144), whichever came first
    StandIn().into(monkeypatch)
    with pytest.raises(ValueError, match="tokenizer.json is of a kind the engine does not read"):
        answered(Hub(repository({"tokenizer.json": "unreadable", "spiece.model": "unreadable too"}), hf), conduct(hf))
    # none there: the first candidate is the one said
    _, last, _ = requests_of(repository(without=["tokenizer.json"]), hf, monkeypatch)
    assert last == ("missing", "weights", "tokenizer.model")


def test_the_candidates_are_the_models_or_the_three_of_a_repository_nobody_looked_at(monkeypatch):
    def asked(hf):
        told, _, _ = requests_of(repository(without=["tokenizer.json"]), hf, monkeypatch)
        return [request[2] for request in told if request[0] == "bytes"]
    assert TOKENIZERS == THREE
    assert asked({**HF, "tokenizer": "spiece.model"}) == ["spiece.model"]
    assert asked({**HF, "tokenizer": ["spiece.model", "tokenizer.json"]}) == ["spiece.model", "tokenizer.json"]
    for nothing in ({}, {"tokenizer": None}, {"tokenizer": []}):
        assert asked({**{key: value for key, value in HF.items() if key != "tokenizer"}, **nothing}) == list(TOKENIZERS)


def test_a_file_that_is_needed_and_not_there_ends_with_missing(monkeypatch):
    told, last, _ = requests_of(repository(without=["config.json"]), monkeypatch=monkeypatch)
    assert told == [("text", "weights", "config.json")] and last == ("missing", "weights", "config.json")
    # config.json under the name the model gives it
    hf = {**HF, "config": "configs/text.json"}
    told, last, _ = requests_of(repository(), hf, monkeypatch)
    assert last == ("missing", "weights", "configs/text.json")
    assert requests_of(repository({"configs/text.json": CONFIG}, without=["config.json"]), hf, monkeypatch)[1][0] == "done"


def test_no_weights_at_all_ends_with_the_one_file_that_was_asked_for_first(monkeypatch):
    for index in (None, "{}", "not JSON", "{\"weight_map\":{}}", "[\"model-00001-of-00001.safetensors\"]"):
        files = repository({} if index is None else {"model.safetensors.index.json": index}, without=["model.safetensors"])
        told, last, _ = requests_of(files, monkeypatch=monkeypatch)
        assert told == [("text", "weights", "config.json"), ("range", "weights", "model.safetensors", 0, 512 * 1024),
                        ("text", "weights", "model.safetensors.index.json")]
        assert last == ("missing", "weights", "model.safetensors")


def test_a_file_that_is_no_safetensors_file_is_looked_for_in_the_index_and_refused_as_itself(monkeypatch):
    StandIn().into(monkeypatch)
    for head in (b"", b"1234567", struct.pack("<Q", 1) + b"{}", struct.pack("<Q", 100_000_001) + b"{}"):
        hub = Hub(repository(weights=File(head)), HF)
        with pytest.raises(ValueError, match="This is not a safetensors file."):
            answered(hub, conduct(HF))
        assert hub.asked[-1].endswith("model.safetensors.index.json")
    # a header of two bytes is one (which the stand-in then finds nothing in), and so is one of 100 MB
    for length in (2, 100_000_000):
        hub = Hub(repository(weights=File(struct.pack("<Q", length) + b"{}", 8 + length)), HF)
        with pytest.raises((KeyError, ValueError)) as refused:
            answered(hub, conduct(HF))
        assert "not a safetensors" not in str(refused.value) and hub.asked[-1].endswith("tokenizer.json")


def test_the_header_of_a_safetensors_file_past_its_first_piece_is_asked_for_from_where_that_ended(monkeypatch):
    """T374.3: the rest of the header alone, joined to what is in hand."""
    told, last, stand_in = requests_of(repository(weights=safetensors(10, header=600_000)), monkeypatch=monkeypatch)
    assert told[1:3] == [("range", "weights", "model.safetensors", 0, 524288), ("range", "weights", "model.safetensors", 524288, 600_008)]
    assert "a header of 600000 characters, base 600008, start 600008" in stand_in.handed[0]
    assert told[-1] == ("stream", "weights", "model.safetensors", 600_008, 600_018, 600_008, 600_018) and last[0] == "done"
    # exactly the first piece: not asked for twice
    told, _, _ = requests_of(repository(weights=safetensors(10, header=524288 - 8)), monkeypatch=monkeypatch)
    assert [request[0] for request in told[1:3]] == ["range", "text"]
    told, _, _ = requests_of(repository(weights=safetensors(10, header=524288 - 7)), monkeypatch=monkeypatch)
    assert told[2] == ("range", "weights", "model.safetensors", 524288, 524289)


def test_the_two_pieces_of_a_safetensors_header_are_joined_as_they_lie_in_the_file(monkeypatch):
    """The header the converter is handed is the file's, whatever the first piece held of it: text that says where
    each character stands, cut at every place."""
    header = "".join(f"{at:07}," for at in range(0, 4000, 8))
    file = File(struct.pack("<Q", len(header)) + header.encode() + b"tensors!")
    for first in (8, 9, 100, 3999, 4007, 4008, 4016, 5000):
        monkeypatch.setattr(conducting, "HEAD", first)
        got = []
        monkeypatch.setattr(conducting, "Conversion", lambda header, base, *more, _got=got, **given: _got.append((header, base)) or 1 / 0)
        hub = Hub(repository(weights=file), HF)
        with pytest.raises(ZeroDivisionError):
            answered(hub, conduct(HF))
        assert got == [(header, 4008)], first
        pieces = [line.split("bytes=")[1] for line in hub.asked if "bytes=" in line]
        assert pieces == ([f"0-{first - 1}", f"{first}-4007"] if first < 4008 else [f"0-{first - 1}"])


def test_a_safetensors_file_that_ends_before_the_header_it_says_is_not_asked_past_its_end(monkeypatch):
    """A range that begins at the end of a file is refused by a server (416), in other words than the converter's of
    a header cut short: what there is of the file is in hand, and nothing more is asked of it."""
    StandIn().into(monkeypatch)
    for size in (100, 524288):
        hub = Hub(repository(weights=File(struct.pack("<Q", 600_000) + b"{\"__metadata__\":", size)), HF)
        with pytest.raises(ValueError):  # (the stand-in's reader of the JSON; the converter's own likewise)
            answered(hub, conduct(HF))
        assert [line for line in hub.asked if "model.safetensors" in line] == ["GET owner/model@0123456 model.safetensors bytes=0-524287"]
    # where the file goes on, the rest is asked for, as far as the header says: the file may end before that
    hub = Hub(repository(weights=File(struct.pack("<Q", 600_000) + b"{\"__metadata__\":", 524289)), HF)
    with pytest.raises(ValueError):
        answered(hub, conduct(HF))
    assert hub.asked[2] == "GET owner/model@0123456 model.safetensors bytes=524288-600007"


def test_the_size_is_asked_for_where_a_range_did_not_say_it_and_only_there(monkeypatch):
    StandIn().into(monkeypatch)
    hub, told = Hub(repository(weights=safetensors(10, header=600_000)), HF, unsaid=True), []
    answered(hub, conduct(HF), told)
    # after the first piece of the head, not after the second: the size is known by then
    assert [request[0] for request in told[:5]] == ["text", "range", "size", "range", "text"]
    assert told[2] == ("size", "weights", "model.safetensors")
    # whatever the answerer has where it has no size: nothing, 0, or JavaScript's NaN
    for nothing in (None, 0, float("nan")):
        steps = conduct(HF)
        assert next(steps)[0] == "text"
        assert steps.send(CONFIG)[0] == "range"
        assert steps.send((safetensors(10).head, nothing)) == ("size", "weights", "model.safetensors")
        assert steps.send(318.0)[0] == "text"  # (a JavaScript number comes as a float)
        steps.send(None)
        steps.send(None)
        stream = steps.send(b"a tokenizer")
        assert stream[:7] == ("stream", "weights", "model.safetensors", 308, 318, 308, 318) and callable(stream[7])
        assert all(type(value) is int for value in stream[3:7])  # (and goes back as an integer: a place in a file)
    # a GGUF's head: after its first piece alone (T374.3: after every piece until then)
    hf = {**HF, "weights": "model.gguf"}
    for base, kinds in ((3 * MiB, ["range", "size", "range", "stream"]), (9 * MiB, ["range", "size", "range", "range", "stream"])):
        hub, told = Hub(repository({"model.gguf": gguf(base, 100)}), hf, unsaid=True), []
        answered(hub, conduct(hf), told)
        assert [request[0] for request in told] == kinds


def test_shards_are_fed_one_after_another_and_the_progress_counts_across_them(monkeypatch):
    names = ["model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"]
    index = json.dumps({"weight_map": {"a": names[2], "b": names[0], "c": names[1], "d": names[0]}})
    shards = dict(zip(names, (safetensors(500), safetensors(30, header=100), safetensors(700, header=40)), strict=False))
    told, last, stand_in = requests_of(repository({"model.safetensors.index.json": index, **shards}, without=["model.safetensors"]), monkeypatch=monkeypatch)
    assert [request[2] for request in told[2:6]] == ["model.safetensors.index.json", *names]
    assert stand_in.handed[0] == "joined_shards(3 headers)"
    assert "base 0, start 0" in stand_in.handed[1]
    # T419/T3137.2.2: all 3 small shards arrived whole with their 512 KiB heads, so zero bytes are re-fetched
    assert [request for request in told if request[0] == "stream"] == [
        ("stream", "weights", names[0], 808, 808, 1230, 1230), ("stream", "weights", names[1], 138, 138, 1230, 1230),
        ("stream", "weights", names[2], 748, 748, 1230, 1230)]
    assert stand_in.handed[-1] == "fed 1230 bytes in 3 pieces; finish()"
    # a shard that is not there ends it, with that shard
    del shards[names[1]]
    _, last, _ = requests_of(repository({"model.safetensors.index.json": index, **shards}, without=["model.safetensors"]), monkeypatch=monkeypatch)
    assert last == ("missing", "weights", names[1])


def test_one_shard_named_by_the_index_is_that_file(monkeypatch):
    index = json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors", "b": "model-00001-of-00001.safetensors"}})
    files = repository({"model.safetensors.index.json": index, "model-00001-of-00001.safetensors": safetensors(900)}, without=["model.safetensors"])
    told, last, stand_in = requests_of(files, monkeypatch=monkeypatch)
    assert told[-1] == ("stream", "weights", "model-00001-of-00001.safetensors", 1208, 1208, 1208, 1208)
    assert not any("joined_shards" in line for line in stand_in.handed) and "base 308, start 308" in stand_in.handed[0]
    del files["owner/model/model-00001-of-00001.safetensors"]
    assert requests_of(files, monkeypatch=monkeypatch)[1] == ("missing", "weights", "model-00001-of-00001.safetensors")


def test_the_shards_of_an_index_are_in_the_order_of_their_names():
    assert shards_of("{\"weight_map\":{\"a\":\"b-2\",\"b\":\"b-10\",\"c\":\"a\",\"d\":\"b-2\",\"e\":\"B\"}}") == ["B", "a", "b-10", "b-2"]
    # (JavaScript's order, by UTF-16 code units: a character past the BMP sorts before U+FF5E)
    assert shards_of(json.dumps({"weight_map": {"a": "～", "b": "\U0001f600"}})) == ["\U0001f600", "～"]
    for nothing in ("", "not JSON", "{}", "null", "[]", "7", "{\"weight_map\":null}", "{\"weight_map\":[]}", "{\"weight_map\":\"x\"}"):
        assert shards_of(nothing) == []


def test_the_rows_of_the_table_take_a_model_by_how_it_is_listed():
    def taken(hf):
        return [row.title for row in SOURCES if row.takes(hf)]
    vocabulary = {"vocabulary": {"repo": "owner/original"}}
    assert [row.title for row in SOURCES] == ["a GGUF alone", "a GGUF with the vocabulary of another repository",
                                             "one safetensors file", "the safetensors files its index names"]
    assert taken({"weights": "model.Q8_0.gguf"}) == ["a GGUF alone"]
    assert taken({"weights": "model.Q8_0.gguf", "vocabulary": None}) == ["a GGUF alone"]
    assert taken({"weights": "model.Q8_0.gguf", **vocabulary}) == ["a GGUF with the vocabulary of another repository"]
    assert taken({"weights": "model.safetensors", **vocabulary}) == ["a GGUF with the vocabulary of another repository"]
    assert taken({"weights": "model.safetensors"}) == ["one safetensors file", "the safetensors files its index names"]
    assert taken({"weights": "weights/model.gguf.safetensors"}) == ["one safetensors file", "the safetensors files its index names"]
    assert [row.alone for row in SOURCES] == [True, False, False, False]


def test_what_the_list_sets_over_the_vocabularys_config_is_a_key_of_the_table_of_its_kind():
    """T684: overridden() leaves config.json's text as it is where nothing is set, sets what is, and refuses a key
    OVERRIDES has not (by its name: one misspelt would be read by no one) or a value not of its kind. What it makes of
    a real GGUF and its vocabulary's config.json: tests/unit/test_plamo3.py."""
    text = "{\"model_type\": \"llama\",  \"eos_token_id\": 1}"
    for nothing in (None, {}):
        assert conducting.overridden(text, nothing) is text
    assert json.loads(conducting.overridden(text, {"eos_token_id": [2, 7], "max_position_embeddings": 4096})) == \
        {"model_type": "llama", "eos_token_id": [2, 7], "max_position_embeddings": 4096}
    assert json.loads(conducting.overridden(text, {"rope_scaling_factor": 1.5}))["rope_scaling_factor"] == 1.5
    assert list(conducting.OVERRIDES) == ["max_position_embeddings", "rope_scaling_factor", "eos_token_id", "tie_word_embeddings"]
    with pytest.raises(ValueError, match="sets rope_theta over config.json, which is not one of the keys it may set"):
        conducting.overridden(text, {"eos_token_id": 2, "rope_theta": 1e6})
    for key, value in (("max_position_embeddings", 0), ("max_position_embeddings", 4096.0), ("max_position_embeddings", True),
                       ("rope_scaling_factor", 0), ("rope_scaling_factor", "1"), ("eos_token_id", -1), ("eos_token_id", []),
                       ("eos_token_id", [2, "3"]), ("eos_token_id", None), ("tie_word_embeddings", 1), ("tie_word_embeddings", "true")):
        with pytest.raises(ValueError, match=f"sets {key} over config.json to .*, which is not a"):
            conducting.overridden(text, {key: value})
    for config in ("not JSON", "[1]"):
        with pytest.raises(ValueError, match="config.json is not"):
            conducting.overridden(config, {"eos_token_id": 2})


def test_what_the_list_sets_is_read_under_the_vocabulary_alone_and_refused_before_the_weights_are_asked_for(monkeypatch):
    """The conduct sets it over the config.json it asked for, the vocabulary's, and asks for nothing more where it
    is refused."""
    StandIn().into(monkeypatch)
    hf = {**HF, "weights": "model.gguf", "vocabulary": {"repo": "owner/original", "revision": REVISION, "overrides": {"rope_theta": 1}}}
    hub = Hub({"owner/original/config.json": "{\"model_type\": \"llama\"}"}, hf)
    with pytest.raises(ValueError, match="rope_theta"):
        answered(hub, conduct(hf))
    assert hub.asked == [f"GET owner/original@{REVISION[:7]} config.json"]


def test_a_conduct_that_is_closed_leaves_nothing_running(monkeypatch):
    StandIn().into(monkeypatch)
    for stop in range(6):  # (before the first request is answered, ..., after the stream is: "done" stands)
        steps, hub = conduct(HF), Hub(repository(), HF, first=400, rest=400)
        request = next(steps)
        for _ in range(stop):
            request = steps.send(answer(hub, request))
        assert (request[0] == "done") == (stop == 5)
        steps.close()
        with pytest.raises(StopIteration):
            next(steps)


def test_what_the_answerer_fails_with_is_not_the_conducts_to_take(monkeypatch):
    """A failure that is no "not there" is thrown at whoever answers, or the generator is closed: the conduct catches
    neither and asks for nothing more."""
    StandIn().into(monkeypatch)
    for stop in range(5):
        steps, hub = conduct(HF), Hub(repository(), HF)
        request = next(steps)
        for _ in range(stop):
            request = steps.send(answer(hub, request))
        with pytest.raises(ConnectionError):
            steps.throw(ConnectionError("the line"))



def test_t419_safetensors_head_bytes_not_refetched_and_progress_eta_accounted(monkeypatch):
    """T419/T3137.2.2: Safetensors tail bytes in the initial 0.5 MiB head are reused without re-fetching,
    and on_progress/on_eta accurately account for prefetched transfer time and progress."""
    StandIn().into(monkeypatch)
    # 1. File larger than HEAD (1 MiB tensors + 308 byte header): stream must start at 524288, not 308
    files = repository(weights=safetensors(1024 * 1024))
    hub, told = Hub(files, HF, first=256 * 1024, rest=256 * 1024), []
    progress_calls: list[float] = []
    eta_calls: list[tuple[float, float | None]] = []
    now = [100.0]

    def fake_clock() -> float:
        now[0] += 0.5
        return now[0]

    last = answered(
        hub,
        conduct(
            HF,
            on_progress=progress_calls.append,
            on_eta=lambda share, eta: eta_calls.append((share, eta)),
            progress_interval_s=0.0,
            progress_clock=fake_clock,
        ),
        told,
    )
    assert last[0] == "done"
    stream_req = [r for r in told if r[0] == "stream"][0]
    # Header + tail up to 512 KiB already fetched; stream starts at 524288
    assert stream_req[3] == 512 * 1024
    assert stream_req[5] == 512 * 1024
    assert stream_req[4] == stream_req[6] == 308 + 1024 * 1024
    # Progress & ETA were notified for the prefetched ahead bytes before streaming finished
    assert len(progress_calls) >= 2
    assert progress_calls[0] > 0.0 and progress_calls[-1] == 1.0
    assert len(eta_calls) >= 2
    assert eta_calls[0][1] is not None and eta_calls[0][1] > 0.0
    assert eta_calls[-1] == (1.0, 0.0)

    # 2. Small file fitting completely inside the 512 KiB head: zero bytes re-fetched, progress still reported
    small_progress: list[float] = []
    small_hub, small_told = Hub(repository(weights=safetensors(2000)), HF), []
    small_last = answered(
        small_hub,
        conduct(HF, on_progress=small_progress.append, progress_interval_s=0.0),
        small_told,
    )
    assert small_last[0] == "done"
    assert [line for line in small_hub.asked if "model.safetensors" in line] == [
        "GET owner/model@0123456 model.safetensors bytes=0-524287"
    ]
    assert small_progress and small_progress[-1] == 1.0
