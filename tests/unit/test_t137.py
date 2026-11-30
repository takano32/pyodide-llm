"""T137: Bit-exact conversion resume tests for Stream.resume() across dtypes, source types, and boundary cuts."""
import json
import struct
import pytest

from conftest import synthetic_weights
from convert.stream import Stream
from made_up import hugging_face, safetensors_file


def _make_safetensors(source_dtype="F32", shared=True, **overrides):
    config, weights = synthetic_weights(dim=32, hidden_dim=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=64, seq_len=32, **overrides)
    tensors, published = hugging_face(config, weights, shared)
    raw = safetensors_file(tensors, source_dtype)
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + header_len].decode("utf-8"))
    base = 8 + header_len
    return published, header, base, raw


def _run_full(config, header, base, raw, dtype="int8", chunk=4096):
    s = Stream(header, base, config, dtype=dtype, max_seq_len=32, start=base)
    for pos in range(base, len(raw), chunk):
        s.feed(raw[pos:pos + chunk])
    s.finish()
    return bytes(s.out), s


@pytest.mark.parametrize("source_dtype,target_dtype,shared", [
    ("F32", "float32", True),
    ("F16", "float16", True),
    ("BF16", "int8", True),
    ("F32", "int8", False),
    ("BF16", "int6", True),
])
def test_stream_resume_bit_exact_across_boundaries(source_dtype, target_dtype, shared):
    config, header, base, raw = _make_safetensors(source_dtype=source_dtype, shared=shared)
    expected, ref = _run_full(config, header, base, raw, dtype=target_dtype)

    # Stop before, right at, and right after multiple tensor boundaries (including mid-tensor cuts)
    cut_points = []
    for idx in range(1, min(len(ref.steps), 8)):
        b = ref.steps[idx][0]
        cut_points.extend([max(base + 1, b - 17), b, min(len(raw), b + 19)])
    cut_points = sorted(set(cut_points))

    for cut in cut_points:
        s1 = Stream(header, base, config, dtype=target_dtype, max_seq_len=32, start=base)
        for pos in range(base, cut, 512):
            s1.feed(raw[pos:min(pos + 512, cut)])
        saved_state = s1.state
        partial_buf = bytearray(s1.out)

        s2 = Stream(header, base, config, dtype=target_dtype, max_seq_len=32, start=base)
        s2.out[:] = partial_buf
        resume_from = s2.resume(
            saved_state["step"],
            saved_state["begin"],
            saved_state["done"],
            total=saved_state["total"],
            bytes=saved_state["bytes"],
        )
        assert resume_from == saved_state["begin"]
        for pos in range(resume_from, len(raw), 1024):
            s2.feed(raw[pos:pos + 1024])
        s2.finish()
        assert bytes(s2.out) == expected, f"Mismatch for {source_dtype}->{target_dtype} cut={cut} resume_from={resume_from}"


def test_stream_resume_rejects_mismatched_state():
    config, header, base, raw = _make_safetensors()
    s = Stream(header, base, config, dtype="int8", max_seq_len=32, start=base)
    st = s.state
    with pytest.raises(ValueError, match="total mismatch"):
        s.resume(st["step"], st["begin"], st["done"], total=st["total"] + 1)
    with pytest.raises(ValueError, match="size mismatch"):
        s.resume(st["step"], st["begin"], st["done"], bytes=st["bytes"] + 4)
    with pytest.raises(ValueError, match="offset mismatch"):
        s.resume(st["step"], st["begin"] + 16, st["done"])
    with pytest.raises(ValueError, match="out of range"):
        s.resume(len(s.steps) + 1, st["begin"], st["done"])


def test_conduct_resume_skips_completed_ranges_and_shards():
    from convert.conduct import conduct
    from made_up import unigram

    config, weights = synthetic_weights(dim=32, hidden_dim=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=64, seq_len=32)
    tensors, published = hugging_face(config, weights, True)
    names = list(tensors.keys())
    mid = len(names) // 2
    shard1 = safetensors_file({k: tensors[k] for k in names[:mid]}, "F32")
    shard2 = safetensors_file({k: tensors[k] for k in names[mid:]}, "F32")
    index = json.dumps({"weight_map": {
        **{k: "model-00001-of-00002.safetensors" for k in names[:mid]},
        **{k: "model-00002-of-00002.safetensors" for k in names[mid:]},
    }})
    files = {
        "config.json": json.dumps(published),
        "tokenizer.json": unigram(64),
        "model.safetensors.index.json": index,
        "model-00001-of-00002.safetensors": shard1,
        "model-00002-of-00002.safetensors": shard2,
    }

    def drive(make, stop_after_shard1=False):
        gen = conduct({"weights": "model.safetensors"}, **make)
        ans = None
        seen_streams = []
        partial = None
        while True:
            req = gen.send(ans)
            kind = req[0]
            if kind == "text":
                ans = files.get(req[2])
            elif kind == "bytes":
                val = files.get(req[2])
                ans = val.encode("utf-8") if isinstance(val, str) else val
            elif kind == "range":
                raw = files.get(req[2])
                if raw is None:
                    ans = None
                else:
                    ans = (raw[req[3]:req[4]], len(raw))
            elif kind == "stream":
                _, _, name, begin, end, before, total, feed = req
                seen_streams.append((name, begin, end, before, total))
                feed(files[name][begin:end])
                if stop_after_shard1 and name == "model-00001-of-00002.safetensors":
                    partial = feed.__self__.state, bytearray(feed.__self__.checkpoint)
                    gen.close()
                    return partial, seen_streams
                ans = None
            elif kind == "done":
                return (bytes(req[1].checkpoint) if req[1].checkpoint is not None else None), seen_streams
            else:
                raise AssertionError(f"Unexpected request: {req}")

    full_bytes, full_streams = drive({"dtype": "int8", "max_seq_len": 32})
    assert len(full_streams) == 2

    (saved_state, partial_buf), first_streams = drive({"dtype": "int8", "max_seq_len": 32}, stop_after_shard1=True)
    assert len(first_streams) == 1

    # Resume from saved_state: shard 1 must be skipped completely, and `before` must equal shard 1's data length!
    class _MemSink:
        def __init__(self, initial):
            self.buf = bytearray(initial)
        def open(self, size, header, dtype, form):
            assert size == len(self.buf)
        def write(self, offset, data):
            mv = memoryview(data).cast("B")
            self.buf[offset:offset + len(mv)] = mv

    sink = _MemSink(partial_buf)
    _, resumed_streams = drive({"dtype": "int8", "max_seq_len": 32, "resume": saved_state, "sink": sink})
    assert len(resumed_streams) == 1
    assert resumed_streams[0][0] == "model-00002-of-00002.safetensors"
    assert resumed_streams[0][3] == full_streams[1][3]  # `before` matches shard 1 length
    assert bytes(sink.buf) == full_bytes


def test_conduct_on_state_and_midstream_resume_bit_exact():
    import json
    from convert.conduct import conduct
    from made_up import hugging_face, synthetic_weights
    from test_convert import safetensors_file

    settings, weights = synthetic_weights(n_kv_heads=2, shared=False)
    tensors, config = hugging_face(settings, weights, False)
    st = safetensors_file(tensors)
    cfg_text = json.dumps(config)
    from conftest import pack_tokenizer, tiny_vocab
    tok_bytes = pack_tokenizer(tiny_vocab(config["vocab_size"]))
    # Build minimal tokenizer.json
    vocab_map = {f"t{i}": i for i in range(config["vocab_size"])}
    tok_json = json.dumps({
        "version": "1.0",
        "added_tokens": [],
        "model": {"type": "Unigram", "vocab": [[k, -1.0] for k in vocab_map], "unk_id": 0},
    })

    def run_conduct(resume=None, fail_after=None, shared_buf=None):
        saved_states = []
        buf = bytearray() if shared_buf is None else shared_buf

        class _Sink:
            def open(self, size, header, dtype, form):
                if len(buf) < size:
                    buf.extend(bytes(size - len(buf)))
            def write(self, offset, data):
                raw = bytes(data)
                buf[offset:offset + len(raw)] = raw

        make = {"dtype": "int8", "max_seq_len": 128, "sink": _Sink()}
        if resume is not None:
            make["resume"] = resume
        if fail_after is not None:
            make["on_state"] = lambda st_dict: saved_states.append(dict(st_dict))
        steps = conduct({"weights": "model.safetensors"}, **make)
        req = next(steps)
        chunks_fed = 0
        while req[0] not in ("done", "missing"):
            kind = req[0]
            if kind == "text":
                name = req[2]
                ans = cfg_text if name == "config.json" else tok_json if name == "tokenizer.json" else None
            elif kind == "bytes":
                name = req[2]
                ans = tok_json.encode() if name == "tokenizer.json" else None
            elif kind == "range":
                _, _, _, begin, end = req
                ans = (st[begin:end], len(st))
            elif kind == "stream":
                _, _, _, begin, end, _, _, feed = req
                pos = begin
                step = max(1, (end - begin) // 4)
                while pos < end:
                    nxt = min(end, pos + step)
                    feed(st[pos:nxt])
                    pos = nxt
                    chunks_fed += 1
                    if fail_after is not None and chunks_fed >= fail_after:
                        return buf, saved_states[-1]
                ans = None
            else:
                ans = None
            req = steps.send(ans)
        assert req[0] == "done"
        return buf, None

    full_buf, _ = run_conduct()
    partial_buf, state = run_conduct(fail_after=2)
    assert state is not None and 0 < state["done"] < state["total"]
    resumed_buf, _ = run_conduct(resume=state, shared_buf=partial_buf)
    assert bytes(resumed_buf) == bytes(full_buf)
