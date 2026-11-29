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
