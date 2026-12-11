"""tests/unit/test_stream_peak_memory.py (T1128):
Peak memory usage measurement and upper-bound guard for multi-shard Safetensors streaming
conversion in convert/stream.py (`Stream` + `sink`).
"""
import gc
import struct
import sys
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from convert.stream import Stream


def _make_multishard_llama(n_layers: int, dim: int = 256, hidden: int = 512, vocab: int = 1024, n_shards: int = 4):
    """Build a synthetic multi-shard Llama Safetensors merged header and shard byte streams."""
    config = {
        "model_type": "llama",
        "hidden_size": dim,
        "intermediate_size": hidden,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": vocab,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": True,
    }
    rng = np.random.default_rng(1128 + n_layers)

    def _f32(shape):
        return (rng.standard_normal(shape, dtype=np.float32) * 0.05).astype(np.float32)

    tensor_specs: list[tuple[str, tuple[int, ...]]] = [
        ("model.embed_tokens.weight", (vocab, dim)),
        ("model.norm.weight", (dim,)),
    ]
    for i in range(n_layers):
        tensor_specs.extend([
            (f"model.layers.{i}.input_layernorm.weight", (dim,)),
            (f"model.layers.{i}.post_attention_layernorm.weight", (dim,)),
            (f"model.layers.{i}.self_attn.q_proj.weight", (dim, dim)),
            (f"model.layers.{i}.self_attn.k_proj.weight", (dim, dim)),
            (f"model.layers.{i}.self_attn.v_proj.weight", (dim, dim)),
            (f"model.layers.{i}.self_attn.o_proj.weight", (dim, dim)),
            (f"model.layers.{i}.mlp.gate_proj.weight", (hidden, dim)),
            (f"model.layers.{i}.mlp.up_proj.weight", (hidden, dim)),
            (f"model.layers.{i}.mlp.down_proj.weight", (dim, hidden)),
        ])

    # Partition tensors across n_shards with cumulative virtual offsets (as conduct.several() does)
    header = {}
    shards: list[bytes] = []
    per_shard = max(1, (len(tensor_specs) + n_shards - 1) // n_shards)
    cursor = 0
    for s_idx in range(n_shards):
        part_specs = tensor_specs[s_idx * per_shard : (s_idx + 1) * per_shard]
        buf = bytearray()
        for name, shape in part_specs:
            raw = _f32(shape).tobytes()
            header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [cursor, cursor + len(raw)]}
            buf += raw
            cursor += len(raw)
        shards.append(bytes(buf))
    return config, header, shards, cursor


class _CountingSink:
    """Streaming sink mimicking OPFS writer: records byte offsets and hashes without holding full output."""

    def __init__(self):
        self.total_written = 0
        self.writes = 0
        self.opened = False

    def open(self, header, dtype, form, said=None):
        self.opened = True

    def write(self, offset, data):
        self.total_written += len(memoryview(data).cast("B"))
        self.writes += 1


def _run_stream_with_peak(n_layers: int, n_shards: int, chunk_bytes: int = 262_144, piece: int = 131_072):
    config, header, shards, total_in = _make_multishard_llama(n_layers=n_layers, n_shards=n_shards)
    sink = _CountingSink()
    gc.collect()
    tracemalloc.start()
    try:
        stream = Stream(header, 0, config, "int8", 128, sink=sink, piece=piece)
        max_pending = 0
        for shard in shards:
            for pos in range(0, len(shard), chunk_bytes):
                stream.feed(shard[pos : pos + chunk_bytes])
                if len(stream.pending) > max_pending:
                    max_pending = len(stream.pending)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert sink.opened
    assert stream.done == stream.total
    assert len(stream.pending) == 0
    assert sink.total_written > 0
    return peak, current, max_pending, total_in


def test_multishard_stream_peak_memory_bounded_and_sublinear():
    # Small (4 layers, 2 shards) vs Large (16 layers, 4 shards, ~25 MiB raw F32 input)
    peak_small, _cur_s, max_pend_s, in_small = _run_stream_with_peak(n_layers=4, n_shards=2)
    peak_large, _cur_l, max_pend_l, in_large = _run_stream_with_peak(n_layers=16, n_shards=4)

    assert in_large > 3 * in_small
    # Peak Python heap during 4x larger multi-shard stream must stay well below total input size
    assert peak_large < in_large * 0.75, f"Peak memory {peak_large:,} B too high for {in_large:,} B input"
    # Peak memory must not grow proportionally with shard/layer count (O(1) streaming overhead)
    assert peak_large < peak_small * 2.0 + 4 * 1024 * 1024, (
        f"Peak memory grew excessively: small={peak_small:,} B -> large={peak_large:,} B"
    )
    # Pending buffer must drain promptly after each piece/tensor
    assert max_pend_l <= 2 * 1024 * 1024, f"max pending buffer {max_pend_l:,} B exceeded 2 MiB budget"
    assert max_pend_s <= 2 * 1024 * 1024


def test_multishard_stream_sink_matches_inmemory_buffer_bit_exact():
    config, header, shards, _total = _make_multishard_llama(n_layers=2, n_shards=3, dim=64, hidden=128, vocab=256)
    stream_mem = Stream(header, 0, config, "int8", 64, piece=4096)
    for shard in shards:
        stream_mem.feed(shard)

    captured = bytearray(stream_mem.size("int8"))

    class _BufSink:
        def open(self, header, dtype, form, said=None):
            pass

        def write(self, offset, data):
            mv = memoryview(data).cast("B")
            captured[offset : offset + len(mv)] = mv

    stream_sink = Stream(header, 0, config, "int8", 64, sink=_BufSink(), piece=4096)
    for shard in shards:
        for pos in range(0, len(shard), 1024):
            stream_sink.feed(shard[pos : pos + 1024])

    assert bytes(captured) == bytes(stream_mem.out)
    # Header magic / dims intact
    assert struct.unpack_from("<i", captured, 0)[0] == 64
