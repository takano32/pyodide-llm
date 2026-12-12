"""T1186: OPFS random-access latency and LRU cache hit-rate telemetry tests for `expert_index.py`."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from engine.expert_index import (
    ExpertCache,
    build_expert_index,
)
from engine.layout import Row


def _moe_rows(n_layers: int = 2, experts: int = 8, dim: int = 64, expert_dim: int = 128) -> list[Row]:
    return [
        Row(name="token_embedding_table", role="embedding", shape=(256, dim), per=None, kind=None),
        Row(name="moe_w1", role="matrix", shape=(n_layers, experts, expert_dim, dim), per="every", kind=None),
        Row(name="moe_w2", role="matrix", shape=(n_layers, experts, dim, expert_dim), per="every", kind=None),
        Row(name="moe_w3", role="matrix", shape=(n_layers, experts, expert_dim, dim), per="every", kind=None),
    ]


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def __call__(self) -> float:
        return self.now


def test_lru_hit_rate_and_latency_percentiles_float32() -> None:
    index = build_expert_index(_moe_rows(n_layers=2, experts=8), dtype="float32")
    buf = bytes(range(256)) * ((index.total_bytes // 256) + 1)
    clock = _FakeClock()

    # Deterministic simulated OPFS latency: 0.4ms seek + 100 MB/s transfer
    def reader(offset: int, length: int) -> bytes:
        clock.advance(0.0004 + length / (100.0 * 1024 * 1024))
        return buf[offset : offset + length]

    cache = ExpertCache(index, capacity_slots=4, reader=reader, clock=clock)

    # Skewed routing trace: hot experts (0,0), (0,1), (1,0) repeat heavily; (0,2), (0,3), (0,4) cause eviction
    trace = [
        (0, 0), (0, 1), (1, 0), (0, 0), (0, 1),  # 3 misses, 2 hits
        (0, 2), (0, 0), (0, 1),                  # 1 miss (fills cap=4), 2 hits
        (0, 3), (0, 0),                          # 1 miss (evicts (1,0)), 1 hit
        (1, 0), (0, 0),                          # 1 miss (evicts (0,2)), 1 hit
    ]
    stats = cache.benchmark_trace(trace)

    assert stats.requests == 12
    assert stats.hits == 6
    assert stats.misses == 6
    assert stats.evictions == 2
    assert stats.cached_slots == 4
    assert stats.read_ops == 6 * 3  # float32 has no separate scale reads
    assert stats.bytes_read == 6 * index.slots[0].total_bytes
    assert stats.hit_rate == pytest.approx(0.5)
    assert stats.p50_miss_latency_ms > 0.0
    assert stats.p95_miss_latency_ms >= stats.p50_miss_latency_ms
    assert stats.max_miss_latency_ms >= stats.p95_miss_latency_ms
    assert stats.effective_bandwidth_mb_s > 0.0

    # JSON serialization contract
    as_json = json.loads(json.dumps(stats.to_dict()))
    assert as_json["hit_rate"] == pytest.approx(0.5)
    assert as_json["evictions"] == 2


def test_int8_quantized_expert_reads_values_and_scales() -> None:
    index = build_expert_index(_moe_rows(n_layers=2, experts=4, dim=64, expert_dim=128), dtype="int8")
    buf = bytearray(index.total_bytes)
    for i in range(len(buf)):
        buf[i] = i % 251
    clock = _FakeClock()

    def reader(offset: int, length: int) -> bytes:
        clock.advance(0.0005)
        return bytes(buf[offset : offset + length])

    cache = ExpertCache(index, capacity_slots=2, reader=reader, clock=clock)
    payload_first = cache.fetch(0, 1)
    payload_second = cache.fetch(0, 1)
    assert payload_first == payload_second
    assert len(payload_first) == index.slots[1].total_bytes

    stats = cache.telemetry()
    assert stats.requests == 2
    assert stats.hits == 1
    assert stats.misses == 1
    assert stats.read_ops == 6  # 3 value spans + 3 scale spans for int8
    assert stats.bytes_read == index.slots[1].total_bytes
    assert stats.mean_miss_latency_ms == pytest.approx(3.0)


def test_real_file_random_access_pread_and_clear(tmp_path: Path) -> None:
    index = build_expert_index(_moe_rows(n_layers=1, experts=4, dim=64, expert_dim=64), dtype="float32")
    ckpt = tmp_path / "moe.bin"
    raw = os.urandom(index.total_bytes)
    ckpt.write_bytes(raw)

    fd = os.open(ckpt, os.O_RDONLY)
    try:
        cache = ExpertCache(index, capacity_slots=2, reader=lambda off, n: os.pread(fd, n, off))
        data = cache.fetch(0, 2)
        slot = next(s for s in index.slots if s.layer == 0 and s.expert == 2)
        expected = (
            raw[slot.w1.offset : slot.w1.offset + slot.w1.bytes]
            + raw[slot.w2.offset : slot.w2.offset + slot.w2.bytes]
            + raw[slot.w3.offset : slot.w3.offset + slot.w3.bytes]
        )
        assert data == expected
        assert cache.telemetry().cached_slots == 1
        cache.clear()
        after = cache.telemetry()
        assert after.cached_slots == 0
        assert after.requests == 0
        assert after.bytes_read == 0
    finally:
        os.close(fd)


def test_error_boundaries() -> None:
    index = build_expert_index(_moe_rows(n_layers=1, experts=2), dtype="float32")
    with pytest.raises(ValueError, match="capacity_slots"):
        ExpertCache(index, capacity_slots=0, reader=lambda _o, _n: b"")

    cache = ExpertCache(index, capacity_slots=1, reader=lambda _o, n: b"\x00" * (n - 1))
    with pytest.raises(KeyError):
        cache.fetch(99, 0)
    with pytest.raises(ValueError, match="short read"):
        cache.fetch(0, 0)
