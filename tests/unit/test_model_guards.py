"""tests/unit/test_model_guards.py (T1649):
Unit test coverage, state snapshot/restore atomicity, KV snapshot bounds, release cleanup,
and forward_many_logits guards for `src/python/engine/model.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine.model import Llama


def _make_stub_llama(*, list_kv: bool = False, with_recurrent: bool = False) -> Llama:
    m = Llama.__new__(Llama)
    m.vocab_size = 16
    m.seq_len = 8
    m.n_layers = 2
    m.states = ("delta_state",) if with_recurrent else ()
    m.state_at = 0
    m._kv_tokens = [1, 2, 3]
    m._external = object()
    m.external_forward = None
    m.token_embedding_table = np.arange(16 * 4, dtype=np.float16).reshape(16, 4)
    if with_recurrent:
        m.stateful = True
        m.delta_state = np.ones((1, 2, 2), dtype=np.float32) * 3.0
    if list_kv:
        m.key_cache = [np.ones((2, 4, 4), dtype=np.float16), None]
        m.value_cache = [np.ones((2, 4, 4), dtype=np.float16) * 2.0, None]
    else:
        m.key_cache = np.ones((2, 2, 4, 4), dtype=np.float16)
        m.value_cache = np.ones((2, 2, 4, 4), dtype=np.float16) * 2.0
    return m


def test_embedding_dense_and_quantized_tuple():
    m = _make_stub_llama()
    row = m.embedding(2)
    assert row.dtype == np.float32
    np.testing.assert_array_equal(row, np.array([8.0, 9.0, 10.0, 11.0], dtype=np.float32))

    # Quantized tuple table (values, scales)
    q_vals = np.array([[[1, -2, 3, -4]]], dtype=np.int8)
    q_scales = np.array([[[0.5]]], dtype=np.float32)
    q_row = m.embedding(0, table=(q_vals, q_scales))
    np.testing.assert_allclose(q_row, [0.5, -1.0, 1.5, -2.0], atol=1e-6)


def test_release_clears_external_and_kv_tokens():
    m = _make_stub_llama()
    released = []
    m.external_forward = SimpleNamespace(release=lambda: released.append("ok") or "done")
    res = m.release()
    assert res == "done"
    assert released == ["ok"]
    assert m._external is None
    assert m._kv_tokens == []

    m.external_forward = None
    assert m.release() is None


def test_snapshot_and_restore_state_dense_and_list_and_guards():
    m = _make_stub_llama(with_recurrent=True)
    m.state_at = 3
    snap = m.snapshot_state()

    # Mutate model state in place
    m.key_cache.fill(9.0)
    m.delta_state.fill(-5.0)
    m._kv_tokens.append(99)
    m.state_at = 7

    restored_at = m.restore_state(snap)
    assert restored_at == 3
    assert m.state_at == 3
    assert m._kv_tokens == [1, 2, 3]
    assert float(m.key_cache[0, 0, 0, 0]) == 1.0
    assert float(m.delta_state[0, 0, 0]) == 3.0

    # List KV cache roundtrip
    m_list = _make_stub_llama(list_kv=True)
    snap_list = m_list.snapshot_state()
    m_list.key_cache[0].fill(0.0)
    m_list.restore_state(snap_list)
    assert float(m_list.key_cache[0][0, 0, 0]) == 1.0
    assert m_list.key_cache[1] is None

    # Error guards
    with pytest.raises(ValueError, match="must be a dict"):
        m.restore_state("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="keys mismatch"):
        m.restore_state({"recurrent": {}})
    with pytest.raises(ValueError, match="shape mismatch"):
        m.restore_state({"recurrent": {"delta_state": np.zeros((1, 1, 1), dtype=np.float32)}})
    with pytest.raises(ValueError, match="missing dense"):
        m.restore_state({"recurrent": {"delta_state": m.delta_state.copy()}, "key_cache": None, "value_cache": None})
    with pytest.raises(ValueError, match="key_cache shape mismatch"):
        m.restore_state(
            {
                "recurrent": {"delta_state": m.delta_state.copy()},
                "key_cache": np.zeros((1, 2, 4, 4), dtype=np.float16),
                "value_cache": np.zeros((1, 2, 4, 4), dtype=np.float16),
            }
        )


def test_export_and_load_kv_snapshot_roundtrip_and_bounds():
    m = _make_stub_llama(with_recurrent=False)
    blob = m.export_kv_snapshot(model_version="v1", tokenizer_hash="h1", mode="fp16")
    assert len(blob) > 0

    m2 = _make_stub_llama(with_recurrent=False)
    m2.key_cache.fill(0)
    m2.value_cache.fill(0)
    m2._kv_tokens = []
    tokens = m2.load_kv_snapshot(blob, expected_model_version="v1", expected_tokenizer_hash="h1")
    assert tokens == [1, 2, 3]
    assert float(m2.key_cache[0, 0, 0, 0]) == 1.0

    # seq_len exceeded guard
    m2.seq_len = 2
    with pytest.raises(ValueError, match="exceeds model seq_len"):
        m2.load_kv_snapshot(blob, expected_model_version="v1", expected_tokenizer_hash="h1")

    # Non-rewindable recurrent model refuses snapshot export/load
    m_rec = _make_stub_llama(with_recurrent=True)
    with pytest.raises(ValueError, match="unsupported"):
        m_rec.export_kv_snapshot(model_version="v1", tokenizer_hash="h1")
    with pytest.raises(ValueError, match="unsupported"):
        m_rec.load_kv_snapshot(blob)


def test_forward_many_logits_empty_negative_fallback_and_fastpath():
    m = _make_stub_llama()

    # Empty sequence -> (0, vocab_size) float32
    empty = m.forward_many_logits([], pos=0)
    assert empty.shape == (0, 16) and empty.dtype == np.float32

    # Negative pos rejected
    with pytest.raises(ValueError, match="non-negative"):
        m.forward_many_logits([1, 2], pos=-1)

    # Python fallback invokes forward(tok, pos + i)
    seen: list[tuple[int, int]] = []
    m.forward = lambda tok, pos: seen.append((tok, pos)) or np.full(16, float(tok + pos), dtype=np.float32)  # type: ignore[method-assign]
    out = m.forward_many_logits([5, 7], pos=2)
    assert seen == [(5, 2), (7, 3)]
    assert out.shape == (2, 16)
    assert float(out[0, 0]) == 7.0 and float(out[1, 0]) == 10.0

    # External fast path
    m.external_forward = SimpleNamespace(
        engine=SimpleNamespace(forwardManyLogits=lambda seq, pos: np.arange(len(seq) * 16, dtype=np.float32) + pos)
    )
    fast = m.forward_many_logits([1, 2], pos=10)
    assert fast.shape == (2, 16)
    assert float(fast[0, 0]) == 10.0
