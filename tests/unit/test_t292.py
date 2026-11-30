# tests/unit/test_t292.py: T292 activation rounding mode option ("7", "7-out", "7-down", "8").
import pytest

from engine.model import Llama
from engine.plan import ACTIVATIONS, Settings, forward_plan
from tests.made_up import checkpoint, header_of, pack_tokenizer, synthetic_weights, tiny_vocab


def test_activations_option_propagates_to_plan():
    config, weights = synthetic_weights(dim=32, hidden_dim=64, vocab_size=320, n_layers=1, n_heads=2, n_kv_heads=2)
    header = header_of(config)
    data = checkpoint(header, {}, "int8", tensor=lambda row: weights[row.name])
    vocab = pack_tokenizer(tiny_vocab(320))
    for mode in ACTIVATIONS:
        seen = {}
        class Ext:
            size = len(data)
            def read(self, offset, length): return data[offset:offset + length]
            def start(self, plan):
                seen["activations"] = plan["activations"]
                return type("E", (), {"forward": lambda *a: None, "bind": lambda *a: None, "backend": "test"})()
        Llama(None, vocab, dtype="int8", activations=mode, backend=Ext())
        assert seen["activations"] == mode


def test_unknown_activations_mode_refused():
    config, weights = synthetic_weights(dim=32, hidden_dim=64, vocab_size=320, n_layers=1, n_heads=2, n_kv_heads=2)
    header = header_of(config)
    data = checkpoint(header, {}, "int8", tensor=lambda row: weights[row.name])
    vocab = pack_tokenizer(tiny_vocab(320))
    class Ext:
        size = len(data)
        def read(self, offset, length): return data[offset:offset + length]
        def start(self, plan): return None
    with pytest.raises(ValueError, match="Unsupported activations"):
        Llama(None, vocab, dtype="int8", activations="5", backend=Ext())
