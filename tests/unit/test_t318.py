# tests/unit/test_t318.py: T318 all-position final-normed hidden states (NumPy and ExternalForward).
import numpy as np
from engine.model import Llama

from tests.make.made_up import checkpoint, header_of, pack_tokenizer, synthetic_weights, tiny_vocab


def test_hidden_states_match_classifier_input_and_skip_classifier():
    config, weights = synthetic_weights(dim=32, hidden_dim=64, vocab_size=320, n_layers=2, n_heads=2, n_kv_heads=2)
    header = header_of(config)
    data = checkpoint(header, {}, "float32", tensor=lambda row: weights[row.name])
    vocab = pack_tokenizer(tiny_vocab(320))
    a = Llama(data, vocab, dtype="float32")
    b = Llama(data, vocab, dtype="float32")
    tokens = [1, 7, 13, 21, 5]
    hidden = a.hidden_states(tokens)
    assert hidden.shape == (len(tokens), 32) and hidden.dtype == np.float32
    # Check each position's logits = wcls @ hidden[i] matches forward(tok, i)
    for i, tok in enumerate(tokens):
        want = b.forward(tok, i)
        got = a.wcls @ hidden[i]
        assert np.allclose(got, want, atol=1e-5, rtol=1e-5)
    assert a.hidden_states([]).shape == (0, 32)


def test_external_forward_exposes_hidden_states():
    config, weights = synthetic_weights(dim=32, hidden_dim=64, vocab_size=320, n_layers=1, n_heads=2, n_kv_heads=2)
    header = header_of(config)
    data = checkpoint(header, {}, "int8", tensor=lambda row: weights[row.name])
    vocab = pack_tokenizer(tiny_vocab(320))
    calls = []

    class Ext:
        size = len(data)
        def read(self, offset, length): return data[offset:offset + length]
        def start(self, plan):
            return type("E", (), {
                "backend": "test",
                "bind": lambda *a: None,
                "forward": lambda *a: None,
                "forwardHidden": lambda self, toks, pos: (calls.append((toks, pos)), np.arange(len(toks) * 32, dtype=np.float32))[1],
            })()

    m = Llama(None, vocab, dtype="int8", backend=Ext())
    out = m.hidden_states([3, 4, 5], pos=2)
    assert out.shape == (3, 32) and out.dtype == np.float32
    assert calls == [([3, 4, 5], 2)]
