# tests/unit/test_t305.py: T305 (add_bos=False and prefixed="never": neither BOS nor dummy prefix).
from engine.model import Llama

from tests.make.made_up import checkpoint, header_of, pack_tokenizer, synthetic_weights, tiny_vocab


def make_model(**options):
    config, weights = synthetic_weights(dim=32, hidden_dim=64, vocab_size=320, n_layers=1, n_heads=2, n_kv_heads=2)
    header = header_of(config)
    data = checkpoint(header, {}, "float32", tensor=lambda row: weights[row.name])
    vocab = tiny_vocab(config["vocab_size"])
    return Llama(data, pack_tokenizer(vocab), dtype="float32", **options)


def test_add_bos_false_starts_at_first_prompt_token_without_bos():
    m_without = make_model(bos=1, stop_tokens=(), add_bos=False)
    prompt = "the cat"
    ids = m_without.tokenizer.encode(prompt, m_without.specials, None)
    assert len(ids) >= 2 and ids[0] != 1

    seen = []
    orig_forward = m_without.forward

    def spy(token, pos, need_logits=True):
        seen.append((token, pos))
        return orig_forward(token, pos, need_logits=need_logits)

    m_without.forward = spy
    out = "".join(m_without.generate(prompt, steps=len(ids) + 2, temperature=0.0, echo=False))
    assert seen[0] == (ids[0], 0), f"expected first prompt token {ids[0]} at pos 0, got {seen[0]}"
    assert seen[1] == (ids[1], 1)
    assert len(out) > 0

    m_echo = make_model(bos=1, stop_tokens=(), add_bos=False)
    echoed = "".join(m_echo.generate(prompt, steps=len(ids) + 2, temperature=0.0, echo=True))
    assert echoed.endswith(out) and len(echoed) > len(out)

    m_empty = make_model(bos=1, stop_tokens=(), add_bos=False)
    seen_empty = []
    orig_empty = m_empty.forward
    m_empty.forward = lambda tok, pos, need_logits=True: (seen_empty.append((tok, pos)), orig_empty(tok, pos, need_logits=need_logits))[1]
    list(m_empty.generate("", steps=2, temperature=0.0, echo=False))
    assert seen_empty[0] == (1, 0)


def test_add_bos_false_with_prefixed_never_adds_no_dummy_space():
    m = make_model(bos=1, stop_tokens=(), add_bos=False, prefixed="never")
    assert m.add_bos is False and m.tokenizer.prefixed == "never"
    ids_never = m.tokenizer.encode("cat", m.specials, None)
    assert b"".join(m.tokenizer.decode(1, tid, 1) for tid in ids_never) == b"cat" and len(ids_never) == 3
