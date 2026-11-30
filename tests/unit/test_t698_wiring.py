"""T698: End-to-end wiring tests for MLX 4-bit conduct, engine.decide (Joint & Pointer), and mmproj video."""
from __future__ import annotations

import json
import struct
import numpy as np

from convert.mlx import is_mlx_quantized, mlx_to_safetensors_bytes, quantize_mlx_affine
from engine.decide import evaluate_decision
from engine.mmproj import generate_with_video
from engine.pointer_head import PointerHead


def _pack_safetensors(tensors: dict[str, np.ndarray]) -> bytes:
    header = {}
    chunks = []
    offset = 0
    dtype_map = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.uint32): "U32",
    }
    for name, arr in tensors.items():
        c = np.ascontiguousarray(arr)
        blob = c.tobytes()
        header[name] = {"dtype": dtype_map[c.dtype], "shape": list(c.shape), "data_offsets": [offset, offset + len(blob)]}
        chunks.append(blob)
        offset += len(blob)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hb)) + hb + b"".join(chunks)


def test_mlx_is_quantized_and_dequantizes_to_standard_safetensors():
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.2, size=(16, 64)).astype(np.float32)
    packed, scales, biases = quantize_mlx_affine(w, group_size=64, bits=4)
    raw = _pack_safetensors({
        "language_model.model.layers.0.self_attn.q_proj.weight": packed,
        "language_model.model.layers.0.self_attn.q_proj.scales": scales,
        "language_model.model.layers.0.self_attn.q_proj.biases": biases,
    })
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + hlen])
    assert is_mlx_quantized({"quantization": {"bits": 4, "group_size": 64}}, hdr)
    assert not is_mlx_quantized({}, {"model.embed_tokens.weight": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}})

    plain = mlx_to_safetensors_bytes(raw, group_size=64, bits=4)
    plen = struct.unpack("<Q", plain[:8])[0]
    phdr = json.loads(plain[8:8 + plen])
    assert "model.layers.0.self_attn.q_proj.weight" in phdr
    assert phdr["model.layers.0.self_attn.q_proj.weight"]["dtype"] == "F32"
    assert phdr["model.layers.0.self_attn.q_proj.weight"]["shape"] == [16, 64]


def test_evaluate_decision_pointer_head_wiring():
    dim = 8

    from engine.pointer_head import SPECIAL
    special_map = {tok: 100 + i for i, tok in enumerate(SPECIAL)}

    class DummyTok:
        def encode(self, text, specials=()):
            if text in special_map:
                return [special_map[text]]
            return [max(1, (sum(ord(c) for c in text) % 50))]

    class DummyModel:
        def __init__(self):
            self.tokenizer = DummyTok()
            self.x = np.zeros(dim, dtype=np.float32)

        def forward(self, tok, pos, need_logits=False):
            v = np.zeros(dim, dtype=np.float32)
            v[tok % dim] = 1.0
            v[(pos + 1) % dim] += 0.5
            self.x = v
            return None

        def forward_hidden(self, tok, pos):
            self.forward(tok, pos)
            return self.x.copy()

        def hidden_states(self, seq, pos=0):
            return np.stack([self.forward_hidden(int(tok), pos + i) for i, tok in enumerate(seq)], axis=0)

    head = PointerHead({
        "q.weight": np.eye(dim, dtype=np.float32),
        "k.weight": np.eye(dim, dtype=np.float32),
    })
    req = {
        "state": "Refund requested",
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "Next action?",
                "criteria": {"approve": "Approve refund", "deny": "Deny refund"},
            }
        },
    }
    out = evaluate_decision(DummyModel(), req, head_kind="pointer", head=head)
    assert "action" in out["answers"]
    probs = out["answers"]["action"]["probabilities"]
    assert set(probs.keys()) == {"approve", "deny"}
    assert abs(sum(probs.values()) - 1.0) < 1e-5


def test_evaluate_decision_joint_head_wiring():
    dim = 8
    vocab = 64

    class DummyTok:
        def encode(self, text, specials=()):
            return [max(1, (ord(c) % (vocab - 1))) for c in text[:4]] or [1]

    class DummyModel:
        def __init__(self):
            self.tokenizer = DummyTok()
            self.output_embedding = np.eye(vocab, dim, dtype=np.float32)

        def forward_hidden(self, tok, pos):
            v = np.zeros(dim, dtype=np.float32)
            v[(tok + pos) % dim] = 1.0
            return v

    class StubJointHead:
        def probabilities(self, hidden_states, record, lexical_options):
            assert hidden_states.shape == (len(record.input_ids), dim)
            assert len(record.questions) == 1
            return {record.questions[0].question_id: {"yes": 0.75, "no": 0.25}}

    record = {
        "state": {"ticket": "late delivery"},
        "questions": {"refund": {"type": "noul", "prompt": "Refund?"}},
    }
    out = evaluate_decision(DummyModel(), record, head_kind="joint", head=StubJointHead())
    assert out == {"refund": {"yes": 0.75, "no": 0.25}}


def test_generate_with_video_wires_encode_video(monkeypatch):
    import engine.mmproj as mmproj_mod

    class FakeVision:
        merge_size = 2

        def preprocess(self, img, max_size=None):
            return img, 4, 4

        def encode(self, img, max_size=None):
            return np.ones((4, 8), dtype=np.float32)

    monkeypatch.setattr(mmproj_mod, "_cached_mmproj", lambda _b: FakeVision())

    class FakeTok:
        def encode(self, text, specials=()):
            return [1, 2]

        def decode(self, prev, tok, bos=1):
            return b"ok" if tok == 3 else b""

    class FakeSampler:
        def drawing(self, sampling, rng):
            called = [0]
            def draw(logits, history, written):
                called[0] += 1
                return 3 if called[0] == 1 else 2
            return draw

    class FakeModel:
        seq_len = 64
        bos = 1
        eos = 2
        stop_tokens = ()
        specials = ()
        tokenizer = FakeTok()
        sampler = FakeSampler()
        seen_vis_len = 0

        def forward(self, tok, pos, need_logits=False):
            return np.zeros(8, dtype=np.float32)

        def forward_embeddings(self, embs, pos=0, need_logits=False):
            self.seen_vis_len = len(embs)
            return np.zeros(8, dtype=np.float32)

    m = FakeModel()
    frames = [bytes(4 * 4 * 4) for _ in range(3)]
    out = "".join(generate_with_video(m, "Describe this video", frames, 4, 4, b"fake-mmproj", steps=4))
    assert out == "ok"
    assert m.seen_vis_len == 8
