"""T319: JointSchemaHead NumPy implementation verified against an independent float64 reference and BF16 safetensors."""
import json
import math
import struct

import numpy as np
from conftest import pack_tokenizer

from engine.joint_head import JointSchemaHead
from engine.schema_record import encode_record, option_rows
from engine.tokenizer import Tokenizer


def _tiny_config():
    return {
        "hidden_size": 16,
        "width": 8,
        "routing_layers": 2,
        "layers": 2,
        "heads": 2,
        "feedforward": 16,
    }


def _make_head_weights(cfg, seed=123):
    rng = np.random.default_rng(seed)
    H, W, FF = cfg["hidden_size"], cfg["width"], cfg["feedforward"]
    norm = lambda n: rng.normal(0, 0.15, n).astype(np.float32)
    ones = lambda n: rng.uniform(0.8, 1.2, (n,)).astype(np.float32)
    w = {
        "hidden_norm.weight": ones(H),
        "hidden_norm.bias": norm((H,)),
        "memory_projection.weight": norm((W, H)),
        "question_projection.weight": norm((W, H)),
        "option_question_projection.weight": norm((W, H)),
        "global_projection.weight": norm((W, H)),
        "option_context_projection.weight": norm((W, H)),
        "option_lexical_projection.weight": norm((W, H)),
        "type_embedding.weight": norm((3, W)),
        "option_summary_norm.weight": ones(W),
        "option_summary_norm.bias": norm((W,)),
        "field_norm.weight": ones(W),
        "field_norm.bias": norm((W,)),
        "option_norm.weight": ones(W),
        "option_norm.bias": norm((W,)),
        "residual_scorer.0.weight": norm((W, 4 * W)),
        "residual_scorer.0.bias": norm((W,)),
        "residual_scorer.3.weight": norm((1, W)),
        "residual_scorer.3.bias": norm((1,)),
        "prior_logit_scale": np.array(0.5, dtype=np.float32),
        "joint_logit_scale": np.array(0.8, dtype=np.float32),
        "residual_gate": np.array(0.2, dtype=np.float32),
    }
    for i in range(cfg["routing_layers"]):
        p = f"evidence_layers.{i}."
        w[p + "query_norm.weight"] = ones(W)
        w[p + "query_norm.bias"] = norm((W,))
        w[p + "memory_norm.weight"] = ones(W)
        w[p + "memory_norm.bias"] = norm((W,))
        w[p + "attention.in_proj_weight"] = norm((3 * W, W))
        w[p + "attention.in_proj_bias"] = norm((3 * W,))
        w[p + "attention.out_proj.weight"] = norm((W, W))
        w[p + "attention.out_proj.bias"] = norm((W,))
        w[p + "feedforward_norm.weight"] = ones(W)
        w[p + "feedforward_norm.bias"] = norm((W,))
        w[p + "feedforward.0.weight"] = norm((FF, W))
        w[p + "feedforward.0.bias"] = norm((FF,))
        w[p + "feedforward.3.weight"] = norm((W, FF))
        w[p + "feedforward.3.bias"] = norm((W,))
    for i in range(cfg["layers"]):
        p = f"layers.{i}."
        for k in ("norm1", "norm2", "norm3"):
            w[p + f"{k}.weight"] = ones(W)
            w[p + f"{k}.bias"] = norm((W,))
        for attn in ("self_attn", "multihead_attn"):
            w[p + f"{attn}.in_proj_weight"] = norm((3 * W, W))
            w[p + f"{attn}.in_proj_bias"] = norm((3 * W,))
            w[p + f"{attn}.out_proj.weight"] = norm((W, W))
            w[p + f"{attn}.out_proj.bias"] = norm((W,))
        w[p + "linear1.weight"] = norm((FF, W))
        w[p + "linear1.bias"] = norm((FF,))
        w[p + "linear2.weight"] = norm((W, FF))
        w[p + "linear2.bias"] = norm((W,))
    return w


def _pack_bf16_safetensors(weights):
    header = {}
    body = bytearray()
    for name, arr in weights.items():
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        bf16 = (f32.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        start = len(body)
        body.extend(bf16)
        header[name] = {"dtype": "BF16", "shape": list(f32.shape), "data_offsets": [start, len(body)]}
    hbytes = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hbytes)) + hbytes + bytes(body)


def _gelu_exact_f64(x):
    vec_erf = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * x * (1.0 + vec_erf(x / math.sqrt(2.0)))


def _ln_f64(x, w, b, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _mha_f64(q_in, k_in, v_in, in_w, in_b, out_w, out_b, heads):
    W = q_in.shape[-1]
    hd = W // heads
    q = (q_in @ in_w[:W].T + in_b[:W]).reshape(-1, heads, hd).transpose(1, 0, 2)
    k = (k_in @ in_w[W:2 * W].T + in_b[W:2 * W]).reshape(-1, heads, hd).transpose(1, 0, 2)
    v = (v_in @ in_w[2 * W:].T + in_b[2 * W:]).reshape(-1, heads, hd).transpose(1, 0, 2)
    scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(hd)
    scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    scores /= scores.sum(axis=-1, keepdims=True)
    ctx = (scores @ v).transpose(1, 0, 2).reshape(-1, W)
    return ctx @ out_w.T + out_b


def _ref_forward(weights, cfg, hidden, record, lex_opts):
    w = {k: v.astype(np.float64) for k, v in weights.items()}
    W, heads = cfg["width"], cfg["heads"]
    sh = _ln_f64(hidden.astype(np.float64), w["hidden_norm.weight"], w["hidden_norm.bias"])
    mem = sh @ w["memory_projection.weight"].T
    gv = sh[-1]
    qv = np.stack([sh[q.question_span[0]:q.question_span[1]].mean(axis=0) for q in record.questions])
    tids = [q.question_type for q in record.questions]
    o_queries, o_counts = [], []
    for qi, (q, lex) in enumerate(zip(record.questions, lex_opts, strict=False)):
        ctx = np.stack([sh[s:e].mean(axis=0) for s, e in q.option_spans])
        o_queries.append(
            ctx @ w["option_context_projection.weight"].T
            + lex.astype(np.float64) @ w["option_lexical_projection.weight"].T
            + (qv[qi] @ w["option_question_projection.weight"].T)[None, :]
        )
        o_counts.append(len(q.option_spans))
    routed = np.concatenate(o_queries, axis=0)
    for i in range(cfg["routing_layers"]):
        p = f"evidence_layers.{i}."
        nq = _ln_f64(routed, w[p + "query_norm.weight"], w[p + "query_norm.bias"])
        nm = _ln_f64(mem, w[p + "memory_norm.weight"], w[p + "memory_norm.bias"])
        routed = routed + _mha_f64(nq, nm, nm, w[p + "attention.in_proj_weight"], w[p + "attention.in_proj_bias"],
                                   w[p + "attention.out_proj.weight"], w[p + "attention.out_proj.bias"], heads)
        fn = _ln_f64(routed, w[p + "feedforward_norm.weight"], w[p + "feedforward_norm.bias"])
        routed = routed + _gelu_exact_f64(fn @ w[p + "feedforward.0.weight"].T + w[p + "feedforward.0.bias"]) @ w[p + "feedforward.3.weight"].T + w[p + "feedforward.3.bias"]
    splits = np.split(routed, np.cumsum(o_counts[:-1]), axis=0)
    base_f = qv @ w["question_projection.weight"].T
    sums = []
    for f, opts in zip(base_f, splits, strict=False):
        sc = (opts @ f) / math.sqrt(W)
        sc = np.exp(sc - sc.max())
        sc /= sc.sum()
        sums.append((sc[:, None] * opts).sum(axis=0))
    fields = base_f + _ln_f64(np.stack(sums), w["option_summary_norm.weight"], w["option_summary_norm.bias"]) \
        + (gv @ w["global_projection.weight"].T)[None, :] + w["type_embedding.weight"][tids]
    for i in range(cfg["layers"]):
        p = f"layers.{i}."
        n1 = _ln_f64(fields, w[p + "norm1.weight"], w[p + "norm1.bias"])
        fields = fields + _mha_f64(n1, n1, n1, w[p + "self_attn.in_proj_weight"], w[p + "self_attn.in_proj_bias"],
                                   w[p + "self_attn.out_proj.weight"], w[p + "self_attn.out_proj.bias"], heads)
        n2 = _ln_f64(fields, w[p + "norm2.weight"], w[p + "norm2.bias"])
        fields = fields + _mha_f64(n2, mem, mem, w[p + "multihead_attn.in_proj_weight"], w[p + "multihead_attn.in_proj_bias"],
                                   w[p + "multihead_attn.out_proj.weight"], w[p + "multihead_attn.out_proj.bias"], heads)
        n3 = _ln_f64(fields, w[p + "norm3.weight"], w[p + "norm3.bias"])
        fields = fields + _gelu_exact_f64(n3 @ w[p + "linear1.weight"].T + w[p + "linear1.bias"]) @ w[p + "linear2.weight"].T + w[p + "linear2.bias"]
    fields = _ln_f64(fields, w["field_norm.weight"], w["field_norm.bias"])
    ps = math.exp(min(float(w["prior_logit_scale"]), math.log(100.0)))
    js = math.exp(min(float(w["joint_logit_scale"]), math.log(100.0)))
    gate = 1.0 / (1.0 + math.exp(-float(w["residual_gate"])))
    out = []
    for qi, (f, lex, r) in enumerate(zip(fields, lex_opts, splits, strict=False)):
        a = qv[qi] + gv
        a = a / max(np.linalg.norm(a), 1e-12)
        la = lex.astype(np.float64)
        la = la / np.maximum(np.linalg.norm(la, axis=-1, keepdims=True), 1e-12)
        prior = ps * (la @ a)
        opts = _ln_f64(r, w["option_norm.weight"], w["option_norm.bias"])
        rf = np.broadcast_to(f[None, :], opts.shape)
        cos = (rf * opts).sum(axis=-1) / np.maximum(np.linalg.norm(rf, axis=-1) * np.linalg.norm(opts, axis=-1), 1e-8)
        feat = np.concatenate([rf, opts, rf * opts, np.abs(rf - opts)], axis=-1)
        res = (_gelu_exact_f64(feat @ w["residual_scorer.0.weight"].T + w["residual_scorer.0.bias"]) @ w["residual_scorer.3.weight"].T + w["residual_scorer.3.bias"])[:, 0]
        out.append(prior + gate * (js * cos + res))
    return out


def test_joint_schema_head_matches_f64_reference_and_bf16_loader():
    pieces = [(-1e9, b"<unk>"), (-1e9, b"<s>"), (-1e9, b"</s>")]
    pieces += [(-1e9, b"<0x%02X>" % b) for b in range(256)]
    pieces += [(-1.0, b"<|im_start|>"), (-1.0, b"<|im_end|>")]
    tok = Tokenizer(pack_tokenizer(pieces), len(pieces), prefixed="never")

    record = {
        "id": "demo",
        "state": {"score": 7, "ok": True},
        "questions": {
            "pass": {"type": "noul", "instructions": "Did it pass?"},
            "tier": {"type": "choice", "instructions": "Which tier?", "criteria": {"a": "Top", "b": "Mid", "c": "Low"}},
        },
    }
    enc = encode_record(tok, record, max_length=4096)
    cfg = _tiny_config()
    rng = np.random.default_rng(9)
    hidden = rng.normal(0, 0.5, (len(enc.input_ids), cfg["hidden_size"])).astype(np.float32)
    lm_head = rng.normal(0, 0.5, (len(tok.vocab), cfg["hidden_size"])).astype(np.float32)
    lex_opts = option_rows(lm_head, enc)

    weights = _make_head_weights(cfg)
    head = JointSchemaHead(weights, cfg)
    got = head.forward(hidden, enc, lex_opts)
    want = _ref_forward(weights, cfg, hidden, enc, lex_opts)
    assert len(got) == 2
    for g, w_ref in zip(got, want, strict=False):
        assert np.allclose(g, w_ref, atol=1e-4, rtol=1e-4)

    # BF16 safetensors round-trip
    bf16_blob = _pack_bf16_safetensors(weights)
    head_bf16 = JointSchemaHead.from_safetensors(bf16_blob, cfg)
    got_bf16 = head_bf16.forward(hidden, enc, lex_opts)
    for g, w_ref in zip(got_bf16, want, strict=False):
        assert np.allclose(g, w_ref, atol=2e-2, rtol=2e-2)

    probs = head.probabilities(hidden, enc, lex_opts)
    assert set(probs.keys()) == {"pass", "tier"}
    assert set(probs["pass"].keys()) == {"true", "false"}
    assert set(probs["tier"].keys()) == {"a", "b", "c"}
    assert abs(sum(probs["pass"].values()) - 1.0) < 1e-6
    assert abs(sum(probs["tier"].values()) - 1.0) < 1e-6
