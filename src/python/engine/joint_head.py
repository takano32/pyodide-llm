# engine/joint_head.py (T319): Clef / typed-decision JointSchemaHead in pure NumPy.
# Ported from Cloudflare/clef-flash's joint_schema_model.py (EvidenceRoutingLayer, JointSchemaHead) using exact
# erf-based GELU (engine.layers.gelu_erf) and loading directly from joint_head.safetensors (BF16/F16/F32) or a dict.
import json
import math
import struct

import numpy as np

from engine.layers import gelu_erf


def _softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _sigmoid(x):
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))


def _l2_normalize(x, eps=1e-12):
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    return x / np.maximum(norm, np.float32(eps))


def _linear(x, weight, bias=None):
    out = x @ weight.T
    return out + bias if bias is not None else out


def _multihead_attention(q_in, k_in, v_in, in_w, in_b, out_w, out_b, heads):
    """PyTorch nn.MultiheadAttention(width, heads, batch_first=True) for unbatched (S, D) arrays."""
    width = q_in.shape[-1]
    head_dim = width // heads
    wq, wk, wv = in_w[:width], in_w[width:2 * width], in_w[2 * width:]
    bq, bk, bv = in_b[:width], in_b[width:2 * width], in_b[2 * width:]

    q = _linear(q_in, wq, bq).reshape(-1, heads, head_dim).transpose(1, 0, 2)  # (H, Sq, Hd)
    k = _linear(k_in, wk, bk).reshape(-1, heads, head_dim).transpose(1, 0, 2)  # (H, Sk, Hd)
    v = _linear(v_in, wv, bv).reshape(-1, heads, head_dim).transpose(1, 0, 2)  # (H, Sk, Hd)

    scores = (q @ k.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(head_dim))
    attn = _softmax(scores, axis=-1)
    ctx = (attn @ v).transpose(1, 0, 2).reshape(-1, width)
    return _linear(ctx, out_w, out_b)


def _bf16_to_f32(raw_bytes, shape):
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def load_safetensors_weights(data):
    """Read a safetensors buffer (BF16, F16, or F32) into a dict of float32 NumPy arrays."""
    buf = memoryview(data)
    header_len = struct.unpack_from("<Q", buf, 0)[0]
    header = json.loads(bytes(buf[8:8 + header_len]).decode("utf-8"))
    base = 8 + header_len
    weights = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        shape = tuple(meta["shape"])
        dtype = meta["dtype"]
        chunk = buf[base + start:base + end]
        if dtype == "BF16":
            arr = _bf16_to_f32(chunk, shape)
        elif dtype == "F16":
            arr = np.frombuffer(chunk, dtype=np.float16).reshape(shape).astype(np.float32)
        elif dtype == "F32":
            arr = np.frombuffer(chunk, dtype=np.float32).reshape(shape).copy()
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {name!r}")
        weights[name] = arr
    return weights


class JointSchemaHead:
    """NumPy implementation of Cloudflare/clef-flash's JointSchemaHead (T319)."""

    def __init__(self, weights, config):
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.hidden_size = int(config["hidden_size"])
        self.width = int(config["width"])
        self.routing_layers = int(config["routing_layers"])
        self.layers = int(config["layers"])
        self.heads = int(config["heads"])
        self.feedforward = int(config["feedforward"])

    @classmethod
    def from_safetensors(cls, data, config):
        return cls(load_safetensors_weights(data), config)

    def _ln(self, x, prefix):
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return ((x - mean) / np.sqrt(var + np.float32(1e-5)) * self.weights[prefix + ".weight"]
                + self.weights[prefix + ".bias"]).astype(np.float32)

    def _routing_layer(self, index, queries, memory):
        p = f"evidence_layers.{index}."
        nq = self._ln(queries, p + "query_norm")
        nm = self._ln(memory, p + "memory_norm")
        routed = _multihead_attention(
            nq, nm, nm,
            self.weights[p + "attention.in_proj_weight"],
            self.weights[p + "attention.in_proj_bias"],
            self.weights[p + "attention.out_proj.weight"],
            self.weights[p + "attention.out_proj.bias"],
            self.heads,
        )
        queries = queries + routed
        fn = self._ln(queries, p + "feedforward_norm")
        h = gelu_erf(_linear(fn, self.weights[p + "feedforward.0.weight"], self.weights[p + "feedforward.0.bias"]))
        out = _linear(h, self.weights[p + "feedforward.3.weight"], self.weights[p + "feedforward.3.bias"])
        return queries + out

    def _decoder_layer(self, index, fields, memory):
        """PyTorch TransformerDecoderLayer(norm_first=True, activation='gelu')."""
        p = f"layers.{index}."
        n1 = self._ln(fields, p + "norm1")
        sa = _multihead_attention(
            n1, n1, n1,
            self.weights[p + "self_attn.in_proj_weight"],
            self.weights[p + "self_attn.in_proj_bias"],
            self.weights[p + "self_attn.out_proj.weight"],
            self.weights[p + "self_attn.out_proj.bias"],
            self.heads,
        )
        fields = fields + sa

        n2 = self._ln(fields, p + "norm2")
        ca = _multihead_attention(
            n2, memory, memory,
            self.weights[p + "multihead_attn.in_proj_weight"],
            self.weights[p + "multihead_attn.in_proj_bias"],
            self.weights[p + "multihead_attn.out_proj.weight"],
            self.weights[p + "multihead_attn.out_proj.bias"],
            self.heads,
        )
        fields = fields + ca

        n3 = self._ln(fields, p + "norm3")
        h = gelu_erf(_linear(n3, self.weights[p + "linear1.weight"], self.weights[p + "linear1.bias"]))
        ff = _linear(h, self.weights[p + "linear2.weight"], self.weights[p + "linear2.bias"])
        return fields + ff

    def forward(self, hidden_states, record, lexical_options):
        """Compute per-question option logits from (seq_len, hidden_size) hidden states.

        hidden_states: float32 array of shape (seq_len, hidden_size) from Llama.hidden_states() (T318).
        record: EncodedRecord (T320).
        lexical_options: list of (n_options, hidden_size) float32 arrays from option_rows() (T320).
        Returns: list of 1D float32 logit arrays, one per question in record.questions.
        """
        w = self.weights
        seq_hidden = self._ln(np.asarray(hidden_states, dtype=np.float32), "hidden_norm")
        memory = _linear(seq_hidden, w["memory_projection.weight"])
        global_vector = seq_hidden[-1]

        question_vectors = np.stack(
            [seq_hidden[q.question_span[0]:q.question_span[1]].mean(axis=0) for q in record.questions],
            axis=0,
        )
        type_ids = np.array([q.question_type for q in record.questions], dtype=np.int64)

        option_contexts = []
        option_counts = []
        for q in record.questions:
            ctx = np.stack([seq_hidden[s:e].mean(axis=0) for s, e in q.option_spans], axis=0)
            option_contexts.append(ctx)
            option_counts.append(len(q.option_spans))

        option_queries = []
        for qi, (ctx, lex) in enumerate(zip(option_contexts, lexical_options, strict=False)):
            q_proj = _linear(question_vectors[qi], w["option_question_projection.weight"])
            option_queries.append(
                _linear(ctx, w["option_context_projection.weight"])
                + _linear(np.asarray(lex, dtype=np.float32), w["option_lexical_projection.weight"])
                + q_proj[None, :]
            )
        routed_options = np.concatenate(option_queries, axis=0)
        for i in range(self.routing_layers):
            routed_options = self._routing_layer(i, routed_options, memory)

        splits = np.cumsum(option_counts[:-1]) if len(option_counts) > 1 else []
        split_options = list(np.split(routed_options, splits, axis=0))

        base_fields = _linear(question_vectors, w["question_projection.weight"])
        option_summaries = []
        scale = np.float32(1.0 / math.sqrt(self.width))
        for field, opts in zip(base_fields, split_options, strict=False):
            rw = _softmax((opts @ field) * scale, axis=0)
            option_summaries.append(np.sum(rw[:, None] * opts, axis=0))

        fields = (
            base_fields
            + self._ln(np.stack(option_summaries, axis=0), "option_summary_norm")
            + _linear(global_vector, w["global_projection.weight"])[None, :]
            + w["type_embedding.weight"][type_ids]
        )
        for i in range(self.layers):
            fields = self._decoder_layer(i, fields, memory)
        fields = self._ln(fields, "field_norm")

        prior_scale = np.float32(math.exp(min(float(np.asarray(w["prior_logit_scale"]).flat[0]), math.log(100.0))))
        joint_scale = np.float32(math.exp(min(float(np.asarray(w["joint_logit_scale"]).flat[0]), math.log(100.0))))
        gate = _sigmoid(np.float32(np.asarray(w["residual_gate"]).flat[0]))

        record_logits = []
        for qi, (field, lex, routed) in enumerate(zip(fields, lexical_options, split_options, strict=False)):
            anchor = _l2_normalize(question_vectors[qi] + global_vector, eps=1e-12)
            lexical_anchor = _l2_normalize(np.asarray(lex, dtype=np.float32), eps=1e-12)
            prior = prior_scale * (lexical_anchor @ anchor)

            options = self._ln(routed, "option_norm")
            repeated_field = np.broadcast_to(field[None, :], options.shape)
            cosine = np.sum(
                _l2_normalize(repeated_field, eps=1e-8) * _l2_normalize(options, eps=1e-8),
                axis=-1,
            )
            features = np.concatenate(
                [repeated_field, options, repeated_field * options, np.abs(repeated_field - options)],
                axis=-1,
            )
            r0 = gelu_erf(_linear(features, w["residual_scorer.0.weight"], w["residual_scorer.0.bias"]))
            residual = _linear(r0, w["residual_scorer.3.weight"], w["residual_scorer.3.bias"])[:, 0]
            joint = joint_scale * cosine + residual
            record_logits.append((prior + gate * joint).astype(np.float32))
        return record_logits

    def probabilities(self, hidden_states, record, lexical_options):
        """Return {question_id: {option_id: probability}} for every question in record."""
        logits_list = self.forward(hidden_states, record, lexical_options)
        out = {}
        for q, logits in zip(record.questions, logits_list, strict=False):
            probs = _softmax(logits, axis=0)
            out[q.question_id] = {opt_id: float(p) for opt_id, p in zip(q.option_ids, probs, strict=False)}
        return out
