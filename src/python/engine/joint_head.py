# engine/joint_head.py (T319): Clef / typed-decision JointSchemaHead in pure NumPy.
# Ported from Cloudflare/clef-flash's joint_schema_model.py (EvidenceRoutingLayer, JointSchemaHead) using exact
# erf-based GELU (engine.layers.gelu_erf) and loading directly from joint_head.safetensors (BF16/F16/F32) or a dict.
from __future__ import annotations

import json
import math
import struct
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.layers import gelu_erf


def softmax(x: NDArray[Any], axis: int = -1) -> NDArray[Any]:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return np.asarray(ex / np.sum(ex, axis=axis, keepdims=True), dtype=np.float32)


_softmax = softmax


def _sigmoid(x: np.float32 | NDArray[Any]) -> np.float32 | NDArray[Any]:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))


def _l2_normalize(x: NDArray[Any], eps: float = 1e-12) -> NDArray[Any]:
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    return np.asarray(x / np.maximum(norm, np.float32(eps)), dtype=np.float32)


def _linear(x: NDArray[Any], weight: NDArray[Any], bias: NDArray[Any] | None = None) -> NDArray[Any]:
    out = x @ weight.T
    return out + bias if bias is not None else out


def _multihead_attention(
    q_in: NDArray[Any],
    k_in: NDArray[Any],
    v_in: NDArray[Any],
    in_w: NDArray[Any],
    in_b: NDArray[Any],
    out_w: NDArray[Any],
    out_b: NDArray[Any],
    heads: int,
) -> NDArray[Any]:
    """PyTorch nn.MultiheadAttention(width, heads, batch_first=True) for unbatched (S, D) arrays."""
    width = int(q_in.shape[-1])
    head_dim = width // heads
    wq, wk, wv = in_w[:width], in_w[width:2 * width], in_w[2 * width:]
    bq, bk, bv = in_b[:width], in_b[width:2 * width], in_b[2 * width:]

    q = _linear(q_in, wq, bq).reshape(-1, heads, head_dim).transpose(1, 0, 2)  # (H, Sq, Hd)
    k = _linear(k_in, wk, bk).reshape(-1, heads, head_dim).transpose(1, 0, 2)  # (H, Sk, Hd)
    v = _linear(v_in, wv, bv).reshape(-1, heads, head_dim).transpose(1, 0, 2)  # (H, Sk, Hd)

    scores = (q @ k.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(head_dim))
    attn = softmax(scores, axis=-1)
    ctx = (attn @ v).transpose(1, 0, 2).reshape(-1, width)
    return _linear(ctx, out_w, out_b)


def _bf16_to_f32(raw_bytes: bytes | bytearray | memoryview, shape: tuple[int, ...]) -> NDArray[np.float32]:
    u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def load_safetensors_weights(data: bytes | bytearray | memoryview) -> dict[str, NDArray[np.float32]]:
    """Read a safetensors buffer (BF16, F16, or F32) into a dict of float32 NumPy arrays."""
    buf = memoryview(data)
    header_len = int(struct.unpack_from("<Q", buf, 0)[0])
    header: dict[str, Any] = json.loads(bytes(buf[8:8 + header_len]).decode("utf-8"))
    base = 8 + header_len
    weights: dict[str, NDArray[np.float32]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        shape = tuple(int(dim) for dim in meta["shape"])
        dtype = str(meta["dtype"])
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

    weights: dict[str, NDArray[np.float32]]
    hidden_size: int
    width: int
    routing_layers: int
    layers: int
    heads: int
    feedforward: int

    def __init__(self, weights: Mapping[str, ArrayLike], config: Mapping[str, Any]) -> None:
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.hidden_size = int(config["hidden_size"])
        self.width = int(config["width"])
        self.routing_layers = int(config["routing_layers"])
        self.layers = int(config["layers"])
        self.heads = int(config["heads"])
        self.feedforward = int(config["feedforward"])

    @classmethod
    def from_safetensors(cls, data: bytes | bytearray | memoryview, config: Mapping[str, Any]) -> JointSchemaHead:
        return cls(load_safetensors_weights(data), config)

    def _ln(self, x: NDArray[Any], prefix: str) -> NDArray[np.float32]:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return np.asarray(
            (x - mean) / np.sqrt(var + np.float32(1e-5)) * self.weights[prefix + ".weight"]
            + self.weights[prefix + ".bias"],
            dtype=np.float32,
        )

    def _routing_layer(self, index: int, queries: NDArray[Any], memory: NDArray[Any]) -> NDArray[Any]:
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

    def _decoder_layer(self, index: int, fields: NDArray[Any], memory: NDArray[Any]) -> NDArray[Any]:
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

    def forward(
        self,
        hidden_states: ArrayLike,
        record: Any,
        lexical_options: Sequence[ArrayLike],
    ) -> list[NDArray[np.float32]]:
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

        option_contexts: list[NDArray[Any]] = []
        option_counts: list[int] = []
        for q in record.questions:
            ctx = np.stack([seq_hidden[s:e].mean(axis=0) for s, e in q.option_spans], axis=0)
            option_contexts.append(ctx)
            option_counts.append(len(q.option_spans))

        option_queries: list[NDArray[Any]] = []
        for qi, (ctx, lex) in enumerate(zip(option_contexts, lexical_options, strict=False)):
            q_proj = _linear(question_vectors[qi], w["option_question_projection.weight"])
            option_queries.append(
                _linear(ctx, w["option_context_projection.weight"])
                + _linear(np.asarray(lex, dtype=np.float32), w["option_lexical_projection.weight"])
                + q_proj[None, :]
            )
        routed_options: NDArray[Any] = np.concatenate(option_queries, axis=0)
        for i in range(self.routing_layers):
            routed_options = self._routing_layer(i, routed_options, memory)

        splits: list[int] = [int(v) for v in np.cumsum(option_counts[:-1])] if len(option_counts) > 1 else []
        split_options: list[NDArray[Any]] = list(np.split(routed_options, splits, axis=0))

        base_fields = _linear(question_vectors, w["question_projection.weight"])
        option_summaries: list[NDArray[Any]] = []
        scale = np.float32(1.0 / math.sqrt(self.width))
        for field, opts in zip(base_fields, split_options, strict=False):
            rw = softmax((opts @ field) * scale, axis=0)
            option_summaries.append(np.sum(rw[:, None] * opts, axis=0))

        fields: NDArray[Any] = (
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

        record_logits: list[NDArray[np.float32]] = []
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
            record_logits.append(np.asarray(prior + gate * joint, dtype=np.float32))
        return record_logits

    def probabilities(
        self,
        hidden_states: ArrayLike,
        record: Any,
        lexical_options: Sequence[ArrayLike],
    ) -> dict[str, dict[str, float]]:
        """Return {question_id: {option_id: probability}} for every question in record."""
        logits_list = self.forward(hidden_states, record, lexical_options)
        out: dict[str, dict[str, float]] = {}
        for q, logits in zip(record.questions, logits_list, strict=False):
            probs = softmax(logits, axis=0)
            out[q.question_id] = {opt_id: float(p) for opt_id, p in zip(q.option_ids, probs, strict=False)}
        return out

    def param_count(self) -> int:
        """Return total number of scalar weights held by this joint head."""
        return sum(int(arr.size) for arr in self.weights.values())

    def weight_bytes(self) -> int:
        """Return total stored byte footprint of the joint head float32 weights."""
        return sum(int(arr.nbytes) for arr in self.weights.values())

    def benchmark_multi_token(
        self,
        hidden_states: ArrayLike,
        record: Any,
        lexical_options: Sequence[ArrayLike],
        *,
        backbone_weight_bytes: int = 0,
        repeats: int = 1,
    ) -> tuple[list[NDArray[np.float32]], JointHeadMultiTokenStats]:
        """Benchmark single-pass multi-question joint decoding vs sequential AR passes (T3160.2.3)."""
        if backbone_weight_bytes < 0:
            raise ValueError(f"backbone_weight_bytes must be >= 0, got {backbone_weight_bytes}")
        if repeats < 1:
            raise ValueError(f"repeats must be >= 1, got {repeats}")

        t0 = time.perf_counter()
        logits_list: list[NDArray[np.float32]] = []
        for _ in range(repeats):
            logits_list = self.forward(hidden_states, record, lexical_options)
        elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / float(repeats)

        num_q = len(logits_list)
        total_opts = sum(int(logits.size) for logits in logits_list)
        top1_sum = 0.0
        entropy_sum = 0.0
        for logits in logits_list:
            probs = softmax(logits, axis=0)
            top1_sum += float(np.max(probs))
            safe_p = np.maximum(probs, np.float32(1e-12))
            entropy_sum += float(-np.sum(probs * np.log(safe_p)))

        head_bytes = self.weight_bytes()
        if backbone_weight_bytes > 0 and num_q > 0:
            baseline_bytes = float(num_q * backbone_weight_bytes)
            joint_bytes = float(backbone_weight_bytes + head_bytes)
            bw_amp = baseline_bytes / joint_bytes if joint_bytes > 0.0 else 0.0
        else:
            bw_amp = float(num_q)

        stats = JointHeadMultiTokenStats(
            num_questions=num_q,
            total_options=total_opts,
            head_param_count=self.param_count(),
            head_weight_bytes=head_bytes,
            backbone_passes=1 if num_q > 0 else 0,
            autoregressive_equivalent_passes=num_q,
            bw_amplification=bw_amp,
            mean_top1_confidence=(top1_sum / num_q) if num_q > 0 else 0.0,
            mean_entropy=(entropy_sum / num_q) if num_q > 0 else 0.0,
            elapsed_ms=elapsed_ms,
        )
        return logits_list, stats


@dataclass(frozen=True)
class JointHeadMultiTokenStats:
    """Memory-bandwidth and confidence stats for single-pass JointSchemaHead evaluation."""

    num_questions: int
    total_options: int
    head_param_count: int
    head_weight_bytes: int
    backbone_passes: int
    autoregressive_equivalent_passes: int
    bw_amplification: float
    mean_top1_confidence: float
    mean_entropy: float
    elapsed_ms: float

