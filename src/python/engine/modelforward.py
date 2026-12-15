# engine/modelforward.py (T773): Llama forward pass and stateful layer helpers split from engine/model.py.
# Llama: a model loaded from a checkpoint, and its forward pass in NumPy (the reference; the page's is forward.ts).
#
# This file is under the Mozilla Public License 2.0 (the LICENSE file at the top of the repository), and it is
# derived from two works under the MIT License, whose notice follows: tairov/llama2.py
# (https://github.com/tairov/llama2.py; its LICENSE names no copyright holder) and karpathy/llama2.c
# (https://github.com/karpathy/llama2.c), Copyright (c) 2023 Andrej.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import math
from typing import Any

import numpy as np

from engine.gated_residual import hyper_connection_combine, hyper_connection_mix
from engine.layers import (
    GPT_OSS_SWIGLU_ALPHA,
    delta_rule,
    gpt_oss_swiglu,
    head_norm,
    l2_heads,
    layernorm,
    rmsnorm,
    silu,
    softplus,
    unrotate,
)
from engine.layout import (
    linear_widths,
)
from engine.modelsetup import (  # noqa: F401
    KV_START,
    MADE,
    OPTIONS,
    OWN,
    PLANNED,
    PROMPT_BLOCK,
    STATEFUL_LAYERS,
    SWITCHES,
    backend_text,
    convolution_states,
    linear_states,
    numpy_caches,
    numpy_states,
    suited,
    switches,
    turned_by,
    turned_heads,
)
from engine.ngram_ple import qwen4_ple_embed, qwen4_ple_step
from engine.plan import ATTENTION
from engine.sparse_attn import aggregate_key_blocks, project_indexer_qk, select_sparse_blocks, sparse_attention


class _LlamaForwardMixin:
    def forward(self: Any, token, pos, need_logits=True, return_hidden=False, embedding=None) -> Any:
        """The forward pass in NumPy, the reference: the logits after this token at this position (None where they
        are not needed), with its keys and values, or its layers' states, kept for the tokens after it."""
        first_kv = self.key_cache[0]
        assert first_kv is not None
        if pos >= first_kv.shape[-2]:
            # room for twice as many positions (see KV_START); T331: of each layer's array, where each has one
            positions = min(max(2 * first_kv.shape[-2], pos + 1), self.seq_len)
            grown = lambda cache: np.concatenate([cache, np.zeros((*cache.shape[:-2], positions - cache.shape[-2],
                                                                   cache.shape[-1]), dtype=np.float32)], axis=-2)
            for name in ("key_cache", "value_cache"):
                cache = getattr(self, name)
                setattr(self, name, [layer if layer is None else grown(layer) for layer in cache] if isinstance(cache, list)
                        else grown(cache))
        # the angles of this position: of the model's tables, and (T261) of its local layers' own, where it has such
        tables = (self.freq_cis_real[pos], self.freq_cis_imag[pos])
        local = self.local_cis and (self.local_cis[0][pos], self.local_cis[1][pos])
        # (what the architecture is, as its Layout said when the model was made)
        layer_norm, gated_ffn, activation = self.layer_norm, self.gated_ffn, self.activation
        # the step of the layers that keep a state, where there are such (read off the model at every token, as a
        # method is: a tool puts its own there)
        stateful = None
        if self.stateful is not None:
            self.follow(pos)
            stateful = getattr(self, self.stateful)
        # GPT-2 and GPT-NeoX normalize by the mean as well, and have a bias on every projection
        eps = self.rms_norm_eps
        norm = (lambda v, w, b: layernorm(v, w, b)) if layer_norm else (lambda v, w, b: rmsnorm(v, w, eps))
        partly = self.partly

        # T3009.3: Track token history for N-gram PLE and reset PLE conv state at pos == 0.
        if pos == 0:
            self._forward_tokens = []
            if self.ple_conv_state is not None:
                self.ple_conv_state.fill(0.0)
        elif len(self._forward_tokens) > pos:
            self._forward_tokens = self._forward_tokens[:pos]
        self._forward_tokens.append(0 if embedding is not None else int(token))

        # Copy the token embedding into x (or use a precomputed multimodal embedding: T284), and (GPT-2) the row of this position
        x = np.asarray(embedding, dtype=np.float32).reshape(-1) if embedding is not None else self.embedding(token)
        inputs = None
        if self.per_layer_table is not None:
            # T329: every layer's input of its own: the projection of the row, normalized P values a layer, and the
            # token's row of the table of every layer (the converter folded the model's scales into the three)
            projected = head_norm(self.per_layer_projection @ x, self.per_layer_norm, eps)
            inputs = (projected + self.embedding(token, self.per_layer_table)).reshape(self.n_layers, -1)
        if self.positions is not None:
            x = x + self.positions[pos]
        turned = self.turned
        if self.rotated is not None:  # T237: the table holds rotated rows
            x = unrotate(x, self.rotated["signs"][self.dim], self.rotated["block"])

        # T3009.2: Optional Qwen4 4-stream Hyper-Connections replacing RMSNorm / output_norm
        use_hc = bool(
            self.gated_residual
            and self.gated_residual.get("hyper_connections")
            and self.hc_attn_norm is not None
        )
        hc_streams = (
            np.broadcast_to(x[None, :], (int(self.gated_residual["streams"]), self.dim)).astype(np.float32, copy=True)
            if use_hc
            else None
        )

        # Forward all the layers
        for l, facts in enumerate(self.layers):
            a = facts["place"]  # (its place among the layers of its kind)
            attn_inject = None
            if use_hc and hc_streams is not None and self.hc_attn_norm is not None:
                xb, attn_inject = hyper_connection_mix(
                    hc_streams,
                    self.hc_attn_norm[l],
                    self.hc_attn_down_inject[l],
                    self.hc_attn_up[l],
                    eps=eps,
                )
            else:
                xb = norm(x, self.rms_att_weight[l], self.ln_att_bias[l] if layer_norm and self.ln_att_bias is not None else None)
            if facts["kind"] != ATTENTION:  # T229: a linear-attention layer, the a-th of them; T260: or an LFM2's convolution layer
                assert stateful is not None
                attended = stateful(a, xb)
            else:
                # QKV matmuls for this position, RoPE on q and k, k and v go to the kv cache (a: the layer's place
                # among the attending layers, which is l where all of them attend)
                # (xr: what the matrices read of xb, itself but in a rotated basis, T237; turned once for all of them)
                xr = turned(xb)
                # (T331: the tensors of the layer's width, its place in their stacks and the size of its heads)
                # (T330: and its place in the stacks of k and v, -1 where it reads the keys and values at held)
                named = "_wide" if facts["wide"] else ""
                at, size, kept, held = facts["stack"], facts["head"], facts["kept"], facts["reads"]
                wq, wo = getattr(self, "wq" + named), getattr(self, "wo" + named)
                qv = wq[at] @ xr
                kv = vv = None
                if kept >= 0:
                    kv, vv = getattr(self, "wk" + named)[kept] @ xr, getattr(self, "wv" + named)[kept] @ xr
                if self.bq is not None:  # T1189: add q/k/v biases independently for mixed-bias models
                    qv = qv + self.bq[a]
                if self.bk is not None and kv is not None:
                    kv = kv + self.bk[a]
                if self.bv is not None and vv is not None:
                    vv = vv + self.bv[a]
                q_norm = getattr(self, "q_norm" + named)
                if q_norm is not None:  # Qwen3 normalizes every head of q and k
                    qv = head_norm(qv, q_norm[at], eps)
                    if kept >= 0 and kv is not None:
                        kv = head_norm(kv, getattr(self, "k_norm" + named)[kept], eps)
                if self.value_norm and kept >= 0 and vv is not None:  # T331: a Gemma 4 normalizes every head of v, without a weight
                    vv = head_norm(vv, np.ones(size, dtype=np.float32), eps)
                # a local layer attends the last window positions, this one among them, and turns by its own base
                cos, sin = local if (facts["local"] and local is not None) else tables
                first = max(0, pos + 1 - facts["window"]) if facts["window"] else 0
                l_kv_heads = facts["kv_heads"]
                l_kv_mul = self.n_heads // l_kv_heads
                q = turned_heads(qv, cos, sin, facts, partly).reshape(l_kv_heads, l_kv_mul, size)
                if kept >= 0 and kv is not None and vv is not None:
                    self.key_cache[held][:, pos] = turned_heads(kv, cos, sin, facts, partly)
                    self.value_cache[held][:, pos] = vv.reshape(l_kv_heads, size)

                attended: Any = None
                if (
                    self.sparse_attn is not None
                    and self.indexer_q is not None
                    and self.indexer_k is not None
                    and self.indexer_k_cache is not None
                ):
                    # T3009.3 / T3014: Populate indexer_k_cache on every attending layer (including sliding-window),
                    # and run Top-K sparse attention on full-context layers with score_softcap / attn_sinks support.
                    sa = self.sparse_attn
                    q_idx, k_idx = project_indexer_qk(
                        xb,
                        self.indexer_q[a],
                        self.indexer_k[a],
                        self.indexer_q_norm[a] if self.indexer_q_norm is not None else None,
                        self.indexer_k_norm[a] if self.indexer_k_norm is not None else None,
                        index_heads=int(sa["index_heads"]),
                        index_dim=int(sa["index_dim"]),
                        eps=eps,
                    )
                    self.indexer_k_cache[a, pos] = k_idx
                    if not facts["window"]:
                        k_blocks = aggregate_key_blocks(
                            self.indexer_k_cache[a], pos, block_size=int(sa["block_size"])
                        )
                        selected = select_sparse_blocks(
                            q_idx, k_blocks, top_blocks=int(sa["top_blocks"])
                        )
                        attended = sparse_attention(
                            q.reshape(self.n_heads, size),
                            self.key_cache[held],
                            self.value_cache[held],
                            selected,
                            pos,
                            block_size=int(sa["block_size"]),
                            score_softcap=self.score_softcap,
                            attn_sinks=self.attn_sinks[a] if self.attn_sinks is not None else None,
                        )
                if attended is None:
                    # Multihead attention over all timesteps so far (or the last of them), all heads at once
                    keys = self.key_cache[held][:, first:pos + 1]      # (n_kv_heads, pos + 1 - first, size)
                    values = self.value_cache[held][:, first:pos + 1]
                    att = (q @ keys.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(size))  # (n_kv_heads, kv_mul, pos + 1)
                    if self.score_softcap:  # T612: a Gemma 2 caps its scores
                        cap = np.float32(self.score_softcap)
                        att = (cap * np.tanh(att / cap)).astype(np.float32)
                    if self.attn_sinks is not None:
                        sinks = self.attn_sinks[a].reshape(l_kv_heads, l_kv_mul, 1)
                        max_score = np.maximum(att.max(axis=-1, keepdims=True), sinks)
                        att = np.exp(att - max_score)
                        att /= att.sum(axis=-1, keepdims=True) + np.exp(sinks - max_score)
                    else:
                        att = np.exp(att - att.max(axis=-1, keepdims=True))
                        att /= att.sum(axis=-1, keepdims=True)
                    attended = (att @ values).reshape(-1)
                if self.wg is not None:  # Qwen3.5 gates what the attention read
                    attended = attended / (1.0 + np.exp(-(self.wg[a] @ xr)))
                if self.head_gate is not None:  # T342: a Spark-X2.5 gates each head of it by a value of its own
                    attended = (attended.reshape(-1, size) / (1.0 + np.exp(-(self.head_gate[a] @ xr)))[:, None]).reshape(-1)
                if self.rms_att_sub_weight is not None:  # T283: a BitNet normalizes what wo reads
                    attended = rmsnorm(attended, self.rms_att_sub_weight[a], eps)
                # Output projection and residual connection
                attended = wo[at] @ turned(attended)
                if self.bo is not None:  # GPT-2 and GPT-NeoX, after every projection
                    attended = attended + self.bo[a]
            if self.rms_att_post_weight is not None:  # T261: a Gemma normalizes what joins the stream too
                attended = rmsnorm(attended, self.rms_att_post_weight[l], eps)
            # GPT-NeoX with use_parallel_residual: both branches read the x this layer began with
            before = x
            ffn_inject = None
            if use_hc and hc_streams is not None and attn_inject is not None:
                hc_streams = hyper_connection_combine(hc_streams, attended, attn_inject)
                xb, ffn_inject = hyper_connection_mix(
                    hc_streams,
                    self.hc_ffn_norm[l],
                    self.hc_ffn_down_inject[l],
                    self.hc_ffn_up[l],
                    eps=eps,
                )
            else:
                x = x + attended
                # FFN: w2(act(w1(x)) * w3(x)), or GPT-2's w2(act(w1(x) + b1) + b2, and residual connection
                xb = norm(before if self.parallel_residual else x, self.rms_ffn_weight[l],
                          self.ln_ffn_bias[l] if layer_norm and self.ln_ffn_bias is not None else None)
            xr = turned(xb)
            if self.moe is not None:
                # T836.2.2, T3007.2: Sparse Top-K MoE FFN with optional router/expert biases, clipped SwiGLU & shared expert
                top_k = self.moe["top_k"]
                logits_e = self.moe_router[l] @ xb
                if self.moe_router_bias is not None:
                    logits_e = logits_e + self.moe_router_bias[l]
                shifted = logits_e - np.max(logits_e)
                probs = np.exp(shifted)
                probs /= np.sum(probs)
                order = np.argsort(-probs, kind="stable")[:top_k]
                weights = probs[order].astype(np.float32, copy=True)
                if self.moe["norm_topk"]:
                    denom = float(np.sum(weights))
                    if denom > 0.0:
                        weights /= np.float32(denom)
                swiglu_limit = self.moe.get("swiglu_limit")
                swiglu_alpha = self.moe.get("swiglu_alpha", GPT_OSS_SWIGLU_ALPHA)
                hb_out = np.zeros_like(x, dtype=np.float32)
                for eid, weight in zip(order, weights, strict=False):
                    e = int(eid)
                    gate_v = self.moe_w1[l, e] @ xr
                    up_v = self.moe_w3[l, e] @ xr
                    if self.moe_b1 is not None:
                        gate_v = gate_v + self.moe_b1[l, e]
                    if self.moe_b3 is not None:
                        up_v = up_v + self.moe_b3[l, e]
                    if swiglu_limit is not None:
                        eh = gpt_oss_swiglu(gate_v, up_v, limit=swiglu_limit, alpha=swiglu_alpha)
                    else:
                        eh = activation(gate_v) * up_v
                    down_v = self.moe_w2[l, e] @ turned(eh)
                    if self.moe_b2 is not None:
                        down_v = down_v + self.moe_b2[l, e]
                    hb_out += np.float32(weight) * down_v
                if self.moe["shared"] > 0:
                    sh = activation(self.moe_shared_w1[l] @ xr) * (self.moe_shared_w3[l] @ xr)
                    shared_out = self.moe_shared_w2[l] @ turned(sh)
                    if self.moe_shared_gate is not None:
                        gate_logit = np.dot(self.moe_shared_gate[l], xb)
                        gate_s = np.float32(1.0) / (
                            np.float32(1.0) + np.exp(np.clip(-gate_logit, np.float32(-80.0), np.float32(80.0)))
                        )
                        shared_out = gate_s * shared_out
                    hb_out += shared_out
                if self.rms_ffn_post_weight is not None:
                    hb_out = rmsnorm(hb_out, self.rms_ffn_post_weight[l], eps)
                if use_hc and hc_streams is not None and ffn_inject is not None:
                    hc_streams = hyper_connection_combine(hc_streams, hb_out, ffn_inject)
                else:
                    x = x + hb_out
            else:
                # (T331: the FFN of the layer's width, and its place in their stacks)
                named, at = "_double" if facts["double"] else "", facts["ffn"]
                w1, w2, w3 = (getattr(self, name + named) for name in ("w1", "w2", "w3")) if named else (self.w1, self.w2, self.w3)
                hb = w1[at] @ xr
                if gated_ffn:
                    assert w3 is not None
                    hb = activation(hb) * (w3[at] @ xr)
                    if self.rms_ffn_sub_weight is not None:  # T283: a BitNet normalizes what w2 reads
                        hb = rmsnorm(hb, self.rms_ffn_sub_weight[l], eps)
                    hb = w2[at] @ turned(hb)
                    if self.rms_ffn_post_weight is not None:
                        hb = rmsnorm(hb, self.rms_ffn_post_weight[l], eps)
                    if use_hc and hc_streams is not None and ffn_inject is not None:
                        hc_streams = hyper_connection_combine(hc_streams, hb, ffn_inject)
                    else:
                        x = x + hb
                else:
                    assert self.b1 is not None and self.b2 is not None
                    ffn_plain_out = w2[at] @ activation(hb + self.b1[l]) + self.b2[l]
                    if use_hc and hc_streams is not None and ffn_inject is not None:
                        hc_streams = hyper_connection_combine(hc_streams, ffn_plain_out, ffn_inject)
                    else:
                        x = x + ffn_plain_out
            if (
                self.ngram_ple is not None
                and self.ngram_ple_table is not None
                and self.ple_conv_state is not None
                and l in self._ple_layer_map
            ):
                # T3009.3: Qwen4 N-gram PLE conditional memory step at target layer `l`.
                p_idx = self._ple_layer_map[l]
                ple_emb = qwen4_ple_embed(
                    self._forward_tokens,
                    self.ngram_ple_table,
                    n=int(self.ngram_ple["n"]),
                    head_vocab_sizes=self.ngram_ple.get("head_vocab_sizes"),
                    head_offsets=self.ngram_ple.get("head_offsets"),
                    layer_multipliers=self.ngram_ple.get("layer_multipliers"),
                    proj_dim=self.ngram_ple.get("proj_dim"),
                )
                ple_in = hc_streams.reshape(-1) if (use_hc and hc_streams is not None) else x
                ple_out, next_ple_state = qwen4_ple_step(
                    ple_in,
                    ple_emb,
                    self.ple_conv_state[p_idx],
                    ple_key=self.ple_key[p_idx],
                    ple_value=self.ple_value[p_idx],
                    ple_conv1d=self.ple_conv1d[p_idx],
                    ple_norm_conv=self.ple_norm_conv[p_idx],
                    ple_norm_key=self.ple_norm_key[p_idx],
                    ple_norm_query=self.ple_norm_query[p_idx],
                    eps=eps,
                )
                if use_hc and hc_streams is not None:
                    hc_streams = ple_out.reshape(hc_streams.shape)
                else:
                    x = ple_out
                self.ple_conv_state[p_idx] = next_ple_state
            if inputs is not None:  # T329: what the layer makes of its input joins the stream, normalized
                x = x + rmsnorm(self.ple_proj[l] @ (activation(self.ple_gate[l] @ x) * inputs[l]), self.ple_post[l], eps)
            if self.layer_scale is not None:  # T331: a Gemma 4's layer ends by scaling the stream
                x = x * self.layer_scale[l]

        if use_hc and hc_streams is not None:
            if not need_logits and not return_hidden:
                return None
            final_hidden, _ = hyper_connection_mix(
                hc_streams,
                self.output_hc_norm,
                self.output_hc_down,
                self.output_hc_up,
                eps=eps,
            )
            if return_hidden:
                return final_hidden.astype(np.float32, copy=False)
            logits = self.wcls @ turned(final_hidden)
        else:
            if return_hidden:
                return norm(x, self.rms_final_weight, self.ln_final_bias).astype(np.float32, copy=False)
            if not need_logits:
                return None
            # Final norm, then the classifier into logits (60% of all the multiply-adds of stories15M)
            logits = self.wcls @ turned(norm(x, self.rms_final_weight, self.ln_final_bias))
        if self.softcap:  # T331: a Gemma 4 caps its logits
            logits = (np.float32(self.softcap) * np.tanh(logits / np.float32(self.softcap))).astype(np.float32)
        return logits

    def hidden_states(self: Any, tokens, pos=0):
        """T318: final-normed hidden states for every token in tokens at pos, pos + 1, ... as (len(tokens), dim) float32,
        skipping the classifier matmul."""
        if not tokens:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self.forward(int(token), pos + i, need_logits=False, return_hidden=True)
                         for i, token in enumerate(tokens)])

    def forward_embeddings(self: Any, embeddings, pos=0, need_logits=False):
        """T284: feed precomputed (N, dim) embeddings (e.g. from engine/mmproj.py) at positions pos .. pos + N - 1."""
        rows = np.asarray(embeddings, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != self.dim:
            raise ValueError(f"Expected embeddings of shape (N, {self.dim}), got {rows.shape}")
        logits = None
        last = len(rows) - 1
        for i, row in enumerate(rows):
            logits = self.forward(0, pos + i, need_logits=need_logits and i == last, embedding=row)
        return logits

    def follow(self: Any, pos):
        """T229: the linear-attention layers' state is what the tokens before this position left, so position 0 clears
        it and every other position has to be the one after the last. Keys and values could be written again at any
        position; a state cannot, and a token out of turn would compute on the wrong one without a word. T260: an
        LFM2's convolution layers' state the same."""
        if pos == 0:
            for name in self.states:
                getattr(self, name).fill(0.0)
        elif pos != self.state_at:
            raise ValueError(f"This model keeps a state from token to token: position {self.state_at} comes next "
                             f"(or 0, to begin again), not {pos}.")
        self.state_at = pos + 1

    def linear_attention(self: Any, a, xb):
        """One token through the a-th Gated DeltaNet layer (the comment on Qwen3.5 in engine/layers.py has the rule): what the
        layer adds to x, with the layer's state moved on by this token."""
        linear, eps = self.linear, np.float32(self.rms_norm_eps)
        key_heads, value_heads, key_dim = linear["key_heads"], linear["value_heads"], linear["key_dim"]
        _, keys, _ = linear_widths(linear)
        xr = self.turned(xb)  # T237: what the two large matrices read (the gates' small ones read xb itself)
        convolved = silu(self.convolved(a, self.wqkv[a] @ xr))
        # every value head reads the key head it belongs to
        q = np.repeat(l2_heads(convolved[:keys], key_heads) * np.float32(1.0 / math.sqrt(key_dim)), value_heads // key_heads, axis=0)
        k = np.repeat(l2_heads(convolved[keys:2 * keys], key_heads), value_heads // key_heads, axis=0)
        v = convolved[2 * keys:].reshape(value_heads, -1)
        beta = 1.0 / (1.0 + np.exp(-(self.wb[a] @ xb)))
        decay = np.exp(self.decay[a] * softplus(self.wa[a] @ xb + self.dt_bias[a]))
        read = delta_rule(self.delta_state[a], q, k, v, beta.astype(np.float32), decay.astype(np.float32))
        read = self.delta_norm[a] * read / np.sqrt((read * read).mean(axis=1, keepdims=True) + eps)
        z = (self.wz[a] @ xr).reshape(value_heads, -1)
        if linear.get("norm_gate") == "sigmoid":
            z_gate = np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-z, np.float32(-80.0), np.float32(80.0))))
            read = read * z_gate
        else:
            read = read * silu(z)
        if self.tiled:  # T363: the matrix's columns are every key head's first value head, then every second, ...
            read = read.reshape(key_heads, value_heads // key_heads, -1).swapaxes(0, 1)
        return self.wout[a] @ self.turned(read.reshape(-1))

    def convolved(self: Any, a, values):
        """The causal convolution of the a-th layer that has one (a linear-attention layer's, an LFM2's convolution
        layer's): each channel of values with its own taps over this token and the taps - 1 before it, the oldest tap
        first, and the layer's state moved on by this token."""
        taps, before = self.conv[a], self.conv_state[a]
        out = (taps[:-1] * before).sum(axis=0) + taps[-1] * values
        before[:-1] = before[1:]
        before[-1] = values
        return out

    def short_convolution(self: Any, a, xb):
        """One token through the a-th convolution layer of an LFM2 (the comment on LFM2 in engine/layers.py has the rule):
        what the layer adds to x, with the layer's state moved on by this token."""
        dim = self.dim
        mixed = self.win[a] @ xb  # B, C and what B multiplies, dim values each
        return self.wout[a] @ (mixed[dim:2 * dim] * self.convolved(a, mixed[:dim] * mixed[2 * dim:]))

