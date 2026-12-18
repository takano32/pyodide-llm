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
from collections.abc import Mapping
from typing import Any

import numpy as np

from engine.gated_residual import hyper_connection_combine, hyper_connection_mix
from engine.kv_cache import Pos0InvariantReport, check_pos0_invariants, reset_pos0_state
from engine.layers import (
    DEFAULT_ALIBI_BIAS_MAX,
    GPT_OSS_SWIGLU_ALPHA,
    alibi_bias,
    alibi_slopes,
    apply_irope,
    delta_rule,
    gpt_oss_swiglu,
    head_layernorm,
    head_norm,
    l2_heads,
    layernorm,
    llama4_attention_step,
    quick_gelu,
    relu2,
    rmsnorm,
    silu,
    softplus,
    unrotate,
    xielu,
)
from engine.layout import (
    linear_widths,
)
from engine.lightning_attn import (
    LightningAttnState,
    compute_lightning_decay_slopes,
    lightning_attn_prefill,
    lightning_attn_step,
)
from engine.llama4 import (
    Llama4Config,
    Llama4KvCache,
    llama4_layer_forward_step,
)
from engine.mamba2 import (
    Mamba2Config,
    Mamba2State,
    mamba2_prefill,
    mamba2_step,
)
from engine.mla import (
    MlaCompressedKvCache,
    MlaConfig,
    mla_forward_step,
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
    lightning_attn_states,
    linear_states,
    llama4_caches,
    mamba2_states,
    mla_caches,
    numpy_caches,
    numpy_states,
    rwkv7_states,
    suited,
    switches,
    turned_by,
    turned_heads,
)
from engine.ngram_ple import qwen4_ple_embed, qwen4_ple_step
from engine.plan import ATTENTION
from engine.rwkv7 import (
    Rwkv7Config,
    Rwkv7State,
    rwkv7_channel_mix_step,
    rwkv7_time_mix_step,
)
from engine.sparse_attn import aggregate_key_blocks, project_indexer_qk, select_sparse_blocks, sparse_attention


class _LlamaForwardMixin:
    def forward(self: Any, token, pos, need_logits=True, return_hidden=False, embedding=None) -> Any:
        """The forward pass in NumPy, the reference: the logits after this token at this position (None where they
        are not needed), with its keys and values, or its layers' states, kept for the tokens after it."""
        key_cache = getattr(self, "key_cache", None)
        if key_cache is not None and len(key_cache) > 0:
            first_kv = key_cache[0]
            if first_kv is not None and pos >= first_kv.shape[-2]:
                # room for twice as many positions (see KV_START); T331: of each layer's array, where each has one
                positions = min(max(2 * first_kv.shape[-2], pos + 1), self.seq_len)
                grown = lambda cache: np.concatenate([cache, np.zeros((*cache.shape[:-2], positions - cache.shape[-2],
                                                                       cache.shape[-1]), dtype=np.float32)], axis=-2)
                for name in ("key_cache", "value_cache"):
                    cache = getattr(self, name)
                    setattr(self, name, [layer if layer is None else grown(layer) for layer in cache] if isinstance(cache, list)
                            else grown(cache))
        # the angles of this position: of the model's tables, and (T261) of its local layers' own, where it has such
        freq_cis_real = getattr(self, "freq_cis_real", None)
        freq_cis_imag = getattr(self, "freq_cis_imag", None)
        tables = (
            (freq_cis_real[pos], freq_cis_imag[pos])
            if (freq_cis_real is not None and freq_cis_imag is not None)
            else (None, None)
        )
        local = self.local_cis and (self.local_cis[0][pos], self.local_cis[1][pos])
        # (what the architecture is, as its Layout said when the model was made)
        layer_norm, gated_ffn, activation = self.layer_norm, self.gated_ffn, self.activation
        if activation == "silu":
            activation = silu
        elif activation == "relu2":
            activation = relu2
        elif activation == "quick_gelu":
            activation = quick_gelu
        elif activation == "xielu":
            xielu_params = getattr(self, "xielu_params", None)
            activation = (lambda v, _p=xielu_params: xielu(v, **_p)) if xielu_params else xielu
        # the step of the layers that keep a state, where there are such (read off the model at every token, as a
        # method is: a tool puts its own there)
        stateful = None
        if self.stateful is not None:
            self.follow(pos)
            stateful = getattr(self, self.stateful)
        # GPT-2 and GPT-NeoX normalize by the mean as well, and have a bias on every projection
        eps = self.rms_norm_eps
        norm = (
            (lambda v, w, b: layernorm(v, w, b, eps))
            if layer_norm
            else (lambda v, w, b: rmsnorm(v, w, eps) if w is not None else v)
        )
        partly = self.partly

        # T3009.3: Track token history for N-gram PLE and reset PLE conv state at pos == 0.
        if pos == 0:
            self._forward_tokens = []
            if self.ple_conv_state is not None:
                self.ple_conv_state.fill(0.0)
            lightning_state = getattr(self, "lightning_state", None)
            if lightning_state is not None:
                lightning_state.fill(0.0)
            mamba2_conv_state = getattr(self, "mamba2_conv_state", None)
            if mamba2_conv_state is not None:
                mamba2_conv_state.fill(0.0)
            mamba2_ssm_state = getattr(self, "mamba2_ssm_state", None)
            if mamba2_ssm_state is not None:
                mamba2_ssm_state.fill(0.0)
            mla_cache = getattr(self, "mla_cache", None)
            if mla_cache is not None and callable(getattr(mla_cache, "reset", None)):
                mla_cache.reset()
            llama4_cache = getattr(self, "llama4_cache", None)
            if llama4_cache is not None and callable(getattr(llama4_cache, "reset", None)):
                llama4_cache.reset()
            stateful_rt = getattr(self, "stateful_runtime", None)
            if stateful_rt is not None and callable(getattr(stateful_rt, "reset", None)):
                stateful_rt.reset()
            rwkv7_state = getattr(self, "rwkv7_state", None)
            if rwkv7_state is not None and callable(getattr(rwkv7_state, "reset", None)):
                rwkv7_state.reset()
            else:
                for attr in ("rwkv7_att_x_prev", "rwkv7_wkv_state", "rwkv7_ffn_x_prev"):
                    arr = getattr(self, attr, None)
                    if arr is not None:
                        arr.fill(0.0)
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
        ran_rwkv7 = False
        for l, facts in enumerate(self.layers):
            a = facts["place"]  # (its place among the layers of its kind)
            llama4_cfg = getattr(self, "llama4", None)
            if facts["kind"] == "llama4" or (
                llama4_cfg is not None and getattr(self, "llama4_weights", None) is not None
            ):
                # T3138.1.2: full Llama 4 decoder layer (iRoPE, chunked local attention, temperature scaling, MoE/FFN)
                x = self.llama4_layer(l, x, pos, facts=facts)
                if self.layer_scale is not None:
                    x = x * self.layer_scale[l]
                continue
            rwkv7_cfg = getattr(self, "rwkv7", None)
            is_rwkv7_layer = facts["kind"] == "rwkv7" or (
                isinstance(rwkv7_cfg, Mapping) and l in rwkv7_cfg.get("layers", ())
            ) or (
                isinstance(rwkv7_cfg, Rwkv7Config) and getattr(self, "rwkv7_weights", None) is not None
            )
            if is_rwkv7_layer and self._rwkv7_has_channel_mix(a, layer_idx=l):
                # T3138.1.3: full RWKV-7 Goose block (O(1) Time-Mixing WKV7 + Channel-Mixing FFN)
                x = self.rwkv7_layer(a, x, layer_idx=l, facts=facts)
                ran_rwkv7 = True
                if self.layer_scale is not None:
                    x = x * self.layer_scale[l]
                continue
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
                xb = norm(
                    x,
                    self.rms_att_weight[l] if self.rms_att_weight is not None else None,
                    self.ln_att_bias[l] if layer_norm and self.ln_att_bias is not None else None,
                )
            lightning_cfg = getattr(self, "lightning_attn", None)
            mamba2_cfg = getattr(self, "mamba2", None)
            mla_cfg = getattr(self, "mla", None)
            if is_rwkv7_layer:
                # T3138.1.3: RWKV-7 time-mix-only hybrid layer (uses standard FFN afterwards)
                attended = (self.rwkv7_layer(a, x, layer_idx=l, facts=facts) - x).astype(np.float32)
                ran_rwkv7 = True
            elif facts["kind"] == "mla" or (
                isinstance(mla_cfg, Mapping) and l in mla_cfg.get("layers", ())
            ) or (
                isinstance(mla_cfg, MlaConfig) and facts["kind"] == ATTENTION
            ):
                # T3138.1.1: DeepSeek MLA low-rank compressed KV attention step
                attended = self.mla_attention(a, xb, pos, layer_idx=l, facts=facts)
            elif facts["kind"] == "lightning_attn" or (
                lightning_cfg is not None and l in lightning_cfg.get("layers", ())
            ):
                # T3083: optional Lightning Attention recurrent layer step (zero impact when not configured)
                attended = self.lightning_attention(a, xb, layer_idx=l, facts=facts)
            elif facts["kind"] == "mamba2" or (
                isinstance(mamba2_cfg, Mapping) and l in mamba2_cfg.get("layers", ())
            ):
                # T3084: optional Mamba2 SSM hybrid layer step (zero impact when not configured)
                attended = self.mamba2_layer(a, xb, layer_idx=l, facts=facts)
            elif facts["kind"] != ATTENTION:  # T229: a linear-attention layer, the a-th of them; T260: or an LFM2's convolution layer
                assert stateful is not None
                attended = stateful(a, xb)
            else:
                attended = self._forward_attention(
                    l, a, facts, xb, pos, tables, local, eps, layer_norm, partly, turned, llama4_cfg
                )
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
                ffn_in = before if self.parallel_residual else x
                if self.rms_ffn_weight is not None:
                    xb = norm(ffn_in, self.rms_ffn_weight[l],
                              self.ln_ffn_bias[l] if layer_norm and self.ln_ffn_bias is not None else None)
                elif self.parallel_residual and self.rms_att_weight is not None:
                    xb = norm(ffn_in, self.rms_att_weight[l],
                              self.ln_att_bias[l] if layer_norm and self.ln_att_bias is not None else None)
                else:
                    xb = norm(ffn_in, None, self.ln_ffn_bias[l] if layer_norm and self.ln_ffn_bias is not None else None)
            xr = turned(xb)
            x, hc_streams = self._forward_ffn(
                l, facts, x, xb, xr, eps, gated_ffn, activation, use_hc, hc_streams, ffn_inject, turned
            )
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

        if ran_rwkv7:
            stateful_rt = getattr(self, "stateful_runtime", None)
            if stateful_rt is not None and callable(getattr(stateful_rt, "reset", None)):
                stateful_rt.reset()
            rwkv7_state = getattr(self, "rwkv7_state", None)
            if rwkv7_state is not None:
                rwkv7_state.pos += 1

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
        if self.logit_scale != 1.0:  # T3063: Cohere / Command-R / Command-A logit scaling
            logits = (logits * np.float32(self.logit_scale)).astype(np.float32)
        if self.softcap:  # T331: a Gemma 4 caps its logits
            logits = (np.float32(self.softcap) * np.tanh(logits / np.float32(self.softcap))).astype(np.float32)
        return logits


    def _mha_attend(
        self: Any, q: Any, keys: Any, values: Any, pos: int, first: int, size: int, a: int, l_kv_heads: int, l_kv_mul: int
    ) -> Any:
        att = (q @ keys.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(size))  # (n_kv_heads, kv_mul, pos + 1)
        # T3082: optional ALiBi additive attention bias (zero impact when not configured)
        alibi_b = getattr(self, "alibi_bias", None)
        alibi_s = getattr(self, "alibi_slopes", None)
        if alibi_b is not None:
            att = att + np.asarray(alibi_b, dtype=np.float32)[:, pos, first:pos + 1].reshape(l_kv_heads, l_kv_mul, -1)
        elif alibi_s is not None:
            if alibi_s is True:
                b_max = float(getattr(self, "alibi_bias_max", DEFAULT_ALIBI_BIAS_MAX))
                slopes_f64 = alibi_slopes(self.n_heads, bias_max=b_max).astype(np.float64)
            else:
                slopes_f64 = np.asarray(alibi_s, dtype=np.float64)
            rel_pos = np.arange(first, pos + 1, dtype=np.float64) - float(pos)
            att = att + (slopes_f64[:, None] * rel_pos[None, :]).astype(np.float32).reshape(l_kv_heads, l_kv_mul, -1)
        elif getattr(self, "use_alibi", False):
            b_max = float(getattr(self, "alibi_bias_max", DEFAULT_ALIBI_BIAS_MAX))
            att = att + alibi_bias(self.n_heads, pos + 1, causal=True, bias_max=b_max)[:, pos, first:pos + 1].reshape(l_kv_heads, l_kv_mul, -1)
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
        return attended

    def _forward_attention(
        self: Any,
        l: int,
        a: int,
        facts: Any,
        xb: Any,
        pos: int,
        tables: Any,
        local: Any,
        eps: float,
        layer_norm: bool,
        partly: Any,
        turned: Any,
        llama4_cfg: Any,
    ) -> Any:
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
        if self.clip_qkv > 0.0:  # T3064: OLMo 1 / OLMoE optional QKV clamping
            clip_lim = np.float32(self.clip_qkv)
            qv = np.clip(qv, -clip_lim, clip_lim)
            if kv is not None:
                kv = np.clip(kv, -clip_lim, clip_lim)
            if vv is not None:
                vv = np.clip(vv, -clip_lim, clip_lim)
        q_norm = getattr(self, "q_norm" + named)
        if q_norm is not None:  # Qwen3 normalizes every head of q and k (Cohere uses per-head LayerNorm)
            qn_fn = head_layernorm if layer_norm else head_norm
            qv = qn_fn(qv, q_norm[at], eps)
            if kept >= 0 and kv is not None:
                kv = qn_fn(kv, getattr(self, "k_norm" + named)[kept], eps)
        if self.value_norm and kept >= 0 and vv is not None:  # T331: a Gemma 4 normalizes every head of v, without a weight
            vv = head_norm(vv, np.ones(size, dtype=np.float32), eps)
        # a local layer attends the last window positions, this one among them, and turns by its own base
        cos, sin = local if (facts["local"] and local is not None) else tables
        first = max(0, pos + 1 - facts["window"]) if facts["window"] else 0
        l_kv_heads = facts["kv_heads"]
        l_kv_mul = self.n_heads // l_kv_heads
        attended: Any = None
        if llama4_cfg is not None:
            # T3138.1.2: Llama 4 iRoPE, optional QK norm, chunked local attention, and NoPE temperature scaling
            is_nope, chunk_size, use_temp, floor_scale, attn_scale, use_qk_norm = self._llama4_layer_params(
                l, facts
            )
            q_l4 = qv.reshape(self.n_heads, size).astype(np.float32)
            k_l4 = kv.reshape(l_kv_heads, size).astype(np.float32) if (kept >= 0 and kv is not None) else None
            if not is_nope:
                q_l4 = apply_irope(q_l4, cos, sin, is_nope=False)
                if k_l4 is not None:
                    k_l4 = apply_irope(k_l4, cos, sin, is_nope=False)
                if use_qk_norm:
                    q_l4 = q_l4 / np.sqrt(np.mean(q_l4 * q_l4, axis=-1, keepdims=True) + np.float32(eps))
                    if k_l4 is not None:
                        k_l4 = k_l4 / np.sqrt(np.mean(k_l4 * k_l4, axis=-1, keepdims=True) + np.float32(eps))
            if kept >= 0 and k_l4 is not None and vv is not None:
                self.key_cache[held][:, pos] = k_l4
                self.value_cache[held][:, pos] = vv.reshape(l_kv_heads, size)
            attended = llama4_attention_step(
                q_l4,
                self.key_cache[held].transpose(1, 0, 2),
                self.value_cache[held].transpose(1, 0, 2),
                pos,
                is_nope=is_nope,
                chunk_size=chunk_size,
                use_temperature_tuning=use_temp,
                floor_scale=floor_scale,
                attn_scale=attn_scale,
            ).reshape(-1)
            q = q_l4.reshape(l_kv_heads, l_kv_mul, size)
        else:
            q = turned_heads(qv, cos, sin, facts, partly).reshape(l_kv_heads, l_kv_mul, size)
            if kept >= 0 and kv is not None and vv is not None:
                self.key_cache[held][:, pos] = turned_heads(kv, cos, sin, facts, partly)
                self.value_cache[held][:, pos] = vv.reshape(l_kv_heads, size)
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
            attended = self._mha_attend(q, keys, values, pos, first, size, a, l_kv_heads, l_kv_mul)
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
        return attended

    def _forward_ffn(
        self: Any,
        l: int,
        facts: Any,
        x: Any,
        xb: Any,
        xr: Any,
        eps: float,
        gated_ffn: bool,
        activation: Any,
        use_hc: bool,
        hc_streams: Any,
        ffn_inject: Any,
        turned: Any,
    ) -> tuple[Any, Any]:
        if self.moe is not None:
            # T836.2.2, T3007.2: Sparse Top-K MoE FFN with optional router/expert biases, clipped SwiGLU & shared expert
            top_k = self.moe["top_k"]
            logits_e = self.moe_router[l] @ xb
            if self.moe_router_bias is not None:
                logits_e = logits_e + self.moe_router_bias[l]
            if self.moe.get("router") == "sigmoid":
                scores = np.float32(1.0) / (
                    np.float32(1.0) + np.exp(np.clip(-logits_e, np.float32(-80.0), np.float32(80.0)))
                )
                order = np.argsort(-scores, kind="stable")[:top_k]
                weights = scores[order].astype(np.float32, copy=True)
            else:
                shifted = logits_e - np.max(logits_e)
                probs = np.exp(shifted)
                probs /= np.sum(probs)
                order = np.argsort(-probs, kind="stable")[:top_k]
                weights = probs[order].astype(np.float32, copy=True)
            if self.moe["norm_topk"]:
                denom = float(np.sum(weights))
                if denom > 0.0:
                    weights /= np.float32(denom)
            routed_scale = self.moe.get("routed_scaling_factor")
            if routed_scale is not None and float(routed_scale) != 1.0:
                weights = (weights * np.float32(routed_scale)).astype(np.float32, copy=False)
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
        return x, hc_streams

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

    def _lightning_slopes(self: Any, a: int, n_heads: int, *, layer_idx: int | None = None) -> np.ndarray:
        """T3083: resolve per-head decay slopes for Lightning Attention layer slot `a`."""
        slopes = getattr(self, "lightning_slopes", None)
        if slopes is not None:
            arr = np.asarray(slopes, dtype=np.float32)
            return arr[a] if arr.ndim == 2 else arr
        idx = a if layer_idx is None else int(layer_idx)
        num_layers = max(int(getattr(self, "n_layers", idx + 1)), idx + 1)
        return compute_lightning_decay_slopes(n_heads, layer_idx=idx, num_layers=num_layers)

    def _ensure_lightning_state(self: Any, a: int, n_heads: int, d_k: int, d_v: int) -> np.ndarray:
        """T3083: allocate `self.lightning_state` lazily when a model configures Lightning Attention."""
        state_buf = getattr(self, "lightning_state", None)
        if state_buf is None:
            cfg = getattr(self, "lightning_attn", None)
            layers_cfg = cfg.get("layers") if isinstance(cfg, dict) else None
            n_slots = max(len(layers_cfg) if layers_cfg is not None else int(getattr(self, "n_layers", a + 1)), a + 1)
            alloc_cfg = {"n_heads": int(n_heads), "d_k": int(d_k), "d_v": int(d_v)}
            state_buf = lightning_attn_states(alloc_cfg, n_slots, int(getattr(self, "dim", d_k)))["lightning_state"]
            self.lightning_state = state_buf
        return state_buf

    def lightning_attention(self: Any, a: int, xb: np.ndarray, *, layer_idx: int | None = None, facts: dict[str, Any] | None = None) -> np.ndarray:
        """T3083: one token through Lightning Attention layer slot `a`, updating `self.lightning_state[a]`."""
        eps = self.rms_norm_eps
        layer_norm = self.layer_norm
        xr = self.turned(xb)
        use_facts = facts if facts is not None else (self.layers[layer_idx] if layer_idx is not None else self.layers[a])
        named = "_wide" if use_facts["wide"] else ""
        at, size, kept = use_facts["stack"], use_facts["head"], use_facts["kept"]
        wq, wo = getattr(self, "wq" + named), getattr(self, "wo" + named)
        qv = wq[at] @ xr
        wk = getattr(self, "wk" + named)
        wv = getattr(self, "wv" + named)
        kv = wk[kept] @ xr if kept >= 0 else wk[a] @ xr
        vv = wv[kept] @ xr if kept >= 0 else wv[a] @ xr
        if self.bq is not None:
            qv = qv + self.bq[a]
        if self.bk is not None:
            kv = kv + self.bk[a]
        if self.bv is not None:
            vv = vv + self.bv[a]
        if self.clip_qkv > 0.0:
            clip_lim = np.float32(self.clip_qkv)
            qv = np.clip(qv, -clip_lim, clip_lim)
            kv = np.clip(kv, -clip_lim, clip_lim)
            vv = np.clip(vv, -clip_lim, clip_lim)
        q_norm = getattr(self, "q_norm" + named)
        if q_norm is not None:
            qn_fn = head_layernorm if layer_norm else head_norm
            qv = qn_fn(qv, q_norm[at], eps)
            if kept >= 0:
                kv = qn_fn(kv, getattr(self, "k_norm" + named)[kept], eps)
        if self.value_norm and kept >= 0:
            vv = head_norm(vv, np.ones(size, dtype=np.float32), eps)

        n_heads = int(self.n_heads)
        l_kv_heads = int(use_facts["kv_heads"])
        d_k = size
        d_v = size
        q = qv.reshape(n_heads, d_k)
        k = kv.reshape(l_kv_heads, d_k)
        v = vv.reshape(l_kv_heads, d_v)
        if l_kv_heads != n_heads:
            kv_mul = n_heads // l_kv_heads
            k = np.repeat(k, kv_mul, axis=0)
            v = np.repeat(v, kv_mul, axis=0)

        cfg = getattr(self, "lightning_attn", None)
        scale = cfg.get("scale") if isinstance(cfg, dict) else None
        slopes = self._lightning_slopes(a, n_heads, layer_idx=layer_idx)
        state_buf = self._ensure_lightning_state(a, n_heads, d_k, d_v)
        prev_state = LightningAttnState(kv=state_buf[a])
        out, next_state = lightning_attn_step(q, k, v, prev_state, slopes, scale=scale)
        state_buf[a] = next_state.kv

        attended = out.reshape(-1)
        if self.wg is not None:
            attended = attended / (1.0 + np.exp(-(self.wg[a] @ xr)))
        if self.head_gate is not None:
            attended = (attended.reshape(-1, size) / (1.0 + np.exp(-(self.head_gate[a] @ xr)))[:, None]).reshape(-1)
        if self.rms_att_sub_weight is not None:
            attended = rmsnorm(attended, self.rms_att_sub_weight[a], eps)
        attended = wo[at] @ self.turned(attended)
        if self.bo is not None:
            attended = attended + self.bo[a]
        return attended

    def lightning_attention_prefill(
        self: Any,
        a: int,
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        *,
        layer_idx: int | None = None,
        chunk_size: int = 32,
        scale: float | None = None,
    ) -> tuple[np.ndarray, LightningAttnState]:
        """T3083: chunked causal prefill for Lightning Attention layer slot `a`, updating `self.lightning_state[a]`."""
        q_arr = np.asarray(q, dtype=np.float32)
        n_heads, d_k = int(q_arr.shape[1]), int(q_arr.shape[2])
        d_v = int(np.asarray(v).shape[2])
        slopes = self._lightning_slopes(a, n_heads, layer_idx=layer_idx)
        state_buf = self._ensure_lightning_state(a, n_heads, d_k, d_v)
        init_state = LightningAttnState(kv=state_buf[a])
        out, final_state = lightning_attn_prefill(
            q_arr,
            k,
            v,
            slopes,
            initial_state=init_state,
            chunk_size=chunk_size,
            scale=scale,
        )
        state_buf[a] = final_state.kv
        return out, final_state

    def _mamba2_slot(self: Any, a: int, layer_idx: int | None = None) -> int:
        """T3084: resolve dense Mamba2 state slot index for hybrid mixed-layer stacks."""
        raw_cfg = getattr(self, "mamba2", None)
        if isinstance(raw_cfg, Mapping) and layer_idx is not None:
            layers_cfg = raw_cfg.get("layers")
            if layers_cfg is not None:
                layers_list = list(layers_cfg)
                if layer_idx in layers_list:
                    return layers_list.index(layer_idx)
        return int(a)

    def _mamba2_config(self: Any, *, n_slots: int | None = None) -> Mamba2Config:
        """T3084: build a `Mamba2Config` from `self.mamba2` (dict or `Mamba2Config`)."""
        raw_cfg = getattr(self, "mamba2", None)
        if isinstance(raw_cfg, Mamba2Config):
            if n_slots is None or raw_cfg.n_layers == n_slots:
                return raw_cfg
            return Mamba2Config(
                d_model=raw_cfg.d_model,
                n_heads=raw_cfg.n_heads,
                head_dim=raw_cfg.head_dim,
                state_size=raw_cfg.state_size,
                n_groups=raw_cfg.n_groups,
                conv_kernel=raw_cfg.conv_kernel,
                n_layers=int(n_slots),
                rms_norm_eps=raw_cfg.rms_norm_eps,
                norm_before_gate=raw_cfg.norm_before_gate,
                chunk_size=raw_cfg.chunk_size,
                dt_limit=raw_cfg.dt_limit,
            )
        if not isinstance(raw_cfg, Mapping):
            raise ValueError("mamba2 layer requires `self.mamba2` config (dict or Mamba2Config)")
        merged: dict[str, Any] = dict(raw_cfg)
        if "d_model" not in merged and "hidden_size" not in merged:
            merged["d_model"] = int(getattr(self, "dim", 0))
        if "rms_norm_eps" not in merged:
            merged["rms_norm_eps"] = float(getattr(self, "rms_norm_eps", 1e-5))
        if n_slots is not None:
            merged["n_layers"] = int(n_slots)
        elif "n_layers" not in merged and "num_hidden_layers" not in merged:
            layers_cfg = merged.get("layers")
            merged["n_layers"] = len(layers_cfg) if layers_cfg is not None else int(getattr(self, "n_layers", 1))
        return Mamba2Config.from_dict(merged)

    def _ensure_mamba2_state(
        self: Any,
        slot: int,
        cfg: Mamba2Config,
    ) -> tuple[np.ndarray, np.ndarray]:
        """T3084: allocate `mamba2_conv_state` and `mamba2_ssm_state` lazily when not pre-allocated."""
        conv_buf = getattr(self, "mamba2_conv_state", None)
        ssm_buf = getattr(self, "mamba2_ssm_state", None)
        if conv_buf is None or ssm_buf is None:
            raw_cfg = getattr(self, "mamba2", None)
            layers_cfg = raw_cfg.get("layers") if isinstance(raw_cfg, Mapping) else None
            n_slots = max(
                len(layers_cfg) if layers_cfg is not None else int(cfg.n_layers),
                slot + 1,
            )
            alloc_cfg = {
                "n_heads": int(cfg.n_heads),
                "head_dim": int(cfg.head_dim),
                "state_size": int(cfg.state_size),
                "n_groups": int(cfg.n_groups),
                "conv_kernel": int(cfg.conv_kernel),
            }
            allocated = mamba2_states(alloc_cfg, n_slots, int(getattr(self, "dim", cfg.d_model)))
            conv_buf = allocated["mamba2_conv_state"]
            ssm_buf = allocated["mamba2_ssm_state"]
            self.mamba2_conv_state = conv_buf
            self.mamba2_ssm_state = ssm_buf
        return conv_buf, ssm_buf

    def _mamba2_layer_weights(
        self: Any,
        a: int,
        slot: int,
        *,
        layer_idx: int | None = None,
    ) -> Mapping[str, Any]:
        """T3084: resolve per-layer Mamba2 weight dictionary from `self.mamba2_weights`."""
        all_weights = getattr(self, "mamba2_weights", None)
        if all_weights is None:
            raise ValueError("mamba2 layer requires `self.mamba2_weights`")
        if isinstance(all_weights, Mapping):
            if layer_idx is not None and layer_idx in all_weights:
                return all_weights[layer_idx]
            if slot in all_weights:
                return all_weights[slot]
            if a in all_weights:
                return all_weights[a]
            return {
                k: (None if v is None else v[slot])
                for k, v in all_weights.items()
            }
        return all_weights[slot]

    @staticmethod
    def _mamba2_state_view(
        cfg: Mamba2Config,
        conv_buf: np.ndarray,
        ssm_buf: np.ndarray,
    ) -> Mamba2State:
        """T3084: wrap persistent state buffers in a `Mamba2State` view without copying."""
        view = Mamba2State.__new__(Mamba2State)
        view.cfg = cfg
        view.pos = 0
        view.conv_state = conv_buf
        view.ssm_state = ssm_buf
        return view

    def mamba2_layer(
        self: Any,
        a: int,
        xb: np.ndarray,
        *,
        layer_idx: int | None = None,
        facts: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """T3084: run one token through Mamba2 SSM layer slot `a`, updating persistent states in place."""
        del facts
        slot = self._mamba2_slot(a, layer_idx=layer_idx)
        cfg = self._mamba2_config()
        conv_buf, ssm_buf = self._ensure_mamba2_state(slot, cfg)
        weights = self._mamba2_layer_weights(a, slot, layer_idx=layer_idx)
        state_view = self._mamba2_state_view(cfg, conv_buf, ssm_buf)
        return mamba2_step(self.turned(xb), weights, cfg, state_view, layer_idx=slot)

    def mamba2_layer_prefill(
        self: Any,
        a: int,
        x_seq: np.ndarray,
        *,
        layer_idx: int | None = None,
    ) -> tuple[np.ndarray, Mamba2State]:
        """T3084: chunked SSD prefill for Mamba2 SSM layer slot `a`, updating persistent states in place."""
        slot = self._mamba2_slot(a, layer_idx=layer_idx)
        cfg = self._mamba2_config()
        conv_buf, ssm_buf = self._ensure_mamba2_state(slot, cfg)
        weights = self._mamba2_layer_weights(a, slot, layer_idx=layer_idx)
        state_view = self._mamba2_state_view(cfg, conv_buf, ssm_buf)
        out = mamba2_prefill(x_seq, weights, cfg, state_view, layer_idx=slot)
        return out, state_view

    def _mla_slot(self: Any, a: int, layer_idx: int | None = None) -> int:
        """T3138.1.1: resolve dense MLA cache slot index for full or hybrid MLA stacks."""
        raw_cfg = getattr(self, "mla", None)
        if isinstance(raw_cfg, Mapping) and layer_idx is not None:
            layers_cfg = raw_cfg.get("layers")
            if layers_cfg is not None:
                layers_list = list(layers_cfg)
                if layer_idx in layers_list:
                    return layers_list.index(layer_idx)
        return int(a)

    def _mla_config(self: Any) -> MlaConfig:
        """T3138.1.1: build a `MlaConfig` from `self.mla` (dict or `MlaConfig`)."""
        raw_cfg = getattr(self, "mla", None)
        if isinstance(raw_cfg, MlaConfig):
            return raw_cfg
        if not isinstance(raw_cfg, Mapping):
            raise ValueError("mla layer requires `self.mla` config (dict or MlaConfig)")
        return MlaConfig(
            dim=int(raw_cfg.get("dim", getattr(self, "dim", 0))),
            n_heads=int(raw_cfg.get("n_heads", getattr(self, "n_heads", 0))),
            kv_lora_rank=int(raw_cfg["kv_lora_rank"]),
            qk_nope_head_dim=int(raw_cfg["qk_nope_head_dim"]),
            qk_rope_head_dim=int(raw_cfg["qk_rope_head_dim"]),
            v_head_dim=int(raw_cfg["v_head_dim"]),
            q_lora_rank=None if raw_cfg.get("q_lora_rank") is None else int(raw_cfg["q_lora_rank"]),
            rope_theta=float(raw_cfg.get("rope_theta", getattr(self, "rope_theta", 10000.0))),
            rms_norm_eps=float(raw_cfg.get("rms_norm_eps", getattr(self, "rms_norm_eps", 1e-6))),
            max_seq_len=int(raw_cfg.get("max_seq_len", getattr(self, "seq_len", 4096))),
        )

    def _ensure_mla_cache(self: Any, slot: int, cfg: MlaConfig) -> MlaCompressedKvCache:
        """T3138.1.1: allocate `self.mla_cache` lazily when not pre-allocated."""
        cache = getattr(self, "mla_cache", None)
        if cache is None:
            raw_cfg = getattr(self, "mla", None)
            layers_cfg = raw_cfg.get("layers") if isinstance(raw_cfg, Mapping) else None
            n_slots = max(
                len(layers_cfg) if layers_cfg is not None else int(getattr(self, "n_layers", slot + 1)),
                slot + 1,
            )
            cache_dtype = raw_cfg.get("cache_dtype", raw_cfg.get("dtype", "float32")) if isinstance(raw_cfg, Mapping) else "float32"
            cache = mla_caches(cfg, n_slots, max_seq_len=cfg.max_seq_len, dtype=cache_dtype)["mla_cache"]
            self.mla_cache = cache
        return cache

    def _mla_layer_weights(
        self: Any,
        a: int,
        slot: int,
        *,
        layer_idx: int | None = None,
    ) -> Mapping[str, Any]:
        """T3138.1.1: resolve per-layer MLA weight dictionary from `self.mla_weights`."""
        all_weights = getattr(self, "mla_weights", None)
        if all_weights is None:
            raise ValueError("mla layer requires `self.mla_weights`")
        if isinstance(all_weights, Mapping):
            if layer_idx is not None and layer_idx in all_weights:
                return all_weights[layer_idx]
            if slot in all_weights:
                return all_weights[slot]
            if a in all_weights:
                return all_weights[a]
            return {
                k: (None if v is None else v[slot])
                for k, v in all_weights.items()
            }
        return all_weights[slot]

    def mla_attention(
        self: Any,
        a: int,
        xb: np.ndarray,
        pos: int,
        *,
        layer_idx: int | None = None,
        facts: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """T3138.1.1: run one token through DeepSeek MLA layer slot `a`, updating `self.mla_cache`."""
        del facts
        slot = self._mla_slot(a, layer_idx=layer_idx)
        cfg = self._mla_config()
        cache = self._ensure_mla_cache(slot, cfg)
        weights = self._mla_layer_weights(a, slot, layer_idx=layer_idx)
        raw_cfg = getattr(self, "mla", None)
        absorbed = bool(
            raw_cfg.get("absorbed", False)
            if isinstance(raw_cfg, Mapping)
            else getattr(self, "mla_absorbed", False)
        )
        attended = mla_forward_step(self.turned(xb), pos, slot, cfg, weights, cache, absorbed=absorbed)
        if getattr(self, "bo", None) is not None:
            attended = attended + self.bo[a]
        return attended

    def _llama4_config(self: Any) -> Llama4Config:
        """T3138.1.2: build a `Llama4Config` from `self.llama4` (dict or `Llama4Config`)."""
        raw_cfg = getattr(self, "llama4", None)
        if isinstance(raw_cfg, Llama4Config):
            return raw_cfg
        if not isinstance(raw_cfg, Mapping):
            raise ValueError("llama4 layer requires `self.llama4` config (dict or Llama4Config)")
        merged: dict[str, Any] = dict(raw_cfg)
        n_layers = int(merged.get("n_layers", getattr(self, "n_layers", 1)))
        merged.setdefault("dim", int(getattr(self, "dim", 0)))
        merged.setdefault("n_layers", n_layers)
        merged.setdefault("n_heads", int(getattr(self, "n_heads", 0)))
        merged.setdefault("n_kv_heads", int(getattr(self, "n_kv_heads", 0)))
        merged.setdefault("head_dim", int(getattr(self, "head_size", 0)))
        merged.setdefault("max_seq_len", int(getattr(self, "seq_len", 8192)))
        merged.setdefault("rms_norm_eps", float(getattr(self, "rms_norm_eps", 1e-5)))
        merged.setdefault("nope_layers", (False,) * n_layers)
        merged.setdefault("moe_layers", (False,) * n_layers)
        return Llama4Config.from_dict(merged)

    def _llama4_layer_params(
        self: Any,
        layer_idx: int,
        facts: Mapping[str, Any],
    ) -> tuple[bool, int, bool, float, float, bool]:
        """T3138.1.2: resolve (is_nope, chunk_size, use_temp, floor_scale, attn_scale, use_qk_norm) for attention."""
        raw_cfg = getattr(self, "llama4", None)
        if isinstance(raw_cfg, Llama4Config):
            is_nope = bool(raw_cfg.nope_layers[layer_idx]) if layer_idx < len(raw_cfg.nope_layers) else not bool(facts.get("rope", True))
            return (
                is_nope,
                int(raw_cfg.attention_chunk_size),
                bool(raw_cfg.use_temperature_tuning),
                float(raw_cfg.floor_scale),
                float(raw_cfg.attn_scale),
                bool(raw_cfg.use_qk_norm),
            )
        if not isinstance(raw_cfg, Mapping):
            return (not bool(facts.get("rope", True)), 8192, True, 8192.0, 0.1, False)
        nope_layers = raw_cfg.get("nope_layers", ())
        is_nope = bool(nope_layers[layer_idx]) if layer_idx < len(nope_layers) else not bool(facts.get("rope", True))
        return (
            is_nope,
            int(raw_cfg.get("attention_chunk_size", 8192)),
            bool(raw_cfg.get("use_temperature_tuning", True)),
            float(raw_cfg.get("floor_scale", 8192.0)),
            float(raw_cfg.get("attn_scale", 0.1)),
            bool(raw_cfg.get("use_qk_norm", False)),
        )

    def _ensure_llama4_cache(self: Any, cfg: Llama4Config) -> Llama4KvCache:
        """T3138.1.2: allocate `self.llama4_cache` lazily when not pre-allocated."""
        cache = getattr(self, "llama4_cache", None)
        if cache is None:
            cache = llama4_caches(cfg)["llama4_cache"]
            self.llama4_cache = cache
        return cache

    def _llama4_layer_weights(self: Any, layer_idx: int) -> Mapping[str, Any]:
        """T3138.1.2: resolve per-layer Llama 4 weight mapping from `self.llama4_weights`."""
        all_weights = getattr(self, "llama4_weights", None)
        if all_weights is None:
            raise ValueError("llama4 layer requires `self.llama4_weights`")
        if isinstance(all_weights, Mapping):
            if layer_idx in all_weights:
                return all_weights[layer_idx]
            if "layers" in all_weights:
                return all_weights["layers"][layer_idx]
        return all_weights[layer_idx]

    def llama4_layer(
        self: Any,
        layer_idx: int,
        x: np.ndarray,
        pos: int,
        *,
        facts: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """T3138.1.2: run one full Llama 4 decoder layer (iRoPE, chunked local attn, temp scaling, MoE/FFN)."""
        del facts
        cfg = self._llama4_config()
        cache = self._ensure_llama4_cache(cfg)
        weights = self._llama4_layer_weights(layer_idx)
        return llama4_layer_forward_step(x, pos, layer_idx, cfg, weights, cache)

    def _rwkv7_slot(self: Any, a: int, layer_idx: int | None = None) -> int:
        """T3138.1.3: resolve dense RWKV-7 state slot index for full or hybrid RWKV-7 stacks."""
        raw_cfg = getattr(self, "rwkv7", None)
        if isinstance(raw_cfg, Mapping) and layer_idx is not None:
            layers_cfg = raw_cfg.get("layers")
            if layers_cfg is not None:
                layers_list = list(layers_cfg)
                if layer_idx in layers_list:
                    return layers_list.index(layer_idx)
        return int(a)

    def _rwkv7_config(self: Any, *, n_slots: int | None = None) -> Rwkv7Config:
        """T3138.1.3: build a `Rwkv7Config` from `self.rwkv7` (dict or `Rwkv7Config`)."""
        raw_cfg = getattr(self, "rwkv7", None)
        if isinstance(raw_cfg, Rwkv7Config):
            if n_slots is None or raw_cfg.n_layers == n_slots:
                return raw_cfg
            return Rwkv7Config(
                dim=raw_cfg.dim,
                n_layers=int(n_slots),
                n_heads=raw_cfg.n_heads,
                head_dim=raw_cfg.head_dim,
                vocab_size=raw_cfg.vocab_size,
                ffn_dim=raw_cfg.ffn_dim,
                decay_lora=raw_cfg.decay_lora,
                a_lora=raw_cfg.a_lora,
                g_lora=raw_cfg.g_lora,
                layer_norm_eps=raw_cfg.layer_norm_eps,
                group_norm_eps=raw_cfg.group_norm_eps,
            )
        if not isinstance(raw_cfg, Mapping):
            raise ValueError("rwkv7 layer requires `self.rwkv7` config (dict or Rwkv7Config)")
        merged: dict[str, Any] = dict(raw_cfg)
        merged.setdefault("dim", int(getattr(self, "dim", 0)))
        if n_slots is not None:
            merged["n_layers"] = int(n_slots)
        elif "n_layers" not in merged:
            layers_cfg = merged.get("layers")
            merged["n_layers"] = len(layers_cfg) if layers_cfg is not None else int(getattr(self, "n_layers", 1))
        merged.setdefault("n_heads", int(getattr(self, "n_heads", 0)))
        merged.setdefault("head_dim", int(getattr(self, "head_size", 0)))
        merged.setdefault("ffn_dim", int(merged["dim"]) * 4)
        merged.setdefault("decay_lora", 1)
        merged.setdefault("a_lora", 1)
        merged.setdefault("g_lora", 1)
        merged.setdefault("layer_norm_eps", float(getattr(self, "rms_norm_eps", 1e-5)))
        return Rwkv7Config.from_dict(merged)

    def _ensure_rwkv7_state(self: Any, slot: int, cfg: Rwkv7Config) -> Rwkv7State:
        """T3138.1.3: allocate `self.rwkv7_state` lazily when not pre-allocated."""
        state = getattr(self, "rwkv7_state", None)
        if state is None:
            raw_cfg = getattr(self, "rwkv7", None)
            layers_cfg = raw_cfg.get("layers") if isinstance(raw_cfg, Mapping) else None
            n_slots = max(
                len(layers_cfg) if layers_cfg is not None else int(cfg.n_layers),
                slot + 1,
            )
            allocated = rwkv7_states(cfg, n_slots, int(getattr(self, "dim", cfg.dim)))
            state = allocated["rwkv7_state"]
            self.rwkv7_state = state
            self.rwkv7_att_x_prev = allocated["rwkv7_att_x_prev"]
            self.rwkv7_wkv_state = allocated["rwkv7_wkv_state"]
            self.rwkv7_ffn_x_prev = allocated["rwkv7_ffn_x_prev"]
        return state

    def _rwkv7_layer_weights(
        self: Any,
        a: int,
        slot: int,
        *,
        layer_idx: int | None = None,
    ) -> Mapping[str, Any]:
        """T3138.1.3: resolve per-layer RWKV-7 weight dictionary from `self.rwkv7_weights`."""
        all_weights = getattr(self, "rwkv7_weights", None)
        if all_weights is None:
            raise ValueError("rwkv7 layer requires `self.rwkv7_weights`")
        if isinstance(all_weights, Mapping):
            if layer_idx is not None and layer_idx in all_weights:
                return all_weights[layer_idx]
            if slot in all_weights:
                return all_weights[slot]
            if a in all_weights:
                return all_weights[a]
            if "layers" in all_weights:
                return all_weights["layers"][slot]
            return {
                k: (None if v is None else v[slot])
                for k, v in all_weights.items()
            }
        return all_weights[slot]

    def _rwkv7_has_channel_mix(self: Any, a: int, *, layer_idx: int | None = None) -> bool:
        """T3138.1.3: return True when RWKV-7 layer weights include Channel-Mixing FFN tensors."""
        slot = self._rwkv7_slot(a, layer_idx=layer_idx)
        weights = self._rwkv7_layer_weights(a, slot, layer_idx=layer_idx)
        return "ffn_key" in weights and "ffn_value" in weights

    def rwkv7_layer(
        self: Any,
        a: int,
        x: np.ndarray,
        *,
        layer_idx: int | None = None,
        facts: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """T3138.1.3: run one token through RWKV-7 Goose layer slot `a`, updating O(1) `self.rwkv7_state`."""
        del facts
        slot = self._rwkv7_slot(a, layer_idx=layer_idx)
        cfg = self._rwkv7_config()
        state = self._ensure_rwkv7_state(slot, cfg)
        weights = self._rwkv7_layer_weights(a, slot, layer_idx=layer_idx)
        out = rwkv7_time_mix_step(x, slot, cfg, weights, state)
        if "ffn_key" in weights and "ffn_value" in weights:
            out = rwkv7_channel_mix_step(out, slot, weights, state)
        return out

    def reset_stateful_runtime(self: Any) -> None:
        """T3138.3.1 / T314: Reset unified stateful runtime and pos-0 caches/states."""
        reset_pos0_state(self)

    def stateful_runtime_bytes(self: Any) -> int:
        """T3138.3.1: Total recurrent/conv state bytes managed by ``self.stateful_runtime``."""
        rt = getattr(self, "stateful_runtime", None)
        if rt is not None and callable(getattr(rt, "state_bytes", None)):
            return int(rt.state_bytes())
        total = 0
        for attr in ("conv_state", "delta_state", "mamba2_conv_state", "mamba2_ssm_state", "lightning_state"):
            arr = getattr(self, attr, None)
            if isinstance(arr, np.ndarray):
                total += int(arr.nbytes)
        rwkv_state = getattr(self, "rwkv7_state", None)
        if rwkv_state is not None:
            total += int(getattr(rwkv_state, "memory_bytes", 0))
        return total

    def check_pos0_invariants(self: Any, *, expect_post_pos0: bool = False) -> Pos0InvariantReport:
        """T314: Check pos-0 KV and conv/recurrent cache invariants on this model."""
        return check_pos0_invariants(self, expect_post_pos0=expect_post_pos0)
