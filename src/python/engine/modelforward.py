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
from __future__ import annotations

import math
from collections.abc import Mapping
from functools import partial
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from engine.gated_residual import hyper_connection_combine, hyper_connection_mix
from engine.layers import (
    DEFAULT_ALIBI_BIAS_MAX,
    GPT_OSS_SWIGLU_ALPHA,
    alibi_bias,
    alibi_slopes,
    apply_irope,
    gpt_oss_swiglu,
    head_layernorm,
    head_norm,
    layernorm,
    llama4_attention_step,
    quick_gelu,
    relu2,
    rmsnorm,
    silu,
    unrotate,
    xielu,
)
from engine.mla import MlaConfig
from engine.modelforward_stateful import StatefulForwardMixin
from engine.modelsetup import (
    KV_START as KV_START,
)
from engine.modelsetup import (
    MADE as MADE,
)
from engine.modelsetup import (
    OPTIONS as OPTIONS,
)
from engine.modelsetup import (
    OWN as OWN,
)
from engine.modelsetup import (
    PLANNED as PLANNED,
)
from engine.modelsetup import (
    PROMPT_BLOCK as PROMPT_BLOCK,
)
from engine.modelsetup import (
    STATEFUL_LAYERS as STATEFUL_LAYERS,
)
from engine.modelsetup import (
    SWITCHES as SWITCHES,
)
from engine.modelsetup import (
    backend_text as backend_text,
)
from engine.modelsetup import (
    convolution_states as convolution_states,
)
from engine.modelsetup import (
    lightning_attn_states as lightning_attn_states,
)
from engine.modelsetup import (
    linear_states as linear_states,
)
from engine.modelsetup import (
    llama4_caches as llama4_caches,
)
from engine.modelsetup import (
    mamba2_states as mamba2_states,
)
from engine.modelsetup import (
    mla_caches as mla_caches,
)
from engine.modelsetup import (
    numpy_caches as numpy_caches,
)
from engine.modelsetup import (
    numpy_states as numpy_states,
)
from engine.modelsetup import (
    rwkv7_states as rwkv7_states,
)
from engine.modelsetup import (
    suited as suited,
)
from engine.modelsetup import (
    switches as switches,
)
from engine.modelsetup import (
    turned_by as turned_by,
)
from engine.modelsetup import (
    turned_heads as turned_heads,
)
from engine.ngram_ple import qwen4_ple_embed, qwen4_ple_step
from engine.plan import ATTENTION
from engine.rwkv7 import Rwkv7Config
from engine.sparse_attn import aggregate_key_blocks, project_indexer_qk, select_sparse_blocks, sparse_attention


def _apply_norm(v: NDArray[Any], w: Any, b: Any, *, layer_norm: bool, eps: float) -> NDArray[Any]:
    if layer_norm:
        return layernorm(v, w, b, eps)
    return rmsnorm(v, w, eps) if w is not None else v


class LlamaForwardMixin(StatefulForwardMixin):
    def _grow_kv_cache_if_needed(self: Any, pos: int) -> None:
        key_cache = getattr(self, "key_cache", None)
        if key_cache is None or len(key_cache) == 0:
            return
        first_kv = key_cache[0]
        if first_kv is None or pos < first_kv.shape[-2]:
            return
        positions = min(max(2 * first_kv.shape[-2], pos + 1), self.seq_len)
        for name in ("key_cache", "value_cache"):
            cache = getattr(self, name)
            if isinstance(cache, list):
                cache_list = cast(list[NDArray[Any] | None], cache)
                setattr(
                    self,
                    name,
                    [
                        layer
                        if layer is None
                        else np.concatenate(
                            [layer, np.zeros((*layer.shape[:-2], positions - layer.shape[-2], layer.shape[-1]), dtype=np.float32)],
                            axis=-2,
                        )
                        for layer in cache_list
                    ],
                )
            else:
                setattr(
                    self,
                    name,
                    np.concatenate(
                        [cache, np.zeros((*cache.shape[:-2], positions - cache.shape[-2], cache.shape[-1]), dtype=np.float32)],
                        axis=-2,
                    ),
                )

    def _resolve_activation(self: Any) -> Any:
        activation = self.activation
        if activation == "silu":
            return silu
        if activation == "relu2":
            return relu2
        if activation == "quick_gelu":
            return quick_gelu
        if activation == "xielu":
            xielu_params = getattr(self, "xielu_params", None)
            return partial(xielu, **xielu_params) if xielu_params else xielu
        return activation

    def _reset_forward_states_at_pos(self: Any, pos: int, token: Any, embedding: Any) -> None:
        if pos == 0:
            self._forward_tokens = cast(list[int], [])
            for attr in ("ple_conv_state", "lightning_state", "mamba2_conv_state", "mamba2_ssm_state"):
                arr = getattr(self, attr, None)
                if arr is not None:
                    arr.fill(0.0)
            for attr in ("mla_cache", "llama4_cache", "stateful_runtime"):
                obj = getattr(self, attr, None)
                if obj is not None and callable(getattr(obj, "reset", None)):
                    obj.reset()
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

    def _forward_layer_attention_branch(
        self: Any,
        l: int,
        a: int,
        facts: Any,
        x: Any,
        xb: Any,
        pos: int,
        tables: Any,
        local: Any,
        eps: float,
        layer_norm: bool,
        partly: bool,
        turned: Any,
        stateful: Any,
        is_rwkv7_layer: bool,
        llama4_cfg: Any,
    ) -> tuple[Any, bool]:
        lightning_cfg = getattr(self, "lightning_attn", None)
        mamba2_cfg = getattr(self, "mamba2", None)
        mla_cfg = getattr(self, "mla", None)
        if is_rwkv7_layer:
            return (self.rwkv7_layer(a, x, layer_idx=l, facts=facts) - x).astype(np.float32), True
        if facts["kind"] == "mla" or (
            isinstance(mla_cfg, Mapping) and l in cast(Mapping[str, Any], mla_cfg).get("layers", ())
        ) or (
            isinstance(mla_cfg, MlaConfig) and facts["kind"] == ATTENTION
        ):
            return self.mla_attention(a, xb, pos, layer_idx=l, facts=facts), False
        if facts["kind"] == "lightning_attn" or (
            lightning_cfg is not None and l in lightning_cfg.get("layers", ())
        ):
            return self.lightning_attention(a, xb, layer_idx=l, facts=facts), False
        if facts["kind"] == "mamba2" or (
            isinstance(mamba2_cfg, Mapping) and l in cast(Mapping[str, Any], mamba2_cfg).get("layers", ())
        ):
            return self.mamba2_layer(a, xb, layer_idx=l, facts=facts), False
        if facts["kind"] != ATTENTION:
            if stateful is None:
                raise RuntimeError(f"Stateful layer handler is not initialized for layer {l} ({facts['kind']})")
            return stateful(a, xb), False
        return self._forward_attention(
            l, a, facts, xb, pos, tables, local, eps, layer_norm, partly, turned, llama4_cfg
        ), False

    def _forward_ngram_ple_step(
        self: Any, l: int, x: Any, use_hc: bool, hc_streams: Any, eps: float
    ) -> tuple[Any, Any]:
        if (
            self.ngram_ple is None
            or self.ngram_ple_table is None
            or self.ple_conv_state is None
            or l not in self._ple_layer_map
        ):
            return x, hc_streams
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
        return x, hc_streams

    def _finalize_forward_output(
        self: Any,
        x: Any,
        use_hc: bool,
        hc_streams: Any,
        norm: Any,
        turned: Any,
        eps: float,
        need_logits: bool,
        return_hidden: bool,
    ) -> Any:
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
            logits = self.wcls @ turned(norm(x, self.rms_final_weight, self.ln_final_bias))
        if self.logit_scale != 1.0:
            logits = (logits * np.float32(self.logit_scale)).astype(np.float32)
        if self.softcap:
            logits = (np.float32(self.softcap) * np.tanh(logits / np.float32(self.softcap))).astype(np.float32)
        return logits

    def forward(self: Any, token: int, pos: int, need_logits: bool = True, return_hidden: bool = False, embedding: Any = None) -> Any:
        """The forward pass in NumPy, the reference: the logits after this token at this position (None where they
        are not needed), with its keys and values, or its layers' states, kept for the tokens after it."""
        self._grow_kv_cache_if_needed(pos)
        freq_cis_real = getattr(self, "freq_cis_real", None)
        freq_cis_imag = getattr(self, "freq_cis_imag", None)
        tables = (
            (freq_cis_real[pos], freq_cis_imag[pos])
            if (freq_cis_real is not None and freq_cis_imag is not None)
            else (None, None)
        )
        local = self.local_cis and (self.local_cis[0][pos], self.local_cis[1][pos])
        layer_norm, gated_ffn = self.layer_norm, self.gated_ffn
        activation = self._resolve_activation()
        stateful = None
        if self.stateful is not None:
            self.follow(pos)
            stateful = getattr(self, self.stateful)
        eps = self.rms_norm_eps
        norm = partial(_apply_norm, layer_norm=layer_norm, eps=eps)
        partly = self.partly
        self._reset_forward_states_at_pos(pos, token, embedding)

        x = np.asarray(embedding, dtype=np.float32).reshape(-1) if embedding is not None else self.embedding(token)
        inputs = None
        if self.per_layer_table is not None:
            projected = head_norm(self.per_layer_projection @ x, self.per_layer_norm, eps)
            inputs = (projected + self.embedding(token, self.per_layer_table)).reshape(self.n_layers, -1)
        if self.positions is not None:
            x = x + self.positions[pos]
        turned = self.turned
        if self.rotated is not None:
            x = unrotate(x, self.rotated["signs"][self.dim], self.rotated["block"])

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

        ran_rwkv7 = False
        llama4_cfg = getattr(self, "llama4", None)
        rwkv7_cfg = getattr(self, "rwkv7", None)
        for l, facts in enumerate(self.layers):
            a = facts["place"]
            if facts["kind"] == "llama4" or (
                llama4_cfg is not None and getattr(self, "llama4_weights", None) is not None
            ):
                x = self.llama4_layer(l, x, pos, facts=facts)
                if self.layer_scale is not None:
                    x = x * self.layer_scale[l]
                continue
            is_rwkv7_layer = facts["kind"] == "rwkv7" or (
                isinstance(rwkv7_cfg, Mapping) and l in cast(Mapping[str, Any], rwkv7_cfg).get("layers", ())
            ) or (
                isinstance(rwkv7_cfg, Rwkv7Config) and getattr(self, "rwkv7_weights", None) is not None
            )
            if is_rwkv7_layer and self._rwkv7_has_channel_mix(a, layer_idx=l):
                x = self.rwkv7_layer(a, x, layer_idx=l, facts=facts)
                ran_rwkv7 = True
                if self.layer_scale is not None:
                    x = x * self.layer_scale[l]
                continue
            attn_inject = None
            if use_hc and hc_streams is not None and self.hc_attn_norm is not None:
                xb, attn_inject = hyper_connection_mix(
                    hc_streams, self.hc_attn_norm[l], self.hc_attn_down_inject[l], self.hc_attn_up[l], eps=eps
                )
            else:
                xb = norm(
                    x,
                    self.rms_att_weight[l] if self.rms_att_weight is not None else None,
                    self.ln_att_bias[l] if layer_norm and self.ln_att_bias is not None else None,
                )
            attended, layer_ran_rwkv7 = self._forward_layer_attention_branch(
                l, a, facts, x, xb, pos, tables, local, eps, layer_norm, partly, turned, stateful, is_rwkv7_layer, llama4_cfg
            )
            ran_rwkv7 = ran_rwkv7 or layer_ran_rwkv7
            if self.rms_att_post_weight is not None:
                attended = rmsnorm(attended, self.rms_att_post_weight[l], eps)
            before = x
            ffn_inject = None
            if use_hc and hc_streams is not None and attn_inject is not None:
                hc_streams = hyper_connection_combine(hc_streams, attended, attn_inject)
                xb, ffn_inject = hyper_connection_mix(
                    hc_streams, self.hc_ffn_norm[l], self.hc_ffn_down_inject[l], self.hc_ffn_up[l], eps=eps
                )
            else:
                x = x + attended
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
            x, hc_streams = self._forward_ngram_ple_step(l, x, use_hc, hc_streams, eps)
            if inputs is not None:
                x = x + rmsnorm(self.ple_proj[l] @ (activation(self.ple_gate[l] @ x) * inputs[l]), self.ple_post[l], eps)
            if self.layer_scale is not None:
                x = x * self.layer_scale[l]

        if ran_rwkv7:
            stateful_rt = getattr(self, "stateful_runtime", None)
            if stateful_rt is not None and callable(getattr(stateful_rt, "reset", None)):
                stateful_rt.reset()
            rwkv7_state = getattr(self, "rwkv7_state", None)
            if rwkv7_state is not None:
                rwkv7_state.pos += 1

        return self._finalize_forward_output(x, use_hc, hc_streams, norm, turned, eps, need_logits, return_hidden)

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
            weights: NDArray[np.float32]
            if self.moe.get("router") == "sigmoid":
                scores = np.asarray(
                    np.float32(1.0)
                    / (np.float32(1.0) + np.exp(np.clip(-logits_e, np.float32(-80.0), np.float32(80.0)))),
                    dtype=np.float32,
                )
                order = np.argsort(-scores, kind="stable")[:top_k]
                weights = np.asarray(scores[order], dtype=np.float32).copy()
            else:
                shifted = logits_e - np.max(logits_e)
                probs = np.asarray(np.exp(shifted), dtype=np.float32)
                probs = np.asarray(probs / np.float32(np.sum(probs)), dtype=np.float32)
                order = np.argsort(-probs, kind="stable")[:top_k]
                weights = np.asarray(probs[order], dtype=np.float32).copy()
            if self.moe["norm_topk"]:
                denom = float(np.sum(weights))
                if denom > 0.0:
                    weights = np.asarray(weights / np.float32(denom), dtype=np.float32)
            routed_scale = self.moe.get("routed_scaling_factor")
            if routed_scale is not None and float(routed_scale) != 1.0:
                weights = np.asarray(weights * np.float32(routed_scale), dtype=np.float32)
            swiglu_limit = self.moe.get("swiglu_limit")
            swiglu_alpha = self.moe.get("swiglu_alpha", GPT_OSS_SWIGLU_ALPHA)
            hb_out = np.zeros_like(x, dtype=np.float32)
            for eid, weight in zip(order.tolist(), weights.tolist(), strict=False):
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
                if w3 is None:
                    raise RuntimeError(f"Gated FFN layer {l} is missing w3 weights")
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
                if self.b1 is None or self.b2 is None:
                    raise RuntimeError(f"Plain FFN layer {l} is missing b1/b2 bias weights")
                ffn_plain_out = w2[at] @ activation(hb + self.b1[l]) + self.b2[l]
                if use_hc and hc_streams is not None and ffn_inject is not None:
                    hc_streams = hyper_connection_combine(hc_streams, ffn_plain_out, ffn_inject)
                else:
                    x = x + ffn_plain_out
        return x, hc_streams


_LlamaForwardMixin = LlamaForwardMixin
