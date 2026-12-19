# What a layer computes that is no matrix product: the norms and activations, RoPE's angles, and the forms of the
# layers that are no plain attention (Qwen3.5's linear attention, LFM2's convolutions, a rotated basis).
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
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from engine.classic_ops import (
    DEFAULT_ALIBI_BIAS_MAX as DEFAULT_ALIBI_BIAS_MAX,
)
from engine.classic_ops import (
    DEFAULT_XIELU_ALPHA_N as DEFAULT_XIELU_ALPHA_N,
)
from engine.classic_ops import (
    DEFAULT_XIELU_ALPHA_P as DEFAULT_XIELU_ALPHA_P,
)
from engine.classic_ops import (
    DEFAULT_XIELU_BETA as DEFAULT_XIELU_BETA,
)
from engine.classic_ops import (
    DEFAULT_XIELU_EPS as DEFAULT_XIELU_EPS,
)
from engine.classic_ops import (
    alibi_bias as alibi_bias,
)
from engine.classic_ops import (
    alibi_slopes as alibi_slopes,
)
from engine.classic_ops import (
    quick_gelu as quick_gelu,
)
from engine.classic_ops import (
    relu2 as relu2,
)
from engine.classic_ops import (
    xielu as xielu,
)
from engine.layout import linear_widths
from engine.proxy import plain


def partial_rope(heads: NDArray[Any], cos: NDArray[Any], sin: NDArray[Any], rotary: int) -> NDArray[Any]:
    """GPT-NeoX rotates the first rotary values of every head and leaves the rest alone."""
    turned = rope(heads[:, :rotary], cos[:rotary // 2], sin[:rotary // 2])
    return np.concatenate([turned, heads[:, rotary:]], axis=1) if rotary < heads.shape[1] else turned


# the epsilon of RMSNorm where config.json does not say another (T124: Qwen3's 1e-6 moved perplexity by 0.12%)
RMS_EPS = 1e-5


def rmsnorm(x: np.ndarray[Any, Any], weight: np.ndarray[Any, Any] | None = None, eps: float = RMS_EPS) -> np.ndarray[Any, Any]:
    with np.errstate(over="ignore", invalid="ignore"):
        normed = x / np.sqrt(x.dot(x) / x.size + np.float32(eps))
        return normed if weight is None else weight * normed


def head_norm(x: NDArray[Any], weight: NDArray[Any], eps: float = RMS_EPS) -> NDArray[Any]:
    """rmsnorm() of every head of x (heads one after another), all with the same weight of one head's size."""
    heads = x.reshape(-1, weight.size)
    return (weight * heads / np.sqrt((heads * heads).mean(axis=1, keepdims=True) + np.float32(eps))).reshape(-1)


def head_layernorm(x: NDArray[Any], weight: NDArray[Any], eps: float = RMS_EPS) -> NDArray[Any]:
    """T3063: Cohere per-head LayerNorm without bias (heads one after another), all with the same weight of one head's size."""
    heads = x.reshape(-1, weight.size)
    centred = heads - heads.mean(axis=1, keepdims=True)
    return (weight * centred / np.sqrt((centred * centred).mean(axis=1, keepdims=True) + np.float32(eps))).reshape(-1)


def layernorm(x: NDArray[Any], weight: NDArray[Any] | None = None, bias: NDArray[Any] | None = None, eps: float = RMS_EPS) -> NDArray[Any]:
    """GPT-2/NeoX/StableLM/Cohere/OLMo LayerNorm: normalize by mean and variance, optional weight and bias."""
    centred = x - x.mean()
    normed = centred / np.sqrt(centred.dot(centred) / x.size + np.float32(eps))
    if weight is not None:
        normed = weight * normed
    if bias is not None:
        normed = normed + bias
    return normed


def gelu(x: Any) -> np.ndarray[Any, Any]:
    """GPT-2's gelu_new: the tanh approximation, written with exp so that the kernel can do the same.
    (T261: a Gemma's activations go past where float32's exp overflows, to an infinity that makes the 0 it should be:
    the same numbers as ever, without NumPy's warning of it.)"""
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    with np.errstate(over="ignore"):
        return x * (1.0 / (1.0 + np.exp(-2.0 * inner)))


def gelu_erf(x: Any) -> np.ndarray[Any, Any]:
    """T342: the exact GELU, x * (1 + erf(x / sqrt(2))) / 2 (transformers' "gelu", a Spark-X2.5's), written as the
    kernel computes it: erf by Abramowitz and Stegun's 7.1.26 (Handbook of Mathematical Functions, 1964: within 1.5e-7
    of erf everywhere), a polynomial in t = 1 / (1 + p z) times exp(-z * z), z = |x| / sqrt(2). For x of either sign
    the polynomial is 1 - erf(z) (none of erf's 1 is subtracted where x is negative and the GELU small), so
    gelu(x) = x * (1 - h) for x >= 0 and x * h below, h = poly(t) exp(-z * z) / 2. z is taken as 9 past 9 (|x| past
    12.7, where h is below 1e-36 either way), so that exp's argument stays above -87, where the kernel's two exps are
    the same to the bit. In float32, step by step as the kernel takes them (tests/smoke.ts holds the two together)."""
    x = np.asarray(x, dtype=np.float32)
    z = np.minimum(np.abs(x) * np.float32(0.7071067811865476), np.float32(9.0))
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(0.3275911) * z)
    poly = t * (np.float32(0.254829592) + t * (np.float32(-0.284496736) + t * (np.float32(1.421413741)
                + t * (np.float32(-1.453152027) + t * np.float32(1.061405429)))))
    half = np.asarray(np.float32(0.5) * poly * np.exp(-(z * z)), dtype=np.float32)
    return np.asarray(x * np.where(x >= 0, np.float32(1.0) - half, half), dtype=np.float32)


# Qwen3.5 and Qwen3.8 (config.json's model_type qwen3_5; arch="qwen35" here) mix two kinds of layers: every "every"-th
# layer (layer l where (l + 1) % every == 0; every is 4) attends over all positions as a Qwen3 does, and the others
# are Gated DeltaNet layers ("linear attention"), which keep a state of a fixed size instead of keys and values.
# The computation is taken from transformers' modeling code (Apache-2.0; the formulas, no line of it):
# https://github.com/huggingface/transformers/blob/7fb5bcd1d4b8a5c225a2c33429b2e9e023dd61ae/src/transformers/models/qwen3_5/modeling_qwen3_5.py
# (Qwen3_5GatedDeltaNet and torch_recurrent_gated_delta_rule, lines 437 to 662; Qwen3_5Attention, 748 to 820;
# Qwen3_5RMSNorm, 840 to 854; Qwen3_5RMSNormGated, 217 to 233), with the numbers of
# https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json
#
# Both kinds: x += mixer(norm(x)), then x += w2(silu(w1(norm(x))) * w3(norm(x))), a Llama's. RMSNorm multiplies by
# 1 + weight there; the converter adds the 1, so the file holds what rmsnorm() multiplies by.
#
# A Gated DeltaNet layer, one token (xb = norm(x); K key heads of key_dim, V value heads of value_dim, V a multiple of
# K; the state S of every value head is a matrix (key_dim, value_dim), zero before the first token):
#   mixed = wqkv xb                      2 K key_dim + V value_dim values: q, k and v, one after another
#   z = wz xb, b = wb xb, a = wa xb      V value_dim, V and V values
#   c = silu(sum over j of conv[j] * mixed of (conv - 1 - j) tokens ago)
#                                        a causal convolution of each channel with its own conv taps over this token
#                                        and the conv - 1 before it (zeros before the first token), then SiLU
#   q, k, v = c cut at 2 K key_dim       q and k in K heads, v in V heads
#   q = q / sqrt(sum(q * q) + 1e-6) / sqrt(key_dim), k = k / sqrt(sum(k * k) + 1e-6), head by head
#   value head h uses key head h // (V / K) (repeat_interleave)
#   beta = sigmoid(b), g = decay * softplus(a + dt_bias)      decay is -exp(A_log), which the converter computes
#   for every value head h:
#     S = S * exp(g[h])
#     delta = (v[h] - k[h] S) * beta[h]                       k[h] S: the sum over i of k[h][i] * S[i, :]
#     S = S + k[h] (outer) delta
#     o[h] = q[h] S
#   o[h] = delta_norm * o[h] / sqrt(mean(o[h] * o[h]) + eps) * silu(z[h])      delta_norm: value_dim weights, as stored
#   the layer's output is wout o
# transformers runs a prompt through a chunked form of the same rule (torch_chunk_gated_delta_rule); token by token it
# is this (tests/reference/reference_qwen35.py compares the two on the real model).
#
# A full-attention layer is a Qwen3's (heads of head_dim, each head of q and k normalized, grouped keys and values)
# with two differences. RoPE turns only the first rotary values of every head (64 of 256, theta 1e7: text has the
# same position on all three axes of the model's 3D RoPE, which is then the ordinary one). And q's matrix has twice
# the rows: each head's q, then as many values of a gate; the attention's output is multiplied by sigmoid(gate)
# before wo. The converter cuts the matrix into wq and wg.
# (the numbers of these layers, FORM's "linear", are read by linear_form() in engine/layout.py)


def silu(x: Any) -> np.ndarray[Any, Any]:
    return x / (1.0 + np.exp(-x))


GPT_OSS_SWIGLU_ALPHA = 1.702


def gpt_oss_swiglu(gate: Any, up: Any, limit: float = 7.0, alpha: float = GPT_OSS_SWIGLU_ALPHA) -> NDArray[Any]:
    """T3007.2: Clipped gpt-oss SwiGLU activation:
    gate_c = min(gate, limit), up_c = clamp(up, -limit, limit),
    out = (up_c + 1.0) * gate_c * sigmoid(alpha * gate_c)."""
    lim = np.float32(limit)
    alp = np.float32(alpha)
    g = np.minimum(np.asarray(gate, dtype=np.float32), lim)
    u = np.clip(np.asarray(up, dtype=np.float32), -lim, lim)
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-alp * g, np.float32(-80.0), np.float32(80.0))))
    return ((u + np.float32(1.0)) * g * sig).astype(np.float32, copy=False)


def softplus(x: NDArray[Any]) -> NDArray[Any]:
    """log(1 + exp(x)), and x itself past 20: torch's softplus as Qwen3.5 calls it."""
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0)))).astype(np.float32)


def l2_heads(x: NDArray[Any], heads: int) -> NDArray[Any]:
    """Each of heads rows of x over its length: x / sqrt(sum(x * x) + 1e-6), the l2norm of the gated delta rule."""
    rows = x.reshape(heads, -1)
    return rows / np.sqrt((rows * rows).sum(axis=1, keepdims=True) + np.float32(1e-6))


def delta_rule(state: NDArray[Any], q: NDArray[Any], k: NDArray[Any], v: NDArray[Any], beta: NDArray[Any], decay: NDArray[Any]) -> NDArray[Any]:
    """One token of the gated delta rule: state (value heads, key_dim, value_dim) is updated in place, and what q reads
    of it is returned (value heads, value_dim). q and k: (value heads, key_dim), v: (value heads, value_dim), beta and
    decay (exp(g)): one of each a head."""
    state *= decay[:, None, None]
    delta = (v - (k[:, None, :] @ state)[:, 0]) * beta[:, None]
    state += k[:, :, None] * delta[:, None, :]
    return (q[:, None, :] @ state)[:, 0]


# Liquid AI's LFM2 and LFM2.5 (config.json's model_type lfm2; arch="lfm2" here) mix two kinds of layers in an order
# the config.json lists (layer_types; LFM2.5-350M: conv, conv, full_attention, conv, conv, full_attention, ...):
# layers that attend over all positions, and convolution layers, which look at this token and the two before it.
# The computation is taken from transformers' modeling code (Apache-2.0; the formulas, no line of it):
# https://github.com/huggingface/transformers/blob/7cd73d9df0c14b151c684b708a9f27d8d0349dfe/src/transformers/models/lfm2/modeling_lfm2.py
# (Lfm2ShortConv with causal_conv1d_update and causal_conv1d_fn, lines 280 to 389; Lfm2Attention, 209 to 265; Lfm2MLP,
# 119 to 136; Lfm2DecoderLayer, 392 to 434; Lfm2Model.forward, 477 to 533), with the numbers of
# https://huggingface.co/LiquidAI/LFM2.5-350M/blob/9e6c6ccf47cd318696e137d381a7ded8fe4df09f/config.json
# and llama.cpp's graph of the same model, which computes the same (src/models/lfm2.cpp, build_shortconv_block, at
# f1cee9941b0e843ea260bf8dd9a090fbd9711b6a).
#
# One token (x: the token's row of the embedding as it is; RMSNorm multiplies by its weight as stored, eps 1e-5):
#   for every layer:
#     xb = operator_norm(x)
#     an attention layer:   x += wo attention(q, k, v)       a Qwen3's: q, k, v = wq xb, wk xb, wv xb, every head of q
#                                                            and of k normalized (weights of one head's size), RoPE
#                                                            over the whole head (theta 1e6), grouped keys and values,
#                                                            scores divided by sqrt(head), no bias anywhere
#     a convolution layer:  B, C, z = win xb cut in three    win has 3 dim rows: dim values each, one after another
#                           h = B * z                        value by value
#                           c = sum over j of conv[j] * h of (taps - 1 - j) tokens ago
#                                                            a causal convolution of each channel with its own taps
#                                                            over this token and the taps - 1 before it (zeros before
#                                                            the first token); taps is 3 (conv_L_cache). No activation
#                           x += wout (C * c)
#     x += w2(silu(w1 xn) * w3 xn), xn = ffn_norm(x)         a Llama's FFN
#   logits = embedding (the same table) times embedding_norm(x)       the last norm is called so; it is the last
# A convolution layer keeps no keys and values: its state is the h of the last taps - 1 tokens (2 dim numbers a layer).
# transformers pads a whole sequence with taps - 1 zeros in front (causal_conv1d_fn), and token by token keeps those
# values in its cache (causal_conv1d_update): the same numbers.
# (which layers those are and their taps, FORM's "convolution", are read by convolution_form() in engine/layout.py)


# Google's Gemma 3, the text model (config.json's model_type gemma3_text; arch="gemma3" here): a Qwen3's attention and
# a gated FFN, with a norm behind each of the two as well as in front, and layers of two kinds that config.json lists
# (layer_types; where it does not, every sliding_window_pattern-th is a "full_attention" layer and the others are
# "sliding_attention" ones: five of every six).
# The computation is taken from transformers' modeling code (Apache-2.0; the formulas, no line of it):
# https://github.com/huggingface/transformers/blob/28034545c35acac05793695bd5c878f66e6b544e/src/transformers/models/gemma3/modeling_gemma3.py
# (Gemma3TextScaledWordEmbedding, lines 105 to 116; Gemma3MLP, 119 to 132; Gemma3RMSNorm, 135 to 152;
# Gemma3RotaryEmbedding, 155 to 214; Gemma3Attention, 297 to 372; Gemma3DecoderLayer, 375 to 419; Gemma3TextModel and
# Gemma3ForCausalLM, 474 to 648; masking_utils.py's sliding_window_overlay for the window), with the numbers of
# https://huggingface.co/unsloth/gemma-3-270m-it/blob/23cf460f6bb16954176b3ddcc8d4f250501458a9/config.json
# and llama.cpp's graph of the same model, which computes the same (src/models/gemma3.cpp at
# 4413a192410fad1f054e9216114087a3e01527a0).
#
# One token (RMSNorm multiplies by 1 + weight, eps 1e-6; the converter adds the 1, as it does a Qwen3.5's):
#   x = the token's row of the embedding times sqrt(dim)
#   for every layer:
#     xb = norm(x)
#     q, k, v = wq xb, wk xb, wv xb        heads of head_dim (256: 4 of them in a dim of 640, one of k and v for all)
#     every head of q and of k normalized (weights of one head's size), then RoPE over the whole head
#     scores = q k / sqrt(query_pre_attn_scalar)      which is head_dim in the 270M and the 1B: a Llama's scores
#     a full-attention layer attends every position so far, and RoPE turns its q and k by the base rope_theta (1e6)
#     a sliding-attention layer attends the last sliding_window positions (512), this one among them
#       (position t where t > pos - sliding_window), and RoPE turns its q and k by rope_local_base_freq (1e4)
#     x += post_attention_norm(wo attention)
#     xn = pre_feedforward_norm(x)
#     x += post_feedforward_norm(w2(gelu(w1 xn) * w3 xn))      gelu_pytorch_tanh, which is gelu() above
#   logits = embedding (the same table) times norm(x)
# The engine has the two norms behind as rows of the file (rms_att_post_weight, rms_ffn_post_weight), the GELU as a
# fact of the architecture (engine/layout.py's Layout: activation) and the sliding-attention layers as its local layers
# (local_layers(): the options say which they are, their window and their base). The keys and values of every
# position are kept, and a local layer reads the last of them. The sqrt(dim) is in no forward pass: the converter
# multiplies the table by it and, the table being the classifier too, divides the last norm's weight by it, which
# gives the same logits (convert/families/gemma3.py).


# T612: Google's Gemma 2 (config.json's model_type gemma2; arch="gemma2" here) is the Gemma 3 above but for four things,
# by transformers' modeling_gemma2.py at the same commit (Gemma2Attention's eager attention, Gemma2ForCausalLM) and
# llama.cpp's graph (src/models/gemma2.cpp): no norms of the heads of q and k; the scores capped after they are scaled,
#     scores = attn_logit_softcapping * tanh(q k / sqrt(query_pre_attn_scalar) / attn_logit_softcapping)     (50)
# (the options' score_softcap: the converter folds sqrt(head_dim / query_pre_attn_scalar) into q: 256 / 224 in the 2B, 1 in the 9B);
# the logits capped the same way by final_logit_softcapping (30, the options' softcap); and one local layer of every two,
# the first among them (a window of 4096, the page's whole context), turned by the one base of RoPE (1e4).


# XHToken's Spark-X2.5 (config.json's model_type spark2_5; arch="spark" here, T339 to T342): a Llama's attention and
# FFN with layers of two kinds that config.json lists (layer_types: three "sliding_attention" layers of every four).
# The computation is taken from the model's own modeling code (Apache-2.0; the formulas, no line of it):
# https://huggingface.co/XHToken/Spark-X2.5-1.7B/blob/14d6e83c13c7add2b62a7c39b2131f4ed1cddcf8/modeling_spark.py
# (compute_rope_cos_sin and apply_rotary_pos_emb, lines 31 to 57; Spark2_5RMSNorm, 96 to 110; Spark2_5MLP, 116 to 132;
# Spark2_5Attention, 135 to 211; Spark2_5DecoderLayer, 214 to 264; Spark2_5Model.forward, 307 to 405), with the
# numbers of its config.json there; docs/notes/t339-spark-x-2026-10-15.md has the rest.
#
# One token (RMSNorm multiplies by its weight as stored, eps 1e-6; no bias anywhere, no norm of the heads):
#   x = the token's row of the embedding as it is
#   for every layer:
#     xb = norm(x)
#     q, k, v = wq xb, wk xb, wv xb        heads of 256 (q_k_v_proj in the original: the converter cuts it)
#     g = head_gate xb                     a value for each head of q (g_proj)
#     a sliding-attention layer attends the last sliding_window positions (512), this one among them, and RoPE turns
#       the whole of each head of its q and k by the base 1e4
#     a full-attention layer attends every position so far, and RoPE turns the first quarter of each head (64 values,
#       partial_rotary_factor) by the base 5e6, the angles those of that width (a GPT-NeoX's)
#     scores = q k / sqrt(head)
#     the output of head h times sigmoid(g[h])
#     x += wo of that
#     xn = norm(x)
#     x += w2(gelu(w1 xn) * w3 xn)         the exact GELU, by erf: gelu_erf() above
#   logits = embedding (the same table) times norm(x)
# The engine has the gate of the heads as a row of the file (head_gate), the exact GELU as a fact of the architecture
# (engine/layout.py's Layout: activation) and the sliding-attention layers as its local layers, as a Gemma 3's
# (local_layers(): the options say which they are, their window and their base); the others turn part of each head as
# a GPT-NeoX's do (rope PARTLY, the options' rotary).


# Microsoft's BitNet b1.58 (config.json's model_type bitnet; arch="bitnet" here, T283): a Llama whose matrices are
# ternary, one scale a matrix, with a norm in front of wo and one in front of w2, and the square of the ReLU in the
# FFN's gate. By transformers' models/bitnet/modular_bitnet.py (BitNetMLP, BitNetAttention: the formulas, no line of
# it) and integrations/bitnet.py (AutoBitLinear) of transformers 5.16.1:
#   for every layer:
#     xb = norm(x)
#     q, k, v = wq xb, wk xb, wv xb        a Llama's: GQA, RoPE over the whole head
#     x += wo attn_sub_norm(the attention's output)          an RMSNorm of the attention's width
#     xn = norm(x)
#     x += w2 ffn_sub_norm(relu2(w1 xn) * w3 xn)            an RMSNorm of hidden_dim; relu2 = relu(x)^2
#   logits = embedding (the same table) times norm(x)
# The model rounds the input of every ternary matrix to 8 bits, by the largest value of the token's row (ActQuant):
# the engine does not. Its NumPy forward pass multiplies floats, the page's kernels round by groups of 32, as for every
# int8 or ternary model (docs/notes/t283-bitnet-2026-11-12.md has how far that is from transformers' numbers). The
# engine has the two norms as rows of the file (rms_att_sub_weight, rms_ffn_sub_weight) and the ReLU's square as a
# fact of the architecture (engine/layout.py's Layout: activation).


# Ternary Bonsai 2 27B (prism-ml/Ternary-Bonsai-2-27B-gguf) stores its matrices in a rotated basis. With R = H S,
# where S flips the signs of the input's values (a vector of +1 and -1 for every width of an input) and H is the
# normalized Walsh-Hadamard transform of every block values in turn (Sylvester's order: entry (i, j) is
# (-1) ** popcount(i & j) / sqrt(block), so H is symmetric and its own inverse), the file holds W R^-1 = W S H in
# place of W, and the forward pass multiplies it by R x: W x as before, with a matrix that is ternary. The rows of the
# embedding are stored as R e, and the row looked up is turned back: e = S (H z). Every matrix the forward pass
# multiplies an activation by is stored so (q and its gate, k, v, o, a linear-attention layer's q-k-v, z and output,
# the three of the FFN, the classifier); the two small matrices of a linear-attention layer's gates, the norms and
# the convolution's taps are in the model's own basis. The matrices that read the same input share one R x.
# The rotation cannot be taken out of the file instead: (W S H) R is W again, which is not ternary (107 GB as float32).
# From Prism ML's fork of llama.cpp, the formulas and no line of it (MIT; 88c4bc60b9c9578f134385be9535e853f2db9b9f):
# https://github.com/PrismML-Eng/llama.cpp/blob/88c4bc60b9c9578f134385be9535e853f2db9b9f/src/llama-graph.cpp
# (build_lora_mm, lines 1546 to 1576: the signs, then the rotation, before the matrix, once for each input;
# build_embd_rows, 2398 to 2410: h = s * (H z)), src/llama-model.cpp (1196 to 1355: the metadata prism.hadamard.*, a
# sign vector for every width, a block that divides every width; 2054 to 2065: H's entries) and
# ggml/src/ggml-cpu/ops.cpp (12066 to 12140: times 1 / sqrt(block), then the butterflies of 1, 2, 4, ... apart).
# A layer whose value heads outnumber its key heads needs no more: the fork turns that layer's output into Hugging
# Face's order of heads before the signs (gdn_v_grouped), which is the order this engine computes in.
def hadamard(x: Any, block: int) -> NDArray[Any]:
    """The normalized Walsh-Hadamard transform of every block values of x in turn (its last axis, a multiple of block
    long; block a power of two): x / sqrt(block), then sums and differences of values 1, 2, 4, ... apart, the order
    the kernel and the fork compute in. Its own inverse."""
    if block < 1 or block & (block - 1):
        raise ValueError(f"hadamard block must be a positive power of two, got {block}")
    y = (np.asarray(x, dtype=np.float32) * np.float32(1.0 / math.sqrt(block))).reshape(-1, block)
    half = 1
    while half < block:
        pairs = y.reshape(-1, block // (2 * half), 2, half)
        y = np.stack([pairs[:, :, 0] + pairs[:, :, 1], pairs[:, :, 0] - pairs[:, :, 1]], axis=2)
        half *= 2
    return y.reshape(np.shape(x))


def rotate(x: NDArray[Any], signs: NDArray[Any], block: int) -> NDArray[Any]:
    """R x of the rotated basis: the signs, then the transform. What a matrix of the file is multiplied by, and how a
    row of a matrix (or of the embedding) is stored: W R^-1 has the rows rotate(w)."""
    return hadamard(x * signs, block)


def unrotate(z: NDArray[Any], signs: NDArray[Any], block: int) -> NDArray[Any]:
    """R^-1 z: the transform, then the signs. A row of the embedding as the model reads it."""
    return hadamard(z, block) * signs


def sign_bits(signs: Any) -> str:
    """A vector of +1 and -1 as the text the options carry: its bits (1 for -1, the first value the highest bit of the
    first byte) in hexadecimal."""
    return np.packbits(np.asarray(signs) < 0).tobytes().hex()


def rotated_form(rotated: Any, widths: Iterable[int] = ()) -> dict[str, Any] | None:
    """The rotated basis of a model, FORM's "rotated", as {"block": the block of the transform, "signs": {width: a
    float32 vector of +1 and -1}}, from a dict of Python or of JavaScript whose signs are sign_bits() texts by the
    width (a text itself, as JSON's keys are). None for a model in its own basis. widths: the widths the model's
    matrices read, each of which has to be whole blocks and have its signs."""
    if rotated is None:
        return None
    rotated = plain(rotated)
    block = int(rotated["block"])
    if block < 1 or block & (block - 1):
        raise ValueError(f"The block of a rotated basis is a power of two, not {block}.")
    signs: dict[int, NDArray[Any]] = {}
    for width, bits in dict(rotated["signs"]).items():
        width = int(width)
        raw = np.frombuffer(bytes.fromhex(str(bits)), dtype=np.uint8)
        if width < 1 or width % block or raw.size != (width + 7) // 8:
            raise ValueError(f"The signs of width {width} are not those of whole blocks of {block}.")
        signs[width] = (1.0 - 2.0 * np.unpackbits(raw)[:width]).astype(np.float32)
    missing = [width for width in widths if width not in signs]
    if missing:
        raise ValueError(f"The rotated basis has no signs for an input {missing[0]} wide.")
    return {"block": block, "signs": signs}


def rotated_widths(dim: int, q_dim: int, hidden_dim: int, linear: Mapping[str, Any] | None = None) -> list[int]:
    """The widths of what a model's matrices read: the residual stream, an attention's output (and a linear-attention
    layer's), the FFN's inside."""
    return sorted({dim, q_dim, hidden_dim} | ({linear_widths(linear)[2]} if linear else set()))


def rope(x: NDArray[Any], cos: NDArray[Any], sin: NDArray[Any]) -> NDArray[Any]:
    # Rotate each pair (x[2i], x[2i+1]) of every head by the angle for this position
    pairs = x.reshape(-1, cos.size, 2)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    out = np.empty_like(pairs)
    out[..., 0] = x0 * cos - x1 * sin
    out[..., 1] = x0 * sin + x1 * cos
    return out.reshape(-1, 2 * cos.size)


def rope_frequencies(width: int, theta: float, scaling: Any = None) -> NDArray[np.float64]:
    """The angle per position of each pair of a head's first width values (float64), for the RoPE tables.

    scaling: config.json's rope_scaling, of three kinds (T258: and longrope's table, below). "linear" (T126: deepseek-coder): every pair turns factor times
    slower, as if the positions were divided by factor. "llama3": the pairs that turn slowly (a wavelength past
    original_max_position_embeddings / low_freq_factor) turn factor times slower, the fast ones (shorter than
    original / high_freq_factor) as before, and the ones between are a blend of the two (transformers'
    _compute_llama3_parameters). "yarn" (T235: Ternary-Bonsai): the pairs that turn 32 times or more within
    original_max_position_embeddings positions turn as before, the ones that turn once or less factor times slower,
    and the pairs between (counted by their number, each bound rounded outward) go from the one to the other in even
    steps: transformers' _compute_yarn_parameters and llama.cpp's rope_yarn(), which are the same table at every
    position, whatever the context. yarn also scales the turned values: rope_magnitude(). T532 (the form of
    ssig33/pyodide-llm's bddde105, as transformers 5.16.1 reads it): beta_fast and beta_slow, where config.json says
    them, are the numbers of turns in place of 32 and 1, and truncate false leaves the two bounds unrounded.
    """
    frequencies = 1.0 / theta ** (np.arange(0, width, 2, dtype=np.float64) / width)
    if not scaling:
        return frequencies
    kind = scaling.get("rope_type", scaling.get("type"))
    if kind == "linear":
        return frequencies / float(scaling["factor"])
    if kind == "longrope":
        # T258 (Phi-4 mini's): every pair turns its own short_factor times slower, the table of a context within the
        # original one (transformers' _compute_longrope_parameters; the converter cuts the context to it, so that its
        # long_factor, of the longer ones, is never the table). Its attention factor scales cos and sin: rope_magnitude()
        factors = np.asarray(scaling["short_factor"], dtype=np.float64)
        if factors.shape != frequencies.shape:
            raise ValueError(f"A longrope RoPE scaling of {factors.size} short factors turns no {width} values of a head.")
        return frequencies / factors
    if kind == "yarn":
        original = float(scaling["original_max_position_embeddings"])
        # the pair whose angle makes this many turns in the original context (a real number: the pairs slow down evenly)
        def pair(turns: float) -> float:
            return width * math.log(original / (turns * 2 * math.pi)) / (2 * math.log(theta))
        low, high = pair(scaling.get("beta_fast") or 32), pair(scaling.get("beta_slow") or 1)
        if scaling.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, width - 1)
        # the same two bounds would divide by zero: transformers moves the far one by 0.001
        slowed = np.clip((np.arange(width // 2) - low) / ((high - low) or 0.001), 0, 1)
        return frequencies * (1 - slowed) + frequencies / float(scaling["factor"]) * slowed
    if kind != "llama3":
        raise ValueError(f"RoPE scaling of the {kind} kind is not supported.")
    factor, low, high = float(scaling["factor"]), float(scaling["low_freq_factor"]), float(scaling["high_freq_factor"])
    original = float(scaling["original_max_position_embeddings"])
    wavelength = 2 * math.pi / frequencies
    smooth = (original / wavelength - low) / (high - low)
    blended = (1 - smooth) * frequencies / factor + smooth * frequencies
    return np.where(wavelength < original / high, frequencies,
                    np.where(wavelength > original / low, frequencies / factor, blended))


def rope_magnitude(scaling: Any = None) -> float:
    """What the cos and sin of the RoPE tables are multiplied by: 1, but 0.1 ln(factor) + 1 under yarn (T235), which so
    makes q and k that much longer and the attention's scores sharper by its square (yarn's temperature: transformers'
    attention_factor, which scales cos and sin, and llama.cpp's mscale in rope_yarn(), where it comes to the same).
    Left out, a yarn model's attention is 1.30 times too flat at factor 4 and nothing says so. T532 (as transformers
    5.16.1's _compute_yarn_parameters, the form of ssig33/pyodide-llm's bddde105): config.json's attention_factor is
    the magnitude itself, and mscale with mscale_all_dim (both, and neither 0) make it the ratio
    (0.1 mscale ln(factor) + 1) / (0.1 mscale_all_dim ln(factor) + 1)."""
    if not scaling:
        return 1.0
    kind = scaling.get("rope_type", scaling.get("type"))
    if kind == "longrope":
        # T258: longrope's attention factor, which the converter works out of the context and the original one where
        # config.json says none (sqrt(1 + ln(factor) / ln(original)): Phi-4 mini's 1.190)
        return float(scaling["attention_factor"])
    if kind != "yarn":
        return 1.0
    if scaling.get("attention_factor") is not None:
        return float(scaling["attention_factor"])
    factor = float(scaling["factor"])
    def grown(mscale: float) -> float:
        return 0.1 * mscale * math.log(factor) + 1.0 if factor > 1 else 1.0
    if scaling.get("mscale") and scaling.get("mscale_all_dim"):
        return grown(float(scaling["mscale"])) / grown(float(scaling["mscale_all_dim"]))
    return grown(1.0)


# T960.2: Meta's Llama 4 (llama4_text) iRoPE (NoPE global layers with long-context query temperature scaling)
# and Chunked Local Attention on RoPE layers.
def nope_temperature_scale(pos: int, floor_scale: float = 8192.0, attn_scale: float = 0.1) -> float:
    """Long-context query temperature scaling applied on Llama 4 NoPE global attention layers:
    log(floor((pos + 1) / floor_scale) + 1) * attn_scale + 1.0."""
    return math.log(math.floor((float(pos) + 1.0) / float(floor_scale)) + 1.0) * float(attn_scale) + 1.0


def apply_irope(x: Any, cos: Any, sin: Any, is_nope: bool = False) -> NDArray[Any]:
    """Apply RoPE on RoPE layers or bypass rotary embedding on NoPE layers (Llama 4 iRoPE)."""
    if is_nope:
        return np.asarray(x, dtype=np.float32)
    return rope(np.asarray(x, dtype=np.float32), cos, sin)


def chunked_attention_bounds(pos: int, chunk_size: int) -> tuple[int, int]:
    """Causal non-overlapping chunk bounds `[start, end)` for Llama 4 Chunked Local Attention."""
    c = int(chunk_size)
    if c <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    p = int(pos)
    if p < 0:
        raise ValueError(f"pos must be non-negative, got {pos}")
    start = (p // c) * c
    return start, p + 1


def chunked_attention_mask(seq_len: int, chunk_size: int) -> NDArray[Any]:
    """Boolean causal Chunked Local Attention mask `(seq_len, seq_len)` where `mask[q, k]` is True iff
    `k <= q` and `q // chunk_size == k // chunk_size`."""
    c = int(chunk_size)
    if c <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    idx = np.arange(int(seq_len))
    q_idx = idx[:, None]
    k_idx = idx[None, :]
    return (k_idx <= q_idx) & ((q_idx // c) == (k_idx // c))


def llama4_attention_step(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    pos: int,
    *,
    is_nope: bool = False,
    chunk_size: int = 8192,
    use_temperature_tuning: bool = True,
    floor_scale: float = 8192.0,
    attn_scale: float = 0.1,
) -> NDArray[Any]:
    """Single-token Llama 4 GQA attention step.

    - NoPE layers (`is_nope=True`): attend globally over `[0, pos]` with optional query temperature scaling.
    - RoPE layers (`is_nope=False`): attend strictly within the local chunk `[chunk_start, pos]`.
    """
    q_arr = np.asarray(q, dtype=np.float32)
    n_heads, head_dim = q_arr.shape
    n_kv_heads = k_cache.shape[1]
    group = n_heads // n_kv_heads

    if is_nope and use_temperature_tuning:
        temp = np.float32(nope_temperature_scale(pos, floor_scale=floor_scale, attn_scale=attn_scale))
        q_arr = q_arr * temp

    start, end = (0, int(pos) + 1) if is_nope else chunked_attention_bounds(pos, chunk_size)
    scale = np.float32(1.0 / math.sqrt(head_dim))
    out = np.empty((n_heads, head_dim), dtype=np.float32)

    for h in range(n_heads):
        kv_h = h // group
        keys = k_cache[start:end, kv_h, :]
        vals = v_cache[start:end, kv_h, :]
        scores = (keys @ q_arr[h]) * scale
        scores = scores - np.max(scores)
        probs: NDArray[np.float32] = np.asarray(np.exp(scores), dtype=np.float32)
        probs = np.asarray(probs / np.float32(np.sum(probs)), dtype=np.float32)
        out[h] = probs @ vals
    return out
