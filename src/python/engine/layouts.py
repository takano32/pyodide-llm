"""Architecture layout registry and layer fact helpers (re-exports Row, Dims, and row builders)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

from engine.dtypes import BLOCKS, BYTES, CODEBOOKS
from engine.layout_core import (
    ATTENDING,
    CODES,
    DENSE_FFN,
    DOUBLE,
    EVERY,
    GATED_DELTA,
    MOE_FFN,
    NARROW,
    NARROW_KEPT,
    PLE_LAYERS,
    SHORT_CONVOLUTION,
    SINGLE,
    STATEFUL,
    VECTOR,
    WIDE,
    WIDE_KEPT,
    Stateful,
    double_form,
    form_of,
    gated_residual_form,
    kinds_form,
    kinds_of,
    mla_form,
    moe_form,
    ngram_ple_form,
    shared_form,
    slots_of,
    sparse_attn_form,
    wide_form,
)
from engine.layout_defs import (
    ACTIVATIONS,
    GELU,
    GELU_ERF,
    PARTLY,
    PROPORTIONAL,
    QUICK_GELU,
    RELU,
    RELU2,
    SILU,
    WHOLE,
    XIELU,
    Row,
    after,
    attention,
    bitnet,
    classifier,
    cohere,
    embedding,
    exaone4,
    full_qk_norms,
    gated_ffn,
    gemma2,
    gemma3,
    gemma4,
    glm4,
    gpt2,
    gpt_oss,
    head_norms,
    lfm2,
    lfm3,
    llama,
    muse_glimmer,
    olmo,
    olmo2,
    olmoe,
    qwen35,
    rope_tables,
    spark,
    stablelm,
)
from engine.proxy import plain

__all__ = [
    "ACTIVATIONS",
    "Dims",
    "GELU",
    "GELU_ERF",
    "LAYOUTS",
    "LOCAL",
    "Layout",
    "PARTLY",
    "PROPORTIONAL",
    "QUICK_GELU",
    "RELU",
    "RELU2",
    "Row",
    "SILU",
    "WHOLE",
    "XIELU",
    "layout_of",
    "local_layers",
    "stateful_form",
    "stateful_kinds",
    "tensor_rows",
    "after",
    "attention",
    "bitnet",
    "classifier",
    "cohere",
    "embedding",
    "exaone4",
    "full_qk_norms",
    "gated_ffn",
    "gemma2",
    "gemma3",
    "gemma4",
    "glm4",
    "gpt2",
    "gpt_oss",
    "head_norms",
    "lfm2",
    "lfm3",
    "llama",
    "muse_glimmer",
    "olmo",
    "olmo2",
    "olmoe",
    "qwen35",
    "rope_tables",
    "spark",
    "stablelm",
    "unturned_layers",
]


class Layout(NamedTuple):
    """An architecture: the layout of its file, and what of its forward pass is not the same in all of them, as
    facts. Whatever in the engine differs by the architecture reads one of these, and nothing compares the name: a
    new architecture is a record of LAYOUTS, the function of its rows where no other's are its own, and, where its
    layers are of a new kind, that kind (a Stateful, and its steps in the forward passes). One that is another but
    for a fact is that one's record with the fact replaced (LAYOUTS["llama"]._replace(...)).
    What the rows already say is no fact here: a bias is added where the file has one (bq, bo), the heads of q and k
    are normalized where it has those norms, a position's row is added where it has the table, and what the attention
    and the FFN give is normalized where it has the norms for that (rms_att_post_weight, rms_ffn_post_weight), and what
    wo and w2 read where it has those (T283: rms_att_sub_weight, rms_ffn_sub_weight)."""
    # (the Dims) -> the tensors of the file as rows, in file order
    rows: Callable[[Dims], Sequence[Row]]
    # the kind of its layers that keep a state in place of keys and values, where it has such layers
    stateful: Stateful | None = None
    # how much of each head of q and k RoPE turns: WHOLE, PARTLY or PROPORTIONAL (the options say how many values:
    # "rotary"; T331: a local layer turns its whole head all the same), or None
    rope: str | None = WHOLE
    # yarn's magnitude is in the RoPE tables the engine makes for a file that has none (rope_magnitude(); T258: and
    # longrope's attention factor, of the same place)
    yarn_magnitude: bool = False
    # its norms are LayerNorms, of a weight and a bias (RMSNorms, of a weight, otherwise)
    layer_norm: bool = False
    # its FFN is gated: three matrices, w2(act(w1 x) * w3 x) (otherwise GPT-2's: two and their biases, w2 act(w1 x + b1) + b2)
    gated_ffn: bool = True
    # its matrices may be in a rotated basis (T237)
    rotatable: bool = False
    # some of its layers may be ones RoPE leaves alone (T255)
    unturned: bool = False
    # the activation of its FFN, SILU, GELU, GELU_ERF or RELU2: of the gate of a gated one (a Llama's is a SiLU, T261: a
    # Gemma's a GELU, T342: a Spark-X2.5's the exact GELU, T283: a BitNet's the ReLU's square), of the one matrix's
    # output of GPT-2's. Another fact than
    # gated_ffn: a Gemma's FFN is gated as a Llama's is
    activation: str = SILU
    # some of its layers may be local ones (T261): they attend a window of the last positions, and RoPE turns their q
    # and k by a base of their own (local_layers())
    local: bool = False
    # T331: what its attention reads of v is normalized head by head (an RMSNorm without a weight)
    value_norm: bool = False
    # T331: some of its layers may have heads of another size, or an FFN twice as wide (the form's "wide", "double")
    wide: bool = False


# by the architecture's name (FORM's "arch")
LAYOUTS = {
    "llama": Layout(llama, yarn_magnitude=True, rotatable=True, unturned=True),
    "gpt2": Layout(gpt2, rope=None, layer_norm=True, gated_ffn=False, activation=GELU),
    "neox": Layout(gpt2, rope=PARTLY, layer_norm=True, gated_ffn=False, activation=GELU),
    "qwen35": Layout(qwen35, stateful=GATED_DELTA, rope=PARTLY, rotatable=True),
    "lfm2": Layout(lfm2, stateful=SHORT_CONVOLUTION),
    "gemma3": Layout(gemma3, activation=GELU, local=True),
    "gemma4": Layout(gemma4, rope=PROPORTIONAL, activation=GELU, local=True, value_norm=True, wide=True),
    # T342: local layers that turn their whole heads, and the others a quarter of theirs (a Gemma 3's local layers and a
    # GPT-NeoX's RoPE), a gate of each head's output and the exact GELU
    "spark": Layout(spark, rope=PARTLY, activation=GELU_ERF, local=True),
}
# T649.2: PLaMo 3, a Gemma 3's layers (a norm behind the attention and the FFN as well as in front, the norms of the
# heads, local layers) with a Llama's SiLU in the gate, and yarn's magnitude in the tables of the layers that attend
# all the positions
LAYOUTS["plamo3"] = LAYOUTS["gemma3"]._replace(activation=SILU, yarn_magnitude=True)
# T612: Gemma 2, a Gemma 3's layers without the norms of the heads of q and k (its caps of the scores and of the logits,
# and its one local layer of every two, are the options': no fact of the layout)
LAYOUTS["gemma2"] = LAYOUTS["gemma3"]._replace(rows=gemma2)
# T283: BitNet b1.58, a Llama's layers with a norm in front of wo and one in front of w2 (rows of its file) and the
# square of a ReLU in the gate of its FFN
LAYOUTS["bitnet"] = LAYOUTS["llama"]._replace(rows=bitnet, activation=RELU2)
# T258: Phi-3 and Phi-4 mini (Microsoft's, model_type "phi3"), a Llama's layers whose RoPE may turn the first values of
# each head only (Phi-4 mini's partial_rotary_factor 0.75; a Phi-3 mini's turns all of them). Its tables carry the
# magnitude of the RoPE scaling (longrope's attention factor) as a Llama's do yarn's
LAYOUTS["phi3"] = LAYOUTS["llama"]._replace(rope=PARTLY)
# T616: StableLM (LayerNorm, partial RoPE, SwiGLU, optional q/k/v biases and parallel residual)
LAYOUTS["stablelm"] = Layout(stablelm, rope=PARTLY, layer_norm=True, gated_ffn=True, activation=SILU)
# T619: LFM3 (short convolutions + sliding/full attention + per-head sigmoid output gate + sandwich norms + proportional RoPE)
LAYOUTS["lfm3"] = Layout(lfm3, stateful=SHORT_CONVOLUTION, rope=PROPORTIONAL, local=True)
# T3007.4: OpenAI gpt-oss (Llama + output projection bias bo, alternating sliding-window local layers, YaRN RoPE,
# learned per-head attn_sinks, and Sparse MoE with router/expert biases + clipped SwiGLU).
LAYOUTS["gpt_oss"] = LAYOUTS["llama"]._replace(rows=gpt_oss, local=True)
# T3063: Cohere / Command-R / Command-A (parallel Attention+MLP sharing bias-free LayerNorm, optional QK LayerNorm,
# logit_scale, and Cohere2 sliding-window local + global NoPE layers).
LAYOUTS["cohere"] = Layout(cohere, yarn_magnitude=True, layer_norm=True, gated_ffn=True, activation=SILU, unturned=True, local=True)
# T3062: GLM-4 / GLM-4.5 / GLM-4 MoE (partial RoPE, optional Q/K/V biases & QK-norm, optional Post-Attention /
# Post-MLP RMSNorms, and Sparse MoE with shared expert + sigmoid router).
LAYOUTS["glm4"] = LAYOUTS["llama"]._replace(rows=glm4, rope=PARTLY)
# T3065: EXAONE 4.0 (LG AI Research, model_type "exaone4"): pure Post-Norm RMSNorm, QK-Norm, SwiGLU,
# and optional hybrid sliding-window local layers + global NoPE (unturned) layers.
LAYOUTS["exaone4"] = Layout(exaone4, activation=SILU, local=True, unturned=True, yarn_magnitude=True)
# T3064: AI2 OLMo 1 (non-parametric LayerNorm, SwiGLU, RoPE, optional clip_qkv),
# OLMo 2 / OLMo 3 (Post-Norm RMSNorm + full-width QK-Norm, SwiGLU, RoPE),
# and OLMoE (Pre-Norm RMSNorm + full-width QK-Norm + 64-expert Top-8 MoE, SwiGLU, RoPE).
LAYOUTS["olmo"] = Layout(olmo, layer_norm=True, gated_ffn=True, activation=SILU, yarn_magnitude=True)
LAYOUTS["olmo2"] = Layout(olmo2, activation=SILU, yarn_magnitude=True, local=True)
LAYOUTS["olmoe"] = Layout(olmoe, activation=SILU, yarn_magnitude=True)
# T3079: LAYOUTS extension 1 (cohere2, glm4_moe, exaone, deepseek_v2, deepseek_v3, llama4_text, rwkv7, internlm2, internlm3)
# Cohere2 (Command-R7B / Command-A): Cohere parallel Attention+MLP with bias-free LayerNorm, sliding-window local + global NoPE layers.
LAYOUTS["cohere2"] = LAYOUTS["cohere"]
# GLM-4 MoE (GLM-4.5 / GLM-4.5-Air): partial RoPE, optional QKV bias & QK-norm, optional Post-Norm RMSNorms, Sparse MoE + shared expert.
LAYOUTS["glm4_moe"] = LAYOUTS["glm4"]
# EXAONE 3.0 / 3.5: Pre-Norm RMSNorm, GQA, SwiGLU FFN, full RoPE with YaRN/Llama 3 scaling.
LAYOUTS["exaone"] = LAYOUTS["llama"]
# DeepSeek-V2 / V2-Lite & DeepSeek-V3 / R1 / V3.2: MLA with decoupled partial RoPE, YaRN scaling, RMSNorm, SwiGLU / Sparse MoE + shared experts.
LAYOUTS["deepseek_v2"] = LAYOUTS["llama"]._replace(rope=PARTLY)
LAYOUTS["deepseek_v3"] = LAYOUTS["llama"]._replace(rope=PARTLY)
# Llama 4 (Scout / Maverick, llama4_text): iRoPE (interleaved NoPE global + chunked local attention), optional QK-norm, SwiGLU + Shared/Routed MoE.
LAYOUTS["llama4_text"] = LAYOUTS["llama"]._replace(local=True)
# RWKV-7 (Goose): constant-memory O(1) RNN without RoPE, Pre-LayerNorm, non-gated squared-ReLU (ReLU^2) Channel-Mixing FFN.
LAYOUTS["rwkv7"] = Layout(gpt2, rope=None, layer_norm=True, gated_ffn=False, activation=RELU2)
# InternLM2 / InternLM2.5 & InternLM3: Pre-Norm RMSNorm, GQA (optional QKV bias for InternLM2), SwiGLU FFN, full RoPE with YaRN scaling.
LAYOUTS["internlm2"] = LAYOUTS["llama"]
LAYOUTS["internlm3"] = LAYOUTS["llama"]
# T3080: LAYOUTS extension 2 — Hybrid SSM (falcon_h1, nemotron_h, jamba, bamba, granite_moe_hybrid)
# and Frontier (moonlight, kimi_vl, ernie4_5, ernie4_5_moe, seed_oss, hunyuan, minimax)
# Hybrid SSM / Mamba2 (dedicated Mamba2 SSD kernel in engine/mamba2.py; Pre-Norm RMSNorm, RoPE/NoPE on attention layers):
# Falcon-H1: parallel Attention + Mamba2 SSM, Pre-Norm RMSNorm, SwiGLU FFN, full RoPE with YaRN scaling.
LAYOUTS["falcon_h1"] = LAYOUTS["llama"]
# Nemotron-H: hybrid Mamba2 SSM + GQA Attention + MLP/MoE, Pre-Norm RMSNorm, squared-ReLU (ReLU^2) activation, RoPE/NoPE.
LAYOUTS["nemotron_h"] = LAYOUTS["llama"]._replace(activation=RELU2)
# Jamba: hybrid Mamba2 SSM + GQA Attention + Sparse MoE (SwiGLU), Pre-Norm RMSNorm, full RoPE with YaRN scaling.
LAYOUTS["jamba"] = LAYOUTS["llama"]
# Bamba: hybrid Mamba2 SSM + GQA Attention + SwiGLU FFN, Pre-Norm RMSNorm, partial RoPE (partial_rotary_factor=0.5).
LAYOUTS["bamba"] = LAYOUTS["llama"]._replace(rope=PARTLY)
# Granite 4.0 Hybrid: hybrid Mamba2 SSM + GQA Attention + Sparse MoE (SwiGLU + shared expert), Pre-Norm RMSNorm, RoPE/NoPE.
LAYOUTS["granite_moe_hybrid"] = LAYOUTS["llama"]
# Frontier models:
# Moonlight / Kimi-VL text backbone: DeepSeek-V3-style MLA (decoupled partial RoPE) + Sparse MoE + shared experts, SwiGLU, YaRN.
LAYOUTS["moonlight"] = LAYOUTS["llama"]._replace(rope=PARTLY)
LAYOUTS["kimi_vl"] = LAYOUTS["moonlight"]
# ERNIE 4.5 / ERNIE 4.5 MoE: Pre-Norm RMSNorm, GQA (optional QKV bias), SwiGLU / Sparse MoE + router bias + shared experts, full RoPE.
LAYOUTS["ernie4_5"] = LAYOUTS["llama"]
LAYOUTS["ernie4_5_moe"] = LAYOUTS["ernie4_5"]
# Seed-OSS: Pre-Norm RMSNorm, GQA (optional QKV bias), SwiGLU FFN, full RoPE with YaRN scaling.
LAYOUTS["seed_oss"] = LAYOUTS["llama"]
# Hunyuan (Large / A13B): Pre-Norm RMSNorm, GQA + Cross-Layer Attention (CLA) + optional QK-Norm, SwiGLU / Sparse MoE, full RoPE.
LAYOUTS["hunyuan"] = LAYOUTS["llama"]
# MiniMax-01 / MiniMax-M1: hybrid Lightning Attention + full softmax attention + Sparse MoE (SwiGLU), partial RoPE (rotary_dim), YaRN.
LAYOUTS["minimax"] = LAYOUTS["llama"]._replace(rope=PARTLY)
# T3081: LAYOUTS extension 3 (classic/code: gemma, falcon, starcoder2, baichuan, mpt, bloom, opt, arcee, apertus, dbrx, arctic)
# Gemma v1: Pre-Norm RMSNorm, GeGLU (tanh GELU), full RoPE, YaRN scaling.
LAYOUTS["gemma"] = LAYOUTS["llama"]._replace(activation=GELU)
# Falcon: LayerNorm, non-gated 2-matrix GELU FFN, full RoPE.
LAYOUTS["falcon"] = Layout(gpt2, rope=WHOLE, layer_norm=True, gated_ffn=False, activation=GELU)
# StarCoder2: LayerNorm, non-gated 2-matrix GELU FFN, full RoPE, sliding-window local attention.
LAYOUTS["starcoder2"] = Layout(gpt2, rope=WHOLE, layer_norm=True, gated_ffn=False, activation=GELU, local=True)
# Baichuan / Baichuan2: Pre-Norm RMSNorm, SwiGLU FFN, RoPE (7B) or unturned/ALiBi layers (13B).
LAYOUTS["baichuan"] = LAYOUTS["llama"]
# MPT: ALiBi (no RoPE), LayerNorm, non-gated 2-matrix GELU FFN.
LAYOUTS["mpt"] = LAYOUTS["gpt2"]
# BLOOM: ALiBi (no RoPE), LayerNorm, non-gated 2-matrix GELU FFN.
LAYOUTS["bloom"] = LAYOUTS["gpt2"]
# OPT: learned positional embeddings (no RoPE), LayerNorm, non-gated 2-matrix ReLU FFN.
LAYOUTS["opt"] = LAYOUTS["gpt2"]._replace(activation=RELU)
# Arcee AFM: Pre-Norm RMSNorm, full RoPE, squared-ReLU (ReLU^2) FFN.
LAYOUTS["arcee"] = LAYOUTS["llama"]._replace(activation=RELU2)
# Apertus (Swiss AI): Pre-Norm RMSNorm, QK-Norm, full RoPE, xIELU activation.
LAYOUTS["apertus"] = LAYOUTS["llama"]._replace(activation=XIELU)
# DBRX: LayerNorm, full RoPE with YaRN scaling, Sparse MoE SwiGLU FFN.
LAYOUTS["dbrx"] = Layout(stablelm, rope=WHOLE, yarn_magnitude=True, layer_norm=True, gated_ffn=True, activation=SILU)
# Snowflake Arctic: Pre-Norm RMSNorm, full RoPE, Sparse MoE SwiGLU + dense residual MLP.
LAYOUTS["arctic"] = LAYOUTS["llama"]
# T3137.1.2: LAYOUTS extension 4 — Pure SSM / recurrent (mamba, mamba2, falcon_mamba, zamba, zamba2, recurrent_gemma, rwkv6)
# Mamba-1 / Mamba-2 / Falcon-Mamba: pure SSM without RoPE, Pre-Norm RMSNorm, SiLU.
LAYOUTS["mamba"] = LAYOUTS["llama"]._replace(rope=None, yarn_magnitude=False, rotatable=False, unturned=False)
LAYOUTS["mamba2"] = LAYOUTS["mamba"]
LAYOUTS["falcon_mamba"] = LAYOUTS["mamba"]
# Zamba / Zamba2: hybrid Mamba/Mamba2 SSM + shared GQA Attention (GELU MLP for Zamba, SwiGLU for Zamba2), full RoPE.
LAYOUTS["zamba"] = LAYOUTS["llama"]._replace(activation=GELU)
LAYOUTS["zamba2"] = LAYOUTS["llama"]
# RecurrentGemma (Griffin): hybrid RG-LRU + sliding-window local attention, partial RoPE (0.5), GeGLU (GELU).
LAYOUTS["recurrent_gemma"] = LAYOUTS["llama"]._replace(rope=PARTLY, activation=GELU, local=True)
# RWKV-6 (Finch): constant-memory O(1) RNN without RoPE, Pre-LayerNorm, non-gated squared-ReLU Channel-Mixing FFN.
LAYOUTS["rwkv6"] = LAYOUTS["rwkv7"]
# T3137.1.2: LAYOUTS extension 5 — Frontier wave 2 (qwen3_next, kimi_k2, glm4_5, bailing_moe, step3, dots1, grok, cohere3)
# Qwen3-Next: hybrid Gated DeltaNet + full gated attention + sparse MoE, partial RoPE (0.25), Pre-RMSNorm, SwiGLU.
LAYOUTS["qwen3_next"] = LAYOUTS["llama"]._replace(rope=PARTLY)
# Kimi K2: DeepSeek-V3-style MLA (decoupled partial RoPE) + 384-expert sparse MoE + shared expert, SwiGLU.
LAYOUTS["kimi_k2"] = LAYOUTS["deepseek_v3"]
# GLM-4.5: GLM-4 MoE with partial RoPE, optional QKV bias & QK-norm, optional Post-Norm RMSNorms, sparse MoE + shared expert.
LAYOUTS["glm4_5"] = LAYOUTS["glm4_moe"]
# Bailing MoE / Step-3 / dots.llm1: Pre-RMSNorm, GQA/MLA + sparse MoE, SwiGLU, full RoPE with YaRN scaling.
LAYOUTS["bailing_moe"] = LAYOUTS["llama"]
LAYOUTS["step3"] = LAYOUTS["llama"]
LAYOUTS["dots1"] = LAYOUTS["llama"]
# Grok-1 / Grok-2: Pre-RMSNorm, GQA + soft-capped attention + sparse MoE, GeGLU (GELU), full RoPE.
LAYOUTS["grok"] = LAYOUTS["llama"]._replace(activation=GELU)
# Cohere3 (Command-A): parallel Attention+MLP sharing bias-free LayerNorm, sliding-window local RoPE + global NoPE.
LAYOUTS["cohere3"] = LAYOUTS["cohere2"]
# T3137.1.2: LAYOUTS extension 6 — Classic complement (phi, phi2, plamo2, xverse, persimmon, codegen, granite_hybrid)
# Phi / Phi-2 / CodeGen: LayerNorm, non-gated 2-matrix GELU FFN, partial RoPE, parallel Attention+MLP.
LAYOUTS["phi"] = Layout(gpt2, rope=PARTLY, layer_norm=True, gated_ffn=False, activation=GELU)
LAYOUTS["phi2"] = LAYOUTS["phi"]
# PLaMo-2 / XVERSE / Granite Hybrid: Pre-RMSNorm, SwiGLU FFN, full RoPE with YaRN scaling.
LAYOUTS["plamo2"] = LAYOUTS["llama"]
LAYOUTS["xverse"] = LAYOUTS["llama"]
# Persimmon: LayerNorm, non-gated 2-matrix squared-ReLU (ReLU^2) FFN, partial RoPE (0.5), QK LayerNorm.
LAYOUTS["persimmon"] = Layout(gpt2, rope=PARTLY, layer_norm=True, gated_ffn=False, activation=RELU2)
LAYOUTS["codegen"] = LAYOUTS["phi"]
LAYOUTS["granite_hybrid"] = LAYOUTS["llama"]
# T3166: Meta Muse Glimmer 1.5 (sandwich centered RMSNorms, weightless QK-norm + qk_scale_factor, per-element
# sigmoid attention output gate wg, dense SwiGLU, hybrid 3:1 sliding-window RoPE / global NoPE, logit softcap).
LAYOUTS["muse_glimmer"] = Layout(muse_glimmer, activation=SILU, local=True, unturned=True)


def layout_of(arch: object) -> Layout:
    """The architecture of this name (FORM's "arch"), and a ValueError for a name that is none's: a mistyped one was
    read as a Llama until T359.6, and ran as another model without a word."""
    layout = LAYOUTS.get(arch) if isinstance(arch, str) else None
    if layout is None:
        raise ValueError(f"There is no architecture called {arch!r}: {', '.join(LAYOUTS)}.")
    return layout


def unturned_layers(arch: object, n_layers: int, layers: Any) -> tuple[int, ...]:
    """The layers RoPE leaves alone (T255) of a model of this architecture with n_layers layers, in order, from what
    its options say of them (a list of Python's or of JavaScript's, or nothing): a ValueError for an architecture
    that has no such layers, or for a layer the model has not."""
    layers = plain(layers)
    layers = tuple(sorted({int(layer) for layer in layers or ()}))
    if layers and (not layout_of(arch).unturned or not 0 <= layers[0] <= layers[-1] < n_layers):
        raise ValueError("The layers RoPE leaves alone are layers of a Llama, and none of another architecture.")
    return layers


# (the keys of a model's local layers, as its options say them)
LOCAL = ("layers", "window", "rope_theta")


def local_layers(arch: object, n_layers: int, local: Any) -> dict[str, Any] | None:
    """The local layers (T261) of a model of this architecture with n_layers layers, from what its options say of them
    (a dict of Python's or of JavaScript's, or nothing): {"layers": which they are, in order, "window": how many of the
    last positions each attends, its own among them, "rope_theta": the base RoPE turns their q and k by}; None for a
    model without any. A Gemma 3's "sliding_attention" layers: five of every six, a window of 512 and a base of 1e4
    where the others' is 1e6. The file is the same whichever layers they are, so the options say it, as they say the
    layers RoPE leaves alone. A ValueError for an architecture that has no such layers, for a layer the model has not,
    and for what is no window or no base."""
    local = plain(local)
    if not local:
        return None
    layers = tuple(sorted({int(layer) for layer in local["layers"]}))
    window, theta = int(local["window"]), float(local["rope_theta"])
    if not layout_of(arch).local or (layers and not 0 <= layers[0] <= layers[-1] < n_layers) or window < 1 \
            or not (math.isfinite(theta) and theta > 0):
        raise ValueError("The local layers are layers of a Gemma 3 with a window and a base of RoPE, and none of "
                         "another architecture.")
    return {"layers": layers, "window": window, "rope_theta": theta} if layers else None


def stateful_kinds() -> dict[str, Stateful]:
    """The kinds of layers that keep a state, of all the architectures, by name."""
    return {layout.stateful.name: layout.stateful for layout in LAYOUTS.values() if layout.stateful is not None}


def stateful_form(arch: object, form: Mapping[str, Any], n_layers: int) -> Any:
    """The numbers of the layers that keep a state of a model of this architecture and form (FORM, as form_of() gives
    it) with n_layers layers, as the kind's parse() reads them; None for an architecture whose layers all attend.
    The one place that holds a form to its architecture: a ValueError where the form does not say the layers the
    architecture has, says layers of a kind it has not, or says what are no numbers of them."""
    kind = layout_of(arch).stateful
    said = [name for name in stateful_kinds() if form[name] is not None]
    if said != ([kind.name] if kind is not None else []):
        raise ValueError(f"The architecture {arch!r} and the layers of its form go together: it has "
                         f"{kind.name if kind is not None else 'none'} that keep a state, and the form says "
                         f"{', '.join(said) or 'none'}.")
    return kind.parse(form[kind.name], n_layers) if kind is not None else None


class Dims:
    """The numbers the rows' shapes are made of: the header's 7 ints, and what the form (FORM) adds to them. form: the
    form whole, for what a layout alone reads of it."""

    def __init__(self, header: Sequence[int], form: Any = None) -> None:
        self.form = form = form_of(form)
        (self.dim, self.hidden_dim, self.n_layers, self.n_heads, self.n_kv_heads, vocab_size,
         self.seq_len) = (int(value) for value in header)
        # (a negative vocabulary in the header: the classifier is a tensor of its own)
        self.vocab_size, self.shared = abs(vocab_size), vocab_size > 0
        self.arch, self.layout = form["arch"], layout_of(form["arch"])
        # the size of a head where it is not dim / n_heads (T124: Qwen3 0.6B has 16 heads of 128 in a dim of 1024);
        # q and the attention's output are n_heads * head_size wide
        self.head_size = int(form["head_dim"]) or self.dim // self.n_heads
        self.q_dim, self.kv_dim = self.n_heads * self.head_size, self.n_kv_heads * self.head_size
        # the layers that keep a state, where the layout has such: their numbers under the kind's name (linear,
        # convolution: None in a model of another kind, or of none), and the kind's name, None where every layer attends
        kind, numbers = self.layout.stateful, stateful_form(self.arch, form, self.n_layers)
        for name in stateful_kinds():
            setattr(self, name, numbers if kind is not None and name == kind.name else None)
        self.stateful_kind = kind and kind.name
        self.slots = slots_of(kind.layers(numbers, self.n_layers) if kind is not None else [False] * self.n_layers)
        self.kinds = kinds_form(form["kinds"])
        # T331: the layers whose heads are of a size of their own, and those whose FFN is twice as wide (None: none)
        self.wide, self.double = wide_form(form["wide"], self.n_layers), double_form(form["double"], self.n_layers)
        if (self.wide or self.double) and not self.layout.wide:
            raise ValueError(f"The architecture {self.arch!r} has no layers of heads or of an FFN of another width.")
        self.wide_head = self.wide["head_dim"] if self.wide else 0
        self.wide_kv_heads = self.wide.get("kv_heads", self.n_kv_heads) if self.wide else self.n_kv_heads
        if self.n_heads % self.wide_kv_heads:
            raise ValueError(f"{self.wide_kv_heads} wide key-value heads do not divide {self.n_heads} heads.")
        # T329: the width of every layer's input of its own table (0: none)
        self.moe = moe_form(form["moe"])
        self.mla = mla_form(form["mla"])
        self.sparse_attn = sparse_attn_form(form["sparse_attn"])
        self.gated_residual = gated_residual_form(form["gated_residual"])
        self.ngram_ple = ngram_ple_form(form["ngram_ple"])
        if self.ngram_ple and self.ngram_ple.get("weights"):
            ple_layers = self.ngram_ple.get("layers", [self.ngram_ple["target_layer"]])
            for layer in ple_layers:
                if layer < 0 or layer >= self.n_layers:
                    raise ValueError(f"A model of {self.n_layers} layers has no PLE layer {layer}.")
        self.per_layer = int(form["per_layer"] or 0)
        if self.per_layer < 0 or (self.per_layer and not self.layout.wide):
            raise ValueError(f"The architecture {self.arch!r} has no embedding of every layer of {self.per_layer}.")
        # T330: the layers that read another's keys and values (None: none), of that one's size of heads and an attending
        # one
        # (sharing: shared is the classifier's, above)
        self.sharing = shared_form(form["kv_shared"], self.n_layers)
        if self.sharing:
            if not self.layout.wide:
                raise ValueError(f"The architecture {self.arch!r} has no layers that read another's keys and values.")
            attending = self.layers(ATTENDING)
            for layer, source in zip(self.sharing["layers"], self.sharing["from"], strict=False):
                if (layer not in attending or source not in attending or self.head_of(layer) != self.head_of(source)
                        or self.kv_heads_of(layer) != self.kv_heads_of(source)):
                    raise ValueError(f"Layer {layer} cannot read the keys and values of layer {source}.")

    def rows(self) -> list[Row]:
        """The tensors of the checkpoint, as rows in file order: its architecture's layout, each with the kind the
        form gives it where it gives one."""
        rows = list(self.layout.rows(self))
        if self.form["attn_sinks"]:
            rows.append(self.stack("attn_sinks", VECTOR, ATTENDING, self.n_heads))
        if self.kinds is None:
            return rows
        unknown = sorted(set(self.kinds) - {row.name for row in rows})
        if unknown:
            raise ValueError(f"This model has no tensor called {unknown[0]!r} to store in a kind of its own.")
        rows = [row._replace(kind=self.kinds.get(row.name)) for row in rows]
        for row in rows:
            if isinstance(row.kind, tuple) and (row.per is None or len(row.kind) != row.shape[0]):
                raise ValueError(f"The tensor {row.name!r} is given {len(row.kind)} kinds, one for a layer, and it is "
                                 f"{'no stack of layers' if row.per is None else f'a stack of {row.shape[0]}'}.")
        # (T363) the codebooks of llama.cpp's blocks, last, where a row is of such a kind
        blocks = any(kind in BLOCKS and kind != "MXFP4" for row in rows for kind in kinds_of(row))
        return [*rows, Row("codebooks", CODES, (CODEBOOKS,), kind=BYTES.name)] if blocks else rows

    def layers(self, per: str) -> list[int]:
        """The layers a stack covers, in the order of the stack."""
        if per in (NARROW, WIDE):
            wide = self.wide["layers"] if self.wide else ()
            return [layer for layer in self.layers(ATTENDING) if (layer in wide) == (per == WIDE)]
        if per in (NARROW_KEPT, WIDE_KEPT):
            shared = self.sharing["layers"] if self.sharing else ()
            return [layer for layer in self.layers(NARROW if per == NARROW_KEPT else WIDE) if layer not in shared]
        if per in (SINGLE, DOUBLE):
            return [layer for layer in range(self.n_layers) if (layer in (self.double or ())) == (per == DOUBLE)]
        if per == PLE_LAYERS:
            if not self.ngram_ple or not self.ngram_ple.get("weights"):
                return []
            layers = self.ngram_ple.get("layers")
            return [int(layer) for layer in layers] if layers is not None else [int(self.ngram_ple["target_layer"])]
        if per in (DENSE_FFN, MOE_FFN):
            dense: set[int] = {int(i) for i in self.moe.get("dense_layers", ())} if self.moe else set()
            return [layer for layer in range(self.n_layers) if (layer in dense) == (per == DENSE_FFN)]
        return [layer for layer, (stateful, _) in enumerate(self.slots)
                if per == EVERY or stateful == (per == STATEFUL)]

    def head_of(self, layer: int) -> int:
        """T331: the size of a layer's heads: the form's "wide" one where the layer is of those."""
        return self.wide_head if self.wide and layer in self.wide["layers"] else self.head_size

    def kv_heads_of(self, layer: int) -> int:
        """T332: the number of key-value heads of a layer: the form's "wide" one where it differs."""
        return self.wide_kv_heads if self.wide and layer in self.wide["layers"] else self.n_kv_heads

    def stack(self, name: str, role: str, per: str, *shape: int) -> Row:
        """A row with one tensor of this shape for each of the layers of per."""
        return Row(name, role, (len(self.layers(per)), *shape), per)



def tensor_rows(header: Sequence[int], form: Any = None) -> list[Row]:
    """The tensors of a checkpoint with this header (7 ints) and form (FORM), as rows in file order."""
    return Dims(header, form).rows()


# ---- how a row is stored, and where
