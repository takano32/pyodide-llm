"""convert/families/ (T359): what differs between one model_type of config.json and another is one record in one
table, which the converter's shared flow looks up. These hold the table to what the flow asks of it; what each family
converts to is its own tests' (test_granite.py, test_smollm3.py, test_qwen35.py, test_lfm2.py, test_gpt2.py,
test_neox.py, test_gguf.py), and the net's kinds "layouts" and "python" compare the answers between two trees."""
import json
import math
from typing import NamedTuple

import llama2_convert
import llm
import numpy as np
import pytest
from conftest import synthetic_weights
from convert import families
from convert.families.llama import GRANITE, LLAMA, MISTRAL, QWEN2, QWEN3, SMOLLM3, gguf_config
from convert.gguf import MARKS
from llama2_convert import (
    FAMILIES,
    Family,
    Safetensors,
    check_config,
    conversion_plan,
    family_of,
    gguf_model,
    normalize,
)
from llm import FORM, TABLE, Dims, tensor_rows
from test_convert import converted, hugging_face, reader, safetensors_file, streamed
from test_gguf import fed, gguf_file, unigram, with_original

# T640.3: what llama.cpp stores of a family otherwise than Hugging Face has it, marked in the tensor's entry of the
# header, written a second time on purpose: a tensor's name after its layer (or its whole name outside the layers) and
# the marks of its entry. A tensor of a family's table that is not in its family's marks has none
TURNED = {f"{name}.{part}": {"turned": heads} for name, heads in (("attn_q", 8), ("attn_k", 2)) for part in ("weight", "bias")}
QWEN35_MARKS = {**{name: {"done": "one"} for name in ("output_norm.weight", "attn_norm.weight", "ffn_norm.weight",
                                                     "post_attention_norm.weight", "attn_q_norm.weight",
                                                     "attn_k_norm.weight")},
                "ssm_a": {"done": "decay", "tiled": (0, 2, 2, 1, 0)},  # (a whole name, as ssm_dt.bias)
                "ssm_conv1d.weight": {"shape": [64, 1, 8], "tiled": (16, 2, 2, 4, 0)},
                "attn_qkv.weight": {"tiled": (16, 2, 2, 4, 0)}, "attn_gate.weight": {"tiled": (0, 2, 2, 4, 0)},
                "ssm_alpha.weight": {"tiled": (0, 2, 2, 1, 0)}, "ssm_beta.weight": {"tiled": (0, 2, 2, 1, 0)},
                "ssm_dt.bias": {"tiled": (0, 2, 2, 1, 0)}, "ssm_out.weight": {"tiled": (0, 2, 2, 4, 1)}}
LFM2_MARKS = {"shortconv.conv.weight": {"shape": [64, 1, 8]}}
GEMMA3_MARKS = {name: {"done": "one"} for name in ("output_norm.weight", "attn_norm.weight", "post_attention_norm.weight",
                                                   "ffn_norm.weight", "post_ffw_norm.weight", "attn_q_norm.weight",
                                                   "attn_k_norm.weight")}
# T612: a Gemma 2's, a Gemma 3's but for the norms of the heads it has not
GEMMA2_MARKS = {name: {"done": "one"} for name in ("output_norm.weight", "attn_norm.weight", "post_attention_norm.weight",
                                                   "ffn_norm.weight", "post_ffw_norm.weight")}
# T649.4: a PLaMo 3's norms with what the model adds (the two behind by their whole names, without a ".weight")
PLAMO3_MARKS = {**{name: {"done": "one"} for name in ("output_norm.weight", "attn_norm.weight", "ffn_norm.weight",
                                                    "attn_q_norm.weight", "attn_k_norm.weight")},
                "post_attention_norm": {"done": "plus"}, "post_ffw_norm": {"done": "plus"}}
GPT2_MARKS = {f"{name}.weight": {"shape": [8, 64], "transposed": True} for name in ("attn_qkv", "attn_output", "ffn_up", "ffn_down")}
NEOX_MARKS = {f"attn_qkv.{part}": {"split": 8} for part in ("weight", "bias")}


class Facts(NamedTuple):
    title: str
    arch: str
    gguf: str | None  # the GGUF architecture
    classifier: str
    true: set  # the facts that are true of it (FLAGS)
    # T640.5, of its GGUF (none where it has no GGUF): what stands before the Hugging Face names its table of
    # llama.cpp's names gives, the rows of its layout that table has no name for, and the marks above
    prefix: str | None = None
    unnamed: set | None = None
    marked: dict | None = None


LLAMAS = {"free_heads", "scaled", "rotatable", "rms_norm"}
# the families that are no other's name and whose GGUF the converter does not read (yet)
NO_GGUF_YET = {"gemma4_unified_text", "deepseek_v3", "internlm3"}  # (T3061/T3066/T3067)
# T258: a Phi-3's, which the list takes from the original's safetensors)
# The table as it stands, written a second time on purpose (as the order of the rows is in test_layout.py): a
# family's fact changed by mistake changes which models convert and how, and few of the facts have a test of their
# own. By model_type, in the order of the table (the order the refusals name the titles in)
FACTS = {
    "llama": Facts("Llama", "llama", "llama", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "mistral": Facts("Mistral", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "granite": Facts("Granite", "llama", "granite", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "smollm3": Facts("SmolLM3", "llama", "smollm3", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "qwen": Facts("Qwen", "llama", "qwen", "lm_head.weight", {"rotatable", "rms_norm"}, "", {"qk_norm"}, {}),
    "qwen2": Facts("Qwen2", "llama", "qwen2", "lm_head.weight", LLAMAS, "", {"qk_norm"}, {}),
    "qwen3": Facts("Qwen3", "llama", "qwen3", "lm_head.weight", LLAMAS, "", {"bias"}, {}),
    "qwen3_moe": Facts("Qwen3 MoE", "llama", "qwen3moe", "lm_head.weight", LLAMAS, "", {"bias"}, {}),
    "ergo": Facts("Ergo", "llama", "ergo", "lm_head.weight", LLAMAS, "", {"bias"}, {}),
    "mixtral": Facts("Mixtral", "llama", "mixtral", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "qwen3_5_text": Facts("Qwen3.5", "qwen35", "qwen35", "lm_head.weight", {"free_heads", "rotatable", "rms_norm", "partly"},
                          "model.", set(), QWEN35_MARKS),
    "qwen3_5": Facts("Qwen3.5", "qwen35", None, "lm_head.weight", {"renamed", "free_heads", "rotatable", "rms_norm", "partly"}),
    "qwen3_5_moe_text": Facts("Qwen3.5 MoE", "qwen35", "qwen35moe", "lm_head.weight", {"free_heads", "rotatable", "rms_norm", "partly"},
                              "model.", set(), QWEN35_MARKS),
    "qwen3_5_moe": Facts("Qwen3.5 MoE", "qwen35", None, "lm_head.weight", {"renamed", "free_heads", "rotatable", "rms_norm", "partly"}),
    "qwen4exp_text": Facts("Qwen4", "qwen35", "qwen4exp", "lm_head.weight", {"free_heads", "rotatable", "rms_norm", "partly"},
                           "model.", set(), {**QWEN35_MARKS, "ple_conv1d.weight": {"shape": [64, 1, 8]}}),
    "qwen4exp": Facts("Qwen4", "qwen35", None, "lm_head.weight", {"renamed", "free_heads", "rotatable", "rms_norm", "partly"}),
    "qwen4_moe_text": Facts("Qwen4", "qwen35", None, "lm_head.weight", {"renamed", "free_heads", "rotatable", "rms_norm", "partly"}),
    "qwen4_moe": Facts("Qwen4", "qwen35", None, "lm_head.weight", {"renamed", "free_heads", "rotatable", "rms_norm", "partly"}),
    "lfm2": Facts("LFM2", "lfm2", "lfm2", "lm_head.weight", {"rms_norm"}, "", set(), LFM2_MARKS),
    "lfm3": Facts("LFM3", "lfm3", "lfm3", "lm_head.weight", {"free_heads", "rms_norm"}, "", set(), {"shortconv.conv.weight": {"shape": [64, 1, 8]}}),
    "gemma2": Facts("Gemma 2", "gemma2", "gemma2", "lm_head.weight", {"free_heads", "rms_norm"}, "model.", set(), GEMMA2_MARKS),
    "gemma3_text": Facts("Gemma 3", "gemma3", "gemma3", "lm_head.weight", {"free_heads", "scaled", "rms_norm"}, "model.", set(),
                         GEMMA3_MARKS),
    "gemma3": Facts("Gemma 3", "gemma3", None, "lm_head.weight", {"renamed", "free_heads", "scaled", "rms_norm"}),
    "gemma4_text": Facts("Gemma 4", "gemma4", "gemma4", "lm_head.weight", {"free_heads", "rms_norm"}, "model.", set(), {}),
    "gemma4": Facts("Gemma 4", "gemma4", None, "lm_head.weight", {"renamed", "free_heads", "rms_norm"}),
    "gemma4_unified_text": Facts("Gemma 4", "gemma4", None, "lm_head.weight", {"free_heads", "rms_norm"}),
    "gemma4_unified": Facts("Gemma 4", "gemma4", None, "lm_head.weight", {"renamed", "free_heads", "rms_norm"}),
    "spark2_5": Facts("Spark-X2.5", "spark", "spark2_5", "lm_head.weight", {"free_heads", "rms_norm", "partly"}, "", set(), {}),
    "plamo3": Facts("PLaMo 3", "plamo3", "plamo3", "lm_head.weight", {"free_heads", "scaled", "rms_norm"}, "", set(),
                    PLAMO3_MARKS),
    "bitnet": Facts("BitNet", "bitnet", "bitnet", "lm_head.weight", LLAMAS, "", set(), TURNED),
    "phi3": Facts("Phi-3", "phi3", "phi3", "lm_head.weight", {"scaled", "rotatable", "rms_norm", "partly"}, "", set(), {}),
    "stablelm": Facts("StableLM", "stablelm", "stablelm", "lm_head.weight", {"partly"}, "", set(), {}),
    "gpt2": Facts("GPT-2", "gpt2", "gpt2", "lm_head.weight", {"fixed_context"}, "", set(), GPT2_MARKS),
    "gpt_neox": Facts("GPT-NeoX", "neox", "gptneox", "embed_out.weight", {"partly"}, "", set(), NEOX_MARKS),
    "deepseek_v2": Facts("DeepSeek MLA", "deepseek_v2", "deepseek2", "lm_head.weight", {*LLAMAS, "partly"}, "", {"qk_norm"}, TURNED),
    "deepseek_v3": Facts("DeepSeek V3", "deepseek_v3", None, "lm_head.weight", {*LLAMAS, "partly"}),
    "llama4_text": Facts("Llama 4", "llama4_text", "llama4", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "rwkv7": Facts("RWKV-7", "rwkv7", "rwkv7", "lm_head.weight", {"fixed_context", "free_heads", "scaled"}, "", set(), GPT2_MARKS),
    "gpt_oss": Facts("gpt-oss", "gpt_oss", "gpt-oss", "lm_head.weight", LLAMAS, "", set(), {}),
    "cohere": Facts("Cohere", "cohere", "command-r", "lm_head.weight", {"free_heads", "scaled"}, "", set(), {}),
    "cohere2": Facts("Cohere2", "cohere2", "cohere2", "lm_head.weight", {"free_heads", "scaled"}, "", set(), {}),
    "glm4": Facts("GLM-4", "glm4", "glm4", "lm_head.weight", {*LLAMAS, "partly"}, "", set(), {}),
    "chatglm": Facts("GLM-4", "glm4", None, "lm_head.weight", {"renamed", *LLAMAS, "partly"}),
    "glm4_moe": Facts("GLM-4 MoE", "glm4_moe", "glm4moe", "lm_head.weight", {*LLAMAS, "partly"}, "", set(), {}),
    "exaone": Facts("EXAONE", "exaone", "exaone", "lm_head.weight", LLAMAS, "", {"bias", "qk_norm"}, {}),
    "exaone4": Facts("EXAONE 4", "exaone4", "exaone4", "lm_head.weight", {"free_heads", "scaled", "rms_norm"}, "", set(), {}),
    "olmo": Facts("OLMo", "olmo", "olmo", "lm_head.weight", {"free_heads", "scaled"}, "", set(), {}),
    "olmo2": Facts("OLMo 2", "olmo2", "olmo2", "lm_head.weight", {"free_heads", "scaled", "rms_norm"}, "", set(), {}),
    "olmoe": Facts("OLMoE", "olmoe", "olmoe", "lm_head.weight", {"free_heads", "scaled", "rms_norm"}, "", set(), {}),
    "moonlight": Facts("Moonlight", "moonlight", "moonlight", "lm_head.weight", {*LLAMAS, "partly"}, "", {"qk_norm"}, TURNED),
    "kimi_vl": Facts("Kimi-VL", "kimi_vl", None, "lm_head.weight", {"renamed", *LLAMAS, "partly"}),
    "ernie4_5": Facts("ERNIE 4.5", "ernie4_5", "ernie4_5", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "ernie4_5_moe": Facts("ERNIE 4.5 MoE", "ernie4_5_moe", "ernie4_5-moe", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "seed_oss": Facts("Seed-OSS", "seed_oss", "seed_oss", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "hunyuan": Facts("Hunyuan", "hunyuan", "hunyuan", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "minimax": Facts("MiniMax", "minimax", "minimax", "lm_head.weight", {*LLAMAS, "partly"}, "", {"qk_norm"}, TURNED),
    "falcon_h1": Facts("Falcon-H1", "falcon_h1", "falcon_h1", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "nemotron_h": Facts("Nemotron-H", "nemotron_h", "nemotron_h", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "jamba": Facts("Jamba", "jamba", "jamba", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "bamba": Facts("Bamba", "bamba", "bamba", "lm_head.weight", {*LLAMAS, "partly"}, "", {"qk_norm"}, TURNED),
    "granite_moe_hybrid": Facts("Granite 4.0 Hybrid", "granite_moe_hybrid", "granitemoehybrid", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "internlm2": Facts("InternLM2", "internlm2", "internlm2", "output.weight", LLAMAS, "unfused:", {"qk_norm"}, TURNED),
    "internlm3": Facts("InternLM3", "internlm3", None, "lm_head.weight", LLAMAS),
    "gemma": Facts("Gemma", "gemma", "gemma", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "falcon": Facts("Falcon", "falcon", "falcon", "lm_head.weight", {"free_heads", "scaled"}, "", set(), GPT2_MARKS),
    "starcoder2": Facts("StarCoder2", "starcoder2", "starcoder2", "lm_head.weight", {"free_heads", "scaled"}, "", set(), GPT2_MARKS),
    "baichuan": Facts("Baichuan", "baichuan", "baichuan", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "mpt": Facts("MPT", "mpt", "mpt", "lm_head.weight", {"fixed_context", "free_heads", "scaled"}, "", set(), GPT2_MARKS),
    "bloom": Facts("BLOOM", "bloom", "bloom", "lm_head.weight", {"fixed_context", "free_heads", "scaled"}, "", set(), GPT2_MARKS),
    "opt": Facts("OPT", "opt", "opt", "lm_head.weight", {"fixed_context", "free_heads", "scaled"}, "", set(), GPT2_MARKS),
    "arcee": Facts("Arcee", "arcee", "arcee", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "apertus": Facts("Apertus", "apertus", "apertus", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "dbrx": Facts("DBRX", "dbrx", "dbrx", "lm_head.weight", {"free_heads", "scaled"}, "", set(), {}),
    "arctic": Facts("Arctic", "arctic", "arctic", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "mamba": Facts("Mamba", "mamba", "mamba", "lm_head.weight", {"fixed_context", "free_heads", "scaled", "rms_norm"}, "", {"qk_norm"}, TURNED),
    "mamba2": Facts("Mamba-2", "mamba2", "mamba2", "lm_head.weight", {"fixed_context", "free_heads", "scaled", "rms_norm"}, "", {"qk_norm"}, TURNED),
    "falcon_mamba": Facts("Falcon-Mamba", "falcon_mamba", "falcon_mamba", "lm_head.weight", {"fixed_context", "free_heads", "scaled", "rms_norm"}, "", {"qk_norm"}, TURNED),
    "zamba": Facts("Zamba", "zamba", "zamba", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "zamba2": Facts("Zamba2", "zamba2", "zamba2", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "recurrent_gemma": Facts("RecurrentGemma", "recurrent_gemma", "recurrent_gemma", "lm_head.weight", {*LLAMAS, "partly"}, "", {"qk_norm"}, TURNED),
    "rwkv6": Facts("RWKV-6", "rwkv6", "rwkv6", "lm_head.weight", {"fixed_context", "free_heads", "scaled"}, "", set(), GPT2_MARKS),
    "qwen2_vl": Facts("Qwen2-VL", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "qwen2_5_vl": Facts("Qwen2.5-VL", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "qwen3_vl": Facts("Qwen3-VL", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "mllama": Facts("Llama 3.2 Vision", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "pixtral": Facts("Pixtral", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "mistral3": Facts("Mistral 3", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "siglip": Facts("SigLIP", "llama", "siglip", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "siglip2": Facts("SigLIP 2", "llama", "siglip2", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "dinov2": Facts("DINOv2", "llama", "dinov2", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "bert": Facts("BERT", "llama", "bert", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "nomic_bert": Facts("Nomic-BERT", "llama", "nomic-bert", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "modernbert": Facts("ModernBERT", "llama", "modernbert", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "roberta": Facts("RoBERTa", "llama", "roberta", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "xlm_roberta": Facts("XLM-RoBERTa", "llama", "xlm-roberta", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "deberta_v2": Facts("DeBERTa-v2", "llama", "deberta-v2", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "bge_m3": Facts("BGE-M3", "llama", "bge-m3", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "mpnet": Facts("MPNet", "llama", "mpnet", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "distilbert": Facts("DistilBERT", "llama", "distilbert", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "albert": Facts("ALBERT", "llama", "albert", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "electra": Facts("ELECTRA", "llama", "electra", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "t5": Facts("T5", "llama", "t5", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "mt5": Facts("mT5", "llama", "mt5", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "umt5": Facts("UMT5", "llama", "umt5", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "byt5": Facts("ByT5", "llama", "byt5", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "t5gemma": Facts("T5Gemma", "llama", "t5gemma", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "bart": Facts("BART", "llama", "bart", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "mbart": Facts("mBART", "llama", "mbart", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "nllb": Facts("NLLB", "llama", "nllb", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "m2m_100": Facts("M2M-100", "llama", "m2m_100", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "marian": Facts("Marian", "llama", "marian", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "qwen3_next": Facts("Qwen3-Next", "qwen3_next", "qwen3next", "lm_head.weight", {*LLAMAS, "partly"}, "", {"qk_norm"}, TURNED),
    "kimi_k2": Facts("Kimi K2", "kimi_k2", "kimi_k2", "lm_head.weight", {*LLAMAS, "partly"}, "", {"qk_norm"}, TURNED),
    "glm4_5": Facts("GLM-4.5", "glm4_5", "glm4_5", "lm_head.weight", {*LLAMAS, "partly"}, "", set(), {}),
    "bailing_moe": Facts("Bailing MoE", "bailing_moe", "bailingmoe", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "step3": Facts("Step-3", "step3", "step3", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "dots1": Facts("dots.llm1", "dots1", "dots1", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "grok": Facts("Grok", "grok", "grok", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "cohere3": Facts("Cohere3", "cohere3", "cohere3", "lm_head.weight", {"free_heads", "scaled"}, "", set(), {}),
    "kokoro": Facts("Kokoro", "llama", "kokoro", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "orpheus": Facts("Orpheus", "llama", "orpheus", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "chatterbox": Facts("Chatterbox", "llama", "chatterbox", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "bark": Facts("Bark", "llama", "bark", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "f5_tts": Facts("F5-TTS", "llama", "f5_tts", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "phi": Facts("Phi", "phi", "phi", "lm_head.weight", {"free_heads", "scaled", "partly"}, "", set(), GPT2_MARKS),
    "phi2": Facts("Phi-2", "phi2", "phi2", "lm_head.weight", {"free_heads", "scaled", "partly"}, "", set(), GPT2_MARKS),
    "plamo2": Facts("PLaMo 2", "plamo2", "plamo2", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "xverse": Facts("XVERSE", "xverse", "xverse", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "persimmon": Facts("Persimmon", "persimmon", "persimmon", "lm_head.weight", {"free_heads", "scaled", "partly"}, "", set(), GPT2_MARKS),
    "codegen": Facts("CodeGen", "codegen", "codegen", "lm_head.weight", {"free_heads", "scaled", "partly"}, "", set(), GPT2_MARKS),
    "granite_hybrid": Facts("Granite Hybrid", "granite_hybrid", "granitehybrid", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "llava": Facts("LLaVA", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "llava_next": Facts("LLaVA-NeXT", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "internvl": Facts("InternVL", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "smolvlm": Facts("SmolVLM", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "idefics3": Facts("Idefics3", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "paligemma": Facts("PaliGemma", "gemma", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "gemma3n": Facts("Gemma 3n", "gemma3", None, "lm_head.weight", {"renamed", "free_heads", "scaled", "rms_norm"}),
    "aya_vision": Facts("Aya Vision", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "molmo": Facts("Molmo", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "florence2": Facts("Florence-2", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "janus": Facts("Janus", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "chameleon": Facts("Chameleon", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "emu3": Facts("Emu3", "llama", None, "lm_head.weight", {"renamed", *LLAMAS}),
    "whisper": Facts("Whisper", "llama", "whisper", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "wav2vec2": Facts("Wav2Vec2", "llama", "wav2vec2", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "hubert": Facts("HuBERT", "llama", "hubert", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "parakeet": Facts("Parakeet", "llama", "parakeet", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "voxtral": Facts("Voxtral", "llama", "voxtral", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "moshi": Facts("Moshi", "llama", "moshi", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "qwen2_5_omni": Facts("Qwen2.5-Omni", "llama", "qwen2_5_omni", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "qwen3_omni": Facts("Qwen3-Omni", "llama", "qwen3_omni", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "yuan2": Facts("Yuan 2.0", "llama", "yuan2", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "telechat": Facts("TeleChat", "llama", "telechat", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "map_neo": Facts("MAP-Neo", "llama", "map_neo", "lm_head.weight", LLAMAS, "", {"qk_norm"}, TURNED),
    "muse_glimmer_text": Facts("Muse Glimmer", "muse_glimmer", "muse-glimmer", "lm_head.weight", {"free_heads", "rms_norm"}, "model.", set(),
                               {**TURNED, "attn_norm.weight": {"done": "one"}, "post_attention_norm.weight": {"done": "one"},
                                "ffn_norm.weight": {"done": "one"}, "post_ffw_norm.weight": {"done": "one"}}),
    "muse_glimmer": Facts("Muse Glimmer", "muse_glimmer", None, "lm_head.weight", {"renamed", "free_heads", "rms_norm"}),
}


def listed(titles):
    """Titles as the refusals list them, "A, B and C", each once and in the order of FACTS (T640.5: the sentences are
    made of the table's second copy here, not copied out with the titles in them)."""
    titles = list(dict.fromkeys(titles))
    return f"{', '.join(titles[:-1])} and {titles[-1]}"


TITLES = [facts.title for facts in FACTS.values()]
# the refusals: of a config.json no family takes, and of a GGUF no family reads
SUPPORTED = listed(TITLES)
GGUF_SUPPORTED = listed(facts.title for facts in FACTS.values() if facts.gguf)
# the families that have one, by their GGUF architecture
BY_GGUF = {facts.gguf: facts for facts in FACTS.values() if facts.gguf}
FLAGS = ("renamed", "fixed_context", "free_heads", "scaled", "rotatable", "rms_norm", "partly")
LINEAR = {"every": 4, "key_heads": 2, "value_heads": 4, "key_dim": 64, "value_dim": 128, "conv": 4}
# a header and a form of every layout, with every row a layout can have (a classifier of its own, a Qwen2's biases
# and a Qwen3's norms at once), and how much of a head turns
LAYOUTS = {
    "llama": ([256, 768, 4, 4, 2, -2048, 320], {"bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "gpt2": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "gpt2"}, 0),
    "neox": ([256, 1024, 3, 8, 8, -2048, 320], {"arch": "neox"}, 8),
    "qwen35": ([256, 768, 8, 4, 2, -2048, 320], {"arch": "qwen35", "head_dim": 128, "linear": LINEAR}, 32),
    "lfm2": ([256, 768, 8, 8, 4, -2048, 320], {"arch": "lfm2", "convolution": {"layers": "ccaccaca", "taps": 3}}, 0),
    "gemma3": ([256, 768, 6, 4, 1, -2048, 320], {"arch": "gemma3", "head_dim": 128}, 0),
    "gemma4": ([256, 768, 6, 4, 1, -2048, 320], {"arch": "gemma4", "head_dim": 128,
                                                 "wide": {"layers": [2, 5], "head_dim": 256}, "double": [4, 5],
                                                 "kv_shared": {"layers": [4, 5], "from": [3, 2]}, "per_layer": 16}, 0),
    # (T341: a number for each layer, RoPE turning a part of some layers' heads and all of the others')
    "spark": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "spark", "head_dim": 128}, (128, 128, 128, 32)),
    "plamo3": ([256, 768, 8, 4, 1, -2048, 320], {"arch": "plamo3", "head_dim": 128}, 0),
    "gemma2": ([256, 768, 6, 4, 2, -2048, 320], {"arch": "gemma2", "head_dim": 128}, 0),
    "bitnet": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "bitnet", "head_dim": 128}, 0),
    "phi3": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "phi3"}, 48),
    "stablelm": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "stablelm", "bias": True, "qk_norm": True}, 16),
    "lfm3": ([256, 768, 8, 8, 4, -2048, 320], {"arch": "lfm3", "qk_norm": True, "convolution": {"layers": "ccaccaca", "taps": 3}}, 16),
    "gpt_oss": ([256, 256, 4, 4, 2, -2048, 320], {
        "arch": "gpt_oss", "bias": True, "head_dim": 64, "attn_sinks": True,
        "moe": {"experts": 4, "top_k": 2, "shared": 0, "expert_dim": 256, "shared_dim": 0,
                "norm_topk": True, "router_bias": True, "expert_bias": True, "swiglu_limit": 7.0},
    }, 0),
    "cohere": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "cohere", "bias": True, "qk_norm": True, "head_dim": 64}, 0),
    "glm4": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "glm4", "bias": True, "qk_norm": True, "post_norm": True, "head_dim": 64}, 32),
    "exaone4": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "exaone4", "head_dim": 64}, 0),
    "olmo": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "olmo", "head_dim": 64}, 0),
    "olmo2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "olmo2", "head_dim": 64}, 0),
    "olmoe": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "olmoe", "head_dim": 64, "moe": {"experts": 4, "top_k": 2, "expert_dim": 128, "norm_topk": False}}, 0),
    # T3079 / T3137.1.1: 9 dedicated layouts
    "cohere2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "cohere2", "bias": True, "qk_norm": True, "head_dim": 64}, 0),
    "glm4_moe": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "glm4_moe", "bias": True, "qk_norm": True, "post_norm": True, "head_dim": 64}, 32),
    "exaone": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "exaone", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "deepseek_v2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "deepseek_v2", "bias": True, "qk_norm": True, "head_dim": 128}, 32),
    "deepseek_v3": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "deepseek_v3", "bias": True, "qk_norm": True, "head_dim": 128}, 32),
    "llama4_text": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "llama4_text", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "rwkv7": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "rwkv7"}, 0),
    "internlm2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "internlm2", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "internlm3": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "internlm3", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    # T3080 / T3137.1.1: 12 dedicated layouts
    "falcon_h1": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "falcon_h1", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "nemotron_h": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "nemotron_h", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "jamba": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "jamba", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "bamba": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "bamba", "bias": True, "qk_norm": True, "head_dim": 128}, 32),
    "granite_moe_hybrid": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "granite_moe_hybrid", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "moonlight": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "moonlight", "bias": True, "qk_norm": True, "head_dim": 128}, 32),
    "kimi_vl": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "kimi_vl", "bias": True, "qk_norm": True, "head_dim": 128}, 32),
    "ernie4_5": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "ernie4_5", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "ernie4_5_moe": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "ernie4_5_moe", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "seed_oss": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "seed_oss", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "hunyuan": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "hunyuan", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "minimax": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "minimax", "bias": True, "qk_norm": True, "head_dim": 128}, 32),
    # T3081 / T3137.1.1: 11 dedicated layouts
    "gemma": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "gemma", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "falcon": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "falcon"}, 0),
    "starcoder2": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "starcoder2"}, 0),
    "baichuan": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "baichuan", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "mpt": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "mpt"}, 0),
    "bloom": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "bloom"}, 0),
    "opt": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "opt"}, 0),
    "arcee": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "arcee", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "apertus": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "apertus", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "dbrx": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "dbrx", "bias": True, "qk_norm": True}, 0),
    "arctic": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "arctic", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    # T3137.1.2: 22 dedicated layouts
    "mamba": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "mamba", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "mamba2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "mamba2", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "falcon_mamba": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "falcon_mamba", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "zamba": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "zamba", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "zamba2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "zamba2", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "recurrent_gemma": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "recurrent_gemma", "bias": True, "qk_norm": True, "head_dim": 128}, 32),
    "rwkv6": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "rwkv6"}, 0),
    "qwen3_next": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "qwen3_next", "bias": True, "qk_norm": True, "head_dim": 128}, 32),
    "kimi_k2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "kimi_k2", "bias": True, "qk_norm": True, "head_dim": 128}, 32),
    "glm4_5": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "glm4_5", "bias": True, "qk_norm": True, "post_norm": True, "head_dim": 64}, 32),
    "bailing_moe": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "bailing_moe", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "step3": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "step3", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "dots1": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "dots1", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "grok": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "grok", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "cohere3": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "cohere3", "bias": True, "qk_norm": True, "head_dim": 64}, 0),
    "phi": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "phi"}, 16),
    "phi2": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "phi2"}, 16),
    "plamo2": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "plamo2", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "xverse": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "xverse", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "persimmon": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "persimmon"}, 16),
    "codegen": ([256, 1024, 3, 8, 8, -2304, 320], {"arch": "codegen"}, 16),
    "granite_hybrid": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "granite_hybrid", "bias": True, "qk_norm": True, "head_dim": 128}, 0),
    "muse_glimmer": ([256, 768, 4, 4, 2, -2048, 320], {"arch": "muse_glimmer", "head_dim": 128}, 0),
}
BASE = {"hidden_size": 256, "intermediate_size": 768, "num_hidden_layers": 4, "num_attention_heads": 8, "vocab_size": 2048,
        "max_position_embeddings": 4096}
by_type = pytest.mark.parametrize("model_type", list(FACTS))


def test_the_table_is_the_model_types_the_converter_takes():
    assert list(FAMILIES) == list(FACTS)
    assert all(isinstance(family, Family) for family in FAMILIES.values())


@by_type
def test_a_model_type_resolves_to_its_family_and_the_family_says_what_it_is(model_type):
    title, arch, gguf, classifier, true, *_ = FACTS[model_type]
    family = family_of({"model_type": model_type})
    assert family is FAMILIES[model_type]
    assert (family.title, family.arch, family.gguf, family.classifier) == (title, arch, gguf, classifier)
    assert {flag for flag in FLAGS if getattr(family, flag)} == true
    assert family_of({"model_type": model_type}).arch == arch
    assert all(getattr(family, flag) in (True, False) for flag in FLAGS)


def test_an_unknown_model_type_is_refused_in_the_words_it_was():
    for model_type, said in (("unknown_arch_xyz", "a unknown_arch_xyz"), (None, "a model of unknown type")):
        config = {**BASE, **({"model_type": model_type} if model_type else {})}
        with pytest.raises(ValueError) as refusal:
            check_config(normalize(config))
        assert str(refusal.value) == f"This model cannot be converted: it is {said}, and only {SUPPORTED} models are supported."
        # (its layout and its plan are a Llama's until then: nothing else is asked of an unknown name)
        assert family_of(config) is LLAMA and family_of(config).arch == "llama"


def test_a_name_that_normalize_gives_another_is_taken_under_the_other_only():
    """check_config() reads a normalize()d config: a Mistral is a "llama" there and a Qwen3.5 with its vision model
    a "qwen3_5_text", and the name config.json had is refused as it was before there was a table."""
    mistral = {**BASE, "model_type": "mistral", "sliding_window": 1024}
    assert normalize(mistral)["model_type"] == "llama" and normalize(mistral)["max_position_embeddings"] == 1024
    check_config(normalize(mistral))
    with pytest.raises(ValueError, match="it is a mistral, and only Llama"):
        check_config(mistral)
    whole = {"model_type": "qwen3_5", "text_config": {**BASE, "num_hidden_layers": 8, "num_key_value_heads": 2, "eos_token_id": 7}}
    text = normalize(whole)
    # the family after the lift is the language model's: its defaults are filled in (head_dim, rotary_pct)
    assert (text["model_type"], text["bos_token_id"], text["head_dim"], text["rotary_pct"]) == ("qwen3_5_text", 7, 256, 0.25)
    check_config(text)
    with pytest.raises(ValueError, match="it is a qwen3_5, and only Llama"):
        check_config(whole)
    # one without a text_config stays what it is, defaults and all, and is refused by its name
    assert normalize({**BASE, "model_type": "qwen3_5"}) == {**BASE, "model_type": "qwen3_5"}
    assert normalize(normalize(whole)) == normalize(whole) and normalize(normalize(mistral)) == normalize(mistral)


def test_a_familys_own_names_are_read_before_the_ones_of_rope_that_all_share():
    """An LFM2's theta is 1e6 where its config.json says none, also where it has a rope_parameters that says none:
    read after the shared names, the Llama's 10000 would be there already."""
    lfm2 = {"model_type": "lfm2", "hidden_size": 256, "num_hidden_layers": 4, "num_attention_heads": 8, "vocab_size": 2048,
            "max_position_embeddings": 4096, "block_ff_dim": 768, "layer_types": ["conv", "conv", "full_attention", "full_attention"]}
    assert normalize(lfm2)["rope_theta"] == normalize({**lfm2, "rope_parameters": {}})["rope_theta"] == 1000000.0
    assert normalize({**lfm2, "rope_parameters": {"rope_theta": 5e5}})["rope_theta"] == 5e5
    assert normalize({**BASE, "model_type": "llama", "rope_parameters": {}})["rope_theta"] == 10000.0


def test_only_a_qwen2_may_say_its_attention_has_biases():
    """transformers' attention_bias: q, k and v of a Qwen2 have one (the file's own tensors say so to the layout);
    any other Llama that says it has tensors the engine would leave out."""
    biased = {**BASE, "attention_bias": True}
    check_config({**biased, "model_type": "qwen2"})
    for model_type in ("llama", "qwen3", "granite", "smollm3", "qwen3_5_text", "lfm2"):
        with pytest.raises(ValueError, match="its layers have biases"):
            check_config(normalize({**biased, "model_type": model_type, "num_hidden_layers": 8,
                                    "layer_types": None if model_type != "lfm2" else ["conv", "full_attention"] * 4}))
    with pytest.raises(ValueError, match="its layers have biases"):
        check_config({**BASE, "model_type": "qwen2", "mlp_bias": True})


@by_type
def test_a_family_has_a_source_for_every_row_of_its_layout_and_no_other(model_type):
    family = FAMILIES[model_type]
    header, form, rotary = LAYOUTS[family.arch]
    if model_type == "qwen":
        form = {**form, "qk_norm": False}
    if model_type == "exaone":
        form = {**form, "bias": False, "qk_norm": False}
    if model_type == "internlm2":
        form = {**form, "bias": True, "qk_norm": False}
    if model_type == "olmo":
        form = {**form, "bias": True}
    if model_type in ("qwen3_moe", "ergo", "mixtral", "qwen3_5_moe_text", "qwen3_5_moe", "qwen4exp_text", "qwen4exp", "qwen4_moe_text", "qwen4_moe", "llama4_text", "glm4_moe"):
        shared = 0 if model_type == "mixtral" else 1
        form = {**form, "moe": {"experts": 4, "top_k": 2, "shared": shared, "expert_dim": 64, "shared_dim": 64 if shared else 0, "norm_topk": True}}
    if model_type in ("deepseek_v2", "deepseek_v3"):
        form = {
            **form,
            "mla": {"kv_lora_rank": 32, "qk_nope_head_dim": 32, "qk_rope_head_dim": 16, "v_head_dim": 32, "q_lora_rank": 32},
            "moe": {"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 64, "shared_dim": 64, "norm_topk": True, "dense_layers": [0]},
        }
    if model_type in ("qwen4exp_text", "qwen4exp", "qwen4_moe_text", "qwen4_moe"):
        form = {**form,
                "sparse_attn": {"index_heads": 4, "index_dim": 32, "block_size": 4, "top_blocks": 4, "weights": True},
                "ngram_ple": {"n": 3, "buckets": 64, "dim": 256, "embed_dim": 32, "target_layer": 1, "layers": [1], "conv_kernel": 3, "quant": "int8", "weights": True}}
    rows = tensor_rows(header, form)
    sources = family.sources(Dims(header, form), "", rotary)
    wanted = {row.name for row in rows if row.role != TABLE}
    assert set(sources) == wanted
    assert all(isinstance(name, str) and (transform is None or isinstance(transform, tuple) or callable(transform))
               for name, transform in sources.values())
    # and the plan of the layout is made of them: a form says its layout, and the layout's family is this one's
    if model_type in ("qwen", "exaone", "internlm2", "qwen3_moe", "ergo", "mixtral", "qwen3_5_moe_text", "qwen3_5_moe", "qwen4exp_text", "qwen4exp", "qwen4_moe_text", "qwen4_moe", "llama4_text", "glm4_moe"):
        return
    assert families.of_layout(family.arch).sources is family.sources
    d = Dims(header, form)
    plan, shapes = conversion_plan(header, form, "", rotary)
    for row, parts in zip(rows, plan, strict=False):
        if row.role != TABLE:
            name, transform = sources[row.name]
            of = transform if callable(transform) else lambda layer, _t=transform: _t
            assert parts == ([(name.format(layer), of(layer)) for layer in d.layers(row.per)] if row.per else [(name, transform)])
    # the classifier's name is the one checkpoint_header() looks for
    assert sources["wcls"][0] == family.classifier


def test_a_source_of_a_stack_may_be_made_otherwise_in_each_layer(monkeypatch):
    """T341: a transform that is a function of the layer's number gives each layer of the stack its own (a
    Spark-X2.5's q and k are interleaved over the width RoPE turns of that layer); a tuple is every layer's."""
    header, form, rotary = LAYOUTS["llama"]
    name, transform = LLAMA.sources(Dims(header, form), "", rotary)["wq"]
    assert transform == ("permute", 4)
    every = lambda d, prefix, rotary: {**LLAMA.sources(d, prefix, rotary), "wq": (name, lambda layer: transform if layer % 2 else None)}
    monkeypatch.setitem(families.LAYOUTS, "llama", LLAMA._replace(sources=every))
    plan, _ = conversion_plan(header, form, "", rotary)
    wq, wk = ([row.name for row in tensor_rows(header, form)].index(name) for name in ("wq", "wk"))
    assert plan[wq] == [(name.format(layer), transform if layer % 2 else None) for layer in range(header[2])]
    assert plan[wk] == [(f"model.layers.{layer}.self_attn.k_proj.weight", ("permute", 2)) for layer in range(header[2])]


def test_every_layout_of_the_engine_has_a_family_and_the_first_of_the_table_stands_for_it():
    assert set(families.LAYOUTS) == set(LAYOUTS) == {family.arch for family in FAMILIES.values()}
    assert set(families.LAYOUTS) <= set(llm.LAYOUTS)
    assert set(llm.LAYOUTS) <= set(families.LAYOUTS) | set(FAMILIES)
    for arch in llm.LAYOUTS:
        assert families.of_layout(arch) is not None
    assert families.LAYOUTS["llama"] is LLAMA and families.LAYOUTS["qwen35"] is FAMILIES["qwen3_5_text"]
    # (T393: a name that is no layout's is refused in the engine's words, not read as a Llama: name_prefix() reached it)
    with pytest.raises(ValueError, match="^There is no architecture called 'a layout nobody wrote': llama, "):
        families.of_layout("a layout nobody wrote")
    with pytest.raises(ValueError, match="^There is no architecture called None: "):
        families.of_layout(None)


def gguf_targets(family):
    """What a GGUF's names become by a family's table: the whole names, and the beginnings of a layer's."""
    names, layer, layers = family.gguf_names
    return set(names.values()), {layer + value for value in layers.values()}


@by_type
def test_a_gguf_of_a_family_feeds_every_row_and_names_nothing_the_plan_has_not(model_type):
    """The table of llama.cpp's names and the sources are written side by side in a family and say the same tensors:
    by Hugging Face's names without what stands in front of them in a file ("transformer." of a GPT-2; a Qwen3.5's GGUF
    and a Gemma 4's are the language model saved alone, "model.")."""
    family = FAMILIES[model_type]
    *_, prefix, unnamed, marked = FACTS[model_type]
    if family.gguf is None:
        # (a Gemma 4's whole model, T529: its GGUF is its language model's, gemma4_text)
        assert (family.renamed or model_type in NO_GGUF_YET) and prefix is unnamed is marked is None
        return
    assert families.GGUF[family.gguf] == (model_type, family)
    header, form, rotary = LAYOUTS[family.arch]
    form = {**form, **dict.fromkeys(unnamed, False)}
    if model_type in ("qwen3_moe", "ergo", "qwen3_5_moe_text", "qwen4exp_text", "llama4_text", "glm4_moe", "olmoe"):
        form = {**form, "moe": {"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 64, "shared_dim": 64, "norm_topk": True}}
    if model_type == "deepseek_v2":
        # Check both MLA (low-rank Q + KV) + hybrid MoE AND direct-Q/GQA GGUF target coverage
        form = {
            **form,
            "mla": {"kv_lora_rank": 32, "qk_nope_head_dim": 32, "qk_rope_head_dim": 16, "v_head_dim": 32, "q_lora_rank": 32},
            "moe": {"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 64, "shared_dim": 64, "norm_topk": True, "dense_layers": [0]},
        }
    if model_type == "mixtral":
        form = {**form, "moe": {"experts": 4, "top_k": 2, "shared": 0, "expert_dim": 64, "shared_dim": 0, "norm_topk": True}}
    if model_type == "qwen4exp_text":
        form = {**form,
                "moe": {**form["moe"], "shared_gate": True},
                "gated_residual": {"streams": 4, "rank": 64, "hyper_connections": True},
                "sparse_attn": {"index_heads": 4, "index_dim": 32, "block_size": 4, "top_blocks": 4, "weights": True},
                "ngram_ple": {"n": 3, "buckets": 64, "dim": 256, "embed_dim": 32, "target_layer": 1, "layers": [1], "conv_kernel": 3, "quant": "int8", "weights": True}}
    rows = tensor_rows(header, form)
    sources = family.sources(Dims(header, form), prefix, rotary)
    used = {sources[row.name][0] for row in rows if row.role != TABLE}
    whole, begun = gguf_targets(family)
    reached = lambda name: name in whole or any(name == begin or name.startswith(begin + ".") for begin in begun)
    assert all(reached(name) for name in used), sorted(name for name in used if not reached(name))
    every = {name for name, _ in sources.values()}
    assert whole <= every
    assert all(any(name == begin or name.startswith(begin + ".") for name in every) for begin in begun)


def gguf_of_every_name(family):
    """Every tensor a family's table of llama.cpp's names reads, of layer 0, as F32 (64, 8): a layer's name alone
    (a whole one: a Qwen3.5's ssm_a, or ssm_dt.bias with its dot), and with a weight and a bias after it where it has
    no dot."""
    names, _, layers = family.gguf_names
    every = [*names, *(f"blk.0.{name}{part}" for name in layers for part in ("", *(() if "." in name else (".weight", ".bias"))))]
    return {name: {"type": 0, "shape": [64, 8], "offset": 0} for name in every}


@pytest.mark.parametrize("arch", list(families.GGUF))
def test_a_gguf_of_a_family_is_marked_where_llama_cpp_stores_it_otherwise(arch):
    """The marks of the header (the GGUF's shape put back, and what the plan undoes or leaves out: turned, split,
    transposed, tiled, done) by the second copy of FACTS: a mark a family's table spells wrongly, or a norm it leaves
    unmarked, changes a GGUF's numbers and is caught here, not only by a model's test of its own."""
    _, family = families.GGUF[arch]
    key = lambda name: f"{arch}.{name}"
    metadata = {"general.architecture": arch, key("block_count"): 4, key("embedding_length"): 64,
                key("attention.head_count"): 8, key("attention.head_count_kv"): [0, 0, 2, 2] if arch == "lfm2" else 2,
                key("feed_forward_length"): 128, key("context_length"): 256, key("attention.key_length"): 8,
                key("ssm.time_step_rank"): 4, key("ssm.group_count"): 2, key("ssm.state_size"): 4,
                key("ssm.inner_size"): 16, key("ssm.conv_kernel"): 4, key("full_attention_interval"): 4}
    tensors = gguf_of_every_name(family)
    header, _ = gguf_model(metadata, tensors, 0)
    names, _, _ = family.gguf_names
    after = lambda name: name if name in names else ".".join(name.split(".")[2:])
    marks = {after(name): {mark: value for mark, value in header[target].items() if mark not in ("dtype", "data_offsets")
                           and not (mark == "shape" and value == tensors[name]["shape"])}
             for name in tensors for target in [family_target(family, name)]}
    assert {name: marked for name, marked in marks.items() if marked} == BY_GGUF[arch].marked


@pytest.mark.parametrize("arch", list(families.GGUF))
def test_the_marks_of_a_family_name_tensors_of_its_table_and_marks_there_are(arch):
    """T640.3: a name of gguf_marks() that gguf_names has not (a spelling of it gone wrong) would mark nothing and say
    nothing; a mark MARKS has not would be a KeyError of the first GGUF that has the tensor only. Said here of every
    family, whichever GGUF its own tests write. (A Qwen3.5 of two value heads to a key head: the marks of the tiles.)"""
    _, family = families.GGUF[arch]
    config = {**BASE, "num_key_value_heads": 2, "linear_num_key_heads": 2, "linear_num_value_heads": 4}
    names, _, layers = family.gguf_names
    read = lambda name: name in names or name in layers or (name.rsplit(".", 1)[0] in layers and name.rsplit(".", 1)[-1]
                                                             in ("weight", "bias"))
    marks = family.gguf_marks(config)
    assert all(read(name) for name in marks), sorted(name for name in marks if not read(name))
    assert {mark for marked in marks.values() for mark in marked} <= set(MARKS)


def family_target(family, name):
    """Hugging Face's name of a GGUF's tensor by a family's table, as gguf_model() looks it up."""
    names, layer, layers = family.gguf_names
    if name in names:
        return names[name]
    parts = name.split(".")
    whole = ".".join(parts[2:])
    return layer.format(parts[1]) + (layers[whole] if whole in layers else f"{layers[parts[2]]}.{parts[3]}")


def test_the_refusal_of_a_gguf_names_the_families_that_have_one():
    with pytest.raises(ValueError) as refusal:
        gguf_model({"general.architecture": "unsupported_arch"}, {}, 0)
    assert str(refusal.value) == f"This GGUF holds a unsupported_arch: only {GGUF_SUPPORTED} ones are supported."
    assert list(families.GGUF) == list(BY_GGUF)


def test_a_llama_with_a_little_more_is_the_llamas_record_but_for_that():
    """A Granite, a SmolLM3, a Qwen2, a Qwen3 and a Mistral are no layouts of their own: what they do not say is the
    Llama's very own."""
    differs = lambda family: {field for field in Family._fields if getattr(family, field) is not getattr(LLAMA, field)
                              and getattr(family, field) != getattr(LLAMA, field)}
    assert differs(GRANITE) == {"title", "check", "scale", "gguf", "gguf_config", "agrees"}
    assert differs(SMOLLM3) == {"title", "check", "options", "gguf", "gguf_config", "agrees"}
    assert differs(QWEN2) == {"title", "check", "gguf", "gguf_marks"}
    assert differs(QWEN3) == {"title", "gguf", "gguf_names", "gguf_marks"}
    assert differs(MISTRAL) == {"title", "renamed", "after", "gguf"}


@by_type
def test_what_only_a_family_says_is_asked_of_no_other(model_type):
    """q's scale, the layers RoPE leaves alone and the two forms, as the family answers them."""
    config = {**BASE, "model_type": model_type, "attention_multiplier": 0.5, "no_rope_layers": [1, 0, 1, 0],
              "layer_types": ["conv", "conv", "full_attention", "full_attention"], "use_parallel_residual": False}
    if family_of(config).arch == "qwen35":
        del config["layer_types"]  # (an LFM2's kinds of layers are none of a Qwen3.5's)
    family = family_of(config)
    assert (family.scale(config) != 1.0) == (model_type == "granite")
    assert family.scale(config) == (0.5 * math.sqrt(32) if model_type == "granite" else 1.0)
    assert family.options(config).get("unturned", []) == ([1, 3] if model_type == "smollm3" else ([3] if model_type == "ergo" else ([2, 3] if model_type in ("cohere2", "muse_glimmer_text", "muse_glimmer") else [])))
    assert ("linear" in family.form and family.form["linear"](config) is not None) == (family.arch == "qwen35")
    assert ("convolution" in family.form and family.form["convolution"](config) is not None) == (family.arch in ("lfm2", "lfm3"))
    expected_form = {"bias"} if model_type == "qwen" else {"qwen35": {"linear"}, "lfm2": {"convolution"}, "lfm3": {"convolution"},
                                "gemma4": {"wide", "double", "kv_shared", "per_layer"},
                                "bitnet": {"kinds"}}.get(family.arch, set())
    if model_type in ("qwen3_moe", "ergo", "mixtral", "qwen3_5_moe_text", "qwen3_5_moe", "qwen4exp_text", "qwen4exp", "qwen4_moe_text", "qwen4_moe", "llama4_text", "gpt_oss", "glm4_moe", "olmoe", "deepseek_v2", "deepseek_v3"):
        expected_form = {*expected_form, "moe"}
    if model_type in ("deepseek_v2", "deepseek_v3"):
        expected_form = {*expected_form, "mla"}
    if model_type == "gpt_oss":
        expected_form = {*expected_form, "attn_sinks"}
    if model_type in ("qwen4exp_text", "qwen4exp", "qwen4_moe_text", "qwen4_moe"):
        expected_form = {*expected_form, "gated_residual", "sparse_attn", "ngram_ple"}
    assert set(family.form) == expected_form <= set(FORM)
    assert set(family.options(config)) == {"smollm3": {"unturned"}, "ergo": {"unturned", "local"}, "gpt_neox": {"parallel_residual"}, "stablelm": {"parallel_residual"},
                                           "cohere": {"parallel_residual"}, "cohere2": {"parallel_residual", "unturned"},
                                           "gemma4_text": {"rotary"}, "gemma4": {"rotary"},
                                           "gemma4_unified_text": {"rotary"}, "gemma4_unified": {"rotary"},
                                           "lfm3": {"rotary"},
                                           "muse_glimmer_text": {"unturned"}, "muse_glimmer": {"unturned"}}.get(model_type, set())


# ---- a family added to the table is a family everywhere: a made-up one that is a Llama but for one number of its
# config.json (what q is multiplied by, as a Granite's), from safetensors and from its GGUF
def twice(settings, weights, by):
    tensors, published = hugging_face(settings, weights, settings["shared"])
    return tensors, {**published, "model_type": "twice", "q_multiplier": by, "rms_norm_eps": 1e-5}


@pytest.fixture
def made_up(monkeypatch):
    family = LLAMA._replace(
        title="Twice", scale=lambda config: float(config["q_multiplier"]), gguf="twice",
        gguf_config=lambda key, tensors: {**gguf_config(key, tensors), "q_multiplier": key("q_scale")},
        agrees=lambda own, config: [("multiplier of q", own["q_multiplier"], config.get("q_multiplier"))])
    monkeypatch.setitem(FAMILIES, "twice", family)
    monkeypatch.setitem(families.GGUF, "twice", ("twice", family))
    return family


def test_a_family_put_into_the_table_converts(made_up):
    settings, weights = synthetic_weights(n_kv_heads=2, shared=False)
    tensors, published = twice(settings, weights, 0.5)
    file = safetensors_file(tensors)
    llama = {name: tensor * np.float32(0.5) if ".q_proj." in name else tensor for name, tensor in tensors.items()}
    expected = converted(Safetensors(reader(safetensors_file(llama))), {**published, "model_type": "llama"}, "float32")
    assert converted(Safetensors(reader(file)), published, "float32") == expected
    assert streamed(file, published, "float32", 4096)[0] == expected
    assert expected != converted(Safetensors(reader(file)), {**published, "model_type": "llama"}, "float32")
    # and the refusal of another model names it
    with pytest.raises(ValueError) as refusal:
        check_config({**BASE, "model_type": "unknown_arch_xyz"})
    assert str(refusal.value).endswith(f"only {listed([*TITLES, 'Twice'])} models are supported.")


def test_a_family_put_into_the_table_reads_its_gguf(made_up):
    settings, weights = synthetic_weights(n_kv_heads=2, shared=False)
    tensors, published = twice(settings, weights, 0.5)
    more = [("twice.attention.layer_norm_rms_epsilon", 6, 1e-5), ("twice.q_scale", 6, 0.5)]
    file, same = gguf_file(tensors, published, settings["vocab_size"], "twice", more=more, turned=True)
    expected = converted(Safetensors(reader(safetensors_file(same))), published, "int8")
    assert bytes(fed(file, "int8").checkpoint) == expected
    got = with_original(file, published, unigram(settings["vocab_size"]), "tokenizer.json", "int8")
    assert bytes(got.checkpoint) == expected and got.options["arch"] == "llama"
    # what it must agree on with the original's config.json is asked too
    with pytest.raises(ValueError, match="its multiplier of q is 0.5 here and 0.25 there"):
        llama2_convert.gguf_weights(file, json.dumps({**published, "q_multiplier": 0.25}))
    with pytest.raises(ValueError, match="its architecture is twice here and llama there"):
        llama2_convert.gguf_weights(file, json.dumps({**published, "model_type": "llama"}))


def test_a_model_type_that_is_no_name_is_refused_as_an_unknown_one():
    """A list or a dict as model_type is hashable by no table: the refusal, not a TypeError from the lookup."""
    for model_type in (["llama"], {"a": 1}):
        config = {**BASE, "model_type": model_type}
        assert family_of(config) is LLAMA and family_of(config).arch == "llama"
        assert normalize(config)["model_type"] == model_type
        with pytest.raises(ValueError, match="only Llama, Mistral"):
            check_config(config)


def test_two_families_with_one_gguf_name_are_refused_at_the_table():
    """A family that is another's _replace() has that one's GGUF name unless it says its own: the later would win in
    the table GGUF is made from, and the earlier would be unreachable without a word."""
    with pytest.raises(ValueError, match="both the GGUF architecture granite"):
        families.by_gguf({"granite": GRANITE, "granite_again": GRANITE._replace(title="Again")})
    assert families.by_gguf({"llama": LLAMA, "mistral": MISTRAL}) == {"llama": ("llama", LLAMA)}


BIASES, NORMS = "model.layers.0.self_attn.q_proj.bias", "model.layers.0.self_attn.q_norm.weight"


@by_type
def test_the_biases_and_the_norms_of_the_heads_are_said_by_the_llamas_alone(model_type):
    """T369 (T359.3's finding): FORM's "bias" and "qk_norm" are rows a Llama's layout has where the file has their
    tensors, and the form of no other layout reads them. They were asked of every source by a Llama's names: a Qwen3.5
    saved as a language model has a tensor of the norm's name, and its options said qk_norm where those of the same
    model saved with its vision model (the names begin otherwise) said nothing."""
    family = FAMILIES[model_type]
    llama_row_arch = llm.LAYOUTS[family.arch].rows is llm.LAYOUTS["llama"].rows and family.arch != "phi3"
    for source in ({}, {BIASES: 1}, {NORMS: 1}, {BIASES: 1, NORMS: 1}, {f"model.language_model.{NORMS[6:]}": 1}):
        found = family.found(source)
        if (llama_row_arch and model_type not in ("qwen", "exaone", "internlm2")) or family.arch in ("cohere", "cohere2", "cohere3", "stablelm", "dbrx"):
            assert found == {"bias": BIASES in source, "qk_norm": NORMS in source}
        elif model_type in ("gpt_oss", "olmo"):
            assert found == {"bias": BIASES in source}
        elif model_type == "internlm2":
            assert found == {"bias": False, "qk_norm": False}
        elif family.arch in ("glm4", "glm4_moe", "glm4_5"):
            assert found == {"bias": BIASES in source, "qk_norm": NORMS in source, "post_norm": False}
        else:
            assert found == {}
    assert (family.found is LLAMA.found) == (llama_row_arch and model_type not in ("qwen", "exaone", "internlm2"))


def test_the_form_of_a_qwen35_and_of_an_lfm2_says_no_qk_norm_whatever_the_names():
    qwen35 = {**BASE, "model_type": "qwen3_5_text", "num_hidden_layers": 8, "num_key_value_heads": 2, "head_dim": 128}
    lfm2 = {**BASE, "model_type": "lfm2", "num_hidden_layers": 8, "num_key_value_heads": 4, "layer_types": ["conv"] * 4 + ["full_attention"] * 4,
            "block_ff_dim": 768, "block_auto_adjust_ff_dim": False}
    for config in (qwen35, lfm2):
        for source in ({}, {NORMS: 1, BIASES: 1}):
            form = llama2_convert.checkpoint_form(normalize(config), source)
            assert (form["bias"], form["qk_norm"]) == (False, False), (config["model_type"], source)
    # and a Llama's is the source's, as it was
    for source in ({}, {NORMS: 1}, {BIASES: 1}):
        form = llama2_convert.checkpoint_form(normalize({**BASE, "model_type": "qwen3"}), source)
        assert (form["bias"], form["qk_norm"]) == (BIASES in source, NORMS in source)
    assert list(llama2_convert.checkpoint_form(normalize({**BASE, "model_type": "llama"}), {})) == \
        ["bias", "arch", "qk_norm", "head_dim", "linear", "rotated", "convolution"]


# ---- T387: three rows of the families that no real config steps on (a real config.json writes the key)
def test_a_gpt2_config_without_n_inner_has_an_ffn_four_times_its_width():
    from convert.families.gpt2 import gpt2_names
    assert gpt2_names({"n_embd": 64, "n_layer": 2, "n_head": 4})["intermediate_size"] == 256
    assert gpt2_names({"n_embd": 64, "n_layer": 2, "n_head": 4, "n_inner": 100})["intermediate_size"] == 100
    assert gpt2_names({"n_embd": 64, "n_layer": 2, "n_head": 4, "n_inner": None})["intermediate_size"] == 256


def test_the_tying_of_the_classifier_where_a_config_does_not_say():
    from convert.families.gpt2 import gpt2_names, neox_names
    # GPT-2 ties it to the embedding unless it says otherwise, GPT-NeoX does not
    assert gpt2_names({"n_embd": 64})["tie_word_embeddings"] is True
    assert neox_names({})["tie_word_embeddings"] is False
    assert neox_names({"tie_word_embeddings": True})["tie_word_embeddings"] is True


def test_a_neox_config_that_says_not_how_much_of_a_head_turns_turns_a_quarter():
    """T589: as transformers' GPTNeoXConfig (rotary_pct 0.25), where rotary_dim() alone would read the whole head."""
    from convert.families.family import rotary_dim
    from convert.families.gpt2 import neox_names
    config = {"hidden_size": 64, "num_attention_heads": 4}
    assert rotary_dim(neox_names(config)) == 4
    assert rotary_dim(neox_names({**config, "rotary_pct": 1.0})) == 16
    assert rotary_dim(neox_names({**config, "partial_rotary_factor": 0.5})) == 8


def test_a_neox_that_rotates_none_of_a_head_is_refused():
    from convert.families.gpt2 import neox_check
    assert FAMILIES["gpt_neox"].check is neox_check  # (the table's row is the function tested here)
    config = {"hidden_size": 64, "num_attention_heads": 4, "hidden_act": "gelu"}
    neox_check({**config, "rotary_pct": 0.25})  # (4 of a head's 16: taken)
    with pytest.raises(ValueError, match="it rotates none of each head"):
        neox_check({**config, "rotary_pct": 0.0})
    with pytest.raises(ValueError, match="it rotates none of each head"):
        neox_check({**config, "rotary_pct": 0.05})  # (0.8 of a value: none)


def test_the_local_layers_of_a_gguf_agree_with_config_json_through_float32():
    """T640.15: a GGUF holds the local layers' base of RoPE as a float32 (rope.freq_base_swa), so local_agrees() (the
    families of convert/families/local.py) compares config.json's number rounded so: 10000.1 is no float32, and the
    GGUF's is the float32 nearest it. A base one float32 apart is still told apart."""
    from convert.families.local import local_agrees
    said = lambda base: {"layer_types": ["sliding_attention", "full_attention"], "sliding_window": 512,
                         "rope_local_base_freq": base}
    assert float(np.float32(10000.1)) != 10000.1
    what, here, there = local_agrees(said(float(np.float32(10000.1))), said(10000.1))
    assert what == "sliding-attention layers" and here == there
    apart = float(np.nextafter(np.float32(10000.1), np.float32(np.inf)))
    _, here, there = local_agrees(said(apart), said(10000.1))
    assert here != there


def test_the_page_names_the_tables_families(monkeypatch):
    """T309: the titles python_facts.py writes for the page (the model list's last entry, which tests/checks/docs-check.ts
    also holds README's ?hf= to) are the table's, each once and in its order, as the refusals name them: a family
    added to the table is said, one taken off is not."""
    import python_facts
    written = python_facts.facts()["families"]
    assert written == families.titles(FAMILIES.values())
    assert families.named(FAMILIES.values()) == ", ".join(written[:-1]) + f" and {written[-1]}"
    assert written.count("Qwen3.5") == 1  # (qwen3_5_text and qwen3_5)
    monkeypatch.setattr(python_facts, "FAMILIES", {**FAMILIES, "made_up": LLAMA._replace(title="Made-up", gguf=None)})
    assert python_facts.facts()["families"] == [*written, "Made-up"]
    monkeypatch.setattr(python_facts, "FAMILIES", {name: family for name, family in FAMILIES.items() if family.title != "Phi-3"})
    assert "Phi-3" not in python_facts.facts()["families"]
