# The families of models the converter takes (T359), by config.json's model_type: the one table the shared flow
# (convert/config.py, plan.py, gguf.py, conversion.py) looks a model up in. A new family is a record here (Family, in
# family.py) and nothing in those files: one that is a Llama but for a number or two is LLAMA._replace(...) in
# llama.py, as a Granite and a SmolLM3 are.
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from convert.families.audio_models import (
    HUBERT,
    MOSHI,
    PARAKEET,
    QWEN2_5_OMNI,
    QWEN3_OMNI,
    VOXTRAL,
    WAV2VEC2,
)
from convert.families.bitnet import BITNET
from convert.families.classic import (
    APERTUS,
    ARCEE,
    ARCTIC,
    BAICHUAN,
    BLOOM,
    DBRX,
    FALCON,
    GEMMA,
    MPT,
    OPT,
    STARCODER2,
)
from convert.families.classic_extra import (
    CODEGEN,
    GRANITE_HYBRID,
    PERSIMMON,
    PHI,
    PHI2,
    PLAMO2,
    XVERSE,
)
from convert.families.cohere import COHERE, COHERE2
from convert.families.deepseek_mla import DEEPSEEK_MLA, DEEPSEEK_V3
from convert.families.encoders import (
    ALBERT,
    BERT,
    BGE_M3,
    DEBERTA_V2,
    DISTILBERT,
    ELECTRA,
    MODERNBERT,
    MPNET,
    NOMIC_BERT,
    ROBERTA,
    XLM_ROBERTA,
)
from convert.families.ergo import ERGO
from convert.families.exaone import EXAONE, EXAONE4
from convert.families.family import Family
from convert.families.frontier import (
    ERNIE45,
    ERNIE45_MOE,
    HUNYUAN,
    KIMI_VL,
    MINIMAX,
    MOONLIGHT,
    SEED_OSS,
)
from convert.families.frontier2 import (
    BAILING_MOE,
    COHERE3,
    DOTS1,
    GLM4_5,
    GROK,
    KIMI_K2,
    QWEN3_NEXT,
    STEP3,
)
from convert.families.gemma2 import GEMMA2
from convert.families.gemma3 import GEMMA3, GEMMA3_WHOLE
from convert.families.gemma4 import GEMMA4, GEMMA4_WHOLE
from convert.families.glm4 import CHATGLM, GLM4, GLM4_MOE
from convert.families.gpt2 import GPT2, NEOX
from convert.families.gpt_oss import GPT_OSS
from convert.families.hybrid_ssm import (
    BAMBA,
    FALCON_H1,
    GRANITE_MOE_HYBRID,
    JAMBA,
    NEMOTRON_H,
)
from convert.families.internlm2 import INTERNLM2, INTERNLM3
from convert.families.lfm2 import LFM2
from convert.families.lfm3 import LFM3
from convert.families.llama import GRANITE, LLAMA, MISTRAL, QWEN2, QWEN3, SMOLLM3
from convert.families.llama4 import LLAMA4
from convert.families.moe import MIXTRAL, QWEN3_MOE, QWEN35_MOE, QWEN35_MOE_WHOLE
from convert.families.muse_glimmer import MUSE_GLIMMER, MUSE_GLIMMER_WHOLE
from convert.families.olmo import OLMO, OLMO2, OLMOE
from convert.families.phi3 import PHI3
from convert.families.plamo3 import PLAMO3
from convert.families.qwen1 import QWEN1
from convert.families.qwen4 import QWEN4EXP, QWEN4EXP_WHOLE
from convert.families.qwen35 import QWEN35, QWEN35_WHOLE
from convert.families.regional import MAP_NEO, TELECHAT, YUAN2
from convert.families.rwkv7 import RWKV7
from convert.families.seq2seq import (
    BART,
    BYT5,
    M2M_100,
    MARIAN,
    MBART,
    MT5,
    NLLB,
    T5,
    T5GEMMA,
    UMT5,
)
from convert.families.spark import SPARK
from convert.families.ssm_recurrent import (
    FALCON_MAMBA,
    MAMBA,
    MAMBA2,
    RECURRENT_GEMMA,
    RWKV6,
    ZAMBA,
    ZAMBA2,
)
from convert.families.stablelm import STABLELM
from convert.families.tts_models import BARK, CHATTERBOX, F5_TTS, KOKORO, ORPHEUS
from convert.families.vision import DINOV2, SIGLIP, SIGLIP2
from convert.families.vlm import (
    MISTRAL3,
    MLLAMA,
    PIXTRAL,
    QWEN2_5_VL,
    QWEN2_VL,
    QWEN3_VL,
)
from convert.families.vlm_open import (
    AYA_VISION,
    CHAMELEON,
    EMU3,
    FLORENCE2,
    GEMMA3N,
    IDEFICS3,
    INTERNVL,
    JANUS,
    LLAVA,
    LLAVA_NEXT,
    MOLMO,
    PALIGEMMA,
    SMOLVLM,
)
from convert.families.whisper import WHISPER

# (in the order the refusals name them)
FAMILIES: dict[str, Family] = {
    "llama": LLAMA,
    "mistral": MISTRAL,
    "granite": GRANITE,
    "smollm3": SMOLLM3,
    "qwen": QWEN1,
    "qwen2": QWEN2,
    "qwen3": QWEN3,
    "qwen3_moe": QWEN3_MOE,
    "ergo": ERGO,
    "mixtral": MIXTRAL,
    "qwen3_5_text": QWEN35,
    "qwen3_5": QWEN35_WHOLE,
    "qwen3_5_moe_text": QWEN35_MOE,
    "qwen3_5_moe": QWEN35_MOE_WHOLE,
    "qwen4exp_text": QWEN4EXP,
    "qwen4exp": QWEN4EXP_WHOLE,
    "qwen4_moe_text": QWEN4EXP_WHOLE,
    "qwen4_moe": QWEN4EXP_WHOLE,
    "lfm2": LFM2,
    "lfm3": LFM3,
    "gemma2": GEMMA2,
    "gemma3_text": GEMMA3,
    "gemma3": GEMMA3_WHOLE,
    "gemma4_text": GEMMA4,
    "gemma4": GEMMA4_WHOLE,
    "gemma4_unified_text": GEMMA4._replace(gguf=None),
    "gemma4_unified": GEMMA4_WHOLE,
    "spark2_5": SPARK,
    "plamo3": PLAMO3,
    "bitnet": BITNET,
    "phi3": PHI3,
    "stablelm": STABLELM,
    "gpt2": GPT2,
    "gpt_neox": NEOX,
    "deepseek_v2": DEEPSEEK_MLA,
    "deepseek_v3": DEEPSEEK_V3,
    "llama4_text": LLAMA4,
    "rwkv7": RWKV7,
    "gpt_oss": GPT_OSS,
    "cohere": COHERE,
    "cohere2": COHERE2,
    "glm4": GLM4,
    "chatglm": CHATGLM,
    "glm4_moe": GLM4_MOE,
    "exaone": EXAONE,
    "exaone4": EXAONE4,
    "olmo": OLMO,
    "olmo2": OLMO2,
    "olmoe": OLMOE,
    "moonlight": MOONLIGHT,
    "kimi_vl": KIMI_VL,
    "ernie4_5": ERNIE45,
    "ernie4_5_moe": ERNIE45_MOE,
    "seed_oss": SEED_OSS,
    "hunyuan": HUNYUAN,
    "minimax": MINIMAX,
    "falcon_h1": FALCON_H1,
    "nemotron_h": NEMOTRON_H,
    "jamba": JAMBA,
    "bamba": BAMBA,
    "granite_moe_hybrid": GRANITE_MOE_HYBRID,
    "internlm2": INTERNLM2,
    "internlm3": INTERNLM3,
    "gemma": GEMMA,
    "falcon": FALCON,
    "starcoder2": STARCODER2,
    "baichuan": BAICHUAN,
    "mpt": MPT,
    "bloom": BLOOM,
    "opt": OPT,
    "arcee": ARCEE,
    "apertus": APERTUS,
    "dbrx": DBRX,
    "arctic": ARCTIC,
    "mamba": MAMBA,
    "mamba2": MAMBA2,
    "falcon_mamba": FALCON_MAMBA,
    "zamba": ZAMBA,
    "zamba2": ZAMBA2,
    "recurrent_gemma": RECURRENT_GEMMA,
    "rwkv6": RWKV6,
    "qwen2_vl": QWEN2_VL,
    "qwen2_5_vl": QWEN2_5_VL,
    "qwen3_vl": QWEN3_VL,
    "mllama": MLLAMA,
    "pixtral": PIXTRAL,
    "mistral3": MISTRAL3,
    "siglip": SIGLIP,
    "siglip2": SIGLIP2,
    "dinov2": DINOV2,
    "bert": BERT,
    "nomic_bert": NOMIC_BERT,
    "modernbert": MODERNBERT,
    "roberta": ROBERTA,
    "xlm_roberta": XLM_ROBERTA,
    "deberta_v2": DEBERTA_V2,
    "bge_m3": BGE_M3,
    "mpnet": MPNET,
    "distilbert": DISTILBERT,
    "albert": ALBERT,
    "electra": ELECTRA,
    "t5": T5,
    "mt5": MT5,
    "umt5": UMT5,
    "byt5": BYT5,
    "t5gemma": T5GEMMA,
    "bart": BART,
    "mbart": MBART,
    "nllb": NLLB,
    "m2m_100": M2M_100,
    "marian": MARIAN,
    "qwen3_next": QWEN3_NEXT,
    "kimi_k2": KIMI_K2,
    "glm4_5": GLM4_5,
    "bailing_moe": BAILING_MOE,
    "step3": STEP3,
    "dots1": DOTS1,
    "grok": GROK,
    "cohere3": COHERE3,
    "kokoro": KOKORO,
    "orpheus": ORPHEUS,
    "chatterbox": CHATTERBOX,
    "bark": BARK,
    "f5_tts": F5_TTS,
    "phi": PHI,
    "phi2": PHI2,
    "plamo2": PLAMO2,
    "xverse": XVERSE,
    "persimmon": PERSIMMON,
    "codegen": CODEGEN,
    "granite_hybrid": GRANITE_HYBRID,
    "llava": LLAVA,
    "llava_next": LLAVA_NEXT,
    "internvl": INTERNVL,
    "smolvlm": SMOLVLM,
    "idefics3": IDEFICS3,
    "paligemma": PALIGEMMA,
    "gemma3n": GEMMA3N,
    "aya_vision": AYA_VISION,
    "molmo": MOLMO,
    "florence2": FLORENCE2,
    "janus": JANUS,
    "chameleon": CHAMELEON,
    "emu3": EMU3,
    "whisper": WHISPER,
    "wav2vec2": WAV2VEC2,
    "hubert": HUBERT,
    "parakeet": PARAKEET,
    "voxtral": VOXTRAL,
    "moshi": MOSHI,
    "qwen2_5_omni": QWEN2_5_OMNI,
    "qwen3_omni": QWEN3_OMNI,
    "yuan2": YUAN2,
    "telechat": TELECHAT,
    "map_neo": MAP_NEO,
    "muse_glimmer_text": MUSE_GLIMMER,
    "muse_glimmer": MUSE_GLIMMER_WHOLE,
}


def by_gguf(families: Mapping[str, Family]) -> dict[str, tuple[str, Family]]:
    """A GGUF's general.architecture: the model_type its config.json has, and its family. A family that is another's
    _replace() has that one's GGUF name until it says its own (gguf=None where it has none): two with one name would
    leave the later in this table and the earlier unreachable, so that is refused here and not left to be found."""
    table: dict[str, tuple[str, Family]] = {}
    for model_type, family in families.items():
        if family.gguf:
            if family.gguf in table:
                raise ValueError(f"{model_type} and {table[family.gguf][0]} are both the GGUF architecture {family.gguf}")
            table[family.gguf] = (model_type, family)
    return table


GGUF: dict[str, tuple[str, Family]] = by_gguf(FAMILIES)

# A form says its layout (FORM's "arch"), not its model: the family whose sources and prefix are the layout's
# (the first of a layout's families in the table)
LAYOUTS: dict[str, Family] = {family.arch: family for family in reversed(FAMILIES.values())}


def titles(families: Iterable[Family]) -> list[str]:
    """Their titles, each once, in their order: what a refusal names, and the page's list of what a repository may be of
    (T309: python_facts.py writes those of FAMILIES for the page, and tests/checks/docs-check.ts holds README's to them)."""
    return list(dict.fromkeys(family.title for family in families))


def named(families: Iterable[Family]) -> str:
    """Their titles as a refusal lists them: "A, B and C"."""
    *rest, last = titles(families)
    return f"{', '.join(rest)} and {last}" if rest else last


def lookup_family(model_type: Any, normalize_fn: Any) -> Family:
    """Resolve a family from a config model_type using a normalizer callable."""
    canonical = normalize_fn(model_type)
    return FAMILIES[canonical] if canonical is not None else LLAMA
