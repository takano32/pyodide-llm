# The families of models the converter takes (T359), by config.json's model_type: the one table the shared flow
# (convert/config.py, plan.py, gguf.py, conversion.py) looks a model up in. A new family is a record here (Family, in
# family.py) and nothing in those files: one that is a Llama but for a number or two is LLAMA._replace(...) in
# llama.py, as a Granite and a SmolLM3 are.
from __future__ import annotations

import difflib
import re
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

from engine.layout import layout_of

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
}

# T1586: Canonical Hugging Face `config.json` `architectures` class names -> `FAMILIES` model_type key.
KNOWN_ARCHITECTURES: dict[str, str] = {
    "LlamaForCausalLM": "llama",
    "MistralForCausalLM": "mistral",
    "GraniteForCausalLM": "granite",
    "SmolLM3ForCausalLM": "smollm3",
    "QWenLMHeadModel": "qwen",
    "Qwen2ForCausalLM": "qwen2",
    "Qwen3ForCausalLM": "qwen3",
    "Qwen3MoeForCausalLM": "qwen3_moe",
    "ErgoForCausalLM": "ergo",
    "MixtralForCausalLM": "mixtral",
    "Qwen3_5ForCausalLM": "qwen3_5_text",
    "Qwen3_5ForConditionalGeneration": "qwen3_5",
    "Qwen3_5MoeForCausalLM": "qwen3_5_moe_text",
    "Qwen3_5MoeForConditionalGeneration": "qwen3_5_moe",
    "Qwen4ExpForCausalLM": "qwen4exp_text",
    "Qwen4ExpForConditionalGeneration": "qwen4exp",
    "Qwen4MoeForCausalLM": "qwen4_moe_text",
    "Qwen4MoeForConditionalGeneration": "qwen4_moe",
    "Lfm2ForCausalLM": "lfm2",
    "Lfm3ForCausalLM": "lfm3",
    "Gemma2ForCausalLM": "gemma2",
    "Gemma3ForCausalLM": "gemma3_text",
    "Gemma3ForConditionalGeneration": "gemma3",
    "Gemma4ForCausalLM": "gemma4_text",
    "Gemma4ForConditionalGeneration": "gemma4",
    "Spark2_5ForCausalLM": "spark2_5",
    "Plamo3ForCausalLM": "plamo3",
    "BitNetForCausalLM": "bitnet",
    "Phi3ForCausalLM": "phi3",
    "StableLmForCausalLM": "stablelm",
    "GPT2LMHeadModel": "gpt2",
    "GPTNeoXForCausalLM": "gpt_neox",
    "DeepseekV2ForCausalLM": "deepseek_v2",
    "DeepseekV3ForCausalLM": "deepseek_v3",
    "Llama4ForCausalLM": "llama4_text",
    "Llama4ForConditionalGeneration": "llama4_text",
    "Rwkv7ForCausalLM": "rwkv7",
    "GptOssForCausalLM": "gpt_oss",
    "CohereForCausalLM": "cohere",
    "Cohere2ForCausalLM": "cohere2",
    "Glm4ForCausalLM": "glm4",
    "ChatGLMModel": "chatglm",
    "ChatGLMForConditionalGeneration": "chatglm",
    "Glm4MoeForCausalLM": "glm4_moe",
    "ExaoneForCausalLM": "exaone",
    "Exaone4ForCausalLM": "exaone4",
    "OlmoForCausalLM": "olmo",
    "Olmo2ForCausalLM": "olmo2",
    "Olmo3ForCausalLM": "olmo2",
    "OlmoeForCausalLM": "olmoe",
    "MoonlightForCausalLM": "moonlight",
    "KimiVLForConditionalGeneration": "kimi_vl",
    "Ernie4_5_ForCausalLM": "ernie4_5",
    "Ernie4_5_MoeForCausalLM": "ernie4_5_moe",
    "SeedOssForCausalLM": "seed_oss",
    "HunYuanDenseV1ForCausalLM": "hunyuan",
    "HunYuanMoEV1ForCausalLM": "hunyuan",
    "MiniMaxText01ForCausalLM": "minimax",
    "MiniMaxM1ForCausalLM": "minimax",
    "FalconH1ForCausalLM": "falcon_h1",
    "NemotronHForCausalLM": "nemotron_h",
    "JambaForCausalLM": "jamba",
    "BambaForCausalLM": "bamba",
    "GraniteMoeHybridForCausalLM": "granite_moe_hybrid",
    "InternLM2ForCausalLM": "internlm2",
    "InternLM3ForCausalLM": "internlm3",
    "GemmaForCausalLM": "gemma",
    "FalconForCausalLM": "falcon",
    "Starcoder2ForCausalLM": "starcoder2",
    "BaichuanForCausalLM": "baichuan",
    "MPTForCausalLM": "mpt",
    "BloomForCausalLM": "bloom",
    "OPTForCausalLM": "opt",
    "ArceeForCausalLM": "arcee",
    "ApertusForCausalLM": "apertus",
    "DbrxForCausalLM": "dbrx",
    "ArcticForCausalLM": "arctic",
    "MambaForCausalLM": "mamba",
    "Mamba2ForCausalLM": "mamba2",
    "FalconMambaForCausalLM": "falcon_mamba",
    "ZambaForCausalLM": "zamba",
    "Zamba2ForCausalLM": "zamba2",
    "RecurrentGemmaForCausalLM": "recurrent_gemma",
    "Rwkv6ForCausalLM": "rwkv6",
    "Qwen2VLForConditionalGeneration": "qwen2_vl",
    "Qwen2_5_VLForConditionalGeneration": "qwen2_5_vl",
    "Qwen3VLForConditionalGeneration": "qwen3_vl",
    "MllamaForConditionalGeneration": "mllama",
    "PixtralForConditionalGeneration": "pixtral",
    "Mistral3ForConditionalGeneration": "mistral3",
    "SiglipModel": "siglip",
    "SiglipVisionModel": "siglip",
    "Siglip2Model": "siglip2",
    "Siglip2VisionModel": "siglip2",
    "Dinov2Model": "dinov2",
    "Dinov2ForImageClassification": "dinov2",
    "Dinov2Backbone": "dinov2",
    "BertModel": "bert",
    "BertForMaskedLM": "bert",
    "BertForSequenceClassification": "bert",
    "NomicBertModel": "nomic_bert",
    "ModernBertModel": "modernbert",
    "ModernBertForMaskedLM": "modernbert",
    "RobertaModel": "roberta",
    "RobertaForMaskedLM": "roberta",
    "XLMRobertaModel": "xlm_roberta",
    "XLMRobertaForMaskedLM": "xlm_roberta",
    "DebertaV2Model": "deberta_v2",
    "DebertaV2ForSequenceClassification": "deberta_v2",
    "BgeM3Model": "bge_m3",
    "MPNetModel": "mpnet",
    "DistilBertModel": "distilbert",
    "DistilBertForSequenceClassification": "distilbert",
    "AlbertModel": "albert",
    "ElectraModel": "electra",
    "ElectraForPreTraining": "electra",
    "T5ForConditionalGeneration": "t5",
    "MT5ForConditionalGeneration": "mt5",
    "UMT5ForConditionalGeneration": "umt5",
    "T5GemmaForConditionalGeneration": "t5gemma",
    "BartForConditionalGeneration": "bart",
    "MBartForConditionalGeneration": "mbart",
    "M2M100ForConditionalGeneration": "m2m_100",
    "MarianMTModel": "marian",
    "Qwen3NextForCausalLM": "qwen3_next",
    "KimiK2ForCausalLM": "kimi_k2",
    "Glm4_5ForCausalLM": "glm4_5",
    "Glm4_5MoeForCausalLM": "glm4_5",
    "BailingMoeForCausalLM": "bailing_moe",
    "BailingMoeV2ForCausalLM": "bailing_moe",
    "Step3ForCausalLM": "step3",
    "Step3VLForConditionalGeneration": "step3",
    "Dots1ForCausalLM": "dots1",
    "Grok1ModelForCausalLM": "grok",
    "GrokForCausalLM": "grok",
    "Cohere3ForCausalLM": "cohere3",
    "KokoroForTTS": "kokoro",
    "KModel": "kokoro",
    "OrpheusForCausalLM": "orpheus",
    "OrpheusTTS": "orpheus",
    "ChatterboxForTTS": "chatterbox",
    "ChatterboxTTS": "chatterbox",
    "BarkModel": "bark",
    "BarkForConditionalGeneration": "bark",
    "F5TTSModel": "f5_tts",
    "F5TTS": "f5_tts",
    "PhiForCausalLM": "phi",
    "Phi2ForCausalLM": "phi2",
    "Plamo2ForCausalLM": "plamo2",
    "PlamoForCausalLM": "plamo2",
    "XverseForCausalLM": "xverse",
    "PersimmonForCausalLM": "persimmon",
    "CodeGenForCausalLM": "codegen",
    "GraniteHybridForCausalLM": "granite_hybrid",
    "LlavaForConditionalGeneration": "llava",
    "LlavaNextForConditionalGeneration": "llava_next",
    "LlavaOnevisionForConditionalGeneration": "llava_next",
    "InternVLChatModel": "internvl",
    "InternVLForConditionalGeneration": "internvl",
    "SmolVLMForConditionalGeneration": "smolvlm",
    "Idefics3ForConditionalGeneration": "idefics3",
    "PaliGemmaForConditionalGeneration": "paligemma",
    "Gemma3nForConditionalGeneration": "gemma3n",
    "AyaVisionForConditionalGeneration": "aya_vision",
    "MolmoForCausalLM": "molmo",
    "MolmoForConditionalGeneration": "molmo",
    "Florence2ForConditionalGeneration": "florence2",
    "MultiModalityCausalLM": "janus",
    "JanusForConditionalGeneration": "janus",
    "ChameleonForConditionalGeneration": "chameleon",
    "Emu3ForConditionalGeneration": "emu3",
    "Emu3ForCausalLM": "emu3",
    "WhisperForConditionalGeneration": "whisper",
    "WhisperModel": "whisper",
    "Wav2Vec2ForCTC": "wav2vec2",
    "Wav2Vec2Model": "wav2vec2",
    "Wav2Vec2ForSequenceClassification": "wav2vec2",
    "HubertForCTC": "hubert",
    "HubertModel": "hubert",
    "HubertForSequenceClassification": "hubert",
    "ParakeetForCTC": "parakeet",
    "ParakeetForTDT": "parakeet",
    "ParakeetModel": "parakeet",
    "VoxtralForConditionalGeneration": "voxtral",
    "VoxtralModel": "voxtral",
    "MoshiForConditionalGeneration": "moshi",
    "MoshiModel": "moshi",
    "Qwen2_5OmniForConditionalGeneration": "qwen2_5_omni",
    "Qwen2_5OmniModel": "qwen2_5_omni",
    "Qwen2_5OmniThinkerForConditionalGeneration": "qwen2_5_omni",
    "Qwen3OmniMoeForConditionalGeneration": "qwen3_omni",
    "Qwen3OmniForConditionalGeneration": "qwen3_omni",
    "Qwen3OmniModel": "qwen3_omni",
    # Regional & domain-specific compatible architecture aliases (T3124)
    "SolarForCausalLM": "llama",
    "AyaForCausalLM": "cohere",
    "Aya23ForCausalLM": "cohere",
    "AyaExpanseForCausalLM": "cohere2",
    "MegrezForCausalLM": "llama",
    "SkyworkForCausalLM": "llama",
    "BlueLMForCausalLM": "llama",
    "OrionForCausalLM": "llama",
    "AquilaForCausalLM": "llama",
    "YuanForCausalLM": "yuan2",
    "TelechatForCausalLM": "telechat",
    "TeleChat2ForCausalLM": "telechat",
    "MapNeoForCausalLM": "map_neo",
}

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_HF_ARCH_SUFFIXES: tuple[str, ...] = (
    "forconditionalgeneration",
    "forsequenceclassification",
    "forquestionanswering",
    "fortokenclassification",
    "formaskedlm",
    "forcausallm",
    "lmheadmodel",
    "model",
)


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


GGUF = by_gguf(FAMILIES)

# T3058: Keys under which composite multimodal config.json files nest the text backbone configuration.
TEXT_CONFIG_KEYS: tuple[str, ...] = ("text_config", "llm_config", "language_config", "lfm")

# T3058: Top-level fields inherited into an unwrapped text backbone config when omitted there.
_MULTIMODAL_INHERITED_KEYS: tuple[str, ...] = (
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "tie_word_embeddings",
)

# T3137.1.1: Explicit Hugging Face config.json model_type aliases that do not match a
# FAMILIES key by case/hyphen normalization alone -> canonical FAMILIES key.
MODEL_TYPE_ALIASES: dict[str, str] = {
    "glm": "glm4",
    "internvl_chat": "internvl",
    "deberta_v3": "deberta_v2",
    "yuan": "yuan2",
    "telechat2": "telechat",
}


def normalize_model_type(model_type: Any) -> str | None:
    """T3137.1.1: Normalize a Hugging Face config.json `model_type` to its canonical `FAMILIES` key.

    Resolves exact matches, whitespace/case/hyphen mismatches (e.g. `'XLM-RoBERTa'` -> `'xlm_roberta'`,
    `'deberta-v2'` -> `'deberta_v2'`), and explicit HF aliases (e.g. `'glm'` -> `'glm4'`,
    `'internvl_chat'` -> `'internvl'`). Returns `None` for unknown or non-string values.
    """
    if not isinstance(model_type, str):
        return None
    if model_type in FAMILIES:
        return model_type
    cleaned = model_type.strip().lower()
    if not cleaned:
        return None
    if cleaned in FAMILIES:
        return cleaned
    underscored = cleaned.replace("-", "_")
    if underscored in FAMILIES:
        return underscored
    aliased = MODEL_TYPE_ALIASES.get(underscored)
    if aliased is not None and aliased in FAMILIES:
        return aliased
    return None


# T3058: Composite multimodal HF model_type -> canonical text backbone model_type in FAMILIES.
MULTIMODAL_MODEL_TYPE_ALIASES: dict[str, str] = {
    "lfm2_vl": "lfm2",
    "lfm2_audio": "lfm2",
    "lfm2_omni": "lfm2",
    "lfm3_vl": "lfm3",
    "lfm3_audio": "lfm3",
    "lfm3_omni": "lfm3",
    "granite_vision": "granite",
    "phi4_multimodal": "phi3",
    "phi4mm": "phi3",
    "qwen2_vl": "qwen2",
    "qwen2_5_vl": "qwen2",
    "qwen3_vl": "qwen3",
    "qwen3_vl_moe": "qwen3_moe",
    "llama4": "llama4_text",
    "mllama": "llama",
    "pixtral": "llama",
    "mistral3": "llama",
    "llava": "llama",
    "llava_next": "llama",
    "internvl": "qwen2",
    "smolvlm": "llama",
    "idefics3": "llama",
    "paligemma": "gemma",
    "gemma3n": "gemma3_text",
    "aya_vision": "cohere2",
    "molmo": "olmo",
    "florence2": "bart",
    "janus": "llama",
    "chameleon": "llama",
    "emu3": "llama",
}


def _multimodal_alias_target(model_type: Any) -> str | None:
    if not isinstance(model_type, str):
        return None
    if model_type in MULTIMODAL_MODEL_TYPE_ALIASES:
        return MULTIMODAL_MODEL_TYPE_ALIASES[model_type]
    cleaned = model_type.strip().lower().replace("-", "_")
    if cleaned in MULTIMODAL_MODEL_TYPE_ALIASES:
        return MULTIMODAL_MODEL_TYPE_ALIASES[cleaned]
    aliased = MODEL_TYPE_ALIASES.get(cleaned)
    if aliased is not None and aliased in MULTIMODAL_MODEL_TYPE_ALIASES:
        return MULTIMODAL_MODEL_TYPE_ALIASES[aliased]
    return None


def is_multimodal_config(config: Mapping[str, Any]) -> bool:
    """T3058: Return True if config.json looks like a composite multimodal wrapper config."""
    if not isinstance(config, Mapping):
        return False
    mtype = config.get("model_type")
    if _multimodal_alias_target(mtype) is not None:
        return True
    return any(isinstance(config.get(key), Mapping) for key in TEXT_CONFIG_KEYS)


def unwrap_text_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """T3058: Extract the text backbone configuration from a composite multimodal config.json.

    Checks `text_config`, `llm_config`, `language_config`, and `lfm` (Liquid AI audio configs).
    Inherits top-level token IDs / `tie_word_embeddings` only when absent in the nested config,
    and maps composite `model_type` names (e.g. `lfm2_vl`, `lfm3_omni`, `qwen2_5_vl`) to their
    text backbone `model_type` in `FAMILIES`.
    """
    if not isinstance(config, Mapping):
        return dict(config) if isinstance(config, dict) else config  # type: ignore[return-value]
    raw_model_type = config.get("model_type")
    raw_mm_target = _multimodal_alias_target(raw_model_type)
    nested: Mapping[str, Any] | None = None
    for key in TEXT_CONFIG_KEYS:
        candidate = config.get(key)
        if isinstance(candidate, Mapping):
            nested = candidate
            break
    if nested is None:
        if raw_mm_target is not None:
            return {**config, "model_type": raw_mm_target}
        return config if isinstance(config, dict) else dict(config)
    merged: dict[str, Any] = dict(nested)
    for inherited in _MULTIMODAL_INHERITED_KEYS:
        if inherited in config and inherited not in merged:
            merged[inherited] = config[inherited]
    nested_type = merged.get("model_type")
    nested_mm_target = _multimodal_alias_target(nested_type)
    if nested_mm_target is not None:
        merged["model_type"] = nested_mm_target
    elif isinstance(nested_type, str) and nested_type.strip():
        canonical_nested = normalize_model_type(nested_type)
        if canonical_nested is not None:
            merged["model_type"] = canonical_nested
    else:
        if raw_mm_target is not None:
            merged["model_type"] = raw_mm_target
        else:
            canonical_raw = normalize_model_type(raw_model_type)
            if canonical_raw is not None:
                merged["model_type"] = canonical_raw
    return merged


# T1148: Community fine-tune / derivative GGUF general.architecture aliases -> canonical GGUF key
GGUF_ARCH_ALIASES: dict[str, str] = {
    # Llama family derivatives
    "llama2": "llama",
    "llama3": "llama",
    "llama-3": "llama",
    "llama3.1": "llama",
    "llama3.2": "llama",
    "codellama": "llama",
    "tinyllama": "llama",
    "vicuna": "llama",
    "alpaca": "llama",
    "solar": "llama",
    "yi": "llama",
    "mistral": "llama",
    "mistral3": "llama",
    "smollm": "llama",
    "smollm2": "llama",
    # Qwen family derivatives
    "qwen2.5": "qwen2",
    "qwen2_5": "qwen2",
    "qwen25": "qwen2",
    "qwen3_text": "qwen3",
    "qwen3_moe": "qwen3moe",
    "qwen3_5": "qwen35",
    "qwen3_5_text": "qwen35",
    "qwen3.5": "qwen35",
    "qwen3_5_moe": "qwen35moe",
    "qwen3.5_moe": "qwen35moe",
    "qwen4": "qwen4exp",
    "qwen4_moe": "qwen4exp",
    "qwen4_moe_text": "qwen4exp",
    # Gemma family derivatives
    "gemma-2": "gemma2",
    "gemma-3": "gemma3",
    "gemma3_text": "gemma3",
    "gemma-4": "gemma4",
    "gemma4_text": "gemma4",
    "gemma4_unified": "gemma4",
    # Other supported families
    "lfm2.5": "lfm2",
    "lfm2_5": "lfm2",
    "lfm-2": "lfm2",
    "lfm-3": "lfm3",
    "granite3": "granite",
    "granite-3": "granite",
    "gpt-2": "gpt2",
    "gpt_neox": "gptneox",
    "pythia": "gptneox",
    "deepseek_v2": "deepseek2",
    "deepseek-v2": "deepseek2",
    "deepseek_v3": "deepseek2",
    "deepseek-v3": "deepseek2",
    "deepseek-r1": "deepseek2",
    "deepseek_r1": "deepseek2",
    "deepseek-v3.2": "deepseek2",
    "deepseek_v3_2": "deepseek2",
    "stable-lm": "stablelm",
    "stablelm2": "stablelm",
    "plamo-3": "plamo3",
    "phi-3": "phi3",
    "phi4": "phi3",
    "phi-4": "phi3",
    "gpt_oss": "gpt-oss",
    "gptoss": "gpt-oss",
    "command_r": "command-r",
    "commandr": "command-r",
    "cohere": "command-r",
    "command-a": "cohere2",
    "command_a": "cohere2",
    "command-r7b": "cohere2",
    "chatglm": "glm4",
    "glm-4": "glm4",
    "glm4_moe": "glm4moe",
    "glm-4-moe": "glm4moe",
    "glm4.5": "glm4moe",
    "exaone3": "exaone",
    "exaone3.5": "exaone",
    "exaone-3.5": "exaone",
    "exaone-4": "exaone4",
    "exaone4.0": "exaone4",
    "olmo1": "olmo",
    "olmo-2": "olmo2",
    "olmo3": "olmo2",
    "olmo-3": "olmo2",
    "olmoe-1b-7b": "olmoe",
    "kimi": "moonlight",
    "kimi_vl": "moonlight",
    "kimi-vl": "moonlight",
    "ernie4.5": "ernie4_5",
    "ernie-4.5": "ernie4_5",
    "ernie4_5_moe": "ernie4_5-moe",
    "ernie4.5-moe": "ernie4_5-moe",
    "ernie-4.5-moe": "ernie4_5-moe",
    "seed-oss": "seed_oss",
    "hunyuan-moe": "hunyuan",
    "hunyuan-dense": "hunyuan",
    "hunyuan_v1": "hunyuan",
    "minimax-01": "minimax",
    "minimax_01": "minimax",
    "minimax-m1": "minimax",
    "minimax_m1": "minimax",
    "falcon-h1": "falcon_h1",
    "nemotron-h": "nemotron_h",
    "granite_moe_hybrid": "granitemoehybrid",
    "granite-4-hybrid": "granitemoehybrid",
    "bitnet-b1.58": "bitnet",
    "bitnet_b158": "bitnet",
    "gemma4_unified_text": "gemma4",
    "internlm-2": "internlm2",
    "internlm2.5": "internlm2",
    "internlm-2.5": "internlm2",
    "internlm3": "llama",
    "internlm-3": "llama",
    "gemma1": "gemma",
    "gemma-1": "gemma",
    "gemma-v1": "gemma",
    "falcon-7b": "falcon",
    "falcon-40b": "falcon",
    "falcon-180b": "falcon",
    "starcoder-2": "starcoder2",
    "baichuan2": "baichuan",
    "baichuan-2": "baichuan",
    "bloomz": "bloom",
    "arcee-ai": "arcee",
    "snowflake-arctic": "arctic",
    "mamba-1": "mamba",
    "mamba1": "mamba",
    "mamba-2": "mamba2",
    "falcon-mamba": "falcon_mamba",
    "falconmamba": "falcon_mamba",
    "zamba-1": "zamba",
    "zamba-2": "zamba2",
    "recurrent-gemma": "recurrent_gemma",
    "recurrentgemma": "recurrent_gemma",
    "griffin": "recurrent_gemma",
    "rwkv-6": "rwkv6",
    "rwkv6qwen2": "rwkv6",
    "finch": "rwkv6",
    # VLM / multimodal derivatives (T3102)
    "qwen2_vl": "qwen2",
    "qwen2-vl": "qwen2",
    "qwen2_5_vl": "qwen2",
    "qwen2.5_vl": "qwen2",
    "qwen2.5-vl": "qwen2",
    "qwen3_vl": "qwen3",
    "qwen3-vl": "qwen3",
    "mllama": "llama",
    "pixtral": "llama",
    # Standalone vision encoder families (T3104)
    "siglip_vision_model": "siglip",
    "siglip-vision": "siglip",
    "siglip2_vision_model": "siglip2",
    "siglip-2": "siglip2",
    "siglip2-vision": "siglip2",
    "dino-v2": "dinov2",
    "dino_v2": "dinov2",
    # Bidirectional encoder families (T3108)
    "nomic_bert": "nomic-bert",
    "xlm_roberta": "xlm-roberta",
    "xlmroberta": "xlm-roberta",
    "deberta_v2": "deberta-v2",
    "deberta-v3": "deberta-v2",
    "deberta_v3": "deberta-v2",
    "bge_m3": "bge-m3",
    "bgem3": "bge-m3",
    "modern-bert": "modernbert",
    "distil-bert": "distilbert",
    # Seq2Seq (Encoder-Decoder) aliases
    "flan-t5": "t5",
    "flan_t5": "t5",
    "t5-v1.1": "t5",
    "t5encoder": "t5",
    "m-t5": "mt5",
    "um-t5": "umt5",
    "by-t5": "byt5",
    "t5-gemma": "t5gemma",
    "m-bart": "mbart",
    "nllb-200": "nllb",
    "nllb200": "nllb",
    "m2m100": "m2m_100",
    "m2m-100": "m2m_100",
    "opus-mt": "marian",
    "qwen3-next": "qwen3next",
    "qwen3_next": "qwen3next",
    "qwen3.next": "qwen3next",
    "kimi-k2": "kimi_k2",
    "kimi2": "kimi_k2",
    "glm-4.5": "glm4_5",
    "glm45": "glm4_5",
    "glm4_5": "glm4_5",
    "bailing_moe": "bailingmoe",
    "bailing-moe": "bailingmoe",
    "bailing_moe_v2": "bailingmoe",
    "bailingmoe2": "bailingmoe",
    "ling": "bailingmoe",
    "step-3": "step3",
    "step3_vl": "step3",
    "dots.llm1": "dots1",
    "dots-1": "dots1",
    "dots_1": "dots1",
    "grok-1": "grok",
    "grok1": "grok",
    "grok-2": "grok",
    "grok2": "grok",
    "cohere-3": "cohere3",
    "command-a-v2": "cohere3",
    # TTS model families (T3107)
    "kokoro-82m": "kokoro",
    "kokoro_82m": "kokoro",
    "orpheus-tts": "orpheus",
    "orpheus_tts": "orpheus",
    "chatterbox-tts": "chatterbox",
    "chatterbox_tts": "chatterbox",
    "suno-bark": "bark",
    "f5-tts": "f5_tts",
    "f5tts": "f5_tts",
    # Additional classic, multilingual, code, and hybrid families (T3101)
    "phi-1": "phi",
    "phi1": "phi",
    "phi-1.5": "phi",
    "phi1.5": "phi",
    "phi1_5": "phi",
    "phi-2": "phi2",
    "phi_2": "phi2",
    "plamo-2": "plamo2",
    "plamo_2": "plamo2",
    "xverse-7b": "xverse",
    "xverse-13b": "xverse",
    "xverse-65b": "xverse",
    "persimmon-8b": "persimmon",
    "adept-persimmon": "persimmon",
    "codegen2": "codegen",
    "codegen-2": "codegen",
    "codegen25": "codegen",
    "codegen-2.5": "codegen",
    "granite_hybrid": "granitehybrid",
    "granite-hybrid": "granitehybrid",
    "granite-4-tiny": "granitehybrid",
    # Open VLM & Any-to-Any families (T3103)
    "llava": "llama",
    "llava-1.5": "llama",
    "llava_1_5": "llama",
    "llava_next": "llama",
    "llava-next": "llama",
    "llava-1.6": "llama",
    "llava_onevision": "llama",
    "llava-onevision": "llama",
    "internvl": "qwen2",
    "internvl2": "qwen2",
    "internvl2.5": "qwen2",
    "internvl3": "qwen2",
    "internvl_chat": "qwen2",
    "smolvlm": "llama",
    "smolvlm2": "llama",
    "idefics3": "llama",
    "idefics-3": "llama",
    "paligemma": "gemma",
    "paligemma2": "gemma",
    "paligemma-2": "gemma",
    "gemma3n": "gemma3",
    "gemma-3n": "gemma3",
    "gemma3n_text": "gemma3",
    "aya_vision": "cohere2",
    "aya-vision": "cohere2",
    "molmo": "olmo",
    "molmo-7b": "olmo",
    "molmo-72b": "olmo",
    "florence2": "bart",
    "florence-2": "bart",
    "florence_2": "bart",
    "janus": "llama",
    "janus-pro": "llama",
    "janus_pro": "llama",
    "chameleon": "llama",
    "chameleon-7b": "llama",
    "emu3": "llama",
    "emu-3": "llama",
    # Audio / ASR / Speech-LLM / Omni model families (T3106)
    "whisper-v3": "whisper",
    "whisper-turbo": "whisper",
    "openai-whisper": "whisper",
    "moonshine": "whisper",
    "wav2vec-2": "wav2vec2",
    "wav2vec2-ctc": "wav2vec2",
    "hubert-ctc": "hubert",
    "parakeet-tdt": "parakeet",
    "parakeet-ctc": "parakeet",
    "fastconformer": "parakeet",
    "voxtral-mini": "voxtral",
    "voxtral-small": "voxtral",
    "kyutai-moshi": "moshi",
    "moshi-7b": "moshi",
    "qwen2.5-omni": "qwen2_5_omni",
    "qwen2.5_omni": "qwen2_5_omni",
    "qwen25-omni": "qwen2_5_omni",
    "qwen3-omni": "qwen3_omni",
    "qwen3_omni_moe": "qwen3_omni",
    "qwen3-omni-moe": "qwen3_omni",
    # Regional & domain-specific compatible GGUF aliases (T3124; "solar" -> "llama" already above)
    "solar-10.7b": "llama",
    "solar-mini": "llama",
    "aya": "command-r",
    "aya-23": "command-r",
    "aya_23": "command-r",
    "aya23": "command-r",
    "aya-expanse": "cohere2",
    "aya_expanse": "cohere2",
    "megrez": "llama",
    "megrez-3b": "llama",
    "skywork": "llama",
    "skywork-13b": "llama",
    "bluelm": "llama",
    "blue_lm": "llama",
    "blue-lm": "llama",
    "orion": "llama",
    "orion-14b": "llama",
    "aquila": "llama",
    "aquila2": "llama",
    "aquila-2": "llama",
    "yuan": "yuan2",
    "telechat2": "telechat",
    "map-neo": "map_neo",
}

# T3061: Explicit GGUF delegation rules for wrapper/renamed model_types (`gguf=None` in FAMILIES)
# mapping each wrapper/alias model_type to its canonical text backbone model_type in FAMILIES.
GGUF_DELEGATES: dict[str, str] = {
    "mistral": "llama",
    "chatglm": "glm4",
    "gemma3": "gemma3_text",
    "gemma4": "gemma4_text",
    "gemma4_unified": "gemma4_text",
    "gemma4_unified_text": "gemma4_text",
    "qwen3_5": "qwen3_5_text",
    "qwen3_5_moe": "qwen3_5_moe_text",
    "qwen4exp": "qwen4exp_text",
    "qwen4_moe": "qwen4exp_text",
    "qwen4_moe_text": "qwen4exp_text",
    "deepseek_v3": "deepseek_v2",
    "kimi_vl": "moonlight",
    "internlm3": "llama",
    "qwen2_vl": "qwen2",
    "qwen2_5_vl": "qwen2",
    "qwen3_vl": "qwen3",
    "mllama": "llama",
    "pixtral": "llama",
    "mistral3": "llama",
    "llava": "llama",
    "llava_next": "llama",
    "internvl": "qwen2",
    "smolvlm": "llama",
    "idefics3": "llama",
    "paligemma": "gemma",
    "gemma3n": "gemma3_text",
    "aya_vision": "cohere2",
    "molmo": "olmo",
    "florence2": "bart",
    "janus": "llama",
    "chameleon": "llama",
    "emu3": "llama",
}


def gguf_delegate_of(model_type: str | None) -> str | None:
    """Return the canonical text backbone model_type for a GGUF-delegated wrapper/alias, or None."""
    if not isinstance(model_type, str):
        return None
    return GGUF_DELEGATES.get(model_type)


class ArchitectureSuggestion(NamedTuple):
    """T1586: Approximate or exact family match for a Hugging Face `architectures` or `model_type` string."""

    query: str
    model_type: str
    family_title: str
    matched_name: str
    confidence: float
    match_kind: str  # "exact" | "normalized" | "prefix" | "fuzzy"


def _normalize_token(name: str) -> str:
    return _NON_ALNUM_RE.sub("", name.lower())


def _strip_hf_suffix(normalized: str) -> tuple[str, bool]:
    for suffix in _HF_ARCH_SUFFIXES:
        if normalized.endswith(suffix) and len(normalized) > len(suffix):
            return normalized[: -len(suffix)], True
    return normalized, False


def _alias_model_type_table() -> dict[str, str]:
    table: dict[str, str] = {}
    for alias, gguf_key in GGUF_ARCH_ALIASES.items():
        resolved = GGUF.get(gguf_key)
        if resolved is not None:
            table[_normalize_token(alias)] = resolved[0]
    return table


def _canonical_arch_for_model_type(model_type: str) -> str:
    for arch_name, mtype in KNOWN_ARCHITECTURES.items():
        if mtype == model_type:
            return arch_name
    return model_type


def suggest_family_for_architecture(
    arch: str,
    *,
    limit: int = 3,
    cutoff: float = 0.65,
) -> list[ArchitectureSuggestion]:
    """T1586: Suggest the closest supported model families for an `architectures` or `model_type` string.

    Checks exact matches, normalized/suffix-stripped matches, prefix/variant-suffix matches, and
    fuzzy similarity (`difflib.SequenceMatcher`) against known Hugging Face `architectures`,
    `FAMILIES` keys, and `GGUF_ARCH_ALIASES`.
    """
    if not isinstance(arch, str) or limit <= 0:
        return []
    cleaned = arch.strip()
    if not cleaned:
        return []

    best: dict[str, ArchitectureSuggestion] = {}

    def _record(model_type: str, matched_name: str, confidence: float, match_kind: str) -> None:
        family = FAMILIES.get(model_type)
        if family is None:
            return
        candidate = ArchitectureSuggestion(
            query=cleaned,
            model_type=model_type,
            family_title=family.title,
            matched_name=matched_name,
            confidence=round(confidence, 4),
            match_kind=match_kind,
        )
        priority = {"exact": 4, "normalized": 3, "prefix": 2, "fuzzy": 1}
        prev = best.get(model_type)
        if prev is None or (priority[candidate.match_kind], candidate.confidence) > (
            priority[prev.match_kind],
            prev.confidence,
        ):
            best[model_type] = candidate

    # 1. Exact matches (canonical HF architecture, model_type, or GGUF alias)
    if cleaned in KNOWN_ARCHITECTURES:
        _record(KNOWN_ARCHITECTURES[cleaned], cleaned, 1.0, "exact")
    elif cleaned in FAMILIES:
        _record(cleaned, _canonical_arch_for_model_type(cleaned), 1.0, "exact")
    elif cleaned.lower() in FAMILIES:
        mtype = cleaned.lower()
        _record(mtype, _canonical_arch_for_model_type(mtype), 1.0, "exact")

    norm_query = _normalize_token(cleaned)
    if not norm_query:
        return []
    stem_query, query_had_suffix = _strip_hf_suffix(norm_query)
    aliases = _alias_model_type_table()

    # 2. Normalized & stem matches
    for arch_name, mtype in KNOWN_ARCHITECTURES.items():
        norm_arch = _normalize_token(arch_name)
        if norm_query == norm_arch:
            _record(mtype, arch_name, 0.98, "normalized")
        else:
            arch_stem, _ = _strip_hf_suffix(norm_arch)
            if stem_query == arch_stem and len(stem_query) >= 2:
                _record(mtype, arch_name, 0.94, "normalized")

    for mtype in FAMILIES:
        norm_mtype = _normalize_token(mtype)
        if norm_query == norm_mtype or (stem_query == norm_mtype and len(stem_query) >= 2):
            _record(mtype, _canonical_arch_for_model_type(mtype), 0.95, "normalized")

    if norm_query in aliases:
        mtype = aliases[norm_query]
        _record(mtype, _canonical_arch_for_model_type(mtype), 0.79, "prefix")
    if stem_query in aliases:
        mtype = aliases[stem_query]
        _record(mtype, _canonical_arch_for_model_type(mtype), 0.78, "prefix")

    # 3. Prefix / variant-suffix matches (e.g. LlamaForCausalLMv2, Qwen3ForCausalLMCustom, Mistral3ForCausalLM)
    for arch_name, mtype in KNOWN_ARCHITECTURES.items():
        norm_arch = _normalize_token(arch_name)
        if norm_query.startswith(norm_arch) and len(norm_query) > len(norm_arch):
            score = 0.85 + 0.05 * (len(norm_arch) / len(norm_query))
            _record(mtype, arch_name, score, "prefix")

    for mtype in FAMILIES:
        norm_mtype = _normalize_token(mtype)
        if len(norm_mtype) >= 3 and stem_query.startswith(norm_mtype) and len(stem_query) > len(norm_mtype):
            score = 0.80 + 0.08 * (len(norm_mtype) / len(stem_query))
            _record(mtype, _canonical_arch_for_model_type(mtype), score, "prefix")

    for alias_norm, mtype in aliases.items():
        if len(alias_norm) >= 3 and stem_query.startswith(alias_norm) and len(stem_query) > len(alias_norm):
            score = 0.78 + 0.08 * (len(alias_norm) / len(stem_query))
            _record(mtype, _canonical_arch_for_model_type(mtype), score, "prefix")

    # 4. Fuzzy matching (comparing stems when HF class suffixes are present to avoid false positives from "ForCausalLM")
    arch_candidates: list[tuple[str, str, str, str]] = []
    for arch_name, mtype in KNOWN_ARCHITECTURES.items():
        norm_arch = _normalize_token(arch_name)
        arch_stem, _ = _strip_hf_suffix(norm_arch)
        arch_candidates.append((arch_name, mtype, norm_arch, arch_stem))

    for arch_name, mtype, norm_arch, arch_stem in arch_candidates:
        full_ratio = difflib.SequenceMatcher(None, norm_query, norm_arch).ratio()
        stem_ratio = difflib.SequenceMatcher(None, stem_query, arch_stem).ratio()
        if query_had_suffix:
            # Require the model-name stem itself to match closely so unrelated *ForCausalLM names do not falsely match
            if stem_ratio >= cutoff:
                _record(mtype, arch_name, 0.5 * full_ratio + 0.5 * stem_ratio, "fuzzy")
        else:
            effective = max(full_ratio, stem_ratio)
            if effective >= cutoff and (stem_ratio >= cutoff or full_ratio >= max(cutoff, 0.8)):
                _record(mtype, arch_name, effective, "fuzzy")

    for mtype in FAMILIES:
        norm_mtype = _normalize_token(mtype)
        ratio = difflib.SequenceMatcher(None, stem_query, norm_mtype).ratio()
        if ratio >= cutoff:
            _record(mtype, _canonical_arch_for_model_type(mtype), ratio, "fuzzy")

    priority = {"exact": 4, "normalized": 3, "prefix": 2, "fuzzy": 1}
    ranked = sorted(best.values(), key=lambda item: (-priority[item.match_kind], -item.confidence, item.model_type))
    return ranked[:limit]


def extract_architectures(config: Mapping[str, Any]) -> tuple[list[str], str | None]:
    """T1586: Extract valid non-empty strings from `config['architectures']` and return any format warning."""
    if "architectures" not in config or config["architectures"] is None:
        return [], None
    raw = config["architectures"]
    if not isinstance(raw, (list, tuple)):
        return [], f"config.json 'architectures' must be a list of strings (got {type(raw).__name__})"
    if len(raw) == 0:
        return [], "config.json 'architectures' is an empty list"

    valid: list[str] = []
    malformed_count = 0
    for item in raw:
        if isinstance(item, str) and item.strip():
            valid.append(item.strip())
        else:
            malformed_count += 1

    if not valid:
        return [], "config.json 'architectures' contains no valid non-empty strings"
    if malformed_count:
        return valid, f"config.json 'architectures' contains {malformed_count} malformed/empty entry(ies)"
    return valid, None


def format_unknown_architecture_warning(config: Mapping[str, Any], *, limit: int = 3) -> str | None:
    """T1586: Build an explicit, actionable warning for unknown or malformed `config['architectures']`.

    Returns `None` when `architectures` is absent/None or all listed architectures are exact known entries.
    """
    arches, format_issue = extract_architectures(config)
    unknown_parts: list[str] = []
    for arch in arches:
        if arch in KNOWN_ARCHITECTURES:
            continue
        suggestions = suggest_family_for_architecture(arch, limit=limit)
        if suggestions:
            hints = ", ".join(
                f"'{s.matched_name}' (model_type='{s.model_type}', family='{s.family_title}')"
                for s in suggestions
            )
            unknown_parts.append(f"unknown architecture {arch!r}; closest supported match(es): {hints}")
        else:
            unknown_parts.append(
                f"unknown architecture {arch!r}; no close supported family match found"
            )

    parts: list[str] = []
    if format_issue:
        parts.append(format_issue)
    parts.extend(unknown_parts)
    if not parts:
        return None
    return "; ".join(parts)


def resolve_gguf_arch(arch: str | None) -> str | None:
    """Resolve a GGUF `general.architecture` string (including community aliases and delegated wrappers) to a canonical `GGUF` key."""
    if not isinstance(arch, str):
        return None
    cleaned = arch.strip()
    if not cleaned:
        return None
    if cleaned in GGUF:
        return cleaned
    lowered = cleaned.lower()
    if lowered in GGUF:
        return lowered
    mapped = GGUF_ARCH_ALIASES.get(lowered)
    if mapped in GGUF:
        return mapped
    for candidate in (lowered, lowered.replace("-", "_")):
        target = GGUF_DELEGATES.get(candidate)
        if target is not None:
            target_gguf = FAMILIES[target].gguf
            if target_gguf in GGUF:
                return target_gguf
    return None


def resolve_gguf_family(name: str | None) -> tuple[str, str, Family] | None:
    """T3137.2.2: Resolve any `FAMILIES` model_type (direct or delegated) or GGUF architecture string to `(gguf_arch, model_type, Family)`."""
    if not isinstance(name, str):
        return None
    cleaned = name.strip()
    if not cleaned:
        return None
    canonical = resolve_gguf_arch(cleaned)
    if canonical is not None and canonical in GGUF:
        target_model_type, target_family = GGUF[canonical]
        return canonical, target_model_type, target_family
    normalized = normalize_model_type(cleaned)
    if normalized is not None:
        fam = FAMILIES[normalized]
        if fam.gguf in GGUF:
            return fam.gguf, normalized, fam
        target = GGUF_DELEGATES.get(normalized)
        if target is not None:
            target_fam = FAMILIES[target]
            if target_fam.gguf in GGUF:
                return target_fam.gguf, target, target_fam
    return None


# A form says its layout (FORM's "arch"), not its model: the family whose sources and prefix are the layout's
# (the first of a layout's families in the table)
LAYOUTS = {family.arch: family for family in reversed(FAMILIES.values())}


def family_of(config: Mapping[str, Any]) -> Family:
    """The family of a config.json, by its model_type. One of no family the converter knows is read as a Llama here
    (as its layout and the forward pass read an unknown arch) and refused by check_config()."""
    canonical = normalize_model_type(config.get("model_type"))
    return FAMILIES[canonical] if canonical is not None else LLAMA


def of_layout(arch: str) -> Family:
    """The family that stands for a layout, for what is asked of a form alone (conversion_plan(), name_prefix()). T393:
    a name that is no layout's is refused in the engine's words (layout_of()), as every other way in refuses it, not
    read as a Llama."""
    layout_of(arch)
    return LAYOUTS[arch] if arch in LAYOUTS else FAMILIES[arch]


def titles(families: Iterable[Family]) -> list[str]:
    """Their titles, each once, in their order: what a refusal names, and the page's list of what a repository may be of
    (T309: python_facts.py writes those of FAMILIES for the page, and tests/checks/docs-check.ts holds README's to them)."""
    return list(dict.fromkeys(family.title for family in families))


def named(families: Iterable[Family]) -> str:
    """Their titles as a refusal lists them: "A, B and C"."""
    *rest, last = titles(families)
    return f"{', '.join(rest)} and {last}" if rest else last
