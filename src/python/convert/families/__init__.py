# The families of models the converter takes (T359), by config.json's model_type: the one table the shared flow
# (convert/config.py, plan.py, gguf.py, conversion.py) looks a model up in. A new family is a record here (Family, in
# family.py) and nothing in those files: one that is a Llama but for a number or two is LLAMA._replace(...) in
# llama.py, as a Granite and a SmolLM3 are.
from engine.layout import layout_of

from convert.families.bitnet import BITNET
from convert.families.deepseek_mla import DEEPSEEK_MLA
from convert.families.ergo import ERGO
from convert.families.gemma2 import GEMMA2
from convert.families.gemma3 import GEMMA3, GEMMA3_WHOLE
from convert.families.gemma4 import GEMMA4, GEMMA4_WHOLE
from convert.families.gpt2 import GPT2, NEOX
from convert.families.lfm2 import LFM2
from convert.families.lfm3 import LFM3
from convert.families.llama import GRANITE, LLAMA, MISTRAL, QWEN2, QWEN3, SMOLLM3
from convert.families.llama4 import LLAMA4
from convert.families.moe import MIXTRAL, QWEN3_MOE, QWEN35_MOE, QWEN35_MOE_WHOLE
from convert.families.phi3 import PHI3
from convert.families.plamo3 import PLAMO3
from convert.families.qwen1 import QWEN1
from convert.families.qwen4 import QWEN4EXP, QWEN4EXP_WHOLE
from convert.families.qwen35 import QWEN35, QWEN35_WHOLE
from convert.families.rwkv7 import RWKV7
from convert.families.spark import SPARK
from convert.families.stablelm import STABLELM

# (in the order the refusals name them)
FAMILIES = {"llama": LLAMA, "mistral": MISTRAL, "granite": GRANITE, "smollm3": SMOLLM3, "qwen": QWEN1, "qwen2": QWEN2, "qwen3": QWEN3, "qwen3_moe": QWEN3_MOE, "ergo": ERGO, "mixtral": MIXTRAL,
            "qwen3_5_text": QWEN35, "qwen3_5": QWEN35_WHOLE, "qwen3_5_moe_text": QWEN35_MOE, "qwen3_5_moe": QWEN35_MOE_WHOLE, "qwen4exp_text": QWEN4EXP, "qwen4exp": QWEN4EXP_WHOLE, "lfm2": LFM2, "lfm3": LFM3, "gemma2": GEMMA2, "gemma3_text": GEMMA3,
            "gemma3": GEMMA3_WHOLE, "gemma4_text": GEMMA4, "gemma4": GEMMA4_WHOLE,
            "gemma4_unified_text": GEMMA4._replace(gguf=None), "gemma4_unified": GEMMA4_WHOLE, "spark2_5": SPARK, "plamo3": PLAMO3, "bitnet": BITNET,
            "phi3": PHI3, "stablelm": STABLELM, "gpt2": GPT2, "gpt_neox": NEOX, "deepseek_v2": DEEPSEEK_MLA, "llama4_text": LLAMA4, "rwkv7": RWKV7}


def by_gguf(families):
    """A GGUF's general.architecture: the model_type its config.json has, and its family. A family that is another's
    _replace() has that one's GGUF name until it says its own (gguf=None where it has none): two with one name would
    leave the later in this table and the earlier unreachable, so that is refused here and not left to be found."""
    table = {}
    for model_type, family in families.items():
        if family.gguf:
            if family.gguf in table:
                raise ValueError(f"{model_type} and {table[family.gguf][0]} are both the GGUF architecture {family.gguf}")
            table[family.gguf] = (model_type, family)
    return table


GGUF = by_gguf(FAMILIES)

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
    "granite3": "granite",
    "granite-3": "granite",
    "gpt-2": "gpt2",
    "gpt_neox": "gptneox",
    "pythia": "gptneox",
    "deepseek_v2": "deepseek2",
    "deepseek-v2": "deepseek2",
    "stable-lm": "stablelm",
    "stablelm2": "stablelm",
    "plamo-3": "plamo3",
}


def resolve_gguf_arch(arch: str | None) -> str | None:
    """Resolve a GGUF `general.architecture` string (including community aliases) to a canonical `GGUF` key."""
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
    return mapped if mapped in GGUF else None
# A form says its layout (FORM's "arch"), not its model: the family whose sources and prefix are the layout's
# (the first of a layout's families in the table)
LAYOUTS = {family.arch: family for family in reversed(FAMILIES.values())}


def family_of(config):
    """The family of a config.json, by its model_type. One of no family the converter knows is read as a Llama here
    (as its layout and the forward pass read an unknown arch) and refused by check_config()."""
    model_type = config.get("model_type")
    return FAMILIES.get(model_type, LLAMA) if isinstance(model_type, str) else LLAMA


def of_layout(arch):
    """The family that stands for a layout, for what is asked of a form alone (conversion_plan(), name_prefix()). T393:
    a name that is no layout's is refused in the engine's words (layout_of()), as every other way in refuses it, not
    read as a Llama."""
    layout_of(arch)
    return LAYOUTS[arch]


def titles(families):
    """Their titles, each once, in their order: what a refusal names, and the page's list of what a repository may be of
    (T309: python_facts.py writes those of FAMILIES for the page, and tests/checks/docs-check.ts holds README's to them)."""
    return list(dict.fromkeys(family.title for family in families))


def named(families):
    """Their titles as a refusal lists them: "A, B and C"."""
    *rest, last = titles(families)
    return f"{', '.join(rest)} and {last}" if rest else last
