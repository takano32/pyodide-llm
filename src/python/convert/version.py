# convert/version.py (T628.4): the version of what the converter makes.
# T116: the version of what llama2_convert.py writes, the checkpoint's bytes and the options the engine gets.
# Raise it when either changes: a conversion kept by an older converter is then converted again, and deleted (the
# options of T106, BOS and specials, stayed wrong in what was kept before). 1: the manifests without it. 3: T127,
# the templates the converter reads now (selectattr, namespace(), chat_template.jinja, trim_blocks) in the options;
# 4: and the control pieces of a sentencepiece model as their specials; 5: the nmt and collapse of a sentencepiece
# model's normalizer (the review of T126: rinna's newlines); 6: a template's strftime_now() as {date:format}, filled
# when the prompt is sent, and or / and, comments and escapes as Jinja reads them (the review of T127); 7: the
# rms_norm_eps of a model whose is not 1e-5 (T124: the Qwen2.5 of the list, TinySwallow, DeepSeek-R1 and llm-jp-4, at 1e-6);
# 8: {prompt:trim} for a template that trims what was typed (T138: Llama 3.1 and 3.2, Swallow 8B); 9: the batch the
# owner held for one version (2026-09-28): the added tokens that are not special as specials, the BOS the tokenizer
# names, a GGUF's padding as empty pieces, a byte-level tokenizer.bin's own U+2581 (T143), and a sentencepiece
# model's charsmap after the pieces in place of the nfkc and nmt options (T216). 10: the round of T369 (2026-10-10): the
# token a text begins with where the model's chat template was read (T264: the template's own first token, so that the
# page sends the ids of apply_chat_template), lower case for a sentencepiece model that asks for it (T265), the dummy
# prefix after a special token (T308), the templates jinja2 reads and the reader did not (T397, and T269's), and
# qk_norm said by a Llama's file alone. 11: a ternary group's scale a float16, PQ2_0's own (T533: 34 bytes a group of
# 128, not 36; a ternary model's kept conversion of 10 is fetched and converted again). 12: the binary dtype (T634.2:
# one bit a weight, the 1-bit Bonsai's Q1_0 kept as it is, where they were ternary. keptName() names the dtype, so a
# ternary conversion of 11 is no longer read, but kept.ts's replaced() keeps every dtype of an entry's source: without
# the version, the ternary ones, twice the size, would stay in the visitors' storage beside the binary ones. What it
# costs: every visitor who kept conversions fetches and converts every entry once again. T400 (3) rides with it: a
# tokenizer.json's Metaspace puts no dummy prefix before a first text that begins with a space, options' spaced).
# 13: a tokenizer.json (a unigram's) that puts "▁" before no text, the first either (a Metaspace that never prepends,
# a normalizer that only writes the spaces as "▁"), says prefixed "never" (T635: the engine put "▁" before the first
# text, which the tokenizers library does not; no entry of the list reads one, only ?hf=). T541 rides with it: a yarn
# RoPE scaling with no original context takes the model's, and a factor of null the ratio of the two (transformers 5's).
# (the page reads it before any Python runs, src/runtime/kept.ts's CONVERTER: scripts/python_facts.py writes it there)
# 14: T693.2 keeps Q3_K, Q5_K and Q6_K rows as blocks instead of widening them to int8 (models with blocks: true such as
# Qwen3 14B and llm-jp-3.1 13B change their checkpoints). T659 (T685 item 21) rides with it: a tokenizer.json refused
# with Only notes that its tokenizer.model lacks the format's marks and is not read in its place.
CONVERTER = 14

MIN_COMPATIBLE_CONVERTER = 1


def check_converter_compat(manifest_version: int | None) -> tuple[bool, str]:
    """Classify a stored checkpoint manifest converter version against the current CONVERTER.

    Returns `(is_current, status)` where `status` is one of:
    - `"current"`: matches `CONVERTER` exactly and can be loaded directly.
    - `"outdated"`: missing (legacy v1) or `< CONVERTER`; requires re-conversion.
    - `"future"`: `> CONVERTER`; created by a newer converter build.
    """
    if manifest_version is None:
        return False, "outdated"
    if isinstance(manifest_version, bool) or not isinstance(manifest_version, int) or manifest_version < MIN_COMPATIBLE_CONVERTER:
        raise ValueError(f"Invalid checkpoint converter version: {manifest_version!r}")
    if manifest_version == CONVERTER:
        return True, "current"
    if manifest_version < CONVERTER:
        return False, "outdated"
    return False, "future"
