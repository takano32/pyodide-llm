// From Hugging Face, converted in the browser: the families that come as one that thinks and one that answers at
// once (Qwen3, Qwen3.5 and its fine-tunes, Granite, SmolLM3, Spark-X2.5), MiniCPM5, LFM2, Gemma 3, Ternary Bonsai,
// BitNet and Phi.
import {
  AGENTS_A1_AT_ONCE, AGENTS_A1_THINKING, ASKED_ENGLISH, ASKED_JAPANESE, CHATML, GRANITE_AT_ONCE, GRANITE_THINKING, QWEN35_AT_ONCE,
  QWEN35_THINKING, QWEN3_AT_ONCE_AFTER_START, QWEN3_FROM_IM_START, QWEN3_OWN_BOS, QWEN3_THINKING_2507,
  QWEN3_THINKING_AFTER_START, SPARK26_THINKING, SPARK_AT_ONCE, SPARK_THINKING, granite, lfm2Old, qwen35, spark,
} from "./formats.ts";
import {
  AGENTS_A1_SAMPLING, BONSAI_27B_SAMPLING, BONSAI_2_SAMPLING, JAPANESE_SAMPLING, QWEN35_JA_SFT_SAMPLING, QWEN35_SAMPLING,
  SALUKI_SAMPLING, SPARK_SAMPLING, atOnce, graniteSampling, greedy, thinking,
} from "./sampling.ts";
import { binaryBonsai, gemma2Jpn, gemma3, gemma4, ggufOf, hf, lfm2, miniCpm5, shisaLfm2, ternaryBonsai, thinkingAndNot } from "./builders.ts";
import type { Entry } from "./builders.ts";

// T281: the context of Qwen/Qwen3.8-27B and of prism-ml/Bonsai-27B-unpacked of their revisions below, their config.json's
// text_config.max_position_embeddings (both 262,144, read 2026-11-27): the 27Bs' own (conversion.longest), which a
// ?context= is held to where what was kept before T326 does not say it (kept.ts's contextRead())
const QWEN38_27B_CONTEXT = 262144;

export const HF_FAMILIES: Entry[] = [
  ...thinkingAndNot("hf-qwen3-4b", "Alibaba Qwen3 4B",
    ggufOf("Qwen/Qwen3-4B-GGUF", "bc640142c66e1fdd12af0bd68f40445458f3869b", "Qwen3-4B-Q8_0.gguf",
      "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"), 4280404704,
    "fetches 4.3 GB (GGUF) → int8 4.5 GB", { converted: 4.5e9, options: QWEN3_FROM_IM_START },
    { thinking: QWEN3_THINKING_AFTER_START, atOnce: QWEN3_AT_ONCE_AFTER_START }),
  ...thinkingAndNot("hf-qwen3-8b", "Alibaba Qwen3 8B",
    ggufOf("Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974", "Qwen3-8B-Q8_0.gguf",
      "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"), 8709518112,
    "fetches 8.7 GB (GGUF) → int8 9.2 GB",
    { converted: 9.2e9, options: QWEN3_FROM_IM_START }, { thinking: QWEN3_THINKING_AFTER_START, atOnce: QWEN3_AT_ONCE_AFTER_START }),
  // T610.1: the 14B, whose int8 passes the 16 GiB a page gets (T610): Alibaba's own Q4_K_M with llama.cpp's blocks kept
  // as they are (as Underdog Saluki 27B's), the stacks with a layer of Q6_K widened to int8. rebuilt: four bits are not
  // held to the original within 1e-3. Its BOS and format as the 8B's
  ...thinkingAndNot("hf-qwen3-14b", "Alibaba Qwen3 14B",
    ggufOf("Qwen/Qwen3-14B-GGUF", "530227a7d994db8eca5ab5ced2fb692b614357fd", "Qwen3-14B-Q4_K_M.gguf",
      "Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"), 9001752960,
    "4-bit weights · fetches 9.0 GB (GGUF), kept mostly as it is: 10.9 GB",
    { options: QWEN3_FROM_IM_START, conversion: { dtype: "int8", blocks: true }, loaded: 10869609516, rebuilt: true },
    { thinking: QWEN3_THINKING_AFTER_START, atOnce: QWEN3_AT_ONCE_AFTER_START }),
  // Qwen3 Swallow's card gives one sampling, the thinking one, for both
  ...thinkingAndNot("hf-qwen3-swallow-8b", "Science Tokyo Qwen3 Swallow 8B RL",
    ggufOf("mmnga-o/Qwen3-Swallow-8B-RL-v0.2-gguf", "3fc755c6ab3780ebad6671130fc1b630bbd1575b", "Qwen3-Swallow-8B-RL-v0.2-Q8_0.gguf",
      "tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2", "9218f4843b6f93369a0b0999d8f58d61487ea71c"), 8709519968,
    "fetches 8.7 GB (GGUF) → int8 9.2 GB", { converted: 9.2e9, generation: thinking }),
  // T606: the rest of Qwen3 Swallow 8B v0.2, the same template and card sampling as the RL one: the SFT one (mmnga-o's
  // Q8_0), the CPT one (tatsuyaaaaaaa's Q8_0; its card asks it in chat with thinking as the others) and the medical one
  // (taught medicine on top of the RL one: its safetensors alone)
  ...thinkingAndNot("hf-qwen3-swallow-8b-sft", "Science Tokyo Qwen3 Swallow 8B SFT",
    ggufOf("mmnga-o/Qwen3-Swallow-8B-SFT-v0.2-gguf", "70d77c73962e9e7571ee3c4f25324f270fcdbe53", "Qwen3-Swallow-8B-SFT-v0.2-Q8_0.gguf",
      "tokyotech-llm/Qwen3-Swallow-8B-SFT-v0.2", "496cd5558fef4af1d426e96327d7a74681063280"), 8709519968,
    "fetches 8.7 GB (GGUF) → int8 9.2 GB", { converted: 9.2e9, generation: thinking }),
  ...thinkingAndNot("hf-qwen3-swallow-8b-cpt", "Science Tokyo Qwen3 Swallow 8B CPT",
    ggufOf("tatsuyaaaaaaa/Qwen3-Swallow-8B-CPT-v0.2-gguf", "b7783aa6ea2fd09d5f8994634475c918e10d1bd9", "Qwen3-Swallow-8B-CPT-v0.2_Q8_0.gguf",
      "tokyotech-llm/Qwen3-Swallow-8B-CPT-v0.2", "95c7dae19b632152dcf058df2f7b1a69fc79e36f"), 8709519616,
    "fetches 8.7 GB (GGUF) → int8 9.2 GB", { converted: 9.2e9, generation: thinking }),
  ...thinkingAndNot("hf-medical-qwen3-swallow-8b", "Science Tokyo Medical Qwen3 Swallow 8B",
    { hf: hf("tokyotech-llm/Medical-Qwen3-Swallow-8B", "f9a3d4dc38270d39196a8c5b5e14f56088fd0876") }, 16381525680,
    "fetches 16.4 GB → int8 9.2 GB", { converted: 9.2e9, generation: thinking }),
  { group: "hf", id: "hf-qwen3-4b-instruct-2507", name: "Alibaba Qwen3 4B Instruct 2507", note: "answers instructions · 日本語 / English · fetches 4.3 GB (GGUF) → int8 4.5 GB", japanese: true, converted: 4.5e9,
    ...ggufOf("unsloth/Qwen3-4B-Instruct-2507-GGUF", "a06e946bb6b655725eafa393f4a9745d460374c9", "Qwen3-4B-Instruct-2507-Q8_0.gguf",
      "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"), download: 4280405600,
    conversion: {}, options: {}, generation: atOnce, ...ASKED_JAPANESE },
  // its chat_template begins the answer with <think> itself
  { group: "hf", id: "hf-qwen3-4b-thinking-2507", name: "Alibaba Qwen3 4B Thinking 2507", note: "thinks before it answers · 日本語 / English · fetches 4.3 GB (GGUF) → int8 4.5 GB", japanese: true, thinks: true, converted: 4.5e9,
    ...ggufOf("unsloth/Qwen3-4B-Thinking-2507-GGUF", "f40adb104d4d44aee52f398b60597c5866a973a3", "Qwen3-4B-Thinking-2507-Q8_0.gguf",
      "Qwen/Qwen3-4B-Thinking-2507", "768f209d9ea81521153ed38c47d515654e938aea"), download: 4280405632,
    conversion: {}, options: QWEN3_OWN_BOS, template: QWEN3_THINKING_2507, generation: thinking, ...ASKED_JAPANESE },
  // T235: Prism ML's ternary Qwen3 1.7B, every weight -1, 0 or 1 times a scale of its 128. Its PQ2_0 GGUF holds two
  // bits a weight, which the converter keeps as they are (T230: the ternary dtype, a quarter of int8's bytes, on kernels
  // of its own, T231; ?bits=8 widens them to int8 without loss of the values, as T235 did), with the vocabulary, config.json and
  // chat template of the float16 safetensors of the same weights (the card's base model). T246: and the 4B and the 8B,
  // the same in every file but the weights and config.json's sizes (ternaryBonsai() has what the three share). The
  // 4B's heads are not dim / heads wide and the 8B has a classifier of its own, as the Qwen3 4B and 8B they are built
  // from; as ternary they fit a 32-bit memory with their forward pass (2.2 and 3.3 GiB at 4096 positions; widened to
  // int8 they were 5.3 and 10.1 GiB, on a 64-bit one)
  ternaryBonsai("1.7B", { gguf: "983b5dec2ff16aab79990711ba0f828a499a7e6a", original: "3aca840085293d026ce6f6b80fafdae937fd2eeb" }, 463290464,
    "fetches 463 MB (GGUF) → ternary 457 MB", 457e6),
  ternaryBonsai("4B", { gguf: "a3eb42bafe873f9686bc97486c43b72ef7d75ec8", original: "4485fae7a00129467b9329b738110d88b2942a1a" }, 1074969344,
    "fetches 1.1 GB (GGUF) → ternary 1.1 GB", 1.1e9),
  ternaryBonsai("8B", { gguf: "c2aefbeb4b24469cd11579c3384b990404c17a30", original: "ac20f03fc62e872399218b659c8e949dfca05769" }, 2182184672,
    "fetches 2.2 GB (GGUF) → ternary 2.2 GB", 2.2e9, { options: QWEN3_FROM_IM_START, template: QWEN3_AT_ONCE_AFTER_START }),
  // T286.2: and the 1-bit Bonsai 1.7B, the same Qwen3 1.7B with every weight a sign (Q1_0): fetched as 1.125 bits a
  // weight, held as binary (T634.2: the same 1.125 bits; ternary before, twice that)
  binaryBonsai("1.7B", { gguf: "210a9e99f79cb184909d49595906526eb2b3dd9a", original: "a7f720bd688d7563714f3118edd97b83d06f0615" }, 248302272,
    "fetches 248 MB (GGUF) → 1-bit 242 MB", 242e6, false),
  // T286.3: the 1-bit Bonsai 4B, the Qwen3 4B's shape as the ternary 4B (heads wider than dim / heads); it answers
  // Japanese, unlike the 1.7B
  binaryBonsai("4B", { gguf: "78f2c2bacd0904ffaba24b4873ed975e5818354a", original: "b2529e9641629dce5e6be5fa44492bc249f1a58a" }, 572270624,
    "fetches 572 MB (GGUF) → 1-bit 566 MB", 566e6, true),
  // T286.4: the 1-bit Bonsai 8B, a Qwen3 8B: it begins at <|im_start|> as the ternary 8B does, and answers Japanese
  binaryBonsai("8B", { gguf: "48516770dd04643643e9f9019a2a349cf26c5dbd", original: "376f381570d6115bc03f82adcfa4af0c7672ae54" }, 1158654496,
    "fetches 1.2 GB (GGUF) → 1-bit 1.2 GB", 1.2e9, true, { options: QWEN3_FROM_IM_START, template: QWEN3_AT_ONCE_AFTER_START }),
  // T283: Microsoft's BitNet b1.58 2B4T, a Llama trained ternary (every matrix -1, 0 or 1 times one scale, two norms
  // more, the square of a ReLU in the FFN's gate). Its safetensors hold the matrices packed four values a byte with their
  // scales (quantization_mode "offline"), which the converter keeps ternary (convert/families/bitnet.py) beside the
  // embedding, a table of bfloat16s, in int8 (conversion.dtype: ?bits= changes nothing of it; loaded, the checkpoint's
  // bytes). Its GGUF is of bitnet.cpp's own type (I2_S), which no llama.cpp reads. The model rounds what its matrices read
  // to 8 bits by the token's largest value; the page's kernels round by groups of 32, as for every int8 model
  // (docs/notes/t283-bitnet-2026-11-12.md). The BOS (<|begin_of_text|>), the stops and the format ("User: …<|eot_id|>
  // Assistant: ") are the converter's, of its tokenizer and chat template; the sampling its generation_config.json's
  { group: "hf", id: "hf-bitnet-b1.58-2b-4t", name: "Microsoft BitNet b1.58 2B4T",
    note: "answers instructions · English · ternary weights · fetches 1.2 GB, kept mostly as it is: 0.9 GB", japanese: false,
    hf: hf("microsoft/bitnet-b1.58-2B-4T", "04c3b9ad9361b824064a1f25ea60a8be9599b127"), download: 1178623988,
    conversion: { dtype: "int8" }, loaded: 924712988, options: {},
    generation: { steps: 0, temperature: 0.6, topp: 0.9, repetition_penalty: 1.0 },
    ...ASKED_ENGLISH },
  // T258.1: Microsoft's Phi-3 mini 4K Instruct, a Llama whose q, k and v are one matrix and whose gate and up are
  // another (convert/families/phi3.py cuts them). transformers masks a sliding window of 2047 positions: the context is
  // cut to it. Its safetensors, in two shards (llama.cpp's phi3 GGUFs keep the matrices as one, which the converter
  // does not read). The tokenizer.json, not the tokenizer.model: only the former has the turn marks (<|user|>, <|end|>,
  // <|assistant|>), which take in the newline the template writes after them (its added tokens' rstrip, T258). The BOS
  // (<|user|>, the format's first token), the stops and the format are the converter's; greedy, as its card's example
  { group: "hf", id: "hf-phi-3-mini-4k-instruct", name: "Microsoft Phi-3 mini 4K Instruct",
    note: "answers instructions · English · fetches 7.6 GB → int8 4.3 GB", japanese: false, converted: 4.3e9,
    hf: hf("microsoft/Phi-3-mini-4k-instruct", "f39ac1d28e925b323eae81227eaba4464caced4e"), download: 7642181880,
    conversion: {}, options: {}, generation: greedy,
    ...ASKED_ENGLISH },
  // T258.2: Microsoft's Phi-4 mini Instruct, a Phi-3 whose RoPE turns three quarters of each head, scaled by longrope:
  // its short factors (all 1) within the original context of 4096, to which the context is cut, and the attention
  // factor of its 131072, sqrt(1 + ln 32 / ln 4096) = 1.190, which multiplies cos and sin (the converter reads both). Its
  // card names Japanese among its languages. The tokenizer.json (its only one: byte-level, gpt-4o's pre-tokenizer,
  // T256), whose turn marks take in the whitespace after them (rstrip). The BOS (<|user|>), the stops and the format are
  // the converter's; the sampling of the list's Japanese entries
  { group: "hf", id: "hf-phi-4-mini-instruct", name: "Microsoft Phi-4 mini Instruct",
    note: "answers instructions · 日本語 / English · fetches 7.7 GB → int8 4.3 GB", japanese: true, converted: 4.3e9,
    hf: hf("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083"), download: 7672066216,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING,
    ...ASKED_JAPANESE },
  // T236: Qwen3.5 0.8B, the first of the list with hybrid attention (T229: three layers of four are Gated DeltaNet
  // layers, which keep a state of a fixed size where the fourth keeps keys and values), on the CPU (no GPU path yet).
  // A vision-language model, of which the page reads the language model. unsloth's Q8_0 GGUF, which
  // tests/gguf_check.py tensors held to the original (every Q8_0 tensor is llama.cpp's Q8_0 of the original's, every
  // F32 one the original's values). Its card: thinking is off unless asked for (the 0.8B "is more prone to entering
  // thinking loops"), and for the sampling without thinking it names temperature 1.0, top-p 1.0, top-k 20 and a
  // presence penalty of 2.0 for text, and 0.7, 0.8, 20 and 1.5 for pictures and in its benchmarks; with thinking 1.0,
  // 0.95, 20 and 1.5, or 0.6, 0.95, 20 and no penalty "for precise coding". Since T274 the page samples with
  // QWEN35_SAMPLING (the card's set with thinking, and its 0.7 and 0.8 without; until then Qwen3's two, without a top-k
  // or a presence penalty)
  ...thinkingAndNot("hf-qwen3.5-0.8b", "Alibaba Qwen3.5 0.8B",
    ggufOf("unsloth/Qwen3.5-0.8B-GGUF", "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0", "Qwen3.5-0.8B-Q8_0.gguf",
      "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"), 811843840,
    "fetches 812 MB (GGUF) → int8 850 MB", { converted: 850e6, options: qwen35 },
    { thinking: QWEN35_THINKING, atOnce: QWEN35_AT_ONCE }, QWEN35_SAMPLING),
  // T511.2: a person's unofficial Japanese fine-tune of the Qwen3.5 0.8B (Takenoko12345678's v2.5: fewer Chinese
  // words and refusals, a short Japanese thought). The maker's own Q8_0 GGUF, the vocabulary and config.json of the
  // original; its chat_template.jinja, tokenizer.json and tokenizer_config.json are Qwen3.5-0.8B's byte for byte (the
  // same blobs), so the 0.8B's formats, BOS, stops and specials (qwen35). The sampling is its card's
  ...thinkingAndNot("hf-qwen3.5-0.8b-japanese-sft-v2.5", "Atemoya Qwen3.5 0.8B Japanese SFT v2.5",
    ggufOf("Takenoko12345678/Qwen3.5-0.8B-Japanese-SFT-v2.5-GGUF", "101c43b482a00d8d7cb5f1fb0de9e7c1bf30e447",
      "Qwen3.5-0.8B-Japanese-SFT-v2.5-Q8_0.gguf",
      "Takenoko12345678/Qwen3.5-0.8B-Japanese-SFT-v2.5", "b069f75cda9f72cb979be84a78411ee48f75ff50"), 811842912,
    "fetches 812 MB (GGUF) → int8 850 MB", { converted: 850e6, options: qwen35 },
    { thinking: QWEN35_THINKING, atOnce: QWEN35_AT_ONCE }, QWEN35_JA_SFT_SAMPLING),
  // T247: the other sizes of Qwen3.5 whose int8 a 64-bit memory of 16 GiB holds (the 27B's Q8_0 is 28.6 GB, and the
  // larger ones are mixtures of experts, which the engine has not). The same vocabulary, format and form as the 0.8B.
  // The 4B and the 9B have two value heads to a key head in their linear-attention layers, which llama.cpp writes in
  // another order than Hugging Face (T245: the converter puts them back), and they think unless told not to (the 0.8B
  // and the 2B only when told to): either form is written out here, so the two entries are the same two. The sampling
  // is their cards' for general tasks (T274: QWEN35_SAMPLING, and the 2B's as the 0.8B's). The 4B and the 9B are past a
  // 32-bit memory as int8
  ...thinkingAndNot("hf-qwen3.5-2b", "Alibaba Qwen3.5 2B",
    ggufOf("unsloth/Qwen3.5-2B-GGUF", "f6d5376be1edb4d416d56da11e5397a961aca8ae", "Qwen3.5-2B-Q8_0.gguf",
      "Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"), 2012012800,
    "fetches 2.0 GB (GGUF) → int8 2.1 GB", { converted: 2.1e9, options: qwen35 },
    { thinking: QWEN35_THINKING, atOnce: QWEN35_AT_ONCE }, QWEN35_SAMPLING),
  ...thinkingAndNot("hf-qwen3.5-4b", "Alibaba Qwen3.5 4B",
    ggufOf("unsloth/Qwen3.5-4B-GGUF", "e87f176479d0855a907a41277aca2f8ee7a09523", "Qwen3.5-4B-Q8_0.gguf",
      "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"), 4482403488,
    "fetches 4.5 GB (GGUF) → int8 4.7 GB", { converted: 4.7e9, options: qwen35 },
    { thinking: QWEN35_THINKING, atOnce: QWEN35_AT_ONCE }, QWEN35_SAMPLING),
  ...thinkingAndNot("hf-qwen3.5-9b", "Alibaba Qwen3.5 9B",
    ggufOf("unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5", "Qwen3.5-9B-Q8_0.gguf",
      "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"), 9527502048,
    "fetches 9.5 GB (GGUF) → int8 10.1 GB", { converted: 10.1e9, options: qwen35 },
    { thinking: QWEN35_THINKING, atOnce: QWEN35_AT_ONCE }, QWEN35_SAMPLING),
  // T335: TokenRhythm's NeoHorse-1, the Qwen3.5 4B and 9B trained further for tools, code and instructions (text
  // only: the language model saved alone, its tensors named "model.layers…" where Qwen3.5's are
  // "model.language_model.layers…", which the converter reads either way). The maker's own Q8_0 GGUFs, the vocabulary
  // and config.json of the originals. Their chat_template.jinja, tokenizer.json and tokenizer_config.json are
  // Qwen3.5's byte for byte: so the same two formats by hand, BOS, stops and specials (qwen35). The card measured with
  // thinking on, temperature 1.0, top-p 0.95, a top-k of 20 and a presence penalty of 1.5: Qwen3.5's sets (T274). The
  // page has no tools, so what this model was trained for
  // most (calling them) it cannot do here: it answers in chat form only
  ...thinkingAndNot("hf-neohorse-1-4b", "TokenRhythm NeoHorse-1 4B",
    ggufOf("TokenRhythm/NeoHorse-1-4B-GGUF", "3c5d58ca82e580b5b0b3ce6eeffd34ac7d0fd95a", "NeoHorse-1-4B-Q8_0.gguf",
      "TokenRhythm/NeoHorse-1-4B", "56f0584bb40578a2c33b1b40a08ccd17243ad710"), 4482403072,
    "fetches 4.5 GB (GGUF) → int8 4.7 GB", { converted: 4.7e9, options: qwen35 },
    { thinking: QWEN35_THINKING, atOnce: QWEN35_AT_ONCE }, QWEN35_SAMPLING),
  ...thinkingAndNot("hf-neohorse-1-9b", "TokenRhythm NeoHorse-1 9B",
    ggufOf("TokenRhythm/NeoHorse-1-9B-GGUF", "ddcb4c939b5392c86a9d2733c7c0ed30db2554fd", "NeoHorse-1-9B-Q8_0.gguf",
      "TokenRhythm/NeoHorse-1-9B", "ba5b6e40d88a6ddf4591e176738254a3bc715765"), 9527501632,
    "fetches 9.5 GB (GGUF) → int8 10.1 GB", { converted: 10.1e9, options: qwen35 },
    { thinking: QWEN35_THINKING, atOnce: QWEN35_AT_ONCE }, QWEN35_SAMPLING),
  // T337: InternScience's Agents-A1-4B, a Qwen3.5 4B trained further for agents' work (the same config.json, the
  // tensors named as Qwen3.5's, a vision tower the converter passes over). The maker's own Q8_0 GGUF (its mmproj, the
  // pictures, is another file and is not fetched), the vocabulary and config.json of the original: tokenizer.json has
  // Qwen3.5's vocabulary and merges and seven more special tokens (for sound). The formats are Qwen3.5's after the
  // template's own system turn (AGENTS_A1_SYSTEM): 241 tokens the page reads before every answer. The card's sampler
  // (temperature 0.85, top-p 0.95, top-k 20, presence penalty 1.1) is the page's for both forms since T274
  // (AGENTS_A1_SAMPLING). After a change to the system
  // text, run tests/format_check.py: nothing that runs by itself compares it with the real template
  ...thinkingAndNot("hf-agents-a1-4b", "Shanghai AI Lab Agents-A1 4B",
    ggufOf("InternScience/Agents-A1-4B-Q8_0-GGUF", "a5d63881e0ca8eee3c0f14663a5fa2a2c55e1b54", "Agents-A1-4B-Q8_0.gguf",
      "InternScience/Agents-A1-4B", "945c40a4aa6f534d434a353207b8d42ecf7a5293"), 4482404032,
    "fetches 4.5 GB (GGUF) → int8 4.7 GB", { converted: 4.7e9, options: qwen35 },
    { thinking: AGENTS_A1_THINKING, atOnce: AGENTS_A1_AT_ONCE }, AGENTS_A1_SAMPLING),
  // T233: Prism ML's Ternary Bonsai 2 27B, a ternary Qwen3.8 27B (a Qwen3.5 in its form: hybrid attention, three
  // value heads to a key head, T245), whose matrices are stored in a rotated basis (T237: the engine turns every
  // matrix's input by signs and a Walsh-Hadamard transform). Kept ternary (T230, T231: 7.24 GB since T533; as int8 it would be
  // 30 GB), on a 64-bit memory (7.31 GiB with its forward pass at 4096 positions), on the CPU (a hybrid, ternary,
  // rotated model has no GPU path yet). The PTQ1_0 file, the smaller of the two that hold the same weights (5.95 GB
  // against PQ2_0's 7.21 GB; both convert to the same checkpoint, byte for byte): Pyodide converts it at 27 MB/s and
  // PQ2_0 at 53, so on a line slower than 33 MB/s it is ready sooner, by the 1.26 GB less it fetches (TASKS.md's T233).
  // The vocabulary and config.json are those of the model it is built from, Qwen/Qwen3.8-27B, whose weights are not
  // these (rebuilt: no check holds this GGUF's tensors to that repository's; tests/unfold_27b.py and
  // tests/page_27b.sh hold them, to the base model in the turned-back basis and to Prism ML's fork of llama.cpp).
  // Its chat_template calls a macro, as a Qwen3.5's: the two formats are the Qwen3.5's by hand, and the BOS is the
  // format's own <|im_start|> (qwen35: this family is much worse with <|endoftext|> in front, T236). The one that
  // answers at once is what the real template writes with enable_thinking false. The one that thinks is what it
  // writes with reasoning_effort "medium" (no system turn), not the model's own default, "xhigh" (a system turn that
  // asks for careful thought, for which its card leaves room for 16384 tokens: hours at the speed of a CPU, and past
  // this context); with medium the thought ended after 59 to 267 tokens on three questions in CI. The sampling is the
  // card's (T274, BONSAI_2_SAMPLING): 0.7, 0.8, a top-k of 20 and a presence penalty of 1.5 without thinking; 1.0,
  // 0.95, the top-k and a min-p of 0.05 with. T289 (the owner, 2026-11-26): its note says it needs 16 GB (the page
  // counts 7.7 GiB with its forward pass and 0.3 GB, under a device that says 8, which is not warned; it takes about
  // 8.6 GB, 8,879 MB of WebAssembly memory in CI)
  ...thinkingAndNot("hf-ternary-bonsai-2-27b", "Prism ML Ternary Bonsai 2 27B",
    ggufOf("prism-ml/Ternary-Bonsai-2-27B-gguf", "b072e1d3b35a0a630cece372c2127528e0994386", "Ternary-Bonsai-2-27B-PTQ1_0.gguf",
      "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0", "tokenizer.json",
      { repo: "prism-ml/Ternary-Bonsai-2-27B-gguf", revision: "b072e1d3b35a0a630cece372c2127528e0994386", file: "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf", bytes: 629246976 }), 5946648928,
    "ternary weights · fetches 5.9 GB (GGUF) → ternary 7.2 GB",
    { converted: 7.2e9, options: qwen35, weights: "ternary", rebuilt: true, needs: 16, conversion: { longest: QWEN38_27B_CONTEXT } }, { thinking: QWEN35_THINKING, atOnce: QWEN35_AT_ONCE }, BONSAI_2_SAMPLING),
  // T286.5: Prism ML's 1-bit Bonsai 27B, a Qwen3.6 27B (a Qwen3.5 in its form, as Bonsai 2's) with every weight a
  // sign times a scale of its 128 (Q1_0, the embedding and the classifier too): 3.8 GB to fetch, kept binary as the
  // smaller 1-bit Bonsai are (T634.2: 3.88 GB, ternary's 7.24 before; with its forward pass at 4096 positions 4.18 GiB,
  // past a 32-bit memory still: wide). Not in a rotated basis (its GGUF says no prism.hadamard).
  // The vocabulary, config.json and template are its -unpacked original's, the same weights in float16
  // (tests/gguf_check.py tensors holds the GGUF to them). Its template is a Qwen3.5's: the two formats and the BOS of
  // one (qwen35). The sampling is its card's (BONSAI_27B_SAMPLING)
  ...thinkingAndNot("hf-bonsai-27b", "Prism ML Bonsai 27B",
    ggufOf("prism-ml/Bonsai-27B-gguf", "f10afb355f104535e3e3e98cf7ab7795c72bd292", "Bonsai-27B-Q1_0.gguf",
      "prism-ml/Bonsai-27B-unpacked", "d619b27283ac02b4199ced97a89419529dc0bfac"), 3803452480,
    "1-bit weights · fetches 3.8 GB (GGUF) → 1-bit 3.9 GB",
    { converted: 3.9e9, options: qwen35, weights: "binary", wide: true, conversion: { longest: QWEN38_27B_CONTEXT } }, { thinking: QWEN35_THINKING, atOnce: QWEN35_AT_ONCE }, BONSAI_27B_SAMPLING),
  // T364.3: Conway Research's Underdog Saluki 27B, the same Qwen3.8 27B at 2.3 bits a weight: a GGUF of llama.cpp's
  // K- and i-quantized blocks, ten types of them, a type to a matrix or to a layer of one (T361). Kept as the file
  // has them (conversion.blocks, T363: 7.96 GB, where int8 would be 30 GB) and multiplied by kernels of their own, on
  // a 64-bit memory (7.97 GiB with its forward pass at 4096 positions), on the CPU. What it takes once loaded is said
  // here (loaded: the checkpoint's bytes), for the note is worded for a visitor (the owner's, as the names). The
  // vocabulary, config.json and the two formats are Ternary Bonsai 2 27B's above, those of the base model (rebuilt:
  // tests/page_saluki.sh holds this GGUF, to llama.cpp with its activations left unrounded and to the engine's NumPy
  // pass). Its GGUF's chat template is that model's too, to the character: so the form that thinks is what it writes
  // with reasoning_effort "medium" (no system turn), as Bonsai's; it wrote with it in CI, where four thoughts of four
  // ended within 338 tokens. The sampling is its card's (SALUKI_SAMPLING). Its card names English alone, but it answered
  // every Japanese question in Japanese there, so the note says 日本語 / English (T539)
  ...thinkingAndNot("hf-underdog-saluki-27b", "Underdog Saluki 27B",
    ggufOf("ConwayResearch/Underdog-Saluki-27B-1.0", "1336c0b5d74dfe6ad7f793577092f5effd9f97c6", "Underdog-Saluki-27B-1.0-IQ2-mix.gguf",
      "Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"), 7898369152,
    "2.3-bit weights · fetches 7.9 GB (GGUF), kept as it is: 8.0 GB · about a word a second or less",
    { options: qwen35, conversion: { dtype: "int8", blocks: true, longest: QWEN38_27B_CONTEXT }, loaded: 7956712492, rebuilt: true },
    { thinking: QWEN35_THINKING, atOnce: QWEN35_AT_ONCE }, SALUKI_SAMPLING),
  // T253: Granite 4.2 (IBM; Japanese is among the languages its card says it was tested in), a Llama whose attention
  // multiplies its scores by config.json's attention_multiplier, which the converter puts into q (the Granite's
  // scale() in convert/families/llama.py). IBM's own Q8_0 GGUFs, which tests/gguf_check.py tensors held to the originals. The 3B fits a
  // 32-bit memory in six bits (Safari); the 8B does not
  ...thinkingAndNot("hf-granite-4.2-3b", "IBM Granite 4.2 3B",
    ggufOf("ibm-granite/granite-4.2-3b-GGUF", "c40945d71cd90f249a56985e8155551a9188dc30", "granite-4.2-3b-Q8_0.gguf",
      "ibm-granite/granite-4.2-3b", "e459acceac81e5fe67c07d9cfc72329a332e7eb1"), 3892651552,
    "fetches 3.9 GB (GGUF) → int8 4.1 GB", { converted: 4.1e9, options: granite, generation: graniteSampling },
    { thinking: GRANITE_THINKING, atOnce: GRANITE_AT_ONCE }),
  ...thinkingAndNot("hf-granite-4.2-8b", "IBM Granite 4.2 8B",
    ggufOf("ibm-granite/granite-4.2-8b-GGUF", "93f3f6a8938ee922b784cf4e5b4203cd3428df8f", "granite-4.2-8b-Q8_0.gguf",
      "ibm-granite/granite-4.2-8b", "f8de16cdcdbc6c779ca517604e050d82cc119e44"), 9345613952,
    "fetches 9.3 GB (GGUF) → int8 9.9 GB", { converted: 9.9e9, options: granite, generation: graniteSampling },
    { thinking: GRANITE_THINKING, atOnce: GRANITE_AT_ONCE }),
  // T254: MiniCPM5, whose tokenizer.json cuts the numbers off before Llama 3's pattern runs (the engine's "minicpm5").
  // OpenBMB's own Q8_0 GGUFs, which tests/gguf_check.py tensors held to the originals; the vocabulary is the
  // original's (the 1B's GGUF calls its pre-tokenizer llama-bpe, which is not what its tokenizer.json does). The
  // cards: temperature 0.9 thinking and 0.7 without for the 1B, 1.0 for the 2B, top-p 0.95
  ...miniCpm5("hf-minicpm5-1b", "OpenBMB MiniCPM5 1B",
    ggufOf("openbmb/MiniCPM5-1B-GGUF", "3d55fac80935ae6456986ad2384b5cbcc4d6c948", "MiniCPM5-1B-Q8_0.gguf",
      "openbmb/MiniCPM5-1B", "87179e5c1f455ef22e6223592d2d61351b525bfc"), 1153529216,
    "fetches 1.2 GB (GGUF) → int8 1.2 GB", 1.2e9, { thinking: 0.9, atOnce: 0.7 }),
  ...miniCpm5("hf-minicpm5-2b", "OpenBMB MiniCPM5 2B",
    ggufOf("openbmb/MiniCPM5-2B-GGUF", "2079a22f3beaa4e306449978533478fe0522f4b3", "MiniCPM5-2B-Q8_0.gguf",
      "openbmb/MiniCPM5-2B", "f97400052a43d642bbc6e9975e2397e3ae6a6b52"), 2679710688,
    "fetches 2.7 GB (GGUF) → int8 2.8 GB", 2.8e9, { thinking: 1.0, atOnce: 1.0 }),
  // T260: Liquid AI's LFM2.5 (and the LFM2 700M), whose cards name Japanese among their languages; the 1.2B JP is
  // their Japanese chat model. Liquid AI's own Q8_0 GGUFs, which tests/gguf_check.py tensors held to the originals.
  // On the CPU alone (their convolution layers have no shader yet). The 230M's GGUF holds weights of a fuller
  // precision than the bfloat16 its original publishes (its float32 norms and taps round to the original's bfloat16
  // to the bit, and its Q8_0 matrices were rounded from the float32 too: 1.5e-3 from the Q8_0 of the original, where
  // the check allows 1e-3): since T307 the check holds every value of it to what such weights can give, and it is
  // taken (until then the 230M came from the original's safetensors, 459 MB)
  lfm2("hf-lfm2.5-230m", "Liquid AI LFM2.5 230M", "LFM2.5-230M", { gguf: "03502067c64ce32ac4fe87b0cec0310a1a13d3e9",
    original: "40cb2ad3b3044d5a41eee083a6103c8b523afa45" }, 246598496, "fetches 247 MB (GGUF) → int8 259 MB", 259e6, "lfm2.5"),
  lfm2("hf-lfm2.5-350m", "Liquid AI LFM2.5 350M", "LFM2.5-350M", { gguf: "657e078c94084481950a2d555a941481f715536b",
    original: "9e6c6ccf47cd318696e137d381a7ded8fe4df09f" }, 379217632, "fetches 379 MB (GGUF) → int8 399 MB", 399e6, "lfm2.5"),
  lfm2("hf-lfm2-700m", "Liquid AI LFM2 700M", "LFM2-700M", { gguf: "fd39e80d7a5ac61494ffff577e61bbbfddbd0d02",
    original: "86f49fc9a3800c3a325b7320bde179c318062583" }, 791565248, "fetches 792 MB (GGUF) → int8 836 MB", 836e6, "lfm2", 0.3),
  lfm2("hf-lfm2.5-1.2b-instruct", "Liquid AI LFM2.5 1.2B Instruct", "LFM2.5-1.2B-Instruct", { gguf: "8ed288026e23958ad9dfa92d53ed773a8eee7125",
    original: "0f604ada3f766f9f257460c4c9f0b5d6f69d431b" }, 1246253888, "fetches 1.2 GB (GGUF) → int8 1.3 GB", 1.3e9, "lfm2.5"),
  lfm2("hf-lfm2.5-1.2b-jp", "Liquid AI LFM2.5 1.2B JP", "LFM2.5-1.2B-JP-202606", { gguf: "448ba3f7d408c2f5c32cec8038612f7c1ed9f054",
    original: "52b8b4475311a63bf839c6494f78f8ad59d13515" }, 1246253344, "fetches 1.2 GB (GGUF) → int8 1.3 GB", 1.3e9, "converter's"),
  // T596.2: Liquid AI's LFM2.5 2.6B, the step above the 1.2B, which its card says always thinks before it answers (its
  // template begins the answer with <think>). Another vocabulary than the smaller LFM2's (byte-level BPE of 124,894
  // pieces, Llama 3's pattern): the BOS (<|startoftext|>), the stops and the specials are the converter's; the template
  // is written out, as Liquid AI's calls macros. The sampling is the card's (temperature 0.1, top-k 50, penalty 1.1)
  { group: "hf", id: "hf-lfm2.5-2.6b", name: "Liquid AI LFM2.5 2.6B", note: "thinks · 日本語 / English · fetches 2.9 GB (GGUF) → int8 3.0 GB", japanese: true, thinks: true, converted: 3.0e9,
    ...ggufOf("LiquidAI/LFM2.5-2.6B-GGUF", "e7caca5d835a3901a8e0d63e94009429bafafdfc", "LFM2.5-2.6B-Q8_0.gguf",
      "LiquidAI/LFM2.5-2.6B", "b212e75975bbda9676a94d3cb7b2ca25b65fed48"), download: 2874779648,
    conversion: {}, options: {}, template: `${CHATML}<think>`,
    generation: { steps: 0, temperature: 0.1, topp: 1.0, top_k: 50, repetition_penalty: 1.1 },
    ...ASKED_JAPANESE },
  // T596.1: Liquid AI's LFM2 350M that translates English into Japanese and back. Its card says it works only with one
  // of two system messages, which name the direction: so two entries, one for each, with the same weights (shares).
  // The template is written out (Liquid AI's calls no macro, but the system message is the card's); the BOS
  // (<|startoftext|>) is the converter's, and the sampling is the card's
  ...(["Japanese", "English"] as const).map((to): Entry => ({
    group: "hf", id: `hf-lfm2-350m-enjp-mt-to-${to.toLowerCase()}`,
    name: `Liquid AI LFM2 350M ENJP-MT (${to === "Japanese" ? "English → Japanese" : "Japanese → English"})`,
    note: `translates ${to === "Japanese" ? "English → 日本語" : "日本語 → English"} · fetches 379 MB (GGUF) → int8 399 MB`, japanese: true, converted: 399e6,
    ...ggufOf("LiquidAI/LFM2-350M-ENJP-MT-GGUF", "889c88c3d3681b4f342ae210a1d2a1369aba0e10", "LFM2-350M-ENJP-MT-Q8_0.gguf",
      "LiquidAI/LFM2-350M-ENJP-MT", "80367784d525777ad7565b24534ba5810eeac59f"), download: 379215648,
    conversion: {}, shares: ["hf-lfm2-350m-enjp-mt-to-japanese", "hf-lfm2-350m-enjp-mt-to-english"], options: lfm2Old,
    template: `<|im_start|>system\nTranslate to ${to}.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`,
    generation: { steps: 0, temperature: 0.5, topp: 1.0, min_p: 0.1, repetition_penalty: 1.05 },
    prompt: to === "Japanese" ? "Mount Fuji is the highest mountain in Japan, and many people climb it in summer."
      : "富士山は日本でいちばん高い山で、夏には多くの人が登ります。",
    placeholder: to === "Japanese" ? "Type English text to translate into Japanese" : "英語に訳したい日本語の文を入力",
  })),
  // T511.1: Shisa.AI's LFM2 350M for Japanese chat (trained from Liquid AI's LFM2-350M-ENJP-MT, the translating one);
  // its card says it is the best at Japanese chat under 1B (Shaberi 4.51, the LFM2-350M's 3.76)
  shisaLfm2("hf-shisa-v2.1c-lfm2-350m", "Shisa V2.1c LFM2 350M", "shisa-v2.1c-lfm2-350m",
    { original: "a902123e67f297bfce7e1961104ebb4fee2ba538", gguf: "38445ae70be89a0d3d870707696a8f967eb08d5e" }, 379216512,
    "fetches 379 MB (GGUF) → int8 399 MB", 399e6),
  // T528: and the same model lighter, beside it (the owner: "どっちも配ればいいんじゃないの？"): the same repository's
  // Q4_K_M, llama.cpp's blocks kept as they are (conversion.blocks, as Underdog Saluki 27B's) where the page has kernels
  // for them (Q4_K: q, k, the attention's and the convolutions' matrices, w1 and w3), the rest widened to int8 (the
  // embedding and the layers' w2 and v that are Q6_K). T513 measured it: 229 MB fetched where the int8 takes 379,
  // 282 + 129 MB of memory where it takes 399 + 155, 0.79 to 0.88 times its speed on CI's CPUs, 1.2% more nats a
  // character of Japanese. What it takes once loaded is said (loaded: the checkpoint's bytes, tests/quant_sizes.py).
  // rebuilt: tests/gguf_check.py tensors holds a Q8_0 to its original within 1e-3, which 4 bits are not (gguf.yml skips
  // it); what holds it is TASKS.md's T528: that check read for its orders and errors, and T513's measures
  shisaLfm2("hf-shisa-v2.1c-lfm2-350m-q4", "Shisa V2.1c LFM2 350M (4-bit)", "shisa-v2.1c-lfm2-350m",
    { original: "a902123e67f297bfce7e1961104ebb4fee2ba538", gguf: "38445ae70be89a0d3d870707696a8f967eb08d5e" }, 229311104,
    "4-bit weights · fetches 229 MB (GGUF), kept mostly as it is: 282 MB", undefined, "Q4_K_M",
    { conversion: { dtype: "int8", blocks: true }, loaded: 281641004, rebuilt: true }),
  // T511.3: and its 1.2B (from LFM2-1.2B), the 1B class's best at Japanese chat as Shisa's card measures (Shaberi 5.35)
  shisaLfm2("hf-shisa-v2.1-lfm2-1.2b", "Shisa V2.1 LFM2 1.2B", "shisa-v2.1-lfm2-1.2b",
    { original: "292863c4c1d3b63357027b384f336a52498252b2", gguf: "4a433b919681b37f43088cf2c57cbe92a8d859d5" }, 1246254048,
    "fetches 1.2 GB (GGUF) → int8 1.3 GB", 1.3e9),
  // T261.3: Gemma 3's two smallest (the text models), on the CPU alone (no shader has their norms behind the layers, a
  // GELU in the gate or the window yet: T261.4). unsloth's Q8_0 GGUFs, which tests/gguf_check.py tensors held to
  // unsloth's copies of the originals
  gemma3("270M", { gguf: "c90975dbd40c0c7b275fefaae758c3415c906238", original: "23cf460f6bb16954176b3ddcc8d4f250501458a9" }, 291546144,
    "fetches 292 MB (GGUF) → int8 302 MB", 302e6),
  gemma3("1B", { gguf: "f0b45be0aac41bd6a100a4b5734cad5f67255bfb", original: "5b11413a10db4e486ef16a20101fd028f8f2499c" }, 1069306400,
    "fetches 1.1 GB (GGUF) → int8 1.1 GB", 1.1e9),
  // T613: the 4B, the whole model's language model (its config.json is Gemma3ForConditionalGeneration's: the converter
  // reads its text_config and leaves the tower of sight, which unsloth's GGUF has not either: mmproj is a file of its
  // own), its full-attention layers' RoPE scaled linearly by 8
  gemma3("4B", { gguf: "5a3566e716d80f709ed7b79817eaf7733d2a1fce", original: "bf46152c47f5dd20b896357cb51abc4c03b8ee8c" }, 4130402176,
    "fetches 4.1 GB (GGUF) → int8 4.4 GB", 4.4e9),
  // T656: the 12B, the 4B's form (the whole model, linear RoPE scaling by 8 on the full-attention layers); its int8
  // with its forward pass at a context of 4096 is 15.49 GiB, under the 16 GiB of a 64-bit memory (T613)
  gemma3("12B", { gguf: "d15e4c7dc21dc55d56bf8549db57a71ad8a2a35d", original: "9478e665381f42974aa06177b019352fb6291876" }, 12510212576,
    "fetches 12.5 GB (GGUF) → int8 13.2 GB", 13.2e9),
  // T612.2: Gemma 2 2B JPN (Gemma 2: T612.1), bartowski's Q8_0 GGUF with the vocabulary of hpprc's ungated copy of the
  // gated original
  gemma2Jpn({ gguf: "bd1518c8610c36695a89c3d7df74ae8bf61e72c2", original: "4cf0b12a1e7a141ede84d0eebd6102aaebbae65e" }, 2784495776,
    "fetches 2.8 GB (GGUF) → int8 2.9 GB", 2.9e9),
  // T333: Gemma 4's two smallest (E2B, E4B), on the CPU alone (no shader has their layers yet: T334). T329.3 held the
  // E2B to transformers (logits 1.10e-4, the most likely token 96 of 96) and ran it in three browsers from ?hf=. loaded:
  // the int8 checkpoint without the table of every layer's inputs, which stays in the kept file (the converter's sizes
  // of the real headers and forward.ts's tableHole()): E2B 5,207,962,792 bytes less 2,642,411,520, E4B 8,397,500,612 less 3,170,893,824
  // T529: the weights from ggml-org's Q8_0 GGUFs (llama.cpp's own), which tests/gguf_check.py tensors held to the originals
  gemma4("E2B", { original: "3e22461f65e89153144f8adb70e3b8c2cc9845a7", gguf: "b4243c156154b6dca9324415f8c7ccc098b4aed1" }, 4967497152, 2565551272, 35,
    "fetches 5.0 GB (GGUF) → int8 5.2 GB (2.6 GB in memory)", 5.2e9),
  gemma4("E4B", { original: "ee0ef6023621cff504d758262d4e04895a5af4a2", gguf: "b8093469224f83f5c38f691eb906c380e9e63114" }, 8031242688, 5226606788, 42,
    "fetches 8.0 GB (GGUF) → int8 8.4 GB (5.2 GB in memory)", 8.4e9),
  // T343: XHToken's Spark-X2.5 (T339 to T342: a Llama with a gate a head after the attention, an erf GELU in the FFN, and
  // three layers of four that see the last 512 positions alone, with a RoPE of their own; on the GPU too since T344).
  // XHToken's own Q8_0 GGUFs, which tests/gguf_check.py tensors held to the originals (their q and k in the HF order,
  // which the family reads), with the vocabulary, config.json and chat template of the originals. Its template thinks
  // by default and answers at once with enable_thinking false: the two formats by hand (SPARK_THINKING,
  // SPARK_AT_ONCE: it calls a macro), with their BOS, stops and specials (spark). The card's sampling for every task.
  // The GGUFs' cards name English and Chinese (T537); it answered every Japanese question in Japanese (T343), so 日本語
  // first (T539)
  ...thinkingAndNot("hf-spark-x2.5-1.7b", "Spark-X2.5 1.7B",
    ggufOf("XHToken/Spark-X2.5-1.7B-GGUF", "1f7fa33b1245c14730da39e125714ad3a327901b", "Spark-X2.5-1.7B-Q8_0.gguf",
      "XHToken/Spark-X2.5-1.7B", "14d6e83c13c7add2b62a7c39b2131f4ed1cddcf8"), 1820112704,
    "fetches 1.8 GB (GGUF) → int8 1.9 GB", { converted: 1.9e9, options: spark, languages: "日本語 / English / 中文" },
    { thinking: SPARK_THINKING, atOnce: SPARK_AT_ONCE }, SPARK_SAMPLING),
  ...thinkingAndNot("hf-spark-x2.5-4b", "Spark-X2.5 4B",
    ggufOf("XHToken/Spark-X2.5-4B-GGUF", "9826e0be84e6e6e8b9668abc91421109a1df1e2d", "Spark-X2.5-4B-Q8_0.gguf",
      "XHToken/Spark-X2.5-4B", "0bcb35678590218655dff3765b9e61c83b35e9c4"), 4375021152,
    "fetches 4.4 GB (GGUF) → int8 4.6 GB", { converted: 4.6e9, options: spark, languages: "日本語 / English / 中文" },
    { thinking: SPARK_THINKING, atOnce: SPARK_AT_ONCE }, SPARK_SAMPLING),
  // T597.2: XHToken's Spark-X2.6, the next training of X2.5 (the same config.json, tokenizer and family): its template
  // differs in the thinking form alone (SPARK26_THINKING). XHToken's own Q8_0 GGUFs. The cards name English and Chinese
  // (T537); both sizes answered the Japanese questions in Japanese (tests/answers.ts), so 日本語 first (T539)
  ...thinkingAndNot("hf-spark-x2.6-1.7b", "Spark-X2.6 1.7B",
    ggufOf("XHToken/Spark-X2.6-1.7B-GGUF", "cdc3d8893fba4ce0687f1b49ce1e18b29cae96d0", "Spark-X2.6-1.7B-Q8_0.gguf",
      "XHToken/Spark-X2.6-1.7B", "3b9c837215b1a216ba48bca05607c8c509fef0d4"), 1820113440,
    "fetches 1.8 GB (GGUF) → int8 1.9 GB", { converted: 1.9e9, options: spark, languages: "日本語 / English / 中文" },
    { thinking: SPARK26_THINKING, atOnce: SPARK_AT_ONCE }, SPARK_SAMPLING),
  ...thinkingAndNot("hf-spark-x2.6-4b", "Spark-X2.6 4B",
    ggufOf("XHToken/Spark-X2.6-4B-GGUF", "0e8aa39a34063946ce07bbaaff392093b11b6829", "Spark-X2.6-4B-Q8_0.gguf",
      "XHToken/Spark-X2.6-4B", "d10f96e0abf4cb7ca0a06a442bc5cf55645fd74d"), 4375021824,
    "fetches 4.4 GB (GGUF) → int8 4.6 GB", { converted: 4.6e9, options: spark, languages: "日本語 / English / 中文" },
    { thinking: SPARK26_THINKING, atOnce: SPARK_AT_ONCE }, SPARK_SAMPLING),
  // T597.1: an unofficial Japanese fine-tune of the 4B by one person (Atemoya, the maker of the Qwen3.5 0.8B Japanese SFT
  // v2.5): two merged LoRA stages, after which its card says no Chinese letters leak into its Japanese chat (18% before).
  // The original's tokenizer (but <unk>'s flag) and chat template; the card says to answer at once (enable_thinking
  // false), so that form alone, with the card's sampling for chat (the original's)
  { group: "hf", id: "hf-spark-x2.5-4b-japanese", name: "Atemoya Spark-X2.5 4B Japanese", note: "answers at once · 日本語 / English · fetches 4.4 GB (GGUF) → int8 4.6 GB", japanese: true, converted: 4.6e9,
    ...ggufOf("Takenoko12345678/Spark-X2.5-4B-Japanese-GGUF", "79fd825680c88ba3b4f823202f0ef94aa90ba006", "Spark-X2.5-4B-Japanese-Q8_0.gguf",
      "Takenoko12345678/Spark-X2.5-4B-Japanese", "bfb70f0adf24aa4fb155f2a8481e1fa5c63766c1"), download: 4375021120,
    conversion: {}, options: spark, template: SPARK_AT_ONCE, generation: SPARK_SAMPLING.atOnce,
    ...ASKED_JAPANESE },
];
