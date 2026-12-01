// From Hugging Face, converted in the browser: the families that come as one that thinks and one that answers at
// once (Qwen3, Qwen3.5 and its fine-tunes, Granite, SmolLM3, Spark-X2.5), MiniCPM5, LFM2, Gemma 3, Ternary Bonsai,
// BitNet and Phi.
import { ASKED_ENGLISH, ASKED_JAPANESE, QWEN3_AT_ONCE_AFTER_START, QWEN3_FROM_IM_START, QWEN3_OWN_BOS, QWEN3_THINKING_2507, QWEN3_THINKING_AFTER_START } from "./formats.ts";
import { atOnce, thinking } from "./sampling.ts";
import { binaryBonsai, ggufOf, hf, ternaryBonsai, thinkingAndNot } from "./builders.ts";
import type { Entry } from "./builders.ts";

// T281: the context of Qwen/Qwen3.8-27B and of prism-ml/Bonsai-27B-unpacked of their revisions below, their config.json's
// text_config.max_position_embeddings (both 262,144, read 2026-11-27): the 27Bs' own (conversion.longest), which a
// ?context= is held to where what was kept before T326 does not say it (kept.ts's contextRead())

import { HF_FAMILIES_MORE } from "./hf-families-more.ts";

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
  ...HF_FAMILIES_MORE,
];
