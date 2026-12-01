// From Hugging Face, converted in the browser: the models that write Japanese, of 7B and more (T643.24: split from
// hf-japanese.ts as they stood, from Qwen2.5 7B Instruct on; a few smaller ones added later are among them).
import { ARROWPRO, ASKED_JAPANESE, ASK_JAPANESE, CALM2, CONTINUES_JAPANESE, ELYZA_LLAMA2, EVOLLM, GLEIPNIR, LIGHTBLUE_R1, LINE_SFT, LLM_JP_INSTRUCT, OUMUAMUA, QWEN25, QWEN3_AT_ONCE_AFTER_START, QWEN3_FROM_IM_START, QWEN3_OWN_BOS, QWEN3_THINKING_AFTER_START, RAKUTEN, llmJp } from "./formats.ts";
import { JAPANESE_SAMPLING, thinking } from "./sampling.ts";
import { ggufOf, thinkingAndNot } from "./builders.ts";
import type { Entry } from "./builders.ts";

import { HF_JAPANESE_LARGE_MORE } from "./hf-japanese-large-more.ts";

export const HF_JAPANESE_LARGE: Entry[] = [
  { group: "hf", id: "hf-qwen2.5-7b-instruct", name: "Alibaba Qwen2.5 7B Instruct", note: "answers instructions · 日本語 / English · fetches 8.1 GB (GGUF) → int8 8.6 GB", japanese: true, converted: 8.6e9,
    original: "Qwen/Qwen2.5-7B-Instruct",
    hf: { repo: "bartowski/Qwen2.5-7B-Instruct-GGUF", revision: "8911e8a47f92bac19d6f5c64a2e2095bd2f7d031", weights: "Qwen2.5-7B-Instruct-Q8_0.gguf" }, download: 8098525888,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING,
    ...ASKED_JAPANESE },
  // T593: ELYZA's Qwen2.5 7B Instruct taught to answer without its steps of reasoning: the same template as the
  // Qwen2.5's (its system message and all), so the same BOS and format. The sampling of its card's example (0.6, 0.95)
  { group: "hf", id: "hf-elyza-shortcut-1.0-qwen-7b", name: "ELYZA-Shortcut-1.0 Qwen 7B", note: "answers instructions · 日本語 / English · fetches 8.1 GB (GGUF) → int8 8.6 GB", japanese: true, converted: 8.6e9,
    ...ggufOf("mmnga/ELYZA-Shortcut-1.0-Qwen-7B-gguf", "fc1fb43597cab7c9edbe71e41c109fadb83d3815", "ELYZA-Shortcut-1.0-Qwen-7B-Q8_0.gguf",
      "elyza/ELYZA-Shortcut-1.0-Qwen-7B", "d33448648d9b1b7d69cbadb3f1a8d6fb4c8a01ee"), download: 8098525440,
    conversion: {}, options: QWEN3_OWN_BOS, template: QWEN25, generation: { steps: 0, temperature: 0.6, topp: 0.95, repetition_penalty: 1.0 },
    ...ASKED_JAPANESE },
  // T599: CyberAgent's calm2-7b-chat (Llama, every head with its own keys and values): TheBloke's Q8_0 GGUF of 2023
  // with the original's vocabulary (NFC and one digit a piece), its card's turns (CALM2) and temperature 0.8
  { group: "hf", id: "hf-calm2-7b-chat", name: "CyberAgent calm2 7B chat", note: "answers instructions · 日本語 / English · fetches 7.5 GB (GGUF) → int8 7.9 GB", japanese: true, converted: 7.9e9,
    ...ggufOf("TheBloke/calm2-7B-chat-GGUF", "381297d42dd175be349ad277fd3437aebc1d07c9", "calm2-7b-chat.Q8_0.gguf",
      "cyberagent/calm2-7b-chat", "3e110c7624ff7a940badebfd5f9a91569f98cc56"), download: 7450895200,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 0.8, topp: 1.0, repetition_penalty: 1.0 }, template: CALM2,
    ...ASKED_JAPANESE },
  // T125: Mistral 7B's of Japanese, whose sliding window of 4096 is the page's context
  { group: "hf", id: "hf-rakutenai-7b-chat", name: "RakutenAI 7B chat", note: "answers instructions · 日本語 / English · fetches 7.8 GB (GGUF) → int8 8.3 GB", japanese: true, converted: 8.3e9,
    ...ggufOf("mradermacher/RakutenAI-7B-chat-GGUF", "d118d842e84cd542a48c6a89464d95b98d37e4e7", "RakutenAI-7B-chat.Q8_0.gguf",
    "Rakuten/RakutenAI-7B-chat", "7093167c61a0be6161cb68928c939c03fe0ab87d", "tokenizer.model"), download: 7835496736,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING, template: RAKUTEN,
    ...ASKED_JAPANESE },
  // T601: rinna's Llama 3 Youko 8B (Llama 3 8B trained on Japanese, Meta's tokenizer): the instruct one reads its own
  // template (the BOS, then Llama 3's turns with no system turn) and samples as its card (0.6, 0.9, a penalty of 1.1);
  // and the base one. mradermacher's Q8_0 GGUFs with the originals' vocabularies
  { group: "hf", id: "hf-llama-3-youko-8b-instruct", name: "rinna Llama 3 Youko 8B Instruct", note: "answers instructions · 日本語 / English · fetches 8.5 GB (GGUF) → int8 9.0 GB", japanese: true, converted: 9.0e9,
    ...ggufOf("mradermacher/llama-3-youko-8b-instruct-GGUF", "3574c58616493522c7d94e2fbe0309342ec4056b", "llama-3-youko-8b-instruct.Q8_0.gguf",
      "rinna/llama-3-youko-8b-instruct", "681390a11903461d2066dbb68ab8bc7f66f3eb67"), download: 8540772032,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 0.6, topp: 0.9, repetition_penalty: 1.1 },
    ...ASKED_JAPANESE },
  { group: "hf", id: "hf-llama-3-youko-8b", name: "rinna Llama 3 Youko 8B", note: "日本語 / English · fetches 8.5 GB (GGUF) → int8 9.0 GB", japanese: true, converted: 9.0e9,
    ...ggufOf("mradermacher/llama-3-youko-8b-GGUF", "22d2d9dc444414874ab405308c0d99a5f631dcc3", "llama-3-youko-8b.Q8_0.gguf",
      "rinna/llama-3-youko-8b", "6af890bc6294b8f311e25a1462fcd38554d95b8e"), download: 8540770592,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING, ...CONTINUES_JAPANESE },
  // T601: rinna's youri 7B chat (Llama 2 7B trained on Japanese, Llama 2's vocabulary: Japanese takes more tokens a
  // letter). No chat template: its card's turns, which are LINE's (LINE_SFT), with its temperature of 0.5
  { group: "hf", id: "hf-youri-7b-chat", name: "rinna youri 7B chat", note: "answers instructions · 日本語 / English · fetches 7.2 GB (GGUF) → int8 7.6 GB", japanese: true, converted: 7.6e9,
    ...ggufOf("mradermacher/youri-7b-chat-GGUF", "689eb667771650908f76850f08919148380d109d", "youri-7b-chat.Q8_0.gguf",
      "rinna/youri-7b-chat", "12c3e0e288efbdb525aa98abcab0c92d8445fcbc", "tokenizer.model"), download: 7161090816,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 0.5, topp: 1.0, repetition_penalty: 1.0 }, template: LINE_SFT,
    ...ASKED_JAPANESE },
  // T605: ELYZA's Llama 2 7B (2023), trained further on Japanese and taught to answer, and the fast one, whose
  // vocabulary has 13,043 more pieces for Japanese. No chat template: their card's turn (ELYZA_LLAMA2). mmnga's GGUFs,
  // the vocabulary of the originals (tokenizer.model; the fast one has tokenizer.json alone). The card's code is greedy;
  // the fast one's generation_config.json samples at 0.6 and a top-p of 0.9
  { group: "hf", id: "hf-elyza-japanese-llama-2-7b-instruct", name: "ELYZA-japanese-Llama-2 7B instruct",
    note: "answers instructions · 日本語 / English · fetches 7.2 GB (GGUF) → int8 7.6 GB", japanese: true, converted: 7.6e9,
    ...ggufOf("mmnga/ELYZA-japanese-Llama-2-7b-instruct-gguf", "2d708f9c52bde588049a494e95b986f5bedba76f", "ELYZA-japanese-Llama-2-7b-instruct-q8_0.gguf",
      "elyza/ELYZA-japanese-Llama-2-7b-instruct", "48fa08b3098a23d3671e09565499a4cfbaff1923", "tokenizer.model"), download: 7161089920,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING, template: ELYZA_LLAMA2,
    ...ASKED_JAPANESE },
  { group: "hf", id: "hf-elyza-japanese-llama-2-7b-fast-instruct", name: "ELYZA-japanese-Llama-2 7B fast instruct",
    note: "answers instructions · 日本語 / English · fetches 7.3 GB (GGUF) → int8 7.7 GB", japanese: true, converted: 7.7e9,
    ...ggufOf("mmnga/ELYZA-japanese-Llama-2-7b-fast-instruct-gguf", "0f0072a80fd0bebc6a49ee2f970df726513c10c6", "ELYZA-japanese-Llama-2-7b-fast-instruct-q8_0.gguf",
      "elyza/ELYZA-japanese-Llama-2-7b-fast-instruct", "89de33d1ad568855853196802aeaecd799c6586f"), download: 7274877600,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 0.6, topp: 0.9, repetition_penalty: 1.0 }, template: ELYZA_LLAMA2,
    ...ASKED_JAPANESE },
  // T603: Lightblue's DeepSeek-R1 distills taught to think in the language they are asked in (the converter reads
  // their template and BOS, <｜begin▁of▁sentence｜>, as for DeepSeek's own; their specials are written: LIGHTBLUE_R1;
  // their cards' temperature of 0.5 and repetition penalty of 1.1; mradermacher's GGUFs: mmnga's of the 7B says MIT
  // where the original says Apache-2.0), and ABEJA's Qwen2.5 7B trained on Japanese (Qwen2.5's template, its
  // generation_config.json's sampling)
  { group: "hf", id: "hf-deepseek-r1-qwen-7b-japanese", name: "Lightblue DeepSeek-R1 Distill Qwen 7B Japanese",
    note: "thinks before it answers · 日本語 · fetches 8.1 GB (GGUF) → int8 8.6 GB", japanese: true, thinks: true, converted: 8.6e9,
    ...ggufOf("mradermacher/DeepSeek-R1-Distill-Qwen-7B-Japanese-GGUF", "5bf184bf1ef65f5ff18bc92aeb8e2305e76184b3", "DeepSeek-R1-Distill-Qwen-7B-Japanese.Q8_0.gguf",
      "lightblue/DeepSeek-R1-Distill-Qwen-7B-Japanese", "f5f497038d5da4221631058ff1e9b9563fe539d2"), download: 8098525856,
    conversion: {}, options: LIGHTBLUE_R1, generation: { steps: 0, temperature: 0.5, topp: 1.0, repetition_penalty: 1.1 },
    prompt: "17 × 24 はいくつですか？考えてから答えてください。", placeholder: ASK_JAPANESE },
  // T610.3: CyberAgent's DeepSeek-R1 Distill Qwen 14B trained on Japanese (its int8 passes the 16 GiB a page gets:
  // T610). mmnga's Q4_K_M with llama.cpp's blocks kept as they are (as Qwen3 14B's); rebuilt: four bits are not held to
  // the original within 1e-3. The converter reads the BOS and the template itself (as DeepSeek's own distills, in
  // hf-classics.ts); the sampling of its generation_config.json
  { group: "hf", id: "hf-deepseek-r1-qwen-14b-japanese", name: "CyberAgent DeepSeek-R1 Distill Qwen 14B Japanese",
    note: "thinks before it answers · 日本語 · 4-bit weights · fetches 9.0 GB (GGUF), kept mostly as it is: 10.8 GB", japanese: true, thinks: true,
    ...ggufOf("mmnga/cyberagent-DeepSeek-R1-Distill-Qwen-14B-Japanese-gguf", "a8f469dc6c0da43dcb8fe8cc0d6702c7ea51733c",
      "cyberagent-DeepSeek-R1-Distill-Qwen-14B-Japanese-Q4_K_M.gguf",
      "cyberagent/DeepSeek-R1-Distill-Qwen-14B-Japanese", "cc1ebcc1e37521c3f4f69145ce922ca8f01e4cd0"), download: 8988110464,
    conversion: { dtype: "int8", blocks: true }, loaded: 10801599532, rebuilt: true, options: {}, generation: thinking,
    prompt: "17 × 24 はいくつですか？考えてから答えてください。", placeholder: ASK_JAPANESE },
  // T610.4: ABEJA's Qwen3 14B trained further for agents (a context of 256k by its config's yarn, kept as it says), the
  // two forms of Qwen3 14B's (its template is Qwen3's, enable_thinking and all) with its options and formats; its card
  // says ja alone. mmnga-o's Q4_K_M with llama.cpp's blocks kept as they are; rebuilt as Qwen3 14B's
  ...thinkingAndNot("hf-abeja-qwen3-14b-agentic", "ABEJA Qwen3 14B Agentic 256k v0.1",
    ggufOf("mmnga-o/ABEJA-Qwen3-14B-Agentic-256k-v0.1-gguf", "4bda31b7b9c3c7b170e06d98fcff28dd16d8a8dc",
      "ABEJA-Qwen3-14B-Agentic-256k-v0.1-Q4_K_M.gguf",
      "abeja/ABEJA-Qwen3-14B-Agentic-256k-v0.1", "c18c202ab2deefede0e50eabb8f3ede832eb9cdb"), 9001753696,
    "4-bit weights · fetches 9.0 GB (GGUF), kept mostly as it is: 10.9 GB",
    { languages: "日本語", options: QWEN3_FROM_IM_START, conversion: { dtype: "int8", blocks: true }, loaded: 10869609516, rebuilt: true },
    { thinking: QWEN3_THINKING_AFTER_START, atOnce: QWEN3_AT_ONCE_AFTER_START }),
  // T610.5: llm-jp-3.1's 13B instruct4, the next step of the 1.8B's ladder (every head its own keys and values, MHA: its
  // int8 passes the 16 GiB a page gets, T610), with the 1.8B's options, format and sampling. mmnga's Q4_K_M with
  // llama.cpp's blocks kept as they are (half of v and w2 widened to int8: 10.2 GB, where the IQ4_XS keeps every matrix
  // in 7.6 GB but wrote at about half the speed); rebuilt: four bits are not held to the original within 1e-3
  { group: "hf", id: "hf-llm-jp-3.1-13b-instruct4", name: "llm-jp-3.1 13B instruct4",
    note: "answers instructions · 日本語 / English · 4-bit weights · fetches 8.3 GB (GGUF), kept mostly as it is: 10.2 GB", japanese: true,
    ...ggufOf("mmnga/llm-jp-3.1-13b-instruct4-gguf", "7809b3c67450cc2f7dadf0f4fdc8bc56debc96bb", "llm-jp-3.1-13b-instruct4-Q4_K_M.gguf",
      "llm-jp/llm-jp-3.1-13b-instruct4", "da86a55d7a754d1a45bc2d860f8548841a84f42f"), download: 8346102464,
    conversion: { dtype: "int8", blocks: true }, loaded: 10181317676, rebuilt: true, options: llmJp, generation: JAPANESE_SAMPLING,
    template: LLM_JP_INSTRUCT, ...ASKED_JAPANESE },
  { group: "hf", id: "hf-deepseek-r1-qwen-1.5b-multilingual", name: "Lightblue DeepSeek-R1 Distill Qwen 1.5B Multilingual",
    note: "thinks before it answers · 日本語 / English and 36 more languages · fetches 1.9 GB (GGUF) → int8 2.0 GB", japanese: true, thinks: true, converted: 2.0e9,
    ...ggufOf("mradermacher/DeepSeek-R1-Distill-Qwen-1.5B-Multilingual-GGUF", "06eaa38aae801e83d2887cb2d06d4f84e8716f0e", "DeepSeek-R1-Distill-Qwen-1.5B-Multilingual.Q8_0.gguf",
      "lightblue/DeepSeek-R1-Distill-Qwen-1.5B-Multilingual", "9c9c7b64e4d7e2154db8ee4cae0e015d7fac5e82"), download: 1894533312,
    conversion: {}, options: LIGHTBLUE_R1, generation: { steps: 0, temperature: 0.5, topp: 1.0, repetition_penalty: 1.1 },
    prompt: "17 × 24 はいくつですか？考えてから答えてください。", placeholder: ASK_JAPANESE },
  { group: "hf", id: "hf-abeja-qwen2.5-7b-japanese", name: "ABEJA Qwen2.5 7B Japanese v0.1", note: "answers instructions · 日本語 · fetches 8.1 GB (GGUF) → int8 8.6 GB", japanese: true, converted: 8.6e9,
    ...ggufOf("mmnga/ABEJA-Qwen2.5-7b-Japanese-v0.1-gguf", "e9edf6f2d3a4890dac56d6dde158e388f7d2690c", "ABEJA-Qwen2.5-7b-Japanese-v0.1-Q8_0.gguf",
      "abeja/ABEJA-Qwen2.5-7b-Japanese-v0.1", "b0027a80acb4052482d4b55499100f568e937644"), download: 8098525568,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 0.7, topp: 0.8, top_k: 20, repetition_penalty: 1.05 },
    ...ASKED_JAPANESE },
  // T604: 2026's community 8Bs. DataPilot's ArrowCanaria (Llama 3.1 Swallow 8B v0.5 taught to chat, then GRPO: its
  // template, its card's sampling) and SousiOmine's Lumi v2 (llm-jp-4 8B base taught ChatML with thinking: its template,
  // whose default system turn it writes when there is none, and the maker's GGUF)
  { group: "hf", id: "hf-arrowcanaria-llama-8b-rl", name: "DataPilot ArrowCanaria Llama 8B RL v0.1",
    note: "answers instructions · 日本語 / English · fetches 8.5 GB (GGUF) → int8 9.0 GB", japanese: true, converted: 9.0e9,
    ...ggufOf("mradermacher/ArrowCanaria-Llama-8B-RL-v0.1-GGUF", "ec04d0610d5ef9a7d6c2e01e814023db6b3e7b9d", "ArrowCanaria-Llama-8B-RL-v0.1.Q8_0.gguf",
      "DataPilot/ArrowCanaria-Llama-8B-RL-v0.1", "2b487b422b5a30dbe5f4127cd6b60a15d25ad226"), download: 8540772256,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 0.7, topp: 0.9, repetition_penalty: 1.05 },
    prompt: "最近ちょっと疲れてるんだよね。何かリフレッシュできる方法ない？", placeholder: ASK_JAPANESE },
  { group: "hf", id: "hf-lumi-v2-llm-jp-4-8b", name: "SousiOmine Lumi v2 llm-jp-4 8B",
    note: "thinks before it answers · 日本語 / English · fetches 9.1 GB (GGUF) → int8 9.7 GB", japanese: true, thinks: true, converted: 9.7e9,
    ...ggufOf("SousiOmine/Lumi-v2-llm-jp-4-8b-GGUF", "820b4d43d7f89097d77073437cc53f11579793b1", "Lumi-v2-llm-jp-4-8b-Q8_0.gguf",
      "SousiOmine/Lumi-v2-llm-jp-4-8b", "0af15b25d14de36972c39501e883da7f07efbe61"), download: 9132701152,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING,
    prompt: "17 × 24 はいくつですか？考えてから答えてください。", placeholder: ASK_JAPANESE },
  // T602: Sakana AI's other models. TinySwallow 1.5B's base one (its tokenizer has Qwen2.5's chat template: the plain
  // text, with the BOS and stops beside it), Karamaru (Llama-3-ELYZA-JP 8B taught to answer in the Japanese of the Edo
  // period: its template's system turn, and its card's sampling) and EvoLLM-JP 7B's two (merges of Mistral 7B's, the
  // card's format by hand: EVOLLM; mradermacher's GGUFs, whose cards name the originals' licenses: mmnga's say unknown).
  // Not TAID-LLM 1.5B: transformers' original as much as the page's never stops and wanders off the question
  { group: "hf", id: "hf-tinyswallow-1.5b", name: "Sakana AI TinySwallow 1.5B", note: "日本語 · fetches 1.6 GB (GGUF) → int8 1.7 GB", japanese: true, converted: 1.7e9,
    ...ggufOf("mmnga/TinySwallow-1.5B-gguf", "717ac6b609f797f36cac88055beff8d8520f8d70", "TinySwallow-1.5B-Q8_0.gguf",
      "SakanaAI/TinySwallow-1.5B", "535d1322615c9f8171c3d60b10ef6955cc896fe9"), download: 1646572992,
    conversion: {}, options: QWEN3_OWN_BOS, generation: JAPANESE_SAMPLING, template: "{prompt}", ...CONTINUES_JAPANESE },
  { group: "hf", id: "hf-llama-3-karamaru-v1", name: "Sakana AI Llama 3 Karamaru v1", note: "answers in the Japanese of the Edo period · 日本語 · fetches 8.5 GB (GGUF) → int8 9.0 GB", japanese: true, converted: 9.0e9,
    ...ggufOf("mradermacher/Llama-3-Karamaru-v1-GGUF", "84ad8f4021eaa476e25d4f943504cddd4260f966", "Llama-3-Karamaru-v1.Q8_0.gguf",
      "SakanaAI/Llama-3-Karamaru-v1", "17411929aa0ef76daa51e7c0d0b986d65c877a58"), download: 8540772576,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 0.6, topp: 0.9, top_k: 50, repetition_penalty: 1.1 },
    ...ASKED_JAPANESE },
  { group: "hf", id: "hf-evollm-jp-a-v1-7b", name: "Sakana AI EvoLLM-JP-A v1 7B", note: "answers instructions · 日本語 · fetches 7.7 GB (GGUF) → int8 8.1 GB", japanese: true, converted: 8.1e9,
    ...ggufOf("mradermacher/EvoLLM-JP-A-v1-7B-GGUF", "028368384460dd87549e789955894c369a93772d", "EvoLLM-JP-A-v1-7B.Q8_0.gguf",
      "SakanaAI/EvoLLM-JP-A-v1-7B", "a8b1356458c9883147c3aeffc1a2e51c99bfe70b", "tokenizer.model"), download: 7695858080,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING, template: EVOLLM, ...ASKED_JAPANESE },
  { group: "hf", id: "hf-evollm-jp-v1-7b", name: "Sakana AI EvoLLM-JP v1 7B", note: "answers instructions · 日本語 · fetches 7.7 GB (GGUF) → int8 8.1 GB", japanese: true, converted: 8.1e9,
    ...ggufOf("mradermacher/EvoLLM-JP-v1-7B-GGUF", "a498d0ca5ec60a8ca0e48cfd177df004884b9351", "EvoLLM-JP-v1-7B.Q8_0.gguf",
      "SakanaAI/EvoLLM-JP-v1-7B", "a7acd2604d3e9f0fca2987d2448ff5dc19778c21", "tokenizer.model"), download: 7695858048,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING, template: EVOLLM, ...ASKED_JAPANESE },
  // T607.1: DataPilot's ArrowPro-7B-KUJIRA, from NTQAI's chatntq-ja-7b-v1.0 (Mistral 7B), made for chat and to hold
  // against prompt injection. No chat template: its card's turn (ARROWPRO) and its sampling (1.0, top-p 0.95). mmnga's
  // Q8_0 with the original's vocabulary
  { group: "hf", id: "hf-arrowpro-7b-kujira", name: "DataPilot ArrowPro 7B KUJIRA", note: "answers instructions · 日本語 · fetches 7.7 GB (GGUF) → int8 8.1 GB", japanese: true, converted: 8.1e9,
    ...ggufOf("mmnga/DataPilot-ArrowPro-7B-KUJIRA-gguf", "257e00a4e425aa143494ae12c54b4f9429b713f8", "DataPilot-ArrowPro-7B-KUJIRA-Q8_0.gguf",
      "DataPilot/ArrowPro-7B-KUJIRA", "755e478ac9404cdd551126e20ea055dfa42ddd1d"), download: 7695857376,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 1.0, topp: 0.95, repetition_penalty: 1.0 }, template: ARROWPRO,
    ...ASKED_JAPANESE },
  // T607.2: LocalNovelLLM-project's Vecteus v1, a Mistral 7B made to write novels (merges and LoRA on Japanese and
  // English, NSFW too by its card). Its tokenizer's template (USER: … ASSISTANT:) by the converter, with the BOS; the
  // card samples as transformers' default (1.0, no top-p). mmnga's Q8_0 with the original's vocabulary
  { group: "hf", id: "hf-vecteus-v1", name: "LocalNovelLLM-project Vecteus v1", note: "writes stories · 日本語 / English · fetches 7.7 GB (GGUF) → int8 8.1 GB", japanese: true, converted: 8.1e9,
    ...ggufOf("mmnga/Vecteus-v1-gguf", "59df491bb68ce3bc6879c3b292942e4c57274d9b", "Vecteus-v1-Q8_0.gguf",
      "Local-Novel-LLM-project/Vecteus-v1", "d3375ec5f7e149916e44cb0d47c8bda30b986f50", "tokenizer.model"), download: 7695857344,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 1.0, topp: 1.0, repetition_penalty: 1.0 },
    prompt: "猫が主人公の短い物語を書いてください。", placeholder: ASK_JAPANESE },
  // T607.3: nitky's Oumuamua 7B instruct v2, a merge of Mistral 7B models over Swallow-MS's Japanese vocabulary (42,800).
  // No chat template: its card's turn (OUMUAMUA) and its sampling (temperature 0.1). mradermacher's Q8_0 with the
  // original's vocabulary
  { group: "hf", id: "hf-oumuamua-7b-instruct-v2", name: "nitky Oumuamua 7B instruct v2", note: "answers instructions · 日本語 / English · fetches 7.8 GB (GGUF) → int8 8.2 GB", japanese: true, converted: 8.2e9,
    ...ggufOf("mradermacher/Oumuamua-7b-instruct-v2-GGUF", "b5ba02aa55bd31d2365354b492500229535bb592", "Oumuamua-7b-instruct-v2.Q8_0.gguf",
      "nitky/Oumuamua-7b-instruct-v2", "315cee7d10fd84a130ab0973942ff76bb1582c49"), download: 7790108960,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 0.1, topp: 1.0, repetition_penalty: 1.0 }, template: OUMUAMUA,
    ...ASKED_JAPANESE },
  // T607.4: umiyuki's Umievo-itr012-Gleipnir-7B, an evolutionary merge of four Japanese Mistral 7B models (Vecteus v1
  // among them). No chat template: its card's turn (GLEIPNIR) and its sampling (1.0, top-p 0.95). mmnga's Q8_0 with the
  // original's vocabulary
  { group: "hf", id: "hf-umievo-gleipnir-7b", name: "umiyuki Umievo itr012 Gleipnir 7B", note: "answers instructions · 日本語 · fetches 7.7 GB (GGUF) → int8 8.1 GB", japanese: true, converted: 8.1e9,
    ...ggufOf("mmnga/umiyuki-Umievo-itr012-Gleipnir-7B-gguf", "322aacfb4932771d2e7520a90c3b1558ffb5d7a6", "umiyuki-Umievo-itr012-Gleipnir-7B-Q8_0.gguf",
      "umiyuki/Umievo-itr012-Gleipnir-7B", "5187cc9e441f3d876eda345f52f53eda949c5aee"), download: 7695857408,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 1.0, topp: 0.95, repetition_penalty: 1.0 }, template: GLEIPNIR,
    ...ASKED_JAPANESE },
  ...HF_JAPANESE_LARGE_MORE,
];
