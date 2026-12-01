// T773: second half of large Japanese Hugging Face entries split from hf-japanese-large.ts.
// From Hugging Face, converted in the browser: the models that write Japanese, of 7B and more (T643.24: split from
// hf-japanese.ts as they stood, from Qwen2.5 7B Instruct on; a few smaller ones added later are among them).
import { ASKED_JAPANESE, JAPANESE, ASK_JAPANESE, CONTINUES_JAPANESE, ELYZA, HARMONY_AFTER_START, HARMONY_THINKING, HARMONY_THINKING_AFTER_START, QWEN3_AT_ONCE_AFTER_START, QWEN3_FROM_IM_START, QWEN3_THINKING_AFTER_START, RAKUTEN_UNTRIMMED, STABLELM_GAMMA, SWALLOW_MS, UNPHI4, UNPHI4_AFTER_START, harmonyFromStart, harmonyThinking, harmonyThinkingFromStart } from "./formats.ts";
import { JAPANESE_SAMPLING, thinking } from "./sampling.ts";
import { ggufOf, plamo3Translate, thinkingAndNot } from "./builders.ts";
import type { Entry } from "./builders.ts";


export const HF_JAPANESE_LARGE_MORE: Entry[] = [
  // T600: RakutenAI 7B's instruct (the chat's format untrimmed, as its card gives it by hand: no template) and base ones,
  // mradermacher's Q8_0 GGUFs as the chat's
  { group: "hf", id: "hf-rakutenai-7b-instruct", name: "RakutenAI 7B instruct", note: "answers instructions · 日本語 / English · fetches 7.8 GB (GGUF) → int8 8.3 GB", japanese: true, converted: 8.3e9,
    ...ggufOf("mradermacher/RakutenAI-7B-instruct-GGUF", "3cc5940c04443a36791f79ffd8814cfb90d2ff97", "RakutenAI-7B-instruct.Q8_0.gguf",
      "Rakuten/RakutenAI-7B-instruct", "eb48a29043cda2dba50c088556f0ee411badcf2e", "tokenizer.model"), download: 7835495936,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING, template: RAKUTEN_UNTRIMMED,
    ...ASKED_JAPANESE },
  { group: "hf", id: "hf-rakutenai-7b", name: "RakutenAI 7B", note: "日本語 / English · fetches 7.8 GB (GGUF) → int8 8.3 GB", japanese: true, converted: 8.3e9,
    ...ggufOf("mradermacher/RakutenAI-7B-GGUF", "1923f28f1f2fc603cd661999c93090a090296a0b", "RakutenAI-7B.Q8_0.gguf",
      "Rakuten/RakutenAI-7B", "eb61524c1ab1a7c656457bd68be4a423371cbacb", "tokenizer.model"), download: 7835495872,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING, ...CONTINUES_JAPANESE },
  // T600: Stability AI's Japanese StableLM Gamma 7B (a Mistral 7B trained on Japanese), its instruct one in its card's
  // format (STABLELM_GAMMA) and sampling, and its base one; Q8_0 GGUFs with the originals' vocabularies (the instruct one's
  // of 2024-11: TheBloke's of 2023-10 holds the weights before Stability AI's update of 2024-01-24)
  { group: "hf", id: "hf-japanese-stablelm-instruct-gamma-7b", name: "Stability AI Japanese StableLM Instruct Gamma 7B",
    note: "answers instructions · 日本語 · fetches 7.7 GB (GGUF) → int8 8.1 GB", japanese: true, converted: 8.1e9,
    ...ggufOf("featherless-ai-quants/stabilityai-japanese-stablelm-instruct-gamma-7b-GGUF", "91ce351b24bd0cf8cd4707d2b62bd20996364050",
      "stabilityai-japanese-stablelm-instruct-gamma-7b-Q8_0.gguf",
      "stabilityai/japanese-stablelm-instruct-gamma-7b", "bb4590d461327a6d63f52a5cdbaa64cfceabbb4a", "tokenizer.model"), download: 7695857856,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 1.0, topp: 0.95, repetition_penalty: 1.0 }, template: STABLELM_GAMMA,
    ...ASKED_JAPANESE },
  { group: "hf", id: "hf-japanese-stablelm-base-gamma-7b", name: "Stability AI Japanese StableLM Base Gamma 7B", note: "日本語 · fetches 7.7 GB (GGUF) → int8 8.1 GB", japanese: true, converted: 8.1e9,
    ...ggufOf("mmnga/japanese-stablelm-base-gamma-7b-gguf", "9d14a6b269fcb8190ec9c8b2a29803d24803f800", "japanese-stablelm-base-gamma-7b-q8_0.gguf",
      "stabilityai/japanese-stablelm-base-gamma-7b", "ffc474da0e4f5dbb9db54e96a94a22c081fc7fbf", "tokenizer.model"), download: 7695857280,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING, ...CONTINUES_JAPANESE },
  { group: "hf", id: "hf-swallow-ms-7b-instruct", name: "Science Tokyo Swallow-MS 7B instruct", note: "answers instructions · 日本語 / English · fetches 7.8 GB (GGUF) → int8 8.2 GB", japanese: true, converted: 8.2e9,
    ...ggufOf("mmnga/tokyotech-llm-Swallow-MS-7b-instruct-v0.1-gguf", "cb9ab1c831cfdb8f56371f0ba94806df0fabd518", "tokyotech-llm-Swallow-MS-7b-instruct-v0.1-Q8_0.gguf",
    "tokyotech-llm/Swallow-MS-7b-instruct-v0.1", "008d006f9065e37e39e31bf117ae8689390953e8", "tokenizer.model"), download: 7790109536,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING, template: SWALLOW_MS,
    ...ASKED_JAPANESE },
  // Swallow's own chat_template is read (T73): a Japanese system message, and a second BOS before the user's turn,
  // as the real Jinja writes it (the same IDs as the real Jinja and tokenizers, T132)
  { group: "hf", id: "hf-llama-3.1-swallow-8b-instruct", name: "Science Tokyo Llama 3.1 Swallow 8B Instruct", note: "answers instructions · 日本語 / English · fetches 8.5 GB (GGUF) → int8 9.0 GB", japanese: true, converted: 9.0e9,
    ...ggufOf("mmnga/Llama-3.1-Swallow-8B-Instruct-v0.5-gguf", "dc00f584312c641eb7af415f7f44bcc4487350cb", "Llama-3.1-Swallow-8B-Instruct-v0.5-Q8_0.gguf",
    "tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5", "b1f8317099a97e790ec872c1225ca155979b4816"), download: 8540772672,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING, ...ASKED_JAPANESE },
  { group: "hf", id: "hf-llm-jp-4-8b-instruct", name: "llm-jp-4 8B instruct", note: "answers instructions · 日本語 / English · fetches 9.1 GB (GGUF) → int8 9.7 GB", japanese: true, converted: 9.7e9,
    ...ggufOf("mmnga-o/llm-jp-4-8b-instruct-gguf", "7ae4da12cee2f109509cb8e1d01cf8a0f1a5fbc1", "llm-jp-4-8b-instruct-Q8_0.gguf",
    "llm-jp/llm-jp-4-8b-instruct", "098f2b2cf33021eba19a6d3582aa3d071ccc0aff"), download: 9132708384,
    conversion: {}, options: harmonyFromStart, generation: JAPANESE_SAMPLING, template: HARMONY_AFTER_START,
    ...ASKED_JAPANESE },
  // T592.2: llm-jp-4 8B thinking, the instruct's sibling that thinks in harmony's analysis channel (T592.1), with the
  // reasoning effort its template says by default (medium) and the sampling of the entries that think (its card names
  // none)
  { group: "hf", id: "hf-llm-jp-4-8b-thinking", name: "llm-jp-4 8B thinking", note: "thinks before it answers · 日本語 / English · fetches 9.1 GB (GGUF) → int8 9.7 GB", japanese: true, thinks: true, converted: 9.7e9,
    ...ggufOf("mmnga-o/llm-jp-4-8b-thinking-gguf", "d10eb8c8470f89b2082e793a5ffa086a402a23fc", "llm-jp-4-8b-thinking-Q8_0.gguf",
    "llm-jp/llm-jp-4-8b-thinking", "fc7c15c262710016c19bcda4372a96ff68875846"), download: 9132708672,
    conversion: {}, options: harmonyThinkingFromStart, generation: thinking, template: HARMONY_THINKING_AFTER_START,
    ...ASKED_JAPANESE },
  // T304: llm-jp-4.1 8B thinking, of the same form, format and sampling as 4's. Its makers give a Q4_K_M and a BF16 alone
  // (no Q8_0 yet: the owner's choice of 2026-10-31 is to take the Q4_K_M now with llama.cpp's blocks kept as they are, and the Q8_0
  // when there is one); rebuilt: four bits are not held to the original within 1e-3
  { group: "hf", id: "hf-llm-jp-4.1-8b-thinking", name: "llm-jp-4.1 8B thinking",
    note: "thinks before it answers · 日本語 / English · 4-bit weights · fetches 5.5 GB (GGUF), kept mostly as it is: 6.4 GB", japanese: true, thinks: true,
    ...ggufOf("llm-jp/llm-jp-4.1-8b-thinking-gguf", "7e48aef0e5bd12168494267608deff5e18302884", "llm-jp-4.1-8b-thinking-Q4_K_M.gguf",
    "llm-jp/llm-jp-4.1-8b-thinking", "7c19bc90e49b717381e4f474ee95964c05217a28"), download: 5499918304,
    conversion: { dtype: "int8", blocks: true }, loaded: 6418383916, rebuilt: true, options: harmonyThinking, generation: thinking,
    template: HARMONY_THINKING, ...ASKED_JAPANESE },
  // T250: three more of 8B. ELYZA's Llama 3 with its card's system message. Shisa V2.1's Qwen3 8B, whose template
  // answers at once unless told to think (the other way round from Qwen3's); CAT-Thinking, from Qwen3 Swallow, which
  // thinks in Japanese before it answers (Qwen3's template). Neither of the two names a BOS. CAT-Thinking's options are
  // QWEN3_OWN_BOS and its format the converter's reading of the template. Shisa's sampling is its generation_config.json's;
  // CAT-Thinking's is its card's (0.8 and 0.95, and "to mitigate the probability of repetition, we find
  // repetition_penalty=1.05 or larger to be useful").
  // Shisa's BOS is QWEN3_FROM_IM_START's: with <|endoftext|> in front its own answers to five questions were 67% higher in
  // perplexity, the likeliest next token differed at one in four, and all five answers written again parted within the
  // first 12 tokens (the first hedged where the real IDs answer); plain text 54% higher (the review, tests/runtime/answer_check.ts
  // and tests/runtime/start_check.ts).
  // CAT-Thinking's GGUF is mmnga-o's: mradermacher's Q8_0 has 256 tensors 0.1 to 0.4% from the nearest of the original's
  // (tests/eval/gguf_check.py tensors: not the pinned original's weights). The original was uploaded in float32 on 2026-05-28
  // and "converted to bf16 from float32" on 2026-05-29 (the pinned revision holds the bf16): mradermacher's GGUF is of
  // 2026-05-28, mmnga-o's of 2026-06-02, which is llama.cpp's Q8_0 of the pinned weights (0 off the nearest reference)
  // T594: Tanuki-8B, made from scratch by the volunteers of the University of Tokyo's Matsuo Lab (GENIAC), its SFT and
  // DPO. A Llama with llm-jp-3's form of Unigram tokenizer.json; the template (Alpaca in Japanese, with its default system
  // sentence) is read by the converter's jinja2 as transformers reads it (full-width spaces inside its {{ }}).
  // The GGUF is the makers' team's Q8_0 (the card says its GGUFs may be worse: gguf_check.py tensors against the original)
  { group: "hf", id: "hf-tanuki-8b-dpo-v1.0", name: "Matsuo Lab Tanuki 8B", note: "answers instructions · 日本語 / English · fetches 8.0 GB (GGUF) → int8 8.5 GB", japanese: true, converted: 8.5e9,
    ...ggufOf("team-hatakeyama-phase2/Tanuki-8B-dpo-v1.0-GGUF", "d3e6436bf6256612bf9c7f8647826b326f7e07e8", "Tanuki-8B-dpo-v1.0-Q8_0.gguf",
      "weblab-GENIAC/Tanuki-8B-dpo-v1.0", "e2f8d17243f709043b18c24d88c3d7853749859c"), download: 7984193888,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 0.5, topp: 1.0, repetition_penalty: 1.0 },
    ...ASKED_JAPANESE },
  { group: "hf", id: "hf-llama-3-elyza-jp-8b", name: "Llama-3-ELYZA-JP 8B", note: "answers instructions · 日本語 / English · fetches 8.5 GB (GGUF) → int8 9.0 GB", japanese: true, converted: 9.0e9,
    ...ggufOf("mmnga/Llama-3-ELYZA-JP-8B-gguf", "1a5f8f625074ccb91568fa858402dc43c5170856", "Llama-3-ELYZA-JP-8B-Q8_0.gguf",
      "elyza/Llama-3-ELYZA-JP-8B", "e6c316496ee7d9a11710c50229e8cb39b6b0a4a3"), download: 8540770592,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING, template: ELYZA, ...ASKED_JAPANESE },
  { group: "hf", id: "hf-shisa-v2.1-qwen3-8b", name: "Shisa V2.1 Qwen3 8B", note: "answers at once · 日本語 / English · fetches 8.7 GB (GGUF) → int8 9.2 GB", japanese: true, converted: 9.2e9,
    ...ggufOf("mradermacher/shisa-v2.1-qwen3-8b-GGUF", "9b9187f69adca28b8e2b9490b2c151fcb85c0df6", "shisa-v2.1-qwen3-8b.Q8_0.gguf",
      "shisa-ai/shisa-v2.1-qwen3-8b", "0b0fe7c76dac910510ccd04fc807fdbdbc2fc16e"), download: 8709519392,
    conversion: {}, options: QWEN3_FROM_IM_START, template: QWEN3_AT_ONCE_AFTER_START,
    generation: thinking,
    ...ASKED_JAPANESE },
  // T607.5: AXCXEPT's Qwen3-EZO-8B-beta, Qwen3 8B trained further for multi-turn chat (its card: MT-Bench 9.08, JMT-Bench
  // 8.87). Its chat template is an older copy of Qwen3's (the same one turn), its generation_config.json Qwen3's thinking
  // sampling: twice as Qwen3 8B is, with the 8B's BOS (<|im_start|>) and formats. mradermacher's Q8_0 with the
  // original's vocabulary
  ...thinkingAndNot("hf-qwen3-ezo-8b-beta", "AXCXEPT Qwen3 EZO 8B beta",
    ggufOf("mradermacher/Qwen3-EZO-8B-beta-GGUF", "1867b17511f6bb9659fc7b6f585cae4a62bdcac7", "Qwen3-EZO-8B-beta.Q8_0.gguf",
      "AXCXEPT/Qwen3-EZO-8B-beta", "c7458182662d2fa15da5e41a17427319e6f265f5"), 8709519008,
    "fetches 8.7 GB (GGUF) → int8 9.2 GB",
    { converted: 9.2e9, options: QWEN3_FROM_IM_START }, { thinking: QWEN3_THINKING_AFTER_START, atOnce: QWEN3_AT_ONCE_AFTER_START }),
  // T607.8: Aratako's Qwen3 8B RP v0.1, Qwen3 8B tuned for role-play in Japanese (its card sets the character in the
  // system turn, which the page does not send: the visitor sets it in the message). Its chat template is the one of
  // Qwen3 EZO 8B beta (an older copy of Qwen3's); its card's code leaves enable_thinking out and answers at once, with no
  // thought, so one entry with that format (the template's own, after <|im_start|>), the 8B's BOS, and the card's
  // temperature 0.5 (no top-p). Aratako's own Q8_0 with the original's vocabulary
  { group: "hf", id: "hf-qwen3-8b-rp-v0.1", name: "Aratako Qwen3 8B RP v0.1", note: "plays a role · 日本語 · fetches 8.7 GB (GGUF) → int8 9.2 GB", japanese: true, converted: 9.2e9,
    ...ggufOf("Aratako/Qwen3-8B-RP-v0.1-GGUF", "ff4bdc6cb369912f59bf369d3f6d47677dd83abe", "Qwen3-8B-RP-v0.1-Q8_0.gguf",
      "Aratako/Qwen3-8B-RP-v0.1", "aacfb07d1a7293054ad47ac3de98644ab237b7bd"), download: 8709518336,
    conversion: {}, options: QWEN3_FROM_IM_START, template: QWEN3_THINKING_AFTER_START,
    generation: { steps: 0, temperature: 0.5, topp: 1.0, repetition_penalty: 1.0 },
    prompt: "あなたは魔法学校の新入生「桜」です。桜として、初めて会ったクラスメイトに自己紹介してください。", placeholder: ASK_JAPANESE },
  // T656: two Mistral NeMo 12B of Japanese (Tekken's pre-tokenizer: T611). CyberAgent's, Mistral NeMo trained further
  // on Japanese, in ChatML after <s> (the converter reads its template, BOS and all; its stops <s> and <|im_end|>), at its
  // card's temperature of 0.5; Shisa V2's, Mistral NeMo Instruct 2407 tuned on its Japanese and English data, in NeMo's
  // own [INST] format (the converter's), at the list's Japanese sampling (its card: a top-p of 0.9 against tokens of
  // another language). The Q8_0 GGUFs of QuantFactory and mradermacher with the originals' vocabularies. Each int8 with
  // its forward pass at a context of 4096 is 15.45 GiB, under the 16 GiB of a 64-bit memory (T611)
  { group: "hf", id: "hf-mistral-nemo-japanese-instruct-2408", name: "CyberAgent Mistral NeMo Japanese Instruct 2408", note: "answers instructions · 日本語 / English · fetches 13.0 GB (GGUF) → int8 13.8 GB", japanese: true, converted: 13.8e9,
    ...ggufOf("QuantFactory/Mistral-Nemo-Japanese-Instruct-2408-GGUF", "f85f4a1794ea316ee0f4b1931810c94cfe7c71c0", "Mistral-Nemo-Japanese-Instruct-2408.Q8_0.gguf",
      "cyberagent/Mistral-Nemo-Japanese-Instruct-2408", "8591f78522a5d651209fc9f354c848508db7a3eb"), download: 13022390944,
    conversion: {}, options: {}, generation: { steps: 0, temperature: 0.5, topp: 1.0, repetition_penalty: 1.0 },
    ...ASKED_JAPANESE },
  { group: "hf", id: "hf-shisa-v2-mistral-nemo-12b", name: "Shisa V2 Mistral NeMo 12B", note: "answers instructions · 日本語 / English · fetches 13.0 GB (GGUF) → int8 13.8 GB", japanese: true, converted: 13.8e9,
    ...ggufOf("mradermacher/shisa-v2-mistral-nemo-12b-GGUF", "d99e19bd10bc80adba7d0ff698aa598d1dcf4fde", "shisa-v2-mistral-nemo-12b.Q8_0.gguf",
      "shisa-ai/shisa-v2-mistral-nemo-12b", "63f3d399b0013b868fa1bcd006bf45490cc1579c"), download: 13022373632,
    conversion: {}, options: {}, generation: JAPANESE_SAMPLING, ...ASKED_JAPANESE },
  // T610.2: Shisa V2.1's 14B, Phi-4 made into a Llama (its int8 passes the 16 GiB a page gets: T610). mradermacher's
  // Q4_K_M with llama.cpp's blocks kept as they are (as Qwen3 14B's); rebuilt: four bits are not held to the original
  // within 1e-3. Its format by hand, as the converter reads it but with the prompt trimmed (UNPHI4)
  { group: "hf", id: "hf-shisa-v2.1-unphi4-14b", name: "Shisa V2.1 unphi4 14B", note: "answers instructions · 日本語 / English · 4-bit weights · fetches 8.9 GB (GGUF), kept mostly as it is: 10.7 GB", japanese: true,
    ...ggufOf("mradermacher/shisa-v2.1-unphi4-14b-GGUF", "3f3044899c094d10d71e4a2c51c85c77cd330633", "shisa-v2.1-unphi4-14b.Q4_K_M.gguf",
      "shisa-ai/shisa-v2.1-unphi4-14b", "fb2ae1891b6296fc2ecb4c2399912ef2caed4719"), download: 8890306688,
    conversion: { dtype: "int8", blocks: true }, loaded: 10748285996, rebuilt: true, options: UNPHI4, template: UNPHI4_AFTER_START,
    generation: JAPANESE_SAMPLING,
    ...ASKED_JAPANESE },
  { group: "hf", id: "hf-cat-thinking-8b", name: "CyberAgent CAT-Thinking 8B", note: "thinks in Japanese before it answers · 日本語 / English · fetches 8.7 GB (GGUF) → int8 9.2 GB", japanese: true, thinks: true, converted: 9.2e9,
    ...ggufOf("mmnga-o/CAT-Thinking-8B-gguf", "d1747e658749aa7a67858914f0a60a2364172c2b", "CAT-Thinking-8B-Q8_0.gguf",
      "cyberagent/CAT-Thinking-8B", "0337f7bcf8d5e6dc08610e205bfe01d566e17669"), download: 8709518944,
    // T399 (the owner's choice, 2026-11-26): its BOS and format the converter's, <|im_start|> and the template after it
    // (the real IDs). Its files name no <|endoftext|>, so the converter stops at <|im_end|> alone: the stops are said,
    // as every Qwen3 of the list stops
    conversion: {}, options: { stop_tokens: [151643, 151645] },
    generation: { steps: 0, temperature: 0.8, topp: 0.95, repetition_penalty: 1.05 },
    ...ASKED_JAPANESE },
  // T649.3: PFN's PLaMo 3 Translate (PFN and NICT's PLaMo 3 trained to translate), three sizes, each both ways (T649.4:
  // the original's revision, then its Q4_K_M GGUF's)
  plamo3Translate("0.8B", "cc8e88169807d5a272e8ff06db12eb0129b67f81", "dbeb0856cb0b004b484f190bb71dd65876297013", 573123200, 710892588),
  plamo3Translate("2B", "355637cc04db67195ba87a97da85eaf1d52a22e8", "232fbd7916519edecddfdae0beae7e76fe70453f", 1807199392, 2270399532),
  plamo3Translate("8B", "681bd55cf01f5412aab8881e6a4a276c948fabc1", "2234f168757f570714b333049c9d018161ec5277", 5280442080, 6634161196),
  // T671: the Q2_K of the two smaller sizes, for a phone (the same revisions; download and loaded as above)
  plamo3Translate("0.8B", "cc8e88169807d5a272e8ff06db12eb0129b67f81", "dbeb0856cb0b004b484f190bb71dd65876297013", 410135168, 597867564, "Q2_K"),
  plamo3Translate("2B", "355637cc04db67195ba87a97da85eaf1d52a22e8", "232fbd7916519edecddfdae0beae7e76fe70453f", 1225608352, 1875586092, "Q2_K"),
  // T657: PFN's PLaMo 3 NICT 2B & 8B base (gated originals; mmnga-o's Q8_0 GGUFs with Translate's vocabulary and T684
  // config overrides: context 4096, no yarn, EOS 2; rebuilt: not held to the gated original by gguf_check.py)
  { group: "hf", id: "hf-plamo-3-nict-2b-base", name: "PFN PLaMo 3 NICT 2B base",
    note: "continues text · 日本語 / English · fetches 2.8 GB (GGUF) → int8 2.9 GB, Built with PLaMo", japanese: true, converted: 2.9e9,
    original: "pfnet/plamo-3-translate-2b",
    hf: { repo: "mmnga-o/plamo-3-nict-2b-base-gguf", revision: "0b028e355d6847732cef68a7d49757b9cde3a784", weights: "plamo-3-nict-2b-base-Q8_0.gguf",
      vocabulary: { repo: "pfnet/plamo-3-translate-2b", revision: "355637cc04db67195ba87a97da85eaf1d52a22e8", tokenizer: "tokenizer.jsonl",
        overrides: { max_position_embeddings: 4096, rope_scaling_factor: 1, eos_token_id: 2 } } },
    download: 2769399808, conversion: {}, rebuilt: true, options: { bos: 1, stop_tokens: [2] },
    generation: JAPANESE_SAMPLING, prompt: "今日の天気は", placeholder: JAPANESE },
  { group: "hf", id: "hf-plamo-3-nict-8b-base", name: "PFN PLaMo 3 NICT 8B base",
    note: "continues text · 日本語 / English · fetches 8.6 GB (GGUF) → int8 9.1 GB, Built with PLaMo", japanese: true, converted: 9.1e9,
    original: "pfnet/plamo-3-translate-8b",
    hf: { repo: "mmnga-o/plamo-3-nict-8b-base-gguf", revision: "e4b163b3a62041244c1e27f842a665fcafece191", weights: "plamo-3-nict-8b-base-Q8_0.gguf",
      vocabulary: { repo: "pfnet/plamo-3-translate-8b", revision: "681bd55cf01f5412aab8881e6a4a276c948fabc1", tokenizer: "tokenizer.jsonl",
        overrides: { max_position_embeddings: 4096, rope_scaling_factor: 1, eos_token_id: 2 } } },
    download: 8601238080, conversion: {}, rebuilt: true, options: { bos: 1, stop_tokens: [2] },
    generation: JAPANESE_SAMPLING, prompt: "今日の天気は", placeholder: JAPANESE },
];
