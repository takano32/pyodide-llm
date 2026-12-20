# 全モデルファミリー対応状況マトリクス

`src/python/convert/families/__init__.py` の `FAMILIES` に登録された全 **154 ファミリー**について、`safetensors` / `GGUF` / `engine.layout.LAYOUTS` の対応状況を一覧化したリファレンスです（T3123）。

- 契約テスト: `tests/unit/test_family_support_matrix.py`（`FAMILIES.keys()` と本表の 1 対 1 一致・重複なし・各列の整合性を検証）
- 集計（2026-12-18 時点）: 登録ファミリー **154** / GGUF direct **120** / GGUF delegated **34** / GGUF none **0** / `LAYOUTS` 定義済み **154/154**（`engine.layouts.LAYOUTS` 総数 **54**）
- 列の定義:
  - `family`: `config.json` の `model_type`（`FAMILIES` キー）
  - `title`: 拒否メッセージ・ドキュメント上の表示名（`Family.title`）
  - `safetensors`: `sources` / `check` による safetensors 変換対応（`yes` / `yes (renamed)`）
  - `gguf`: GGUF 変換経路（`direct (<arch>)` / `delegated (<target>)` / `none`）
  - `layout`: `Family.arch` が `engine.layout.LAYOUTS` に存在するか（`yes (<arch>)` / `no (<arch>)`）
  - `notes`: `renamed`, `free_heads`, `scaled`, `per_layer_turns`, `custom_rope_table`, `gguf_marks`, `gguf_rope_freqs`, 独自 `classifier` などの特記事項

## 対応一覧

| family | title | safetensors | gguf | layout | notes |
| --- | --- | --- | --- | --- | --- |
| `llama` | Llama | yes | direct (`llama`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `mistral` | Mistral | yes (renamed) | delegated (`llama`) | yes (`llama`) | renamed in normalize(), GGUF delegates to `llama`, free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `granite` | Granite | yes | direct (`granite`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `smollm3` | SmolLM3 | yes | direct (`smollm3`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `qwen` | Qwen | yes | direct (`qwen`) | yes (`llama`) | - |
| `qwen2` | Qwen2 | yes | direct (`qwen2`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn) |
| `qwen3` | Qwen3 | yes | direct (`qwen3`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn) |
| `qwen3_moe` | Qwen3 MoE | yes | direct (`qwen3moe`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn) |
| `ergo` | Ergo | yes | direct (`ergo`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn) |
| `mixtral` | Mixtral | yes | direct (`mixtral`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `qwen3_5_text` | Qwen3.5 | yes | direct (`qwen35`) | yes (`qwen35`) | free_heads, gguf_marks |
| `qwen3_5` | Qwen3.5 | yes (renamed) | delegated (`qwen3_5_text`) | yes (`qwen35`) | renamed in normalize(), GGUF delegates to `qwen3_5_text`, free_heads, gguf_marks |
| `qwen3_5_moe_text` | Qwen3.5 MoE | yes | direct (`qwen35moe`) | yes (`qwen35`) | free_heads, gguf_marks |
| `qwen3_5_moe` | Qwen3.5 MoE | yes (renamed) | delegated (`qwen3_5_moe_text`) | yes (`qwen35`) | renamed in normalize(), GGUF delegates to `qwen3_5_moe_text`, free_heads, gguf_marks |
| `qwen4exp_text` | Qwen4 | yes | direct (`qwen4exp`) | yes (`qwen35`) | free_heads, gguf_marks |
| `qwen4exp` | Qwen4 | yes (renamed) | delegated (`qwen4exp_text`) | yes (`qwen35`) | renamed in normalize(), GGUF delegates to `qwen4exp_text`, free_heads, gguf_marks |
| `qwen4_moe_text` | Qwen4 | yes (renamed) | delegated (`qwen4exp_text`) | yes (`qwen35`) | renamed in normalize(), GGUF delegates to `qwen4exp_text`, free_heads, gguf_marks |
| `qwen4_moe` | Qwen4 | yes (renamed) | delegated (`qwen4exp_text`) | yes (`qwen35`) | renamed in normalize(), GGUF delegates to `qwen4exp_text`, free_heads, gguf_marks |
| `lfm2` | LFM2 | yes | direct (`lfm2`) | yes (`lfm2`) | gguf_marks |
| `lfm3` | LFM3 | yes | direct (`lfm3`) | yes (`lfm3`) | free_heads, custom RoPE table, gguf_rope_freqs, gguf_marks |
| `gemma2` | Gemma 2 | yes | direct (`gemma2`) | yes (`gemma2`) | free_heads, gguf_marks |
| `gemma3_text` | Gemma 3 | yes | direct (`gemma3`) | yes (`gemma3`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `gemma3` | Gemma 3 | yes (renamed) | delegated (`gemma3_text`) | yes (`gemma3`) | renamed in normalize(), GGUF delegates to `gemma3_text`, free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `gemma4_text` | Gemma 4 | yes | direct (`gemma4`) | yes (`gemma4`) | free_heads, custom RoPE table, gguf_rope_freqs |
| `gemma4` | Gemma 4 | yes (renamed) | delegated (`gemma4_text`) | yes (`gemma4`) | renamed in normalize(), GGUF delegates to `gemma4_text`, free_heads, custom RoPE table, gguf_rope_freqs |
| `gemma4_unified_text` | Gemma 4 | yes | delegated (`gemma4_text`) | yes (`gemma4`) | GGUF delegates to `gemma4_text`, free_heads, custom RoPE table, gguf_rope_freqs |
| `gemma4_unified` | Gemma 4 | yes (renamed) | delegated (`gemma4_text`) | yes (`gemma4`) | renamed in normalize(), GGUF delegates to `gemma4_text`, free_heads, custom RoPE table, gguf_rope_freqs |
| `spark2_5` | Spark-X2.5 | yes | direct (`spark2_5`) | yes (`spark`) | free_heads, per-layer RoPE turns |
| `plamo3` | PLaMo 3 | yes | direct (`plamo3`) | yes (`plamo3`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `bitnet` | BitNet | yes | direct (`bitnet`) | yes (`bitnet`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `phi3` | Phi-3 | yes | direct (`phi3`) | yes (`phi3`) | scaled (longrope) |
| `stablelm` | StableLM | yes | direct (`stablelm`) | yes (`stablelm`) | - |
| `gpt2` | GPT-2 | yes | direct (`gpt2`) | yes (`gpt2`) | gguf_marks |
| `gpt_neox` | GPT-NeoX | yes | direct (`gptneox`) | yes (`neox`) | gguf_marks, classifier=`embed_out.weight` |
| `deepseek_v2` | DeepSeek MLA | yes | direct (`deepseek2`) | yes (`deepseek_v2`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `deepseek_v3` | DeepSeek V3 | yes | delegated (`deepseek_v2`) | yes (`deepseek_v3`) | GGUF delegates to `deepseek_v2`, free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `llama4_text` | Llama 4 | yes | direct (`llama4`) | yes (`llama4_text`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `rwkv7` | RWKV-7 | yes | direct (`rwkv7`) | yes (`rwkv7`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `gpt_oss` | gpt-oss | yes | direct (`gpt-oss`) | yes (`gpt_oss`) | free_heads, scaled (llama3, linear, yarn) |
| `cohere` | Cohere | yes | direct (`command-r`) | yes (`cohere`) | free_heads, scaled (llama3, linear, yarn) |
| `cohere2` | Cohere2 | yes | direct (`cohere2`) | yes (`cohere2`) | free_heads, scaled (llama3, linear, yarn) |
| `glm4` | GLM-4 | yes | direct (`glm4`) | yes (`glm4`) | free_heads, scaled (llama3, linear, yarn) |
| `chatglm` | GLM-4 | yes (renamed) | delegated (`glm4`) | yes (`glm4`) | renamed in normalize(), GGUF delegates to `glm4`, free_heads, scaled (llama3, linear, yarn) |
| `glm4_moe` | GLM-4 MoE | yes | direct (`glm4moe`) | yes (`glm4_moe`) | free_heads, scaled (llama3, linear, yarn) |
| `exaone` | EXAONE | yes | direct (`exaone`) | yes (`exaone`) | free_heads, scaled (llama3, linear, yarn) |
| `exaone4` | EXAONE 4 | yes | direct (`exaone4`) | yes (`exaone4`) | free_heads, scaled (llama3, linear, yarn) |
| `olmo` | OLMo | yes | direct (`olmo`) | yes (`olmo`) | free_heads, scaled (llama3, linear, yarn) |
| `olmo2` | OLMo 2 | yes | direct (`olmo2`) | yes (`olmo2`) | free_heads, scaled (llama3, linear, yarn) |
| `olmoe` | OLMoE | yes | direct (`olmoe`) | yes (`olmoe`) | free_heads, scaled (llama3, linear, yarn) |
| `moonlight` | Moonlight | yes | direct (`moonlight`) | yes (`moonlight`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `kimi_vl` | Kimi-VL | yes (renamed) | delegated (`moonlight`) | yes (`kimi_vl`) | renamed in normalize(), GGUF delegates to `moonlight`, free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `ernie4_5` | ERNIE 4.5 | yes | direct (`ernie4_5`) | yes (`ernie4_5`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `ernie4_5_moe` | ERNIE 4.5 MoE | yes | direct (`ernie4_5-moe`) | yes (`ernie4_5_moe`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `seed_oss` | Seed-OSS | yes | direct (`seed_oss`) | yes (`seed_oss`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `hunyuan` | Hunyuan | yes | direct (`hunyuan`) | yes (`hunyuan`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `minimax` | MiniMax | yes | direct (`minimax`) | yes (`minimax`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `falcon_h1` | Falcon-H1 | yes | direct (`falcon_h1`) | yes (`falcon_h1`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `nemotron_h` | Nemotron-H | yes | direct (`nemotron_h`) | yes (`nemotron_h`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `jamba` | Jamba | yes | direct (`jamba`) | yes (`jamba`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `bamba` | Bamba | yes | direct (`bamba`) | yes (`bamba`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `granite_moe_hybrid` | Granite 4.0 Hybrid | yes | direct (`granitemoehybrid`) | yes (`granite_moe_hybrid`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `internlm2` | InternLM2 | yes | direct (`internlm2`) | yes (`internlm2`) | free_heads, scaled (llama3, linear, yarn), gguf_marks, classifier=`output.weight` |
| `internlm3` | InternLM3 | yes | delegated (`llama`) | yes (`internlm3`) | GGUF delegates to `llama`, free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `gemma` | Gemma | yes | direct (`gemma`) | yes (`gemma`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `falcon` | Falcon | yes | direct (`falcon`) | yes (`falcon`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `starcoder2` | StarCoder2 | yes | direct (`starcoder2`) | yes (`starcoder2`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `baichuan` | Baichuan | yes | direct (`baichuan`) | yes (`baichuan`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `mpt` | MPT | yes | direct (`mpt`) | yes (`mpt`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `bloom` | BLOOM | yes | direct (`bloom`) | yes (`bloom`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `opt` | OPT | yes | direct (`opt`) | yes (`opt`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `arcee` | Arcee | yes | direct (`arcee`) | yes (`arcee`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `apertus` | Apertus | yes | direct (`apertus`) | yes (`apertus`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `dbrx` | DBRX | yes | direct (`dbrx`) | yes (`dbrx`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `arctic` | Arctic | yes | direct (`arctic`) | yes (`arctic`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `mamba` | Mamba | yes | direct (`mamba`) | yes (`mamba`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `mamba2` | Mamba-2 | yes | direct (`mamba2`) | yes (`mamba2`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `falcon_mamba` | Falcon-Mamba | yes | direct (`falcon_mamba`) | yes (`falcon_mamba`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `zamba` | Zamba | yes | direct (`zamba`) | yes (`zamba`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `zamba2` | Zamba2 | yes | direct (`zamba2`) | yes (`zamba2`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `recurrent_gemma` | RecurrentGemma | yes | direct (`recurrent_gemma`) | yes (`recurrent_gemma`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `rwkv6` | RWKV-6 | yes | direct (`rwkv6`) | yes (`rwkv6`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `qwen2_vl` | Qwen2-VL | yes (renamed) | delegated (`qwen2`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `qwen2_5_vl` | Qwen2.5-VL | yes (renamed) | delegated (`qwen2`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `qwen3_vl` | Qwen3-VL | yes (renamed) | delegated (`qwen3`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `mllama` | Llama 3.2 Vision | yes (renamed) | delegated (`llama`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `pixtral` | Pixtral | yes (renamed) | delegated (`llama`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `mistral3` | Mistral 3 | yes (renamed) | delegated (`llama`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `bert` | BERT | yes | direct (`bert`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `nomic_bert` | Nomic-BERT | yes | direct (`nomic-bert`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `modernbert` | ModernBERT | yes | direct (`modernbert`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `roberta` | RoBERTa | yes | direct (`roberta`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `xlm_roberta` | XLM-RoBERTa | yes | direct (`xlm-roberta`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `deberta_v2` | DeBERTa-v2 | yes | direct (`deberta-v2`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `bge_m3` | BGE-M3 | yes | direct (`bge-m3`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `mpnet` | MPNet | yes | direct (`mpnet`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `distilbert` | DistilBERT | yes | direct (`distilbert`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `albert` | ALBERT | yes | direct (`albert`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `electra` | ELECTRA | yes | direct (`electra`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `t5` | T5 | yes | direct (`t5`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `mt5` | mT5 | yes | direct (`mt5`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `umt5` | UMT5 | yes | direct (`umt5`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `byt5` | ByT5 | yes | direct (`byt5`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `t5gemma` | T5Gemma | yes | direct (`t5gemma`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `bart` | BART | yes | direct (`bart`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `mbart` | mBART | yes | direct (`mbart`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `nllb` | NLLB | yes | direct (`nllb`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `m2m_100` | M2M-100 | yes | direct (`m2m_100`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `marian` | Marian | yes | direct (`marian`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `qwen3_next` | Qwen3-Next | yes | direct (`qwen3next`) | yes (`qwen3_next`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `kimi_k2` | Kimi K2 | yes | direct (`kimi_k2`) | yes (`kimi_k2`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `glm4_5` | GLM-4.5 | yes | direct (`glm4_5`) | yes (`glm4_5`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `bailing_moe` | Bailing MoE | yes | direct (`bailingmoe`) | yes (`bailing_moe`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `step3` | Step-3 | yes | direct (`step3`) | yes (`step3`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `dots1` | dots.llm1 | yes | direct (`dots1`) | yes (`dots1`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `grok` | Grok | yes | direct (`grok`) | yes (`grok`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `cohere3` | Cohere3 | yes | direct (`cohere3`) | yes (`cohere3`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `siglip` | SigLIP | yes | direct (`siglip`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `siglip2` | SigLIP 2 | yes | direct (`siglip2`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `dinov2` | DINOv2 | yes | direct (`dinov2`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `kokoro` | Kokoro | yes | direct (`kokoro`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `orpheus` | Orpheus | yes | direct (`orpheus`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `chatterbox` | Chatterbox | yes | direct (`chatterbox`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `bark` | Bark | yes | direct (`bark`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `f5_tts` | F5-TTS | yes | direct (`f5_tts`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `phi` | Phi | yes | direct (`phi`) | yes (`phi`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `phi2` | Phi-2 | yes | direct (`phi2`) | yes (`phi2`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `plamo2` | PLaMo 2 | yes | direct (`plamo2`) | yes (`plamo2`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `xverse` | XVERSE | yes | direct (`xverse`) | yes (`xverse`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `persimmon` | Persimmon | yes | direct (`persimmon`) | yes (`persimmon`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `codegen` | CodeGen | yes | direct (`codegen`) | yes (`codegen`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `granite_hybrid` | Granite Hybrid | yes | direct (`granitehybrid`) | yes (`granite_hybrid`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `llava` | LLaVA | yes (renamed) | delegated (`llama`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `llava_next` | LLaVA-NeXT | yes (renamed) | delegated (`llama`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `internvl` | InternVL | yes (renamed) | delegated (`qwen2`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `smolvlm` | SmolVLM | yes (renamed) | delegated (`llama`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `idefics3` | Idefics3 | yes (renamed) | delegated (`llama`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `paligemma` | PaliGemma | yes (renamed) | delegated (`gemma`) | yes (`gemma`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `gemma3n` | Gemma 3n | yes (renamed) | delegated (`gemma3_text`) | yes (`gemma3`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `aya_vision` | Aya Vision | yes (renamed) | delegated (`cohere2`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `molmo` | Molmo | yes (renamed) | delegated (`olmo`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `florence2` | Florence-2 | yes (renamed) | delegated (`bart`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `janus` | Janus | yes (renamed) | delegated (`llama`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `chameleon` | Chameleon | yes (renamed) | delegated (`llama`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `emu3` | Emu3 | yes (renamed) | delegated (`llama`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `whisper` | Whisper | yes | direct (`whisper`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `wav2vec2` | Wav2Vec2 | yes | direct (`wav2vec2`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `hubert` | HuBERT | yes | direct (`hubert`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `parakeet` | Parakeet | yes | direct (`parakeet`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `voxtral` | Voxtral | yes | direct (`voxtral`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `moshi` | Moshi | yes | direct (`moshi`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `qwen2_5_omni` | Qwen2.5-Omni | yes | direct (`qwen2_5_omni`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `qwen3_omni` | Qwen3-Omni | yes | direct (`qwen3_omni`) | yes (`llama`) | free_heads, scaled (llama3, linear, yarn), gguf_marks |
| `yuan2` | Yuan 2.0 | yes | direct (`yuan2`) | yes (`llama`) | Dedicated regional family (LFA convs, `YuanForCausalLM`) |
| `telechat` | TeleChat | yes | direct (`telechat`) | yes (`llama`) | Dedicated regional family (fused KV split, `TelechatForCausalLM`) |
| `map_neo` | MAP-Neo | yes | direct (`map_neo`) | yes (`llama`) | Dedicated regional family (`MapNeoForCausalLM`) |
| `muse_glimmer_text` | Muse Glimmer | yes | direct (`muse-glimmer`) | yes (`muse_glimmer`) | free_heads, gguf_marks, SWA+NoPE hybrid, attn output gate, row-normed embeddings |
| `muse_glimmer` | Muse Glimmer | yes (renamed) | delegated (`muse_glimmer_text`) | yes (`muse_glimmer`) | renamed in normalize(), GGUF delegates to `muse_glimmer_text`, free_heads, gguf_marks |
