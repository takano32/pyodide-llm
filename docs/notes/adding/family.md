# 家族（config.json の `model_type`）を足す（変換器）

AGENTS.md の「物を足す手順」節から移した（T658、2026-11-12 / T2905 照合更新）。要点は AGENTS.md に。

> **Python 正本構成（最新）**: 変換・家族定義は `src/python/convert/families/`（`FAMILIES`）、レイアウト・実行計画は `src/python/engine/layout.py`（実体は `layout_core.py`・`layouts.py`・`layout_defs.py`）・`src/python/engine/plan.py` が正本。追加後は `PYTHONPATH=src:src/python pytest -q tests/unit/test_families.py`、`python3 scripts/gen_family_constraints.py --check`、`npm run contracts` で同期検証する。

どの手順も「触る所」と「忘れると誰が教えるか」まで書く。**教えないと書いてある所は、黙って別の動きになる**。試験の側の 2 つ目の写し（`FACTS`・`ORDER`・`KINDS` など）はわざと 2 回書いてあるもので、足したら一緒に直す。

### 家族（config.json の `model_type`）を足す（変換器）

1. `src/python/convert/families/` に `Family` を 1 つ、`__init__.py` の `FAMILIES` に 1 行。**表の順が断りの文の順**。
2. **画像や音の塔を持つまるごとのモデル**（config.json の `text_config` が言語の部分）は、言語の部分の家族の `X._replace(renamed=True, before=…text_config を読む関数…, gguf=None)` を 1 つと `FAMILIES` に 1 行（Qwen3.5・Qwen3.5 MoE・Qwen4・Gemma 3・Gemma 4 の `*_WHOLE`）。塔の行は名指さなければ読まれない。名前の前に立つものは家族の `prefix`（`model.language_model.` など）、`tests/unit/test_families.py` の `FACTS` に `renamed` の 1 行。
   **Llama と数個の数だけが違う家族は `src/python/convert/families/llama.py` に `LLAMA._replace(…)`**: `check`（先に Llama の `check(config)`）、`found`、`scale`、`options`、GGUF（`gguf`、`gguf_config`、`agrees`）。**`_replace` は GGUF の名前も引き継ぐ**: 自分の名前か `gguf=None` を必ず書く。
3. 新しいレイアウトの家族は自分のモジュールに: 取り込み元（`*_sources()`）を `src/python/engine/layout.py`（`layouts.py` / `layout_defs.py`）のそのレイアウトの行の全部に（無いと「no source for the row …」）、GGUF から読むなら `gguf_names`、**llama.cpp が値や並びを変えて書くテンソルは `gguf_marks(config)` の表**（llama.cpp の名前（層の中は `blk.<層>.` の後ろの全部: `attn_q.weight`・`ssm_a`）→ 印 `{"turned" | "split" | "tiled" | "done" | "transposed" | "axis": 値}`。印が見出しに何を書くかは `src/python/convert/gguf_mapping.py` の `MARKS`（`src/python/convert/gguf.py` から再公開）。名前を `endswith` で選ばない: `tests/unit/test_families.py` が鍵を `gguf_names` と、印を `MARKS` と突き合わせ、`FACTS` の行の `marked` が家族ごとの印の 2 つ目の写し）、llama.cpp が独自の `rope_freqs` を書く家族はその表の作り方を `gguf_rope_freqs` に。config の正規化は `before` と `after`。**窓を見る局所の層と全位置の層の 2 種類を持つ家族**（Gemma 2・Gemma 3・Gemma 4・LFM3・Spark-X2.5・PLaMo 3）は `src/python/convert/families/local.py` を呼ぶ（T640.4: 種類の名前 `SLIDING`・`FULL`、`rope_parameters` を種類ごとに読む `by_kind()`・`scaling_of()`・`without_rope()`、options の `local`（`local()`・`local_options()`）、層・窓・RoPE の底の断り `local_check()`（家族の RoPE の残りの検査は引数で、底の後に）、GGUF と突き合わせる `local_agrees()`）。種類の並びの読み方と既定の値は家族ごとに違うので家族に残す。config の数の検査は `src/python/convert/families/family.py` の `finite()`・`positive()`。形の鍵は `form={"鍵": 関数}`（辞書で）。**層によって作りの違う束**は sources の変換を層の番号の関数にし、回す幅は `Family.turns(config)`。行を大きさの違う部分に切るのは `("rows", 始め, 終わり, 全部)`。**取り込み元の変換は値を変える段を持てる**（`src/python/convert/plan.py` の表 `TRANSFORMS`: `("one",)`・`("plus", c)`（T649.2: PLaMo 3 の c + w の norm）・`("scale", c)`・`("decay",)`）。`("scale", c)` と、それだけで書いた `("by", …)` は断片ごとに通る（行の `piecewise`。段の並びは全体を受ける: BitNet の `planes` → `by` は全体）。行を動かすだけの段（`permute`・`heads`・`rows`: 行の `moves_rows`）は GGUF の塊のまま残れる。**新しい変換は `TRANSFORMS` に `Transform(apply, source, moves_rows, turns_back, piecewise)` の 1 行**（値の作り方・受ける形・行を動かすだけか（塊のまま残れる）・読み手の転置を打ち消すか・断片ごとに通るか。`transformed()`・`source_shape()`・`src/python/convert/stream.py` の `piecewise()`・`stays()` は表を引くだけ）と、`tests/unit/test_convert.py` の `TRANSFORM_FACTS` に 2 つ目の写しの 1 行。**ほかのテンソルの 1 値を掛ける段は `("by", そのテンソルの名前)`**（T283: BitNet の行列ごとの scale。`src/python/convert/plan.py` の `resolved()` が読んだ値を段に入れる。ページの `Stream` はファイルの順に読むので、**掛ける値のテンソルが行列より前にないファイルは断る**: ビルドの `convert_weights()` はどこにあっても読む）。**表の倍率は、分類器が同じ表でも最後の norm の重みで戻せば畳める**（Gemma 3 の √dim）。
4. `tests/unit/test_families.py` の `FACTS` に 1 行（`Facts`: 題・arch・GGUF の名前・分類器・真の性質、GGUF のある家族はその表の Hugging Face の名前の前に立つもの `prefix`・表が名前を持たない行 `unnamed`・印 `marked`）。**試験はこの 1 行だけ**（T640.5: 断りの文 2 つは `FACTS` の題から試験が組み、GGUF の家族の並びも `FACTS` から。作り物の `LLAMA._replace(title="Fake", gguf="fake")` は製品の 2 か所とこの 1 行で pytest の全部が通った）。`config.py`・`plan.py`・`gguf.py`・`conversion.py`・`beginning.py`・`stream.py` は触らない。`fixed_context`・`rotatable`・`rms_norm`・`partly` は `Family` に書かない: arch の `Layout` から読む性質（T392）。
5. forward の計算が違うなら次の「アーキテクチャ」、前分割が違うなら `src/python/convert/tokenizer.py` と `src/python/engine/pretokenize.py` の `pretokenize()`（本物の `tokenizers` と全符号位置で: `EVERY_CODE_POINT=1`、実物は `tests/runtime/tokenizer_json_check.py <フォルダ> --planes 17`）。`CharClasses` で書けない型は字の種類の表（`SparkClasses`・`TekkenClasses` の形）と、`STAGES` に「表と段の並び」の 1 行（段が 1 つの型も: T611 の `tekken`、T256 の `gpt4o`）を足し（**類の 1 字は、型が字として名指す字（`(?i)` の縮約の s・t・l など）と違う字に**）、変換器の `src/python/convert/tokenizer.py` の `STAGED_PRETOKENIZERS` に 1 行（Split の後ろの段の種類も見る: 後ろの ByteLevel が切り直さないこと）。GGUF の前分割の名前は、実物の GGUF の語彙と merges を原本と突き合わせてから `src/python/convert/gguf_tokenizer.py` の `GGUF_PRETOKENIZERS`（`gguf.py` から再公開）に。
6. 今あるモデルの変換が変わらないことを `tests/runtime/conversions_compare.py` で（変わるなら `src/python/convert/version.py` の `CONVERTER` の回に）。**options に載せるのは既定と違うときだけ**。実物は `tests/reference/reference_llama.py` の形で transformers と比べ、通してはいけない壊し方を同じ道で入れる。
7. **家族の `title` は訪問者に見える**（T309）: `scripts/python_facts.py` の `families`（`titles(FAMILIES.values())`、各 1 回・表の順）が書き出し、ページの一覧の最後の項目「Other repository… — any …」（`src/page/repository.ts` の `OTHER_REPOSITORY`）が組む。README の `?hf=` の「What it reads: the families …」は手で書いた文で、`tests/checks/docs-check.ts` が断りの文と同じ「A, B and C」の形で表と突き合わせて落とす: 家族を足したら README にも足す。

8. **スキーマ正本同期（`schema/families.json`）**: 新しい家族を追加したら `schema/families.json` にもエントリを追加し、以下を実行して Python/TS 定数と本文書の制約表を再生成・検証する。Llama 4（`llama4_text`）のように iRoPE・Chunked Attention・Shared+Routed MoE を持つ場合はメタ項目（`irope`, `chunked_attention`, `moe_shared_expert`）も記録する。カタログ（`catalog/models.json`）にもモデルを足す場合は `python3 scripts/verify_catalog.py` と `python3 scripts/build_catalog_split.py --check` で整合を確認する。
   ```bash
   python3 scripts/gen_schema.py && python3 scripts/gen_schema.py --check
   python3 scripts/python_facts.py
   python3 scripts/gen_family_constraints.py && python3 scripts/gen_family_constraints.py --check
   ```

<!-- BEGIN:FAMILY_CONSTRAINTS -->
### 対応家族一覧と既知制約（全 146 家族・`schema/families.json` 自動生成）

| 家族名 | `model_type` | `arch` | GGUF | 最大コンテキスト制約 | 対応バックエンド | 推奨量子化 | 主な特徴 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Llama | `llama` | `llama` | `llama` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Mistral | `mistral` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Granite | `granite` | `llama` | `granite` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| SmolLM3 | `smollm3` | `llama` | `smollm3` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Qwen | `qwen` | `llama` | `qwen` | RoPE 可変（メモリ上限内） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Qwen2 | `qwen2` | `llama` | `qwen2` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Qwen3 | `qwen3` | `llama` | `qwen3` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Qwen3 MoE | `qwen3_moe` | `llama` | `qwen3moe` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Ergo | `ergo` | `llama` | `ergo` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Mixtral | `mixtral` | `llama` | `mixtral` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Qwen3.5 | `qwen3_5_text`, `qwen3_5` | `qwen35` | `qwen35` | ハイブリッド（linear 層 O(1) + KV 可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | stateful:linear |
| Qwen3.5 MoE | `qwen3_5_moe_text`, `qwen3_5_moe` | `qwen35` | `qwen35moe` | ハイブリッド（linear 層 O(1) + KV 可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | stateful:linear |
| Qwen4 | `qwen4exp_text`, `qwen4exp`, `qwen4_moe_text`, `qwen4_moe` | `qwen35` | `qwen4exp` | ハイブリッド（linear 層 O(1) + KV 可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | stateful:linear |
| LFM2 | `lfm2` | `lfm2` | `lfm2` | ハイブリッド（convolution 層 O(1) + KV 可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | stateful:convolution |
| LFM3 | `lfm3` | `lfm3` | `lfm3` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | stateful:convolution, local_attention |
| Gemma 2 | `gemma2` | `gemma2` | `gemma2` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| Gemma 3 | `gemma3_text`, `gemma3` | `gemma3` | `gemma3` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| Gemma 4 | `gemma4_text`, `gemma4`, `gemma4_unified_text`, `gemma4_unified` | `gemma4` | `gemma4` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| Spark-X2.5 | `spark2_5` | `spark` | `spark2_5` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| PLaMo 3 | `plamo3` | `plamo3` | `plamo3` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| BitNet | `bitnet` | `bitnet` | `bitnet` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU (ternary) | i2_s (1.58-bit) | — |
| Phi-3 | `phi3` | `phi3` | `phi3` | RoPE スケーリング可変（longrope） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| StableLM | `stablelm` | `stablelm` | `stablelm` | RoPE 可変（メモリ上限内） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| GPT-2 | `gpt2` | `gpt2` | `gpt2` | 固定位置埋め込み上限（外挿不可） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| GPT-NeoX | `gpt_neox` | `neox` | `gptneox` | RoPE 可変（メモリ上限内） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| DeepSeek MLA | `deepseek_v2` | `deepseek_v2` | `deepseek2` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | MLA |
| DeepSeek V3 | `deepseek_v3` | `deepseek_v3` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Llama 4 | `llama4_text` | `llama4_text` | `llama4` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| RWKV-7 | `rwkv7` | `rwkv7` | `rwkv7` | O(1) 定数状態（KV 不要・無制限） | Python / WASM (O(1) RNN) | Q4_K_M / Q8_0 (GGUF), int8 | O(1) RNN, KV-cache-free |
| gpt-oss | `gpt_oss` | `gpt_oss` | `gpt-oss` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| Cohere | `cohere` | `cohere` | `command-r` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| Cohere2 | `cohere2` | `cohere2` | `cohere2` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| GLM-4 | `glm4`, `chatglm` | `glm4` | `glm4` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| GLM-4 MoE | `glm4_moe` | `glm4_moe` | `glm4moe` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| EXAONE | `exaone` | `exaone` | `exaone` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| EXAONE 4 | `exaone4` | `exaone4` | `exaone4` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| OLMo | `olmo` | `olmo` | `olmo` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| OLMo 2 | `olmo2` | `olmo2` | `olmo2` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| OLMoE | `olmoe` | `olmoe` | `olmoe` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Moonlight | `moonlight` | `moonlight` | `moonlight` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Kimi-VL | `kimi_vl` | `kimi_vl` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| ERNIE 4.5 | `ernie4_5` | `ernie4_5` | `ernie4_5` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| ERNIE 4.5 MoE | `ernie4_5_moe` | `ernie4_5_moe` | `ernie4_5-moe` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Seed-OSS | `seed_oss` | `seed_oss` | `seed_oss` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Hunyuan | `hunyuan` | `hunyuan` | `hunyuan` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| MiniMax | `minimax` | `minimax` | `minimax` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Falcon-H1 | `falcon_h1` | `falcon_h1` | `falcon_h1` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Nemotron-H | `nemotron_h` | `nemotron_h` | `nemotron_h` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Jamba | `jamba` | `jamba` | `jamba` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Bamba | `bamba` | `bamba` | `bamba` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Granite 4.0 Hybrid | `granite_moe_hybrid` | `granite_moe_hybrid` | `granitemoehybrid` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| InternLM2 | `internlm2` | `internlm2` | `internlm2` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| InternLM3 | `internlm3` | `internlm3` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Gemma | `gemma` | `gemma` | `gemma` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Falcon | `falcon` | `falcon` | `falcon` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| StarCoder2 | `starcoder2` | `starcoder2` | `starcoder2` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| Baichuan | `baichuan` | `baichuan` | `baichuan` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| MPT | `mpt` | `mpt` | `mpt` | 固定位置埋め込み上限（外挿不可） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| BLOOM | `bloom` | `bloom` | `bloom` | 固定位置埋め込み上限（外挿不可） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| OPT | `opt` | `opt` | `opt` | 固定位置埋め込み上限（外挿不可） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Arcee | `arcee` | `arcee` | `arcee` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Apertus | `apertus` | `apertus` | `apertus` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| DBRX | `dbrx` | `dbrx` | `dbrx` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Arctic | `arctic` | `arctic` | `arctic` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Mamba | `mamba` | `mamba` | `mamba` | 固定位置埋め込み上限（外挿不可） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Mamba-2 | `mamba2` | `mamba2` | `mamba2` | 固定位置埋め込み上限（外挿不可） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Falcon-Mamba | `falcon_mamba` | `falcon_mamba` | `falcon_mamba` | 固定位置埋め込み上限（外挿不可） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Zamba | `zamba` | `zamba` | `zamba` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Zamba2 | `zamba2` | `zamba2` | `zamba2` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| RecurrentGemma | `recurrent_gemma` | `recurrent_gemma` | `recurrent_gemma` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| RWKV-6 | `rwkv6` | `rwkv6` | `rwkv6` | 固定位置埋め込み上限（外挿不可） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Qwen2-VL | `qwen2_vl` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Qwen2.5-VL | `qwen2_5_vl` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Qwen3-VL | `qwen3_vl` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Llama 3.2 Vision | `mllama` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Pixtral | `pixtral` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Mistral 3 | `mistral3` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| SigLIP | `siglip` | `llama` | `siglip` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| SigLIP 2 | `siglip2` | `llama` | `siglip2` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| DINOv2 | `dinov2` | `llama` | `dinov2` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| BERT | `bert` | `llama` | `bert` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Nomic-BERT | `nomic_bert` | `llama` | `nomic-bert` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| ModernBERT | `modernbert` | `llama` | `modernbert` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| RoBERTa | `roberta` | `llama` | `roberta` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| XLM-RoBERTa | `xlm_roberta` | `llama` | `xlm-roberta` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| DeBERTa-v2 | `deberta_v2` | `llama` | `deberta-v2` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| BGE-M3 | `bge_m3` | `llama` | `bge-m3` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| MPNet | `mpnet` | `llama` | `mpnet` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| DistilBERT | `distilbert` | `llama` | `distilbert` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| ALBERT | `albert` | `llama` | `albert` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| ELECTRA | `electra` | `llama` | `electra` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| T5 | `t5` | `llama` | `t5` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| mT5 | `mt5` | `llama` | `mt5` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| UMT5 | `umt5` | `llama` | `umt5` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| ByT5 | `byt5` | `llama` | `byt5` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| T5Gemma | `t5gemma` | `llama` | `t5gemma` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| BART | `bart` | `llama` | `bart` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| mBART | `mbart` | `llama` | `mbart` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| NLLB | `nllb` | `llama` | `nllb` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| M2M-100 | `m2m_100` | `llama` | `m2m_100` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Marian | `marian` | `llama` | `marian` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Qwen3-Next | `qwen3_next` | `qwen3_next` | `qwen3next` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Kimi K2 | `kimi_k2` | `kimi_k2` | `kimi_k2` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| GLM-4.5 | `glm4_5` | `glm4_5` | `glm4_5` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Bailing MoE | `bailing_moe` | `bailing_moe` | `bailingmoe` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Step-3 | `step3` | `step3` | `step3` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| dots.llm1 | `dots1` | `dots1` | `dots1` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Grok | `grok` | `grok` | `grok` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Cohere3 | `cohere3` | `cohere3` | `cohere3` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
| Kokoro | `kokoro` | `llama` | `kokoro` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Orpheus | `orpheus` | `llama` | `orpheus` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Chatterbox | `chatterbox` | `llama` | `chatterbox` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Bark | `bark` | `llama` | `bark` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| F5-TTS | `f5_tts` | `llama` | `f5_tts` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Phi | `phi` | `phi` | `phi` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Phi-2 | `phi2` | `phi2` | `phi2` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| PLaMo 2 | `plamo2` | `plamo2` | `plamo2` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| XVERSE | `xverse` | `xverse` | `xverse` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Persimmon | `persimmon` | `persimmon` | `persimmon` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| CodeGen | `codegen` | `codegen` | `codegen` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Granite Hybrid | `granite_hybrid` | `granite_hybrid` | `granitehybrid` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| LLaVA | `llava` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| LLaVA-NeXT | `llava_next` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| InternVL | `internvl` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| SmolVLM | `smolvlm` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Idefics3 | `idefics3` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| PaliGemma | `paligemma` | `gemma` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Gemma 3n | `gemma3n` | `gemma3` | — | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | local_attention |
| Aya Vision | `aya_vision` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Molmo | `molmo` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Florence-2 | `florence2` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Janus | `janus` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Chameleon | `chameleon` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Emu3 | `emu3` | `llama` | — | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | int8 / float16 (Safetensors) | — |
| Whisper | `whisper` | `llama` | `whisper` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Wav2Vec2 | `wav2vec2` | `llama` | `wav2vec2` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| HuBERT | `hubert` | `llama` | `hubert` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Parakeet | `parakeet` | `llama` | `parakeet` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Voxtral | `voxtral` | `llama` | `voxtral` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Moshi | `moshi` | `llama` | `moshi` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Qwen2.5-Omni | `qwen2_5_omni` | `llama` | `qwen2_5_omni` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Qwen3-Omni | `qwen3_omni` | `llama` | `qwen3_omni` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Yuan 2.0 | `yuan2` | `llama` | `yuan2` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| TeleChat | `telechat` | `llama` | `telechat` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| MAP-Neo | `map_neo` | `llama` | `map_neo` | RoPE スケーリング可変（llama3/linear/yarn） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | — |
| Muse Glimmer | `muse_glimmer_text`, `muse_glimmer` | `muse_glimmer` | `muse-glimmer` | Sliding Window + 大域層（メモリ上限内可変） | Python / WASM / WebGPU | Q4_K_M / Q8_0 (GGUF), int8 | local_attention |
<!-- END:FAMILY_CONSTRAINTS -->
