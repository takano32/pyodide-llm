# HF 取得・変換・GGUF・書式 チートシート

Hugging Face からの取得・変換パイプライン・GGUF 単独読み込み・`chat_template` の現行不変条件（現行パス・手順照合 T2922）。

## 取得と変換

- **順次ストリーミング**: HF は CORS + Range 206 対応だが 1 リクエストの RTT が大きいため、変換器はファイル順に受け取る（`src/python/convert/stream.py` の `Stream`）。初回チャンク 8 MiB、速度 ≥ 4 MB/s かつ `deviceMemory > 4` なら 16 MiB へ引き上げ。署名付き URL は約 1 時間で失効。
- **変換カーネル**: 量子化（`quantize_x`）・展開（`widen_*`）・relaxed 補正（`int8_sums`）は `src/python/convert/readers.py` の `kernel_readers()` 経由で WASM カーネルを使用。律速はネットワーク取得であり、変換のマルチスレッド化は行わない。
- **RoPE・並べ替え**: RoPE 周波数表の計算は `src/python/convert/config.py` の `rope_frequencies()` の 1 箇所のみ。回転の並べ替えは `q` と `k` のみ（Qwen2 の `q`/`k` bias も同様に並べ替えが必要）。ファイルから判別できない設定は `Conversion.options` 経路も必ずテストする。
- **`hf.vocabulary.overrides`**: 許可キーは `src/python/convert/conduct_sources.py` の `OVERRIDES`（`src/python/convert/conduct.py` から re-export：`max_position_embeddings`・`rope_scaling_factor`・`eos_token_id`・`tie_word_embeddings`）のみ。`src/runtime/kept.ts` の保存名 `keptName()` に含まれるため書式変更時は既存キャッシュが再変換になる（255 字上限は `node tests/contracts/models-check.ts` が検査）。

## GGUF 単独変換（`src/python/convert/conversion.py` の `Conversion.from_gguf()`）

- **BOS / EOS**: EOS 未記載は拒否。BOS 未記載は `tokenizer.chat_template` が読めて先頭が単一トークンに解決できる場合のみ許可。
- **`rope_freqs` 表**: 先頭テンソルとして配置されている場合のみ読み、`src/python/convert/gguf_mapping.py` / `src/python/convert/gguf_validate.py` の `llama3_scaling()` で設定復元・再生成一致（`1e-5`）を確認。末尾配置や非一致は拒否。
- **語彙と前分割**: `src/python/convert/gguf_tokenizer.py` の `GGUF_VOCABULARIES`（`gpt2` および SentencePiece BPE 形式の `llama`）のみ許可（スコア全 0 や Unigram は拒否）。**`GGUF_PRETOKENIZERS` には実物 GGUF と原本 `tokenizer.json` を突き合わせた名前だけを追加する**（llama.cpp 一覧にあるだけでは追加しない）。
- **yarn `attn_factor`**: GGUF が `attn_factor` を省略している場合は原本 `config.json` の値を補完する（`src/python/convert/gguf_mapping.py` の `attn_factor_taken()`）。`attention_factor` / `mscale` との同時指定は拒否。

## `chat_template` 読み込み（`src/python/convert/template.py`）

- **jinja2 専用**: `transformers` の `apply_chat_template` と同じ環境で 1 ターン描画し、`{prompt}` / `{prompt:trim}` / `{date:...}` に戻す。jinja2 が import できない場合は黙って続行せず `ImportError` を投げる。
- **Worker での取得**: 変換時のみ `loadPackage("jinja2")` を呼ぶ（保存済み読み込み・翻訳・塊展開では不要）。30 秒無通信タイムアウトは NumPy と同じ `runtime` 失敗扱い。
- **注意点**: 空の `pad_token` は jinja2 へ渡さない（`is defined` 判定が変わる）。`chat_template.jinja` は `tokenizer_config.json` に書式がない場合のみ取得する。
- **変更時の検証**: 書式読み手に触ったら `PYTHONPATH=tests/lib python3 tests/runtime/template_corpus.py <directory> [--top 500]` を回す。

## GGUF `general.architecture` エイリアス（T1148）

コミュニティ製 GGUF 派生モデルが `general.architecture` に非標準名（例: `llama3` / `codellama` / `tinyllama` / `qwen2.5` / `qwen3_5` / `gemma-3` / `lfm2.5` / `pythia`）を書く場合、`src/python/convert/families/__init__.py` の `GGUF_ARCH_ALIASES` および `resolve_gguf_arch()` が正規キー（`llama` / `qwen2` / `qwen35` / `gemma3` / `lfm2` / `gptneox` 等）へ正規化する。メタデータキー参照時は `<raw_arch>.<key>` を優先し、未定義なら `<canonical_arch>.<key>` へフォールバックする。

## FP8 / MXFP4 / AWQ / GPTQ / MLX 変換の落とし穴（T1159）

- **FP8 E4M3FN（`src/python/convert/fp8.py`）**: `exp=0xF, mant=0x7`（`0x7F`/`0xFF`）のみ NaN で Inf が存在しない（バイアス 7・最大値 448）。`weight_scale_inv` はスカラー・行単位・2D ブロック（例: `128×128`）の 3 形状を取り得るため、端数行・端数列は `ceil` 切り上げブロック境界でスライスする。
- **OCP MXFP4（`src/python/convert/mxfp4.py`）**: 32 要素単位のブロック量子化。GGUF（ggml type 39）は 17 B インターリーブ（先頭 1 B が E8M0 共有指数・残り 16 B が FP4 E2M1 ニブル）、safetensors は `blocks`（uint8 `[..., N//2]`）と `scales`（uint8 `[..., N//32]`）の分離形式。E8M0 の `255` は NaN/ゼロ扱い（`0.0` に復号）かつ指数バイアスは 127。
- **AWQ 4-bit（`src/python/convert/awq_gptq.py`）**: int32 パック列のニブル順は線形ではなく **GEMM 並び `AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)`**。`qweight`・`qzeros` の双方を同じ順序で展開し、`in_features % group_size == 0` と `scales` の有限値チェックを必須とする（非 4-bit は拒否）。
- **GPTQ 4-bit（`src/python/convert/awq_gptq.py`）**: `qweight` は行方向パック `(in_features // 8, out_features)`・順次ニブル `[0..7]`、一方 `qzeros` は列方向パック `(n_groups, out_features // 8)` かつ **ゼロ点オフセット `+1`**（`zero_offset=1`）が必要。`desc_act=true` モデルは `g_idx` による行→グループ対応付けを適用しないと出力が崩壊する。
- **MLX 4-bit affine（`src/python/convert/mlx.py`）**: uint32 LSB-first ニブル展開後、対称量子化ではなく **アフィン復号 `w = q * scale + bias`**（`group_size=64`、`scales`/`biases` は bf16/f16/f32）。マルチモーダル系チェックポイントではテンソル名の先頭 `language_model.` 接頭辞を剥がし、畳み込み重みは MLX の `[C, K, 1]` から HF の `[C, 1, K]` へ軸転置する。
