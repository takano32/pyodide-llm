# モデルを一覧に足す（`catalog/models.json`・`src/models/`）

AGENTS.md の「物を足す手順」節から移し、宣言的カタログ（`catalog/models.json`・`catalog/schema.json`）と Python SSOT 検証ツール手順に合わせて同期したもの（T658 / T790 / T2600 / T2911）。

どの手順も「触る所」と「忘れると誰が教えるか」まで書く。**教えないと書いてある所は、黙って別の動きになる**。試験の側の 2 つ目の写し（`FACTS`・`FIRST`・`MAKERS` など）はわざと 2 回書いてあるもので、足したら一緒に直す。

## 1. カタログ構成（SSOT）と `catalog/schema.json`

一覧の唯一のソースは `catalog/models.json` で、構造は `catalog/schema.json`（JSON Schema Draft 2020-12）で閉じる。ランタイム（`src/models/catalog.ts`・`src/models/listed.ts`・`src/models/licenses.ts`）は `scripts/build_catalog_split.py` が生成する分割カタログを読み込む。

| ファイル | 役割 | 編集方法 |
| --- | --- | --- |
| `catalog/models.json` | モデル・グループ・ライセンス・注記の SSOT | 直接編集または `scripts/update_catalog_entry.py` |
| `catalog/schema.json` | JSON Schema 定義（`Entry` / `ListOptions` / `Generation` など） | スキーマ拡張時のみ更新 |
| `catalog/generated/index.json` | ピッカー一覧用軽量インデックス（`tags`・`deviceClass` 導出済み） | **手編集禁止**（`scripts/build_catalog_split.py` で生成） |
| `catalog/generated/recipes.json` | 変換・ロード用レシピおよびライセンス表 | **手編集禁止**（`scripts/build_catalog_split.py` で生成） |
| `src/models/listed.ts` / `src/models/licenses.ts` | `MODELS`・`LICENSES`・`NOTICES`・`LICENSE_TEXTS` の re-export | 生成物から自動読込 |

### トップレベル必須キー（`catalog/schema.json`）

- `version`（定数 `1`）、`defaultModel`、`groups`（`site`・`original`・`hf`）、`formerIds`、`licenses`、`notices`、`licenseTexts`、`models`（任意で `$schema`）。
- `licenses` には `models` 内で参照される全リポジトリ（`original`・`hf.repo`・`hf.vocabulary.repo`・`hf.mmproj.repo`・`source`）のライセンス文字列を漏れなく登録する。未参照の孤立キーや欠落は `scripts/verify_catalog.py` が落とす。

### エントリ種別（`Entry` = `oneOf` 4 種）と必須フィールド

全エントリ共通（`SharedEntry`）:
- **必須**: `id`, `name`, `note`, `japanese`, `options`, `generation`（`steps`, `temperature` 必須; 任意: `topp`, `repetition_penalty`, `seed`, `top_k`, `min_p`, `presence_penalty`, `thinking`）, `prompt`, `placeholder`, `family`, `architecture`, `params_b`, `context_length`
- **任意**: `group`（`"site" | "original" | "hf"`）, `arch`, `thinks`, `pfml`, `wide`, `needs`, `template`

種別ごとの追加必須・任意フィールド:
1. **`RemoteEntry`**（Hugging Face 取得）: `hf`（`repo`, `revision` 40 桁 commit SHA, `weights` 必須; 任意: `config`, `tokenizer`, `vocabulary`, `mmproj`）と `download` が必須。任意で `original`, `conversion`（`dtype`, `max_seq_len`, `blocks`, `longest`）, `shares`, `weights`, `converted`, `loaded`, `table`, `rebuilt`。
   - `hf.vocabulary`: `repo`, `revision`（40 桁 SHA）必須; 任意で `config`, `tokenizer`, `overrides`（`ConfigOverrides`: `max_position_embeddings`, `rope_scaling_factor`, `eos_token_id`, `tie_word_embeddings`）。
   - `hf.mmproj`: マルチモーダル射影重み（`repo`, `revision`, `file`, `bytes` 必須）。
2. **`SiteEntry`**（サイト同梱）: `source`, `checkpoint`, `tokenizer`, `bytes` が必須。
3. **`TranslatingEntry`**（翻訳モデル）: `source`, `translation`（`folder`, `model`, `source`, `target`, `from`, `to` 必須; 任意 `shortlist: { file, bytes }`）, `bytes` が必須。
4. **`LinkedEntry`**（外部直接 URL）: `source`, `url`（`checkpoint`, `tokenizer` 必須）, `bytes` が必須。

許可された `ListOptions`（`options`）キー（7 種）と `Dtype` enum:
- `options`: `bos`, `dtype`, `rope_scaling`, `specials`, `stop_tokens`, `tokenizer_kind`, `replaced`（`additionalProperties: false`）。
- `Dtype`: `float32`, `float16`, `int8`, `int6`, `ternary`, `binary`。

`deviceClass`（`scripts/build_catalog_split.py` が `download` バイト数から自動分類）:
- `<= 700,000,000` → `iphone-se`
- `<= 2,600,000,000` → `android-8gb`
- それ超 → `desktop-gpu`

## 2. Python 検証・生成ツール手順（必須ワークフロー）

コマンド実行前に `export PATH="$PWD/.tmp/node26/bin:$PWD/.venv/bin:$PATH"` を設定する。

```bash
# 1. （任意）既存 HF エントリの最新リビジョン固定・download バイト数再計算と分割再生成
python3 scripts/update_catalog_entry.py --id <model-id> --revision main --dry-run
python3 scripts/update_catalog_entry.py --id <model-id> --revision main --rebuild-split

# 2. 分割カタログ（catalog/generated/index.json, recipes.json）の再生成と差分検証
python3 scripts/build_catalog_split.py
python3 scripts/build_catalog_split.py --check

# 3. スキーマ & 意味整合性の検証（ID 重複・40桁 SHA・ライセンス網羅・shares 対称性・サイズ正値）
python3 scripts/verify_catalog.py

# 4. HF リンク・Gated・リダイレクト・LFS 生存確認（CI: .github/workflows/catalog-links.yml）
python3 scripts/check_hf_links.py --summary

# 5. 契約・スキーマ・ドキュメント・単体テスト一括検証
python3 scripts/gen_schema.py --check
node tests/contracts/catalog-check.ts
node tests/contracts/models-check.ts
node tests/contracts/bos-check.ts
node tests/checks/docs-check.ts
npx vitest run
```

## 3. モデル追加の詳細チェックリスト

1. **GGUF なら先に `tests/eval/gguf_check.py tensors` を通す（作り手ではなく 1 つずつ）**: `.github/workflows/gguf.yml` の `candidates="<id>=<repo>@<revision>/<file>"`。通らないときは原本の履歴（bf16 作り直し等）とカードの `base_model` を確認する。
2. **`catalog/models.json` にエントリ・ライセンスを追加する**:
   - HF エントリは `hf: { repo, revision, weights, ... }` に **40 桁 commit SHA** を固定し、語彙を原本から取る GGUF は `hf.vocabulary` を書く。
   - 同一重みを共有する thinking / no-thinking 等の組は双方に `shares` を対称に書く（片方だけ・不一致は `scripts/verify_catalog.py` が落とす）。
   - ライセンスは `catalog/models.json` の `licenses` にカード本文まで読んで写す（メタデータが MIT でも本文が元のライセンスを指定している場合がある）。表示義務がある場合は `notices`、全文リンクが必要な場合は `licenseTexts` にも登録する（`src/models/licenses.ts` がそのまま re-export する）。
   - 変更後は必ず `python3 scripts/build_catalog_split.py` で `catalog/generated/index.json` と `catalog/generated/recipes.json` を更新し、`python3 scripts/verify_catalog.py` を通す。
3. **`bos` と `template` は組で扱う**:
   - 両方を書くか、両方を変換器に任せる（片方だけだと `<|im_start|><|im_start|>…` のように重複して品質が落ちる）。
   - `tests/contracts/bos-check.ts` が取得なしで `FIRST` と突き合わせる。印や役で始まる `template` を足したら `FIRST` に行を足す（実トークナイザ確認は `tests/eval/format_check.py`）。書式の無い項目の `bos` は `tests/eval/format_check.py` の `BOS_PIECES` と照合される。
   - `options` のキーは `catalog/schema.json` の `ListOptions` と `src/models/formats.ts` の `ListOptions`・`tests/contracts/models-check.ts` で閉じている。語彙に無い改行等を置き換えるモデルは `options.replaced`（例: `[["\n", "<NL>"]]`）を使う。`specials` は変換器既定に無い特別トークンが必要なときのみ書く（指定すると丸ごと置換）。
4. **書式を本物と突き合わせる**: `python3 tests/eval/format_check.py <取得フォルダ> [id]`（9 プロンプトで `apply_chat_template` と完全一致するか確認）。前に 1 つ多い BOS は既定で落ちる。名前に `(thinking)` があると `enable_thinking=True` を渡すため、単一形の項目名には入れない。
5. **頭のトークンの効きを測る**: `tests/runtime/start_check.py`・`tests/runtime/chat_nll.py` で素の文・手書きの答え・モデル自身の答えを確認する（27B 級は `tests/page/page-27b.ts`）。
6. **実生成を目視確認する**: `tests/scripts/write.sh`（考える形は `tests/runtime/answers.ts`）で実出力を確認する。カードの sampling 推奨値もそのまま鵜呑みにしない。
7. **回帰固定値の更新**: 新アーキテクチャや取り込み経路を通すモデルは `tests/lib/fixed_outputs.py` の `MODELS` と固定値を更新する（`template` や `bos` を変えた場合も `--only=<id>` で再検証）。
8. **サイズ・`note`・命名・翻訳モデルの規則**:
   - **ブラウザ長・サイト容量**: 書式の長いモデルは `tests/browser/e2e.ts` の上限（256 トークン）を確認する。サイト同梱モデルは `bytes` と `tests/checks/dist-check.ts` の容量上限（1 GiB）を確認する。
   - **`note` の端末表記は規則と一致させる**: `src/models/memory.ts` の `devicesOf()` が「desktop only」（読み込んだ大きさ + `PAGE_MEMORY` 300 MB が 2 GiB 超）・「Chrome and Firefox」（`modelBytes()` が 4 GiB 超または `wide: true`）・`needs: N`（`desktop only (needs N GB of memory)`）を決める。`models-check.ts` が `bytes` / `loaded` / `converted` と `note` の桁・表記を照合する。
   - **`converted` は変換器サイズから実測する**: HF API のパラメータ数から概算せず、`python3 tests/runtime/quant_sizes.py <model-id>`（または `tests/lib/conducting.py` の `converted()`）で変換後チェックポイントの実サイズを取得する。
   - **考える形は `thinks: true` と `generation.thinking` を揃える**: `note` は `thinks` で始め、`models-check.ts` の整合チェックを通す。
   - **`name` の先頭に作り手名を置く**: 元のモデル作成組織名を先頭に置く（量子化・ミラー提供者名は入れない。ルールは `docs/tasks/T535.md`・`docs/tasks/T523.md`、検査は `tests/contracts/models-shared.ts` の `MAKERS` / `NAMING`（`tests/contracts/models-check.ts` 経由））。
   - **翻訳モデル（`TranslatingEntry`）**: `translation: { folder, model, source, target, from, to, shortlist? }`・`bytes`・`source: "mozilla/translations"` を `catalog/models.json` に書き、実ファイル取得は `scripts/fetch_translations.py` に登録する。
   - **言語表記と `japanese` フラグ**: `note` の言語語（「日本語」「English」「中文」等）はモデルカード（無ければ `base_model`）に従う。`japanese: true` は一覧の並び・ピッカー絞り込みに直結する（基準は `docs/tasks/T537.md`・`docs/tasks/T539.md`）。
9. **K 量子化・i 量子化のブロック保持モデル**: `conversion: { dtype: "int8", blocks: true }`、`loaded`（展開後バイト数）、`rebuilt: true` を設定する（`modelBytes()` は `bytes` → `loaded` → `converted` の順で読む）。`models-check.ts` が `conversion.blocks` の全項目に整合規則を適用する。
10. **README と `docs/architecture.md` の件数同期**: HF 件数・GGUF 件数・Q8_0 件数を変更したら `node tests/checks/docs-check.ts` が通るよう両ドキュメントの数を更新する。
11. **`hf.vocabulary.overrides`（GGUF と語彙リポジトリの `config.json` 差分上書き）**:
    - 書けるキーは `catalog/schema.json` の `ConfigOverrides` および `src/python/convert/conduct.py` の `OVERRIDES` にある 4 種（`max_position_embeddings`, `rope_scaling_factor`, `eos_token_id`, `tie_word_embeddings`）のみ（`scripts/python_facts.py` 経由で型生成）。
    - 上書きを付けると保存キー名が長くなる（`models-check.ts` の上限 255 字）。`rope_parameters` 側のキー（`rope_theta` 等）は上書き対象にしない。
