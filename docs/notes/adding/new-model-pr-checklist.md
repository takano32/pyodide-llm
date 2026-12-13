# 新規モデル追加 PR チェックリスト & 自動検証ガイド

`catalog/models.json` に新規モデルを追加する PR 向けのチェックリストと、リポジトリ標準の自動検証コマンドをまとめたガイドです。詳細な設計背景や例外ルールは `docs/notes/adding/models-list.md`・`docs/notes/adding/gguf-sources-tokenizers.md`・`docs/notes/adding/family.md` を参照してください。

## 1. 変換レシピ・スキーマ整合性（Conversion Recipe）

- [ ] `catalog/models.json` のエントリが `catalog/schema.json` の必須フィールド（`id`, `name`, `note`, `japanese`, `options`, `generation`, `prompt`, `placeholder`, `family`, `architecture`, `params_b`, `context_length`、およびリモートモデルの `hf`, `download`, `converted` / `loaded`, `conversion`）を満たしている。
- [ ] GGUF モデルの場合、テンソル名・型・形状が変換器と整合していることを `tests/eval/gguf_check.py` で確認した。
- [ ] ローカル変換や量子化を行う場合、`scripts/convert_hf.py` / `scripts/quantize.py` の出力形式と `conversion.dtype` が一致している。
- [ ] `bos` と `template` を必ず組で指定（または両方とも変換器任せ）し、`src/models/formats.ts` の定数・`tests/contracts/bos-check.ts`・`tests/eval/format_check.py` でトークン列が公式 `apply_chat_template` と一致することを確認した。
- [ ] `thinks: true` のモデルでは `generation.thinking` が正の整数かつ `context_length` 未満であり、`note` が `thinks` で始まることを確認した。

```bash
python3 tests/eval/gguf_check.py --help
python3 tests/eval/format_check.py --help
node tests/contracts/bos-check.ts
```

## 2. PPL・精度・生成スモーク検証（PPL / Sanity Check）

- [ ] Perplexity（PPL）を `tests/eval/perplexity.py` または `tests/eval/perplexity.ts` で計測し、量子化・変換による破綻がないことを確認した。
- [ ] 量子化品質の回帰チェック（`tests/eval/quant_quality.py`）に異常がないことを確認した。
- [ ] 先頭トークンの影響とチャット NLL を `tests/runtime/start_check.py`・`tests/runtime/chat_nll.py` で確認した。
- [ ] 実際の生成文を `tests/runtime/answers.ts` で出力し、文字化け・繰り返し崩壊・stop token 漏れがないことを目視確認した。

```bash
python3 tests/eval/perplexity.py --help
node tests/eval/perplexity.ts --help
python3 tests/eval/quant_quality.py --help
python3 tests/runtime/start_check.py --help
python3 tests/runtime/chat_nll.py --help
node tests/runtime/answers.ts --help
```

## 3. ライセンス・出典・URL 到達性検証（License & URL Verification）

- [ ] `hf.revision` および `hf.vocabulary.revision` が 40 桁の commit SHA でピン留めされており、`original` と語彙元リポジトリの対応が正しい。
- [ ] 元モデルリポジトリと GGUF リポジトリの両方について、モデルカード本文まで確認した上で `catalog/models.json` の `licenses` / `notices` / `licenseTexts` に登録し、`src/models/licenses.ts`（`LICENSES` / `NOTICES` / `LICENSE_TEXTS`）と一致している。
- [ ] `scripts/check_hf_links.py` で Hugging Face URL の到達性・ゲート有無・リダイレクトがないことを確認した。

```bash
python3 scripts/check_hf_links.py --summary
node tests/contracts/hf-links-check.ts
```

## 4. ファイルサイズ・メモリ階層・端末適合性（File Size & Memory Tier）

- [ ] `download` に実取得バイト数、`converted`（または `loaded`）に実変換後チェックポイントサイズを設定した（パラメータ数からの概算ではなく `tests/runtime/quant_sizes.py` で実測）。
- [ ] `note` のサイズ表記・量子化形式（`GGUF`, `int8` など）が `download`・`converted`・`conversion` と一致している。
- [ ] `src/models/memory.ts`（`requiredMemoryGb`, `devicesOf`, `fits`, `exceedsMaxBuffer`）および `src/models/picker-meta.ts`（`deviceClassOf`, `assessCompatibility`）の判定が想定端末階層と一致している。
- [ ] サイト同梱モデルを増減させた場合、`Makefile` のビルド対象と `tests/checks/bundle-budget-check.ts` / `tests/checks/dist-check.ts` の容量上限内であることを確認した。

```bash
python3 tests/runtime/quant_sizes.py --help
node tests/contracts/sizes-check.ts
node tests/contracts/picker-meta-check.ts
node tests/checks/bundle-budget-check.ts
```

## 5. カタログ生成・契約・型・ビルド自動検証（Catalog Build / Contracts / Types / Dist-Check）

- [ ] `npm run codegen`（`scripts/build_catalog_split.py`）を実行し、`catalog/generated/index.json` と `catalog/generated/recipes.json` を最新化した。
- [ ] `scripts/verify_catalog.py`・`scripts/gen_schema.py --check`・`tests/contracts/catalog-check.ts`・`tests/contracts/models-check.ts` が全て通る。
- [ ] HF モデル件数・GGUF 件数・Q8_0 件数が変わった場合、`README.md` と `docs/architecture.md` の数値を更新し、`tests/checks/docs-check.ts` を通した。
- [ ] 新規モデルに対応するカタログ監査単体テスト（`tests/unit/` 配下）を追加し、`src/models/catalog.ts`・`src/models/listed.ts` との整合を検証した。
- [ ] PR マージ前に型・Lint・契約・ビルド・`dist-check`・プリフライトを通して全件グリーンを確認した。

```bash
# 1. 分割カタログ再生成 & スキーマ検証
npm run codegen
npm run codegen:check
python3 scripts/verify_catalog.py
python3 scripts/gen_schema.py --check

# 2. モデル契約 & ドキュメント同期チェック
node tests/contracts/catalog-check.ts
node tests/contracts/models-check.ts
node tests/checks/docs-check.ts

# 3. 型・Lint・契約テスト・ユニットテスト
npm run types
npm run lint
npm run contracts
npm run test:unit

# 4. 本番ビルド・dist 検証・最終プリフライト
npm run build
node tests/checks/dist-check.ts
npm run preflight
```

参考: `package.json` のスクリプト定義および `scripts/preflight_check.py` / `scripts/update_catalog_entry.py` も必要に応じて併用してください。
