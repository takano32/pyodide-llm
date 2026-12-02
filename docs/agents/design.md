# 設計の決まり（現行の不変条件）

経緯と詳細事例は [docs/notes/archive/design-2026-12-01.md](../notes/archive/design-2026-12-01.md) および [docs/notes/learned/design.md](../notes/learned/design.md) を参照。

## 設計の物差し

- **疎結合を最優先**: 単独テスト可能性・機能/モデル追加時の変更局所化を基準にする。
- **ファイルサイズ目安**: 製品ファイルは **1 ファイル 50 KB・800 行以下**（`node tests/unchanged/unchanged.ts sizes`）。意味の切れ目で分割する。
- **過剰抽象の禁止**: 分岐が 2 つ以上ある場所だけ表・登録簿・Adapter を使う。実装が 1 つだけの場所に抽象層を作らない。
- **窓口と内部**: 外部公開名のみ窓口に残す。テスト専用エクスポートは窓口に出さず内部部品から直接読む。
- **守りの網**: 大規模リファクタでは `node tests/unchanged/unchanged.ts`（`origin/main` 比較）で意図しない挙動変化がないことを確かめる。予定した変更は実装前に明記する。

## モジュール・バンドル・Python 配布

- **Vite 8 MPA・Preact**: ビルドは `vite.config.ts`（`index.html`・`benchmark/index.html`・`decide/index.html`）で行い、UI は Preact と `@preact/signals` で組む。
- **宣言的分割カタログ**: モデル定義は `catalog/models.json` に集約し、ビルド時に `catalog/generated/{index,recipes}.json` へ分割生成して `src/models/catalog.ts` から読み込む。
- **静的 import**: 隣接ファイルは拡張子付き静的 import（`./x.ts`）。遅延ロードは `import("./name.ts")`、Worker は `new Worker(new URL(..., import.meta.url), { type: "module" })`。
- **著作権コメント**: バンドル後も残すため他プロジェクト由来の著作権・許諾文は `/*! ... */` に書く（WGSL 文字列内には書かない）。
- **チャンク分離**: Worker 入口と遅延ロードされる `forward` 塊の両方から import される共有モジュールを作らない。
- **Python zip 配布**: `src/python/` のパッケージ配下に置けば自動で zip 化される（パッケージ外 `.py` は `tests/contracts/python-archive-check.ts` が拒否）。相対 import を使わずパッケージ名で import する。
- **隔離・SW**: Service Worker 登録と `?coi=off` は `src/page/isolation.ts` の 1 か所（他モジュールを import しない）。`public/coi.js` の重要部分は `tests/contracts/coi-js-check.ts` がハッシュ監視する。

## TypeScript の型

- **4 つのプログラム**: `tsconfig.page.json`・`tsconfig.worker.json`・`tsconfig.sw.json`・`tsconfig.tests.json` を `npm run types` / `npm run check` で検証する。
- **型専用 import**: 必ず `import type { X } from ...` を使う（`import { type X }` は Node 実行時に空 import になる）。
- **`any` 禁止**: `src/` 内の `as any` / 明示 `any` は 0 件（`tests/types.ts` の `ANY_MOST = 0`）。新規グローバルは `src/globals.d.ts` と `AMBIENT` に宣言する。
- **Worker 最上位**: Worker 入口で `onmessage` 登録前に `await` しない（`tests/contracts/receivers-check.ts`）。
- **型は境界に閉じて書く**: インデックス型を避けユニオン・リテラル型で閉じる。Python / テスト間の境界は `tests/contracts/*-check.ts` で両端を突き合わせる。

## Python エンジンと変換器

- **単一真実源**: レイアウトと行定義は `engine/layout.py`・`engine/layouts.py`（`LAYOUTS`）、オプションは `engine/model.py`（`OPTIONS`）。
- **JsProxy 変換**: JS からの値展開は `engine/proxy.py` の `plain()` に集約する。
- **生成ループ単一化**: `generate()` のループは 1 か所で文生成・履歴・統計を管理する。長文翻訳（`engine/document.py`）はループ外から切れ端ごとに呼ぶ。
- **変換器と JS の境界**: `convert/conduct.py` のジェネレータが要求（`text`/`bytes`/`range`/`size`/`stream`）を yield し、取得と保存は JS 側が行う。
- **変換器バージョン**: チェックポイントのバイト列や `options` の出力形式を変えたら `src/python/convert/version.py` の `CONVERTER` を必ず上げる。

## 推論ランタイム（CPU / WebGPU）

- **アーキテクチャ非依存**: `createForward()` はアーキテクチャ名・層種別名・dtype 名を分岐比較せず、`Plan` と表（`LAYER_KINDS`・`WORK`・`PACKED`）に従う。
- **事前見積もり一致**: `footprint()`・`gpuBytes()`・`gpuOnlyUnfit()` はエンジンと同じ表から算出する。
- **プロンプト途中打ち切り**: logits 不要トークンは状態を持つ最終層（`lastKept() + 1`）で止める。
- **GPU 不採用理由**: 文字列比較せず `forward/reasons.ts` の `REASONS` 値で扱う。
- **シェーダ目録と端末鍵**: 実行する WGSL はすべて `shaders/engine.ts` の目録に登録する。行順・1 文字変更で端末キャッシュ鍵が変わるため不要な文言変更をしない。Uniform バッファは構造体担当部品のファクトリで作る。
- **NaN 安全な比較**: 閾値判定は「範囲内なら pass」の形で書く（`NaN` が不等号をすり抜けるのを防ぐ）。

## エラー・失敗・テスト設計

- **黙った `catch` 禁止**: `catch` は `console.warn` / `console.debug` で理由出力・再 throw・または `tests/checks/silent-check.ts` の `SILENT` 表に理由登録のいずれかにする。
- **Worker 完了判定**: 仕事完了は `ready`・`bench`・`done`・`error` のホワイトリストのみで判定する。
- **テストの原則**:
  - 合成モデルの寸法は 1 に潰さず、グループ複数・周回複数・4 要素端数 0〜3 を踏む値にする。
  - 手書き `Plan` を作らず `tests/lib/plans.ts` 経由で Python の `forward_plan()` を使う。
  - 新しい検査を足したら、意図的に壊したケースで落ちることを 1 回確認する。
  - 性能比較は同一プロセスで新旧を交互・順序反転で測り（`tests/bench/compare-engines.ts`）、1〜2% の差は雑音として読まない。
