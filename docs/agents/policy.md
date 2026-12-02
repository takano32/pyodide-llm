# 決定済み方針（方針 1〜11）

Pyodide（WASM 版 Python）だけでブラウザ上で LLM を動かす実験リポジトリ。方針変更は持ち主に確認する。

1. **バイナリをリポジトリに入れない**: モデルの取得・変換・量子化・分割はビルド時（`make models`）に行う。
2. **Pyodide は常に最新版を実行時解決**: バージョン定数を置かない（`src/runtime/worker/pyodide.ts`）。CDN 障害対策は足さない。`public/coi.js` で COOP/COEP 付与とオフライン保持（既定、`?offline=off` で無効、登録失敗時は 1 コア動作）。
3. **Node 26（`.nvmrc`）・Vite 8 MPA・Preact + Signals・npm workspaces**: ページは Vite 8 MPA（`vite.config.ts`・`index.html`・`benchmark/index.html`・`decide/index.html`）と Preact + `@preact/signals` のチャット風 UI。ワークスペース構成は `packages/*` と `apps/*`。
4. **既定モデルと一覧並び**: 既定は `Shisa V2.1c LFM2 350M`（`catalog/models.json` の `defaultModel` を `src/models/catalog.ts`・`src/models/listed.ts` の `DEFAULT_MODEL` として公開、500 MB 以下を `tests/contracts/models-check.ts` が検証）。`MODELS` は「日本語対応の軽い→重い、次に英語のみの軽い→重い」で自動整列。500 MB 超の再取得は `asksBefore()`（`src/models/memory.ts`）で確認を挟む。
5. **量子化と既定設定**: 大きいモデルは int8 配布＋原本選択可。int8 未満は品質低下 3〜5% まで許容（6 ビット採用）だが**コードのきれいさを速さより優先**。既定値で手加減しない（`steps: 0`、コンテキストはモデル上限か 4096 まで、`?context=N` で超過許可）。
6. **GitHub Pages で動作**: 静的ホスティング前提。スレッドは隔離成功時のみ使い非隔離端末でも 1 コアで動作。Safari 非対応機能（Memory64 等）も追加可。
7. **コミットとデプロイ**: 関心ごと単位・英語命令形の件名。`main` へ push で自動デプロイ。
8. **ライセンスでモデルを除外しない**: 非商用・ゲート付き原本の写しも掲載。ライセンス名はモデルカードから写す（例外は `src/models/licenses.ts` 参照）。
9. **既定で WebGPU を自動利用**: WebGPU 有効端末では既定で GPU を使い、実測で CPU より遅ければ自動フォールバック（手動トグルは作らない）。2 重保持できない大型モデルは読み込み前に GPU 専用と判定する。
10. **ライセンスは MPL-2.0**: 他プロジェクトからコードを取り込む場合は元著作権と許諾文全文をコメントに残す。GPL 等のコピーレフトのコードは写さない。
11. **依存ライブラリはバージョンを固定せず常に最新追従**: `package.json` 等で固定バージョンをピン留めせず最新版（`latest`）へ追従する。計算コア（`src/runtime/forward/`・`src/runtime/gpu/`・`kernels/`）は自前実装を維持し、周辺基盤（Lint・テスト・境界検証・テンプレート・UI 等）は最新の外部ライブラリを積極的に活用する。
