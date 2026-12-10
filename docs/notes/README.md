# Notes（開発・実機・技術チートシート）

`docs/notes/` 配下の現行リファレンス一覧（過去のタスク調査ログ・レビュー記録・アーカイブは git 履歴に保存）。

## 環境・実機リファレンス

- [dev-setup.md](dev-setup.md) — ローカル開発環境（Node 26 / Python `.venv` / Playwright / 参照ツール）のセットアップ
- [owner-devices.md](owner-devices.md) — ターゲット実機（Xiaomi 13T Pro ほか）のメモリ制約・ブラウザ固有挙動・検証フラグ
- [benchmarks/2026-12-03-iphone-safari.md](benchmarks/2026-12-03-iphone-safari.md) — iPhone Safari（iOS 18.7 / WebKit 27.2・`aa53b74`）ベンチマーク実測レポート

## 技術チートシート（`learned/`）

- [learned/models.md](learned/models.md) — モデル・家族別の実装ポイントと落とし穴
- [learned/webgpu.md](learned/webgpu.md) — WebGPU パイプライン・端末鍵・配置ルール・特殊量子化/層対応
- [learned/cpu-kernels.md](learned/cpu-kernels.md) — WASM SIMD カーネル・スレッド・メモリ・サンプリング不変条件
- [learned/tokenizers.md](learned/tokenizers.md) — BPE / byte-level BPE / SentencePiece / PLaMo / Tekken の実装規則
- [learned/hf-and-conversion.md](learned/hf-and-conversion.md) — HF 取得・変換・GGUF 単独変換・`chat_template` の不変条件

## 機能・モデル追加手順の詳細（`adding/`）

[docs/agents/adding.md](../agents/adding.md) から参照される手順全文:

- [adding/architecture.md](adding/architecture.md) / [adding/dtype.md](adding/dtype.md) / [adding/failures.md](adding/failures.md) / [adding/family.md](adding/family.md) / [adding/file-format.md](adding/file-format.md) / [adding/gguf-sources-tokenizers.md](adding/gguf-sources-tokenizers.md) / [adding/kernel.md](adding/kernel.md) / [adding/layer-kind.md](adding/layer-kind.md) / [adding/messages-plan-keys.md](adding/messages-plan-keys.md) / [adding/models-list.md](adding/models-list.md) / [adding/runtime-python-page-parts.md](adding/runtime-python-page-parts.md) / [adding/sampling.md](adding/sampling.md) / [adding/shaders.md](adding/shaders.md) / [adding/test-fixtures.md](adding/test-fixtures.md)
- [ci-optimization-t918.md](ci-optimization-t918.md) — CI workflow bottleneck audit, shared cache keys, and timing baselines (T918).
- [python-ts-boundary.md](python-ts-boundary.md) — Python / TypeScript 3層境界設計とゼロ Pyodide 経路の撤去基準（T966.1）
