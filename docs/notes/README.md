# Notes（開発・実機・技術チートシート）

`docs/notes/` 配下の現行リファレンス一覧（過去のタスク調査ログ・レビュー記録・アーカイブは git 履歴に保存）。

## 環境・実機・ベンチマーク

- [dev-setup.md](dev-setup.md) — ローカル開発環境（Node 26 / Python `.venv` / Playwright / 参照ツール）のセットアップ
- [owner-devices.md](owner-devices.md) — ターゲット実機（Xiaomi 13T Pro ほか）のメモリ制約・ブラウザ固有挙動・検証フラグ
- [benchmarks/README.md](benchmarks/README.md) — 実機ベンチマーク計測手順と `/benchmark/` JSON アーカイブ仕様
- [benchmarks/2026-12-10-iphone-safari.md](benchmarks/2026-12-10-iphone-safari.md) — iPhone Safari（iOS 18.7 / Safari 27.2・`9edd852`・`?run=quick`）ベンチマーク実測レポート
- [benchmarks/2026-12-03-iphone-safari.md](benchmarks/2026-12-03-iphone-safari.md) — iPhone Safari（iOS 18.7 / WebKit 27.2・`aa53b74`）ベンチマーク実測レポート

## CI・テスト・設計リファレンス

- [browser-test-matrix.md](browser-test-matrix.md) — `tests/browser/` 配下のブラウザテスト 3 エンジン（Chromium / Firefox / WebKit）対応マトリクス（T2694）
- [family-support-matrix.md](family-support-matrix.md) — `FAMILIES` 全 152 ファミリーの `safetensors` / `GGUF` / `LAYOUTS` 対応状況マトリクス（T3123）
- [new-family-catalog-candidates.md](new-family-catalog-candidates.md) — 新規ファミリー向け非ゲート Hugging Face カタログ候補調査（T3113）
- [ci-workflows-playbook.md](ci-workflows-playbook.md) — `.github/workflows/` 全 15 ワークフローの一覧・トリガー・障害対応プレイブック（T2696）
- [ci-optimization-t918.md](ci-optimization-t918.md) — CI ワークフローのボトルネック監査・共通キャッシュ鍵・計測ベースライン（T918）
- [python-ts-boundary.md](python-ts-boundary.md) — Python / TypeScript・WASM・WGSL 3層境界仕様とゼロ Pyodide 経路の撤去基準（T966.1 / T1415）

## 技術チートシート（`learned/`）

- [learned/models.md](learned/models.md) — モデル・家族別の実装ポイントと落とし穴
- [learned/webgpu.md](learned/webgpu.md) — WebGPU パイプライン・端末鍵・配置ルール・特殊量子化/層対応
- [learned/cpu-kernels.md](learned/cpu-kernels.md) — WASM SIMD カーネル・スレッド・メモリ・サンプリング不変条件
- [learned/tokenizers.md](learned/tokenizers.md) — BPE / byte-level BPE / SentencePiece / PLaMo / Tekken の実装規則
- [learned/hf-and-conversion.md](learned/hf-and-conversion.md) — HF 取得・変換・GGUF 単独変換・`chat_template` の不変条件

## 機能・モデル追加手順の詳細（`adding/`）

[docs/agents/adding.md](../agents/adding.md) から参照される手順全文および PR チェックリスト:

- [adding/new-model-pr-checklist.md](adding/new-model-pr-checklist.md) — 新規モデル追加 PR チェックリスト & 自動検証ガイド
- [adding/architecture.md](adding/architecture.md) / [adding/dtype.md](adding/dtype.md) / [adding/failures.md](adding/failures.md) / [adding/family.md](adding/family.md) / [adding/file-format.md](adding/file-format.md) / [adding/gguf-sources-tokenizers.md](adding/gguf-sources-tokenizers.md) / [adding/kernel.md](adding/kernel.md) / [adding/layer-kind.md](adding/layer-kind.md) / [adding/messages-plan-keys.md](adding/messages-plan-keys.md) / [adding/models-list.md](adding/models-list.md) / [adding/runtime-python-page-parts.md](adding/runtime-python-page-parts.md) / [adding/sampling.md](adding/sampling.md) / [adding/shaders.md](adding/shaders.md) / [adding/test-fixtures.md](adding/test-fixtures.md)

## ガイド（`guides/`）

- [guides/contributing-task-ledger.md](guides/contributing-task-ledger.md)
- [guides/mobile-optimization.md](guides/mobile-optimization.md)
- [guides/model-family-matrix.md](guides/model-family-matrix.md)
- [guides/quantization-selection.md](guides/quantization-selection.md)
- [guides/rag-structured-tools-mcp.md](guides/rag-structured-tools-mcp.md)
- [guides/security-privacy-whitepaper.md](guides/security-privacy-whitepaper.md)
- [guides/testing-strategy.md](guides/testing-strategy.md)
- [guides/translation-voice-asr.md](guides/translation-voice-asr.md)
- [guides/wasm64-simd-coi-matrix.md](guides/wasm64-simd-coi-matrix.md)
- [guides/webgpu-troubleshooting.md](guides/webgpu-troubleshooting.md)

## マイルストーン記録（`milestones/`）

- [milestones/t1499-integrated-verification.md](milestones/t1499-integrated-verification.md)
- [milestones/t1500-milestone-audit.md](milestones/t1500-milestone-audit.md)
- [milestones/t2996-ledger-archive-integrity.md](milestones/t2996-ledger-archive-integrity.md)
- [milestones/t2997-debt-and-perf-summary.md](milestones/t2997-debt-and-perf-summary.md)
- [milestones/t2998-live-site-readiness.md](milestones/t2998-live-site-readiness.md)
- [milestones/t2999-roadmap-t3001.md](milestones/t2999-roadmap-t3001.md)
- [milestones/t3000-final-certification.md](milestones/t3000-final-certification.md)
- [milestones/t3146-history-regression-audit.md](milestones/t3146-history-regression-audit.md)
- [milestones/t3147-quality-gates.md](milestones/t3147-quality-gates.md)
- [milestones/t3147-audit-summary.md](milestones/t3147-audit-summary.md)
- [milestones/t3147-final-certification.md](milestones/t3147-final-certification.md)
- [milestones/t3148-final-certification.md](milestones/t3148-final-certification.md)
- [milestones/t3149-final-certification.md](milestones/t3149-final-certification.md) — T3149 継続品質保証・最終認定レポート
- [milestones/t3150-final-certification.md](milestones/t3150-final-certification.md) — T3150 高密度 800MB マトリクス検証・最終認定レポート
- [milestones/t3151-final-certification.md](milestones/t3151-final-certification.md) — T3151 全資産・全環境・全モデル極限高密度マトリクス検証・最終認定レポート
- [milestones/t3152-final-certification.md](milestones/t3152-final-certification.md) — T3152 全資産・全環境・全モデル超極限高密度マトリクス検証・最終認定レポート
- [milestones/history-compression-t3154.md](milestones/history-compression-t3154.md) — 過去履歴（T1〜T3153・累計 6,518 コミット）圧縮分析レポート
