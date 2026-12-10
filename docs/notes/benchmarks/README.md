# Benchmark Archives (`docs/notes/benchmarks/`)

`/benchmark/` の JSON エクスポートを保管し `docs/performance.md` の端末横断比較表を自動生成するためのアーカイブディレクトリ。

## 新規端末 JSON の追加手順

1. 対象端末のブラウザで `/benchmark/`（モバイルは `/benchmark/?run=quick`）を実行し、完了後に JSON をエクスポートする。
2. `YYYY-MM-DD-<deviceKey>.json` 形式で本ディレクトリへ保存する（例: `2026-12-10-ios-safari-apple-gpu-4c.json`）。
3. 必須トップレベルキー（`schemaVersion: 1`・`exportedAt`・`deviceKey`・`environment`・`results`）を含める。任意フィールド（`nextgen`・`gpu`・`memory` 等）が欠損していても集計時に `—` として安全に扱われる。
4. 以下を実行して `docs/performance.md` の比較表を同期・検証する:

```bash
python3 scripts/summarize_benchmarks.py --write
python3 scripts/summarize_benchmarks.py --check
```

CI（`.github/workflows/tests.yml`）は `python3 scripts/summarize_benchmarks.py --check` を実行し、`docs/performance.md` とのドリフトを自動検出する。
