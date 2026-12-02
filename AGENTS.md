# AGENTS

Pyodide（WASM 版 Python）だけでブラウザ上で LLM を動かす実験リポジトリ。タスク台帳は [TASKS.md](TASKS.md)、完了済みは [docs/tasks/README.md](docs/tasks/README.md)。

## 必守ルール

- **会話と報告**: 持ち主とは日本語で短く読点少なめ。重要な判断（外向き・取り消し不可・方針変更・ライセンス）以外は自動で進めタスクが尽きるまで続ける。
- **言語と構成**: なるべく Python、次に TypeScript（`.mjs` 新規不可）。バイナリはコミットせずビルド時生成（`make models`）。ライセンスは **MPL-2.0**。
- **作業場所**: `$HOME`・`/tmp` に黙って書かない。作業ファイルは `.tmp/`、venv は `.venv/`。ワークツリーは `~/GitHub/pyodide-llm.<name>` に作り統合後に削除。
- **コミットと台帳**: タスク単位（`T番号: ...`、英語命令形）でコミット。完了タスクは `python3 tests/ledger.py split` で `docs/tasks/T番号.md` へ移す（目次は手編集禁止）。
- **手元と CI**: 手元は pytest・smoke・型・ビルド・小モデル実ブラウザ確認まで。**WebGPU・GB 級モデル・Firefox/WebKit・速度判定は CI のみ**。
- **品質優先**: 速さよりきれいなコード。推測で数値を書かず未計測は「未計測」と明記。

## 最小検証コマンド

```sh
.venv/bin/python -m pytest tests -q
python3 scripts/python_facts.py
python3 tests/ledger.py --check
npm run check && npm run build && node tests/checks/dist-check.ts
```

## 詳細ドキュメント（`docs/agents/`）

エージェントの挙動に影響するルールと現行の不変条件のみを置く。経緯や過去ログは [docs/notes/archive/](docs/notes/archive/README.md) を参照。

| ファイル | 内容 |
|---|---|
| [docs/agents/documentation.md](docs/agents/documentation.md) | ドキュメント配置・更新・蒸留ルール |
| [docs/agents/workflow.md](docs/agents/workflow.md) | 作業・並列・コミット・台帳運用ルール |
| [docs/agents/policy.md](docs/agents/policy.md) | 決定済み方針（方針 1〜11） |
| [docs/agents/structure.md](docs/agents/structure.md) | 現行ディレクトリ構成とファイル配置 |
| [docs/agents/design.md](docs/agents/design.md) | 現行の設計制約・不変条件 |
| [docs/agents/adding.md](docs/agents/adding.md) | モデル・家族・カーネル・シェーダ等の追加手順 |
| [docs/agents/findings.md](docs/agents/findings.md) | 実装判断に効く確定仕様・境界条件 |
| [docs/agents/pitfalls.md](docs/agents/pitfalls.md) | 踏んではいけない既知の落とし穴チェックリスト |
| [docs/agents/verification.md](docs/agents/verification.md) | 変更別の検証手順（手元・CI・デプロイ） |
| [docs/agents/README.md](docs/agents/README.md) | 一覧と過去蒸留アーカイブへの案内 |
