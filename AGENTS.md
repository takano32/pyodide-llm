# AGENTS

Pyodide（WASM 版 Python）だけでブラウザ上で LLM を動かす実験リポジトリ。タスク台帳は [TASKS.md](TASKS.md)、完了済みは [docs/tasks/README.md](docs/tasks/README.md)。

## 必守ルール

- **会話と報告**: 持ち主とは日本語・短く・読点少なめ。重要な判断（外向き・取り消し不可・方針変更・ライセンス）以外は自動で進め、タスクが尽きるまで続ける。
- **言語と構成**: なるべく Python、次に TypeScript（`.mjs` 新規不可）。バイナリはコミットせずビルド時生成（`make models`）。ライセンスは **MPL-2.0**。
- **作業場所**: `$HOME`・`/tmp` に黙って書かない。作業ファイルは `.tmp/`、venv は `.venv/`。ワークツリーは `~/GitHub/pyodide-llm.<name>` に作り、統合後に削除。
- **コミットと台帳**: タスク単位（`T番号: ...`、英語命令形）でコミット。完了タスクは `python3 tests/ledger.py split` で `docs/tasks/T番号.md` へ移す（目次は手編集禁止）。
- **手元と CI**: 手元は pytest・smoke・型・ビルド・小モデル実ブラウザ確認まで。**WebGPU・GB 級モデル・Firefox/WebKit・速度判定は CI のみ**。
- **品質優先**: 速さよりきれいなコード。推測で数値を書かず、未計測は「未計測」と明記。

## 最小検証コマンド

```sh
.venv/bin/python -m pytest tests -q
python3 scripts/python_facts.py
python3 tests/ledger.py --check
npm run types && npm run build && node tests/dist-check.ts
```

## 詳細ドキュメント（`docs/agents/`）

| ファイル | 内容 |
|---|---|
| [docs/agents/documentation.md](docs/agents/documentation.md) | ドキュメントの配置・更新・書き方・検証ルール |
| [docs/agents/workflow.md](docs/agents/workflow.md) | 作業の決まり・持ち主の指示・並列/直列・bun |
| [docs/agents/policy.md](docs/agents/policy.md) | プロジェクトの目的と方針（方針 1〜10） |
| [docs/agents/structure.md](docs/agents/structure.md) | 現在の構成（製品・試験・道具の配置） |
| [docs/agents/design.md](docs/agents/design.md) | 設計の決まり（いまの形） |
| [docs/agents/adding.md](docs/agents/adding.md) | 物を足す手順（モデル・家族・アーキ・カーネル・シェーダ等） |
| [docs/agents/findings.md](docs/agents/findings.md) | これまでに分かったこと（決定・実測・理由） |
| [docs/agents/pitfalls.md](docs/agents/pitfalls.md) | 落とし穴（実際に踏んだもの） |
| [docs/agents/verification.md](docs/agents/verification.md) | 検証手順（手元・CI・デプロイ確認） |
| [docs/agents/sessions.md](docs/agents/sessions.md) | 過去の再開メモ・進行ログ（TASKS.md から移設） |
| [docs/agents/README.md](docs/agents/README.md) | 全一覧と過去の蒸留復元（`history/`・`docs/notes/`） |
