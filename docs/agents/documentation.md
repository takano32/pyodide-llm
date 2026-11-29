# ドキュメントのルール

このリポジトリのドキュメント配置・更新タイミング・書き方・検証の決まり。[AGENTS.md](../../AGENTS.md) や [docs/README.md](../README.md) から参照する。

## 1. どこに何を書くか（配置の決まり）

| パス | 対象・言語 | 役割と保守ルール |
|---|---|---|
| [AGENTS.md](../../AGENTS.md) | エージェント向け（日本語） | 必守ルール・最小検証コマンド・`docs/agents/` への案内のみ。**限界まで小さく保つ**（3 KiB 前後を目安とし長文や履歴を直接書き足さない）。 |
| [docs/agents/](README.md) | エージェント向け（日本語） | 現行の作業ルール・方針・構成・設計・追加手順・知見・落とし穴・検証手順の本体。**「いまの形」を上書きで更新**し「T○○ から」の追記を重ねない。 |
| `docs/agents/history/` | アーカイブ（日本語） | 過去の蒸留で削られた記述の復元。**読み取り専用**（追記・改変しない）。 |
| [TASKS.md](../../TASKS.md) | タスク台帳（日本語） | **アクティブなタスク（未着手・進行中・判断待ち・端末計測待ち）のみ**。完了・反映済みになったら `ledger.py split` で `docs/tasks/` へ移す。 |
| [docs/tasks/](../tasks/README.md) | 完了アーカイブ（日本語） | 完了済みタスクの個別ファイル（`T番号.md`）、自動生成目次 `README.md`、および [wont-do.md](../tasks/wont-do.md)（やらないと決めたこと）。 |
| [docs/notes/](../notes/README.md) | 調査・設計メモ（日本語） | 個別タスクの調査記録・設計案・実測ログ・持ち主の判断記録。新規追加したら [docs/notes/README.md](../notes/README.md) の索引にも 1 行足す。 |
| [README.md](../../README.md) / `docs/*.md` | 訪問者・開発者向け（英語） | 利用者向け概要と英語技術ガイド（[architecture.md](../architecture.md)・[quantization.md](../quantization.md)・[webgpu.md](../webgpu.md)・[performance.md](../performance.md)）。新機能・新家族・新量子化形式を足したら同じコミットで更新する。 |

## 2. 更新タイミング

- **コードと同じコミットで更新**: 新しいモデル家族・アーキテクチャ・量子化形式・設計変更・落とし穴・実測値は実装と同じタスクコミットでドキュメントも更新する。
- **完了タスクの分割**: `TASKS.md` の状態を `完了` または `反映済み` にしたら必ず `python3 tests/ledger.py split` を実行して `docs/tasks/T番号.md` へ移す。`TASKS.md` 冒頭の目次と `docs/tasks/README.md` は自動生成のため**手編集しない**。
- **CI・デプロイの扱い**: `*.md` と `docs/**` のみの変更は `.github/workflows/deploy.yml` の `paths-ignore` 対象となりデプロイが走らない（不要な CI を回さない）。

## 3. 書き方の決まり

- **言語とトーン**:
  - `README.md` と `docs/{architecture,quantization,webgpu,performance}.md` は英語で簡潔に書く。
  - `AGENTS.md`・`TASKS.md`・`docs/agents/`・`docs/tasks/`・`docs/notes/` は日本語で短く読点少なめに書く。
- **用語の統一**:
  - Worker の並列実行スレッドは「**ソフトウェアスレッド**」（ハードウェアは「論理コア」）。
  - 予備経路は「**フォールバック**」、子・孫の単位は「**子タスク**」「**孫タスク**」。
  - 1 トークン生成は「**ステップ**」、プロンプトの一括処理は「**プロンプトのブロック**」（「歩」は使わない）。
- **タスク番号と見出し**:
  - 番号は `T番号` / `T番号.子` / `T番号.子.孫` のみ（数字と点以外の文字を使わない。欠番は再利用しない）。
  - 見出しは `### T番号 [種類][分野] 題 — 状態: ...` の形式にそろえる。
- **数値と事実**:
  - 推測で数値を書かない。測っていない値は「未計測」と明記する。
  - git の履歴で分かる経緯を現行ドキュメントに長々と残さない。残す価値がある詳細や過去ログは `docs/notes/` または `docs/agents/sessions.md` に退避し、削って消さない。
- **相対リンク**:
  - リポジトリ内の参照は相対パスでリンクする。ファイルを移動・分割したらリンク先を必ず更新する。

## 4. 変更後の検証コマンド

ドキュメントや台帳を編集したら以下を実行して整合性を確かめる。

```sh
python3 tests/ledger.py split        # 完了・反映済みタスクを docs/tasks/ へ移動し目次を再生成
python3 tests/ledger.py --check      # 台帳・目次の整合性チェック
node tests/docs-check.ts             # README.md・docs/architecture.md とモデル/家族数の整合性チェック
```
