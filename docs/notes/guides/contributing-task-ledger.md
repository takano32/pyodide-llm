# コントリビューション・タスク台帳運用クイックリファレンス

本リポジトリにおけるタスク台帳（`TASKS.md`・`docs/tasks/`・`CHANGELOG.md`）の運用、コミット規約、および手元／CI 検証の要点をまとめた実務リファレンスです（T2976）。詳細な方針は [AGENTS.md](../../../AGENTS.md)・[docs/agents/workflow.md](../../agents/workflow.md)・[docs/agents/verification.md](../../agents/verification.md) を参照してください。

## 1. 台帳ファイル構成

| パス | 役割 | 更新方法 |
|---|---|---|
| `TASKS.md` | 未着手・進行中のタスク本体と先頭目次 | 本文を編集し、目次は `tests/ledger.py index` / `split` で自動生成（手編集禁止） |
| `docs/tasks/T<番号>.md` | 完了済みタスクのアーカイブ（1 タスク 1 ファイル） | `python3 tests/ledger.py split` で `TASKS.md` から自動移動 |
| `docs/tasks/README.md` | 完了済みタスクの総目次（子・孫タスクをインデント表示） | `python3 tests/ledger.py index` / `split` で自動生成（手編集禁止） |
| `docs/tasks/wont-do.md` | やらないと決めたタスクの記録 | 判断理由とともに追記 |
| `CHANGELOG.md` | `docs/tasks/T*.md` から生成する月次・領域別変更履歴 | `python3 scripts/gen_changelog.py --write` で自動生成（手編集禁止） |

## 2. タスク採番・見出し書式・優先度ラベル

### 見出し書式と階層化
- 全タスク（マイルストーン・横断統合・最終検証を含む）に連番 `T<番号>` を採番します（番号に使える文字は数字と `.` のみ）。
- 見出しレベルで階層を表します。子タスク（`Txx.yy`）・孫タスク（`Txx.yy.zz`）は完了後も親ファイル（`docs/tasks/Txx.md`）内に見出しとして保持します。

```markdown
### T1234 [高][Python] タスクタイトル — 状態: 進行中
#### T1234.1 [高][設計] 子タスクタイトル — 状態: 完了（2026-12-01）
##### T1234.1.1 [中][テスト] 孫タスクタイトル — 状態: 完了（2026-12-01）
```

### 優先度ラベルと領域タグ
- **優先度ラベル**（`scripts/gen_changelog.py` の `PRIORITY_TAGS`）:
  - `[最優先]` / `[高]` / `[中]` / `[低]` / `[終盤]`
  - `CHANGELOG.md` 生成時は優先度ラベルを除外し、残りの領域タグから 8 カテゴリ（`WebGPU & Shaders`・`CPU & Kernels`・`Models & Conversion`・`Python & Engine`・`UI & UX`・`Benchmarks & Performance`・`CI, Tests & Operations`・`Documentation`、該当なしは `Other`）へ自動分類します。
- **状態の遷移と完了判定**（`tests/ledger.py`）:
  - 状態は `未着手` → `進行中` → `反映済み` → `完了` の順に更新します。
  - トップレベル見出し（`### T<番号>`）の `状態:` が `完了`・`反映済み`・`済` で始まると、`tests/ledger.py split` が完了済みと判定してアーカイブ対象にします。
  - 見出し行または冒頭 30 行以内に完了日（`YYYY-MM-DD`）を記すと、`CHANGELOG.md` の月次グループ化に使われます。
  - 目次や報告のチェックボックスは未完了 `[ ]`・完了 `[x]` で統一します。

## 3. 台帳・CHANGELOG 運用コマンド

```sh
# 完了済みタスクを TASKS.md → docs/tasks/T<番号>.md へ移し、両目次を再生成
# （移動前後で非空行の欠落が無いことを自動検証）
python3 tests/ledger.py split

# 移動せず TASKS.md と docs/tasks/README.md の目次のみ再生成
python3 tests/ledger.py index

# 目次整合性と「完了タスクが TASKS.md に残っていないか」を検証（正常時: ledger: ok）
python3 tests/ledger.py --check

# 肥大化した親アーカイブから子タスクを個別ファイルへ分離する場合のみ使用
python3 tests/ledger.py split-subtasks T<番号>

# CHANGELOG.md を docs/tasks/T*.md から決定的に再生成・検証
python3 scripts/gen_changelog.py --write
python3 scripts/gen_changelog.py --check
python3 scripts/gen_changelog.py --stdout   # 書き込まず出力を確認
```

## 4. コミット・作業環境・並列ワークツリー規約

- **言語と構成**: なるべく Python、次に TypeScript（`.mjs` 新規禁止、JavaScript 新規追加は回避）。バイナリはコミットせずビルド時生成（`make models`）。ライセンスは **MPL-2.0**。
- **作業場所**: `$HOME` や `/tmp` に無断で書き込まない。一時ファイルは `.tmp/`、Python 仮想環境は `.venv/` を使用する。
- **並列ワークツリー**: 変更ファイルが衝突しないタスクのみ並列化し、`~/GitHub/pyodide-llm.<name>` にワークツリーを作成して統合後に削除する。
- **コミットメッセージと push**:
  - タスク単位でコミットを分け、先頭を `T<番号>: ` または `T<番号>.<子>: ` とし英語命令形で記述する（例: `T2976: add contributing and task ledger quick reference`）。
  - コミットと `origin/main` への push はセットで実行する。
- **台帳契約検査（`tests/contracts/task-ledger-check.ts`）**:
  1. `tests/ledger.py --check` が `ledger: ok` を返すこと。
  2. `docs/tasks/T<番号>.md` が見出しを持ち、`### T<番号>` を持つファイルが `docs/tasks/README.md` からリンクされていること。
  3. 直近 20 件のコミット（`Merge `・`Revert `・`chore(deps)`・`CI:`・`TASKS:` プレフィックスを除く）が `T<番号>` で始まり、親タスク ID が `TASKS.md` または `docs/tasks/T<番号>.md` に実在すること。

## 5. 手元検証と CI の線引き・最小チェック手順

| 区分 | 担当範囲 |
|---|---|
| **手元検証** | pytest・smoke・Biome・型検査（`tsc` / `pyright`）・契約検査・Vitest・ビルド・`dist-check`・小モデルの Chromium E2E |
| **CI 専用** | **WebGPU 実行**・GB 級モデル（7B 以上）・Firefox / WebKit・速度判定 |

### 変更完了前の最小検証コマンド

```sh
# 1. 台帳・CHANGELOG・ドキュメント契約
python3 tests/ledger.py --check
node tests/contracts/task-ledger-check.ts
python3 scripts/gen_changelog.py --check
node tests/checks/docs-check.ts

# 2. リポジトリ全体の基本検証（AGENTS.md 準拠）
.venv/bin/python -m pytest tests -q
python3 scripts/python_facts.py
npm run check && npm run build && node tests/checks/dist-check.ts

# 3. ワンコマンド事前検証（型・無音エラー・ワークフロー・台帳・WGSL・ビルド・配布物）
npm run preflight
```
