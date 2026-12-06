# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/notes/archive/sessions.md](docs/notes/archive/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T845 [中][エンジン][アーキテクチャ] Amazon Ergo アーキテクチャ先行対応（Sigmoid MoE・層別 Dense 混在・Per-Dim 残差ゲート・MXFP4・コンバータ） — 未着手
  - [ ] T845.1 [中][エンジン] Ergo 向け MoE 拡張（Sigmoid ルーティング・選択バイアス・`routed_scaling_factor`・エキスパート RMSNorm・第 1 層 Dense 混在） — 完了
    - [ ] T845.1.1 [中][エンジン] `Moe` 契約・レイアウト拡張（`router`・`router_bias`・`routed_scaling_factor`・`expert_norm`・`dense_layers`） — 完了
    - [ ] T845.1.2 [中][エンジン] Sigmoid MoE・エキスパート RMSNorm・第 1 層 Dense の NumPy 参照実装と単体テスト — 完了
    - [ ] T845.1.3 [中][エンジン][CPU] `forward/ffn.ts` の Sigmoid MoE・エキスパート RMSNorm・層別 Dense 実装と NumPy 突合テスト — 完了
    - [ ] T845.1.4 [中][エンジン][GPU] `shaders/wgsl/moe.wgsl`・`gpu/moe.ts` の Sigmoid ルーティング・スケーリング・エキスパート RMSNorm 対応と検証 — 完了
  - [ ] T845.2 [中][エンジン] Per-Dim 学習済み残差ゲートと入出力二重 RMSNorm の実装 — 完了
    - [ ] T845.2.1 [中][エンジン] Per-Dim 残差ゲート・二重 RMSNorm の契約定義と NumPy 参照実装・単体テスト — 完了
    - [ ] T845.2.2 [中][エンジン][CPU] `forward/` CPU の二重 RMSNorm＋Per-Dim 残差ゲート実装と NumPy 突合テスト — 完了
    - [ ] T845.2.3 [中][エンジン][GPU] `shaders/wgsl/` WebGPU の二重 RMSNorm＋Per-Dim 残差ゲートシェーダ実装と検証 — 完了
  - [ ] T845.3 [中][変換][量子化] MXFP4（E2M1＋E8M0 ブロック）デコード基盤の実装 — 完了
    - [ ] T845.3.1 [中][変換] MXFP4（FP4 E2M1＋E8M0 共有指数）ブロック逆量子化モジュールと単体テスト — 完了
    - [ ] T845.3.2 [中][変換] `convert/readers.py`・safetensors リーダーへの MXFP4 ソース統合 — 完了
    - [ ] T845.3.3 [中][変換] MXFP4 → 既存量子化（int8 / float16）ストリーム変換と精度誤差テスト — 完了
  - [ ] T845.4 [中][変換][検証] `ergo` ファミリー登録（4 層ごと Global NoPE + 512 Local RoPE）と小規模擬似モデル統合検証 — 未着手
    - [ ] T845.4.1 [中][変換] `convert/families/ergo.py` 実装（4 層ごと Global NoPE + 512 Local RoPE・GQA＋QK-Norm・`relu2` MoE） — 未着手
    - [ ] T845.4.2 [中][変換] `families/__init__.py`・`schema/families.json`・`README.md`・`test_families.py` 登録と生成物同期 — 未着手
    - [ ] T845.4.3 [中][検証] 小規模擬似 Ergo モデルの変換〜NumPy／CPU 推論エンドツーエンド突合テスト — 未着手
- [ ] T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消）」→「高（基盤刷新・独立領域を並列実行）」→「中（UI 刷新）」→「終盤（モノレポ統合・脱 Pyodide）」の順で進める。

### T845 [中][エンジン][アーキテクチャ] Amazon Ergo アーキテクチャ先行対応（Sigmoid MoE・層別 Dense 混在・Per-Dim 残差ゲート・MXFP4・コンバータ） — 状態: **未着手**
- 背景: Amazon FMR のオープンウェイトモデル `Amazon-FMR/Ergo`（1.1T / アクティブ 55B）本体はブラウザ実行不可だが、同アーキテクチャの小型派生モデル公開時に即対応できるよう、固有要素を先行実装して小規模擬似モデルで検証する。

#### T845.1 [中][エンジン] Ergo 向け MoE 拡張（Sigmoid ルーティング・選択バイアス・`routed_scaling_factor`・エキスパート RMSNorm・第 1 層 Dense 混在） — 状態: **完了（2026-12-06）**

##### T845.1.1 [中][エンジン] `Moe` 契約・レイアウト拡張（`router`・`router_bias`・`routed_scaling_factor`・`expert_norm`・`dense_layers`） — 状態: **完了（2026-12-06）**
- 中身: `contracts/form.ts`・`contracts/plan.ts`・`layout.py`・`layouts.py`・`plan.py` に Sigmoid ルーティング・選択専用バイアス・`routed_scaling_factor`・エキスパート後置 RMSNorm・`dense_layers` を追加し、`python_facts.py` を同期する。
- 検証: `npm run types`・`npm run contracts`。

##### T845.1.2 [中][エンジン] Sigmoid MoE・エキスパート RMSNorm・第 1 層 Dense の NumPy 参照実装と単体テスト — 状態: **完了（2026-12-06）**
- 依存: T845.1.1 完了後。
- 中身: Sigmoid ルーティング（選択時のみバイアス加算）・`routed_scaling_factor`・エキスパート出力後の個別 RMSNorm・層別 Dense MLP 切替の NumPy 参照実装と単体テストを追加する。
- 検証: `pytest -q tests/unit/`・`ruff`・`pyright`。

##### T845.1.3 [中][エンジン][CPU] `forward/ffn.ts` の Sigmoid MoE・エキスパート RMSNorm・層別 Dense 実装と NumPy 突合テスト — 状態: **完了（2026-12-06）**
- 依存: T845.1.2 完了後。
- 中身: CPU MoE パスへ Sigmoid ルーティング・選択バイアス・`routed_scaling_factor`・エキスパート後置 RMSNorm・層別 Dense MLP 切替を組み込み、NumPy と突合検証する。
- 検証: `tests/runtime/moe-forward-check.ts`・`npm run types`・`npm run contracts`。

##### T845.1.4 [中][エンジン][GPU] `shaders/wgsl/moe.wgsl`・`gpu/moe.ts` の Sigmoid ルーティング・スケーリング・エキスパート RMSNorm 対応と検証 — 状態: **完了（2026-12-06）**
- 依存: T845.1.3 完了後。
- 中身: WGSL ルーターシェーダと GPU ディスパッチを Sigmoid ルーティング＋選択バイアス＋`routed_scaling_factor`＋エキスパート後置 RMSNorm に対応させ検証する。
- 検証: `node scripts/validate_wgsl.ts`・`tests/gpu/moe-shader-check.ts`・`npm run contracts`。

#### T845.2 [中][エンジン] Per-Dim 学習済み残差ゲートと入出力二重 RMSNorm の実装 — 状態: **完了（2026-12-06）**

##### T845.2.1 [中][エンジン] Per-Dim 残差ゲート・二重 RMSNorm の契約定義と NumPy 参照実装・単体テスト — 状態: **完了（2026-12-06）**
- 中身: Attention / MLP の入出力両方に RMSNorm を掛け、次元ごとの学習済みゲートで FP32 残差ストリームへ加算する仕様を契約と NumPy 参照実装・単体テストに整備する。
- 検証: `pytest -q tests/unit/`・`npm run types`・`npm run contracts`。

##### T845.2.2 [中][エンジン][CPU] `forward/` CPU の二重 RMSNorm＋Per-Dim 残差ゲート実装と NumPy 突合テスト — 状態: **完了（2026-12-06）**
- 依存: T845.2.1 完了後。
- 中身: CPU エンジンへ入出力二重 RMSNorm と Per-Dim 残差ゲート加算を実装し、小規模擬似モデルで NumPy と突合検証する。
- 検証: NumPy 突合テスト・`npm run types`・`npm run contracts`。

##### T845.2.3 [中][エンジン][GPU] `shaders/wgsl/` WebGPU の二重 RMSNorm＋Per-Dim 残差ゲートシェーダ実装と検証 — 状態: **完了（2026-12-06）**
- 依存: T845.2.2 完了後。
- 中身: Per-Dim 残差ゲート加算の WGSL シェーダ・パラメータパッカー・検証テストを追加する。
- 検証: `node scripts/validate_wgsl.ts`・`tests/gpu/` 検証・`npm run contracts`。

#### T845.3 [中][変換][量子化] MXFP4（E2M1＋E8M0 ブロック）デコード基盤の実装 — 状態: **完了（2026-12-06）**

##### T845.3.1 [中][変換] MXFP4（FP4 E2M1＋E8M0 共有指数）ブロック逆量子化モジュールと単体テスト — 状態: **完了（2026-12-06）**
- 中身: MXFP4（32 要素ブロック、FP4 E2M1 LUT＋E8M0 共有指数スケール）のエンコード／デコード参照実装と境界値単体テストを追加する。
- 検証: `pytest -q tests/unit/`・`ruff`・`pyright`。

##### T845.3.2 [中][変換] `convert/readers.py`・safetensors リーダーへの MXFP4 ソース統合 — 状態: **完了（2026-12-06）**
- 依存: T845.3.1 完了後。
- 中身: safetensors の MXFP4 テンソル（`blocks` / `scales` ペア）を変換ストリームへ透過供給できるようリーダーを拡張する。
- 検証: `pytest -q tests/unit/`・`npm run contracts`。

##### T845.3.3 [中][変換] MXFP4 → 既存量子化（int8 / float16）ストリーム変換と精度誤差テスト — 状態: **完了（2026-12-06）**
- 依存: T845.3.2 完了後。
- 中身: MXFP4 ソースからチェックポイント生成までのストリーム変換と逆量子化誤差の境界検証テストを追加する。
- 検証: `pytest -q tests/unit/`・`npm run contracts`。

#### T845.4 [中][変換][検証] `ergo` ファミリー登録（4 層ごと Global NoPE + 512 Local RoPE）と小規模擬似モデル統合検証 — 状態: **未着手**
- 依存: T845.1・T845.2・T845.3 完了後。

##### T845.4.1 [中][変換] `convert/families/ergo.py` 実装（4 層ごと Global NoPE + 512 Local RoPE・GQA＋QK-Norm・`relu2` MoE） — 状態: **未着手**
- 中身: `ergo` の config 正規化・4 層ごと Global NoPE / 他層 512 Local RoPE 設定・ソースマッピングを `src/python/convert/families/ergo.py` に実装する。
- 検証: `pytest -q tests/unit/`・`ruff`・`pyright`。

##### T845.4.2 [中][変換] `families/__init__.py`・`schema/families.json`・`README.md`・`test_families.py` 登録と生成物同期 — 状態: **未着手**
- 依存: T845.4.1 完了後。
- 中身: `ergo` ファミリーをレジストリ・スキーマ・ドキュメント・`test_families.py` へ登録し、`gen_schema.py` と `python_facts.py` を同期する。
- 検証: `python3 scripts/gen_schema.py --check`・`pytest -q tests/unit/test_families.py`・`npm run contracts`。

##### T845.4.3 [中][検証] 小規模擬似 Ergo モデルの変換〜NumPy／CPU 推論エンドツーエンド突合テスト — 状態: **未着手**
- 依存: T845.4.2 完了後。
- 中身: 全固有要素（Local/Global NoPE・第 1 層 Dense・Sigmoid MoE・Per-Dim 残差ゲート・MXFP4）を含む小規模擬似 Ergo チェックポイントで変換〜推論の NumPy / CPU 一致を検証する。
- 検証: `pytest -q tests/unit/`・`npm run types`・`npm run lint`・`npm run contracts`・`npm run build && node tests/checks/dist-check.ts`。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの、および構成刷新時の検討候補。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
