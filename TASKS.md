# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) と [CHANGELOG.md](CHANGELOG.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- [ ] T978 [最優先][UI][モバイル] iPhone SE（375×667pt）等の狭小モバイル画面向けチャット UI 抜本刷新 — 進行中
  - [ ] T978.1 [最優先][UI] モバイルヘッダーの 1〜2 段圧縮と重複コントロール整理 — 完了
    - [ ] T978.1.1 [最優先][UI] 狭小幅（`<= 640px`）で `.github-corner` リボンと `.badge`（`experiment`）を非表示化し `header` 右端の 60px 余白を解消（GitHub 導線は intro・設定内に維持） — 完了
    - [ ] T978.1.2 [最優先][UI] 重複しているローカル読込（`<label class="open">`）と `<button id="local-folder-btn">Folder</button>` を整理し、言語切替（`#locale-toggle`）とともに単独行折り返しを起こさないコンパクト配置またはメニュー内へ統合 — 完了
    - [ ] T978.1.3 [最優先][UI] モデル選択 `<select id="model">`・履歴ボタン（`#history-toggle`）・補助メニューを 1〜2 段（合計高さ `<= 84px`）に収めるレスポンシブ CSS を `src/styles/chat.css` に実装 — 完了
  - [ ] T978.2 [最優先][UI] フッター常時占有の解消（統合 `+` 添付ドロワー・ステータス 1 行化・文脈表示） — 完了
    - [ ] T978.2.1 [最優先][UI] `#status` を狭小幅で 1 行省略表示（`text-overflow: ellipsis`・ヘッダーと重複するモデル名接頭辞を省略・タップで `#load-stats` 詳細展開）にし、トークン数表示をインライン圧縮 — 完了
    - [ ] T978.2.2 [最優先][UI] 常時露出している `#rag-bar`（`Attach docs`・`Hybrid (BM25+Vector)`）・`#audio-attach-bar`（`Attach audio` / `Record`）・`#vision`（画像/動画添付）を入力欄左の統合 `+` ボタン（モバイルはボトムシート/ポップオーバー）へ格納し、添付がある時だけ最小チップ行を表示 — 完了
    - [ ] T978.2.3 [最優先][UI] `#branch-bar`（`Edit & branch` / `Regenerate` / `< 1 / 1 >`）の常時固定を廃止し、応答がある時のみ文脈表示（分岐が `1 / 1` の時は前後ボタンを非表示、狭小幅ではコンパクト化） — 完了
    - [ ] T978.2.4 [最優先][UI] `#context-meter` を狭小幅では極細プログレスバー（2〜3px）またはステータス詳細内へ統合し、常時 1 行消費を解消 — 完了
  - [ ] T978.3 [高][UI] コンポーザー整列修正・音声 UI 重複解消・iOS Safari ビューポート対応 — 完了
    - [ ] T978.3.1 [高][UI] `#composer` 内の `#settings-open`・`+` 添付ボタン・`#prompt`・`#voice-mic`・`#run` を 1 本のベースラインに整列し、マイクボタンによる左余白ズレと音声添付/録音 UI との重複を解消 — 完了
    - [ ] T978.3.2 [高][UI] `100dvh`・`visualViewport`・`env(safe-area-inset-top)` / `env(safe-area-inset-bottom)` に対応し、iOS Safari のアドレスバー伸縮やキーボード展開時に iOS ステータスバーと UI が重ならないよう制御 — 完了
    - [ ] T978.3.3 [最優先][UI] キーボード展開時（`visualViewport.height < 420px` または `#prompt` フォーカス時）の超コンパクトモードを実装し、フッターの `#status`・補助バーを自動退避してコンポーザーのみ（`<= 72px`）とし直近の会話ログを視界内に維持 — 完了
    - [ ] T978.3.4 [高][UI] 全ボタンの最小タップ領域（36〜44px）・`aria-label`・ボトムシート開閉時のフォーカス管理のアクセシビリティ整合を確認 — 完了
  - [ ] T978.4 [高][テスト][実機] iPhone SE（375×667）レイアウト回帰ゲート追加と実機検証 — 進行中
    - [ ] T978.4.1 [高][テスト] `tests/contracts/styles-responsive-check.ts` と `tests/browser/mobile-overflow.ts` に iPhone SE 通常時（`375×667`: 横溢れ 0・`#chat >= 60%`・`header <= 88px`・アイドル時 `footer <= 110px`）およびキーボード展開相当（`375×300`: ステータスバー重なり 0・`#chat >= 140px`・`footer <= 80px`）の自動回帰アサーションを追加 — 完了
    - [ ] T978.4.2 [高][テスト] 既存 UI 契約テスト群（`page-modules-check`・`page-parts-check`・`ui-a11y-check`・`rag-panel-check`・`branches-check`・`audio-input-check`・`voice-check`）の互換性維持と全通過を確認 — 完了
    - [ ] T978.4.3 [高][実機] iPhone SE 実機 Safari で会話表示・入力・添付メニュー・設定シート・ソフトウェアキーボード展開時の操作性を再確認 — 未着手
- [ ] T979 [最優先][UI][Android] Android Chrome（Xiaomi 13T Pro）での `T978` モバイル UI・`MutationObserver` 修正後の実機動作・メモリ・フレームレート検証 — 未着手
  - [ ] T979.1 [最優先][UI] `T978` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 未着手
    - [ ] T979.1.1 [最優先][モバイル] `T978` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 未着手
    - [ ] T979.1.2 [最優先][a11y] `T978` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 未着手
  - [ ] T979.2 [最優先][UI] `T978` の DOM / CSS / イベント制御実装改修 — 未着手
    - [ ] T979.2.1 [最優先][実装] `T978` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 未着手
    - [ ] T979.2.2 [最優先][i18n] `T978` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 未着手
  - [ ] T979.3 [高][検証] `T978` の契約テスト・Playwright モバイル回帰確認 — 未着手
    - [ ] T979.3.1 [高][テスト] `T978` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 未着手
    - [ ] T979.3.2 [高][ブラウザ] `T978` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 未着手
- [ ] T942 [高][実機][検証] ターゲット全実機マトリクス検証（Android Xiaomi 13T Pro・Windows NVIDIA・Firefox/Edge・macOS Safari・ARM Chromebook） — 未着手
  - [ ] T942.1 [高][実機] Android（Xiaomi 13T Pro / Chrome）最優先ターゲットの最新実測と `deviceMemory=8` 境界検証 — 未着手
    - [ ] T942.1.1 [高][実機] `?run=standard`・`?run=quick` を Xiaomi 13T Pro Chrome で実行し USB `chrome://inspect` ログと計測 JSON を採取 — 未着手
    - [ ] T942.1.2 [高][実機] 2B 以下 2 重配置 vs 3B 以上 GPU 単独配置（6.5 GiB 閾値）の実機メモリ挙動を確認 — 未着手
    - [ ] T942.1.3 [高][記録] 実測結果を `docs/notes/benchmarks/` へアーカイブし `docs/notes/owner-devices.md` を更新 — 未着手
  - [ ] T942.2 [中][実機] デスクトップ環境（Windows NVIDIA Chrome・Firefox・Edge）の大型モデル＆クロスブラウザ検証 — 未着手
    - [ ] T942.2.1 [中][実機] Windows NVIDIA Chrome で 7B〜27B 動作・Direct3D f32→f16 0 方向丸め検算・`timestamp-query` 65.5 µs 計測を確認 — 未着手
    - [ ] T942.2.2 [中][実機] Windows Firefox / Edge で 64-bit WASM・`Atomics.wait` 同期・OPFS 独立保存の回帰を検証 — 未着手
    - [ ] T942.2.3 [中][記録] デスクトップ 3 ブラウザの計測 JSON と互換差を `docs/notes/benchmarks/` へ保存 — 未着手
  - [ ] T942.3 [中][実機] macOS Safari（64-bit WASM）・ARM Chromebook（`deviceMemory=4`）の実機検証 — 未着手
    - [ ] T942.3.1 [中][実機] macOS Safari で 4 GiB 超モデル（Qwen3.5 4B / Saluki 27B）の 64-bit WASM・WebGPU 挙動を確認 — 未着手
    - [ ] T942.3.2 [中][実機] ARM Chromebook（`deviceMemory=4`）で int6 自動選択・GPU 単独配置を検証 — 未着手
    - [ ] T942.3.3 [中][記録] macOS Safari・ARM Chromebook 実測 JSON を `docs/notes/benchmarks/` へアーカイブ — 未着手
- [ ] T2994 [高][終盤][実機] Android Xiaomi 13T Pro・iPhone SE Safari・Windows NVIDIA・Firefox・Edge・macOS Safari・ARM Chromebook 全実機最終通過確認 — 未着手
  - [ ] T2994.1 [高][準備] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の検証手順・テストケース・計測条件確定 — 未着手
    - [ ] T2994.1.1 [高][設計] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の再現手順・合格基準（速度・メモリ・エラー0・表示崩れ0）定義 — 未着手
    - [ ] T2994.1.2 [高][環境] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の対象端末/ブラウザ版・デバッグ接続（`chrome://inspect` / Web Inspector）準備 — 未着手
  - [ ] T2994.2 [高][検証] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の実測実行・ログ/JSON 採取・不具合切り分け — 未着手
    - [ ] T2994.2.1 [高][実機] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の通し実行およびコンソール/メモリ/フレームレート/計測 JSON 採取 — 未着手
    - [ ] T2994.2.2 [高][修正] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 で検出された端末固有不具合の原因特定と最小修正適用 — 未着手
  - [ ] T2994.3 [中][記録] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の結果アーカイブと自動回帰ゲート反映 — 未着手
    - [ ] T2994.3.1 [中][記録] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の実測結果を `docs/notes/benchmarks/` および `docs/notes/owner-devices.md` へ反映 — 未着手
    - [ ] T2994.3.2 [中][テスト] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 で得た境界条件を契約テスト・ブラウザ E2E へ還元 — 未着手
- [ ] T104 [低][性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
  - [ ] T104.1 [低][調査] 「### T104 [低][性能][CPU] WebAssembly の FP16…」 のブラウザ実装状況（Chrome / Firefox / Safari 既定有効化）定期追跡 — 保留
    - [ ] T104.1.1 [低][調査] WebAssembly Relaxed/FP16 (`f16x8`) 提案の標準化ステータスと主要 3 エンジン実装状況確認 — 保留
    - [ ] T104.1.2 [低][設計] 再開条件を満たした際の活性値帯域・float16 原本での理論ゲイン再見積もり — 保留
  - [ ] T104.2 [低][WASM] 「### T104 [低][性能][CPU] WebAssembly の FP16…」 のプロトタイプカーネル設計と数値誤差境界定義 — 保留
    - [ ] T104.2.1 [低][WASM] `kernels/` 向け `f16x8` ドット積・フォールバック分岐インターフェース設計 — 保留
    - [ ] T104.2.2 [低][精度] f16 活性丸めによるパープレキシティ・最大誤差許容基準の策定 — 保留
  - [ ] T104.3 [低][検証] 「### T104 [低][性能][CPU] WebAssembly の FP16…」 の実機ベンチマーク評価と採用可否判定 — 保留
    - [ ] T104.3.1 [低][ベンチマーク] ARM64 / x86_64 実機での f32 vs f16 活性スループット比較計測 — 保留
    - [ ] T104.3.2 [低][記録] 計測結果の `docs/notes/learned/cpu-kernels.md` 記録と本採用/継続保留判定 — 保留
- [ ] T3056 [高][モデル][GGUF] LFM3 GGUF コンバータ対応とカタログ登録済み LFM3 群の `UNCONVERTIBLE` 解消 — 未着手
  - [ ] T3056.1 [高][調査] `general.architecture = "lfm3"` の GGUF メタデータ・テンソル命名仕様確定 — 未着手
    - [ ] T3056.1.1 [高][調査] 実 GGUF ヘッダから LFM3 の `lfm3.*` キー・ハイブリッド畳み込み/アテンション層テンソル名一覧を採取する — 未着手
    - [ ] T3056.1.2 [高][設計] `families/lfm3.py` の safetensors レイアウトと GGUF テンソルの 1 対 1 マッピング表を定義する — 未着手
  - [ ] T3056.2 [高][実装] `families/lfm3.py` への GGUF マッピング・トークナイザ統合実装 — 未着手
    - [ ] T3056.2.1 [高][実装] `lfm3` ファミリー定義に `gguf` 変換ルール・メタデータ解釈・重み形状検証を実装する — 未着手
    - [ ] T3056.2.2 [高][実装] LFM3 GGUF プリトークナイザおよびチャットテンプレートの整合変換を実装する — 未着手
  - [ ] T3056.3 [高][テスト] LFM3 GGUF 変換・推論回帰テスト追加と `UNCONVERTIBLE` 解除 — 未着手
    - [ ] T3056.3.1 [高][テスト] 合成 LFM3 GGUF による変換〜1 ステップ forward 契約テストを追加する — 未着手
    - [ ] T3056.3.2 [高][検証] `format_check` の `UNCONVERTIBLE` から LFM3 8 件を除外し Wave 1–10 含む全 LFM3 GGUF の変換通過を確認する — 未着手
- [ ] T3057 [高][モデル][GGUF] Phi-3 / Phi-4 GGUF マッピング実装と `config.json` アーキテクチャ整合 — 未着手
  - [ ] T3057.1 [高][調査] Phi-3 / Phi-3.5 / Phi-4 / Phi-4-mini GGUF のテンソル命名・融合 QKV/GateUp 形式整理 — 未着手
    - [ ] T3057.1.1 [高][調査] `unsloth/phi-4-GGUF`・`bartowski/phi-4-GGUF`・Phi-4-mini GGUF の `general.architecture` とテンソル名差分を調査する — 未着手
    - [ ] T3057.1.2 [高][設計] `llama` 互換出力 GGUF と `phi3` 原形式 GGUF の双方を受け入れる `gguf_agrees` 正規化ルールを設計する — 未着手
  - [ ] T3057.2 [高][実装] `families/phi3.py` の GGUF 対応と融合テンソル分割/結合処理実装 — 未着手
    - [ ] T3057.2.1 [高][実装] `families/phi3.py` に `gguf` マッピングと `attn_qkv` / `ffn_up` 融合テンソル対応を実装する — 未着手
    - [ ] T3057.2.2 [高][実装] `gguf_validate.py` の `gguf_agrees` で `llama`↔`phi3` 互換エイリアスと RoPE/LongRoPE パラメータ照合を実装する — 未着手
  - [ ] T3057.3 [高][テスト] Phi-3 / Phi-4 GGUF 変換テスト追加と `hf-phi-4` の `UNCONVERTIBLE` 解除 — 未着手
    - [ ] T3057.3.1 [高][テスト] `phi3` / `phi4` 合成 GGUF の変換・数値一致契約テストを追加する — 未着手
    - [ ] T3057.3.2 [高][検証] `hf-phi-4` を `UNCONVERTIBLE` から外しカタログ内 Phi-4 系全件の `format_check` 通過を確認する — 未着手
- [ ] T3058 [高][モデル][マルチモーダル] マルチモーダル GGUF テキストバックボーン抽出と `config.json` アンラップ整合 — 未着手
  - [ ] T3058.1 [高][調査] 複合マルチモーダル `config.json` の `text_config` / `llm_config` 階層パターン網羅調査 — 未着手
    - [ ] T3058.1.1 [高][調査] カタログ内全 VL / Audio / Omni / OCR / Vision モデルの `config.json` と GGUF `general.architecture` の対応表を作成する — 未着手
    - [ ] T3058.1.2 [高][設計] `text_config` / `llm_config` / `language_config` を統一的にアンラップする共通リゾルバと互換テーブルを設計する — 未着手
  - [ ] T3058.2 [高][実装] `gguf_validate.py` およびコンバータへのマルチモーダルテキストバックボーン整合実装 — 未着手
    - [ ] T3058.2.1 [高][実装] `lfm2_vl` / `lfm2_audio` / `lfm3_vl` / `lfm3_audio` / `lfm3_omni` / `granite_vision` / `phi4_multimodal` / `qwen2_5_vl` / `qwen3_vl` のテキストバックボーン解決を実装する — 未着手
    - [ ] T3058.2.2 [高][実装] マルチモーダル派生 GGUF における未参照 `vision.*` / `audio.*` 補助キー・層数差分の安全なスキップ処理を実装する — 未着手
  - [ ] T3058.3 [高][テスト] マルチモーダル GGUF テキスト変換契約テスト追加と `UNCONVERTIBLE` 10 件解除 — 未着手
    - [ ] T3058.3.1 [高][テスト] 各マルチモーダル複合 `config.json` + GGUF 組み合わせのユニットテストを追加する — 未着手
    - [ ] T3058.3.2 [高][検証] `hf-lfm2.5-vl-*` / `hf-lfm2.5-audio-*` 10 件を `UNCONVERTIBLE` から解除し `format_check` 全件通過を確認する — 未着手
- [ ] T3059 [高][モデル][GGUF] 4D 融合線形アテンション GGUF テンソルおよび層数不一致 OCR/派生 GGUF 対応 — 未着手
  - [ ] T3059.1 [高][調査] 4D 融合線形アテンションテンソルと派生モデルの層数不一致原因特定 — 未着手
    - [ ] T3059.1.1 [高][調査] `llama.cpp` 変換器が先頭単一軸 `[1, 1, rows, cols]` を出力する条件と対象モデル一覧を特定する — 未着手
    - [ ] T3059.1.2 [高][調査] `hf-stockmark-ocr-q80` 等の GGUF ブロック数と `config.json` `num_hidden_layers` 差分の実体を解析する — 未着手
  - [ ] T3059.2 [高][実装] `gguf_mapping.py` の単一軸 squeeze 正規化と層数検証柔軟化 — 未着手
    - [ ] T3059.2.1 [高][実装] `_fused_linear_attn_splits` 等で `[1, ..., rows, cols]` 形状を安全に 2D へ正規化する処理を実装する — 未着手
    - [ ] T3059.2.2 [高][実装] ビジョン/OCR 結合層を含む派生 GGUF の実ブロック数検証と安全マッピングを実装する — 未着手
  - [ ] T3059.3 [高][テスト] 4D 融合テンソルおよび OCR 派生 GGUF の回帰テスト追加 — 未着手
    - [ ] T3059.3.1 [高][テスト] 4D `attn_qkv_gate` / `ssm_beta_alpha` 合成 GGUF テストケースを追加する — 未着手
    - [ ] T3059.3.2 [高][検証] `hf-stockmark-ocr-q4` / `q80` および全 OCR カタログモデルの変換・`format_check` 通過を確認する — 未着手
- [ ] T3060 [高][品質][カタログ] Wave 1–10 拡張カタログ全 2,121 モデルの `format_check --all` 全数掃引と変換・テンプレート完全整合 — 未着手
  - [ ] T3060.1 [高][調査] `format_check --all` 全数実行による失敗分類台帳の作成 — 未着手
    - [ ] T3060.1.1 [高][調査] 全 2,121 モデルに対して `format_check --all` をシャード実行し失敗要因を種別ごとに集計する — 未着手
    - [ ] T3060.1.2 [高][設計] カタログメタデータ修正で解決する群とコンバータ改修が必要な群を仕分ける — 未着手
  - [ ] T3060.2 [高][実装] ベースモデル・thinking モード・BOS・SentencePiece 差分の一括修正 — 未着手
    - [ ] T3060.2.1 [高][実装] ベースモデル 36 件の `template: "{prompt}"` および BOS 設定を一括整備する — 未着手
    - [ ] T3060.2.2 [高][実装] `hf-cat-translate-0.8b-q4`・`hf-qwen3.5-0.8b-q4`・`hf-karasu-1.1b-*` 等の個別トークナイザ/テンプレート不整合を修正する — 未着手
  - [ ] T3060.3 [高][CI] `format_check --all` 全数通過と定期全数検証ジョブ整備 — 未着手
    - [ ] T3060.3.1 [高][検証] 全 2,121 モデルで `format_check --all` の失敗 0 件を達成する — 未着手
    - [ ] T3060.3.2 [高][CI] 週次またはフルテスト時に `format_check --all` を回す回帰ゲートを整備する — 未着手
- [ ] T3061 [高][モデル][GGUF] 既存 safetensors 対応ファミリー（`gguf=None` 群）の GGUF マッピング完全補完 — 未着手
  - [ ] T3061.1 [高][設計] `gguf=None` 全ファミリーの GGUF アーキテクチャ名・テンソル対応仕様策定 — 未着手
    - [ ] T3061.1.1 [高][調査] `bitnet`（`bitnet-25` / `bitnet-b1.58`）・`mixtral`・`mistral`・`gemma4_unified`・`qwen4_moe` の `llama.cpp` GGUF 仕様を調査する — 未着手
    - [ ] T3061.1.2 [高][設計] マルチモーダルラッパー `model_type`（`gemma3`・`gemma4`・`qwen3_5`・`qwen3_5_moe`・`qwen4exp`）のテキスト GGUF 委譲ルールを統一設計する — 未着手
  - [ ] T3061.2 [高][実装] `bitnet` / `mixtral` / `mistral` / `gemma4_unified` / `qwen4_moe` の GGUF コンバータ実装 — 未着手
    - [ ] T3061.2.1 [高][実装] `bitnet`（3値重み + SubLN）および `mixtral` / `mistral` の GGUF マッピングを実装する — 未着手
    - [ ] T3061.2.2 [高][実装] `gemma4_unified` / `qwen4_moe` およびラッパーファミリー群の GGUF 委譲を実装し `gguf=None` を解消する — 未着手
  - [ ] T3061.3 [高][テスト] 全 38 ファミリー GGUF 変換・テンソル網羅契約テスト — 未着手
    - [ ] T3061.3.1 [高][テスト] 追加した各ファミリーの合成 GGUF 変換および safetensors↔GGUF 数値一致テストを追加する — 未着手
    - [ ] T3061.3.2 [高][テスト] `FAMILIES` 内の全モデルファミリーが意図せず `gguf=None` にならないことを検証する契約テストを追加する — 未着手
- [ ] T3062 [中][モデル][アーキテクチャ] GLM-4 / GLM-4.5 / GLM-4 MoE（`chatglm` / `glm4` / `glm4_moe`）ファミリー新規対応 — 未着手
  - [ ] T3062.1 [中][設計] GLM-4 / GLM-4 MoE の構造差分と部分 RoPE・Post-Norm・MoE 仕様設計 — 未着手
    - [ ] T3062.1.1 [中][調査] `glm4`（部分回転 RoPE 50%・バイアス付き QKV・Post-Attention/Post-MLP RMSNorm）と `glm4_moe`（Shared Expert + Sigmoid Router）の計算グラフを整理する — 未着手
    - [ ] T3062.1.2 [中][設計] `src/python/convert/families/glm4.py` の safetensors / GGUF マッピングと `engine` レイアウト拡張を設計する — 未着手
  - [ ] T3062.2 [中][実装] GLM-4 / GLM-4 MoE コンバータ・エンジン・チャットテンプレート実装 — 未着手
    - [ ] T3062.2.1 [中][実装] `glm4` / `glm4_moe` の safetensors・GGUF コンバータと部分回転 RoPE / Post-Norm ランタイムを実装する — 未着手
    - [ ] T3062.2.2 [中][実装] GLM-4 特殊トークン（`[gMASK]<sop>`・`<|user|>`・`<|assistant|>`・thinking ブロック）のトークナイザ・テンプレート対応を実装する — 未着手
  - [ ] T3062.3 [中][テスト] GLM-4 / GLM-4 MoE 数値一致検証とカタログ登録 — 未着手
    - [ ] T3062.3.1 [中][テスト] 合成モデルによる safetensors / GGUF 変換および Hugging Face 参照出力とのロジット一致テストを追加する — 未着手
    - [ ] T3062.3.2 [中][カタログ] GLM-4-9B / GLM-4.5 系軽量モデルのカタログエントリ追加と `format_check` 検証を行う — 未着手
- [ ] T3063 [中][モデル][アーキテクチャ] Cohere / Command-R / Command-A（`cohere` / `cohere2`）ファミリー新規対応 — 未着手
  - [ ] T3063.1 [中][設計] `cohere` / `cohere2` の並列ブロック・QK LayerNorm・ハイブリッド位置符号化設計 — 未着手
    - [ ] T3063.1.1 [中][調査] `cohere`（並列 Attention+FFN・logit scale・QK LayerNorm）と `cohere2`（Sliding Window + Global NoPE 層）の仕様を調査する — 未着手
    - [ ] T3063.1.2 [中][設計] `families/cohere.py` と `engine` 並列残差ブロック・logit scale 対応を設計する — 未着手
  - [ ] T3063.2 [中][実装] `cohere` / `cohere2` コンバータ・ランタイム・テンプレート実装 — 未着手
    - [ ] T3063.2.1 [中][実装] `cohere` / `cohere2` の safetensors・GGUF コンバータと並列残差・QK LayerNorm 実行パスを実装する — 未着手
    - [ ] T3063.2.2 [中][実装] Command-R / Command-A のチャットテンプレート（`<|START_OF_TURN_TOKEN|>` 等）と RAG 引用フォーマット対応を実装する — 未着手
  - [ ] T3063.3 [中][テスト] `cohere` / `cohere2` 契約テストと軽量モデルカタログ追加 — 未着手
    - [ ] T3063.3.1 [中][テスト] 合成 `cohere` / `cohere2` モデルの変換・forward 数値検証テストを追加する — 未着手
    - [ ] T3063.3.2 [中][カタログ] Command-R7B 等の代表エントリ追加と `format_check` 検証を行う — 未着手
- [ ] T3064 [中][モデル][アーキテクチャ] OLMo / OLMo 2 / OLMo 3 / OLMoE（`olmo` / `olmo2` / `olmoe`）ファミリー新規対応 — 未着手
  - [ ] T3064.1 [中][設計] `olmo` / `olmo2` / `olmoe` の正規化配置・クリップ・MoE 仕様設計 — 未着手
    - [ ] T3064.1.1 [中][調査] `olmo`（非パラメトリック LayerNorm・QKV クリップ）・`olmo2`（Post-Norm RMSNorm + QK-Norm）・`olmoe`（Top-8 MoE）の差分を整理する — 未着手
    - [ ] T3064.1.2 [中][設計] `families/olmo.py` の safetensors / GGUF マッピングと `engine` レイアウトを設計する — 未着手
  - [ ] T3064.2 [中][実装] `olmo` / `olmo2` / `olmoe` コンバータおよび推論ランタイム実装 — 未着手
    - [ ] T3064.2.1 [中][実装] `olmo` / `olmo2` の safetensors・GGUF コンバータと Post-Norm / QK-Norm 実行を実装する — 未着手
    - [ ] T3064.2.2 [中][実装] `olmoe` の 64 エキスパート Top-8 MoE ルーティング・ストリーミング変換を実装する — 未着手
  - [ ] T3064.3 [中][テスト] OLMo 系検証テストとカタログ追加 — 未着手
    - [ ] T3064.3.1 [中][テスト] `olmo` / `olmo2` / `olmoe` 合成モデルの変換・ロジット一致テストを追加する — 未着手
    - [ ] T3064.3.2 [中][カタログ] OLMo-2-1B / 7B・OLMoE-1B-7B のカタログエントリ追加と `format_check` 通過を確認する — 未着手
- [ ] T3065 [中][モデル][アーキテクチャ] EXAONE 3.5 / EXAONE 4.0（`exaone` / `exaone4`）ファミリー新規対応 — 未着手
  - [ ] T3065.1 [中][設計] `exaone` / `exaone4` のテンソル命名・ハイブリッドアテンション仕様設計 — 未着手
    - [ ] T3065.1.1 [中][調査] `exaone`（GPT-2 系命名 `transformer.h.*` + RMSNorm/SwiGLU）と `exaone4`（Sliding Window + Global NoPE + Post-Norm）の構造を整理する — 未着手
    - [ ] T3065.1.2 [中][設計] `families/exaone.py` の safetensors / GGUF（`exaone` / `exaone4`）マッピングを設計する — 未着手
  - [ ] T3065.2 [中][実装] `exaone` / `exaone4` コンバータ・ランタイム・テンプレート実装 — 未着手
    - [ ] T3065.2.1 [中][実装] `exaone` / `exaone4` の safetensors・GGUF コンバータと層別アテンション切替を実装する — 未着手
    - [ ] T3065.2.2 [中][実装] EXAONE チャットテンプレートおよび reasoning モード対応を実装する — 未着手
  - [ ] T3065.3 [中][テスト] EXAONE 契約テスト追加と代表モデル登録 — 未着手
    - [ ] T3065.3.1 [中][テスト] 合成 `exaone` / `exaone4` モデルの変換・forward テストを追加する — 未着手
    - [ ] T3065.3.2 [中][カタログ] EXAONE-3.5-2.4B / EXAONE-4.0-1.2B のカタログ追加と `format_check` 通過を確認する — 未着手
- [ ] T3066 [中][モデル][アーキテクチャ] InternLM2 / InternLM3（`internlm2` / `internlm3`）ファミリー新規対応 — 未着手
  - [ ] T3066.1 [中][設計] InternLM2/3 のグループ化インターリーブ `wqkv` 分割仕様設計 — 未着手
    - [ ] T3066.1.1 [中][調査] `internlm2` の `[n_kv_heads, (n_rep + 2), head_dim, hidden]` インターリーブ `wqkv` 配置と GGUF 形式を整理する — 未着手
    - [ ] T3066.1.2 [中][設計] `families/internlm2.py` のストリーミング `wqkv` 分割変換と `internlm3` 共通化を設計する — 未着手
  - [ ] T3066.2 [中][実装] InternLM2 / InternLM3 コンバータおよびテンプレート実装 — 未着手
    - [ ] T3066.2.1 [中][実装] `internlm2` / `internlm3` の safetensors・GGUF マッピングとインターリーブ `wqkv` 分割を実装する — 未着手
    - [ ] T3066.2.2 [中][実装] InternLM2/3 チャットテンプレートおよびツール呼び出しフォーマット対応を実装する — 未着手
  - [ ] T3066.3 [中][テスト] InternLM2 / InternLM3 数値一致テストとカタログ追加 — 未着手
    - [ ] T3066.3.1 [中][テスト] インターリーブ `wqkv` の分割精度および forward 数値一致テストを追加する — 未着手
    - [ ] T3066.3.2 [中][カタログ] InternLM2.5-1.8B / 7B・InternLM3-8B のカタログ追加と `format_check` 検証を行う — 未着手
- [ ] T3067 [中][モデル][アーキテクチャ] DeepSeek-V3 / DeepSeek-R1 / DeepSeek-V3.2（`deepseek_v3`・MLA + 256-Expert MoE + Sigmoid Router + MTP）完全対応 — 未着手
  - [ ] T3067.1 [中][設計] `deepseek_v3` ルーティング・MTP・大規模 MoE ストリーミング設計 — 未着手
    - [ ] T3067.1.1 [中][調査] DeepSeek-V3 / R1 / V3.2 の sigmoid + bias グループ選択ルーティング・`routed_scaling_factor`・MLA 圧縮次元仕様を整理する — 未着手
    - [ ] T3067.1.2 [中][設計] `families/deepseek_mla.py` への `deepseek_v3` 登録と MTP 層（スキップまたは投機デコード活用）の方針を設計する — 未着手
  - [ ] T3067.2 [中][実装] `deepseek_v3` コンバータ・Sigmoid Group-TopK MoE ランタイム実装 — 未着手
    - [ ] T3067.2.1 [中][実装] `deepseek_v3` の safetensors（FP8 ブロックスケール含む）・GGUF（`deepseek2` V3 拡張）変換を実装する — 未着手
    - [ ] T3067.2.2 [中][実装] `engine/moe.py` / `engine/mla.py` に sigmoid + bias グループ Top-K ルータと `routed_scaling_factor` を実装する — 未着手
  - [ ] T3067.3 [中][テスト] DeepSeek-V3 / R1 合成モデル数値一致テストと検証 — 未着手
    - [ ] T3067.3.1 [中][テスト] 縮小版 DeepSeek-V3 合成モデル（MLA + Sigmoid Group-TopK MoE + FP8）の変換・推論テストを追加する — 未着手
    - [ ] T3067.3.2 [中][検証] カタログ内 DeepSeek 系（96 件）との整合および GGUF/safetensors 回帰テスト通過を確認する — 未着手
- [ ] T3068 [中][モデル][アーキテクチャ] ハイブリッド SSM / Mamba2 アーキテクチャ（Falcon-H1 / Nemotron-H / Jamba / Bamba / Granite 4.0 Hybrid）対応 — 未着手
  - [ ] T3068.1 [中][設計] Mamba2 SSD ブロックおよびハイブリッド層スケジューラ設計 — 未着手
    - [ ] T3068.1.1 [中][調査] `falcon_h1`・`nemotron_h`・`jamba`・`bamba`・`granite_moe_hybrid` の Mamba2 状態サイズ・`conv1d`・`dt_bias`・`A_log`・`D`・グループ RMSNorm 差分を整理する — 未着手
    - [ ] T3068.1.2 [中][設計] 既存の `kv_cache.py` へ SSM 状態バッファ（`conv_state` / `ssm_state`）を統合したハイブリッドキャッシュ設計を行う — 未着手
  - [ ] T3068.2 [中][実装] Mamba2 SSD ランタイムおよびハイブリッドファミリーコンバータ実装 — 未着手
    - [ ] T3068.2.1 [中][実装] `engine` に純粋 NumPy / WASM Mamba2 単一ステップ・プリフィル SSD カーネルとハイブリッド状態キャッシュを実装する — 未着手
    - [ ] T3068.2.2 [中][実装] `falcon_h1` / `nemotron_h` / `jamba` / `bamba` / `granite_moe_hybrid` の safetensors・GGUF コンバータを実装する — 未着手
  - [ ] T3068.3 [中][テスト] ハイブリッド SSM 数値一致・長文メモリ効率テスト — 未着手
    - [ ] T3068.3.1 [中][テスト] Mamba2 プリフィル対ステップ更新の数値一致（許容誤差内）およびチェックポイント/分岐復元テストを追加する — 未着手
    - [ ] T3068.3.2 [中][検証] Falcon-H1-0.5B / 1.5B・Nemotron-H・Granite-4.0-Hybrid の変換・生成検証とカタログ登録を行う — 未着手
- [ ] T3069 [中][モデル][アーキテクチャ] 新興フロンティア系オープン LLM（MiniMax-01/M1・Kimi/Moonlight・Hunyuan・ERNIE 4.5・Seed-OSS）対応 — 未着手
  - [ ] T3069.1 [中][設計] 新興フロンティア系アーキテクチャの共通化・独自演算分類設計 — 未着手
    - [ ] T3069.1.1 [中][調査] `minimax`（Lightning Attention 線形アテンション + Softmax 混在）・`kimi_vl`/`moonlight`（MLA+MoE）・`hunyuan`（Cross-Layer Attention）・`ernie4_5`・`seed_oss` の構造差分を一覧化する — 未着手
    - [ ] T3069.1.2 [中][設計] 既存 `llama` / `moe` / `deepseek_mla` 拡張で吸収できるファミリーと新規モジュールが必要なファミリーを分離設計する — 未着手
  - [ ] T3069.2 [中][実装] 各新興ファミリーのコンバータと独自演算（Lightning Attention / CLA）実装 — 未着手
    - [ ] T3069.2.1 [中][実装] `moonlight` / `ernie4_5` / `seed_oss` / `hunyuan` の safetensors・GGUF マッピングを実装する — 未着手
    - [ ] T3069.2.2 [中][実装] `minimax` 向け Lightning Attention（層別減衰率付き線形アテンション）状態更新パスを実装する — 未着手
  - [ ] T3069.3 [中][テスト] 新興フロンティア系合成モデル契約テストとカタログ整合 — 未着手
    - [ ] T3069.3.1 [中][テスト] 各ファミリーの合成 safetensors / GGUF 変換および 1 ステップ forward 契約テストを追加する — 未着手
    - [ ] T3069.3.2 [中][検証] カタログ内 `kimi` 5 件を含む代表モデルの変換通過を確認する — 未着手
- [ ] T3070 [低][モデル][アーキテクチャ] クラシック・コード特化・多言語 LLM ファミリー補完（`gemma` v1 / `falcon` / `starcoder2` / `baichuan` / `mpt` / `bloom` / `opt` / `arcee` / `apertus` / `dbrx` / `arctic`） — 未着手
  - [ ] T3070.1 [低][設計] クラシック/ALiBi/コード特化ファミリーの差分整理と共通化設計 — 未着手
    - [ ] T3070.1.1 [低][調査] `gemma` v1・`starcoder2`・`arcee`（ReLU^2 MLP）・`apertus`（xIELU 活性化）・`falcon`（MQA/並列）・`mpt`/`bloom`（ALiBi）・`opt`・`baichuan`・`dbrx`/`arctic` の差分を一覧化する — 未着手
    - [ ] T3070.1.2 [低][設計] ALiBi 位置バイアス・ReLU^2 / xIELU 活性化を既存エンジンへ最小侵襲で組み込む設計を作成する — 未着手
  - [ ] T3070.2 [低][実装] 第 1 弾（`gemma` v1 / `starcoder2` / `arcee` / `apertus` / `falcon`）および第 2 弾（ALiBi・レガシー系）実装 — 未着手
    - [ ] T3070.2.1 [低][実装] `gemma` v1・`starcoder2`・`arcee`・`apertus`・`falcon` の safetensors / GGUF コンバータを実装する — 未着手
    - [ ] T3070.2.2 [低][実装] ALiBi バイアスおよび `mpt`・`bloom`・`opt`・`baichuan`・`dbrx`・`arctic` のコンバータを実装する — 未着手
  - [ ] T3070.3 [低][テスト] 補完ファミリー群の合成変換・回帰テスト追加 — 未着手
    - [ ] T3070.3.1 [低][テスト] 各補完ファミリーの合成 safetensors / GGUF 変換契約テストを追加する — 未着手
    - [ ] T3070.3.2 [低][テスト] ALiBi・ReLU^2・xIELU の数値精度ユニットテストを追加する — 未着手
- [ ] T3071 [中][モデル][量子化] 未対応 GGML 量子化型（`TQ1_0` / `TQ2_0` / `Q8_1` / `Q8_K`・`IQ` 系直接実行）対応 — 未着手
  - [ ] T3071.1 [中][設計] 上流 `llama.cpp` `TQ1_0` / `TQ2_0` / `Q8_1` / `Q8_K` ブロック構造とデクオンタイズ仕様整理 — 未着手
    - [ ] T3071.1.1 [中][調査] `llama.cpp` の `block_tq1_0`（256 要素・54B）・`block_tq2_0`（256 要素・66B）・`block_q8_1`・`block_q8_K` のビット配置とスケール規約を検証する — 未着手
    - [ ] T3071.1.2 [中][設計] `src/python/convert/readers.py` / `superblocks.py` への登録と既存 `Q8_0` / `Q4_0` 再量子化パイプライン接続を設計する — 未着手
  - [ ] T3071.2 [中][実装] `TQ1_0` / `TQ2_0` / `Q8_1` / `Q8_K` リーダー実装 — 未着手
    - [ ] T3071.2.1 [中][実装] `TQ1_0`（base-3 アンパック）および `TQ2_0`（2bit 符号付きアンパック）の高速 NumPy デクオンタイザを実装する — 未着手
    - [ ] T3071.2.2 [中][実装] `Q8_1` / `Q8_K` リーダー実装と未対応 GGML 型検出時の具体的ガイドメッセージ整備を行う — 未着手
  - [ ] T3071.3 [中][テスト] `TQ1_0` / `TQ2_0` / `Q8_1` / `Q8_K` ビット正確性テスト追加 — 未着手
    - [ ] T3071.3.1 [中][テスト] `llama.cpp` 参照値と照合する `TQ1_0` / `TQ2_0` / `Q8_1` / `Q8_K` デクオンタイズ単体テストを追加する — 未着手
    - [ ] T3071.3.2 [中][検証] 実 `BitNet-b1.58-2B-4T`（`TQ1_0` / `TQ2_0` GGUF）の変換・推論動作を確認する — 未着手
- [ ] T3072 [中][モデル][量子化] 未対応 Safetensors 量子化形式（`NVFP4` / `MXFP4` Safetensors / `bitsandbytes NF4・FP4` / `HQQ` / `EXL2`）対応 — 未着手
  - [ ] T3072.1 [中][設計] `NVFP4` / `MXFP4` Safetensors / `bitsandbytes` / `HQQ` の `quantization_config` 検出・展開設計 — 未着手
    - [ ] T3072.1.1 [中][調査] 各量子化形式の `config.json` `quantization_config` スキーマと付属スケール/メタテンソル命名規則を調査する — 未着手
    - [ ] T3072.1.2 [中][設計] `readers.py` の自動量子化ディスパッチフックへ各形式をストリーミング統合する設計を作成する — 未着手
  - [ ] T3072.2 [中][実装] `MXFP4` Safetensors・`NVFP4`・`bitsandbytes NF4/FP4`・`HQQ` デクオンタイザ実装 — 未着手
    - [ ] T3072.2.1 [中][実装] `MXFP4` safetensors（`blocks` + `scales` E8M0）および `NVFP4`（FP4 E2M1 + E4M3 ブロックスケール + テンソルスケール）デクオンタイザを実装する — 未着手
    - [ ] T3072.2.2 [中][実装] `bitsandbytes`（NF4/FP4 + `absmax` / `quant_state` 二重量子化）および `HQQ` デクオンタイザを実装する — 未着手
  - [ ] T3072.3 [中][テスト] 次世代 4bit Safetensors 量子化形式の精度・変換契約テスト — 未着手
    - [ ] T3072.3.1 [中][テスト] `MXFP4` / `NVFP4` / `BNB NF4` / `HQQ` の合成テンソル展開精度テストを追加する — 未着手
    - [ ] T3072.3.2 [中][テスト] `config.json` からの自動判定と未対応量子化形式への明瞭なエラー通知テストを追加する — 未着手
- [ ] T3073 [高][マルチモーダル][Vision] 未対応 Vision `mmproj` プロジェクタ群の全面拡張（SigLIP / CLIP / Pixtral / Gemma 3-4 / LFM-VL / Granite Vision / Phi-4 Vision / Llama 4 Vision） — 未着手
  - [ ] T3073.1 [高][設計] 汎用 Vision Tower / Projector プラグイン基盤と `mmproj` 全量子化型読み込み設計 — 未着手
    - [ ] T3073.1.1 [高][調査] `llama.cpp` `mtmd`（`clip.projector_type` 一覧：`mlp`・`ldp`・`ldpv2`・`resampler`・`qwen2vl_merger`・`gemma3`・`gemma4`・`pixtral`・`lfm2`・`internvl`・`llama4`・`granite`）のアーキテクチャとテンソル命名を整理する — 未着手
    - [ ] T3073.1.2 [高][設計] `mmproj_vision.py` を `Qwen3VLVision` 単一クラスから `VisionTower` 共通基底 + プロジェクタレジストリ構成へ拡張し、`Q4_K`/`Q5_K`/`Q6_K` 等の量子化 `mmproj` 読み込みを設計する — 未着手
  - [ ] T3073.2 [高][実装] 主要 Vision プロジェクタ（Gemma 3/4 SigLIP・LFM2.5/3-VL・Qwen2.5-VL・Pixtral・LLaVA/CLIP・Granite/Phi-4 Vision）実装 — 未着手
    - [ ] T3073.2.1 [高][実装] Gemma 3 / Gemma 4（SigLIP + avgpool/soft-tokens）・LFM2.5-VL / LFM3-VL・Qwen2.5-VL プロジェクタを実装する — 未着手
    - [ ] T3073.2.2 [高][実装] Pixtral・LLaVA/CLIP（MLP）・Granite Vision・Phi-4 Vision・InternVL・Llama 4 Vision プロジェクタおよび量子化 `mmproj` 展開を実装する — 未着手
  - [ ] T3073.3 [高][テスト] マルチプロジェクタ画像入力契約テストとカタログ `mmproj` 紐付け — 未着手
    - [ ] T3073.3.1 [高][テスト] 各 `clip.projector_type` の合成 `mmproj` GGUF 読み込み〜画像埋め込み生成契約テストを追加する — 未着手
    - [ ] T3073.3.2 [高][検証] カタログ内 VL / Vision / OCR モデル群の `mmproj` メタデータ紐付けとエンドツーエンド画像推論動作を確認する — 未着手
- [ ] T3074 [中][マルチモーダル][Audio] 未対応 Audio / Omni エンコーダ＆マルチモーダル音声推論対応（LFM2.5/3-Audio・LFM3-Omni・Qwen2.5-Omni・Ultravox・Phi-4 Audio） — 未着手
  - [ ] T3074.1 [中][設計] 汎用 Audio Tower（Conformer / Whisper-Encoder / Mimi Codec）と Omni 音声出力設計 — 未着手
    - [ ] T3074.1.1 [中][調査] LFM2.5-Audio / LFM3-Audio / LFM3-Omni・Qwen2.5-Omni・Ultravox・Phi-4 Multimodal の音声エンコーダ（Conformer / Whisper / Mimi）とプロジェクタ仕様を調査する — 未着手
    - [ ] T3074.1.2 [中][設計] `engine/audio.py` の共通音声前処理（16kHz/24kHz Mel・波形フレーム）と Audio Projector レジストリ・Omni デコーダ連携を設計する — 未着手
  - [ ] T3074.2 [中][実装] LFM-Audio / LFM3-Omni・Ultravox・Qwen2.5-Omni 音声エンコーダ/プロジェクタ実装 — 未着手
    - [ ] T3074.2.1 [中][実装] Conformer / Whisper ベース音声エンコーダと LFM2.5-Audio / LFM3-Audio / Ultravox / Phi-4 Audio プロジェクタを実装する — 未着手
    - [ ] T3074.2.2 [中][実装] LFM3-Omni / Qwen2.5-Omni 向け音声トークン出力と `engine/tts.py` ボコーダ連携パイプラインを実装する — 未着手
  - [ ] T3074.3 [中][テスト] Audio / Omni 音声入力〜テキスト/音声出力 E2E テスト — 未着手
    - [ ] T3074.3.1 [中][テスト] 合成音声波形（正弦波/無音/短音声）による各 Audio Projector の埋め込み生成契約テストを追加する — 未着手
    - [ ] T3074.3.2 [中][検証] カタログ内 Audio（6 件）・Omni（7 件）モデルの音声入力推論と UI マイク/ファイル添付連携を確認する — 未着手
- [ ] T3075 [中][モデル][Encoder] 双方向 Encoder・専用 Embedding / Reranker アーキテクチャ対応（BERT / Nomic-BERT / ModernBERT / XLM-RoBERTa / Qwen3-Reranker・Embedding） — 未着手
  - [ ] T3075.1 [中][設計] 双方向アテンション・プーリング（CLS/Mean/Last-Token）・Cross-Encoder スコアリング設計 — 未着手
    - [ ] T3075.1.1 [中][調査] `bert`・`nomic-bert`（RoPE + SwiGLU）・`modernbert`（局所/大域交互双方向アテンション）・`xlm-roberta` の safetensors / GGUF 仕様を整理する — 未着手
    - [ ] T3075.1.2 [中][設計] `engine` の因果マスク切替（`is_causal=False`）および `engine/embeddings.py` / `embed_protocol.py` への Reranker スコアリング API を設計する — 未着手
  - [ ] T3075.2 [中][実装] 双方向 Encoder コンバータ・推論パス・Reranker 推論実装 — 未着手
    - [ ] T3075.2.1 [中][実装] `bert` / `nomic-bert` / `modernbert` / `xlm-roberta` の safetensors・GGUF コンバータと双方向 forward を実装する — 未着手
    - [ ] T3075.2.2 [中][実装] `qwen3-reranker`（yes/no ロジットスコア）および Cross-Encoder 分類ヘッドによるリランキング API・RAG 連携を実装する — 未着手
  - [ ] T3075.3 [中][テスト] Embedding / Reranker 精度検証とカタログ拡充 — 未着手
    - [ ] T3075.3.1 [中][テスト] 双方向 Encoder の埋め込みコサイン類似度および Reranker 順位一致テストを追加する — 未着手
    - [ ] T3075.3.2 [中][カタログ] `nomic-embed-text`・`modernbert`・`bge-m3`・`qwen3-embedding` のカタログ追加と `hf-qwen3-reranker-0.6b-q80` の動作検証を行う — 未着手
- [ ] T3076 [低][モデル][Seq2Seq] 汎用 Encoder-Decoder（T5 / Flan-T5 / mT5 / BART / NLLB / 汎用 Marian）アーキテクチャ拡張 — 未着手
  - [ ] T3076.1 [低][設計] 汎用 Seq2Seq 基盤と T5 相対位置バイアス・Cross-Attention KV キャッシュ設計 — 未着手
    - [ ] T3076.1.1 [低][調査] `t5` / `mt5`（相対位置バケット・バイアスなし RMSNorm）・`bart` / `mbart` / `m2m_100`（NLLB）の safetensors / GGUF 仕様を整理する — 未着手
    - [ ] T3076.1.2 [低][設計] `marian.py` の Cross-Attention KV キャッシュを汎用 `seq2seq` 基盤へ共通化する設計を作成する — 未着手
  - [ ] T3076.2 [低][実装] T5 / mT5・BART・NLLB コンバータと Encoder-Decoder 推論実装 — 未着手
    - [ ] T3076.2.1 [低][実装] `t5` / `mt5` の相対位置バケットバイアスおよび safetensors・GGUF コンバータを実装する — 未着手
    - [ ] T3076.2.2 [低][実装] `bart` / `nllb`（`m2m_100`）のコンバータと多言語言語コード強制デコードを実装する — 未着手
  - [ ] T3076.3 [低][テスト] Seq2Seq モデル変換・生成検証テスト — 未着手
    - [ ] T3076.3.1 [低][テスト] 合成 T5 / BART / NLLB モデルのエンコード〜デコード数値一致テストを追加する — 未着手
    - [ ] T3076.3.2 [低][検証] Flan-T5-Small / NLLB-200-distilled-600M の翻訳・要約動作を確認する — 未着手
- [ ] T3077 [中][モデル][トークナイザ] 未対応 GGUF プリトークナイザ（`GGUF_PRETOKENIZERS` 網羅拡張）および独自トークナイザ対応 — 未着手
  - [ ] T3077.1 [中][調査] `llama.cpp` 全 `tokenizer.ggml.pre` 正規表現パターンと正規化ルール調査 — 未着手
    - [ ] T3077.1.1 [中][調査] `llama.cpp` `llama-vocab.cpp` に定義された全プリトークナイザ種別の分割正規表現・NFC 正規化・`ignore_merges` フラグを抽出する — 未着手
    - [ ] T3077.1.2 [中][設計] `src/python/engine/tokenizer.py` および `convert/gguf_tokenizer.py` のプリトークナイザ定義テーブルをデータ駆動で拡張設計する — 未着手
  - [ ] T3077.2 [中][実装] 未対応 GGUF プリトークナイザ群と SentencePiece / Tiktoken 拡張実装 — 未着手
    - [ ] T3077.2.1 [中][実装] DeepSeek / Command-R / Falcon / StarCoder / GLM-4 / EXAONE / OLMo / Baichuan / MPT / Hunyuan / Kimi 等のプリトークナイザを実装する — 未着手
    - [ ] T3077.2.2 [中][実装] SentencePiece 独自正規化（`dummy_prefix`・バイトフォールバック・空白保持）およびカスタム `auto_map` トークナイザの安全フォールバックを実装する — 未着手
  - [ ] T3077.3 [中][テスト] 全プリトークナイザのトークン ID 一致契約テスト — 未着手
    - [ ] T3077.3.1 [中][テスト] 各プリトークナイザ種別について日本語・英語・絵文字・コード・連続空白の分割境界テストを追加する — 未着手
    - [ ] T3077.3.2 [中][テスト] `GGUF_PRETOKENIZERS` とエンジン側プリトークナイザ実装の 1 対 1 整合を保証する契約テストを追加する — 未着手
- [ ] T3078 [中][性能][WebGPU] CPU フォールバック中および新規追加ファミリーの WebGPU 計算グラフ・シェーダ完全対応 — 未着手
  - [ ] T3078.1 [中][設計] 未対応アーキテクチャ演算の WGSL シェーダ・パイプラインレイアウト設計 — 未着手
    - [ ] T3078.1.1 [中][調査] 現行 `gpu_plan.py` / `gpu_shaders.py` / `gpu_layouts.py` で CPU フォールバックとなる演算・ファミリーを一覧化する — 未着手
    - [ ] T3078.1.2 [中][設計] 1D 畳み込み（LFM/Mamba2）・WKV7（RWKV-7）・MLA 圧縮射影・Sigmoid/TopK MoE・双方向アテンション・ViT パッチ埋め込みの WGSL カーネル仕様を設計する — 未着手
  - [ ] T3078.2 [中][実装] 未対応演算の WGSL シェーダ実装と `gpu_plan.py` グラフ接続 — 未着手
    - [ ] T3078.2.1 [中][実装] LFM2/LFM3 畳み込み・MLA・MoE・RWKV-7・BitNet 向け WGSL シェーダとバッファ計画を実装する — 未着手
    - [ ] T3078.2.2 [中][実装] Hybrid Mamba2 SSD・双方向 Encoder・Vision ViT エンコーダ向け WebGPU 実行パスを実装する — 未着手
  - [ ] T3078.3 [中][テスト] CPU/WASM 対 WebGPU 数値一致テストと速度回帰検証 — 未着手
    - [ ] T3078.3.1 [中][テスト] 追加した全 WGSL シェーダの構文検証（`naga`/バリデータ）および CPU 参照値との数値一致テストを追加する — 未着手
    - [ ] T3078.3.2 [中][検証] 主要ターゲット環境での WebGPU 実行スループット計測とフォールバック発生 0 件を確認する — 未着手
<!-- 目次ここまで -->

## これからのタスク

着手順は「最優先（土台と衝突源の解消・Python 優先方針の徹底）」→「高（実機安定化・WebGPU 性能）」→「中（推論基盤・軽量化・CI）」→「低（型安全・UX・整理）」→「終盤（Python 正本化・TS 縮退・最終整理）」の順で進める。

### T978 [最優先][UI][モバイル] iPhone SE（375×667pt）等の狭小モバイル画面向けチャット UI 抜本刷新 — 状態: **進行中**
- 背景: iPhone SE（375×667pt・Safari 下部バー表示時）の実機確認では、通常時でも 3 段ヘッダー（重複フォルダボタン・単独行折り返し言語切替・GitHub リボン）と常時展開された多段フッター（3 行ステータス文・`#branch-bar`・`#rag-bar` 2 行・`#context-meter`・`#audio-attach-bar`・マイク配置がズレた `#composer`）が画面高の約 80% を占有し会話領域（`<main id="chat">`）が 2 行分しか見えない。さらにソフトウェアキーボード展開時（有効高 約 290〜310px）はフッター単体で画面全体を埋め尽くし、会話領域が完全に消滅（0px）した上で `#status` テキストが iOS ステータスバー（電波・時刻・電池）と重なって判読不能になる。通常時・キーボード展開時の双方で会話領域を確保するプログレッシブ・ディスクロージャー設計へ刷新する。

#### T978.1 [最優先][UI] モバイルヘッダーの 1〜2 段圧縮と重複コントロール整理 — 状態: **完了**
##### T978.1.1 [最優先][UI] 狭小幅（`<= 640px`）で `.github-corner` リボンと `.badge`（`experiment`）を非表示化し `header` 右端の 60px 余白を解消（GitHub 導線は intro・設定内に維持） — 状態: **完了**
##### T978.1.2 [最優先][UI] 重複しているローカル読込（`<label class="open">`）と `<button id="local-folder-btn">Folder</button>` を整理し、言語切替（`#locale-toggle`）とともに単独行折り返しを起こさないコンパクト配置またはメニュー内へ統合 — 状態: **完了**
##### T978.1.3 [最優先][UI] モデル選択 `<select id="model">`・履歴ボタン（`#history-toggle`）・補助メニューを 1〜2 段（合計高さ `<= 84px`）に収めるレスポンシブ CSS を `src/styles/chat.css` に実装 — 状態: **完了**

#### T978.2 [最優先][UI] フッター常時占有の解消（統合 `+` 添付ドロワー・ステータス 1 行化・文脈表示） — 状態: **完了**
##### T978.2.1 [最優先][UI] `#status` を狭小幅で 1 行省略表示（`text-overflow: ellipsis`・ヘッダーと重複するモデル名接頭辞を省略・タップで `#load-stats` 詳細展開）にし、トークン数表示をインライン圧縮 — 状態: **完了**
##### T978.2.2 [最優先][UI] 常時露出している `#rag-bar`（`Attach docs`・`Hybrid (BM25+Vector)`）・`#audio-attach-bar`（`Attach audio` / `Record`）・`#vision`（画像/動画添付）を入力欄左の統合 `+` ボタン（モバイルはボトムシート/ポップオーバー）へ格納し、添付がある時だけ最小チップ行を表示 — 状態: **完了**
##### T978.2.3 [最優先][UI] `#branch-bar`（`Edit & branch` / `Regenerate` / `< 1 / 1 >`）の常時固定を廃止し、応答がある時のみ文脈表示（分岐が `1 / 1` の時は前後ボタンを非表示、狭小幅ではコンパクト化） — 状態: **完了**
##### T978.2.4 [最優先][UI] `#context-meter` を狭小幅では極細プログレスバー（2〜3px）またはステータス詳細内へ統合し、常時 1 行消費を解消 — 状態: **完了**

#### T978.3 [高][UI] コンポーザー整列修正・音声 UI 重複解消・iOS Safari ビューポート対応 — 状態: **完了**
##### T978.3.1 [高][UI] `#composer` 内の `#settings-open`・`+` 添付ボタン・`#prompt`・`#voice-mic`・`#run` を 1 本のベースラインに整列し、マイクボタンによる左余白ズレと音声添付/録音 UI との重複を解消 — 状態: **完了**
##### T978.3.2 [高][UI] `100dvh`・`visualViewport`・`env(safe-area-inset-top)` / `env(safe-area-inset-bottom)` に対応し、iOS Safari のアドレスバー伸縮やキーボード展開時に iOS ステータスバーと UI が重ならないよう制御 — 状態: **完了**
##### T978.3.3 [最優先][UI] キーボード展開時（`visualViewport.height < 420px` または `#prompt` フォーカス時）の超コンパクトモードを実装し、フッターの `#status`・補助バーを自動退避してコンポーザーのみ（`<= 72px`）とし直近の会話ログを視界内に維持 — 状態: **完了**
##### T978.3.4 [高][UI] 全ボタンの最小タップ領域（36〜44px）・`aria-label`・ボトムシート開閉時のフォーカス管理のアクセシビリティ整合を確認 — 状態: **完了**

#### T978.4 [高][テスト][実機] iPhone SE（375×667）レイアウト回帰ゲート追加と実機検証 — 状態: **進行中**
##### T978.4.1 [高][テスト] `tests/contracts/styles-responsive-check.ts` と `tests/browser/mobile-overflow.ts` に iPhone SE 通常時（`375×667`: 横溢れ 0・`#chat >= 60%`・`header <= 88px`・アイドル時 `footer <= 110px`）およびキーボード展開相当（`375×300`: ステータスバー重なり 0・`#chat >= 140px`・`footer <= 80px`）の自動回帰アサーションを追加 — 状態: **完了**
##### T978.4.2 [高][テスト] 既存 UI 契約テスト群（`page-modules-check`・`page-parts-check`・`ui-a11y-check`・`rag-panel-check`・`branches-check`・`audio-input-check`・`voice-check`）の互換性維持と全通過を確認 — 状態: **完了**
##### T978.4.3 [高][実機] iPhone SE 実機 Safari で会話表示・入力・添付メニュー・設定シート・ソフトウェアキーボード展開時の操作性を再確認 — 状態: **未着手**

### T979 [最優先][UI][Android] Android Chrome（Xiaomi 13T Pro）での `T978` モバイル UI・`MutationObserver` 修正後の実機動作・メモリ・フレームレート検証 — 状態: **未着手**
- 背景: `dbe7c86b` で `src/page/mobile-ui.ts` の無限ループを解消したが、Xiaomi 13T Pro 実機 Chrome でのタップ応答・スクロール・WebGPU 推論並行動作の最終確認が未実施。

#### T979.1 [最優先][UI] `T978` のモバイル狭小幅・アクセシビリティ・i18n 現状監査 — 状態: **未着手**
##### T979.1.1 [最優先][モバイル] `T978` の 375×667 / 375×300（キーボード展開）・412×915 表示崩れ・横溢れ・タップ領域点検 — 状態: **未着手**
##### T979.1.2 [最優先][a11y] `T978` の ARIA 属性・フォーカス順序・キーボード操作・日英翻訳キー漏れ確認 — 状態: **未着手**

#### T979.2 [最優先][UI] `T978` の DOM / CSS / イベント制御実装改修 — 状態: **未着手**
##### T979.2.1 [最優先][実装] `T978` のレスポンシブ CSS・安全な状態同期（無限ループ/フォーカス跳ね防止）実装 — 状態: **未着手**
##### T979.2.2 [最優先][i18n] `T978` の日英ロケール文言同期・ライト/ダーク/高コントラスト視認性調整 — 状態: **未着手**

#### T979.3 [高][検証] `T978` の契約テスト・Playwright モバイル回帰確認 — 状態: **未着手**
##### T979.3.1 [高][テスト] `T978` の `styles-responsive-check` / `ui-a11y-check` / `page-modules-check` 通過確認 — 状態: **未着手**
##### T979.3.2 [高][ブラウザ] `T978` の `mobile-overflow.ts`・主要 3 エンジン回帰確認 — 状態: **未着手**

### T942 [高][実機][検証] ターゲット全実機マトリクス検証（Android Xiaomi 13T Pro・Windows NVIDIA・Firefox/Edge・macOS Safari・ARM Chromebook） — 状態: **未着手**
- 背景: `docs/notes/owner-devices.md` のターゲット 6 端末のうち最新実機確認を終えたのは iPhone Safari（`T876`）のみ。最優先ターゲットの Android（Xiaomi 13T Pro）を含む残 5 環境の最新実測と固有制約の回帰確認を計画的に進める。

#### T942.1 [高][実機] Android（Xiaomi 13T Pro / Chrome）最優先ターゲットの最新実測と `deviceMemory=8` 境界検証 — 状態: **未着手**
##### T942.1.1 [高][実機] `?run=standard`・`?run=quick` を Xiaomi 13T Pro Chrome で実行し USB `chrome://inspect` ログと計測 JSON を採取 — 状態: **未着手**
##### T942.1.2 [高][実機] 2B 以下 2 重配置 vs 3B 以上 GPU 単独配置（6.5 GiB 閾値）の実機メモリ挙動を確認 — 状態: **未着手**
##### T942.1.3 [高][記録] 実測結果を `docs/notes/benchmarks/` へアーカイブし `docs/notes/owner-devices.md` を更新 — 状態: **未着手**

#### T942.2 [中][実機] デスクトップ環境（Windows NVIDIA Chrome・Firefox・Edge）の大型モデル＆クロスブラウザ検証 — 状態: **未着手**
##### T942.2.1 [中][実機] Windows NVIDIA Chrome で 7B〜27B 動作・Direct3D f32→f16 0 方向丸め検算・`timestamp-query` 65.5 µs 計測を確認 — 状態: **未着手**
##### T942.2.2 [中][実機] Windows Firefox / Edge で 64-bit WASM・`Atomics.wait` 同期・OPFS 独立保存の回帰を検証 — 状態: **未着手**
##### T942.2.3 [中][記録] デスクトップ 3 ブラウザの計測 JSON と互換差を `docs/notes/benchmarks/` へ保存 — 状態: **未着手**

#### T942.3 [中][実機] macOS Safari（64-bit WASM）・ARM Chromebook（`deviceMemory=4`）の実機検証 — 状態: **未着手**
##### T942.3.1 [中][実機] macOS Safari で 4 GiB 超モデル（Qwen3.5 4B / Saluki 27B）の 64-bit WASM・WebGPU 挙動を確認 — 状態: **未着手**
##### T942.3.2 [中][実機] ARM Chromebook（`deviceMemory=4`）で int6 自動選択・GPU 単独配置を検証 — 状態: **未着手**
##### T942.3.3 [中][記録] macOS Safari・ARM Chromebook 実測 JSON を `docs/notes/benchmarks/` へアーカイブ — 状態: **未着手**

### T2994 [高][終盤][実機] Android Xiaomi 13T Pro・iPhone SE Safari・Windows NVIDIA・Firefox・Edge・macOS Safari・ARM Chromebook 全実機最終通過確認 — 状態: **未着手**
- 背景: 全ターゲット実機での実用動作を最終確認する。

#### T2994.1 [高][準備] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の検証手順・テストケース・計測条件確定 — 状態: **未着手**
##### T2994.1.1 [高][設計] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の再現手順・合格基準（速度・メモリ・エラー0・表示崩れ0）定義 — 状態: **未着手**
##### T2994.1.2 [高][環境] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の対象端末/ブラウザ版・デバッグ接続（`chrome://inspect` / Web Inspector）準備 — 状態: **未着手**

#### T2994.2 [高][検証] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の実測実行・ログ/JSON 採取・不具合切り分け — 状態: **未着手**
##### T2994.2.1 [高][実機] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の通し実行およびコンソール/メモリ/フレームレート/計測 JSON 採取 — 状態: **未着手**
##### T2994.2.2 [高][修正] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 で検出された端末固有不具合の原因特定と最小修正適用 — 状態: **未着手**

#### T2994.3 [中][記録] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の結果アーカイブと自動回帰ゲート反映 — 状態: **未着手**
##### T2994.3.1 [中][記録] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 の実測結果を `docs/notes/benchmarks/` および `docs/notes/owner-devices.md` へ反映 — 状態: **未着手**
##### T2994.3.2 [中][テスト] 「### T2994 [高][終盤][実機] Android Xiaomi 13T…」 で得た境界条件を契約テスト・ブラウザ E2E へ還元 — 状態: **未着手**

### T104 [低][性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。

#### T104.1 [低][調査] 「### T104 [低][性能][CPU] WebAssembly の FP16…」 のブラウザ実装状況（Chrome / Firefox / Safari 既定有効化）定期追跡 — 状態: **保留**
##### T104.1.1 [低][調査] WebAssembly Relaxed/FP16 (`f16x8`) 提案の標準化ステータスと主要 3 エンジン実装状況確認 — 状態: **保留**
##### T104.1.2 [低][設計] 再開条件を満たした際の活性値帯域・float16 原本での理論ゲイン再見積もり — 状態: **保留**

#### T104.2 [低][WASM] 「### T104 [低][性能][CPU] WebAssembly の FP16…」 のプロトタイプカーネル設計と数値誤差境界定義 — 状態: **保留**
##### T104.2.1 [低][WASM] `kernels/` 向け `f16x8` ドット積・フォールバック分岐インターフェース設計 — 状態: **保留**
##### T104.2.2 [低][精度] f16 活性丸めによるパープレキシティ・最大誤差許容基準の策定 — 状態: **保留**

#### T104.3 [低][検証] 「### T104 [低][性能][CPU] WebAssembly の FP16…」 の実機ベンチマーク評価と採用可否判定 — 状態: **保留**
##### T104.3.1 [低][ベンチマーク] ARM64 / x86_64 実機での f32 vs f16 活性スループット比較計測 — 状態: **保留**
##### T104.3.2 [低][記録] 計測結果の `docs/notes/learned/cpu-kernels.md` 記録と本採用/継続保留判定 — 状態: **保留**

### T3056 [高][モデル][GGUF] LFM3 GGUF コンバータ対応とカタログ登録済み LFM3 群の `UNCONVERTIBLE` 解消 — 状態: **未着手**
- 背景: `src/python/convert/families/lfm3.py` は safetensors のみ対応（`gguf=None`）であり、キュレーション済み 8 件（`hf-lfm3-1.7b-q4` / `q8`・`hf-lfm3-vl-2b*`・`hf-lfm3-audio-2b*`・`hf-lfm3-omni-2b*`）および Wave 1–10 の LFM3 GGUF 群が `This GGUF holds a lfm3` で変換失敗している。

#### T3056.1 [高][調査] `general.architecture = "lfm3"` の GGUF メタデータ・テンソル命名仕様確定 — 状態: **未着手**
##### T3056.1.1 [高][調査] 実 GGUF ヘッダから LFM3 の `lfm3.*` キー・ハイブリッド畳み込み/アテンション層テンソル名一覧を採取する — 状態: **未着手**
##### T3056.1.2 [高][設計] `families/lfm3.py` の safetensors レイアウトと GGUF テンソルの 1 対 1 マッピング表を定義する — 状態: **未着手**

#### T3056.2 [高][実装] `families/lfm3.py` への GGUF マッピング・トークナイザ統合実装 — 状態: **未着手**
##### T3056.2.1 [高][実装] `lfm3` ファミリー定義に `gguf` 変換ルール・メタデータ解釈・重み形状検証を実装する — 状態: **未着手**
##### T3056.2.2 [高][実装] LFM3 GGUF プリトークナイザおよびチャットテンプレートの整合変換を実装する — 状態: **未着手**

#### T3056.3 [高][テスト] LFM3 GGUF 変換・推論回帰テスト追加と `UNCONVERTIBLE` 解除 — 状態: **未着手**
##### T3056.3.1 [高][テスト] 合成 LFM3 GGUF による変換〜1 ステップ forward 契約テストを追加する — 状態: **未着手**
##### T3056.3.2 [高][検証] `format_check` の `UNCONVERTIBLE` から LFM3 8 件を除外し Wave 1–10 含む全 LFM3 GGUF の変換通過を確認する — 状態: **未着手**

### T3057 [高][モデル][GGUF] Phi-3 / Phi-4 GGUF マッピング実装と `config.json` アーキテクチャ整合 — 状態: **未着手**
- 背景: `src/python/convert/families/phi3.py` が `gguf=None` であり、`hf-phi-4` 等で GGUF 側 `general.architecture = "llama"` / `"phi3"` と `config.json` 側 `phi3` が `gguf_agrees` で不一致となり変換不可になっている。カタログ内には Phi-4 系が 47 件存在する。

#### T3057.1 [高][調査] Phi-3 / Phi-3.5 / Phi-4 / Phi-4-mini GGUF のテンソル命名・融合 QKV/GateUp 形式整理 — 状態: **未着手**
##### T3057.1.1 [高][調査] `unsloth/phi-4-GGUF`・`bartowski/phi-4-GGUF`・Phi-4-mini GGUF の `general.architecture` とテンソル名差分を調査する — 状態: **未着手**
##### T3057.1.2 [高][設計] `llama` 互換出力 GGUF と `phi3` 原形式 GGUF の双方を受け入れる `gguf_agrees` 正規化ルールを設計する — 状態: **未着手**

#### T3057.2 [高][実装] `families/phi3.py` の GGUF 対応と融合テンソル分割/結合処理実装 — 状態: **未着手**
##### T3057.2.1 [高][実装] `families/phi3.py` に `gguf` マッピングと `attn_qkv` / `ffn_up` 融合テンソル対応を実装する — 状態: **未着手**
##### T3057.2.2 [高][実装] `gguf_validate.py` の `gguf_agrees` で `llama`↔`phi3` 互換エイリアスと RoPE/LongRoPE パラメータ照合を実装する — 状態: **未着手**

#### T3057.3 [高][テスト] Phi-3 / Phi-4 GGUF 変換テスト追加と `hf-phi-4` の `UNCONVERTIBLE` 解除 — 状態: **未着手**
##### T3057.3.1 [高][テスト] `phi3` / `phi4` 合成 GGUF の変換・数値一致契約テストを追加する — 状態: **未着手**
##### T3057.3.2 [高][検証] `hf-phi-4` を `UNCONVERTIBLE` から外しカタログ内 Phi-4 系全件の `format_check` 通過を確認する — 状態: **未着手**

### T3058 [高][モデル][マルチモーダル] マルチモーダル GGUF テキストバックボーン抽出と `config.json` アンラップ整合 — 状態: **未着手**
- 背景: `hf-lfm2.5-vl-*` / `hf-lfm2.5-audio-*` 等 10 件のキュレーション済みモデルや Wave 1–10 の VL（27 件）・OCR（8 件）・Omni（7 件）・Audio（6 件）・Vision（5 件）モデルが、`config.json` の複合 `model_type`（`lfm2_vl`・`lfm2_audio`・`lfm3_vl`・`lfm3_audio`・`lfm3_omni`・`qwen2_5_vl`・`qwen3_vl`・`granite_vision`・`phi4_multimodal` 等）と GGUF テキストバックボーンの `general.architecture` 不一致により `gguf_agrees` で失敗している。

#### T3058.1 [高][調査] 複合マルチモーダル `config.json` の `text_config` / `llm_config` 階層パターン網羅調査 — 状態: **未着手**
##### T3058.1.1 [高][調査] カタログ内全 VL / Audio / Omni / OCR / Vision モデルの `config.json` と GGUF `general.architecture` の対応表を作成する — 状態: **未着手**
##### T3058.1.2 [高][設計] `text_config` / `llm_config` / `language_config` を統一的にアンラップする共通リゾルバと互換テーブルを設計する — 状態: **未着手**

#### T3058.2 [高][実装] `gguf_validate.py` およびコンバータへのマルチモーダルテキストバックボーン整合実装 — 状態: **未着手**
##### T3058.2.1 [高][実装] `lfm2_vl` / `lfm2_audio` / `lfm3_vl` / `lfm3_audio` / `lfm3_omni` / `granite_vision` / `phi4_multimodal` / `qwen2_5_vl` / `qwen3_vl` のテキストバックボーン解決を実装する — 状態: **未着手**
##### T3058.2.2 [高][実装] マルチモーダル派生 GGUF における未参照 `vision.*` / `audio.*` 補助キー・層数差分の安全なスキップ処理を実装する — 状態: **未着手**

#### T3058.3 [高][テスト] マルチモーダル GGUF テキスト変換契約テスト追加と `UNCONVERTIBLE` 10 件解除 — 状態: **未着手**
##### T3058.3.1 [高][テスト] 各マルチモーダル複合 `config.json` + GGUF 組み合わせのユニットテストを追加する — 状態: **未着手**
##### T3058.3.2 [高][検証] `hf-lfm2.5-vl-*` / `hf-lfm2.5-audio-*` 10 件を `UNCONVERTIBLE` から解除し `format_check` 全件通過を確認する — 状態: **未着手**

### T3059 [高][モデル][GGUF] 4D 融合線形アテンション GGUF テンソルおよび層数不一致 OCR/派生 GGUF 対応 — 状態: **未着手**
- 背景: `hf-stockmark-ocr-q4` で `blk.0.attn_qkv_gate.weight` が `[1, 1, 8192, 1024]` の 4D 形状となり `gguf_mapping.py` の 2D 前提分割で失敗し、`hf-stockmark-ocr-q80` では層数 25 vs 24 の不一致が発生している。

#### T3059.1 [高][調査] 4D 融合線形アテンションテンソルと派生モデルの層数不一致原因特定 — 状態: **未着手**
##### T3059.1.1 [高][調査] `llama.cpp` 変換器が先頭単一軸 `[1, 1, rows, cols]` を出力する条件と対象モデル一覧を特定する — 状態: **未着手**
##### T3059.1.2 [高][調査] `hf-stockmark-ocr-q80` 等の GGUF ブロック数と `config.json` `num_hidden_layers` 差分の実体を解析する — 状態: **未着手**

#### T3059.2 [高][実装] `gguf_mapping.py` の単一軸 squeeze 正規化と層数検証柔軟化 — 状態: **未着手**
##### T3059.2.1 [高][実装] `_fused_linear_attn_splits` 等で `[1, ..., rows, cols]` 形状を安全に 2D へ正規化する処理を実装する — 状態: **未着手**
##### T3059.2.2 [高][実装] ビジョン/OCR 結合層を含む派生 GGUF の実ブロック数検証と安全マッピングを実装する — 状態: **未着手**

#### T3059.3 [高][テスト] 4D 融合テンソルおよび OCR 派生 GGUF の回帰テスト追加 — 状態: **未着手**
##### T3059.3.1 [高][テスト] 4D `attn_qkv_gate` / `ssm_beta_alpha` 合成 GGUF テストケースを追加する — 状態: **未着手**
##### T3059.3.2 [高][検証] `hf-stockmark-ocr-q4` / `q80` および全 OCR カタログモデルの変換・`format_check` 通過を確認する — 状態: **未着手**

### T3060 [高][品質][カタログ] Wave 1–10 拡張カタログ全 2,121 モデルの `format_check --all` 全数掃引と変換・テンプレート完全整合 — 状態: **未着手**
- 背景: 既定 CI はキュレーション済みモデル中心に検証しており、Wave 1–10 拡張分約 1,867 モデルにベースモデルの `template: "{prompt}"` 欠落・`SENTENCEPIECE`/`TOKENIZERS` 差分・thinking モード不一致・BOS 未計測が潜在している。

#### T3060.1 [高][調査] `format_check --all` 全数実行による失敗分類台帳の作成 — 状態: **未着手**
##### T3060.1.1 [高][調査] 全 2,121 モデルに対して `format_check --all` をシャード実行し失敗要因を種別ごとに集計する — 状態: **未着手**
##### T3060.1.2 [高][設計] カタログメタデータ修正で解決する群とコンバータ改修が必要な群を仕分ける — 状態: **未着手**

#### T3060.2 [高][実装] ベースモデル・thinking モード・BOS・SentencePiece 差分の一括修正 — 状態: **未着手**
##### T3060.2.1 [高][実装] ベースモデル 36 件の `template: "{prompt}"` および BOS 設定を一括整備する — 状態: **未着手**
##### T3060.2.2 [高][実装] `hf-cat-translate-0.8b-q4`・`hf-qwen3.5-0.8b-q4`・`hf-karasu-1.1b-*` 等の個別トークナイザ/テンプレート不整合を修正する — 状態: **未着手**

#### T3060.3 [高][CI] `format_check --all` 全数通過と定期全数検証ジョブ整備 — 状態: **未着手**
##### T3060.3.1 [高][検証] 全 2,121 モデルで `format_check --all` の失敗 0 件を達成する — 状態: **未着手**
##### T3060.3.2 [高][CI] 週次またはフルテスト時に `format_check --all` を回す回帰ゲートを整備する — 状態: **未着手**

### T3061 [高][モデル][GGUF] 既存 safetensors 対応ファミリー（`gguf=None` 群）の GGUF マッピング完全補完 — 状態: **未着手**
- 背景: `FAMILIES` 全 38 キーのうち `bitnet`・`mistral`・`mixtral`・`gemma3`・`gemma4`・`gemma4_unified`・`gemma4_unified_text`・`qwen3_5`・`qwen3_5_moe`・`qwen4_moe`・`qwen4_moe_text`・`qwen4exp` が `gguf=None` のまま残っている。

#### T3061.1 [高][設計] `gguf=None` 全ファミリーの GGUF アーキテクチャ名・テンソル対応仕様策定 — 状態: **未着手**
##### T3061.1.1 [高][調査] `bitnet`（`bitnet-25` / `bitnet-b1.58`）・`mixtral`・`mistral`・`gemma4_unified`・`qwen4_moe` の `llama.cpp` GGUF 仕様を調査する — 状態: **未着手**
##### T3061.1.2 [高][設計] マルチモーダルラッパー `model_type`（`gemma3`・`gemma4`・`qwen3_5`・`qwen3_5_moe`・`qwen4exp`）のテキスト GGUF 委譲ルールを統一設計する — 状態: **未着手**

#### T3061.2 [高][実装] `bitnet` / `mixtral` / `mistral` / `gemma4_unified` / `qwen4_moe` の GGUF コンバータ実装 — 状態: **未着手**
##### T3061.2.1 [高][実装] `bitnet`（3値重み + SubLN）および `mixtral` / `mistral` の GGUF マッピングを実装する — 状態: **未着手**
##### T3061.2.2 [高][実装] `gemma4_unified` / `qwen4_moe` およびラッパーファミリー群の GGUF 委譲を実装し `gguf=None` を解消する — 状態: **未着手**

#### T3061.3 [高][テスト] 全 38 ファミリー GGUF 変換・テンソル網羅契約テスト — 状態: **未着手**
##### T3061.3.1 [高][テスト] 追加した各ファミリーの合成 GGUF 変換および safetensors↔GGUF 数値一致テストを追加する — 状態: **未着手**
##### T3061.3.2 [高][テスト] `FAMILIES` 内の全モデルファミリーが意図せず `gguf=None` にならないことを検証する契約テストを追加する — 状態: **未着手**

### T3062 [中][モデル][アーキテクチャ] GLM-4 / GLM-4.5 / GLM-4 MoE（`chatglm` / `glm4` / `glm4_moe`）ファミリー新規対応 — 状態: **未着手**
- 背景: Zhipu AI の GLM-4 / GLM-4-9B / GLM-4.5-Air / GLM-4.5-Flash（MoE）はオープンウェイト主要系統だが、safetensors・GGUF ともに未対応である。

#### T3062.1 [中][設計] GLM-4 / GLM-4 MoE の構造差分と部分 RoPE・Post-Norm・MoE 仕様設計 — 状態: **未着手**
##### T3062.1.1 [中][調査] `glm4`（部分回転 RoPE 50%・バイアス付き QKV・Post-Attention/Post-MLP RMSNorm）と `glm4_moe`（Shared Expert + Sigmoid Router）の計算グラフを整理する — 状態: **未着手**
##### T3062.1.2 [中][設計] `src/python/convert/families/glm4.py` の safetensors / GGUF マッピングと `engine` レイアウト拡張を設計する — 状態: **未着手**

#### T3062.2 [中][実装] GLM-4 / GLM-4 MoE コンバータ・エンジン・チャットテンプレート実装 — 状態: **未着手**
##### T3062.2.1 [中][実装] `glm4` / `glm4_moe` の safetensors・GGUF コンバータと部分回転 RoPE / Post-Norm ランタイムを実装する — 状態: **未着手**
##### T3062.2.2 [中][実装] GLM-4 特殊トークン（`[gMASK]<sop>`・`<|user|>`・`<|assistant|>`・thinking ブロック）のトークナイザ・テンプレート対応を実装する — 状態: **未着手**

#### T3062.3 [中][テスト] GLM-4 / GLM-4 MoE 数値一致検証とカタログ登録 — 状態: **未着手**
##### T3062.3.1 [中][テスト] 合成モデルによる safetensors / GGUF 変換および Hugging Face 参照出力とのロジット一致テストを追加する — 状態: **未着手**
##### T3062.3.2 [中][カタログ] GLM-4-9B / GLM-4.5 系軽量モデルのカタログエントリ追加と `format_check` 検証を行う — 状態: **未着手**

### T3063 [中][モデル][アーキテクチャ] Cohere / Command-R / Command-A（`cohere` / `cohere2`）ファミリー新規対応 — 状態: **未着手**
- 背景: Cohere の Command-R / Command-R7B / Command-A は並列 Attention+MLP・LayerNorm（QK-Norm 含む）・Sliding Window / NoPE 混在という独自構造のため未対応である。

#### T3063.1 [中][設計] `cohere` / `cohere2` の並列ブロック・QK LayerNorm・ハイブリッド位置符号化設計 — 状態: **未着手**
##### T3063.1.1 [中][調査] `cohere`（並列 Attention+FFN・logit scale・QK LayerNorm）と `cohere2`（Sliding Window + Global NoPE 層）の仕様を調査する — 状態: **未着手**
##### T3063.1.2 [中][設計] `families/cohere.py` と `engine` 並列残差ブロック・logit scale 対応を設計する — 状態: **未着手**

#### T3063.2 [中][実装] `cohere` / `cohere2` コンバータ・ランタイム・テンプレート実装 — 状態: **未着手**
##### T3063.2.1 [中][実装] `cohere` / `cohere2` の safetensors・GGUF コンバータと並列残差・QK LayerNorm 実行パスを実装する — 状態: **未着手**
##### T3063.2.2 [中][実装] Command-R / Command-A のチャットテンプレート（`<|START_OF_TURN_TOKEN|>` 等）と RAG 引用フォーマット対応を実装する — 状態: **未着手**

#### T3063.3 [中][テスト] `cohere` / `cohere2` 契約テストと軽量モデルカタログ追加 — 状態: **未着手**
##### T3063.3.1 [中][テスト] 合成 `cohere` / `cohere2` モデルの変換・forward 数値検証テストを追加する — 状態: **未着手**
##### T3063.3.2 [中][カタログ] Command-R7B 等の代表エントリ追加と `format_check` 検証を行う — 状態: **未着手**

### T3064 [中][モデル][アーキテクチャ] OLMo / OLMo 2 / OLMo 3 / OLMoE（`olmo` / `olmo2` / `olmoe`）ファミリー新規対応 — 状態: **未着手**
- 背景: Ai2 の完全オープンモデル OLMo 2（Post-Norm + QK-Norm）・OLMoE（1B-7B MoE）は研究・検証用途で需要が高いが未対応である。

#### T3064.1 [中][設計] `olmo` / `olmo2` / `olmoe` の正規化配置・クリップ・MoE 仕様設計 — 状態: **未着手**
##### T3064.1.1 [中][調査] `olmo`（非パラメトリック LayerNorm・QKV クリップ）・`olmo2`（Post-Norm RMSNorm + QK-Norm）・`olmoe`（Top-8 MoE）の差分を整理する — 状態: **未着手**
##### T3064.1.2 [中][設計] `families/olmo.py` の safetensors / GGUF マッピングと `engine` レイアウトを設計する — 状態: **未着手**

#### T3064.2 [中][実装] `olmo` / `olmo2` / `olmoe` コンバータおよび推論ランタイム実装 — 状態: **未着手**
##### T3064.2.1 [中][実装] `olmo` / `olmo2` の safetensors・GGUF コンバータと Post-Norm / QK-Norm 実行を実装する — 状態: **未着手**
##### T3064.2.2 [中][実装] `olmoe` の 64 エキスパート Top-8 MoE ルーティング・ストリーミング変換を実装する — 状態: **未着手**

#### T3064.3 [中][テスト] OLMo 系検証テストとカタログ追加 — 状態: **未着手**
##### T3064.3.1 [中][テスト] `olmo` / `olmo2` / `olmoe` 合成モデルの変換・ロジット一致テストを追加する — 状態: **未着手**
##### T3064.3.2 [中][カタログ] OLMo-2-1B / 7B・OLMoE-1B-7B のカタログエントリ追加と `format_check` 通過を確認する — 状態: **未着手**

### T3065 [中][モデル][アーキテクチャ] EXAONE 3.5 / EXAONE 4.0（`exaone` / `exaone4`）ファミリー新規対応 — 状態: **未着手**
- 背景: LG AI Research の EXAONE 3.5（2.4B/7.8B）および EXAONE 4.0（1.2B/32B、ハイブリッド局所/大域アテンション + QK-Norm）は軽量高性能モデルとして広く利用されているが未対応である。

#### T3065.1 [中][設計] `exaone` / `exaone4` のテンソル命名・ハイブリッドアテンション仕様設計 — 状態: **未着手**
##### T3065.1.1 [中][調査] `exaone`（GPT-2 系命名 `transformer.h.*` + RMSNorm/SwiGLU）と `exaone4`（Sliding Window + Global NoPE + Post-Norm）の構造を整理する — 状態: **未着手**
##### T3065.1.2 [中][設計] `families/exaone.py` の safetensors / GGUF（`exaone` / `exaone4`）マッピングを設計する — 状態: **未着手**

#### T3065.2 [中][実装] `exaone` / `exaone4` コンバータ・ランタイム・テンプレート実装 — 状態: **未着手**
##### T3065.2.1 [中][実装] `exaone` / `exaone4` の safetensors・GGUF コンバータと層別アテンション切替を実装する — 状態: **未着手**
##### T3065.2.2 [中][実装] EXAONE チャットテンプレートおよび reasoning モード対応を実装する — 状態: **未着手**

#### T3065.3 [中][テスト] EXAONE 契約テスト追加と代表モデル登録 — 状態: **未着手**
##### T3065.3.1 [中][テスト] 合成 `exaone` / `exaone4` モデルの変換・forward テストを追加する — 状態: **未着手**
##### T3065.3.2 [中][カタログ] EXAONE-3.5-2.4B / EXAONE-4.0-1.2B のカタログ追加と `format_check` 通過を確認する — 状態: **未着手**

### T3066 [中][モデル][アーキテクチャ] InternLM2 / InternLM3（`internlm2` / `internlm3`）ファミリー新規対応 — 状態: **未着手**
- 背景: InternLM2 / InternLM2.5 / InternLM3 はグループ化インターリーブ形式の融合 `wqkv` テンソルを持つため既存 Llama ローダでは読み込めず未対応である。

#### T3066.1 [中][設計] InternLM2/3 のグループ化インターリーブ `wqkv` 分割仕様設計 — 状態: **未着手**
##### T3066.1.1 [中][調査] `internlm2` の `[n_kv_heads, (n_rep + 2), head_dim, hidden]` インターリーブ `wqkv` 配置と GGUF 形式を整理する — 状態: **未着手**
##### T3066.1.2 [中][設計] `families/internlm2.py` のストリーミング `wqkv` 分割変換と `internlm3` 共通化を設計する — 状態: **未着手**

#### T3066.2 [中][実装] InternLM2 / InternLM3 コンバータおよびテンプレート実装 — 状態: **未着手**
##### T3066.2.1 [中][実装] `internlm2` / `internlm3` の safetensors・GGUF マッピングとインターリーブ `wqkv` 分割を実装する — 状態: **未着手**
##### T3066.2.2 [中][実装] InternLM2/3 チャットテンプレートおよびツール呼び出しフォーマット対応を実装する — 状態: **未着手**

#### T3066.3 [中][テスト] InternLM2 / InternLM3 数値一致テストとカタログ追加 — 状態: **未着手**
##### T3066.3.1 [中][テスト] インターリーブ `wqkv` の分割精度および forward 数値一致テストを追加する — 状態: **未着手**
##### T3066.3.2 [中][カタログ] InternLM2.5-1.8B / 7B・InternLM3-8B のカタログ追加と `format_check` 検証を行う — 状態: **未着手**

### T3067 [中][モデル][アーキテクチャ] DeepSeek-V3 / DeepSeek-R1 / DeepSeek-V3.2（`deepseek_v3`・MLA + 256-Expert MoE + Sigmoid Router + MTP）完全対応 — 状態: **未着手**
- 背景: 現行 `deepseek_v2` ファミリーは V2 系の softmax ルータ中心であり、DeepSeek-V3 / R1 / V3.2 の `model_type = "deepseek_v3"`・sigmoid ルータ + `e_score_correction_bias`・グループ限定 Top-K・Shared Experts・FP8 ブロックスケール・Multi-Token Prediction（MTP）ヘッドが未対応である。

#### T3067.1 [中][設計] `deepseek_v3` ルーティング・MTP・大規模 MoE ストリーミング設計 — 状態: **未着手**
##### T3067.1.1 [中][調査] DeepSeek-V3 / R1 / V3.2 の sigmoid + bias グループ選択ルーティング・`routed_scaling_factor`・MLA 圧縮次元仕様を整理する — 状態: **未着手**
##### T3067.1.2 [中][設計] `families/deepseek_mla.py` への `deepseek_v3` 登録と MTP 層（スキップまたは投機デコード活用）の方針を設計する — 状態: **未着手**

#### T3067.2 [中][実装] `deepseek_v3` コンバータ・Sigmoid Group-TopK MoE ランタイム実装 — 状態: **未着手**
##### T3067.2.1 [中][実装] `deepseek_v3` の safetensors（FP8 ブロックスケール含む）・GGUF（`deepseek2` V3 拡張）変換を実装する — 状態: **未着手**
##### T3067.2.2 [中][実装] `engine/moe.py` / `engine/mla.py` に sigmoid + bias グループ Top-K ルータと `routed_scaling_factor` を実装する — 状態: **未着手**

#### T3067.3 [中][テスト] DeepSeek-V3 / R1 合成モデル数値一致テストと検証 — 状態: **未着手**
##### T3067.3.1 [中][テスト] 縮小版 DeepSeek-V3 合成モデル（MLA + Sigmoid Group-TopK MoE + FP8）の変換・推論テストを追加する — 状態: **未着手**
##### T3067.3.2 [中][検証] カタログ内 DeepSeek 系（96 件）との整合および GGUF/safetensors 回帰テスト通過を確認する — 状態: **未着手**

### T3068 [中][モデル][アーキテクチャ] ハイブリッド SSM / Mamba2 アーキテクチャ（Falcon-H1 / Nemotron-H / Jamba / Bamba / Granite 4.0 Hybrid）対応 — 状態: **未着手**
- 背景: カタログ内に `nemotron` 45 件・`granite` 83 件が登録されており、次世代モデルの主力である Mamba2 + Transformer ハイブリッド構造（`falcon_h1`・`nemotron_h`・`jamba`・`bamba`・`granite_moe_hybrid`）は SSM 状態更新カーネル未実装のため未対応である（旧純粋 Mamba2 の `T615` 保留知見を踏まえハイブリッド層として再設計）。

#### T3068.1 [中][設計] Mamba2 SSD ブロックおよびハイブリッド層スケジューラ設計 — 状態: **未着手**
##### T3068.1.1 [中][調査] `falcon_h1`・`nemotron_h`・`jamba`・`bamba`・`granite_moe_hybrid` の Mamba2 状態サイズ・`conv1d`・`dt_bias`・`A_log`・`D`・グループ RMSNorm 差分を整理する — 状態: **未着手**
##### T3068.1.2 [中][設計] 既存の `kv_cache.py` へ SSM 状態バッファ（`conv_state` / `ssm_state`）を統合したハイブリッドキャッシュ設計を行う — 状態: **未着手**

#### T3068.2 [中][実装] Mamba2 SSD ランタイムおよびハイブリッドファミリーコンバータ実装 — 状態: **未着手**
##### T3068.2.1 [中][実装] `engine` に純粋 NumPy / WASM Mamba2 単一ステップ・プリフィル SSD カーネルとハイブリッド状態キャッシュを実装する — 状態: **未着手**
##### T3068.2.2 [中][実装] `falcon_h1` / `nemotron_h` / `jamba` / `bamba` / `granite_moe_hybrid` の safetensors・GGUF コンバータを実装する — 状態: **未着手**

#### T3068.3 [中][テスト] ハイブリッド SSM 数値一致・長文メモリ効率テスト — 状態: **未着手**
##### T3068.3.1 [中][テスト] Mamba2 プリフィル対ステップ更新の数値一致（許容誤差内）およびチェックポイント/分岐復元テストを追加する — 状態: **未着手**
##### T3068.3.2 [中][検証] Falcon-H1-0.5B / 1.5B・Nemotron-H・Granite-4.0-Hybrid の変換・生成検証とカタログ登録を行う — 状態: **未着手**

### T3069 [中][モデル][アーキテクチャ] 新興フロンティア系オープン LLM（MiniMax-01/M1・Kimi/Moonlight・Hunyuan・ERNIE 4.5・Seed-OSS）対応 — 状態: **未着手**
- 背景: カタログ内に `kimi` 5 件が含まれるほか、MiniMax-01/M1（Lightning Attention + MoE）・Hunyuan（CLA / MoE）・ERNIE 4.5（MoE）・Seed-OSS 等の新興アーキテクチャが未対応である。

#### T3069.1 [中][設計] 新興フロンティア系アーキテクチャの共通化・独自演算分類設計 — 状態: **未着手**
##### T3069.1.1 [中][調査] `minimax`（Lightning Attention 線形アテンション + Softmax 混在）・`kimi_vl`/`moonlight`（MLA+MoE）・`hunyuan`（Cross-Layer Attention）・`ernie4_5`・`seed_oss` の構造差分を一覧化する — 状態: **未着手**
##### T3069.1.2 [中][設計] 既存 `llama` / `moe` / `deepseek_mla` 拡張で吸収できるファミリーと新規モジュールが必要なファミリーを分離設計する — 状態: **未着手**

#### T3069.2 [中][実装] 各新興ファミリーのコンバータと独自演算（Lightning Attention / CLA）実装 — 状態: **未着手**
##### T3069.2.1 [中][実装] `moonlight` / `ernie4_5` / `seed_oss` / `hunyuan` の safetensors・GGUF マッピングを実装する — 状態: **未着手**
##### T3069.2.2 [中][実装] `minimax` 向け Lightning Attention（層別減衰率付き線形アテンション）状態更新パスを実装する — 状態: **未着手**

#### T3069.3 [中][テスト] 新興フロンティア系合成モデル契約テストとカタログ整合 — 状態: **未着手**
##### T3069.3.1 [中][テスト] 各ファミリーの合成 safetensors / GGUF 変換および 1 ステップ forward 契約テストを追加する — 状態: **未着手**
##### T3069.3.2 [中][検証] カタログ内 `kimi` 5 件を含む代表モデルの変換通過を確認する — 状態: **未着手**

### T3070 [低][モデル][アーキテクチャ] クラシック・コード特化・多言語 LLM ファミリー補完（`gemma` v1 / `falcon` / `starcoder2` / `baichuan` / `mpt` / `bloom` / `opt` / `arcee` / `apertus` / `dbrx` / `arctic`） — 状態: **未着手**
- 背景: `gemma2`〜`gemma4` は対応済みだが初代 `gemma` が未登録であり、歴史的・コード特化・ALiBi 系モデル（`falcon`・`starcoder2`・`baichuan`・`mpt`・`bloom`・`opt`）や `arcee`・`apertus`・`dbrx`・`arctic` も未対応である。

#### T3070.1 [低][設計] クラシック/ALiBi/コード特化ファミリーの差分整理と共通化設計 — 状態: **未着手**
##### T3070.1.1 [低][調査] `gemma` v1・`starcoder2`・`arcee`（ReLU^2 MLP）・`apertus`（xIELU 活性化）・`falcon`（MQA/並列）・`mpt`/`bloom`（ALiBi）・`opt`・`baichuan`・`dbrx`/`arctic` の差分を一覧化する — 状態: **未着手**
##### T3070.1.2 [低][設計] ALiBi 位置バイアス・ReLU^2 / xIELU 活性化を既存エンジンへ最小侵襲で組み込む設計を作成する — 状態: **未着手**

#### T3070.2 [低][実装] 第 1 弾（`gemma` v1 / `starcoder2` / `arcee` / `apertus` / `falcon`）および第 2 弾（ALiBi・レガシー系）実装 — 状態: **未着手**
##### T3070.2.1 [低][実装] `gemma` v1・`starcoder2`・`arcee`・`apertus`・`falcon` の safetensors / GGUF コンバータを実装する — 状態: **未着手**
##### T3070.2.2 [低][実装] ALiBi バイアスおよび `mpt`・`bloom`・`opt`・`baichuan`・`dbrx`・`arctic` のコンバータを実装する — 状態: **未着手**

#### T3070.3 [低][テスト] 補完ファミリー群の合成変換・回帰テスト追加 — 状態: **未着手**
##### T3070.3.1 [低][テスト] 各補完ファミリーの合成 safetensors / GGUF 変換契約テストを追加する — 状態: **未着手**
##### T3070.3.2 [低][テスト] ALiBi・ReLU^2・xIELU の数値精度ユニットテストを追加する — 状態: **未着手**

### T3071 [中][モデル][量子化] 未対応 GGML 量子化型（`TQ1_0` / `TQ2_0` / `Q8_1` / `Q8_K`・`IQ` 系直接実行）対応 — 状態: **未着手**
- 背景: `readers.py` は Prism ML 独自の `PTQ1_0`（type 143）に対応しているが、上流 `llama.cpp` 標準の 3 値量子化 `TQ1_0`（type 34）・`TQ2_0`（type 35）および `Q8_1`（type 9）・`Q8_K`（type 15）が未実装であり、対応 BitNet / 1.58bit GGUF が読み込めない。

#### T3071.1 [中][設計] 上流 `llama.cpp` `TQ1_0` / `TQ2_0` / `Q8_1` / `Q8_K` ブロック構造とデクオンタイズ仕様整理 — 状態: **未着手**
##### T3071.1.1 [中][調査] `llama.cpp` の `block_tq1_0`（256 要素・54B）・`block_tq2_0`（256 要素・66B）・`block_q8_1`・`block_q8_K` のビット配置とスケール規約を検証する — 状態: **未着手**
##### T3071.1.2 [中][設計] `src/python/convert/readers.py` / `superblocks.py` への登録と既存 `Q8_0` / `Q4_0` 再量子化パイプライン接続を設計する — 状態: **未着手**

#### T3071.2 [中][実装] `TQ1_0` / `TQ2_0` / `Q8_1` / `Q8_K` リーダー実装 — 状態: **未着手**
##### T3071.2.1 [中][実装] `TQ1_0`（base-3 アンパック）および `TQ2_0`（2bit 符号付きアンパック）の高速 NumPy デクオンタイザを実装する — 状態: **未着手**
##### T3071.2.2 [中][実装] `Q8_1` / `Q8_K` リーダー実装と未対応 GGML 型検出時の具体的ガイドメッセージ整備を行う — 状態: **未着手**

#### T3071.3 [中][テスト] `TQ1_0` / `TQ2_0` / `Q8_1` / `Q8_K` ビット正確性テスト追加 — 状態: **未着手**
##### T3071.3.1 [中][テスト] `llama.cpp` 参照値と照合する `TQ1_0` / `TQ2_0` / `Q8_1` / `Q8_K` デクオンタイズ単体テストを追加する — 状態: **未着手**
##### T3071.3.2 [中][検証] 実 `BitNet-b1.58-2B-4T`（`TQ1_0` / `TQ2_0` GGUF）の変換・推論動作を確認する — 状態: **未着手**

### T3072 [中][モデル][量子化] 未対応 Safetensors 量子化形式（`NVFP4` / `MXFP4` Safetensors / `bitsandbytes NF4・FP4` / `HQQ` / `EXL2`）対応 — 状態: **未着手**
- 背景: `T956` で FP8・AWQ・GPTQ の safetensors 量子化に対応済みだが、NVIDIA `NVFP4`（Blackwell E2M1 + FP8 スケール）・OpenAI `MXFP4` safetensors（`gpt-oss` 原本）・Hugging Face `bitsandbytes`（4bit NF4 / FP4 + 二重量子化）・`HQQ`・`EXL2` 形式が未対応である。

#### T3072.1 [中][設計] `NVFP4` / `MXFP4` Safetensors / `bitsandbytes` / `HQQ` の `quantization_config` 検出・展開設計 — 状態: **未着手**
##### T3072.1.1 [中][調査] 各量子化形式の `config.json` `quantization_config` スキーマと付属スケール/メタテンソル命名規則を調査する — 状態: **未着手**
##### T3072.1.2 [中][設計] `readers.py` の自動量子化ディスパッチフックへ各形式をストリーミング統合する設計を作成する — 状態: **未着手**

#### T3072.2 [中][実装] `MXFP4` Safetensors・`NVFP4`・`bitsandbytes NF4/FP4`・`HQQ` デクオンタイザ実装 — 状態: **未着手**
##### T3072.2.1 [中][実装] `MXFP4` safetensors（`blocks` + `scales` E8M0）および `NVFP4`（FP4 E2M1 + E4M3 ブロックスケール + テンソルスケール）デクオンタイザを実装する — 状態: **未着手**
##### T3072.2.2 [中][実装] `bitsandbytes`（NF4/FP4 + `absmax` / `quant_state` 二重量子化）および `HQQ` デクオンタイザを実装する — 状態: **未着手**

#### T3072.3 [中][テスト] 次世代 4bit Safetensors 量子化形式の精度・変換契約テスト — 状態: **未着手**
##### T3072.3.1 [中][テスト] `MXFP4` / `NVFP4` / `BNB NF4` / `HQQ` の合成テンソル展開精度テストを追加する — 状態: **未着手**
##### T3072.3.2 [中][テスト] `config.json` からの自動判定と未対応量子化形式への明瞭なエラー通知テストを追加する — 状態: **未着手**

### T3073 [高][マルチモーダル][Vision] 未対応 Vision `mmproj` プロジェクタ群の全面拡張（SigLIP / CLIP / Pixtral / Gemma 3-4 / LFM-VL / Granite Vision / Phi-4 Vision / Llama 4 Vision） — 状態: **未着手**
- 背景: `src/python/engine/mmproj_vision.py` の `SUPPORTED_PROJECTORS` は `qwen3vl_merger` / `qwen35vl_merger` / `qwen4vl_merger` / `qwen4exp_merger` の 4 種（Qwen 系）のみであり、`qwen2_5_vl`・`gemma3` / `gemma4`（SigLIP）・`lfm2_vl` / `lfm3_vl`・`pixtral`（Mistral Small 3.1 / Pixtral）・`granite_vision`・`phi4_vision`・`llava` / `clip`・`internvl`・`llama4` Vision が画像入力未対応である。また `mmproj` の読み込み量子化型も `F32`/`F16`/`BF16`/`Q8_0` のみに限られている。

#### T3073.1 [高][設計] 汎用 Vision Tower / Projector プラグイン基盤と `mmproj` 全量子化型読み込み設計 — 状態: **未着手**
##### T3073.1.1 [高][調査] `llama.cpp` `mtmd`（`clip.projector_type` 一覧：`mlp`・`ldp`・`ldpv2`・`resampler`・`qwen2vl_merger`・`gemma3`・`gemma4`・`pixtral`・`lfm2`・`internvl`・`llama4`・`granite`）のアーキテクチャとテンソル命名を整理する — 状態: **未着手**
##### T3073.1.2 [高][設計] `mmproj_vision.py` を `Qwen3VLVision` 単一クラスから `VisionTower` 共通基底 + プロジェクタレジストリ構成へ拡張し、`Q4_K`/`Q5_K`/`Q6_K` 等の量子化 `mmproj` 読み込みを設計する — 状態: **未着手**

#### T3073.2 [高][実装] 主要 Vision プロジェクタ（Gemma 3/4 SigLIP・LFM2.5/3-VL・Qwen2.5-VL・Pixtral・LLaVA/CLIP・Granite/Phi-4 Vision）実装 — 状態: **未着手**
##### T3073.2.1 [高][実装] Gemma 3 / Gemma 4（SigLIP + avgpool/soft-tokens）・LFM2.5-VL / LFM3-VL・Qwen2.5-VL プロジェクタを実装する — 状態: **未着手**
##### T3073.2.2 [高][実装] Pixtral・LLaVA/CLIP（MLP）・Granite Vision・Phi-4 Vision・InternVL・Llama 4 Vision プロジェクタおよび量子化 `mmproj` 展開を実装する — 状態: **未着手**

#### T3073.3 [高][テスト] マルチプロジェクタ画像入力契約テストとカタログ `mmproj` 紐付け — 状態: **未着手**
##### T3073.3.1 [高][テスト] 各 `clip.projector_type` の合成 `mmproj` GGUF 読み込み〜画像埋め込み生成契約テストを追加する — 状態: **未着手**
##### T3073.3.2 [高][検証] カタログ内 VL / Vision / OCR モデル群の `mmproj` メタデータ紐付けとエンドツーエンド画像推論動作を確認する — 状態: **未着手**

### T3074 [中][マルチモーダル][Audio] 未対応 Audio / Omni エンコーダ＆マルチモーダル音声推論対応（LFM2.5/3-Audio・LFM3-Omni・Qwen2.5-Omni・Ultravox・Phi-4 Audio） — 状態: **未着手**
- 背景: 現行 `engine/audio.py` は Gemma 4 Audio Tower、`engine/asr.py` は Whisper / Moonshine のみに対応しており、カタログ内の `hf-lfm2.5-audio-*`・`hf-lfm3-audio-*`・`hf-lfm3-omni-*`・Qwen2.5-Omni・Ultravox・Phi-4 Multimodal Audio 等の音声入力・音声出力（Omni）推論が未対応である。

#### T3074.1 [中][設計] 汎用 Audio Tower（Conformer / Whisper-Encoder / Mimi Codec）と Omni 音声出力設計 — 状態: **未着手**
##### T3074.1.1 [中][調査] LFM2.5-Audio / LFM3-Audio / LFM3-Omni・Qwen2.5-Omni・Ultravox・Phi-4 Multimodal の音声エンコーダ（Conformer / Whisper / Mimi）とプロジェクタ仕様を調査する — 状態: **未着手**
##### T3074.1.2 [中][設計] `engine/audio.py` の共通音声前処理（16kHz/24kHz Mel・波形フレーム）と Audio Projector レジストリ・Omni デコーダ連携を設計する — 状態: **未着手**

#### T3074.2 [中][実装] LFM-Audio / LFM3-Omni・Ultravox・Qwen2.5-Omni 音声エンコーダ/プロジェクタ実装 — 状態: **未着手**
##### T3074.2.1 [中][実装] Conformer / Whisper ベース音声エンコーダと LFM2.5-Audio / LFM3-Audio / Ultravox / Phi-4 Audio プロジェクタを実装する — 状態: **未着手**
##### T3074.2.2 [中][実装] LFM3-Omni / Qwen2.5-Omni 向け音声トークン出力と `engine/tts.py` ボコーダ連携パイプラインを実装する — 状態: **未着手**

#### T3074.3 [中][テスト] Audio / Omni 音声入力〜テキスト/音声出力 E2E テスト — 状態: **未着手**
##### T3074.3.1 [中][テスト] 合成音声波形（正弦波/無音/短音声）による各 Audio Projector の埋め込み生成契約テストを追加する — 状態: **未着手**
##### T3074.3.2 [中][検証] カタログ内 Audio（6 件）・Omni（7 件）モデルの音声入力推論と UI マイク/ファイル添付連携を確認する — 状態: **未着手**

### T3075 [中][モデル][Encoder] 双方向 Encoder・専用 Embedding / Reranker アーキテクチャ対応（BERT / Nomic-BERT / ModernBERT / XLM-RoBERTa / Qwen3-Reranker・Embedding） — 状態: **未着手**
- 背景: カタログ内に `hf-qwen3-reranker-0.6b-q80` が存在するほか、`engine/embeddings.py` はデコーダモデルの隠れ状態プーリングのみであり、双方向アテンションを用いる専用 Embedding / Reranker モデル（`bert`・`nomic-bert`・`modernbert`・`xlm-roberta`・`bge-m3`・`jina-v3`）および Cross-Encoder リランキング推論 API が未対応である。

#### T3075.1 [中][設計] 双方向アテンション・プーリング（CLS/Mean/Last-Token）・Cross-Encoder スコアリング設計 — 状態: **未着手**
##### T3075.1.1 [中][調査] `bert`・`nomic-bert`（RoPE + SwiGLU）・`modernbert`（局所/大域交互双方向アテンション）・`xlm-roberta` の safetensors / GGUF 仕様を整理する — 状態: **未着手**
##### T3075.1.2 [中][設計] `engine` の因果マスク切替（`is_causal=False`）および `engine/embeddings.py` / `embed_protocol.py` への Reranker スコアリング API を設計する — 状態: **未着手**

#### T3075.2 [中][実装] 双方向 Encoder コンバータ・推論パス・Reranker 推論実装 — 状態: **未着手**
##### T3075.2.1 [中][実装] `bert` / `nomic-bert` / `modernbert` / `xlm-roberta` の safetensors・GGUF コンバータと双方向 forward を実装する — 状態: **未着手**
##### T3075.2.2 [中][実装] `qwen3-reranker`（yes/no ロジットスコア）および Cross-Encoder 分類ヘッドによるリランキング API・RAG 連携を実装する — 状態: **未着手**

#### T3075.3 [中][テスト] Embedding / Reranker 精度検証とカタログ拡充 — 状態: **未着手**
##### T3075.3.1 [中][テスト] 双方向 Encoder の埋め込みコサイン類似度および Reranker 順位一致テストを追加する — 状態: **未着手**
##### T3075.3.2 [中][カタログ] `nomic-embed-text`・`modernbert`・`bge-m3`・`qwen3-embedding` のカタログ追加と `hf-qwen3-reranker-0.6b-q80` の動作検証を行う — 状態: **未着手**

### T3076 [低][モデル][Seq2Seq] 汎用 Encoder-Decoder（T5 / Flan-T5 / mT5 / BART / NLLB / 汎用 Marian）アーキテクチャ拡張 — 状態: **未着手**
- 背景: 現行 Encoder-Decoder は `engine/marian.py`（OPUS-MT 翻訳特化）と `asr.py`（Whisper/Moonshine）に限定されており、T5 / Flan-T5 / mT5（相対位置バケットバイアス）・BART・NLLB-200（多言語翻訳）が未対応である。

#### T3076.1 [低][設計] 汎用 Seq2Seq 基盤と T5 相対位置バイアス・Cross-Attention KV キャッシュ設計 — 状態: **未着手**
##### T3076.1.1 [低][調査] `t5` / `mt5`（相対位置バケット・バイアスなし RMSNorm）・`bart` / `mbart` / `m2m_100`（NLLB）の safetensors / GGUF 仕様を整理する — 状態: **未着手**
##### T3076.1.2 [低][設計] `marian.py` の Cross-Attention KV キャッシュを汎用 `seq2seq` 基盤へ共通化する設計を作成する — 状態: **未着手**

#### T3076.2 [低][実装] T5 / mT5・BART・NLLB コンバータと Encoder-Decoder 推論実装 — 状態: **未着手**
##### T3076.2.1 [低][実装] `t5` / `mt5` の相対位置バケットバイアスおよび safetensors・GGUF コンバータを実装する — 状態: **未着手**
##### T3076.2.2 [低][実装] `bart` / `nllb`（`m2m_100`）のコンバータと多言語言語コード強制デコードを実装する — 状態: **未着手**

#### T3076.3 [低][テスト] Seq2Seq モデル変換・生成検証テスト — 状態: **未着手**
##### T3076.3.1 [低][テスト] 合成 T5 / BART / NLLB モデルのエンコード〜デコード数値一致テストを追加する — 状態: **未着手**
##### T3076.3.2 [低][検証] Flan-T5-Small / NLLB-200-distilled-600M の翻訳・要約動作を確認する — 状態: **未着手**

### T3077 [中][モデル][トークナイザ] 未対応 GGUF プリトークナイザ（`GGUF_PRETOKENIZERS` 網羅拡張）および独自トークナイザ対応 — 状態: **未着手**
- 背景: `src/python/convert/gguf_tokenizer.py` の `GGUF_PRETOKENIZERS` は現在 15 種のみであり、`llama.cpp` が生成する `deepseek-llm`・`deepseek-coder`・`deepseek-v3`・`falcon`・`falcon3`・`mpt`・`starcoder`・`command-r`・`olmo`・`chatglm-bpe`・`exaone`・`baichuan`・`refact`・`superbpe`・`bailingmoe`・`seed-coder`・`hunyuan`・`kimi-k2` 等の `tokenizer.ggml.pre` がすべて `which the engine does not know` で失敗する。

#### T3077.1 [中][調査] `llama.cpp` 全 `tokenizer.ggml.pre` 正規表現パターンと正規化ルール調査 — 状態: **未着手**
##### T3077.1.1 [中][調査] `llama.cpp` `llama-vocab.cpp` に定義された全プリトークナイザ種別の分割正規表現・NFC 正規化・`ignore_merges` フラグを抽出する — 状態: **未着手**
##### T3077.1.2 [中][設計] `src/python/engine/tokenizer.py` および `convert/gguf_tokenizer.py` のプリトークナイザ定義テーブルをデータ駆動で拡張設計する — 状態: **未着手**

#### T3077.2 [中][実装] 未対応 GGUF プリトークナイザ群と SentencePiece / Tiktoken 拡張実装 — 状態: **未着手**
##### T3077.2.1 [中][実装] DeepSeek / Command-R / Falcon / StarCoder / GLM-4 / EXAONE / OLMo / Baichuan / MPT / Hunyuan / Kimi 等のプリトークナイザを実装する — 状態: **未着手**
##### T3077.2.2 [中][実装] SentencePiece 独自正規化（`dummy_prefix`・バイトフォールバック・空白保持）およびカスタム `auto_map` トークナイザの安全フォールバックを実装する — 状態: **未着手**

#### T3077.3 [中][テスト] 全プリトークナイザのトークン ID 一致契約テスト — 状態: **未着手**
##### T3077.3.1 [中][テスト] 各プリトークナイザ種別について日本語・英語・絵文字・コード・連続空白の分割境界テストを追加する — 状態: **未着手**
##### T3077.3.2 [中][テスト] `GGUF_PRETOKENIZERS` とエンジン側プリトークナイザ実装の 1 対 1 整合を保証する契約テストを追加する — 状態: **未着手**

### T3078 [中][性能][WebGPU] CPU フォールバック中および新規追加ファミリーの WebGPU 計算グラフ・シェーダ完全対応 — 状態: **未着手**
- 背景: 新規追加および一部既存ファミリー（RWKV-7・BitNet 3 値・LFM2/LFM3 畳み込み・DeepSeek MLA・MoE ルーティング・Hybrid Mamba2 SSD・双方向 Encoder・Vision ViT）において WebGPU シェーダが未整備だと CPU/WASM フォールバックとなり推論速度が大きく低下する。

#### T3078.1 [中][設計] 未対応アーキテクチャ演算の WGSL シェーダ・パイプラインレイアウト設計 — 状態: **未着手**
##### T3078.1.1 [中][調査] 現行 `gpu_plan.py` / `gpu_shaders.py` / `gpu_layouts.py` で CPU フォールバックとなる演算・ファミリーを一覧化する — 状態: **未着手**
##### T3078.1.2 [中][設計] 1D 畳み込み（LFM/Mamba2）・WKV7（RWKV-7）・MLA 圧縮射影・Sigmoid/TopK MoE・双方向アテンション・ViT パッチ埋め込みの WGSL カーネル仕様を設計する — 状態: **未着手**

#### T3078.2 [中][実装] 未対応演算の WGSL シェーダ実装と `gpu_plan.py` グラフ接続 — 状態: **未着手**
##### T3078.2.1 [中][実装] LFM2/LFM3 畳み込み・MLA・MoE・RWKV-7・BitNet 向け WGSL シェーダとバッファ計画を実装する — 状態: **未着手**
##### T3078.2.2 [中][実装] Hybrid Mamba2 SSD・双方向 Encoder・Vision ViT エンコーダ向け WebGPU 実行パスを実装する — 状態: **未着手**

#### T3078.3 [中][テスト] CPU/WASM 対 WebGPU 数値一致テストと速度回帰検証 — 状態: **未着手**
##### T3078.3.1 [中][テスト] 追加した全 WGSL シェーダの構文検証（`naga`/バリデータ）および CPU 参照値との数値一致テストを追加する — 状態: **未着手**
##### T3078.3.2 [中][検証] 主要ターゲット環境での WebGPU 実行スループット計測とフォールバック発生 0 件を確認する — 状態: **未着手**

## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
