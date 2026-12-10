# やらないと決めたこと

[TASKS.md](../../TASKS.md) から切り出した、却下・見送り・保留の項目一覧（再提案を防ぐための参照用）。

## 却下した項目・方針

- **T131 BOS と先頭空白を tokenizer 設定に厳密一致させる** — 2026-09-26 却下。BOS 有無の perplexity 差は ±3% 以内（良くなる向きは文章で逆転）で効果が見えず、直すと保存済み全モデルの再変換（7B は約 30 分）になる。再検討条件: BOS やダミー空白で出力が目に見えて壊れるモデルが出たとき（効く項目は T138）。
- **JS + WASM 版のエンジン** — 別プロジェクトの範囲のため対象外。
- **WebGL（WebGPU は T94 へ移行）** — WebGL はシェーダの整数演算と読み戻しが不向きなため却下。WebGPU は 1.5B 以上が入ったことで再検討条件を満たし T94 に移行済み。
- **T51 マルチスレッド（番号は欠番、T93 で再検討）** — 2026-09-19 却下。実測では約 2 倍まで伸びるが、GitHub Pages が COOP/COEP 非対応（`SharedArrayBuffer` 不可）かつ Pyodide がシングルスレッドビルドのため見送り（回避策は T93 で検討）。
- **Pyodide のバージョン固定やフォールバック連鎖** — 実行時に最新の Pyodide を解決する方針に反するため却下。
- **「MobileLLM」への改名** — Meta の既存モデル名と衝突するため却下。
- **T49 プロンプトの一括処理（prefill バッチ化）** — 2026-09-19 却下。デモ入力は数トークン（初回トークンまで 0.03〜0.05 秒）で効果が見えない。長い入力や会話履歴が増えたら再検討。
- **T50 オフライン対応（PWA）** — 2026-09-19 却下。古い `worker.js` キャッシュによる 404 事故の前例があり、Service Worker は同様の事故を招きやすく「Pyodide 最新を実行時解決」方針とも噛み合わない。
- **T46 会話の継続（複数ターン KV キャッシュ・リセット等）** — 2026-09-19 却下。「WASM Python でどこまでできるかを測る」実験の範囲外で、小型モデルではチャットボット評価の土俵に乗っても得がない（1 ターン限定のチャットテンプレートのみ T60 に分離）。

## 見送り・保留（実機確認待ち・後回し）

- **T506 WebKit 27.2 で 4 GB 超モデルが黙って止まる** — 調査完了・製品変更は見送り（実機 Safari の確認待ち）。原因は WebKit の `MemoryPressureHandler::shrinkOrDie()`（16 GB 以下端末で 1 タブ 8 GB 超、16 GB 超で 16 GB 超を強制終了し Playwright は `crash` を出さない）。試験側（`tests/e2e.mjs` の無応答打ち切り・`tests/wide-in-browser.mjs`）のみ修正済み。
- **T549 WebGPU プロンプト行列積に subgroup matrix を追加** — 候補のまま見送り。Chrome の `chromium-experimental-subgroup-matrix` がフラグなしで一般提供されているか・実機 Android（Arm Valhall）で使えるか未確認で、フラグ裏のみなら訪問者に効かないため採らない。
- **T550 int6 重みを GPU に詰めたまま置く（GPU のみ配置）** — 候補のまま見送り。対象が `deviceMemory < 8` の Chromium での 2B〜3B 級に限られ（64-bit メモリ環境は int8、Safari は `deviceMemory` 非公開で対象外）、恩恵端末が少ない。
- **T551 1 submit のステップ数とプロンプトブロック大きさを端末計測で選択** — 2026-12-10 見送り確定（`T876.2.1`）。iPhone Safari 実機計測で dispatch 増分費用がほぼ 0（`+2` dispatch で `+0.03 ms`）・Bridge 往復 `0.615 ms`（`GPU_TOKENS=4` で `0.15 ms/tok` = 16 層 `51.1 ms` の `0.3%`）と確認され、`GPU_TOKENS=4` / `GPU_BLOCK=64` 固定を維持する。
- **T566 状態を持つ層の GPU→CPU 読み戻しを必要なときだけにする** — 2026-12-10 見送り確定（`T876.2.1`）。iPhone Safari 実機（Apple Silicon ユニファイドメモリ・帯域 `21.4〜32.8 GB/s`）では 20 MiB 読み戻しが 4 ステップ毎でも `0.15〜0.23 ms/tok`（デコード費用の `0.5%` 未満）であり、状態整合の複雑化に見合わない。
- **T578 Q4_K プロンプトのタイルの高速化** — 2026-12-10 見送り確定（`T876.2.2`）。iPhone Safari（`subgroups: none`）では全タイル系シェーダ（`0.075×`〜`0.54×`）および `batched`（`0.71×`）がいずれも 4 スレッド CPU（`2.45 ms/tok`）を下回り、方針 9 で CPU prefill が選ばれるため見送り。
- **T579 Q4_K 答えステップの高速化とコンパイル数削減** — T579.1（使うパイプラインだけ生成）は完了。T579.2（Q4_K ステップの ggml-webgpu 流への組み直し）は 2026-12-10 見送り確定（`T876.2.2`）。iPhone Safari は `subgroups: none` のため subgroup 削減型への組み直しが活かせず、現行 `DP4A` int8（`21.4 GB/s`）と `MXFP4`（CPU 比 `1.71×`）で十分な実機性能を得ている（`subgroups` がモバイル主要ブラウザで標準化された際に再検討）。
- **T585 bun の未対応を上流（oven-sh/bun）に PR で出す** — 保留。手元ビルドは clang LLVM 22 と rustc LLVM 23 の不一致で断念（LLVM 23 は未導入）。`file:` URL クエリ違い動的 import は oven-sh/bun#46900 で起票済み；残る候補は WASM `memory.grow` 約 1 秒の最小再現＋issue 下書きのみ（`stripTypeScriptTypes`・`onmessage`・64-bit 共有メモリは既報のため出さない）。
- **T615 Mamba2 の層（PLaMo 2・Nemotron-Nano-9B-v2-Japanese）** — 後回し・保留。大規模な新状態層の追加が必要で、PLaMo 2 Translate には T614 のトークナイザも要るため優先順の後ろに置いた。
- **T664 plamo-translate-desktop からの取り込み洗い出し（T665〜T672）** — 調査完了・実装は後回し（2026-11-13 持ち主判断）。デスクトップアプリ・拡張・PDF・一覧自動更新は取り込まない方針で確定し、採用候補は T665・T666・T667・T668・T669・T670・T671・T672 に分割済み（詳細: `docs/notes/t664-plamo-translate-desktop-2026-11-13.md`）。
- **T687 arm64 Firefox 向けの 3 値ルックアップ表形式（`tl`）** — 後回し・保留（T288 (2)）。BitNet 流 `tl` 形式は Neoverse-N2 Firefox で 1.81 倍だが arm64 V8 では 0.94〜1.01 倍で、ファイル形式・`CONVERTER`・保存・GPU 転送・埋め込み読み込みに広く影響する大規模変更。
- **T691 27B と 3 値モデルのメモリ警告文面の残り** — 一部反映後に保留（T289 の残り）。設定欄ヒントのみ反映済み；4 GB 端末での Ternary Bonsai 4B、8 GB 端末での Saluki 27B、約 8,000 MB 表示と note「16 GB」の食い違いは `models-check` と連動するため持ち主の閾値判断待ち。
- **T880 Speculative Decoding（`engine/speculative.py`）のブラウザ統合** — 2026-12-08 検証完了・見送り。ドラフト＋ターゲット同時保持メモリは Qwen2.5 0.5B＋3B で 3,868 MB（+15.9%）、Qwen3 0.6B＋4B で 4,931 MB（+14.9%）、Llama 3.2 1B＋3B で 4,768 MB（+38.9%）と大きく、現行 `forward.ts`／`gpu/block.ts` はバッチ全位置ロジット（`forward_many_logits`）未対応のため逐次検証フォールバックとなり 1.0x 未満に悪化する（仮に一括ロジット検証を実装しても k=4・draft/target 速度比 5x で α=0.50 時 0.78x、α=0.70 時 1.23x、α=0.85 時 1.67x）。単体モジュール `engine/speculative.py` は維持し、`T911`（2026-12-10）で `forward_many_logits` と `k=4` 一括検証プロトタイプを実装して再評価した（Qwen2.5 0.5B+3B: `α=0.50` 0.99x / `α=0.70` 1.42x / `α=0.85` 1.90x、Qwen3 0.6B+4B: 1.03x / 1.48x / 1.98x、Llama 3.2 1B+3B: 0.75x / 1.08x / 1.44x）。一括検証により高受理率帯では最大 1.98x の高速化が確認できたが、2 モデル同時保持（`3.87〜4.93 GB`・`+14.9〜38.9%`）はモバイルおよび一般ブラウザタブ上限を圧迫するため、標準 UI への常時統合は引き続き見送り、高 RAM 環境・評価用途の基盤（`forward_many_logits` + `engine/speculative.py`）として維持する。
- **T881 音声合成（`engine/tts.py`）・画像生成（`engine/image_gen.py`）のブラウザ出力連携** — 2026-12-08 評価完了・見送り。TTS（OuteTTS 500M/1B＋WavTokenizer 約 220 MB）は別コーデック重み取得と専用プロンプト形式を要し、画像生成（Janus-Pro-1B 等）は 576 トークン × CFG 2 倍（1,152 ステップ）＋純 NumPy VQ-16 Conv2D デコードでブラウザ体感速度が実用に達しない。単体モジュールは維持し、WebGPU Conv1D/Conv2D オフロードが整った段階で再検討する。
