# Notes（調査・設計・レビュー・手順の細部）

`docs/notes/` 配下の内部ドキュメント一覧（[docs/README.md](../README.md)・[docs/agents/README.md](../agents/README.md) から参照）。

## 蒸留アーカイブ（`archive/`）

- [archive/README.md](archive/README.md) — T727（2026-12-01）で `docs/agents/` から退避した過去ログ・経緯・詳細の原文一式

## 物を足す手順の細部（`adding/`）

- [adding/architecture.md](adding/architecture.md) — アーキテクチャを足す（`LAYOUTS`）
- [adding/dtype.md](adding/dtype.md) — dtype（詰め方）を足す
- [adding/failures.md](adding/failures.md) — 失敗の種類・GPU の訳・黙った catch・後から取るファイル
- [adding/family.md](adding/family.md) — 家族（config.json の `model_type`）を足す（変換器）
- [adding/file-format.md](adding/file-format.md) — ファイルの形式を変える・行を足す
- [adding/gguf-sources-tokenizers.md](adding/gguf-sources-tokenizers.md) — GGUF の型・取り込み元の種類・トークナイザの候補を足す
- [adding/kernel.md](adding/kernel.md) — カーネル・仕事の種類を足す
- [adding/layer-kind.md](adding/layer-kind.md) — 層の種類（状態を持つ層）を足す
- [adding/messages-plan-keys.md](adding/messages-plan-keys.md) — worker の知らせ・計画の鍵・GPU の計画の鍵を足す
- [adding/models-list.md](adding/models-list.md) — モデルを一覧に足す（`src/models/`）
- [adding/runtime-python-page-parts.md](adding/runtime-python-page-parts.md) — 実行時のファイル・Python の部品・ページの部品を足す
- [adding/sampling.md](adding/sampling.md) — 標本抽出の規則を足す
- [adding/shaders.md](adding/shaders.md) — エンジンのシェーダを足す・ステップの行列に詰め方を足す
- [adding/test-fixtures.md](adding/test-fixtures.md) — 試験の作り物・偽物・道具を足す

## 分かったことの細部（`learned/`）

- [learned/benchmark.md](learned/benchmark.md) — `/benchmark/`
- [learned/cpu-kernels.md](learned/cpu-kernels.md) — CPU のカーネル
- [learned/design.md](learned/design.md) — 設計の決まりの細部
- [learned/foundation.md](learned/foundation.md) — 土台
- [learned/hf-and-conversion.md](learned/hf-and-conversion.md) — HF からの取得と変換
- [learned/models.md](learned/models.md) — 足したモデルと、そのとき分かったこと
- [learned/threads-and-memory.md](learned/threads-and-memory.md) — スレッドとメモリ
- [learned/tokenizers.md](learned/tokenizers.md) — トークナイザ
- [learned/webgpu.md](learned/webgpu.md) — WebGPU

## 調査・設計・レビュー・運用メモ

- [chatux-server-llm-2026-10-15.md](chatux-server-llm-2026-10-15.md) — T516 chatux-server-llm から取り込める設計を見る（2026-10-15）
- [dev-setup.md](dev-setup.md) — 開発機の用意
- [layout.md](layout.md) — 現在の構成: 製品
- [owner-decisions-2026-11-26.md](owner-decisions-2026-11-26.md) — 持ち主の決め（2026-11-26、選択肢で）
- [owner-devices-2026-11-21.md](owner-devices-2026-11-21.md) — 持ち主の端末でまとめて見る手順（2026-11-21、T311）
- [owner-instructions-history.md](owner-instructions-history.md) — 持ち主の指示の全文と、終わった決まり
- [owner-texts-2026-11-26.md](owner-texts-2026-11-26.md) — 持ち主に決めてもらう文面（2026-11-26）
- [pitfalls.md](pitfalls.md) — 落とし穴の細部
- [review-by-opus.md](review-by-opus.md) — レビューを Fable から Opus xhigh に替えるときの懸念と、うまくいかせる決まり
- [t121-t122-multimodal-feasibility-2026-11-29.md](t121-t122-multimodal-feasibility-2026-11-29.md) — T121・T122: 自己回帰型画像生成・言語モデル型 TTS の実現可能性判定（2026-11-29）
- [t158-cpu-audit-2026-09-27.md](t158-cpu-audit-2026-09-27.md) — T158 の表: CPU の速さに効く所を端末の上限と比べる（2026-09-26〜27、Fable の perf-auditor）
- [t228-bonsai-2-2026-10-01.md](t228-bonsai-2-2026-10-01.md) — T228 Bonsai 2 と Qwen3.8 の形の調べ（2026-10-01、Opus medium）
- [t234-bonsai-results-2026-11-21.md](t234-bonsai-results-2026-11-21.md) — T234: Bonsai 2 の結果のまとめ（2026-11-21、Opus medium）
- [t248-survey-2026-10-01.md](t248-survey-2026-10-01.md) — T248 足せるモデルの調べ直し（2026-10-01、Opus medium）
- [t257-spelled-bpe-2026-10-14.md](t257-spelled-bpe-2026-10-14.md) — T257: tokenizer.json の sentencepiece 流の BPE を読む（2026-10-14）
- [t258-phi-2026-11-12.md](t258-phi-2026-11-12.md) — T258: Phi-3 mini と Phi-4 mini（Microsoft、model_type `phi3`）（2026-11-12）
- [t259-deepseek-yarn-2026-11-20.md](t259-deepseek-yarn-2026-11-20.md) — T259: DeepSeek-R1-0528-Qwen3-8B の yarn の `attn_factor` をどう読むか（2026-11-20）
- [t261-gemma3-2026-10-14.md](t261-gemma3-2026-10-14.md) — T261: Gemma 3 の 270M と 1B（2026-10-14）
- [t283-bitnet-2026-11-12.md](t283-bitnet-2026-11-12.md) — T283: BitNet b1.58（Microsoft の 3 値のモデル）（2026-11-12）
- [t331-gemma4-2026-10-15.md](t331-gemma4-2026-10-15.md) — T331・T330・T329: Gemma 4（E2B・E4B）の言語モデル（2026-10-15）
- [t339-spark-x-2026-10-15.md](t339-spark-x-2026-10-15.md) — T339: Spark-X2.5（2026-10-15）
- [t361-saluki-2026-10-13.md](t361-saluki-2026-10-13.md) — T361 Underdog Saluki 27B を動かすための調べ（2026-10-13、Opus medium）
- [t363.1-saluki-kernel-forms-2026-10-13.md](t363.1-saluki-kernel-forms-2026-10-13.md) — T363.1 Saluki の塊に掛けるカーネルの形を測って決める（2026-10-13、Opus medium）
- [t364-saluki-2026-10-13.md](t364-saluki-2026-10-13.md) — T364.1・T364.2: Underdog Saluki 27B の実物を CI で動かした記録と、T364.3（項目）の材料
- [t365-build-2026-10-10.md](t365-build-2026-10-10.md) — T365: ビルドに載せる形と TypeScript の決まり（設計、2026-10-10）
- [t370-boundary-2026-10-10.md](t370-boundary-2026-10-10.md) — T370: Python と JavaScript の境目（設計、2026-10-10）
- [t376-design-2026-10-10.md](t376-design-2026-10-10.md) — T376: 抽象化の全体の設計（調べの報告、2026-10-10）
- [t504-llama-cpp-gaps-2026-10-13.md](t504-llama-cpp-gaps-2026-10-13.md) — T504: llama.cpp ができて、ここがまだできないこと（2026-10-13）
- [t505-gguf-alone-2026-10-13.md](t505-gguf-alone-2026-10-13.md) — T505.1・T505.2: GGUF をそのまま開くための読み手と、外した断り（2026-10-13）
- [t505.4-gguf-blocks-2026-11-27.md](t505.4-gguf-blocks-2026-11-27.md) — T505.4: int8 に広げると入らない GGUF を塊のまま開く（2026-11-27）
- [t511-phone-models-2026-10-15.md](t511-phone-models-2026-10-15.md) — T511 スマホのユーザ向けに一覧を見直す（小さい ELYZA を含む）（2026-10-15）
- [t511.5-small-models-2026-10-15.md](t511.5-small-models-2026-10-15.md) — T511.5 スマホに入る小さいモデルを同じ物差しで並べる（2026-10-15）
- [t513-quant-combos-2026-10-15.md](t513-quant-combos-2026-10-15.md) — T513 スマホの大きさのモデルを int8・6 ビット・llama.cpp の塊のままで並べる（2026-10-15）
- [t517-line-models-2026-10-15.md](t517-line-models-2026-10-15.md) — T517: LINE（LY）の日本語のモデルの洗い出し（2026-10-15）
- [t519-wllama-2026-10-15.md](t519-wllama-2026-10-15.md) — T519 wllama から取り込める設計を見る（2026-10-15）
- [t519-wllama-2026-11-20.md](t519-wllama-2026-11-20.md) — T519 wllama との速さの比べ（2026-11-20）
- [t520-thinking-budget-2026-10-16.md](t520-thinking-budget-2026-10-16.md) — T520: 考える形の考えの長さと、考えの上限（2026-10-16）
- [t523-maker-names-2026-10-15.md](t523-maker-names-2026-10-15.md) — T523 一覧のモデルの名前に作り手を入れる（2026-10-15）
- [t531-ssig33-fork-2026-10-15.md](t531-ssig33-fork-2026-10-15.md) — T531: ssig33 さんのフォークから取り込めるもの（2026-10-15）
- [t535-maker-names-advice-2026-10-15.md](t535-maker-names-advice-2026-10-15.md) — T535 一覧のモデルの名前の頭の「作り手」の書き方（勧め、2026-10-15、Fable max）
- [t537-note-languages-2026-10-15.md](t537-note-languages-2026-10-15.md) — T537 note の言語の語とモデルのカード（2026-10-15）
- [t539-japanese-notes-2026-10-15.md](t539-japanese-notes-2026-10-15.md) — T539 日本語で答えたモデルの note に「日本語」（2026-10-15）
- [t545-webgpu-candidates-2026-10-16.md](t545-webgpu-candidates-2026-10-16.md) — T545: WebGPU でまだできることの洗い出し（2026-10-16）
- [t552-naidan-2026-10-16.md](t552-naidan-2026-10-16.md) — T552 naidan から取り込めるものを見る（2026-10-16）
- [t584-bun-2026-10-25.md](t584-bun-2026-10-25.md) — T584・T585: 道具を bun でも回す、と bun の手元のビルド（2026-10-25）
- [t591-japanese-models-2026-10-30.md](t591-japanese-models-2026-10-30.md) — T591 有名で動かせる日本語モデルの調べ（2026-10-30）
- [t628-survey-2026-10-31.md](t628-survey-2026-10-31.md) — T628 調べ: 製品の TypeScript のうち Python に移せる所（2026-10-31、読むだけ）
- [t638.1-review-engine-2026-11-04.md](t638.1-review-engine-2026-11-04.md) — T638.1 レビュー: Python のエンジン（`src/python/engine/` と窓口 `llama2_numpy.py`）
- [t638.2-review-converter-2026-11-04.md](t638.2-review-converter-2026-11-04.md) — T638.2 変換器のレビュー（本線 d203f0de、2026-11-04、Fable 5.1 max）
- [t638.3-review-worker-forward-2026-11-04.md](t638.3-review-worker-forward-2026-11-04.md) — T638.3 リファクタリングの前のレビュー: worker と CPU の forward
- [t638.4-review-gpu-2026-11-04.md](t638.4-review-gpu-2026-11-04.md) — T638.4 リファクタリングの前のレビュー: GPU の Worker とシェーダ
- [t638.5-review-bench-2026-11-04.md](t638.5-review-bench-2026-11-04.md) — T638.5 の一部: `/benchmark/` の計測ページのレビュー（Fable 5.1 max、2026-11-04、本線 d203f0de）
- [t638.5-review-models-2026-11-04.md](t638.5-review-models-2026-11-04.md) — T638.5 の一部: モデルの一覧のレビュー（本線 d203f0de、2026-11-04）
- [t638.5-review-page-2026-11-04.md](t638.5-review-page-2026-11-04.md) — T638.5 リファクタリングの前のレビュー: ページ・/benchmark/・モデル一覧（本線 d203f0de、2026-11-04、Fable max）
- [t638.6-review-kernels-2026-11-04.md](t638.6-review-kernels-2026-11-04.md) — T638.6 リファクタリングの前のレビュー: カーネル（2026-11-04、Fable 5.1 max）
- [t644.9-kernels-measured-2026-09-19.md](t644.9-kernels-measured-2026-09-19.md) — The kernels measured on 2026-09-19 and after (moved out of kernels/README.md by T644.9)
- [t647-commit-map-2026-11-05.txt](t647-commit-map-2026-11-05.txt)
- [t648-firefox-translations-engines-2026-11-05.md](t648-firefox-translations-engines-2026-11-05.md) — T648: Firefox Translations の推論の手順と、pyodide-llm に載せる道筋
- [t648-firefox-translations-format-2026-11-05.md](t648-firefox-translations-format-2026-11-05.md) — T648: Firefox Translations の日英モデルの形（ファイルから読んだもの）
- [t664-plamo-translate-desktop-2026-11-13.md](t664-plamo-translate-desktop-2026-11-13.md) — T664: plamo-translate-desktop から取り込めるもの（2026-11-13）
- [t81-survey-2026-09-26.md](t81-survey-2026-09-26.md) — T81 調査の報告（2026-09-26、Opus）
- [tests-and-tools.md](tests-and-tools.md) — 現在の構成: 試験と道具
- [t83-gist-draft-2026-11-30.md](t83-gist-draft-2026-11-30.md) — T83 Gist 公開用ドラフトメモ
