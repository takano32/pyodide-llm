# TASKS

このプロジェクトの作業台帳。ルール・方針・検証手順は [AGENTS.md](AGENTS.md)、台帳運用ルールは [docs/agents/workflow.md](docs/agents/workflow.md)、過去の再開メモと進行ログは [docs/agents/sessions.md](docs/agents/sessions.md)、完了済みタスクは [docs/tasks/README.md](docs/tasks/README.md) にある。

<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->
## 目次（動いているタスク）

済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。

- T716 [運用][遠隔試験] CI（`Deploy to GitHub Pages`・`Browsers`）の失敗 2 件を修正する — 未着手
- T717 [運用][遠隔試験] `tests/types.ts` の `ANY_MOST` を 0 へ引き下げ、CI へ `ruff` / `pyright` を常時組み込む — 未着手
- T718 [運用][遠隔試験] `src/python/`・`scripts/` の `ruff` 潜在バグ（`B023`・`B008`・`SIM115`・`S110`・`I001`・`UP`）を解消しルールを厳格化する — 未着手
- T719 [運用] `src/python/` の `pyright` 抑止ルールを段階的に有効化し、型注釈の穴を埋める — 未着手
- T720 [運用] 残存 JS ファイル（`tests/gpu-check/harness.js` 等）を TypeScript 化し、`tsconfig.sw.json` の `noImplicitAny` を有効化する — 未着手
- T721 [運用] `src/benchmark/` の `innerHTML` と `src/runtime/worker/runtime.ts` の空 `catch {}` を安全な処理へ改める — 未着手
- T722 [運用] `tests/smoke.ts`（1,443行 / 104KB）と残りの 800行 / 50KB 超えテスト群を分割する — 未着手
- T723 [運用] `tests/` 直下に残る 269 ファイル（`*-check.ts` 98本・`page_*` 15本 等）を役割別サブディレクトリへ整理する — 未着手
- T724 [運用] `src/` の non-null assertion（`!` 842箇所）と型キャスト（`as` 310箇所）の上位ファイルを削減する — 未着手
- T725 [文書][運用] `TASKS.md` に残る完了済みシリーズの古い進行メモを `docs/agents/sessions.md` へ移設する — 未着手
- T726 [運用] `package.json` に標準検証スクリプト（`lint`・`test`・`check`）を追加して検証手順を統一する — 未着手
- T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 保留
<!-- 目次ここまで -->

## これからのタスク

### T716 [運用][遠隔試験] CI（`Deploy to GitHub Pages`・`Browsers`）の失敗 2 件を修正する — 状態: 未着手
- 中身: (1) T714 で `navigator.deviceMemory` の `as any` を外したことで `tests/bench/rounds.ts:88` の正規表現チェックが落ち `Deploy to GitHub Pages` が失敗しているため、チェックと `src/page/` 側の参照を整合させる。(2) `Browsers` ワークフロー全 5 OS で失敗している `tests/kernels-in-browser.ts` の `TypeError: k.mul_mat_vec_t2 is not a function` の原因を特定し修正する。

### T717 [運用][遠隔試験] `tests/types.ts` の `ANY_MOST` を 0 へ引き下げ、CI へ `ruff` / `pyright` を常時組み込む — 状態: 未着手
- 中身: T714 で `src/` 内の `any` が 0 箇所になったのに合わせて `tests/types.ts` の `ANY_MOST` を `3` から `0` へ引き下げる。あわせて `.github/workflows/deploy.yml` と `.github/workflows/tests.yml` に `ruff`・`pyright` の導入を追加し、`tests/suite.sh` 経由で CI でも Python の Lint・型検査を常時実行する。

### T718 [運用][遠隔試験] `src/python/`・`scripts/` の `ruff` 潜在バグ（`B023`・`B008`・`SIM115`・`S110`・`I001`・`UP`）を解消しルールを厳格化する — 状態: 未着手
- 中身: `ruff check --select B,BLE,SIM,PERF,PIE,S,UP,I src/python scripts` で検出される 116 件（ループ変数のクロージャ束縛 `B023` 2件・デフォルト引数の関数呼び出し `B008` 7件・`open()` の with 漏れ `SIM115` 1件・`try-except-pass` `S110` 1件・import 整列 `I001`・`UP` 等）を修正し、`pyproject.toml` の有効ルールを広げる。

### T719 [運用] `src/python/` の `pyright` 抑止ルールを段階的に有効化し、型注釈の穴を埋める — 状態: 未着手
- 中身: `pyproject.toml` で暫定的に無効化している `pyright` 検査（`reportAssignmentType`・`reportOptionalOperand`・`reportOptionalContextManager`・`reportOptionalMemberAccess` 等）を `src/python/engine/dtypes.py`・`layouts.py`・`generation.py`・`convert/gguf.py`・`scripts/quantize.py` 等から順に型注釈とガードを補って有効化する。

### T720 [運用] 残存 JS ファイル（`tests/gpu-check/harness.js` 等）を TypeScript 化し、`tsconfig.sw.json` の `noImplicitAny` を有効化する — 状態: 未着手
- 中身: 方針「JavaScript はなるべく使わない」に沿って、`tests/gpu-check/harness.js`（755行 / 59KB）と `tests/gpu-check/no-device/index.js` を `.ts` 化する。あわせて `tsconfig.sw.json` の `"noImplicitAny": false` を外し、`public/coi.js` に JSDoc 型注釈を補って型検査を厳格化する。

### T721 [運用] `src/benchmark/` の `innerHTML` と `src/runtime/worker/runtime.ts` の空 `catch {}` を安全な処理へ改める — 状態: 未着手
- 中身: `src/benchmark/section.ts:34` のテンプレート文字列による `innerHTML` 生成を DOM API へ置き換え、`src/benchmark/run.ts` の `rendered()` 出力の安全性をテストで担保する。また `src/runtime/worker/runtime.ts:164` の空 `catch {}` に意図を明示したエラー処理またはログを加える。

### T722 [運用] `tests/smoke.ts`（1,443行 / 104KB）と残りの 800行 / 50KB 超えテスト群を分割する — 状態: 未着手
- 中身: T712 後に残る 800行または 50KB 超えの大型テストファイル（`tests/smoke.ts` 1,443行、`tests/kernels-in-browser.ts` 1,111行、`tests/gpu-default-check.ts` 970行、`tests/gpu-worker-parts-check.ts` 944行、`tests/gpu-part-check.ts` 933行、`tests/page-parts-check.ts` 930行、`tests/page-27b.ts` 924行、`tests/worker-sink-check.ts` 917行、`tests/worker-conduct-check.ts` 887行、`tests/unit/test_gguf.py` 889行、`tests/gguf_check.py` 804行）を責務単位に分割する。

### T723 [運用] `tests/` 直下に残る 269 ファイル（`*-check.ts` 98本・`page_*` 15本 等）を役割別サブディレクトリへ整理する — 状態: 未着手
- 中身: T705（`tests/unit/`）・T711（`tests/reference/`・`tests/make/`）の続編として、`tests/` 直下に残る `*-check.ts`・`page_*`・補助モジュール群を `tests/checks/`・`tests/page/`・`tests/lib/` 等へ段階的に整理し、`tests/suite.sh`・`tests/tree-check.ts`・各ワークフローのパスを更新する。

### T724 [運用] `src/` の non-null assertion（`!` 842箇所）と型キャスト（`as` 310箇所）の上位ファイルを削減する — 状態: 未着手
- 中身: `tests/types.ts` が報告している `src/` 内の `!`（842箇所）と `as` キャスト（310箇所）をファイル別に集計し、上位のホットスポットから型ガード・narrowing へ置き換えて実行時エラーのリスクを減らす。

### T725 [文書][運用] `TASKS.md` に残る完了済みシリーズの古い進行メモを `docs/agents/sessions.md` へ移設する — 状態: 未着手
- 中身: `TASKS.md` の「これからのタスク」直下（約 45 行）に残っている 2026-09〜10 の完了済みシリーズ（GPU の順番・Bonsai 2・リファクタリング・TypeScript・Saluki）の進行メモを `docs/agents/sessions.md` へ移設し、`TASKS.md` を現行タスクの台帳として簡潔に保つ。

### T726 [運用] `package.json` に標準検証スクリプト（`lint`・`test`・`check`）を追加して検証手順を統一する — 状態: 未着手
- 中身: `package.json` の `scripts` に `lint`（`ruff` + `pyright`）・`test`（`pytest` + `ledger --check`）・`check`（`types` + `lint` + `test`）等の共通入口を追加し、`AGENTS.md` の最小検証コマンドと揃える。


### GPU の順番（2026-09-26、持ち主「細かく T を分けて深く進めようや」）
T146 → T168 → T147 → T148 → T149 → T150 → T151 → T175 → T170 → T152（T171 の設計で）→ T153 → T154 → T155 → T156 → T157。**担当（2026-09-26 の夜、持ち主「146 から 158 まで、元ネタある実装は Opus medium で、レビューは Opus xhigh」）: T146〜T157 と、T158 の点検から採番する直しの実装は、どれも Opus medium が各項の「元ネタ」（公開の最良の実装）から形を取って書く。レビューはどれも Opus xhigh（別の会話、`.claude/agents/shader-reviewer.md` の決まり。元ネタと行ごとに比べ、元ネタがあるのに自前の形なら must-fix）。**シェーダ以外（つなぎ・選び方・バッファ・ベンチの表）は、いつもどおり Opus medium が実装し Opus xhigh がレビューする**（同じ夜、持ち主「シェーダ以外はいつも通り Opus medium で実装して Opus xhigh でレビューだよ」）: T148（端末で測って GPU か CPU を選ぶ仕組み）、T156（変換の結果を GPU へ直接）、T157（ベンチの列の出し方）、ほかのタスクのシェーダでない部分。**元ネタの無いシェーダだけは Fable high が実装する**（同じ夜、持ち主「元ネタなしはやっぱ Fable high 実装…」）: 今の割り当てで当たるのは T155 の 6 ビットの広げ（llama.cpp の Q6_K とは詰め方が違う）。**WebGPU の範囲のレビューは、例外なく全部 Opus xhigh**（同じ夜、持ち主「Fable の実装でもレビューは Opus xhigh でいい」「例外なしで」「WebGPU の範囲すべてね」。違うモデルで見るほうが思い込みを共有しない: docs/notes/review-by-opus.md の懸念 1。T148 も同じで、頼みに「測り方の揺れ・熱・最初のプロンプトの短さで選び違えないか」を書く）。T153・T154 のシェーダは llama.cpp の WebGPU の `add`・`norm`・`gelu`・`rope`（MIT）が元ネタなので Opus medium。1 つのタスクに元ネタの無いシェーダが混ざるときは、そのシェーダだけ Fable high の担当に分ける。** **CPU の側の点検 T158 は T146 と並行に**（点検は Fable の max で始めて表の計測まで進んでいたので、そのまま終える。点検は実装ではない）（別の場所を触る）。**レビューは全部 Opus xhigh**（2026-09-26 の夜、持ち主「すべてのレビュー Opus xhigh でよさそう」。それまではシェーダの設計を変えるもの（T146・T147・T149〜T152）と T148 が Fable の max）。シェーダのレビューは `.claude/agents/shader-reviewer.md` の決まり（上限と比べる: GFLOPS・GB/s と式と覆す条件）で。**シェーダを書くタスク（T147・T149〜T151）の実装は Opus medium で、公開の最良の実装から形を取る**（2026-09-26 の夜、持ち主「既存実装の最高なやつパクらん？」「元ネタあるなら Opus medium でよくねーか？」。それまでは「書き起こしから Fable xhigh」だった）。読む先: llama.cpp の WebGPU バックエンド（`ggml/src/ggml-webgpu/wgsl-shaders/`、MIT。Q8_0 はうちの int8 + グループ 32 とほぼ同じ並び）、ONNX Runtime Web の `MatMulNBits`（MIT。プロンプト用の DP4A の形と生成用の形）、TensorFlow.js の WebGPU の `matmul_packed_webgpu.ts`（Apache-2.0。共有メモリのタイルの古典の形）。融合と GPU の上のサンプリング（T150〜T152）は WebLLM の runtime と llama.cpp の norm・rope・softmax。どれを取ってなぜかを各項に書き、写した行には出どころと著作権表示をコメントで残す（このリポジトリに LICENSE は無い。公開の形は持ち主に）。設計を外す危険（端末での計測の往復が増える）は、形を公開の実装から取ることで小さくする。レビューは別の会話で（決まり 1 のとおり、実装とレビューを同じ会話でしない）。ほかのタスク（T148・T152〜T157 のつなぎの部分）の実装は Opus medium。どれも AGENTS.md の方針 9（既定で GPU、端末で測って遅ければ CPU）の上で、速さは持ち主の端末で測る（CI の SwiftShader は正しさだけ）。

### ベンチの改善の順（2026-09-27）
T175（レビュー中）→ T184 → T185 → T186 → 負けた形を外すか（持ち主の iPhone と PC の数字を見て決める。例: llama.cpp の f16 のタイルは持ち主の Android で 1 トークン約 1 秒）→ 知人の独立した GPU の PC で測ってもらう。

### Bonsai 2 の列（T228〜T234）: Bonsai 2（prism-ml の 3 値の 27B）に対応する — 週明けに着手（2026-09-28、持ち主「緊急対応、新しいモデルに対応して本番更新してほしい」→「分割してタスクに積んでくれ、週明けに対応だ」）
- 出どころ: https://huggingface.co/collections/prism-ml/bonsai-2 。中身は `prism-ml/Ternary-Bonsai-2-27B-gguf`（apache-2.0、base は Qwen/Qwen3.8-27B、sha b072e1d3…）: `Ternary-Bonsai-2-27B-PTQ1_0.gguf`（5.95 GB、1.75 ビット / 重み）・`-PQ2_0.gguf`（7.21 GB、2.13 ビット）・`-F16.gguf`・mmproj（視覚、BF16 と Q8_0）。ほかに `-gguf-dev`（Q2_0、prism の fork が要る）と `-mlx-2bit`。カードの要点: 27.36B（言語 24.35B・64 ブロック、埋め込みと LM head 2.54B、視覚 0.46B）、Qwen3.8 の hybrid attention（約 75% が linear attention）、262K の文脈、埋め込み・attention・MLP・LM head まで全部 3 値、カーネルは Prism ML の llama.cpp の fork（CUDA・Metal）。
- **持ち主の判断（2026-10-01）: 27B まで進める。ほかのモデルにも対応したい**（「なるべく対応するから 27B ももちろん対応したいよ？他にも対応したいな」）。並行に進める組: (a) T230 の残り（3 値の型と PTQ1_0）と T231（3 値のカーネル）、(b) T245（GGUF の値の head の並び）と T247（Qwen3.5 のほかの大きさ）、(c) T246（Ternary Bonsai の 4B・8B）、(d) T237（回した基底）と T238（27B の参照）、(e) T248（足せるモデルの調べ直し）。そのあと T233（27B を一覧に）→ T232（3 値の GPU）→ T234。
- 順（前にやるべきことは採番する、の決まり）: T228 → T229 → T230 → T231 → T232 → T233 → T234。T228 の調べで無理と分かれば、そこで持ち主に判断を仰ぐ。
- **T228 の調べの勧め（2026-10-01、持ち主の判断待ち）: 小さいモデルから。** (1) Ternary-Bonsai-1.7B（PQ2_0 463 MB、形は今ある Qwen3）を、PQ2_0 を int8 に広げる読みと yarn の RoPE で一覧に。(2) T229 を Qwen3.5 0.8B（同じ hybrid attention、Q8_0 の GGUF 812 MB）で通す。(3) T230 の残りと T231 を Ternary-Bonsai の 1.7B〜8B で。(4) 回した基底（Hadamard）と 27B の参照、T233 で 27B。(5) T232 と T234。**前の仕事 4 つに番号を付けた（2026-10-01）**: T235「Ternary-Bonsai-1.7B を一覧に（PQ2_0 → int8 と yarn）」、T236「Qwen3.5 0.8B を一覧に」、T237「回した基底（符号と Walsh–Hadamard 変換）を forward に」、T238「27B の参照」。**勧める順: T235 → T229 → T236 → T230 の残りと T231 → T237 → T238 → T233 → T232 → T234**（27B まで進めるか、小さいモデルを一覧に入れるかは持ち主の判断）。

### リファクタリングの組（T346〜T357、2026-10-09 に採番。持ち主「デザインパターンを活用して抽象化と責務の分割でファイルが扱いやすいサイズになることを重視したい」）
- **ねらい**: 大きいファイルを責務ごとに分け、1 つを読めば 1 つのことが分かる形にする。いまの大きさ（2026-10-09）: `public/shaders.js` 233 KB・4379 行、`public/benchmark/gpu.js` 196 KB、`public/llama2_convert.py` 168 KB、`public/forward.js` 137 KB、`public/gpu.js` 134 KB、`tests/gpu-check.mjs` 127 KB、`src/models.js` 125 KB、`public/llama2_numpy.py` 124 KB、`public/worker.js` 111 KB、`src/pages/index.astro` 75 KB、`kernels/kernel.ts` 68 KB。
- **どの組にも共通の決まり（案。T346 で確定する）**: (1) **動きは 1 つも変えない**: 変換の出力は 1 バイトも変えず `CONVERTER` を上げない、WGSL と `deviceKey()` の入力はバイト単位で同じ（端末の覚えた形を捨てさせない）、カーネルの呼び出しの列は前と同じ、一覧の `MODELS` は前と深く等しい。(2) 分けるだけの回と、形を替える回（パターンの導入）を別のコミットにする。(3) 1 タスク 1 ファイル（とその試験）で、進め方は今までどおり（実装 → CI → レビュー → 本線、直列）。(4) 外から見える名前（`llama2_numpy.Llama`、`shaders.js` の export など）は窓口（Facade）のファイルに残し、試験と道具の import を一度に書き換えない。(5) 目安の大きさは 1 ファイル 50 KB・800 行以下（**持ち主の判断**）。
- **勧める順**（危なさの低い順、GPU は最後）: T346 → T354 → T347 → T348 → T350 → T349 → T356 → T355 → T353 → T351 → T352 → T357。（2026-10-10: T357 は T357.1（T359 の前）と T357.2〜.7（T359 の 3 つ目の子タスクの後）に分けた。）

### TypeScript と抽象化が済んだ後の順（2026-10-09、持ち主との話。持ち主「Saluki よりも優先すべきものはない？きちんと考えてみて」）
- **いまの区切り（2026-10-14、持ち主「スマホのモデルまでで一区切りにしたい」）**: T505（GGUF をそのまま開く）→ スマホで動く小さいモデル（Gemma 3 の T261・T257 → Gemma 4 の T328〜T334、Spark X の T339〜T343）までを 1 つの区切りにする。**区切りに着いたら、積んである文面と方針の判断（T371・T487・T489・T490・T501・T503・T506 など）をまとめて 1 回で出し、端末での確かめを 1 回お願いし、その後の順（MLX・片付け）を選んでもらう。** それまでは、作業を進めるのに要る判断だけを選択肢で聞く。下の「順」は 2026-10-09 の時のもの（(2) と (4) の Saluki は済んだ）。
- **順**: (1) 表示の義務（T278「Built with Llama」・T277 の Bonsai の表示: 文面は持ち主に見せてから）と、CI の見張りと試験の穴（週次の結果を見る仕組み、T266、T315、T360、T358）→ (2) Saluki の読み手だけ（T361・T362: K 量子化と i 量子化が読めると Q4_K_M などの GGUF が `?hf=` で開け、Q8_0 の無い T304 にも道ができる）→ (3) スマホで動く小さいモデル（Gemma 3 の T261 → Gemma 4 の T328〜T333、Spark X の T339〜T343: 的は持ち主の Android）→ (4) Saluki の本体（T363・T364）と MLX（T316〜）。**端末での確認と、その後の docs・gist・ページの「開けるモデル」の文（T234・T309）は、この順の外**（下の 2 行）。
- **なぜ Saluki の本体が後か**: Bonsai 2 27B と同じ席のモデル（パソコンの Chrome か Firefox、16 GB 級、1 tok/s 前後の見込み）で、「27B がブラウザで動く」はもう見せている。規模は大が 2 つぶんで、その大半が 10 種類の型を詰めたまま掛けるカーネル。覆す条件: T361 の調べで思ったより安いと分かったとき、話題のあるうちに出したいと持ち主が言ったとき。
- **文書は端末での確認の後で、順の外**（持ち主「docs や gist のようなものは実装が進むと陳腐化するから、最期がいいのでは？」「端末での確認のあとに docs gist も更新すべきだと思うので、これも順から外すべきでは?」）: 文書には端末の数字が入るので、持ち主が端末で確かめた後に書く。順は「持ち主が居るとき: 端末での確認 → その結果を入れて docs・gist」。実装の順には入れず、実装は待たない。 途中で書くと書き直しが増える。今後のタスクでも、訪問者向けの文書（README・docs・gist・ページの説明の文）はまとめて最後に。例外は、公開している文書に**誤り**（古いのでなく）が見つかったときだけ、その場で直す。
- **端末での確認は順に入れない**（持ち主「端末での確認もわたしがいるタイミングじゃないとできないから、後回しがよくないか？」）: 持ち主が居るときにしかできないので、実装は待たずに進める（AGENTS.md の「持ち主の端末での計測は、実装が全部終わってからまとめて 1 回」のとおり）。見るものは T311 の 1 枚に溜めていき、持ち主が居るときに 1 回で済む手順にしておく。T367 も待たない（Service Worker のうち、ほかのサイトの応答と隔離のヘッダには触らない範囲で、ふつうに出す: 持ち主が承認）。

### 特殊な工夫の洗い出し（2026-10-09、持ち主「ほかにも特殊なテクニックを使っていることがあったらなるべくやめたいんだけど、なにかある？」。**採番はまだ: 持ち主「迷うなあ」**）
- **予定の仕事で消えるもの**: `?v=` を付けて隣を読む決まりと、worker の頭で知らせを溜める仕組みと、worker を文として走らせる試験（T367）。端末の鍵に関数の文を入れている所（T366）。名前の綴りを見る自作の検査 2 つ（T368）。
- **別に手を入れればやめられるもの（候補）**: (a) `src/models/memory.js` の `modelBytes()` が項目の `note`（訪問者向けの文の「int8 N MB」）を読んで大きさを出し、`writesJapanese()` が `note` の「日本語」で言語を決める: 文面を直すと動きが変わる。専用の欄に。(b) 項目の名前の「(thinking)」で `format_check.py` が考える形として扱う: 専用の欄に。(c) 1 つの数を 2 つの言語に書いて試験が正規表現で突き合わせる（`OUTLIER_CHANNELS` と `OUTLIERS_MOST`）、試験がソースを文として読む所（`tests/bench.mjs` が worker.js を）: 片方から作る。(d) `checkpoint_dtype()` がファイルの大きさから dtype を当てる（形式に目印が無い。「見出しは 7 個の int のまま」は持ち主の決め）。(e) 書式の読み手（Jinja の一部、約 640 行）を自前で持つ: 本物の jinja2 にすると依存と読み込みが増える。
- **前提を変えないとやめられないもの**: Service Worker で隔離のヘッダを足す仕組みと初回の再読み込み、モデルを 8 MiB の部品に刻む仕組み（どちらも GitHub Pages の制約: ヘッダを送れるホスティングならまとめて消える。公開先を変える話）。AssemblyScript の出力に動的リンクの印を付けて ctypes で読む所と、64 ビット用にコンパイラの出力を書き換える所（カーネルを C か Rust で書けば標準の道具で済むが、書き直し）。共有メモリの語と `Atomics` で GPU の Worker と話す仕組み（Python が同期でしか待てない）。Pyodide の最新版を実行時に調べる仕組み（方針 2）。

### 「いまのうちに」の回（T369 と T366、2026-10-09、持ち主「いまのうちのタイミングでやる予定にしてほしいな」）
- **考え**: 訪問者はいま少ない（増える可能性はある）。訪問者の端末に 1 回だけ手間がかかる変更（保存した変換の取り直し、GPU の形の測り直し）は、少ないうちにまとめて済ませる。AGENTS.md の「鍵が変わることは止める理由にしない」と同じ考えを、変換器の版（`CONVERTER`）にも当てる。
- **2 つの回**: (1) **GPU の鍵が変わる回 = T366**（鍵を出来上がる WGSL から作る）。**`shaders.js` と `gpu.js` を分ける T351・T352 の前に持ってくる**: 先に鍵が関数の文に依らなくなれば、T351 は「関数の文を 1 字も変えない」に縛られず、古くなったコメント（「forward.js の X」など）も直せる。待っているシェーダの文の直しがあれば同じ回に。(2) **`CONVERTER` を上げる回 = T369**（下）。
- **順（2026-10-09、持ち主が承認「オススメの順番でよい」。上の TypeScript の組の順を、この 2 つの分だけ直したもの）**: T356（進行中）→ T355 → T353 → **T366** → T351 → T352 → T357 → T359 の Python の分 → **T369** → T365 → T367 → T368 → 抽象化の TypeScript の分（`.ts` になったエンジンの層の表）→ Saluki。**（その後: T370（Python と JavaScript の境目を決める調べ）を T365 と同じ時期に足した。そこで出た「Python に移す」タスクは T368 の前に。）**

### TypeScript の組（T365〜T368、2026-10-09 に採番。持ち主「検討した結果を採番してリファクタリングのあとにやるのがよさそうじゃない？」）
- **検討の結論（2026-10-09、持ち主との話）**: 最終形は本物の TypeScript。JSDoc と `// @ts-check` で型検査だけ入れる段は経由しない（あとで書き直す二度手間になる。TypeScript はファイル 1 つずつ入れられるので、慣らしの段は要らない）。**分けるのは「配り方を変える」と「型を付ける」**: 危ないのは前者だけなので、先に JS のまま配り方を変えてブラウザで確かめ、そのあとファイルを 1 つずつ `.ts` にする。
- **なぜやるか**: (1) リファクタリングで、型検査の代わりを 2 つ手で作った（`tests/worker-modules-check.mjs`・`tests/forward-modules-check.mjs`: `state.stoped` や `pool.generationstions` のような綴りの誤りは構文の検査を通る）。(2) 番地が 32 ビットの数か 64 ビットの BigInt かを型で分けられる（T101 の「上の桁が切れた」の類）。(3) ビルドがファイル名にハッシュを付ければ、各ファイルが「自分の URL の検索の部分を付けて隣を読む」`?v=` の決まり（T347〜T350 で毎回の注意点だった）が要らなくなる。(4) ページはもう Astro でビルドしていて、カーネルも `.ts` からコンパイルしている: `public/` に素のまま置いた worker のほうが例外。
- **最終形**: ソースは `.ts`（**型を消せば JS になる書き方だけ**: enum・namespace を使わない。Node 26 がビルド無しで読めるので、試験はソースを直接 import する）。ブラウザ向けは Vite が worker を束ねてハッシュ付きで出す。GPU の端末の鍵は出来上がる WGSL の文から作る。自作の名前の検査 2 つは型検査に置き換えて消す。
- **順（2026-10-09、持ち主が承認「推奨順にしよう」）**: (1) 残りの分割（T356・T355・T353・T351・T352・T357）→ (2) **抽象化のうち Python の分**（T359: アーキテクチャの Strategy、dtype の Registry、`Llama` の土台クラスの見直し。TypeScript が効かない所で、守りの網がいちばん効くうちに）→ (3) TypeScript の組（T365 → T366 → T367 → T368）→ (4) **抽象化のうち TypeScript の分**（その時点では `.ts` になっている `forward/engine` の層をアーキテクチャごとの表に: 1 トークンごとに回る所なので、型に守られて替える。Strategy の口は型（interface）として書く）。Saluki（T361〜T364）はその後。**（2026-10-09 の後の直し: T366 を T351 の前に、T369 を Python の抽象化の後に入れた。上の「いまのうちに」の回の順が新しい。）**

### Saluki の組（T361〜T364、2026-10-09 に採番。持ち主「[Saluki] で対応を採番できないかな？」、https://pc.watch.impress.co.jp/docs/news/2147095.html）
- **モデル**: Underdog Saluki 27B 1.0（`ConwayResearch/Underdog-Saluki-27B-1.0`、リビジョン `1336c0b5d74dfe6ad7f793577092f5effd9f97c6`、apache-2.0、ゲートなし）。Qwen3.8-27B を平均 約 2.3 ビットに量子化した ISTA DASLab の `Qwen3.8-27B-GSQ-RCO-GGUF` に Underdog が手を入れたもの。ファイルは `Underdog-Saluki-27B-1.0-IQ2-mix.gguf` 7,898,369,152 バイトの 1 つ（ほかの 2 つは画像の入力用の `mmproj` で、このページでは使わない）。Bonsai 2 27B と違い、素の llama.cpp で動く。
- **見出しを読んで分かったこと（2026-10-09、頭の 20 MB を Range で）**: アーキテクチャは `qwen35`（64 層・幅 5120・FFN 17408・head 24 / kv 4・4 層に 1 つが attention・値の head 48: **Bonsai 2 27B と同じ形で、回した基底は無い**）。語彙と config は一覧がすでに使っている `Qwen/Qwen3.8-27B` から取れる。**テンソル 851 個の型が 12 種類**: F32 353 個（norm など）、Q8_0 96 個（gate の小さな行列）、そして行列が **Q2_K 46・Q4_K 4・IQ2_XXS 119・IQ2_XS 39・IQ3_XXS 30・IQ1_S 36・IQ3_S 44・IQ2_S 46・IQ4_XS 7・IQ1_M 31**（値の数では IQ2_XXS が 92 億でいちばん多い。埋め込みは IQ1_M、分類器は IQ3_S）。**変換器が読めるのは F32・F16・BF16・Q8_0・PQ2_0・PTQ1_0 だけ**で、この 10 種類はどれも読めない。
- **難しい所（見立て）**: (1) **読み手が 10 種類要る。** K 量子化（Q2_K・Q4_K）は 16 個か 32 個の塊ごとの尺度つきの整数、i 量子化（IQ…）は符号表（256〜2048 語の表）を引く形で、llama.cpp の `ggml-quants.c`（MIT）の表を写すことになる（許諾文を残す。方針 10）。(2) **int8 に広げると載らない。** 27B の int8 は約 27 GB で、ブラウザの 1 ページの上限 16 GiB を越える。Bonsai 2 27B と同じく、**ファイルの詰め方のまま持って（約 7.9 GB）、掛けるときに読む新しい dtype とカーネル**が要る。型が 10 種類あるので、行ごとに int8 と尺度へ広げてから今のカーネルに渡す形にするか、型ごとのカーネルにするかを測って決める。(3) **原本との突き合わせができない。** 重みは原本の単純な量子化ではない（GSQ-RCO と Underdog の手入れ）ので、`gguf_check.py tensors` の線には入らない見込み（Bonsai と同じく `rebuilt: true`）。参照は素の llama.cpp の logits にする。(4) 速さは Bonsai 2 27B（本番で 1.1〜2.2 tok/s）より遅い見込み（符号表を引く分。未計測）。
- **勧める順**: T361 → T362 → T363 → T364。**リファクタリングの組（T346〜T357・T359）が済んでから**（変換器とエンジンの形を替えている最中に dtype を足すと両方が難しくなる）。T361 の調べだけは先にやってもぶつからない。規模は全部で 大が 2 つぶんほど。**副産物**: K 量子化と i 量子化が読めれば、Q4_K_M などの広く配られている GGUF が `?hf=` で開ける道ができる（載る大きさのものに限る）。

## 候補（採否未定）

2026-09-19 に Fable が提案したもの。持ち主が 1 つずつ採用か却下かを決める。採用したら「これからのタスク」へ移し、却下したら理由を添えて「やらないと決めたこと」へ移す。番号はどちらの場合もそのまま。並びは提案時の費用対効果の順。

## 保留

### T104 [性能][CPU] WebAssembly の FP16（f16x8）で活性値を半精度にする — 状態: **保留（2026-09-25、持ち主の判断）**
- 中身: 半精度の SIMD 命令で、活性値や float16 の重みを広げずに計算する。
- 保留の理由: 提案は実験段階で、既定で使えるブラウザが無い。効くのは活性値の帯域（重みに比べて小さい）と float16 の原本で、見込みは小さい。
- 再開の条件: 主要ブラウザで既定で使えるようになったとき。


## やらないと決めたこと

一覧は [docs/tasks/wont-do.md](docs/tasks/wont-do.md) に移動済み。
