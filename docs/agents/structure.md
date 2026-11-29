# 現在の構成

[AGENTS.md](../../AGENTS.md) から切り出した詳細。

場所の決まり: Python のソースは `src/python/`、実行時の TypeScript（worker・forward・GPU・シェーダ・ベンチの Worker）は `src/runtime/`（束ねられる）、ページのスクリプトは `src/page/`・`src/benchmark/`、作る物（カーネルと Python の zip）は `src/runtime/built/`（`.gitignore`）、`public/` はそのまま配る物（`coi.js`・`coi-test/`・`models/`）だけ。窓口（`llama2_numpy.py`・`llama2_convert.py`・`worker.ts`・`forward.ts`・`shaders.ts`・`gpu.ts`・`benchmark/gpu.ts`・`src/models.ts`・`src/bench.ts`）は部品を読み込んで名前を出すだけで、中身は隣のフォルダにある。**道具は場所を書かず `tests/tree.ts`・`tests/tree.py` に聞く**。

### 製品

1 行 1 つの役割。部品の一覧と中身の細部は [docs/notes/layout.md](../notes/layout.md)（表の全文）。

| ファイル | 役割 |
|---|---|
| `src/python/llama2_numpy.py` と `src/python/engine/` | 推論エンジン（NumPy の参照と、ページの forward への橋）。窓口は外が読む名前だけを出す。llama2.c の legacy 形式（7 個の int の見出し + テンソル）を読む。dtype は float32・float16・int8・int6・ternary・binary。部品は下から `proxy`・`packing`・`dtypes`・`layout`・`tokenizer`・`layers`・`kernels`・`checkpoint`・`tensors`・`sampler`・`plan`・`external`・`generation`・`model`、PLaMo 3 Translate の依頼を組む `pfml`（まだ誰も読まない） |
| `src/python/engine/marian.py`・`translation.py`・`translating.py` | Firefox Translations（Marian）の読み手 / 翻訳を NumPy とカーネルで（fxtranslate と同じ数をビット単位で） / ページの worker が持つ形（`Translation`） |
| `src/python/llama2_convert.py` と `src/python/convert/` | HF のチェックポイント → legacy 形式と tokenizer.bin（ビルドとブラウザの両方）。部品は `checkpoint`（`Writer`）・`template`・`readers`（`SOURCES`）・`superblocks`・`grids`・`sources`・`config`・`plan`・`families/`（`FAMILIES`）・`stream`・`gguf`・`tokenizer`・`vocabulary`・`beginning`・`conversion`・`conduct`（変換の段取りのジェネレータ）。**窓口に書いた値は部品に届かない**（試験が差し替える `KV_START`・`Tokenizer` は `engine.model` に書く） |
| `python_archive.py` | Pyodide に置く Python を zip 2 つに（`engine.zip`・`converter.zip`。同じソースからは同じバイト） |
| `convert_hf.py`・`quantize.py`・`fetch_translations.py`・`Makefile` | ビルドの入口。`make models`・`make kernels`・`make python`・`make run`。モデルを作り直す依存は `MODEL_PYTHON` |
| `kernels/` | WASM SIMD カーネル（AssemblyScript）。`blocks.ts`・`blocks_relaxed.ts` は別のモジュール（llama.cpp の塊）。制約と実測は `kernels/README.md` |
| `src/runtime/worker.ts` と `worker/` | モデルの Web Worker。持ち主の `runtime.ts`（Pyodide・カーネル・forward・URL の旗・WebGPU）・`request.ts`・`loaded.ts`・`pool.ts`・`alone.ts`・`weights.ts` と、`pyodide.ts`・`sources.ts`（llama2.c のチェックポイントの取り込み元の表 `SOURCES`）・`ranges.ts`（HF の Range）・`conduct.ts`（段取りに答える輪と答え手）・`convert.ts`・`load.ts`・`translate.ts`・`timing.ts`・`clock.ts`・`outdated.ts` |
| `src/runtime/forward.ts` と `forward/` | 1 トークンの forward（JavaScript が自前の `WebAssembly.Memory` の上でカーネルを呼ぶ）。`engine.ts`（`createForward()`）・`tensors.ts`・`blocks.ts`・`pairs.ts`・`staging.ts`・層の種類の表 `kinds.ts`（`LAYER_KINDS`）と `attention.ts`・`linear.ts`・`convolution.ts`・`ffn.ts`・`cache.ts`（KV）・`perlayer.ts`・`control.ts`・`threads.ts`・`gpufit.ts`・`gpuside.ts`・`choice.ts`・`paths.ts`・`sizes.ts`・`architectures.ts`・`memory.ts`（`footprint()`）・`alone.ts`・`reasons.ts` |
| `src/runtime/jobs.ts`・`helper.ts` | 制御領域の語・`ADDRESSES`・`WORK`・`PACKED`・`runner()` / ソフトウェアスレッド |
| `src/runtime/gpu.ts` と `gpu/` | モデルのページの GPU の Worker。`device.ts`・`weights.ts`・`forms.ts`・`block.ts`（プロンプトのブロック）・`tokenattention.ts`・`tokens.ts`・`tokenforms.ts`（生成のステップ）・`reference.ts`（読み込みの検査の JavaScript の参照: 装置を触らない）・`requests.ts`・`start.ts`、層の種類の表 `kinds.ts`（`GPU_KINDS`）、詰め方ごとの行の形の表 `packings.ts`（`PACKINGS`）、活性化ごとの表を引く `activations.ts`（`gatedBy()`） |
| `src/runtime/shaders.ts` と `shaders/` | WGSL。エンジンの `common`・`prompt`・`superblocks`・`steps`・`attention`（attention の検査の作り物と JavaScript の答えも）・`fused`・`run`・`sample`・`rotate`、目録 `engine.ts`（`ENGINE_SHADERS`・`TERNARY_SHADERS`・`ENGINE`）、端末の鍵 `key.ts`、ベンチだけの `bench`・`matvec`・`stages`、CPU の標本抽出の模型 `likecpu.ts`、float16 の読み書き `halves.ts`（GPU の Worker とシェーダの部品はこれだけを読む） |
| `src/runtime/contracts/` | 境目の型だけ: `plan.ts`・`messages.ts`・`gpu/protocol.ts`・`form.ts`・`conduct.ts`・`python.ts`・`benchmark.ts` |
| `src/runtime/failure.ts`・`updated.ts`・`built.ts`・`kept.ts` | 失敗の運び方 / 「サイトが更新された」の判定と文 / 作る物の表 `BUILT` / 変換したモデルの保存（OPFS、無ければ Cache API。置き場は同じ形 `Place` の 2 つの実装 `kept/opfs.ts`・`kept/cache.ts`） |
| `src/pages/index.astro` と `src/page/` | チャット風のページ。持ち主の `model.ts`・`answer.ts`、純な部品（Node が import できる）`remaining.ts`・`repository.ts`・`thought.ts`・`folder.ts`・`heard.ts`・`fields.ts`（生成の設定の表 `LIMITS`・`FIELDS`）・`parameters.ts`（URL の名前の表 `NAMES`）・`choosing.ts`・`lines.ts`（ステータス行などの言葉の全部: `draw.ts`・`receiver.ts` は描くだけ）、ほかに `dom`・`markdown`・`address`・`remembered`・`opening`・`list`・`settings`・`draw`・`isolation`・`receiver`・`choose`・`composer`、最後に最初の読み込みの `first` |
| `src/pages/benchmark.astro`・`src/benchmark/`・`src/runtime/benchmark/` | `/benchmark/`（`?run=all`・`?model=`・`?size=`・`?large`・`?full`） |
| `src/models.ts` と `src/models/` | モデル一覧。窓口は名前を出すだけで、組み立て・並べ替え・`DEFAULT_MODEL`・`sources()` は `listed.ts`。`formats.ts`・`sampling.ts`・`builders.ts`（項目の型 `Entry = Site | Remote | Translating | Linked`）・`filled.ts`・`licenses.ts`・`memory.ts` と一覧の `built.ts`・`translations.ts`・`hf-japanese.ts`・`hf-japanese-large.ts`・`hf-classics.ts`・`hf-families.ts` |
| `src/bench.ts` と `src/bench/` | ベンチの報告の組み立て（節の表と判定。ページの部品は聞いて描くだけ） |
| `public/coi.js` | サイト全体の Service Worker。**触る前に落とし穴の「Service Worker」の項を読む** |
| `astro.config.mjs`・`tsconfig.*.json`・`package.json` | 束の設定 / 型検査の 3 つのプログラム / `npm run build`・`dev`・`types` |
| `README.md` と `docs/` | 訪問者向け（英語）。日本語の内部の文書は `docs/notes/`、済んだタスクは `docs/tasks/` |

### 試験と道具

**探し方**: 検査は `tests/` に、名前が中身を言う（`<部品>-check.ts`・`<部品>-parts-check.ts`・`<部品>-modules-check.ts`・`test_<部品>.py`）。軽い組と全部の組の中身は `tests/suite.sh` の `part` の行が一覧。ここには、知らないと使い方を誤るものだけを書く。検査ごとの細部は [docs/notes/tests-and-tools.md](../notes/tests-and-tools.md)（表の全文）。

| ファイル | 役割 |
|---|---|
| `tests/suite.sh` | `light`（デプロイと `tests.yml` の既定。build と `dist-check` はワークフローがその後に）と `full`（毎晩と `full=true`）。`node` は全部 `tests/limited.ts`（期限）越し。手元では `PATH=<リポジトリ>/.venv/bin:$PATH bash tests/suite.sh light` |
| `tests/unchanged.ts` | 守りの網（「設計の決まり」）。相手の木は `tests/other-tree.ts` の `otherTree()` |
| `tests/tree.ts`・`tree.py`・`tree.json` | 木のどこに何があるかの 1 か所（`runtime()`・`python()`・`built()`・`served()`、在るかを聞くなら `{ maybe: true }`）。`x.js` と頼んでも `x.ts` が見つかる |
| ソースを文として読む道具 | `imports.ts`（`windowed()`）・`names.ts`・`untyped.ts`・`contracts.ts`・`worker-source.ts`・`shaders-source.ts`（`oneSource()`）・`shader-makers.ts` |
| 台と代役 | `worker-harness.ts`（worker を Node の vm に。`run()` は strict）・`engine.ts`（ページと同じエンジン `kernel_llama()`）・`plans.ts`（素の Python の `forward_plan()`: `planOf()`）・`bundle.ts`（`ENGINE_FROM=dist`）・`tests/fakes/`（2 つ以上の検査が使う偽物）・`fresh.ts`・`bun-preload.ts` |
| 作り物 | `made_up.py`（作り物のモデルの 1 か所）・`made_up_tokenizers.py`・`make_*.py`・`engine_plans.py`・`plan_facts.py`（事実の食い違う作り物）・`conduct_hub.py` |
| 取得・段取り・ブラウザ | `fetching.py`・`fetching.ts`（道具の取得の 1 か所）・`gguf_fetch.py`・`hf_fetch.py` / `conducting.py`・`conducting.ts` / `serving.ts`（`dist/` を `/pyodide-llm/` の下で）・`leave.ts`（`scratch()`・`closed()`・`leave()`） |
| `tests/test_*.py`（`conftest.py`） | エンジンと変換器。順の写し `test_layout.py` の `ORDER`、事実の写し `test_architectures.py`・`test_families.py` の `FACTS` |
| worker の検査 | `worker-check`・`worker-memory-check`・`worker-sink-check`（`FORM` が変換器から `footprint()` まで届くこと）・`worker-parts-check`・`worker-init-check`・`worker-conduct-check`・`worker-fetches-check`（変換が頼むものの列: わざと変えたら `--write` して差分を読む）・`worker-outdated-check` |
| forward の部品の検査 | `threads-part-check`・`gpu-part-check`・`gpu-alone-check`・`layer-parts-check`・`kernel-registry-check`（`WORK`・`PACKED` を Python の `DTYPES` と）・`sizes-check`・`plan-facts-check`・`plan-keys-check`（計画と GPU の計画の鍵を両端で）・`memory-check`・`frame-check`・`thread-search-check`・`paths-check`・`finite-check`・`unfinite-check` |
| GPU の Worker とシェーダの検査 | `gpu-worker-parts-check`（偽の装置）・`gpu-forms-check`・`gpu-tokens-check`・`gpu-start-check`（答えの計算は `tests/gpu_answers.py`）・`gpu-reference-check`・`gpu-choice-check`・`gpu-default-check`（`--quick` は軽い組）・`gpu-hybrid-check`・`layer-check`・`shaders-catalogue-check`・`device-key-check`・`shaders-modules-check`・`bench-nan-check`（`/benchmark/` の NaN の段を偽の装置の 6 つの型で） |
| 失敗・ページ・道具の検査 | `failure-check`・`reasons-check`（`SAID`）・`silent-check`（`SILENT`）・`updated-check`（`LATER`）/ `page-parts-check`・`models-check`・`docs-check`（README と一覧の最後の項目の家族・数）・`bos-check`・`bench.ts`・`kept-check`・`coi-js-check`・`python-archive-check`・`contracts-check` / `tree-check`・`imports-check`・`fakes-check`・`fetching-check`・`serving-check`・`conducting-check`・`workflows-check`・`dist-rules-check`・`gpu-check-dry-check`・`reference_dry.py`（CI だけの道具を代役で端から端まで） |
| 回線の要る軽い組の検査 | `markdown-check.ts`（最新の marked を jsDelivr から）・`repository-check.ts`・`worker-fetches-check.ts`（jinja2 を jsDelivr から 1 回、検査の頭で: 作り物の時計の下で読ませると、30 秒の静けさが回線の 0.3 秒になって落ちた。T510 のレビュー） |
| 塊の型の試験 | `test_blocks.py`・`saluki_form.py`・`test_kept.py`・`test_widened.py` / `tests/blocks-forward-check.ts`・`blocks-check.ts`（`blocks-model.ts`） |
| Saluki の道具 | `reference_saluki.sh`・`page_saluki.sh`（段は各スクリプトの頭）・`saluki-kernel-bench.ts`（塊のカーネルの速さを測る唯一の道具） |
| `tests/ci.ts`・`summary.ts`・`reports.ts` | **CI を待つのはこれで、いつも裏で**: `run <ワークフロー> key=value… [--ref <ブランチ>]`・`wait <ID …>`・`deploy`・`nightly`（`--minutes`・`--grep`。終わり方 0 成功・1 失敗・2 期限・3 待つ run が無い（T690: この呼び出しが起こした run と一覧から見つけた run は、ID を得てから 2 分は 404 を「まだ見えない」と読んで 5 秒おきに聞き直し、回数を言う: dispatch の答えの ID の個別の取得が同じ秒に 404 だった。`wait <ID>` に渡した ID は最初の 404 で 3。線は `ci-runs.ts` の `notFound()`）・4 ほかが待っている・5 `deploy` で Pages の段が落ち、`again` が起こした run が公開した: 表に 2 行。`deploy` は commit の push の run を dispatch の run より先に取り、`again` の run はそのジョブの分の間に作られた main の dispatch のいちばん新しいもの（main が動いていれば別の SHA で、1 行言う。無ければ main の新しいデプロイ）: 選び方は `ci-runs.ts`、検査は `ci-check.ts`（作り物の一覧）と `ci-wait-check.ts`（偽の `gh` で ci.ts を動かし、dispatch 直後の 404 を 5 秒で聞き直すことと、`wait <ID>` の最初の 404 を 3 にすることを約 6 秒で。T690 のレビュー）（どちらも軽い組））/ 結果の表 / 訪問者のベンチの Issue |
| `tests/smoke.ts` | Node の最新 Pyodide でエンジン・カーネル・モデル（約 10 秒）。Pyodide の 32 ビットの NumPy でしか出ない誤り |
| `tests/types.ts` | 型検査と、tsc が言わない規則（`AMBIENT`・`ANY_MOST`） |
| `tests/forward-check.ts`・`threads-check.ts` | forward を NumPy と / 本数を変えてもビット単位で同じ・途中で止まるスレッド |
| `tests/kernel_signatures.py` | Python の ctypes の署名を AssemblyScript の宣言と突き合わせる（軽い組） |
| `tests/kernels-in-browser.ts` | 各ブラウザの wasm のエンジンでカーネルの呼びを重ねて（**新しいカーネルはここに足す**） |
| `tests/int8-check.ts`・`ternary-check.ts`・`blocks-check.ts` | カーネルを JavaScript の模型とビット単位で。**int8 の積の和の順か群のレーンの割り方を変えたら、模型の `q8r()`・`q8()` も直す** |
| `tests/dist-check.ts`・`dist-same.ts`・`same-syntax.ts`・`said-texts.ts`・`names-follow-check.ts` | ビルドした `dist/` の決まり / 「同じ」を言う道具（「設計の決まり」） |
| `tests/e2e.ts` | 実ブラウザ。環境変数 `E2E_TIMEOUT`・`E2E_RESULTS`・`E2E_ARTIFACTS`・`E2E_TWICE`（2 回目の訪問、ディスクの profile。`E2E_TWICE_QUERY` はその訪問の URL に足すもの: T281）・`E2E_THEN`・`E2E_OFFLINE`・`E2E_QUOTA`・`E2E_CONSOLE`・`E2E_SILENCE`（答えなくなったページを落とす秒、既定 120）。モデル ID に `local`・`hf`・`hf:<owner>/<repo>@<revision>`・`default`。一覧に無い id はブラウザの前に落とす。**cross-origin isolated でないページは落とす**（T662: `?coi=off` の訪問と、`tests/unisolated.ts` の表 `UNISOLATED` に訳つきで書いた OS × ブラウザの組だけは許す。表はいま空: 直近 2 回の `browsers.yml` の 398 run が全部隔離されていた。`tests/stock-firefox.ts` も同じ判定を通す） |
| 試験の組に無い実ブラウザの道具 | `gemma4-in-browser.ts`・`blocks-in-browser.ts`・`coi-off-in-browser.ts`・`switch-in-browser.ts`・`markdown-in-browser.ts`: **触ったら手で、`npm run build` の後**（何に触ったら回すかは細部の表） |
| CI だけの実ブラウザの道具 | `saluki_in_browser.sh`・`repository_in_browser.sh`・`gemma4_in_browser.sh`（デプロイされていないブランチの確かめ） |
| `tests/gpu-check.ts` と `gpu-check/` | GPU の正しさ（CI だけ）。`--engine dawn`・`--forms`・`--nan`・`real=<一覧の ID>`・`--text japanese`（実物の文）・`--part k/n`（作り物だけ）・`--steps`（強いたステップの run を名前で選ぶ）、丸めを替えた装置は `GPU_ROUNDING=`。期限は `--minutes`（既定 90） |
| 速さの道具 | `compare-engines.ts`・`compare-builds.sh`・`threads-compare.ts`・`abba-convert.sh`（前後を同じプロセスで交互に）/ `profile.ts`・`overhead.ts`・`profile-convert.ts` / `*-bench.ts` / `ternary-browser-bench.ts`（relaxed 無しの 3 値・1 ビットのカーネルを各ブラウザのエンジンで 1 本、`--before <コミット>` のカーネルと交互に。**唯一 WebKit の速さを測れる**。案は `ternary-plain-forms.ts`、組には入らない。`--relaxed` で relaxed の `matmul_t2r` を案 `ternary-relaxed-forms.ts` と: T288） / `wllama_compare.py`（T519: wllama と同じ GGUF で交互に。数字は docs/notes だけで、製品のページに載せない: 持ち主） |
| モデルの質の道具 | `perplexity.ts`・`start_check.py`/`.ts`・`chat_nll.py`・`answer_check.ts`（自身の答えを両方の向きで）・`starts.sh`（頭のトークンの 3 つの物差しをモデルごとに CI で）・`degenerate.ts`・`answers.ts`（12 の問い）・`write.sh`（人が読む）・`rope_compare.sh` |
| 変換と書式の道具 | `format_check.py`（毎晩の全部の組にも: T266。`--hf` は一覧が書式を手書きする訳の項目が DIFF になるので手で）・`template_corpus.py`・`conversions_compare.py`（**変換器を変えたら**一覧の全項目の前後）・`fixed_outputs.py`・`gguf_check.py`・`tokenizer_json_check.py`・`plamo_tokenizer_check.py`・`pfml_check.py` |
| transformers・llama.cpp との比べ（CI だけ） | `reference_<家族>.py`（と `.sh`）・`reference.py`・`reference_dry.py` / `page_27b.sh`・`page_saluki.sh`・`reference_saluki.sh`（`STAGES=dry` は毎晩、本物は頼んだときだけ、参照は `REFERENCES=<run の ID>` で前の run から）/ `page_<家族>.sh`。線は「transformers 自身の 2 つの道の差の 10 倍」で、弱い誤りを毎回入れる |
| `.github/workflows/` | `deploy.yml`（main への push）、`tests.yml`（どのブランチでも。`full`・`extra`・`runner`・`only_extra`・`minutes`・`updated`。毎晩 03:17 JST に全部の組）、`gpu-prompt.yml`、`browsers.yml`、`models.yml`（名前を渡したモデルだけを本番で）、`bench.yml`、`preview.yml`（ブランチの画面）、`gguf.yml`、`slow.yml`、`fetch.yml`、`threads.yml`、`coi.yml`、`draft.yml`。apt を走らせる手順は `tests/apt-timeouts.sh` と手順の期限 |
