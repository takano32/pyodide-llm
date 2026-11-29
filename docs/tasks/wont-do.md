# やらないと決めたこと

[TASKS.md](../../TASKS.md) から切り出した、やらないと決めた項目の一覧。

- T131 BOS と先頭の空白を、モデルの tokenizer の設定どおりにする。**2026-09-26 に却下（持ち主の判断、レビュー担当の勧め）**: モデルが学習で見たのと同じトークンの列を渡すためのもので、効くかを先に測った。先頭に BOS を置くか置かないかで perplexity の差は ±3% 以内、良くなる向きは文章で入れ替わる（下の記録）。直すと保存した変換が全部作り直しになる（7B は日本の回線で約 30 分の取り直し）のに、得るものがはっきりしない。**見直す条件**: BOS かダミーの空白のせいで答えが目に見えて壊れるモデルが出たとき。一覧の書式は手で本物に合わせてあり、効くものは T138 にある。
  <details><summary>T131 の記録</summary>

  - 根拠: sarashina2.2 の系統（0.5B・1B の Instruct、CAT-Translate）は本物の書式に BOS が無い（`tokenizer_config.json` の `add_bos_token` が偽、書式も `bos_token` を書かない）のに、`generate()` は必ず BOS から始める。基底の sarashina2.2 0.5B は sentencepiece の `add_dummy_prefix` が 0（tokenizer.json の Metaspace も `prepend_scheme: "never"`）なのに、エンジンは最初の片にダミーの空白を付ける（「これからの流行りは」が本物の [14537, 52195, 302] に対して [271, 14537, 52195, 302]）。文への影響は未計測（CI の答えはまとも）。
  - 手順: 先に測る（perplexity か greedy の文を、BOS のあり・なし、空白のあり・なしで）。効くなら、変換器が `add_bos_token` と `add_dummy_prefix` を options に載せてエンジンが従う（`CONVERTER` を上げる）。
  - **先に測った（2026-09-26、判断はまだ）**: 同じ文章の同じトークンを、先頭に BOS を置いた場合と置かない場合で予測させた perplexity（窓 512、1,497 トークン、Wikipedia の 3 記事、int8 と 7 ビットの活性値、Node の Pyodide。道具はリポジトリに入れていない）。日本語: Qwen2.5 0.5B Instruct は BOS あり 23.30・なし 23.43、sarashina2.2 0.5B Instruct は 20.97・20.41、rinna japanese-gpt2 small は 30.29・30.69。英語: 19.25・19.29、13.42・13.61、42.38・41.69。**差は ±3% 以内で、向きは文章で入れ替わる**（sarashina は日本語で BOS なしが 2.7% 良く、英語で BOS ありが 1.4% 良い。rinna はその逆）。本物の書式が BOS を書かないことが、文を目に見えて悪くしている証拠はこの計測には無い。指示への答えの質は測っていない。
  - **2026-09-26 の Opus xhigh のレビューで足したもの**: (a) 本物の書式が BOS を書かないのにページが BOS から始めるのは、sarashina の系統のほかに Qwen2.5（`<|endoftext|>`）、llm-jp-4（`<|startoftext|>`）、rinna、Rakuten 2.0 mini。(b) Rakuten 2.0 mini は最初の 1 語片（本物は「A」、ページは「▁A」）。`?hf=` の Mistral v0.2 は読んだ書式の先頭の空白とダミーの空白が重なり「▁」が 1 つ多く、zephyr は `</s>` の後の空白が無い（一覧は手で書いて合わせてある）。(c) llm-jp-4 の答えの頭に空白が 1 つ付く（▁ から書くのを、特殊トークンの後なので落とさない）。(d) Python と sentencepiece の NFKC の Unicode の版の違い（本物は U+FF5E「～」を残し、エンジンは「~」にする。rinna で BMP の 5〜35 文字）。

  </details>
- JS + WASM 版のエンジン（別プロジェクト）。
- ~~WebGL / WebGPU（このモデル規模では CPU SIMD に勝てない。モデルを 0.5B 以上にするなら再検討）~~ **再検討の条件を満たした（一覧に 1.5B まで入った）ので T94 に積んだ**（2026-09-25）。WebGL は計算に向かない（シェーダでの整数の扱いと読み戻しが不便）ので、見るのは WebGPU だけ。
- ~~マルチスレッド（効果がなく、GitHub Pages では COOP/COEP が要る）~~ **却下の理由の半分は古い（2026-09-24 に訂正）**: 「効かない」は 2026-09-19 の見立てで、2026-09-21 の測り直しでは約 2 倍まで伸びる（AGENTS.md）。残る理由は「GitHub Pages が COOP/COEP を送れないので `SharedArrayBuffer` が無い」ことと、Pyodide がスレッドなしのビルドであること。前者には回避策（`coi-serviceworker`、またはヘッダを付けられるホスティング）があり、後者は Worker 側を素の WASM カーネルにすれば避けられる。→ **T93 で再検討する**。T51（2026-09-19 却下）の番号は使わない。
- Pyodide のバージョン固定やフォールバックの連鎖。
- 「MobileLLM」への改名（Meta の既存モデル名と衝突）。
- T49 プロンプトの一括処理（prefill のバッチ化）。2026-09-19 に却下: このデモのプロンプトは数トークン（「昔々、」は 4 トークン、最初のトークンまで 0.03〜0.05 秒）で、効果が見えない。会話の履歴が長くなったら（T46）再検討の価値はある。
- T50 オフライン対応（PWA）。2026-09-19 に却下: 古い `worker.js` のキャッシュで 404 を出した前例があり、Service Worker はその種の事故をもっと起こしやすい。「Pyodide は常に最新を実行時に解決する」方針とも噛み合わない。
- T46 会話の継続（ターンをまたぐ KV キャッシュ、文脈があふれたときの作り直し、リセット）。2026-09-19 に却下: 実験の範囲の外。このプロジェクトの価値は「WASM Python でどこまでできるかを測って公開する」ことで、状態を持つチャットの作り込みは測れるものを増やさない。150M の指示モデルの受け答えは弱く、チャットボットとして評価される土俵に自分から上がることになる。T46 のもう半分、チャットテンプレート（1 ターンだけ、状態なし）は、T60 で HF の一覧に指示モデルを入れる場合の付属としてだけ残した。「チャット風の UI なのに続きを書くだけ」という違和感は文言で解く。長い入力の処理速度が問題になったら、見直すのは T49（prefill のバッチ化）。

### T506 [不具合][遠隔試験] WebKit 27.2 で 4 GB を越えるモデルが、断られずに黙って止まる — 状態: 調べは完了、製品の直しは持ち主の端末（本物の Safari）を見てから（2026-10-13、道具と記録を本線に入れた。**レビュー（Sonnet low、2026-10-13）: OK、直しなし。** 製品は変わっていない（差分は tests と記録だけ）。手元の Chrome の e2e（tiny-lm・stories260K の `E2E_TWICE`）と `workflows-check`・`serving-check` が通り、CI の run 38474223166・38476174570 の行が報告と合う。レビューが回していないもの: `wide-in-browser.mjs`、WebKit のソースの読み直し、run 38468412338 の行。気づき: 答えないページへの 2 秒ごとの問いが積み上がる（害は無い）。選択肢 4 つは最後のまとめで持ち主に）。前の状態:  調べまで（2026-10-13、Opus medium、ブランチ `t506-webkit-wide`、レビュー前。**製品は変えていない**: 原因は WebKit の側の決まりで、今ある文のどれも当てはまらない。試験の道具を直した。持ち主に選んでもらうことが下にある）
- **見えたこと（T364.3 の本番の確かめ）**: 本番を Playwright の WebKit 27.2（Linux x64、`models.yml browser=webkit`）で開くと、Underdog Saluki 27B（run 38432524924、900 秒）も Ternary Bonsai 2 27B（run 38434899430、600 秒）も、断りの文も答えも出ずに時間切れ。コンソールは「Loaded numpy」で終わり、e2e の最後の問いにページが答えない。前の記録（T233、Playwright 1.60 の WebKit）は「約 20 秒で断る」。
- **原因（確かめた）: WebKit は、メモリの使用が線を越えたページのプロセスを自分で終わらせる。** `Source/WTF/wtf/MemoryPressureHandler.cpp`（WebKit の main、2026-08-12 の版）: 30 秒ごとにプロセスの使用量を見て、線以上なら同期でメモリを手放させ、それでも線以上なら終わらせる（`shrinkOrDie()`）。線は、見えているページ 1 つのプロセスで、**機械のメモリが 16 GB 以下なら 8 GB、16 GB を越えるなら 16 GB**（`thresholdForMemoryKillOfActiveProcess()`: `ramSize() > 16 GB ? 15 GB : 7 GB` にタブ 1 つにつき 1 GB）。CI のランナーは 15.6 GiB なので線は 8 GB で、27B（重み 7.7〜8.0 GiB + Pyodide）は読み込めても必ず越える。**Playwright の WebKit はプロセスが終わっても `crash` を言わない**ので、e2e は期限まで待っていた。「固まる」のでも「64 ビットのメモリやカーネルが作れない」のでもなかった（最初の見立ては外れ）。
- **証拠（CI、Linux x64、EPYC 7763、15.6 GiB、WebKit 27.2。ランナーのメモリを 2 秒ごとに書いた: 道具はコミット `3eeaf162` の `tests/t506_watch.sh`、調べの後に消した）**:
  - **64 ビットのメモリとカーネルは在る**（run 38468412338 と macOS arm64 の 38468415458、`tests/wide-in-browser.mjs`）: Linux でも macOS でも、ワーカーが 64 ビットのメモリを 1・4.5・8・12 GiB（共有も）作れ、8 GiB を端から端まで書ける（Linux 0.8〜0.9 秒、macOS の 7 GiB の機械で 4.5 秒）。1 ページから 1 GiB ずつ伸ばすと 8 GiB まで Linux 6.0 秒・macOS 31.0 秒（Chromium は 5 ms: WebKit は伸ばすたびに写す見立て、未確認）。毎週の `browsers.yml`（run 38238665885）の `kernels-in-browser` も、WebKit 27.2 の 4 GiB を越える番地で 64 ビットのカーネルが全部 ok（Linux・macOS）。
  - **Qwen3.5 4B は WebKit で動く**（run 38468412338・38470886328）: 準備完了 54.7〜57.5 秒、4.4〜4.8 tok/s、ステータス行「SIMD kernels, int8, relaxed SIMD, 64-bit memory, 4 threads」（前は int6 の 32 ビットで 2.1 tok/s: T245）。プロセスは 4.1〜9.0 GB の間を鋸の歯で動く（取得の間、取った部品の 2 倍ぶんのバッファ（ストリームの切れ端と、部品にまとめる `bodyBetween()` の配列）がたまり、JavaScriptCore は数 GB ごとにしか回収しない: 31 秒で 8.2 → 4.1 GB、47 秒で 9.0 → 6.4 GB。30 秒ごとの検査の時に線の下にいたか、手放させられて下に入ったかは分けていない: どちらにしても生きた）。
  - **Bonsai 2 27B**（run 38468412338・38470886328・38474223166・38476174570、6 回）: 取得の間プロセスが毎秒約 300 MB 増え（取得は 85〜100 MB/s）、(a) ふつうのコンテキストでは 50〜65 秒で 14.2〜14.8 GB になってランナーのメモリが尽き（available 290〜490 MB）、プロセスが消える（`?coi=off`・`?threads=1` でも同じ。`?threads=1` の 1 回は 61 秒に 14.8 → 6.7 GB と手放されて 100 % converted まで行き、その後に消えた）。(b) ディスクの profile（`E2E_TWICE`）では、メモリが 6.3 GB 空いているのに、31 秒に 8.03 GB になった次の 2 秒で消えた（線 8 GB の検査）。
  - **Saluki 27B は準備完了まで行く**（run 38474223166・38476174570）: 73.5〜74.9 秒で「Underdog Saluki 27B (no thinking) · SIMD kernels, llama.cpp's blocks, relaxed SIMD, 64-bit memory, 4 threads, …」。ディスクの profile の回: 61 秒に 12.1 → 6.3 GB（検査が手放させて生きた）、91 秒に 7.81 GB（線の下）、**121 秒に 8.23 GB で、メモリが 6.7 GB 空いたまま消えた**（答えを書いている途中）。ふつうのコンテキストの回は、保存（OPFS）の 7.6 GB がネットワークのプロセスのメモリに乗り（Playwright のふつうのコンテキストの WebKit は OPFS をメモリに持つ）、ランナーのメモリが尽きて約 155 秒で消えた。
  - `dmesg` に OOM の行は取れなかった（ランナーで読めたかは未確認）。(a) の終わりがカーネルによるものか WebKit 自身かは分けていない。
- **直したもの（試験の道具だけ）**: `tests/e2e.mjs` が (1) ステータス行の移り変わりを 2 秒ごとに覚え（最後の 60 個）、失敗と時間切れの `.log` に書く（ページが答えなくなっても、最後に何を言っていたかが残る）、(2) **答えていたページが `E2E_SILENCE` 秒（既定 120）何も答えなくなったら、そこで落とす**（「the page stopped answering (nothing for 120s) after 182.2s (its status line last said: …)」。Playwright が `crash` を言う所ではすぐ）。27B の WebKit の run は 10〜70 分の時間切れでなく 3〜5 分で訳つきで落ちる（run 38474223166・38476174570）。Chromium と Firefox の Qwen3.5 4B は同じ道具で今までどおり通る（run 38474223166: 準備完了 55.1 秒・6.3 tok/s と 58.0 秒・6.3 tok/s、どちらも 64-bit memory）。手元: Chrome で tiny-lm が通ること、ページのプロセスを `kill -STOP` で止めると `E2E_SILENCE=10` で 14.0 秒に落ちて `.log` に最後のステータス行が残ること。**時間切れで画面も DOM も残らなかった訳**: プロセスが無いので `page.screenshot()`・`page.content()` は返らない（15 秒で見切っていた）。残せるのは道具が先に覚えたものだけ。
- **足した道具**: `tests/wide-in-browser.mjs [--site <URL>] [--only <語>] [ブラウザ …]`: サイトの origin のワーカーに大きなメモリ（32 ビット 2 GiB、64 ビット 1〜12 GiB、共有、端から端まで書く、1 ページから伸ばす）を頼み、1 つずつ別のページで、秒と終わり方（done・断り・クラッシュ・答えなし）を 1 行ずつ出す。手元の Chrome でも回る（小さい組は `--only "1 GiB"`）。
- **CI を回した。訳: WebKit は手元で動かない**（5 本: 38468412338・38468415458（macOS）・38470886328・38474223166・38476174570。製品は変えていないので、軽い組は手元の 1 回（308 秒、通った）、`said-texts` は「the same texts」、守りの網は回していない）。
- **見ていないもの**: 本物の Safari（64 ビットのメモリを持つ版が出ているか、線を越えたとき何が見えるか: 下の一覧）。16 GB を越える機械の WebKit（線が 16 GB なら 27B は入る見込み: 未確認）。macOS の WebKit でモデルを開くこと（ランナーは 7 GiB）。Windows の WebKit。
- **持ち主に選んでもらうこと（文面と方針: 急がない。T503 の一覧と一緒に）**:
  1. （勧め）**いまは製品を変えない**。本物の Safari で 1 回見てから決める（下の一覧）。Playwright の WebKit だけの話なら、CI が訳つきで早く落ちるようになったので足りる。
  2. **Safari が 64 ビットのメモリを持つと分かったら、断りの文を直す**: 「This model needs more than 4 GB of memory, which this browser cannot give a web page (no 64-bit WebAssembly memory: Safari has none yet). Chrome and Firefox can.」の「Safari has none yet」が古くなる（出るのは 64 ビットのメモリの無いブラウザだけなので、誤った所には出ない）。案: 括弧の中を「(no 64-bit WebAssembly memory)」だけにする。一覧の note の「Chrome and Firefox」（`src/models/` に 30 行）も、4〜7 GB のモデルは Safari で動くことになる。
  3. **8 GB を越えるモデルを Safari で開く前に一言出す**: Safari は `deviceMemory` を言わないので今の警告（`memoryWarning()`）は出ない。案の文: 「{name} needs about {N} MB of memory. Safari closes a page that takes more than 8 GB on a Mac with 16 GB or less: it may reload while this model loads.」/「{name} needs about {N} MB of memory, which may be more than Safari lets one page take.」（出る所: モデルを選んだ時の、今のメモリの警告と同じ場所。Safari かどうかを UA で見ることになる: いま製品に UA の分岐は無い）。
  4. **落ちた後の訪問で言う**: 読み込みの前に印を書き（`/benchmark/` の Page memory の節と同じ形、T173）、読み込み直したページが印を見つけたら「{name} did not finish loading the last time: the browser may have closed the page for the memory it took.」と言って、同じモデルを自動で読み直さない（Safari はプロセスを終わらせた後ページを読み直す: 覚えていたモデルをまた読み、また落ちる輪になりうる。未確認）。ブラウザを見分けずに済む。
- **気づき**: (a) **取得の間のバッファ**: `ranges.ts` は取った 1 バイトにつき 2 バイトの捨てる配列を作る。V8 と SpiderMonkey はすぐ回収するが、JavaScriptCore は大きなメモリを持つワーカーでは数 GB ためる。部品の配列を使い回す・BYOB の読み手にする、で減らせる見込み（未計測。Chromium と Firefox の道が変わるので別のタスクに: 採番していない）。(b) WebKit の 64 ビットのメモリの `grow()` は遅い（上）: KV を伸ばす `grow()` が 27B で何秒かかるかは未計測。(c) AGENTS.md の「6 ビットになるのは Safari と…」は、64 ビットのメモリを持つ WebKit では当たらない（int8 のまま 64 ビットに置く）。
- **持ち主の決め（2026-11-26、選択肢で）**: 取りかかる順の決めで、持ち主の端末の数字を待つものに入れた（全部の決めは docs/notes/owner-decisions-2026-11-26.md）。

### T549 [性能][WebGPU] プロンプトの行列積に subgroup matrix を候補に足す — 状態: 候補（2026-10-16、WebGPU の洗い出しから。規模 中。先に使えるかを調べる）
- **当たるモデル**: GPU に置ける全部のプロンプトのブロック（その機能のある端末だけ）。
- **作るもの**: 今の形の候補（llama.cpp の register tiling・TF.js の vec4・ORT の DP4A、`promptForms()`）に、subgroup matrix で掛けるタイルを 1 つ足し、今までどおり読み込みの時に JavaScript と比べて測って選ぶ。**先に調べること**: Chrome の `chromium-experimental-subgroup-matrix` が旗なしで訪問者に出ているか、持ち主の Android（Arm Valhall）で使えるか（どちらも未確認）。旗の後ろだけなら、訪問者に効かないので採らない。
- **元ネタ**: llama.cpp の ggml-webgpu の行列積（subgroup matrix の形）。
- **鍵**: 動く（候補が増えると `devicePromptForms()` が変わる）。確かめは CI（Dawn に機能があるか）と端末。
- **持ち主の決め（2026-11-26、選択肢で）**: 候補のまま（全部の決めは docs/notes/owner-decisions-2026-11-26.md）。

### T550 [性能][WebGPU] int6 の重みを GPU に詰めたまま置く（GPU だけにも） — 状態: 候補（2026-10-16、WebGPU の洗い出しから。規模 中。今は効く端末が少ない）
- いまの GPU は int6 を int8 に広げて持つ（T155: 1.125 バイト / 重み）ので、int6（0.875）を選んだメモリの少ない端末では GPU だけに置けない（`PACKED` の int6 の `alone: false`）。**当たるのは** `deviceMemory` が 8 より小さいと言う Chromium（4 GB と丸められる 6 GB の Android など）で int6 になる 2B〜3B 級（64 ビットのメモリのある Chromium は int8 のまま: T133）。Safari には当たらない（GPU だけに置くのは `gpuOnlyAllowed()` が `deviceMemory` を求める）。
- **作るもの**: ステップの行列とプロンプトのタイルで 32 個を 24 バイトから読む（`pack6` の並び）。`Packing` に 1 行、`PACKED` の int6 の `gpu` を `{ as: "int6", alone: true }` に。
- **元ネタ**: 無い（このプロジェクトの詰め方: `gpu-writer-unsourced`）。**鍵**: 動く。確かめは CI。
- **持ち主の決め（2026-11-26、選択肢で）**: 候補のまま（全部の決めは docs/notes/owner-decisions-2026-11-26.md）。

### T551 [性能][WebGPU] 1 回の submit のステップの数とプロンプトのブロックの大きさを、端末で測って選ぶ — 状態: 候補（2026-10-16、WebGPU の洗い出しから。規模 小〜中。効くかは未計測）
- いまは固定: 答えのステップは `GPU_TOKENS = 4` ステップを 1 回の submit、プロンプトのブロックは `GPU_BLOCK = 64` トークンまで（`forward/choice.ts`）。持ち主の Android は submit の待ちが 2.6〜8.4 ms（T147 のレビュー）で、ステップをもっとまとめれば固定費が割れる見込み（未計測）。ただしステップを先に引く乱数の数（Python の `generate()` がステップの数だけ先に引く）・止まりのトークンの後に捨てるステップ・`STOPS_MOST` の置き場が数に結び付いている。
- **作るもの**: まず `/benchmark/` の GPU の節で 4・8・16 ステップとブロック 64・128 を測って報告に出す（端末の数字を見てから、選ぶ仕組みにするかを決める）。開発機の値を既定にしない（持ち主の指示）。
- **鍵**: 調べてから（数がシェーダの文に入るかは未確認）。
- **持ち主の決め（2026-11-26、選択肢で）**: 候補のまま（全部の決めは docs/notes/owner-decisions-2026-11-26.md）。

### T578 [性能][Saluki][WebGPU] Q4_K のプロンプトのタイルの速さ — 状態: 端末の数字待ち（2026-11-26、持ち主の決めの順で）。前の状態: 未着手（2026-10-24、T547.2.3 のレビューの勧め。規模 小。2026-11-04 に調べた: 持ち主の端末の数字を待つ）
- いまはスレッドごとに k の 1 ステップで群の和を DP4A 8 回で作り（内側のループの ALU が約 25% 増、同じトークンを 4 スレッドが重ねて作る）、int8 のタイルの 0.6〜0.8 倍の見込み（未計測）。案: `loadSHMA` でトークン × 群の和を workgroup のメモリ `sum_A` に 1 回書く（+256 バイト、Q4_K の文と鍵だけが動く）。先に CI の `bench.yml` か gpu-check の秒で int8 の形と Q4_K の形の ms / トークンを測る（覆す条件: 0.9 倍以上なら入れない）。
- **2026-11-04 の調べ（Opus medium）**: 先に測る道が CI に無い。`bench.yml`・`gpu-prompt.yml` のランナーは GPU を持たず（`bench.yml` の頭のコメント）、WebGPU は SwiftShader と Dawn の上のソフトウェアのアダプタ（lavapipe）だけで、AGENTS.md の決まり（「ソフトウェアのアダプタの速さでシェーダの費用を決めない」）で int8 と Q4_K のタイルの比は読めない。だから実装も CI も入れずに止めた。CI を回していない。訳: 決めるための数（本物の GPU の ms / トークン）を CI のどの run も出せず、シェーダの文も変えていない。
- いまの形の読み（`shaders/prompt.ts` の `dp4a({ weights })` の塊の枝、未計測）: k の 1 ステップでスレッドは `blk_sum` 2 回（DP4A 8 回）でトークンの半分の和を作り、16 行の `BLK` が DP4A 128 回と float の積和 4 回ずつ。和の DP4A は全体の約 6% で、`BLK` の float の 4 回（int8 は尺度の 1 回）のほうが重い見込み。`sum_A` に寄せて減るのは前者だけ（同じトークンを 16 列の 4 スレッドが重ねて作るぶん）。
- **案（取りまとめ役が決める）**: 「持ち主の端末でまとめて見るもの」の PC と Android の行（T547.2.3・T547.2.4 の 4-bit と int8 の Shisa の比べ）で決める。もう一覧にあるので足さない。長いプロンプト（64 トークン超）を読む速さが int8 の Shisa の 0.9 倍未満なら、`loadSHMA` でトークン × 半分の和を `sum_A`（`array<vec2<f32>, 64>`、+512 バイト）に 1 回書く形を入れ、それでも 0.9 倍に届かなければ `BLK` の尺度と最小値を群の 2 つの半分で畳む形（llama.cpp の CUDA の mmq が Q8_1 の和を活性値の側に持つ形）を次に測る。入れる回の確かめは `gpu-prompt.yml`（`full=true`、`synthetic-q4k`・`synthetic-q4k-layers`・`synthetic-saluki-layers`）、網の `shaders` と `device-key-check`（塊を持たないモデルの鍵が変わらないこと）。
- **持ち主の決め（2026-11-26、選択肢で）**: 取りかかる順の決めで、持ち主の端末の数字を待つものに入れた（全部の決めは docs/notes/owner-decisions-2026-11-26.md）。

### T579 [性能][Saluki][WebGPU] Q4_K の答えのステップの速さとコンパイルの数 — 状態: 端末の数字待ち（T579.2: 持ち主の端末の 4-bit と int8 の Shisa の答えの tok/s。T579.1 は本線・レビュー済み。2026-11-12 に台帳を見直した）。前の見出し: 進行中（2026-10-24、T547.2.4 のレビューの勧め。規模 小〜中）
- **子タスクの番号**（取りまとめ役の決め: 速さは持ち主の端末でしか決められず、管の数は今決められる）: T579.1 使う管だけを作る — 完了。T579.2 Q4_K と塊の答えのステップの形 — 未着手（持ち主の端末の数字を待つ: 4-bit と int8 の Shisa の答えの tok/s。ソフトウェアのアダプタの速さでシェーダの費用を決めない）。
- 帯域の理屈では Q4_K は int8 の半分の重みを読む（0.5625 と 1.125 バイト/重み）が、いまの形は 1 スレッドが群の尺度を 3〜6 回の 1 語の読みで取り、偶数と奇数の群のスレッドが同じ 32 バイトを読む（行あたりの読みの命令は int8 の約 4 倍の見積もり）。命令律速の端末（持ち主の Valhall）では int8 より遅いかもしれない（未計測）。先に同じ GPU で 4-bit と int8 の Shisa の答えの tok/s を測り、Q4_K の 1 ステップが int8 以上なら ggml-webgpu の形（1 スレッド 16 個、尺度は 3 語をそろえて 1 回）に組み直す。
- `tokenCodes()` は Q4_K の管を役ごとに全部作る（その役の行列が全部 Q4_K なら int8 の管は使われない）。使う鍵だけを作る（`plan.matrices` の詰め方を役ごとに数える）。SwiftShader のコンパイルの期限（1 段 180 秒）にも効く。
- **T579.1 の結果**（Opus medium）: GPU の層の種類の欄 `writes()` を `matrices(plan)`（その種類の行列を役ごとに: `qkv`・`mix`・`write`・`join`）に替え、`tokenShape()` が種類の欄と FFN（w1・w3 は glu、w2 は join）と分類器から役ごとの詰め方の集まり `roles` を作る。`join` は後ろの norm（`attentionPost`・`ffnPost`）があれば `write`、無ければ `add`（`joining()` と同じ判定）。`tokenCodes()` は役の素の鍵を、その役に int8 か 3 値の行列があるときだけ、「役:型」の鍵をその役の行列が持つ型の分だけ作る。`matrix()` は役の名前で管を引き、`TokenForm` の `blocks`（管から型ごとの管への表）は消えた。シェーダの文と端末の鍵は同じ。作る管は、塊のモデルで「型の数 × 6 役」から「役ごとの型の数」へ、Gemma 3 は使わない `add` の 1 本が減る（守りの網の `gpusteps` の差はこれだけ: 予定した違い）。減った秒は未計測。CI を回した。訳: WebGPU の道。**run 40144872089**（Dawn と SwiftShader、13 の作り物）: Dawn は全部通り、SwiftShader は `synthetic-q4k-tables` の最初の greedy の同点だけで落ちた。本線の同じ作り物も同じ 6 行で落ちる（**run 40148023893**）: T547.3.6 から `DAWN_ONLY` にある既知の同点で、`models=` に名指したので SwiftShader でも回った（取りまとめ役の読み: この変更とは関わりない）。軽い組 448 秒。試験: `gpu-worker-parts-check` が混ざったモデルの鍵の並びそのもの（壊し方「役に何か詰め方があれば素の鍵を作る」が落ちる）と、偽の計画 5 つ（Llama・Gemma 3・後ろの norm が片方・LFM2・塊の Qwen3.5）の `roles`（壊し方「w2 をいつも add に」が落ちる）。
- **本番（T579.1 の後）**: デプロイ run 40148804215 の後の `models.yml` run 40149341044（`query=gpuTest=on&steps=40`）: 4-bit の Shisa は「prompts and answers on WebGPU」で準備完了、答えを WebGPU で（SwiftShader）。
- レビュー（Sonnet low、2026-10-25）: must-fix なし。15 か所の `matrix()` の役は全部どこかの宣言にある、`join` の振り分けは `joining()` と同じ、`form.blocks` に頼る所は tokens.ts の外に無い。should の 2 つを入れた: 宣言に無い役の管は名指しの Error（`bindAt(undefined)` の TypeError の代わり）、`tokenShape()` の役を偽の計画で試す。nice-to-have の 2 つも入れた: 使われなくなった `Stepping.form` を落とし、`TokenForm` のコメントの鍵の一覧を直した。直しは手元の試験（軽い組・網・壊し方）で、CI を省いた。訳: シェーダの文も管の選び方も変わらない。
- **持ち主の決め（2026-11-26、選択肢で）**: 取りかかる順の決めで、持ち主の端末の数字を待つものに入れた（全部の決めは docs/notes/owner-decisions-2026-11-26.md）。

### T566 [性能][WebGPU] 状態を持つ層の読み戻しを、CPU が続けうるときだけに — 状態: 端末の数字待ち（2026-11-26、持ち主の決めの順で）。前の状態: 未着手（2026-10-16、T271 のレビューの気づき。持ち主の端末で費用を測ってから）
- いまはブロックごとと 4 ステップごとに状態全体（Qwen3.5 0.8B で約 20 MiB）を読み戻して写す。見積もり（未計測）でブロックの 3〜5%、ステップの 10〜15%。
- **持ち主の決め（2026-11-26、選択肢で）**: 取りかかる順の決めで、持ち主の端末の数字を待つものに入れた（全部の決めは docs/notes/owner-decisions-2026-11-26.md）。

### T585 [その他][運用] bun の未対応を上流（oven-sh/bun）に PR で出す — 状態: 未着手（2026-11-26、持ち主の決め: 2 つ目の候補の再現と issue の下書きを見せる）。前の状態: 未着手（2026-10-25、持ち主「発見した bun の未対応の対応などをプルリクしていくのが目標です」）
- 置き場: `~/GitHub/bun`（`origin` = oven-sh/bun、`my` = takano32/bun のフォーク、どちらも ssh）。**手元では建てない**（下の行）。試した形と訳は docs/notes/t584-bun-2026-10-25.md。
- **候補**（上流にまだ見当たらないもの）: (1) 問いだけ違う `file:` の URL の動的 import が同じモジュールになる（相対の指定・絶対の道なら別。Node と仕様は別のモジュール）: **issue oven-sh/bun#46900 を出した**（2026-10-25、持ち主「出していいよ」。文は `.tmp/bun/issue-file-url-query.md` の下書きのまま）。直す PR は手元で建てられないので、上流が拾うかを見てから。(2) WebAssembly のメモリの `grow` がエンジンの形で約 1 秒かかる（小さな再現はまだ）。**出さないもの**（上流に出ている）: `stripTypeScriptTypes`（PR #41649 ほか）、`onmessage` で終わらない（issue #24256、PR #32482 ほか）、共有の 64 ビットのメモリが worker に 32 ビットで届く（issue #45739、PR #45916: 前に候補 (3) と書いた「`address` を読まない」は取りまとめ役の読み違いで、本当はこれ）。
- **手元のビルドは試してやめた（2026-10-25、持ち主の決め）**: LLVM 22 では建たない（手元の Rust は stable も LLVM 23 で、bun のビルドは clang と rustc の LLVM の大きい版をそろえることを求める）。LLVM 23 は入れない。試しの途中でビルドの道具が固定の nightly を入れた（取りまとめ役の誤り）のは消した。だから PR は、候補ごとに小さな再現と上流の試験の形の文を作り、issue か、上流の CI に任せる PR で出す（出す前に持ち主に見せる: 外向きの操作）。経緯は docs/notes/t584-bun-2026-10-25.md。
- **持ち主の決め（2026-11-26、選択肢で）**: bun の 2 つ目の候補（WebAssembly のメモリの grow が約 1 秒）の小さな再現と issue の下書きを作って見せる（順の 9 の最後）。外向きの操作（issue を出す）は見せてから。

### T615 [追加][モデル] Mamba2 の層（PLaMo 2・Nemotron-Nano-9B-v2-Japanese） — 状態: 未着手（2026-11-26、持ち主の決め: 起こす）。前の状態: 候補（2026-10-30、T591 から。規模 大）
- 新しい状態を持つ層の種類（AGENTS.md の「層の種類を足す」）。開くもの: pfnet/plamo-2-translate（likes 128、Q8_0 10.13 GB、T614 のトークナイザも要る）・plamo-2-1b・plamo-2.1-2b-cpt、nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese @ 3979dd16634988c34cc3bd911583c51e6a731d10（nemotron_h、Swallow の順位表で ≤14B の 4 位）。
- **持ち主の決め（2026-11-26、選択肢で）**: 起こす（候補から未着手に）（全部の決めは docs/notes/owner-decisions-2026-11-26.md）。順の 8。

### T664 [調査][モデル] plamo-translate-desktop から取り込むものの洗い出しと順 — 状態: 調べは完了（2026-11-13、取りまとめ役。持ち主「対応したいからタスクに分轄して採番 https://github.com/tanakh/plamo-translate-desktop」。コードは変えていない）
- 読んだのは `tanakh/plamo-translate-desktop` の `3d69a116c45a8116159f1a405311a59039ec4b95`（v0.6.0、Apache-2.0 か MIT）。何か・ここにもうあるもの・無いもの・取り込まないもの（アプリと拡張と PDF、一覧の自動の更新）は docs/notes/t664-plamo-translate-desktop-2026-11-13.md。
- **後回し**（2026-11-13、持ち主「これは後回しでいいよ」）: 台帳の頭の「再開の所」の順の (1)〜(8) の後に取りかかる。
- **作るもの（それぞれ自分の番号）と順**（取りまとめ役の決め: エンジンの側を先に、訪問者に見える所は文面を見せてから）: (1) T665 PFML3 のプロンプトを Python で組む → (2) T666 長文を段落の切れ端に分けて履歴つきで訳す → (3) T667 くり返しの検出と立て直し → (4) T668 DRY の標本抽出 → (5) T669 PLaMo 3 Translate を 1 つの翻訳の項目にまとめ、言語と文体を選ぶ（**文面と一覧の形は持ち主に見せてから**）→ (6) T670 文脈と用語集の欄（同じく）→ (7) T671 ほかの量子化と 31B → (8) T672 PFN の公表した品質の数を見せる（候補）。
- **行を写すなら**、写したファイルのコメントに元の著作権の行と許諾文の全文（方針 10、MPL-2.0 と両立）。形と数（切れ端の大きさ、くり返しの線、DRY の値）を取るだけなら要らない。

### T687 [性能][CPU] arm64 の Firefox のための 3 値の表の形 — 状態: 未着手（2026-11-26、持ち主の決め（T288 の (2)）。規模 大）
- 持ち主の決め（2026-11-26、選択肢で）: T288 の (2) を入れる。BitNet 流の表の形 `tl`（重みの並びがファイルの形式から変わる）。
- 取りまとめ役の読み: 的の Android の Chrome（arm64 の V8 で 0.94〜1.01 倍）を遅くしないよう、変換は訪問者の端末でするので、端末で測って速い端末だけがその並びで変換する形にする。材料（T288）: `tl` は Neoverse-N2 の Firefox で 1.81 倍。ファイルの形式が変わるので `CONVERTER` と保存・GPU の上げ方・埋め込みの行の読みに当たる。順の 7 の最後。

### T691 [描画][Bonsai] 27B と 3 値のモデルのメモリの文面の残り — 状態: 進行中（2026-11-29: (2) の設定欄ヒント「ternary and 1-bit models keep their own weights」を反映。(1)(3)(4) の警告閾値は `models-check` と連動するため持ち主の判断待ち）。前の状態: 未着手（2026-11-26、T289 から切り出した）
- T289 で 27B の note に「needs 16 GB」を入れた後の残り。持ち主に区切りのまとめで聞く: (1) 4 と言う端末の Ternary Bonsai 4B に警告が出ない（footprint 2.66 GB、T230 のレビュー）。(2) 設定の「Automatic keeps int8 unless it does not fit」は 3 値のモデルに合わない（3 値は 3 値のまま持つ）。(3) Underdog Saluki 27B（読み込み 7.96 GB + 0.3 GB で 8 GiB の内）も 8 と言う端末に警告が出ない同じ形かもしれない（後ろの分を数えた全体は未計測）。(4) 警告の数「needs about 8,000 MB」が後ろの 0.6 GB を数えず、27B の note の「16 GB」と食い違って見える（T289 の案 (b): 約 9,500 MB）。
