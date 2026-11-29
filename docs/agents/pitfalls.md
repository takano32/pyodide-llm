# 落とし穴（実際に踏んだもの）

[AGENTS.md](../../AGENTS.md) から切り出した詳細。

物を足すときの落とし穴は「物を足す手順」に、設計の決まりに畳んだものは「設計の決まり」にある。ここは、道具・ブラウザ・CI・Pyodide・計測で次の人が踏みうるもの。

細部を移した項は [docs/notes/pitfalls.md](../notes/pitfalls.md) に全文がある。

### ページとブラウザ

- **GitHub Pages は全ファイルを 10 分キャッシュさせる。** worker と、worker が読むもの（部品・カーネル・Python の zip）は中身のハッシュ付きの名前（`_astro/<名前>.<ハッシュ>.<拡張子>`）で出るので混ざらない。`?v=<ビルド>` が残るのは Service Worker の登録（`coi.js?v=`）だけ。新しいファイルは `src/runtime/` に置いて静的に import するか、`src/runtime/built.ts` の表に 1 行。
- **GitHub Pages は `.bin` も gzip で送り、Range 要求には gzip ストリームの断片を返す。** Content-Length は展開後のサイズではなく、範囲分割はできない。進捗とバッファ確保には `src/models.ts` の `bytes` を使う。**モデルのサイズが変わったら `bytes` も直す**（合わないと Worker がエラーで止まる）。
- **`loadPyodide()` は wasm の取得に失敗してもエラーにならず固まる。** 例外を前提にしたフォールバックは機能しない。
- **ページに `<meta charset>` がないと日本語が化けてモデルに渡る。**
- **フォームの中に `<input>` を足さない**（Enter で暗黙の送信になる。生成設定のパネルはフォームの外、フォームの中のボタンは `type="button"`）。入力欄を `<input>` に戻すなら、停止は本物の押下（`event.detail > 0`）だけで。
- **ページにアイコンが無いと、ブラウザは `/favicon.ico` を取りにいく**（本物の Edge はその 404 をコンソールのエラーにし、e2e が落ちた。Playwright の Chromium は取りにいかない）。アイコンは data URI の SVG。
- **本番を `tests/e2e.ts` で確かめるときは、デプロイ済みのページと同じ版のスクリプトを使う**（push の前に本番を見るなら `git show HEAD:tests/e2e.ts`）。
- **ロードを中止しても、その後始末は数ターン後に走る。** Worker は前のロードの完了（`unloaded`）を待ってから次を始める（縮まないメモリがモデル 1 個ぶん膨らむ）。中止で reject される Promise には `catch` を付ける。
- **準備完了のステータス行は何が動いたかを言う**（SIMD kernels・relaxed SIMD・64-bit memory・llama.cpp's blocks・GPU の訳）: 文面は持ち主のもの。
- **`stats` の `prompt_tokens` は `tokens - sampled` では求まらない**（停止トークンは数えないので 1 ずれる。専用のカウンタで数える）。
- **Worker の知らせで「空いた」と読むのは仕事の終わりの知らせだけ**（除く一覧で読んでいたとき、文の途中のスレッドの知らせで 2 本目の文が走った）。**知らせを足すときは含む一覧に入れるかだけを決める**（決めないと `page-parts-check` が落ちる: T641.18）。`tests/e2e.ts` は答えの間のスレッドの知らせの数を出す（**0 なら見張りは空振り**）。
- **Worker は生成中にメッセージを受け取れない**ので、`generate()` は 50ms ごとに `MessageChannel` で 1 回イベントループに返す（`setTimeout` は 4ms の下限で速いモデルが約 5% 遅くなった）。
- **チャットテンプレートの中の特殊トークンは、文字として渡すと壊れる**（`</s>` がばらばらになる）。エンジンの `specials` で「書かれていたらそのトークン」にし、特殊トークンの直後にはダミーの空白を付けない（`prefixed` が別に言わない限り）。
- **Playwright で huggingface.co の応答を差し替えても、範囲取得の経路はテストできない**（Worker からの要求では 206 の `Content-Range` が消える）。HF から取る経路は実物のモデルで確かめる（塊のモデルの `blocks-in-browser.ts` は自分で全部に答えるので通る）。

### Service Worker・隔離・回線

- **Service Worker のうち、ほかのサイトから来る応答と隔離のヘッダ（COOP・COEP）の扱いに触る変更は、CI で通っても出さない。持ち主の端末（iPhone の Safari、Android と PC の Chrome、日本の回線）で確かめてから**（2026-10-09 に範囲を絞った: このサイトのどのファイルを写しに取るかのような、地域にも端末にも依らない変更はふつうに出す）。2026-09-25、クロスオリジンの応答を素通しにする変更を米国の CI だけで確かめて出したら、iOS で NumPy が終わらず、HF の取得が始まらなくなった（素通しにすると隔離の検査が CDN の本物のヘッダに落ち、それは地域とブラウザで違う）。**持ち主が「最近まで動いていた」と言ったら、その日の変更を順に疑う**。
- **Service Worker は毎回登録し直す**（「隔離されていれば登録しない」にしたら、古い版のまま更新されず止まった）。同じ URL なら何も起きず、`?v=` が違えば入れ替わる。**Service Worker は訪問者のブラウザに残る**: 壊れた版は入れ替わるまで効き続ける。
- **`?coi=off` はモデルのページでも `/benchmark/` でもサイト全体の Service Worker の登録を外す**（次のふつうの訪問が登録し直す）。Service Worker を通ってヘッダつきで来たページはそのままではモデルの worker が始まらないので、隔離されていれば 1 回読み込み直す（T507・T582）。**隔離したページとヘッダの無いページは `sessionStorage` を分け合わない**ので、読み込み直しの印は navigation の `type` で見る。
- **ページは初回の訪問で 1 回再読み込みされる。** Playwright の待ちは「Execution context was destroyed」になるので張り直す。
- **隔離されていないページには `SharedArrayBuffer` という名前そのものが無い**（Node には常にある）。名前を使う前に `typeof SharedArrayBuffer !== "undefined"`。`tests/engine.ts` は `shared: false` のときこの名前を消す。
- **クロスオリジンの応答のヘッダは、`Access-Control-Expose-Headers` に無いと読めない**（CDN は `*` で見せ、**WebKit は `*` を効かせない**: `Content-Range` が読めなかった）。大きさは HEAD の `Content-Length` から取る。
- **Range 要求にファイル全体（200）が返ることがある**（WebKit と HF の CDN、T112）。本文をそのまま流すと変換器が位置のずれたバイトを読み、モデルは読み込めるのに壊れた文を出した。`fetchRange` は 200 なら要求した範囲だけを流れながら切り出し、残りは取り消して console に記録する（丸ごと読んでから切り出していた頃は部品ごとにファイル全体を取っていた）。頼んだより短い 206 は `inOrder` がエラーにする。
- **本文が途中で短く終わっても、エラーになるとは限らない。長さを確かめる**（短いまま Cache API に保存されると、次からずっとそれを読む）。
- **Pyodide の読み込みの期限は「進まない時間」で決める**（30 秒何も届かなければフォールバック。同時に取っているモデルの部品の届いたバイトも「届いた」と数える: T298。だから jsDelivr の止まりが分かるのはモデルの最後のバイトの 30 秒後。モジュールを import する段（「the loader」「the runtime」）が TypeError で落ちたときもフォールバック: T692）。**NumPy の wheel は `loadPackage("numpy", { checkIntegrity: false })` で取る**（`integrity` を付けた fetch は本文を読み終えるまで解決しない）。細部は [docs/notes/pitfalls.md](../notes/pitfalls.md)。

### メモリ・Worker・保存

- **WebKit はメモリの線を越えたページを終わらせる（T506）**: 例外もエラーも出ず、8 GB 級のモデルは 16 GB 以下の機械では落ちる。**Playwright の WebKit はプロセスが終わっても `crash` を言わない**（`E2E_SILENCE` で落とす）。細部は pitfalls.md。
- **モデルを手放すときは `gc.collect()` を呼ぶ**。エンジンの部品は `Llama` を持たない（`tests/test_parts.py`）: **`Llama` か部品に、`Llama` を掴むクロージャや属性を足すとこの試験が落ちる**。
- **Pyodide の PyProxy は、壊すまで Python のオブジェクトを生かし続ける**（属性を読むたびに新しい PyProxy ができる。ジェネレータが返すタプルも）。**Python から JS の関数に渡した PyProxy は、呼び出しが終わると壊される**（持つなら `copy()`）。JS から Python の配列に書くときは呼ぶたびに `getBuffer()` を取り直す。**Pyodide は自分の `WebAssembly.Memory` を公開していない**（重みを別のメモリに置く理由）。
- **JS から Python に返す「無い」は `undefined`**（`null` は `pyodide.ffi.jsnull` で `is None` が偽。Node の試験は通っていた）。**逆向きも同じで、Python の `None` はページに `undefined` で届く**（T614: stats の `thought` を `=== null` で見ていて「Thought for undefined tokens」と出た。型は `number | null | undefined` と書く）。
- **メモリ不足は 3 つの形で届く。** Python の中なら `MemoryError`、JavaScript の中なら `RangeError`（Firefox は `InternalError: out of memory`。「call stack」の RangeError は除く）、**Python から呼ばれた JavaScript の中なら `PythonError`（`JsException`）**。読むのは `failureOf()`。**試すときに本当に大きな確保をしない**（上限を超える大きさなら何も確保せずに例外）。float16 の原本は NumPy が float32 に広げるので約 3 倍要る。
- **スマホでは wasm のメモリの予約の余地が小さい**（最大 4GB で予約したら Pyodide が入らず固まった）。CI のランナーでは出ないので、メモリの予約に触る変更は持ち主のスマホで。**後に別のモデルが続かない Worker の共有メモリの最大は要るぶんだけに**（T242: Windows の WebKit が 2 つ目の大きな共有メモリでプロセスごと落ちた。余白は `footprint()` の上回りの 1〜2 MiB だけなので、`footprint()` が足りなくなればベンチに先に出る）。
- **モジュール Worker の先頭で本当に待つ `await` を置くと、最初のメッセージを取りこぼす**（Node の worker_threads は溜めるので手元では出ない。本番を約 40 分止めた）。受け取りの Promise を await の前に作る。
- **Worker の中で作った Worker を、作った側が `Atomics.wait` で待たない**（中の Worker が進まない: Chromium で 60 秒何も受け取らず落ちた。Node の worker_threads の Dawn では通った）。待ちは `Atomics.waitAsync` か async のループの `await` で（`gpuOnlyWeights` の `room()`）。プロンプトのブロックとステップの GPU の待ちは、GPU の Worker の準備ができた後だけなので当たらない。
- **OPFS の同期のアクセスハンドルは 1 つのファイルに 1 つ**。使わないかもしれない道のために開いたものは、別の道が同じ所に書く前に閉じる（残ると `keep()` が開けず、後の `drop()` がフォルダごと消した）。
- **`Atomics.wait` で待つ取りまとめ役は、止められたスレッドを永遠に待ちうる**（ページはベンチを 1 回だけ頼む、エンジンごとに制御領域を 0 にする、段のやり直し T120）。
- **Playwright の通常のコンテキストは OPFS の割り当てが約 3〜5 GiB**: 大きい変換の保存と 2 回目の訪問を見るには `E2E_TWICE`（細部は pitfalls.md）。
- **時計で「止まった」を数えると、ページごと止まった後で誤る**（`performance.now()` は進む）。頼んだより大きく待った間は数えない。**非同期に起こすもの（`spawn()`）は、待つ間に持ち主が手放した場合も確かめる**。
- **`createForward` の中で動くものが使う `const` は、関数の頭かモジュールに置く**（後ろで宣言した定数を途中で読んで ReferenceError）。
- **int8 のファイルはコンテキストを変えてもサイズが変わらない**（Cache API のキー（URL + サイズ）が同じになるので `MODEL_CACHE` を上げた。HF から変換して保存したものは、文脈を名前に持たず読み込みの時に見出しを書き替える: T326、「HF からの取得と変換」）。モデルの中身を変えてもサイズが同じなら `src/runtime/worker/sources.ts` の `MODEL_CACHE` を上げる。
- **変換器の出すもの（チェックポイントのバイトか options）を変えたら、`src/python/convert/version.py` の `CONVERTER` を上げる**（T628.4 から変換器の持ち物で、ページの `kept.ts` の `CONVERTER` は `python_facts.py` が書き出す）。**上げるときは、待っている変換器の直しを同じ回に入れる**（2026-10-15、持ち主「変換器の版が変わりそうなタスクは優先しようよ」: 訪問者の取り直しを 1 回で済ませる）。上げないと前の保存が古い options のまま使われる。上げれば古い版の保存は使われずに消える。
- **サイトは約 557 MiB**（T653: llm-jp-3 150M の float16 と stories42M の float32 の原本、450 MiB を外して HF から取る形にした）。**約 1,007 MiB（10 進で 1.056 GB）だったとき、GitHub Pages のデプロイが Pages の段の 10 分を越えて落ちることが続いた**（2026-11-06 の夕方、14 回のうち 7 回。GitHub の状態ページに障害は無く、訳は未確認: T652）。同じ大きさで 2026-11-05 には通っていた（デプロイ 42078436685）。`dist-check` が `dist/` の全部を 1 GiB（`SITE_BYTES`）で落とすが、1 GiB の手前でも遅く落ちうるので、モデルを足すときはサイトの大きさを持ち主に見せる。**`dist/models/` の部品は Makefile の `CHECKPOINTS` だけ**（`dist-check`: 外したチェックポイントの部品が手元の `public/models/` に残っていると落とす。`public/models/.done` は Makefile にも依るので、`make models` が作り直す）。

### Python・Pyodide・トークナイザ・変換

- **Pyodide の NumPy は BLAS も SIMD も無効**（スカラー WASM 相当）。
- **Pyodide の NumPy の整数は 32 ビット。大きな積は巻く**（`np.prod((64, 27648, 5120))` は 469762048）。**大きさや置き場を数える所に NumPy の整数を使わない**（`math.prod`）。ネイティブで通る試験は素通りするので、smoke が Pyodide の中で 32B と 27B の大きさを見る。
- **smoke の Python は 1 つの名前空間**: 節を足すときは前の節の名前（`values`・`rng` など）を書き換えない。
- **Pyodide の `loadPackage()` は、取れなかったパッケージをコンソールに書くだけで解決することがある**（取れたかは `pyimport` で）。「あるか」の答えを 1 回で覚える形（`convert/template.py` の `jinja_environment()` は `functools.cache`）は試験で覚えを消す（`jinja_environment.cache_clear()`: T640.11）。
- **Jinja は元の文の最後の改行を 1 つ落とす**。試験のテンプレートで改行を書かせるなら `{{ '…\n' }}`。
- **transformers 5 が保存した config.json は、RoPE の設定を `rope_parameters` 1 つに入れる**（`rope_theta` などがトップレベルから消える。読まないと黙って文が壊れる）。`normalize()` が古い名前に直す。config の読み方を足すときは新しい版の書き方も見る。
- **書式の頭の特殊トークンを外すと、後ろの文の読み方が変わることがある**（sentencepiece の「最初の文にだけダミーの空白」）。両方の家族で送る ID を比べる。
- **`arch`・`dtype`・形を受け取る関数を足したら呼び出し側を全部探す**（`tests/test_convert_hf.py` がビルドとページの 2 つの経路の一致を見る）。
- **int8 のモデルをカーネルなしで 2 つ同時に載せない**（float32 に広げる。前の開発機が 2 回落ちた）。ネイティブでモデルを載せる前に `free -m`。
- **Python のファイルをわざと壊して戻すときは `PYTHONDONTWRITEBYTECODE=1` で**（同じ秒に戻すと壊した版の `.pyc` が使われ続ける）。`__pycache__` を消してからやり直す。
- **トークナイザの試験は往復（encode → decode）では足りない**（どの区切り方でも元の文に戻る）。定義どおりの素朴な形と ID の列で比べる。
- **トークナイザの確かめていない前提**: `<0xNN>` の語片が無いときバイトは ID `byte + 3`。`<0x` で始まり `>` で終わる 6 バイトの語片は生のバイトとして復号する（rinna の `spiece.model` はバイトの語片が無く、改行が壊れていた: いまは `collapse`・`unknown` と model の charsmap）。新しい語彙を足すときは、本物の sentencepiece と BMP の全文字で比べる。トークナイザの種類・停止トークンはファイルから分からないので、ローカルのモデルでは設定の JSON で渡す。

### カーネルと正しさの試験

- **活性値を丸めるカーネルの「同じ丸めの参照」は、深いモデルでは端から端まで合わない**（T363.5）。上流の float32 の和の順の違いで境の値が隣の整数に丸まり、層ごとに広がる（8 層の作り物で最大の logit の 6e-3〜1.3e-2）。**1 層の型の取り違えも同じ大きさで、logits の線では落とせない**: 呼び出しを `wrap` で受けて、引数を計画に、積をカーネルの模型にビット単位で照らす。
- **エンジンの最適化の段は、呼んだ回数で変わる。Node の V8 だけの試験は、ほかのエンジンの誤りを見ない**（T231: JavaScriptCore は `interleave()` を約 2000 回呼ぶと 3 つの連なったシャッフルを誤って畳み、3 値のモデルが無意味な文を書いた）。`tests/kernels-in-browser.ts`（呼びを 1・400・4000・30000 回と重ねて各エンジンで）と、e2e が無意味な文を落とす。
- **64 ビットのメモリの番地の上の 32 ビットを、エンジンが落とすことがある**（V8 の Liftoff の arm64 だけ、Node 24 が当たる。細部は pitfalls.md）。
- **AssemblyScript は、インライン関数に定数で渡した引数の分岐を畳まない**（全部の枝がコンパイルされ、3 分かかり、relaxed を切ったビルドが使わない枝で断られた）。**型引数で渡す**（`f<XXS2>(…)` と `idof<K>()`）。**定数のベクトルを表から使う所ごとに読むと、V8 は毎回ロードする**: よく使う小さな定数はレジスタのベクトルのシフトで作る。
- **検査の「壊す位置」が、見たい道を本当に踏むかを見る**（壊す値がどれもグループの最大を変えるか前の 12 個にあり、最後の 4 個を見ない誤りが通った）。
- **CPU の float16 の読みは NaN を有限の数にする**（`halves4`・`half`）。だから forward は GPU の書いた K と V を写す前に指数のビットで見る（`stagingFinite()`、カーネル `finite_f16`）。試験で NaN を見るときは書き戻しの置き場の float16 のビットを読む。
- **量子化の損は、全部の文が共有する 1 つのベクトルで決まることがある**（T272。T314 から最初の位置は丸めない: 「CPU のカーネル」）。最初のトークン（BOS）の状態は文に依らない定数で、その丸めの誤差は全位置に同じ向きに効く: perplexity は数 % 動くが、KL は小さく、答えの最尤は 99% 一致する。**Wikipedia の perplexity の 1 つの数字を「このモデルの損」と読まない**: (1) グループの始まりをずらした別の引きで広がりを見る、(2) 位置・層・行列・head の順に丸めを 1 つずつ外して絞る、(3) KL と最尤の一致を並べる、(4) ランダムな雑音で再現できるかを見る。
- **試験の線は、通してはいけない誤りを並べてから決める**（誤りを 1 つずつ入れて同じ参照の数と比べる）。logits だけでなく各層の状態（再帰の状態・畳み込みの行・鍵と値）も比べる。**参照どうしの差も CPU で変わる**ので、線は固定の値でなくその差の倍数に。固定の線は深いモデルで外れる。**試験の道具そのものにも誤りを入れて、落ちるのを見る**。
- **「止まるスレッド」の試験は、どの段で止まるかを決める**（最初に起こされた段は起動の競争で決まる）。状態を読んで書く段には `tests/threads-late-helper.ts`。
- **本物の GPU のアダプタが要る分岐は、CI のどの試験も通らない**（「hybrid は GPU に置かない」の行を消しても全部通った）。偽の GPU の Worker の工場を渡して「呼ばれない」を見る（`tests/gpu-hybrid-check.ts`）。
- **引きを 2 つの実装で比べる試験は、確率がほぼ 0 の語どうしを許す**（大きい順に歩く引きで乱数が 1 のすぐ下のとき、どこで止まるかは実装しだい）。
- **同じ入力を何度も通して測るときは、その計算が入力を書き換えないかを見る**（繰り返しの罰を logits にその場で掛けていて、測った回は語彙の 93〜99% が床の上だった）。サンプリングだけを測るときは罰を 1 に。

### WebGPU

- **WGSL のシェーダの誤りは「Invalid ShaderModule」とだけ出る**。どこが悪いかは `createShaderModule({ code }).getCompilationInfo()`。
- **`getMappedRange()` の offset は 8 の倍数、大きさは 4 の倍数**（外れると文の空の `OperationError`: `whyOf()` が空の文を言う）。T334.2: 1 ステップの頼みは ids が 4 バイトで、その後ろの状態と鍵と値の読み戻しが落ちた（`tokens.ts` の `idsBytesOf()` で 8 の倍数に）。訳の空の失敗は、作り物の Dawn で `error.name` とスタックを出す捨てのブランチで見る。
- **装置のエラーの文は改行を持つ**（Dawn は「 - While validating …」の行が続く）。1 行の段落や表のセルには `tableCell()` で 1 行にしてから入れる。
- **WGSL の一様性の解析**: 障壁のある呼び出しが続く分岐の条件は、一様と分かる値でなければならない（`atomicLoad` の値も workgroup のメモリの値も一様と見なされない）。配るのは `workgroupUniformLoad`。
- **Dawn の Node 版（npm の webgpu）では、`create([])` の返す instance を持ち続ける**（書き捨てると GC で消え、次の非同期の呼び出しで bus error）。`navigator.gpu` に持つ。
- **GPU のバッファは 16 バイト単位に丸めて作っている**（`buffer()`）。読み戻しは要るバイトだけ（GPT-2 の logits の後ろの 0 が最大になって、正しい形を断った）。
- **ソフトウェアのアダプタの速さの比で、シェーダの費用を決めない**: **版を決まった順に回すと、順番で速さが分かれる**（同じ文でも）。順を毎回混ぜ、同じ文をもう 1 回入れた対照の比を並べ、その外のときだけ読む（`tests/sample-gpu-bench.ts`）。
- **GPU の Worker に試験の口を足さずに、GPU の持つものを壊す**（gpu-check は Worker を作る関数を包めば頼みが全部見える。重みはエンジンを作る前に共有メモリを書き換えて準備の後に戻す。**ただし 1 層目と分類器は読み込みの検査が比べるので壊せない**）。forward.ts は 1 回断ると GPU を止めるので、何通りも試すときは試験が自分で頼みを送る。
- **WebGPU は手元で回さない（持ち主の指示）。例外は 1 つのシェーダのコンパイル**: Dawn の Node 版（`.tmp/` の下に入れる）と lavapipe（`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`）で shader-f16 と subgroups のある装置になる（Playwright の SwiftShader には shader-f16 が無い）。
- **gpu-check のハーネスのスレッドは GPU を `Atomics.wait` で何秒も待つので、その間にサーバが閉じた keep-alive の接続を知らない**: 次の fetch がそれを使って「TypeError: fetch failed」（T334.3: GPU だけの道がチェックポイントを 2 回目に流したとき）。サーバは `keepAliveTimeout: 0`（閉じない）、流しの fetch は落ちたら訳を言って 1 回だけ頼み直す（`tests/gpu-check/engines.ts`・`harness.js`）。
- **GPU の Worker の読み込みの見張りは段ごとに期限をつける**（1 つの段は 180 秒まで）。**CI の `models.yml`（`gpuTest=on`）で head 128 のモデルがこれで CPU に戻ったら既知として 1 回だけ走らせ直す**（細部は pitfalls.md）。
- **形を選ぶ計測は小さいモデルでは submit の待ちに埋もれる**（n と 2n の差で、交互に測る。lavapipe の作り物では差が負にもなる）。
- **SwiftShader の WebGPU のアダプタは、まれに取れない**（8 回に 1 回ほど `requestAdapter()` が null）。CI で 1 回落ちたら、もう 1 回走らせる。
- **正しい理由で CPU に置いたことを通す検査は、その理由をモデルの形から計算して比べる**（理由の文だけで通すと、誤って CPU に置く壊れも通る）。

### CI・道具・git

- **「この変更とは関係ない落ち方」で済ませない（2026-10-10、持ち主「原因は突き止めるべきなんじゃないか？」）。** たまに落ちる・止まるものは原因を調べ、分からなければ「次に起きたら分かる」ように道具を直して採番する。分かった 2 つ: (1) Node のタイマーは `performance.now()` で見て早く鳴ることがある（**時間を比べる検査の文には測った数字を出す**）。(2) **Node は、重い仕事の直後の `process.exit()` の中でまれに止まる**（約 70 回に 1 回）: 終わる前に 200 ms 待つ（`tests/leave.ts` の `leave()` が待つ: T580）。`tests/suite.sh` の `node` は全部 `tests/limited.ts`（期限。止まった所のスタックと生かしているハンドルを出す）を通る。**道具の期限は包むジョブの期限より短く**。たまに止まるものは手元で数十〜数百回回して再現を試す（`/proc/<pid>/task/*/` の `comm`・`stat`・`wchan`）。
- **待ちは ID で、期限つきで、裏で（T142）。** 遅く見えたのは終わらない待ちだった: `pgrep -f` がループ自身のコマンド行に一致して回り続けた、`pkill -f` が打ったシェル自身を止めた、同じものを待つループが重なった、「最近の N 件の run」から探す待ちが新しい run で外れた。**決まり**: CI は `tests/ci.ts` で run の ID を待つ。手元の計算は PID（`while kill -0 $pid`）か、最後に必ず書く印のファイル（`trap` で）で待つ。`pgrep -f` と `pkill -f` を名前で使わない。どの待ちにも期限。同じものを 2 回待たない。サブエージェントへの頼みにもこの決まりを書く。
- **エージェントの `run_in_background` の中で、さらに `&` で裏に回さない**（外のシェルが終わった時点で中の計算が止められた）。印のファイルは同じ命令の最後に書く。
- **GitHub の API は全部の会話で 1 時間 5000 回を分け合う**。待つ run は 1 回の `ci.ts wait <ID …>` にまとめ、詰まったら数分あける。
- **数回に 1 回の失敗を「このコミットから」と読まない**（26% で落ちるものが 2 回続けて通る見込みは 55%）。**通った版と落ちた版をそれぞれ 12 回以上回してから比べる**（bench.yml の `times=` と `build=`）。直しの確かめも直した版と戻した版を同じ時に。**`actions/checkout` の `ref` に短いハッシュは渡せない**。Astro のページの版（`__BUILD__`）は `GITHUB_SHA`。
- **並べて走らせた CI の run は、ログの中の ID で突き合わせる**（`ci.ts` の出力の頭の「started … run <ID>」）。
- **CI のブラウザと apt の入れる手順には、手順の期限と apt の time-out を付ける**（apt が止まってジョブの 120 分を使った）。apt を走らせる手順は `timeout-minutes: 20` と `bash tests/apt-timeouts.sh`（`tests/workflows-check.ts` が見る）。手順の期限が止めたら 1 回走らせ直す。
- **デプロイが落ちた後の直しが記録と文書だけなら、デプロイは走らない**（`paths-ignore`）。2026-10-24、台帳の目次が古くて T571 のデプロイが軽い組で落ち、目次だけを直して push しても本番は古いままだった: `gh workflow run deploy.yml --ref main` で回す。台帳を直したら push の前に `python tests/ledger.py --check`。
- **`deploy.yml` は成果物を上げるジョブ（`build`）と Pages に渡すジョブ（`deploy`）を分ける**（T677）。1 つのジョブで上げてすぐ `actions/deploy-pages@v5`（v5.0.1）が run の成果物を聞くと、上げ終わった 0.3〜0.4 秒後の一覧に出ず「Found 0 artifact(s)」「Fetching artifact metadata failed」で落ちることがあった（2026-11-20〜21 に 4 回。後で聞くと在った。deploy-pages は聞き直さない。上流の issue actions/deploy-pages#451 も同じ読み）。ジョブを分けると聞くのは数秒後で、`deploy` のジョブだけを走らせ直しても成果物は 2 つにならない。`deploy` のジョブは Pages の段の前に run の成果物の一覧をログに出す。`node tests/ci.ts deploy` は Pages の段が落ちて `again` が起こした run も待ち、それが公開すれば終わり方 5。
- **`setup-python` の `3.x` は出たばかりの版になる**（T630: 2026-10 に 3.15・Unicode 17 になり、本物の tokenizers（Unicode 16）と全符号位置で比べる試験が 4,657 字で落ちた）。全部の組の `tests.yml` は 3.14 に留めてある。毎晩が急に落ちたら、まず道具の版（Python・tokenizers・Playwright）が動いていないかを見る。
- **手動のワークフローの入力を空で渡しても「空」にはならない**（既定の値になる）。**空を「全部」の印にしない**（`only=all`）。手順が飛ばされたジョブも success になるので、分数か手順の結論を見る。
- **ワークフローやシェルの中の `'`**: `run:` の `node -e '…'` の中にアポストロフィを書かない（コメントにも。`workflows-check` が `run:` を `bash -n` で読む）。`case` の中の `"${x:-it's}"` は後の引用符を飲み込み、`bash -n` は通る。**手動のワークフローに触ったら、その入力の形で 1 回 dispatch する。**
- **取得は長さを確かめる**（Python の `read(量)` は接続が早く閉じても黙って短いものを返す）。**CI の取得が変換の途中で「ファイルが短い」と落ちたら、まず取得の長さを疑う**。`download(optional=True)` は 4xx を全部「無い」にするので、段取りの答え手は 404 だけを「無い」と読む。
- **止まったテストの出力をパイプ越しに待たない**（`| cut` がバッファに溜めて何も出ない）。ファイルに書いてから読む。
- **ブラウザを動かす道具は、終わりを待たずに自分で終える。Node の道具は、出力がパイプを抜けてから終える**（Windows の WebKit の `browser.close()` は返らないことがある。大きなログの直後の `process.exit()` はパイプの入口で切れ、落ちたのに FAILED が出なかった）。**落ちたのに訳が出ていないログは、まず切れていないかを見る**。`tests/leave.ts` の `closed()` と `leave()`。
- **投げられるものは Error とは限らない**（Pyodide は Emscripten の `ExitStatus` で reject する）: `failure.ts` の `told()` が名前と文で言う（細部は pitfalls.md）。
- **CI のランナーから Wikipedia や huggingface.co への接続も切れる**（道具の取得は `tests/fetching.*` の 1 か所で取り直す）。
- **Playwright の Firefox で速度を測らない**（wasm がベースラインコンパイラだけで 13 分の 1）。速度は `tests/stock-firefox.ts` で CI で。
- **ワークツリーの `node_modules` を本線へのシンボリックリンクにしない**（`make kernels` の `npm ci` がリンクの先を消して作り直した）。ワークツリーでは自分の `node_modules` を `npm ci` で。`make models` の作るファイルはリンクでよい。**ワークツリーで smoke を回すなら、そこで `npm ci`・`make kernels`・`make models` を回す**（本線のモデルのファイルは古いことがある）。
- **開発機の `/tmp` は tmpfs（メモリ）**（a1-free は 5.9GB）。大きい作業ファイルはリポジトリの `.tmp/` に。前の開発機で `dist` を 2 つ `/tmp` にコピーして持ち主のマシンが落ちた。
- **開発機の既定の `node` は 26（nvm に 24 が無い）。手元の試験は Node 26 で回る**（2026-11-28）: 軽い組・build・`dist-check` が 26 で通る。Node 26 は `sessionStorage` を持ち（`localStorage` は `--localstorage-file` が無いと警告を出して使えない）、Node 24 はどちらも持たないので、「保存が無い」を見る試験は自分で両方を消してから見る（`page-parts-check` の `recall()`・`keep()` の節）。CI とデプロイは Node 24 のまま（方針 3、`.nvmrc`）。本線の木で型検査が `built/facts/…` を見つけない、`kernel_signatures` が「make kernels?」と言うなら、ほかの担当が足した書き出しかカーネル: `make kernels python`（と `make models`）を回し直す。
- **手元のブラウザ。** a1-free では Playwright の Chromium で `tests/e2e.ts` が走る（WebKit は動かない。入れ方は docs/notes/dev-setup.md）。**7B 級は手元で動かさない**（`models.yml` で）。細部は pitfalls.md。
- **開発機のメモリ。** 峰の読めない計測は `systemd-run --user --scope -p MemoryMax=… -p MemorySwapMax=0` で包む。**軽い組は `MemoryMax=3G` では OOM で止まる**（`5G` で通った）。細部は pitfalls.md。
- **手元は shallow でないこと**（`git rev-parse --is-shallow-repository` が false）: 古い `.git/shallow` の印が残ると網が履歴を切る（直し方は pitfalls.md）。
- **ワークツリーで `git add -A` しない**（2026-11-21、取りまとめ役: レビューのワークツリーに張った `make models` の産物へのリンク 4 つ（`llm-jp-3-150m`・`public/models`・`tiny-lm`・`translations`）が本線に入り、デプロイの `make models` が自分を指すリンクの `mkdir -p` で「Already exists」と落ちた。リンクはフォルダの `.gitignore` の型に当たらない。pull した本線の木ではフォルダが自分を指すリンクに替わり、手元の産物が消えた）。名指して `git add <ファイル>`、コミットの前に `git diff --cached --stat`。
- **`git rm` は削除をすぐ登録する**（別のタスクのコミットに入った）。コミットの前に `git diff --cached --stat`。止められたシェルコマンドは途中まで実行されていることがある: `git status` で確かめる。
- **走っている `tests/suite.sh` を書き換えない**（bash はスクリプトを少しずつ読む）。
- **smoke の Python の節が落ちると、CI のログに訳が出ない**（例外の行として縮めたソースの全部が出て、ログが途中で切れる）。手元で `node tests/smoke.ts > .tmp/…/smoke.txt 2>&1` を回して、その行を除いて読む。

### 計測とモデルの質

- **チャットのターンの印の後の logits は、活性値を丸めるモデルでは最後の 1 ビットで大きく動くことがある**（Saluki 27B: 同じ丸めを 100 万分の 1 ずらすだけで logits が 13 動く。確率 3e-15 の語で、最尤は同じ）。誤りと決める前に: (1) 参照を自分でゆすって同じ位置・同じ大きさが出るかを見る（`reference_saluki_numpy.py` の `NUDGED`）、(2) 丸めた後の整数の積をビット単位で模型と比べる（`page-27b.ts --exact`）、(3) 線は全部の語の最大でなく、KL と「確率のある語」の上に引く。素の文だけで線を決めると書式つきの文で落ちる。
- **性能の比較は、新旧を同じプロセスで交互に走らせる**: `node tests/compare-engines.ts [モデル ID …] [--ref origin/main] [--rounds 5] [--tokens 128] [--greedy] [--bundle]`（順は 1 ラウンドごとに裏返す。「one side twice」がその場の雑音。測る前に同じ種から同じ文を書くことを見る）。**1% 未満の差が同じ向きにそろったら、両側を同じコミットにした対照（`--ref HEAD`）を同じ run に並べる**。1〜2% を言うなら `tests/compare-builds.sh`（21 回、対照を毎回）。CI では `node tests/ci.ts run tests.yml extra="node tests/compare-engines.ts tiny-lm llm-jp-3-150m --rounds 7" --ref <ブランチ>`（arm64 は `runner=ubuntu-24.04-arm`）。
- **小さな費用を、大きな時間の差で測らない**（Python から JS を呼ぶ 1 回が 9〜122 µs と出た: ループで測ると 1.3〜1.7 µs）。**forward の直後に走るものと、ループで回したものを比べない**（キャッシュが追い出されている）。
- **GitHub の ubuntu-latest のランナーは run ごとに CPU が違う**（EPYC 7763・9V74・9V45、Xeon 6973P-C・Platinum 8573C・8370C。llm-jp-3 150M の 1 トークンは 8.1〜13.7 ms と割れ、同じカーネルの変更が CPU で 0.88〜1.18 倍と割れた）。**速さは同じ回の中の比か同じプロセスの交互で読み、CPU の名前を出して（`os.cpus()[0].model`。arm64 は「unknown」）CPU ごとに読む**。1 本で遅い形が既定の本数でも遅いとは限らない。2 本は 4 vCPU のランナーでは揺れて読めない。
- **カーネルの速さは、行列をメモリから読む形で測る**（同じ行列を繰り返すとキャッシュの速さ: `tests/tile-bench.ts` の形で、1B と 3B〜8B の幅も）。
- **速さの計測は、同じ機械でほかの担当が Chromium や build を回している間に取らない**（load が 2 を越えると 36% 遅く出た）。測る直前に `cat /proc/loadavg` を見て、1 未満のときだけ測り、前後の load を添える。
- **`tests/perplexity.ts` の 1500 トークンは、文のファイルの最初の 1500 トークン** = 最初の記事（Mount Fuji・富士山）の冒頭だけ。記事ごとに回すなら `wikipedia.ts <言語> <ファイル> <題>`。1 つの記事の差は ±0.3% の揺れ。
- **緩い比べを足した所には、その緩さが通す壊し方を 1 つ入れて落ちるかを見る**（`format_check.py` は前に 1 つ多い BOS を `LENIENT` と `UNMEASURED` の項目でだけ通す。前は既定で通していて、損の大きい家族が一覧に入ってから見つかった: T312）。
- **頭のトークンの効きは、素の文・手書きの答え・モデル自身の答えの 3 つで測る**（独立した文の尤もらしさは、モデルが書く文の変化を測らない: Qwen3.5 0.8B で `<|endoftext|>` は手書きの答えでは変わらず、自身の答えの分布は KL 0.115 動いた）。**数トークンの 1 つの文や 1 つの物差しで「効かない」と決めない。**
- **サンプルした 1 つの答えの事実の誤りは、引きの 1 つかもしれない。greedy と、種を変えた引きの数で言う**（`TEMPERATURE=` を付けた `tests/answers.ts`）。変換の誤りを疑う前に greedy と transformers との logits を見る。
- **答えが日本語かは、かなで数える**（漢字で数えると中国語の答えが日本語に見えた）。繰り返しの印は考えの中の言い換えにも当たるので、本文を読んで決める。
- **「読めない」「できない」の理由は、走らせて最初の断りを見て書く**。
