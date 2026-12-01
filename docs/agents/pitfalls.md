# 既知の落とし穴チェックリスト

事例の背景・過去の障害記録は [docs/notes/archive/pitfalls-2026-12-01.md](../notes/archive/pitfalls-2026-12-01.md) および [docs/notes/pitfalls.md](../notes/pitfalls.md) を参照。

## ページ・ブラウザ・Service Worker

- **GitHub Pages の Range 制限**: `.bin` も gzip 配信されるため Range 分割できない。サイズ・進捗は `src/models.ts` の `bytes` を使う。
- **Range 要求に 200 が返る環境（WebKit/CDN）**: `fetchRange` は 200 応答時に要求範囲だけ切り出す。受信長も必ず検証する。
- **COOP/COEP・SW 変更の制約**: 他サイト応答と隔離ヘッダに触る `public/coi.js` の変更は CI だけで出さず持ち主の実機確認を挟む。SW は毎回登録し直す（古い版固定を防ぐ）。
- **`SharedArrayBuffer` 存在確認**: 非隔離ページには識別子自体が無い。参照前に `typeof SharedArrayBuffer !== "undefined"` を確認する。
- **フォーム内 `<input>` 禁止**: Enter で暗黙送信になる。設定 UI はフォーム外、フォーム内ボタンは `type="button"`。
- **データ欠損防止**: `<meta charset="utf-8">` と data URI SVG の favicon を外さない（Edge で 404 コンソールエラーになる）。
- **ロード中止の後始末**: Worker は前ロードの `unloaded` 完了を待ってから次を開始する。中止 reject には必ず `catch` を付ける。
- **生成中のイベントループ返却**: `setTimeout`（4ms 下限）を使わず `MessageChannel` で返す。

## メモリ・Worker・Pyodide・Python

- **Pyodide の NumPy 整数は 32 ビット**: 要素数・バイト数の乗算に `np.prod` を使わず Python の `math.prod` を使う（オーバーフロー防止）。
- **PyProxy リーク防止**: JS 側で受けた PyProxy は使い終わったら `destroy()` する。JS→Python の欠損値は `null` ではなく `undefined` を渡す（`null` は `jsnull` になり `is None` が偽）。
- **`Llama` 循環参照禁止**: `Llama` の部品に `Llama` を掴む属性やクロージャを持たせない（`tests/test_parts.py` が検出）。解放時は `gc.collect()`。
- **モジュール Worker 先頭の `await` 禁止**: `onmessage` 登録前に `await` すると初回メッセージを取りこぼす。
- **子 Worker を `Atomics.wait` で待たない**: ブラウザで子 Worker が進まずデッドロックする。
- **OPFS アクセスハンドル**: 1 ファイル 1 ハンドル。別経路が書く前に必ず閉じる。
- **変換器出力変更時**: `src/python/convert/version.py` の `CONVERTER` を上げないと古い OPFS 保存が読まれ続ける。
- **config.json の RoPE**: transformers 5 形式の `rope_parameters` を `normalize()` で吸収する。
- **Python の `.pyc` キャッシュ**: 故意に壊して戻す検証時は `PYTHONDONTWRITEBYTECODE=1` を使う。

## カーネル・WebGPU

- **AssemblyScript の定数分岐**: インライン関数への値引数では枝が畳まれない。型引数（`f<K>()` と `idof<K>()`）で分岐させる。
- **V8 のみの検証は不十分**: カーネル変更はブラウザ実エンジン（WebKit/Firefox 含む）でも確認する（JIT 最適化バグは Node だけで出ない）。
- **CPU の float16 変換は NaN を有限化**: GPU 書き戻し値は変換前に指数ビット（`finite_f16`）で検証する。
- **`getMappedRange()` アライメント**: offset は 8 の倍数・サイズは 4 の倍数。
- **WGSL の一様性解析**: バリア前の分岐条件に `atomicLoad` や workgroup 変数を直接使わず `workgroupUniformLoad` を通す。
- **GPU バッファ 16 バイト丸め**: 読み戻しは実必要バイト数のみ読む（末尾 0 パディングを読まない）。
- **Dawn Node 版**: `create([])` の instance を `navigator.gpu` 等に保持し続けないと GC で bus error になる。

## CI・git・計測

- **ワークツリーで `git add -A` 禁止**: `make models` 生成物へのリンクや未追跡ファイルが混入する。コミット前に必ず `git diff --cached --stat`。
- **ワークツリーの `node_modules` をシンボリックリンクにしない**: `npm ci` がリンク先を破壊する。
- **手元の `/tmp` は tmpfs**: 大きい作業ファイルは必ず `.tmp/` に置く。
- **実行中の `tests/suite.sh` を書き換えない**: bash が途中読み込みで壊れる。
- **ワークフロー `run:` 内の `'`**: `node -e '...'` 内にアポストロフィを書かない（コメント含む）。
- **GitHub Actions 手動入力の空文字**: 空を渡すと既定値になる。全件指定は明示値（`only=all` 等）を使う。
- **不安定テストの切り分け**: 低確率失敗は 1 回で原因断定せず複数回比較し、原因不明のまま放置しない。
- **速度計測の前提**: `cat /proc/loadavg` が 1 未満のときだけ測る。Playwright Firefox では速度を測らない（baseline JIT のみのため）。
