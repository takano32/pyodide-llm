# 物を足す手順

「触る所」と「忘れると誰が教えるか」の索引。**教えない箇所は黙って別の動きになる**。試験側の 2 つ目の写し（`FACTS`・`ORDER`・`KINDS` 等）は意図的な二重化なので一緒に直す。作業前に `docs/notes/adding/` の該当全文を読む。

### モデルを一覧に足す（`catalog/models.json`・`src/models/`）

`catalog/models.json` に項目を足し、`python3 scripts/build_catalog_split.py` で `catalog/generated/{index,recipes}.json` を更新する（実行時は `src/models/catalog.ts`・`src/models/listed.ts` が読む）。**`bos` と `template` は組**（片方だけだとエラーにならず出力が崩れる）。GGUF は事前に `gguf_check.py tensors` を実ファイルごとに通し、書式は `format_check.py` で本物と突き合わせる。**HF・GGUF・Q8_0 の件数は `README.md` と `docs/architecture.md` にも書き、`tests/checks/docs-check.ts` が一致を検証する**。詳細: [models-list.md](../notes/adding/models-list.md)。

### 家族（`model_type`）を足す（変換器・`schema/`）

`schema/families.json`（変更時は `python3 scripts/gen_schema.py`）・`convert/families/` の `Family`・`FAMILIES` 行・`test_families.py` の `FACTS` 行を更新する。**`_replace` は GGUF 名も引き継ぐ**。llama.cpp が値や並びを変えるテンソルは `gguf_marks(config)` の表（印は `convert/gguf.py` の `MARKS`）に書き、`endswith` で選ばない。**家族の `title` は訪問者に見える**（`python_facts.py` が書き出し `src/page/repository.ts` の `OTHER_REPOSITORY` が組む。`README.md` の `?hf=` も手更新し `docs-check.ts` で検証）。詳細: [family.md](../notes/adding/family.md)。

### アーキテクチャを足す（`LAYOUTS`）

`engine/layout.py` の `LAYOUTS` に `Layout` を 1 つ、TypeScript 側は `contracts/form.ts` の `Arch` に 1 か所（`forward/architectures.ts` は自動生成）。新しい事実は計画の鍵まで同じ名前で通す。詳細: [architecture.md](../notes/adding/architecture.md)。

### ファイルの形式を変える・行を足す

行定義は `engine/layout.py` の対象レイアウト関数のみ。**行を動かしたら `src/python/convert/version.py` の `CONVERTER` を必ず上げる**（順序入れ替えは `ORDER` と実ファイルだけが検出）。**層ごとに形の違う行は別名の束にする**（1 層だけの束は束と読まれない）。設定は変換器から `footprint()` まで 1 つの辞書で渡す（`tests/worker/worker-sink-check.ts`）。詳細: [file-format.md](../notes/adding/file-format.md)。

### 層の種類（状態を持つ層）を足す

Python は `Stateful` と `STATEFUL_LAYERS`、TypeScript は `forward/<種類>.ts` と `forward/kinds.ts` の表の**最後**に 1 行。状態を読んで書く段をソフトウェアスレッドに出すなら読み領域と書き領域を分ける。詳細: [layer-kind.md](../notes/adding/layer-kind.md)。

### dtype・パッキングを足す（`schema/packings.json`）

パッキング定義は `schema/packings.json` を更新し `python3 scripts/gen_schema.py` で 3 言語生成物を同期する。`engine/dtypes.py` の `DTYPES` と `jobs.ts` の `PACKED` に行を足し、同じ見出しで他 dtype とサイズが重ならないようにする。詳細: [dtype.md](../notes/adding/dtype.md)。

### カーネル・仕事の種類を足す

WASM カーネルに静的データは置けない。relaxed SIMD は別ファイル、`WORK` の最後に 1 行、**`tests/browser/kernels-in-browser.ts` にも追加**、ctypes 署名は `tests/kernels/kernel_signatures.py` が検査。**塊の型（`BLOCKS`）を足す場合は `rowsOf`・`tileOf`・`matmul_sbw_tile`・`sb_row` の 4 か所すべてに足す**（欠けると無音で書かず `tests/kernels/blocks-check.ts` が落とす）。詳細: [kernel.md](../notes/adding/kernel.md)。

### GGUF の型・取り込み元・トークナイザ候補を足す

読み手は変換器側に置く。同じ番号で塊の大きさが 2 通りある型は読まない。元実装から写したら許諾文全文を残す。トークナイザ候補追加時は `folder.ts` の `TOKENIZERS`（`python_facts.py` 書き出し）経由で訪問者向け文面が変わるため持ち主に確認する。詳細: [gguf-sources-tokenizers.md](../notes/adding/gguf-sources-tokenizers.md)。

### 標本抽出の規則を足す

`Sampling` の欄を足す。**既定は「その規則なし」**。kernel・NumPy・`likecpu.ts` の 3 者を同じ形に揃え、GPU の `SAMPLE` に足さない限りその設定の生成は CPU 経路になる。詳細: [sampling.md](../notes/adding/sampling.md)。

### エンジンのシェーダを足す

共通部品は `src/runtime/shaders/wgsl/*.wgsl` に置き `node scripts/build_wgsl.ts` と `python3 scripts/validate_wgsl.py` を通す。実行シェーダは `shaders/engine.ts` の目録へ登録（どこに足しても端末鍵が 1 回変わる）。局所関数名は他部品の最上位名と衝突させない。検証は CI。詳細: [shaders.md](../notes/adding/shaders.md)。

### Worker メッセージ・計画の鍵を足す

型は `src/runtime/contracts/` の 1 か所。ページは `receiver.ts` の `HEARD` と `heard.ts` の `ENDS`、Worker は `REPLIES` に 1 行足す。詳細: [messages-plan-keys.md](../notes/adding/messages-plan-keys.md)。

### 失敗の種類・GPU 不採用理由・黙った catch・遅延取得ファイル

失敗の種類は `KINDS`（`refused` になりうる `new Failure(` は `again` を指定）、GPU 不採用理由は `REASONS`（文面は持ち主確認）、黙った catch は `tests/checks/silent-check.ts`、遅延取得ファイルは `LATER`。詳細: [failures.md](../notes/adding/failures.md)。

### 実行時ファイル・Python 部品・ページ部品を足す

URL パラメータ名は `parameters.ts` の `NAMES`、永続保存は `remembered.ts` の `recall`・`keep` のみ。Python 変更時は `make python` を実行。詳細: [runtime-python-page-parts.md](../notes/adding/runtime-python-page-parts.md)。

### 試験の合成モデル・偽物・道具を足す

合成モデルは `tests/make/made_up.py` を使う（**既存の値生成ロジックを変えると全合成モデルが変わるため新関数を足す**）。偽物は `tests/fakes/`、作業ディレクトリは `scratch()`、取得は `tests/lib/fetching.*`。詳細: [test-fixtures.md](../notes/adding/test-fixtures.md)。
