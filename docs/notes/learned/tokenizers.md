# トークナイザ実装・保守チートシート

トークナイザ（BPE / byte-level BPE / Unigram / PLaMo / Tekken）の現行不変条件と罠。

## 共通・BPE / Unigram

- **BPE スコア閾値**: `bpe` は **`-1e10` より上**、`bytebpe` は `UNMATCHABLE`（`-1e8`）より上を合併する。**`bpe` の閾値を `-1e8` に上げてはいけない**（SentencePiece 本物が NORMAL 空白語片に `-1e9` を付けて合併するため、Mistral / Llama 2 語彙で不一致になる）。
- **前分割と文字分類**: `CharClasses`（`str.translate` + 標準 `re`）を使用。`\x1c〜\x1f` は空白でない、ſ（U+017F）は `(?i:'s)` で `s` 扱い、`gpt2-digits` の数字は `\p{N}`。全符号位置の突き合わせは `EVERY_CODE_POINT=1` で回す。
- **語彙に無い 1 バイト**: 本物と同様に語へ入れず落とす（例: SmolLM2）。
- **SentencePiece 正規化**: 変換器が `precompiled_charsmap` を `tokenizer.bin` 末尾に埋め込み、エンジン `Charsmap` が double-array を辿る。byte-level BPE 以外の U+2581（`▁`）は空白。

## `tokenizer.json`（書き出し SentencePiece BPE）

- **`written_out()` 条件**: normalizer が「空白→`▁`」（＋先頭 `▁`）のみ、前分割なしか Gemma の `Split(" ")`、`byte_fallback`＋バイト語片 256 個（ASCII 文字そのものが語片にあれば `<0xNN>` 欠損可、例: Gemma 2 の `<0x09>`）。
- **整合検証**: `merged_by_text()`（語片の 2 分割が全て merge に存在）と `read_otherwise()`（同点語片の 3 語片文一致）でエンジンと merges 順位の食い違いを拒否する。
- **モデル行のない追加トークン**: `with_a_row()` で落とすが、BOS・停止トークン・書式出力トークンなら `beginning_and_stops()` で拒否する。
- **`tokenizer.model` との優先度**: `marks_past()` により、`model.vocab` 外でモデル行のある added tokens（例: Phi-3 や Llama 派生）を持つ `tokenizer.json` は後回しにせず直接読む。読めない場合は `Only` で他候補へ落とさず拒否する（**`Only` は段取りの外へ出す前に素の `ValueError` へ詰め直す**こと。さもないと Pyodide でトレースバックが露出する）。
- **変更時の検証**: この読み手に触ったら `python tests/runtime/tokenizer_json_check.py <folder> --planes 17` を手動実行する。

## 特殊トークナイザ

- **PLaMo `tokenizer.jsonl`（`kind="plamo"`）**:
  - スコアは `round(score * 1e4)` の整数加算（float32 和は同点順が崩れる）。
  - 同点時は**最初の語片が長い方**を採用（後ろから探索する本物仕様のため、unigram 経路へ統合しない）。
  - 未知文字は 1 文字 `1e7` で UTF-8 バイト語片へ。`<|plamo:...|>` と `breaks`（4 回以上の同字・2 以上の空白）前後で分割し、U+EE00 は消す。
  - 本物参照ツールは `numba` 必須（素の Python 実行は NumPy 真偽値和で誤動作）。
- **Mistral Tekken（`tekken`）**: `TekkenClasses` で大文字/小文字/記号/`/` を区別する 1 段前分割、`ignore_merges=True`、normalizer なし。
