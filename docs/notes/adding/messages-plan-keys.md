# worker の知らせ・計画の鍵・GPU の計画の鍵を足す

AGENTS.md の「物を足す手順」節から移した（T658、2026-11-12；T2910 で現行パス・手順へ照合・更新）。要点は AGENTS.md に。

どの手順も「触る所」と「忘れると誰が教えるか」まで書く。**教えないと書いてある所は、黙って別の動きになる**。試験の側の 2 つ目の写し（`FACTS`・`ORDER`・`KINDS` など）はわざと 2 回書いてあるもので、足したら一緒に直す。

### worker の知らせ・計画の鍵・GPU の計画の鍵を足す

1. 型の 1 か所: 知らせは `src/runtime/contracts/messages.ts`、計画は `src/runtime/contracts/plan.ts`、GPU の Worker とは `src/runtime/contracts/gpu/protocol.ts`、`/benchmark/` の節は `src/runtime/contracts/benchmark.ts`。
2. 投げる所は `postMessage({ … } satisfies 型)`、ページは `src/page/receiver.ts` の表 `HEARD` に 1 行（T643.2: 知らせの種類で閉じた表。読まない知らせも `() => {}` の行で「読まない」と言う。行が `"away"` を返すとページは去る: 後は何もしない。T1327 で `dispatchWorkerMessage()` 経由の配送になった）と、`src/page/heard.ts` の `ENDS`（**含む一覧**: 仕事の終わりの知らせかを決める）および `WORKER_MESSAGE_DOMAINS`（`FromWorker["type"]` 全種のドメイン分類表）。`/benchmark/` の Worker に答えでない知らせを足すときは `src/benchmark/section.ts` の `ask()` の除く条件に。
   **ページが worker に頼む知らせ（`ToWorker`）は、`src/runtime/worker.ts` の表 `REPLIES` に 1 行**（T641.14: 知らせの種類で閉じた表で、行は知らせと `heard`（始めた読み込みの `signal` を置く: 取り消された読み込みは catch が黙る）を受ける。表に無い種類が来たら error で言う）。書き忘れは `tsc`、表の鍵と `ToWorker` の突き合わせは `tests/worker/worker-modules-check.ts`（`tests/contracts/contracts.ts` の `tabled()`）。
3. 忘れると:
   - 型・書く側 → `tests/worker/worker-modules-check.ts`・`tests/contracts/plan-keys-check.ts`、綴り → `tsc`、`satisfies` → `*-modules-check.ts`（`tests/worker/worker-modules-check.ts`・`tests/gpu/gpu-modules-check.ts` など）。
   - ページが行を書かない・知らない行を書く → `tsc`（`HEARD` と `WORKER_MESSAGE_DOMAINS` の型）と `tests/contracts/page-parts-check.ts`（`tests/page-parts/folder.ts` で表の鍵を `FromWorker` と突き合わせる）。
   - 知らせの鍵をどのページも読まない・ページが読む鍵が型に無い → `tests/contracts/page-parts-check.ts`（T641.15: `HEARD` の行から `src/page/` の関数へ渡る先をたどり、`paths` は `src/benchmark/tables/path.ts` の 2 つへ。たどるのは `tests/contracts/contracts.ts` の `heardOff()`。ページの外（試験が `window.__ready` から読むなど）だけが読む鍵は `tests/contracts/page-parts-contracts.ts` の `ELSEWHERE` に訳を、たどれない渡し方は同ファイルの `HANDED` に）。
   - 新しい種類を `ENDS` に入れるかどうかは `tests/contracts/page-parts-check.ts` が教える（T641.18: `tests/page-parts/folder.ts` が終わりの知らせ `ENDS` と途中の知らせ `MIDDLE` の 2 つ目の写しを持ち、合わせて `FromWorker` の全種類で重ならないこと、`src/page/heard.ts` の `endsWork()` が `ENDS` だけを終わりと読むことを見る: 種類を足したらどちらかに 1 つ）。
   - 読まない鍵をわざと足すときは `tests/contracts/plan-keys-shared.ts` の `held()` へ渡す `unread`（`tests/contracts/plan-keys-check.ts` / `tests/contracts/plan-keys-more.ts`）に訳を。
4. worker が Python の新しい欄を呼ぶなら `src/runtime/contracts/python.ts`（`tests/contracts/contracts-check.ts`）。

### 検証コマンド

```bash
node tests/contracts/contracts-check.ts
node tests/worker/worker-modules-check.ts
node tests/contracts/plan-keys-check.ts
node tests/contracts/page-parts-check.ts
```
